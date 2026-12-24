"""Run agent-authored workspace scripts: the cycle-start hook, and the runner it
shares with the watch script.

The agent saves ``on_cycle_start.py`` in its session workspace; every
cycle runs it first and injects its stdout into the cycle prompt. Failures
and timeouts are injected too — the script is the agent's own, so it must
see them to fix it.

Each run gets an ``agent_runs`` row (agent_type=its role) so its MCP tool
calls persist to the audit trail under that run_id; run_cycle links a hook's
row to the cycle once the cycle exists.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import structlog

from printer.config import Settings, sanitized_env
from printer.core.strategy import Strategy
from printer.mcp.run_context import (
    AgentRunContext,
    RunContextRegistry,
    build_hook_context,
    registered_run_context,
)
from printer.prompts.system_rules import HOOK_OUTPUT_MAX_CHARS
from printer.support.paths import SCRIPT_FAILURE_PREFIX
from printer.support.proc import POSIX, CappedProcOutput, run_capped
from printer.support.sandbox import agent_spawn
from printer.support.sandbox_denials import refusal_lines
from printer.support.text import truncate
from printer.support.types import AgentHarnessType
from printer.support.utils import generate_id
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

HOOK_FILENAME = "on_cycle_start.py"
_TIMEOUT_SECONDS = 60.0
_MAX_STDOUT_BYTES = 64 * 1024
_MAX_STDERR_BYTES = 16 * 1024
_MAX_STDERR_CHARS = 2_000


@dataclass(frozen=True, slots=True)
class CycleHookResult:
    """Outcome of a hook run — prompt-ready text plus the run row id."""

    text: str
    run_id: str


@dataclass(frozen=True, slots=True)
class ScriptRun:
    """A finished workspace-script run: its decoded output and how it ended."""

    stdout: str
    stderr: str
    exit_code: int | None
    out: CappedProcOutput

    @property
    def killed(self) -> bool:
        """It ran past the timeout and was killed, rather than leaving a
        background child holding its output open."""
        return self.out.timed_out and not self.out.exited_before_timeout

    @property
    def failed(self) -> bool:
        return self.exit_code != 0 or self.killed

    @property
    def overflows(self) -> list[str]:
        """A marker for each output stream that passed its cap."""
        return [
            f"[{name} exceeded {cap} bytes — process killed]"
            for name, over, cap in (
                ("stdout", self.out.stdout_over, _MAX_STDOUT_BYTES),
                ("stderr", self.out.stderr_over, _MAX_STDERR_BYTES),
            )
            if over
        ]

    @property
    def error(self) -> str | None:
        """Why the run failed, as its row records it; None when it didn't."""
        if self.killed:
            return f"timed out after {_TIMEOUT_SECONDS:.0f}s and was killed"
        if self.exit_code != 0:
            # The shim's refusal says why a confined script never ran.
            return "\n".join([f"exited {self.exit_code}", *refusal_lines(self.stderr.splitlines())])
        return None

    def result_json(self, **extra: object) -> str:
        """The run row's ``result_json``, plus *extra* keys."""
        return json.dumps(
            {
                "exit_code": self.exit_code,
                "timed_out": self.out.timed_out,
                "stdout_chars": len(self.stdout),
                **extra,
            }
        )


# What a finished run's row records: its result_json and its error.
type RunRecord = tuple[str, str | None]


def _plain_record(run: ScriptRun) -> RunRecord:
    return run.result_json(), run.error


async def run_cycle_start_hook(
    workspace: Path,
    strategy: Strategy,
    session_id: str,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    settings: Settings,
    store: TrackingStore,
) -> CycleHookResult | None:
    """Run ``{workspace}/on_cycle_start.py``; return prompt-ready section text
    plus the id of the ``agent_runs`` row recorded for the run.

    ``None`` when the hook can't apply (restricted deployment, scripted
    harness, no session) or the script doesn't exist. Once the script runs,
    every failure mode returns fail-visible text instead of raising.
    """
    if (
        not settings.unrestricted  # restricted agents can't author workspace files
        or not session_id
        # ScriptedHarness never reads the prompt, and no LLM exists to author the file.
        or strategy.harness is AgentHarnessType.SCRIPTED
    ):
        return None
    if not (workspace / HOOK_FILENAME).is_file():
        return None
    run_id = generate_id()
    try:
        run = await run_workspace_script(
            workspace,
            HOOK_FILENAME,
            build_hook_context(strategy, session_id=session_id, settings=settings, run_id=run_id),
            run_cycle_id=None,
            run_context_registry=run_context_registry,
            mcp_http_url=mcp_http_url,
            settings=settings,
            store=store,
        )
        text = _format(run)
    except Exception as e:
        logger.warning(
            "cycle_hook_failed",
            strategy=strategy.name,
            session_id=session_id,
            component="cycle_hook",
            exc_info=True,
        )
        return CycleHookResult(text=f"[{HOOK_FILENAME} failed to run: {e}]", run_id=run_id)
    return CycleHookResult(text=text, run_id=run_id)


async def run_workspace_script(
    workspace: Path,
    script: str,
    run_context: AgentRunContext,
    *,
    run_cycle_id: str | None,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    settings: Settings,
    store: TrackingStore,
    record: Callable[[ScriptRun], RunRecord] = _plain_record,
) -> ScriptRun:
    """Run ``python3 <script>`` from *workspace* on *run_context*'s bearer, in its
    role's sandbox row, under a timeout and output caps. Every exit, a cancel
    included, kills what the script left running.

    Records the run as the ``agent_runs`` row *run_context.run_id*, linked to
    *run_cycle_id*, under which the script's tool calls persist; *record* gives
    a finished run's result_json and error, written as the row closes. A spawn
    that raises is recorded as failed and re-raised.
    """
    run_id = run_context.run_id
    if run_id is None:
        raise ValueError("A workspace script's run context must name its run")
    started = time.monotonic()
    async with store.agent_run(
        agent_type=run_context.role,
        session_id=run_context.session_id,
        cycle_id=run_cycle_id,
        run_id=run_id,
    ) as handle:
        try:
            async with registered_run_context(
                run_context_registry, run_context, mcp_http_url, settings=settings
            ) as (_, mcp_config):
                spawn = agent_spawn(settings, run_context.role, session_id=run_context.session_id)
                argv, spawn_env = spawn.command(["python3", script])
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(workspace),
                    env=sanitized_env({**mcp_config.env_vars(), **spawn_env}),
                    start_new_session=POSIX,
                )
                out = await run_capped(
                    proc,
                    timeout=_TIMEOUT_SECONDS,
                    stdout_cap=_MAX_STDOUT_BYTES,
                    stderr_cap=_MAX_STDERR_BYTES,
                    reap_stragglers=True,
                )
        except Exception as e:
            handle.error = str(e)
            raise
        finally:
            handle.budget_metrics = run_context.tool_budget.to_metrics()

        run = ScriptRun(
            stdout=out.stdout.decode("utf-8", errors="replace").strip(),
            stderr=out.stderr.decode("utf-8", errors="replace").strip(),
            exit_code=proc.returncode,
            out=out,
        )
        if run.failed:
            handle.status = AgentRunStatus.FAILED
        handle.result_json, handle.error = record(run)
    logger.info(
        "workspace_script_ran",
        role=run_context.role,
        strategy=run_context.strategy_name,
        session_id=run_context.session_id,
        run_id=run_id,
        duration_ms=int((time.monotonic() - started) * 1000),
        exit_code=run.exit_code,
        stdout_chars=len(run.stdout),
        timed_out=run.out.timed_out,
    )
    return run


def _format(run: ScriptRun) -> str:
    stdout, stderr, exit_code, out = run.stdout, run.stderr, run.exit_code, run.out
    output = truncate(
        stdout,
        HOOK_OUTPUT_MAX_CHARS,
        marker=f"\n[output truncated at {HOOK_OUTPUT_MAX_CHARS} chars]",
    )
    parts = [output] if output else []
    overflows = run.overflows
    if out.timed_out:
        marker = (
            f"[{HOOK_FILENAME} exited but a background process kept its output open past "
            f"{_TIMEOUT_SECONDS:.0f}s — leftovers killed. Let the script finish on its own; "
            "background children are killed when it returns]"
            if out.exited_before_timeout
            else f"[{HOOK_FILENAME} timed out after {_TIMEOUT_SECONDS:.0f}s and was killed]"
        )
        return "\n".join([*parts, *overflows, marker])
    if exit_code != 0:
        parts.extend(overflows)
        parts.append(f"[{HOOK_FILENAME} exited {exit_code}]")
        if stderr_tail := stderr[-_MAX_STDERR_CHARS:]:
            parts.append(stderr_tail)
        return "\n".join(parts)
    # A clean exit can still carry the script client's failed-call count, and the
    # output above it is partial without it.
    failures = [line for line in stderr.splitlines() if line.startswith(SCRIPT_FAILURE_PREFIX)]
    return "\n".join([output or f"({HOOK_FILENAME} ran and printed nothing)", *failures])
