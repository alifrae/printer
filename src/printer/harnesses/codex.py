"""OpenAI Codex CLI agent harness."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from printer.agents.subagents.spec import SubagentSpec
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import OutputCapture
    from printer.support.credentials import Credentials
    from printer.support.sandbox import Spawn

import jwt
import structlog
import tomli_w
from pydantic import BaseModel, ValidationError

from printer.config import sanitized_env
from printer.harnesses.base import (
    STALL_TIMEOUT,
    AgentResult,
    CompletionResult,
    EventSink,
    UsageCapture,
    emit_summary,
    extract_text_content,
    resolve_workspace,
)
from printer.harnesses.models import OPENAI_WEB_SEARCH_TOOL
from printer.harnesses.openai_common import estimate_openai_cost, openai_web_search_text
from printer.mcp.middleware.submit_schema import report_schema
from printer.mcp.run_context import McpConfig
from printer.support.codex_auth import last_refresh, refreshed_in_the_future
from printer.support.paths import CODEX_RUNS_DIR, atomic_write_bytes, codex_auth_path, read_beneath
from printer.support.text import truncate
from printer.support.types import AgentErrorType, ToolAccess
from printer.support.utils import error_text
from printer.tracking.models import (
    ErrorEvent,
    TextEvent,
    ThinkingEvent,
    ToolCallEvent,
    ToolErrorEvent,
    ToolResultEvent,
)

logger = structlog.get_logger()


def _extract_text(item: dict[str, Any]) -> str:
    """Extract text from a Codex item (flat text or content blocks)."""
    text: str = item.get("text", "")
    if not text:
        for block in item.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                text = str(block.get("text", ""))
    return text


def _extract_tool_identity(item: dict[str, Any]) -> tuple[str, str]:
    """Extract (tool_name, call_id) from a Codex tool call item."""
    name: str = item.get("tool") or item.get("name", "unknown")
    call_id: str = item.get("id") or item.get("call_id", "")
    return name, call_id


def _openai_strict_required(schema: dict[str, Any]) -> None:
    """Enforce OpenAI strict mode: all properties required, no extras allowed.

    Strict mode demands every object declare all its properties in ``required``
    and set ``additionalProperties: false``. Optionality is expressed via
    null union types, not by omitting from ``required``. ``$ref`` nodes must
    appear alone — any sibling keys (description, title) get stripped.
    Mutates *schema* in place, recursing into ``$defs``, ``anyOf``, ``oneOf``,
    ``allOf``, ``items``, and nested ``properties``.
    """
    if "$ref" in schema:
        for key in list(schema):
            if key != "$ref":
                del schema[key]
        return
    if "properties" in schema:
        schema["required"] = list(schema["properties"].keys())
        schema["additionalProperties"] = False
        for prop in schema["properties"].values():
            if isinstance(prop, dict):
                _openai_strict_required(prop)
    for key in ("anyOf", "oneOf", "allOf"):
        for variant in schema.get(key, []):
            if isinstance(variant, dict):
                _openai_strict_required(variant)
    items = schema.get("items")
    if isinstance(items, dict):
        _openai_strict_required(items)
    for defn in schema.get("$defs", {}).values():
        if isinstance(defn, dict):
            _openai_strict_required(defn)


def _read_run_file(config_dir: Path, name: str) -> bytes:
    """A file the codex run wrote into its config dir (the agent can write there)."""
    return read_beneath(config_dir, config_dir / name, _RUN_FILE_MAX_BYTES)


def _read_structured_output(
    config_dir: Path,
    model_cls: type[BaseModel],
    log: structlog.stdlib.BoundLogger,
) -> BaseModel | None:
    """Read and parse the run's structured output file, returning None on failure."""
    try:
        raw = _read_run_file(config_dir, _OUTPUT_FILE).decode().strip()
    except FileNotFoundError:
        log.debug("no_structured_output_file")
        return None
    except (OSError, UnicodeDecodeError) as e:
        log.warning("structured_output_read_failed", error=error_text(e))
        return None
    if not raw:
        return None
    try:
        return model_cls.model_validate_json(raw)
    except ValidationError as e:
        log.warning("structured_output_parse_failed", error=error_text(e))
        return None


# Codex 0.155+ writes "You\u2019ve hit…" (typographic apostrophe), so match past it.
_USAGE_LIMIT_MARKER = "hit your usage limit"
# What codex reports when its access token expired and no refresh succeeds.
_AUTH_FAILURE_MARKER = "access token could not be refreshed"

# ``item.started`` types that are pure output. Everything else counts toward
# ``tool_uses`` — over-counting is safe, while an under-count could report a run
# with side effects as one that never acted.
_NON_TOOL_ITEM_TYPES = frozenset({"agent_message", "reasoning", "todo_list", "error"})

_OUTPUT_FILE = "output.json"
_RUN_FILE_MAX_BYTES = 1024 * 1024

# The workspace and HOME are agent-writable: load no AGENTS.md or skills from them,
# only the instructions Printer passes.
_NO_DISK_INSTRUCTIONS: dict[str, object] = {
    "project_doc_max_bytes": 0,
    "skills": {"include_instructions": False},
}
# Tools the sign-in's ChatGPT account serves (its apps, plugins and image generation)
# act outside Printer's tool server and its checks.
_NO_ACCOUNT_TOOLS = {"apps": False, "plugins": False, "image_generation": False}


# How long a stopping codex gets to exit after SIGTERM, and then after SIGKILL.
_STOP_GRACE_SECONDS = 5.0


@dataclass
class _CodexStreamState:
    """Per-run mutable state for accumulating JSON streaming events."""

    tool_uses: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    num_turns: int = 0
    event_counts: dict[str, int] = field(default_factory=dict)
    # Set when codex reports a ChatGPT usage-cap rate limit via turn.failed;
    # surfaced as AgentResult.error_type='rate_limit' so the orchestrator
    # backs off for the cap-reset window instead of burning the failure budget.
    rate_limit_message: str | None = None
    # Set when codex reports it can't refresh its access token.
    auth_failed: bool = False
    # Set when the event stream went quiet past STALL_TIMEOUT — surfaced as
    # error_type='stall' so failures stay diagnosable, as the custom harness does.
    stalled: bool = False


def _copy_codex_auth(dest: Path) -> float | None:
    """Copy shared auth.json into ``dest``. Returns its mtime as a writeback baseline."""
    real_auth = codex_auth_path()
    try:
        source_mtime = real_auth.stat().st_mtime
    except FileNotFoundError:
        return None
    shutil.copy2(real_auth, dest / "auth.json")
    return source_mtime


# Serializes writebacks within the orchestrator process so two concurrent
# codex runs that both refreshed the OAuth token don't race on the shared file.
_AUTH_WRITEBACK_LOCK = asyncio.Lock()


def _access_token_expired(config_dir: Path) -> bool:
    """Whether a run's auth file still holds an expired access token — the run
    needed a refresh and none succeeded."""
    try:
        tokens = json.loads(_read_run_file(config_dir, "auth.json")).get("tokens")
    except OSError, ValueError, AttributeError:
        return False
    if not isinstance(tokens, dict):
        return False
    try:
        # Only the expiry is read; OpenAI verifies the token itself.
        claims = jwt.decode(
            str(tokens.get("access_token", "")), options={"verify_signature": False}
        )
    except jwt.PyJWTError:
        return False
    exp = claims.get("exp")
    return isinstance(exp, int | float) and exp <= time.time()


def _parse_codex_auth(read: Callable[[], bytes]) -> dict[str, Any] | None:
    """Load and validate a codex auth.json from ``read``. Returns None on any problem."""
    try:
        data = json.loads(read())
    except OSError, ValueError:
        return None
    if not isinstance(data, dict):
        return None
    tokens = data.get("tokens")
    if not isinstance(tokens, dict) or not tokens.get("refresh_token"):
        return None
    return data


async def _writeback_codex_auth(tempdir: Path, baseline_mtime: float | None) -> None:
    """Persist token rotations from a codex run's tempdir back to the shared auth.json.

    The codex CLI rotates the refresh_token on every refresh; without this
    writeback the rotation dies with the tempdir and the next run replays a
    consumed token (refresh_token_reused 401s). Best-effort — failures are
    logged so they don't mask the run's actual result.
    """
    if baseline_mtime is None:
        return
    try:
        local_auth = tempdir / "auth.json"
        try:
            local_mtime = local_auth.stat().st_mtime
        except OSError:
            return
        if local_mtime <= baseline_mtime:
            return
        local_data = _parse_codex_auth(lambda: _read_run_file(tempdir, "auth.json"))
        if local_data is None:
            logger.warning("codex_auth_writeback_skipped_malformed", path=str(local_auth))
            return
        local_refreshed = last_refresh(local_data)
        # A run writes its copy, so what's logged from it is bounded.
        logged_refresh = truncate(str(local_data.get("last_refresh")), 40)
        if local_refreshed is None or refreshed_in_the_future(local_refreshed):
            # A time past the clock would outrank every real one.
            logger.warning("codex_auth_writeback_skipped_refresh_time", last_refresh=logged_refresh)
            return

        shared_path = codex_auth_path()
        async with _AUTH_WRITEBACK_LOCK:
            shared_data = _parse_codex_auth(shared_path.read_bytes)
            shared_refreshed = last_refresh(shared_data) if shared_data else None
            if (
                shared_refreshed is not None
                and not refreshed_in_the_future(shared_refreshed)
                and shared_refreshed >= local_refreshed
            ):
                return
            # The run writes its copy, so this only stops a naive account swap.
            account = local_data["tokens"].get("account_id")
            if shared_data and shared_data["tokens"].get("account_id") != account:
                logger.warning("codex_auth_writeback_skipped_other_account")
                return
            shared_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(shared_path, json.dumps(local_data, indent=2).encode("utf-8"))
            logger.info("codex_auth_writeback", last_refresh=logged_refresh)
    except OSError as e:
        logger.warning("codex_auth_writeback_failed", error=error_text(e))


def build_config_toml(
    model: str,
    mcp_config: McpConfig,
    *,
    instructions_path: Path | None = None,
    tool_access: ToolAccess = ToolAccess.RESTRICTED,
    effort: str = "xhigh",
    native_web_search: bool = True,
) -> tuple[str, dict[str, str]]:
    """Build a Codex config.toml string with MCP server configuration.

    Returns (toml_content, extra_env_for_subprocess) — extra_env contains
    the bearer token env var if present in MCP headers.
    """
    match tool_access:
        case ToolAccess.UNRESTRICTED:
            sandbox = "danger-full-access"
        case ToolAccess.RESTRICTED | ToolAccess.READ_ONLY:
            sandbox = "read-only"
        case _:
            raise ValueError(f"Unknown tool access: {tool_access}")
    config: dict[str, object] = {
        "model": model,
        "approval_policy": "never",
        "sandbox_mode": sandbox,
        "web_search": "live" if native_web_search else "disabled",
        "model_reasoning_effort": effort,
        "model_reasoning_summary": "auto",
        "analytics": {"enabled": False},
        "features": _NO_ACCOUNT_TOOLS,
        **_NO_DISK_INSTRUCTIONS,
    }

    # Replaces Codex's built-in coding-agent base system prompt.
    if instructions_path is not None:
        config["model_instructions_file"] = str(instructions_path)

    extra_env: dict[str, str] = {}
    servers = mcp_config.servers_dict()
    if servers:
        mcp_servers_config: dict[str, Any] = {}
        for name, cfg in servers.items():
            auth_header = cfg.get("headers", {}).get("Authorization", "")
            token = auth_header.removeprefix("Bearer ").strip()
            env_var = f"PRINTER_MCP_TOKEN_{name.upper()}"
            if token:
                extra_env[env_var] = token
            mcp_servers_config[name] = {
                "url": cfg["url"],
                "bearer_token_env_var": env_var,
                "required": True,
            }
        config["mcp_servers"] = mcp_servers_config

    return tomli_w.dumps(config), extra_env


class CodexHarness:
    """Runs agent sessions via the OpenAI Codex CLI (`codex exec`)."""

    def __init__(
        self, model: str | None = None, effort: str | None = None, *, native_web_search: bool = True
    ) -> None:
        from printer.support.model_config import resolve_model
        from printer.support.types import AgentHarnessType, AgentRole

        default_model, default_effort = resolve_model(AgentRole.AGENT, AgentHarnessType.CODEX)
        self.harness_type = AgentHarnessType.CODEX
        self.credentials: Credentials | None = None  # takes no sign-ins
        self.model = model or default_model
        self.effort = effort or default_effort
        self._native_web_search = native_web_search
        self._log = logger.bind(component="codex_harness")

    async def run(
        self,
        prompt: str,
        mcp_config: McpConfig,
        session_id: str,
        *,
        spawn: Spawn,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        timeout: float | None = None,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[SubagentSpec] = (),
        workspace: Path | None = None,
        output_capture: OutputCapture | None = None,
        notices: RunNotices | None = None,
        usage_capture: UsageCapture | None = None,
    ) -> AgentResult:
        """Launch a Codex CLI session with MCP tools."""
        # Anchor under CODEX_RUNS_DIR — codex 0.130+ refuses /tmp.
        CODEX_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="printer-codex-", dir=CODEX_RUNS_DIR)
        spawn = spawn.with_rw(Path(tmp_dir))

        try:
            return await self._run_with_config(
                prompt,
                mcp_config,
                tmp_dir,
                session_id,
                spawn=spawn,
                tool_access=tool_access,
                output=output,
                timeout=timeout,
                system_prompt=system_prompt,
                output_model=output_model,
                subagents=subagents,
                workspace=workspace,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def _run_with_config(
        self,
        prompt: str,
        mcp_config: McpConfig,
        config_dir: str,
        session_id: str,
        *,
        spawn: Spawn,
        tool_access: ToolAccess = ToolAccess.RESTRICTED,
        output: EventSink,
        timeout: float | None = None,
        system_prompt: str = "",
        output_model: type[BaseModel] | None = None,
        subagents: Sequence[SubagentSpec] = (),
        workspace: Path | None = None,
    ) -> AgentResult:
        """Write config and execute the Codex CLI."""
        config_dir_path = Path(config_dir)
        run_workspace = resolve_workspace(session_id, workspace)

        instructions_path: Path | None = None
        if system_prompt:
            instructions_path = (config_dir_path / "system_prompt.md").resolve()
            instructions_path.write_text(system_prompt)

        config_content, mcp_env = build_config_toml(
            self.model,
            mcp_config,
            instructions_path=instructions_path,
            tool_access=tool_access,
            effort=self.effort,
            native_web_search=self._native_web_search,
        )
        (config_dir_path / "config.toml").write_text(config_content)

        auth_baseline_mtime = _copy_codex_auth(config_dir_path)

        from printer.agents.subagents.adapters import seed_codex_subagents

        seed_codex_subagents(
            config_dir_path, subagents, mcp_url=mcp_config.trading_url, mcp_env=mcp_env
        )

        # Write JSON schema for structured output (OpenAI strict mode compatible);
        # a raw-text run (no model) asks for none.
        schema_args: list[str] = []
        if output_model is not None:
            schema = report_schema(
                output_model, unrestricted=tool_access is ToolAccess.UNRESTRICTED
            )
            _openai_strict_required(schema)
            schema_path = config_dir_path / "schema.json"
            schema_path.write_text(json.dumps(schema))
            schema_args = ["--output-schema", str(schema_path)]

        # Output file for the final message
        output_path = config_dir_path / _OUTPUT_FILE

        cmd = [
            "codex",
            "exec",
            "-",
            "--model",
            self.model,
            "--json",
            "--skip-git-repo-check",
            *schema_args,
            "--output-last-message",
            str(output_path),
            "--ephemeral",
        ]

        argv, spawn_env = spawn.command(cmd)
        env = sanitized_env(
            {**mcp_env, **mcp_config.env_vars(), "CODEX_HOME": config_dir, **spawn_env}
        )

        self._log.info(
            "launching_agent",
            model=self.model,
            prompt_length=len(prompt),
            codex_home=config_dir,
        )

        start_time = time.monotonic()
        try:
            result_output, error, exit_code, stream_state = await self._run_json_streaming(
                argv,
                env,
                prompt,
                cwd=run_workspace,
                timeout=timeout,
                output=output,
            )
            duration_ms = int((time.monotonic() - start_time) * 1000)

            if stream_state.event_counts:
                self._log.info(
                    "streaming_summary",
                    events=stream_state.event_counts,
                    has_output=bool(result_output),
                )

            structured_output = (
                _read_structured_output(config_dir_path, output_model, self._log)
                if output_model is not None
                else None
            )

            metadata: dict[str, str] = {"model": self.model}
            if stream_state.total_input_tokens > 0:
                metadata["input_tokens"] = str(stream_state.total_input_tokens)
            if stream_state.total_output_tokens > 0:
                metadata["output_tokens"] = str(stream_state.total_output_tokens)
            if stream_state.total_cached_input_tokens > 0:
                metadata["cache_read_input_tokens"] = str(stream_state.total_cached_input_tokens)
            cost = estimate_openai_cost(
                self.model,
                input_tokens=stream_state.total_input_tokens,
                output_tokens=stream_state.total_output_tokens,
                cached_input_tokens=stream_state.total_cached_input_tokens,
            )
            if cost is not None:
                metadata["cost_usd"] = str(cost)

            if exit_code != 0:
                # Log full command and config for reproducibility. The config as
                # written, not re-read: the agent can replace the file.
                self._log.error(
                    "agent_failed",
                    exit_code=exit_code,
                    error=error[:500],
                    command=" ".join(cmd),
                    config_toml=config_content[:3000],
                )
            else:
                self._log.info(
                    "agent_completed",
                    input_tokens=stream_state.total_input_tokens,
                    output_tokens=stream_state.total_output_tokens,
                )

            await emit_summary(
                output.emit,
                duration_ms=duration_ms,
                input_tokens=stream_state.total_input_tokens,
                output_tokens=stream_state.total_output_tokens,
                num_turns=stream_state.num_turns,
            )

            # Replace `error` (stderr tail) with the cap text so the auto-stop
            # alert shows the real cause instead of unrelated startup warnings.
            error_type = ""
            if stream_state.rate_limit_message:
                error_type = AgentErrorType.RATE_LIMIT
                error = stream_state.rate_limit_message
            elif exit_code != 0 and (
                _AUTH_FAILURE_MARKER in error
                or stream_state.auth_failed
                or _access_token_expired(config_dir_path)
            ):
                error_type = AgentErrorType.AUTH
            elif stream_state.stalled:
                error_type = AgentErrorType.STALL
            elif exit_code == 0 and output_model is not None and structured_output is None:
                self._log.warning("codex_missing_output", model=self.model)
                exit_code = 1
                error = "Agent ended without a valid report"
                error_type = AgentErrorType.MISSING_OUTPUT

            return AgentResult(
                output=result_output,
                exit_code=exit_code,
                error=error,
                error_type=error_type,
                metadata=metadata,
                structured_output=structured_output,
                tool_uses=stream_state.tool_uses,
            )

        except TimeoutError:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            msg = f"Agent timed out after {timeout}s"
            self._log.error("agent_timeout", timeout=timeout, duration_ms=duration_ms)
            return AgentResult(output="", exit_code=1, error=msg, error_type=AgentErrorType.TIMEOUT)
        except FileNotFoundError:
            msg = "Codex CLI not found. Install it: npm install -g @openai/codex"
            self._log.error("codex_not_found")
            return AgentResult(output="", exit_code=1, error=msg, error_type=AgentErrorType.CONFIG)
        except OSError as e:
            msg = f"Agent subprocess failed: {e}"
            self._log.error("agent_subprocess_error", error=error_text(e))
            return AgentResult(output="", exit_code=1, error=msg, error_type=AgentErrorType.CONFIG)
        finally:
            await _writeback_codex_auth(config_dir_path, auth_baseline_mtime)

    async def aclose(self) -> None:
        """No-op: codex spawns a fresh CLI subprocess per run."""

    async def complete(
        self,
        prompt: str,
        *,
        spawn: Spawn,
        timeout: float = 60,
    ) -> CompletionResult:
        """One-shot completion via Codex CLI — no tools, no MCP.

        Captures token usage and its list-price cost estimate, as ``run`` does.
        """
        CODEX_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="printer-codex-complete-", dir=CODEX_RUNS_DIR)
        auth_baseline_mtime: float | None = None
        try:
            config_dir_path = Path(tmp_dir)

            # Minimal config — no MCP, no structured output, no shell and no search: a
            # completion answers from its prompt, which can carry an untrusted page; a
            # read-only shell still reads any file, and a query can carry text out.
            config: dict[str, object] = {
                "model": self.model,
                "approval_policy": "never",
                "sandbox_mode": "read-only",
                "web_search": "disabled",
                "model_reasoning_effort": self.effort,
                "analytics": {"enabled": False},
                "features": {"shell_tool": False, **_NO_ACCOUNT_TOOLS},
                **_NO_DISK_INSTRUCTIONS,
            }
            (config_dir_path / "config.toml").write_text(tomli_w.dumps(config))

            auth_baseline_mtime = _copy_codex_auth(config_dir_path)

            argv, spawn_env = spawn.with_rw(config_dir_path).command(
                ["codex", "exec", "-", "--model", self.model, "--json", "--ephemeral",
                 "--skip-git-repo-check"]
            )  # fmt: skip
            env = sanitized_env({"CODEX_HOME": tmp_dir, **spawn_env})

            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(prompt.encode()),
                    timeout=timeout,
                )
            except TimeoutError:
                raise TimeoutError(f"No answer within {timeout:.1f}s") from None
            finally:
                await self._stop(process)

            # Parse JSON lines for agent_message text, token usage, and a failed turn's reason.
            output_chunks: list[str] = []
            turn_failure: str | None = None
            input_tokens = 0
            output_tokens = 0
            cached_input_tokens = 0
            for line in stdout.decode("utf-8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                etype = event.get("type")
                if etype == "item.completed":
                    item = event.get("item", {})
                    if item.get("type") == "agent_message":
                        text = _extract_text(item)
                        if text:
                            output_chunks.append(text)
                elif etype == "turn.completed":
                    usage = event.get("usage") or {}
                    input_tokens += usage.get("input_tokens") or 0
                    output_tokens += usage.get("output_tokens") or 0
                    cached_input_tokens += usage.get("cached_input_tokens") or 0
                elif etype == "turn.failed":
                    error = event.get("error")
                    turn_failure = (
                        str(error.get("message", error))
                        if isinstance(error, dict)
                        else str(error or "")
                    )
            # A failed turn's text is a preamble; a completed answer counts despite a
            # bad exit. Stderr carries unrelated startup warnings, so the turn's reason wins.
            if turn_failure is not None or (process.returncode != 0 and not output_chunks):
                reason = turn_failure or stderr.decode("utf-8", errors="replace").strip()[-500:]
                raise RuntimeError(f"codex exec exited {process.returncode}: {reason}")
            metadata: dict[str, str] = {}
            if input_tokens or output_tokens:
                metadata["input_tokens"] = str(input_tokens)
                metadata["output_tokens"] = str(output_tokens)
                if cached_input_tokens > 0:
                    metadata["cache_read_input_tokens"] = str(cached_input_tokens)
                cost = estimate_openai_cost(
                    self.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_input_tokens=cached_input_tokens,
                )
                if cost is not None:
                    metadata["cost_usd"] = str(cost)
            return CompletionResult(text="".join(output_chunks), metadata=metadata)
        finally:
            await _writeback_codex_auth(Path(tmp_dir), auth_baseline_mtime)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def _run_json_streaming(
        self,
        cmd: list[str],
        env: dict[str, str],
        prompt: str,
        *,
        cwd: Path | None = None,
        timeout: float | None = None,
        output: EventSink,
    ) -> tuple[str, str, int, _CodexStreamState]:
        """Run subprocess with ``prompt`` on its stdin, and parse JSON Lines events from
        stdout."""
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=str(cwd) if cwd else None,
            limit=1024 * 1024,  # 1MB line buffer (default 64KB too small for large JSON events)
        )

        state = _CodexStreamState()
        output_chunks: list[str] = []
        stalled = False

        async def _read_stdout() -> None:
            nonlocal stalled
            if process.stdout is None:
                raise RuntimeError("subprocess stdout pipe not available")
            loop = asyncio.get_running_loop()
            try:
                async with asyncio.timeout(STALL_TIMEOUT) as stall_cm:
                    while True:
                        try:
                            raw_line = await process.stdout.readline()
                        except ValueError:
                            # An event past the line buffer; the reader has dropped it.
                            self._log.warning("oversized_json_line_skipped")
                            continue
                        if not raw_line:
                            break
                        stall_cm.reschedule(loop.time() + STALL_TIMEOUT)
                        line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            self._log.debug("malformed_json_line", line=line[:200])
                            continue
                        await self._handle_json_event(event, output, state, output_chunks)
            except TimeoutError:
                if stall_cm.expired():
                    stalled = True
                    self._log.error("agent_stall_timeout", stall_seconds=STALL_TIMEOUT)
                    if output_chunks:
                        msg = f"No events for {int(STALL_TIMEOUT)}s — partial output above"
                        await output.emit(TextEvent(content=msg))
                raise

        async def _read_stderr() -> str:
            if process.stderr is None:
                raise RuntimeError("subprocess stderr pipe not available")
            chunks: list[str] = []
            async for raw_line in process.stderr:
                text = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                if text:
                    chunks.append(text)
                    self._log.debug("codex_stderr", line=text)
            return "\n".join(chunks)

        async def _write_prompt() -> None:
            if process.stdin is None:
                raise RuntimeError("subprocess stdin pipe not available")
            # A child that exits unread (a refusal) must still leave its stderr to report.
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                process.stdin.write(prompt.encode())
                await process.stdin.drain()
            process.stdin.close()

        try:
            _, _, stderr_text = await asyncio.wait_for(
                asyncio.gather(_write_prompt(), _read_stdout(), _read_stderr()),
                timeout=timeout,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=10.0)
            except TimeoutError:
                await self._stop(process)
        except BaseException:
            await self._stop(process)
            if stalled:
                # Return partial output instead of losing it
                partial = "".join(output_chunks)
                state.stalled = True
                return partial, f"Agent stalled — no events for {int(STALL_TIMEOUT)}s", 1, state
            raise

        exit_code = process.returncode if process.returncode is not None else 1
        if exit_code != 0 and stderr_text:
            self._log.warning("codex_stderr", exit_code=exit_code, stderr=stderr_text[:2000])

        return "".join(output_chunks), stderr_text, exit_code, state

    async def _stop(self, process: asyncio.subprocess.Process) -> None:
        """Terminate a still-running ``codex exec``, killing it if it lingers or
        the wait is cancelled; a cancel still propagates."""
        if process.returncode is not None:
            return
        process.terminate()
        try:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=_STOP_GRACE_SECONDS)
        finally:
            if process.returncode is None:
                process.kill()
                try:
                    await asyncio.wait_for(process.wait(), timeout=_STOP_GRACE_SECONDS)
                except TimeoutError:
                    self._log.warning("kill_timeout")

    async def _handle_json_event(
        self,
        event: dict[str, Any],
        sink: EventSink,
        state: _CodexStreamState,
        output_chunks: list[str],
    ) -> None:
        """Dispatch a single JSON streaming event."""
        codex_event_type = event.get("type", "")
        state.event_counts[codex_event_type] = state.event_counts.get(codex_event_type, 0) + 1

        match codex_event_type:
            case "thread.started":
                pass  # each run is a thread of its own, with nothing to record

            case "turn.completed":
                state.num_turns += 1
                usage = event.get("usage", {})
                # Keys live-verified on codex-cli 0.144; cached is a subset of
                # input. Values are thread-CUMULATIVE: no per-request context
                # high-water mark can be derived.
                state.total_input_tokens += usage.get("input_tokens", 0)
                state.total_output_tokens += usage.get("output_tokens", 0)
                state.total_cached_input_tokens += usage.get("cached_input_tokens", 0)

            case "item.started":
                item = event.get("item", {})
                item_type = item.get("type", "")
                if item_type not in _NON_TOOL_ITEM_TYPES:
                    state.tool_uses += 1

                if item_type in ("mcp_tool_call", "function_call"):
                    tool_name, call_id = _extract_tool_identity(item)
                    self._log.info("tool_call_starting", tool=tool_name)
                    args = item.get("arguments")
                    args_text = (json.dumps(args) + "\n") if args else ""
                    await sink.emit(
                        ToolCallEvent(tool_name=tool_name, tool_call_id=call_id, content=args_text)
                    )
                # ``reasoning`` items emit on ``item.completed`` — start is just a signal.

            case "item.completed":
                item = event.get("item", {})
                item_type = item.get("type", "")

                if item_type == "agent_message":
                    text = _extract_text(item)
                    if text:
                        output_chunks.append(text)
                        await sink.emit(TextEvent(content=text))
                elif item_type in ("mcp_tool_call", "function_call"):
                    # Parallel calls complete out of order, so each result
                    # carries its own item's identity.
                    tool_name, call_id = _extract_tool_identity(item)
                    error_obj = item.get("error")
                    is_error = (error_obj is not None and error_obj != "") or item.get(
                        "is_error", False
                    )
                    self._log.info("tool_call_completed", tool=tool_name, is_error=is_error)
                    output_val = ""
                    if is_error and isinstance(error_obj, dict):
                        output_val = error_obj.get("message", str(error_obj))
                    else:
                        result_obj = item.get("result")
                        if isinstance(result_obj, dict):
                            content = result_obj.get("content", [])
                            output_val = (
                                extract_text_content(content)
                                if isinstance(content, list)
                                else str(content)
                            )
                        else:
                            output_val = str(item.get("output", ""))
                    if output_val:
                        result_cls = ToolErrorEvent if is_error else ToolResultEvent
                        await sink.emit(
                            result_cls(
                                tool_name=tool_name,
                                tool_call_id=call_id,
                                content=output_val,
                            )
                        )
                elif item_type == "web_search":
                    # Codex runs these itself; logged so the transcript shows the research.
                    call, result = openai_web_search_text(item, "Codex")
                    call_id = item.get("id", "")
                    await sink.emit(
                        ToolCallEvent(
                            tool_name=OPENAI_WEB_SEARCH_TOOL,
                            tool_call_id=call_id,
                            content=call + "\n",
                        )
                    )
                    await sink.emit(
                        ToolResultEvent(
                            tool_name=OPENAI_WEB_SEARCH_TOOL, tool_call_id=call_id, content=result
                        )
                    )
                elif item_type == "reasoning":
                    text = _extract_text(item) or item.get("summary", "")
                    if text:
                        await sink.emit(ThinkingEvent(content=text))

            case "turn.failed":
                error_info = event.get("error", {})
                error_msg = (
                    error_info.get("message", str(error_info))
                    if isinstance(error_info, dict)
                    else str(error_info)
                )
                if _USAGE_LIMIT_MARKER in error_msg:
                    state.rate_limit_message = error_msg
                state.auth_failed |= _AUTH_FAILURE_MARKER in error_msg
                self._log.error("turn_failed", error=error_msg)
                await sink.emit(ErrorEvent(content=f"Turn failed: {error_msg}"))

            case "error":
                error_msg = event.get("message", str(event))
                state.auth_failed |= _AUTH_FAILURE_MARKER in error_msg
                self._log.error("codex_error_event", error=error_msg)
                await sink.emit(ErrorEvent(content=error_msg))

            case _:
                self._log.debug("unhandled_codex_event", event_type=codex_event_type)
