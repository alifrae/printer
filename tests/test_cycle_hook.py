"""Tests for the agent-authored cycle-start hook runner."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from printer.config import Settings
from printer.core import cycle_hook
from printer.core.cycle_hook import HOOK_FILENAME, CycleHookResult, ScriptRun, run_cycle_start_hook
from printer.core.strategy import Strategy, load_strategy
from printer.mcp.auth import compute_run_context_tools
from printer.mcp.run_context import build_hook_context
from printer.prompts.system_rules import HOOK_OUTPUT_MAX_CHARS
from printer.support.paths import SCRIPT_FAILURE_PREFIX
from printer.support.proc import CappedProcOutput
from printer.support.sandbox import Spawn
from printer.support.types import AgentHarnessType, AgentRole
from printer.tracking.models import AgentRunRow
from printer.tracking.store import TrackingStore
from tests.helpers import make_populated_registry, make_settings, make_strategy

_MCP_URL = "http://localhost:9999/mcp"


def _write_hook(workspace: Path, body: str) -> None:
    (workspace / HOOK_FILENAME).write_text(body)


async def _run(
    workspace: Path,
    registry: MagicMock,
    store: TrackingStore,
    *,
    strategy: Strategy | None = None,
    session_id: str = "sess-1",
    settings: Settings | None = None,
) -> CycleHookResult | None:
    return await run_cycle_start_hook(
        workspace,
        strategy or make_strategy(),
        session_id,
        registry,
        _MCP_URL,
        settings or make_settings(unrestricted=True),
        store,
    )


async def _text(workspace: Path, registry: MagicMock, store: TrackingStore) -> str:
    """Run the hook and return its prompt text, asserting it ran."""
    result = await _run(workspace, registry, store)
    assert result is not None
    return result.text


async def _hook_run(store: TrackingStore, result: CycleHookResult | None) -> AgentRunRow:
    """Fetch the agent_runs row for a hook result, asserting both exist."""
    assert result is not None
    run = await store.get_agent_run(result.run_id)
    assert run is not None
    return run


class TestRunCycleStartHook:
    @pytest.fixture
    def registry(self) -> MagicMock:
        reg = MagicMock()
        reg.register.return_value = "test-token"
        return reg

    async def test_missing_file_returns_none(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        assert await _run(tmp_path, registry, tracking_store) is None
        registry.register.assert_not_called()
        assert await tracking_store.list_agent_runs(agent_types=[AgentRole.HOOK]) == []

    async def test_restricted_returns_none(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("hi")')
        assert await _run(tmp_path, registry, tracking_store, settings=make_settings()) is None
        registry.register.assert_not_called()

    async def test_scripted_harness_returns_none(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("hi")')
        strategy = make_strategy(
            harness="scripted",
            script_class="printer.scripted.dollar_cost_average:DollarCostAverage",
            config={"symbol": "SPY", "amount": 100, "interval_days": 7},
        )
        assert await _run(tmp_path, registry, tracking_store, strategy=strategy) is None

    async def test_missing_session_returns_none(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("hi")')
        assert await _run(tmp_path, registry, tracking_store, session_id="") is None

    async def test_stdout_returned(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("SPY screen: 3 names flagged")')
        assert await _text(tmp_path, registry, tracking_store) == "SPY screen: 3 names flagged"
        registry.deregister.assert_called_once_with("test-token")

    async def test_success_records_completed_run(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("ok")')
        run = await _hook_run(tracking_store, await _run(tmp_path, registry, tracking_store))
        assert run["agent_type"] == "hook"
        assert run["session_id"] == "sess-1"
        assert run["cycle_id"] is None
        assert run["status"] == "completed"
        assert run["error"] is None
        assert run["result_json"] is not None
        assert json.loads(run["result_json"])["exit_code"] == 0

    async def test_nonzero_exit_records_failed_run(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, "import sys\nsys.exit(3)")
        run = await _hook_run(tracking_store, await _run(tmp_path, registry, tracking_store))
        assert run["status"] == "failed"
        assert run["error"] == "exited 3"

    async def test_a_refused_hook_records_the_shims_line(
        self,
        tmp_path: Path,
        registry: MagicMock,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The hook runs through its spawn; a refusal says why in the run's error."""
        _write_hook(tmp_path, "print('ran')")
        refused = Spawn(confined=True, rw=(tmp_path / "missing",))
        monkeypatch.setattr("printer.core.cycle_hook.agent_spawn", lambda *_, **__: refused)
        run = await _hook_run(tracking_store, await _run(tmp_path, registry, tracking_store))
        exited, refusal = str(run["error"]).splitlines()
        assert exited == "exited 126"
        assert refusal.startswith("landlock: ")

    async def test_cwd_is_workspace(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        (tmp_path / "data.txt").write_text("42")
        _write_hook(tmp_path, 'print(open("data.txt").read())')
        assert await _text(tmp_path, registry, tracking_store) == "42"

    async def test_empty_stdout_says_so(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, "pass")
        assert (
            await _text(tmp_path, registry, tracking_store)
            == f"({HOOK_FILENAME} ran and printed nothing)"
        )

    async def test_output_char_capped_with_marker(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("x" * 20_000)')
        text = await _text(tmp_path, registry, tracking_store)
        assert len(text) == HOOK_OUTPUT_MAX_CHARS
        assert text.endswith("[output truncated at 16000 chars]")

    async def test_byte_overflow_kills_process(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        # Way past the 64 KiB stdout drain cap — the runner kills the process
        # rather than reading an unbounded pipe.
        _write_hook(tmp_path, 'print("y" * 500_000)')
        text = await _text(tmp_path, registry, tracking_store)
        assert "[output truncated at 16000 chars]" in text
        assert "[stdout exceeded 65536 bytes — process killed]" in text
        assert f"[{HOOK_FILENAME} exited -9]" in text

    async def test_stderr_overflow_notes_cap_kill(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(
            tmp_path,
            'import sys\nprint("small out", flush=True)\nsys.stderr.write("e" * 500_000)\n',
        )
        text = await _text(tmp_path, registry, tracking_store)
        assert "small out" in text
        assert "[stderr exceeded 16384 bytes — process killed]" in text
        assert f"[{HOOK_FILENAME} exited -9]" in text

    async def test_success_path_kills_stragglers(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        # A detached child (redirected stdio, so the hook itself returns
        # instantly) must not outlive the hook run.
        _write_hook(
            tmp_path,
            "import subprocess\n"
            'subprocess.Popen(["/bin/sh", "-c", "sleep 0.3; touch late.txt"],'
            " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            'print("spawned")',
        )
        assert await _text(tmp_path, registry, tracking_store) == "spawned"
        await asyncio.sleep(0.5)
        assert not (tmp_path / "late.txt").exists()

    async def test_exited_leader_with_held_pipe_reports_background_child(
        self,
        tmp_path: Path,
        registry: MagicMock,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The script exits immediately but its child inherits the output pipes,
        # so EOF never arrives — the wait must be labeled as a lingering
        # background process, not a script timeout. The script itself
        # succeeded, so the run row stays completed. The run always waits out
        # the timeout; its margin covers interpreter startup under load.
        monkeypatch.setattr(cycle_hook, "_TIMEOUT_SECONDS", 3.0)
        _write_hook(
            tmp_path,
            "import subprocess\n"
            'subprocess.Popen(["/bin/sh", "-c", "sleep 30"])\n'
            'print("leader done")',
        )
        result = await _run(tmp_path, registry, tracking_store)
        assert result is not None
        assert "background process kept its output open" in result.text
        run = await _hook_run(tracking_store, result)
        assert run["status"] == "completed"

    async def test_nonzero_exit_shows_stderr_tail(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(
            tmp_path,
            "import sys\n"
            'print("partial output")\n'
            'print("boom traceback", file=sys.stderr)\n'
            "sys.exit(3)",
        )
        text = await _text(tmp_path, registry, tracking_store)
        assert "partial output" in text
        assert f"[{HOOK_FILENAME} exited 3]" in text
        assert "boom traceback" in text

    async def test_clean_exit_keeps_the_script_failure_count(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        """A screen whose tool calls partly failed still exits 0; the client's
        failure line is what tells the agent the screen is partial."""
        _write_hook(
            tmp_path,
            "import sys\n"
            'print("screen: 40 names")\n'
            'print("some library warning", file=sys.stderr)\n'
            f'print("{SCRIPT_FAILURE_PREFIX}12 of 40 tool calls failed (first: x)", '
            "file=sys.stderr)\n",
        )
        text = await _text(tmp_path, registry, tracking_store)
        assert text == (
            f"screen: 40 names\n{SCRIPT_FAILURE_PREFIX}12 of 40 tool calls failed (first: x)"
        )

    async def test_timeout_reports_and_kills(
        self,
        tmp_path: Path,
        registry: MagicMock,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(cycle_hook, "_TIMEOUT_SECONDS", 0.5)
        _write_hook(tmp_path, "import time\ntime.sleep(30)")
        result = await _run(tmp_path, registry, tracking_store)
        assert result is not None
        assert "timed out" in result.text
        assert "was killed" in result.text
        registry.deregister.assert_called_once_with("test-token")
        run = await _hook_run(tracking_store, result)
        assert run["status"] == "failed"
        assert run["error"] is not None
        assert "timed out" in run["error"]

    async def test_env_carries_hook_token_and_strips_secrets(
        self,
        tmp_path: Path,
        registry: MagicMock,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "leak-me")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "leak-me-too")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "operator-oauth")
        _write_hook(
            tmp_path,
            "import os\n"
            'print(os.environ["PRINTER_MCP_TOKEN"], os.environ["PRINTER_MCP_URL"])\n'
            "print(sorted(k for k in os.environ"
            ' if k in ("ANTHROPIC_API_KEY", "ALPACA_SECRET_KEY", "CLAUDE_CODE_OAUTH_TOKEN")))',
        )
        text = await _text(tmp_path, registry, tracking_store)
        assert "test-token http://localhost:9999/mcp" in text
        assert "[]" in text

    async def test_minted_context_is_readonly_scripted(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("hi")')
        result = await _run(tmp_path, registry, tracking_store)
        assert result is not None
        run_context = registry.register.call_args[0][0]
        assert run_context.read_only is True
        assert run_context.unrestricted is False
        assert run_context.harness is AgentHarnessType.SCRIPTED
        assert run_context.cycle_id is None
        assert run_context.session_id == "sess-1"
        assert run_context.role is AgentRole.HOOK
        # Same id as the agent_runs row — tool calls made by the hook
        # persist to the audit trail under it.
        assert run_context.run_id == result.run_id

    async def test_hook_sees_no_llm_spawner(self, tracking_store: TrackingStore) -> None:
        """Read-only hides run_agent from the hook, even for a scripted strategy,
        whose own agent sees it."""
        settings = make_settings()
        registry = await make_populated_registry(settings=settings, store=tracking_store)
        strategy = load_strategy("example-dollar-cost-average", settings.trading_mode)
        hook = build_hook_context(strategy, session_id="sess-1", settings=settings, run_id="r")
        main = replace(hook, read_only=False, role=AgentRole.AGENT)

        hook_tools = set(compute_run_context_tools(registry, hook, settings))
        assert "run_agent" not in hook_tools
        assert "run_agent" in compute_run_context_tools(registry, main, settings)

    async def test_runner_exception_is_fail_visible(
        self, tmp_path: Path, registry: MagicMock, tracking_store: TrackingStore
    ) -> None:
        _write_hook(tmp_path, 'print("hi")')
        with patch(
            "printer.core.cycle_hook.asyncio.create_subprocess_exec",
            side_effect=OSError("spawn failed"),
        ):
            result = await _run(tmp_path, registry, tracking_store)
        assert result is not None
        assert result.text.startswith(f"[{HOOK_FILENAME} failed to run:")
        assert "spawn failed" in result.text
        registry.deregister.assert_called_once_with("test-token")
        run = await _hook_run(tracking_store, result)
        assert run["status"] == "failed"
        assert run["error"] == "spawn failed"


def test_timed_out_output_keeps_overflow_markers() -> None:
    out = CappedProcOutput(
        stdout=b"",
        stderr=b"",
        stdout_over=True,
        stderr_over=False,
        timed_out=True,
        exited_before_timeout=True,
    )

    lines = cycle_hook._format(ScriptRun("partial", "", 0, out)).splitlines()

    assert lines[:2] == ["partial", "[stdout exceeded 65536 bytes — process killed]"]
    assert "background process kept its output open" in lines[2]
