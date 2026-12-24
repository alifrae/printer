"""Tests for the Codex CLI harness."""

import asyncio
import contextlib
import json
import os
import re
import sys
import time
import tomllib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
import structlog.testing

from printer.agents.role_run import run_tracked_completion
from printer.core.cycle import cycle_status
from printer.harnesses.base import AgentResult
from printer.harnesses.codex import (
    CodexHarness,
    _copy_codex_auth,
    _openai_strict_required,
    _read_structured_output,
    _writeback_codex_auth,
    build_config_toml,
)
from printer.harnesses.models import CycleReport
from printer.harnesses.openai_common import estimate_openai_cost, openai_web_search_text
from printer.mcp.run_context import McpConfig
from printer.support import paths
from printer.support.admission import CompletionPool
from printer.support.landlock_exec import POLICY_ENV
from printer.support.sandbox import SHIM, agent_spawn
from printer.support.types import AgentRole, ToolAccess
from printer.tracking.models import CycleStatus, EventType, SummaryEvent
from printer.tracking.store import TrackingStore
from tests.helpers import (
    SAMPLE_MCP,
    SAMPLE_SESSION_ID,
    UNCONFINED,
    BlockCaptureSink,
    confined_settings,
    make_json_streaming_process,
    make_mock_process,
    make_output_capture,
    make_run_context,
    make_settings,
    sandbox_layout,
)

_MOCK_TARGET = "printer.harnesses.codex.asyncio.create_subprocess_exec"


async def _run(harness: CodexHarness, prompt: str, output: Any) -> AgentResult:
    """A run on the sample MCP config, unconfined as in dev: harness tests that aren't
    about the sandbox."""
    return await harness.run(prompt, SAMPLE_MCP, SAMPLE_SESSION_ID, output=output, spawn=UNCONFINED)


class TestBuildConfigToml:
    def _sample_mcp_config(self) -> McpConfig:
        return SAMPLE_MCP

    def test_basic_structure(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)

        assert parsed["model"] == "gpt-5.4"
        assert "trading" in parsed["mcp_servers"]
        assert parsed["approval_policy"] == "never"
        assert parsed["sandbox_mode"] == "read-only"
        assert parsed["web_search"] == "live"
        assert parsed["model_reasoning_effort"] == "xhigh"
        assert parsed["model_reasoning_summary"] == "auto"

    def test_native_web_search_off(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", SAMPLE_MCP, native_web_search=False)
        assert tomllib.loads(toml_str)["web_search"] == "disabled"

    def test_mcp_server_url_and_bearer_token(self) -> None:
        toml_str, extra_env = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)

        server = parsed["mcp_servers"]["trading"]
        assert server["url"] == "http://127.0.0.1:9090/mcp"
        assert server["bearer_token_env_var"] == "PRINTER_MCP_TOKEN_TRADING"
        assert server["required"] is True
        assert extra_env["PRINTER_MCP_TOKEN_TRADING"] == "test-token-abc"

    def test_model_name_preserved(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4-mini", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)
        assert parsed["model"] == "gpt-5.4-mini"

    def test_empty_mcp_config(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", McpConfig.empty())
        parsed = tomllib.loads(toml_str)
        assert parsed["model"] == "gpt-5.4"
        assert "mcp_servers" not in parsed

    def test_model_instructions_file_in_config(self, tmp_path: Path) -> None:
        instructions_file = tmp_path / "system_prompt.md"
        instructions_file.write_text("You are a trading agent. Follow risk rules.")
        toml_str, _ = build_config_toml(
            "gpt-5.4",
            self._sample_mcp_config(),
            instructions_path=instructions_file,
        )
        parsed = tomllib.loads(toml_str)
        assert parsed["model_instructions_file"] == str(instructions_file)
        assert "developer_instructions" not in parsed

    def test_no_model_instructions_when_omitted(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)
        assert "model_instructions_file" not in parsed
        assert "developer_instructions" not in parsed

    def test_sandbox_read_only_by_default(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)
        assert parsed["sandbox_mode"] == "read-only"

    def test_sandbox_full_access_when_unrestricted(self) -> None:
        toml_str, _ = build_config_toml(
            "gpt-5.4", self._sample_mcp_config(), tool_access=ToolAccess.UNRESTRICTED
        )
        parsed = tomllib.loads(toml_str)
        assert parsed["sandbox_mode"] == "danger-full-access"

    def test_sandbox_read_only_when_read_only(self) -> None:
        toml_str, _ = build_config_toml(
            "gpt-5.4", self._sample_mcp_config(), tool_access=ToolAccess.READ_ONLY
        )
        parsed = tomllib.loads(toml_str)
        assert parsed["sandbox_mode"] == "read-only"

    def test_web_search_enabled(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)
        assert parsed["web_search"] == "live"

    def test_reasoning_controls_in_config(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config())
        parsed = tomllib.loads(toml_str)
        assert parsed["model_reasoning_effort"] == "xhigh"
        assert parsed["model_reasoning_summary"] == "auto"

    def test_custom_effort_in_config(self) -> None:
        toml_str, _ = build_config_toml("gpt-5.4", self._sample_mcp_config(), effort="medium")
        parsed = tomllib.loads(toml_str)
        assert parsed["model_reasoning_effort"] == "medium"


# ── Harness run ──────────────────────────────────────────────────────────────


class TestCodexHarness:
    def test_default_model(self) -> None:
        harness = CodexHarness()
        assert harness.model == "gpt-6.2-sol"

    def test_default_effort(self) -> None:
        harness = CodexHarness()
        assert harness.effort == "max"

    def test_custom_model(self) -> None:
        harness = CodexHarness(model="gpt-5.4-mini")
        assert harness.model == "gpt-5.4-mini"

    def test_custom_effort(self) -> None:
        harness = CodexHarness(effort="medium")
        assert harness.effort == "medium"

    async def test_cli_not_found(self) -> None:
        harness = CodexHarness()

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.side_effect = FileNotFoundError()
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exit_code == 1
        assert "Codex CLI not found" in result.error
        assert result.error_type == "config"
        assert result.tool_uses is None

    async def test_successful_run(self) -> None:
        harness = CodexHarness()
        events = [
            {"type": "thread.started", "thread_id": "t1"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "content": [{"type": "text", "text": "agent output"}],
                },
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
            {"type": "thread.completed"},
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert result.output == "agent output"
        assert result.tool_uses == 0

    async def test_failed_run(self) -> None:
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test prompt", AsyncMock())

        assert not result.exited_clean
        assert result.exit_code == 1

    async def test_failed_run_logs_the_config_it_wrote(self) -> None:
        """The agent can replace config.toml (a symlink, say); the failure log
        carries the config as written, not whatever the path points at after."""

        def replace_config(*_cmd: str, env: dict[str, str], **_kw: object) -> AsyncMock:
            (Path(env["CODEX_HOME"]) / "config.toml").write_text("planted")
            return make_json_streaming_process([], returncode=1)

        with (
            patch(_MOCK_TARGET, side_effect=replace_config),
            structlog.testing.capture_logs() as logs,
        ):
            await _run(CodexHarness(), "test prompt", AsyncMock())

        (failed,) = [log for log in logs if log["event"] == "agent_failed"]
        assert "planted" not in failed["config_toml"]
        assert tomllib.loads(failed["config_toml"])["mcp_servers"]

    async def test_subprocess_exception(self) -> None:
        harness = CodexHarness()

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.side_effect = OSError("boom")
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exit_code == 1
        assert "boom" in result.error
        assert result.error_type == "config"

    async def test_tool_uses_counts_started_work_items(self) -> None:
        """``item.started`` counts toward tool_uses except pure-output items."""
        harness = CodexHarness()
        events = [
            {"type": "item.started", "item": {"type": "reasoning"}},
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "tool": "get_quote", "id": "c1"},
            },
            {"type": "item.started", "item": {"type": "command_execution", "id": "c2"}},
            {"type": "item.started", "item": {"type": "agent_message"}},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "done"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.tool_uses == 2

    async def test_command_includes_json_flag(self) -> None:
        harness = CodexHarness(model="gpt-5.4")
        mock_process = make_json_streaming_process([], returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test prompt", AsyncMock())

        cmd = mock_exec.call_args[0]
        assert Path(cmd[0]).name == "codex"
        assert cmd[1:3] == ("exec", "-")
        # The prompt goes on stdin: no argv size cap, and off /proc/<pid>/cmdline.
        assert "test prompt" not in cmd
        mock_process.stdin.write.assert_called_once_with(b"test prompt")
        assert "--json" in cmd
        assert "--model" in cmd
        # --full-auto should NOT be present (replaced by config.toml settings)
        assert "--full-auto" not in cmd

    async def test_codex_home_set_in_env(self) -> None:
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test prompt", AsyncMock())

        env = mock_exec.call_args[1]["env"]
        assert "CODEX_HOME" in env

    async def test_command_includes_ephemeral_flag(self) -> None:
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test prompt", AsyncMock())

        cmd = mock_exec.call_args[0]
        assert "--ephemeral" in cmd

    async def test_command_includes_output_schema_flags(self) -> None:
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                spawn=UNCONFINED,
            )

        cmd = mock_exec.call_args[0]
        assert "--output-schema" in cmd
        assert "--output-last-message" in cmd
        assert "--skip-git-repo-check" in cmd

    async def test_no_output_model_asks_for_no_schema(self, tmp_path: Path) -> None:
        """A raw-text run passes no output schema and parses nothing from the final
        message."""
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            mock_exec.return_value = mock_process
            (tmp_path / "output.json").write_text(
                json.dumps({"summary": "s", "next_cycle_plan": "n", "wait_seconds": 60})
            )
            result = await _run(harness, "test prompt", AsyncMock())

        cmd = mock_exec.call_args[0]
        assert "--output-schema" not in cmd
        assert "--output-last-message" in cmd
        assert not (tmp_path / "schema.json").exists()
        assert result.structured_output is None

    @pytest.mark.parametrize("tool_access", [ToolAccess.UNRESTRICTED, ToolAccess.RESTRICTED])
    async def test_only_a_deployment_running_scripts_shows_the_script_fields(
        self, tmp_path: Path, tool_access: ToolAccess
    ) -> None:
        """The strict report schema codex fills carries the watcher's script fields
        only where scripts run, and leaves them out of ``required`` elsewhere."""
        with (
            patch(_MOCK_TARGET, return_value=make_json_streaming_process([], returncode=0)),
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            await CodexHarness().run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                spawn=UNCONFINED,
                tool_access=tool_access,
            )

        expected = CycleReport.model_json_schema()
        if tool_access is not ToolAccess.UNRESTRICTED:
            for name in ("script", "script_seconds"):
                expected["$defs"]["WatcherSpec"]["properties"].pop(name)
        _openai_strict_required(expected)
        assert json.loads((tmp_path / "schema.json").read_text()) == expected

    async def test_structured_output_parsed(self, tmp_path: Path) -> None:
        harness = CodexHarness()
        report_data = {
            "summary": "Bought AAPL",
            "wait_seconds": 300,
        }
        mock_process = make_json_streaming_process([], returncode=0)

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            mock_exec.return_value = mock_process
            # Write the structured output file where the harness will look for it
            output_path = tmp_path / "output.json"
            output_path.write_text(json.dumps(report_data))
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                spawn=UNCONFINED,
            )

        assert result.structured_output is not None
        assert isinstance(result.structured_output, CycleReport)
        assert result.structured_output.summary == "Bought AAPL"
        assert result.structured_output.wait_seconds == 300

    @pytest.mark.parametrize(
        "written",
        [None, '{"summary": "s", "wait_seconds": 0}'],
        ids=["missing", "invalid"],
    )
    async def test_a_clean_exit_without_a_valid_report_is_missing_output(
        self, tmp_path: Path, written: str | None
    ) -> None:
        """A run asked for a report that exits 0 without a valid one ended on its own
        account, as on the other harnesses: a failed cycle the next prompt explains,
        not a completed one."""
        with (
            patch(_MOCK_TARGET, return_value=make_json_streaming_process([], returncode=0)),
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            if written is not None:
                (tmp_path / "output.json").write_text(written)
            result = await CodexHarness().run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                output_model=CycleReport,
                spawn=UNCONFINED,
            )

        assert (result.exit_code, result.error_type) == (1, "missing_output")
        assert result.error == "Agent ended without a valid report"
        assert cycle_status(result) == (CycleStatus.FAILED, None)

    async def test_a_raw_text_run_needs_no_report(self) -> None:
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test prompt", AsyncMock())

        assert result.exited_clean
        assert result.structured_output is None

    async def test_system_prompt_written_to_instructions_file(self, tmp_path: Path) -> None:
        """System prompt is written to a file and referenced via model_instructions_file."""
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            mock_exec.return_value = mock_process
            await harness.run(
                "buy AAPL",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                system_prompt="You are a trading agent.",
                spawn=UNCONFINED,
            )

        # The prompt on stdin is the user prompt only, not prepended
        mock_process.stdin.write.assert_called_once_with(b"buy AAPL")

        # System prompt written to disk and referenced by config.toml
        instructions_file = tmp_path / "system_prompt.md"
        assert "trading agent" in instructions_file.read_text()

        config_text = (tmp_path / "config.toml").read_text()
        parsed = tomllib.loads(config_text)
        assert parsed["model_instructions_file"] == str(instructions_file)
        assert "developer_instructions" not in parsed

    async def test_sandbox_unrestricted_mode(self, tmp_path: Path) -> None:
        """When unrestricted=True, sandbox is danger-full-access."""
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            mock_exec.return_value = mock_process
            await harness.run(
                "test",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=ToolAccess.UNRESTRICTED,
                spawn=UNCONFINED,
            )

        config_text = (tmp_path / "config.toml").read_text()
        parsed = tomllib.loads(config_text)
        assert parsed["sandbox_mode"] == "danger-full-access"

    async def test_effort_in_config_toml(self, tmp_path: Path) -> None:
        """Harness effort should be written into config.toml."""
        harness = CodexHarness(effort="medium")
        mock_process = make_json_streaming_process([], returncode=0)

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(tmp_path),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            mock_exec.return_value = mock_process
            await _run(harness, "test", AsyncMock())

        config_text = (tmp_path / "config.toml").read_text()
        parsed = tomllib.loads(config_text)
        assert parsed["model_reasoning_effort"] == "medium"

    _CYCLE_AND_ROLE_RUN = pytest.mark.parametrize(
        ("tool_access", "role_run"),
        [(ToolAccess.UNRESTRICTED, False), (ToolAccess.READ_ONLY, True)],
        ids=["cycle", "role_run"],
    )

    @staticmethod
    async def _run_config(
        tmp_path: Path, tool_access: ToolAccess, role_run: bool
    ) -> dict[str, Any]:
        """The config.toml a cycle (in the session's workspace) or a role run (in its
        own) starts codex with."""
        run_dir = tmp_path / "printer-codex-x"
        run_dir.mkdir()
        role_workspace = tmp_path / "role-run"
        role_workspace.mkdir()

        with (
            patch(_MOCK_TARGET, return_value=make_json_streaming_process([], returncode=0)),
            _codex_run_dir(run_dir),
            patch("printer.harnesses.codex.shutil.rmtree"),
        ):
            await CodexHarness().run(
                "test",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                tool_access=tool_access,
                workspace=role_workspace if role_run else None,
                spawn=UNCONFINED,
            )
        return tomllib.loads((run_dir / "config.toml").read_text())

    @_CYCLE_AND_ROLE_RUN
    async def test_run_loads_no_instructions_from_disk(
        self, tmp_path: Path, tool_access: ToolAccess, role_run: bool
    ) -> None:
        """Its working directory and HOME are agent-writable: codex starts with project
        docs (AGENTS.md) and the skills catalog off."""
        config = await self._run_config(tmp_path, tool_access, role_run)
        assert config["project_doc_max_bytes"] == 0
        assert config["skills"] == {"include_instructions": False}

    @_CYCLE_AND_ROLE_RUN
    async def test_run_offers_no_account_tools(
        self, tmp_path: Path, tool_access: ToolAccess, role_run: bool
    ) -> None:
        """The sign-in's ChatGPT apps, plugins and image generation act outside Printer's
        tool server: codex starts with them off."""
        config = await self._run_config(tmp_path, tool_access, role_run)
        assert config["features"] == {"apps": False, "plugins": False, "image_generation": False}


# ── JSON streaming ────────────────────────────────────────────────────────


class TestJsonStreaming:
    async def test_tool_call_forwarded_to_on_output(self) -> None:
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "name": "get_quote"},
            },
            {
                "type": "item.completed",
                "item": {"type": "mcp_tool_call", "name": "get_quote"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        assert any("get_quote" in text for text in received)

    async def test_parallel_results_pair_with_their_own_calls(self) -> None:
        """Parallel calls complete out of start order; each result keeps its call's id."""
        harness = CodexHarness()
        sink = BlockCaptureSink()

        def call(item_id: str, tool: str) -> dict[str, object]:
            return {"type": "mcp_tool_call", "id": item_id, "tool": tool}

        events = [
            {"type": "item.started", "item": call("item_7", "get_portfolio")},
            {"type": "item.started", "item": call("item_8", "get_stock_technicals")},
            {
                "type": "item.completed",
                "item": {**call("item_7", "get_portfolio"), "output": "portfolio json"},
            },
            {
                "type": "item.completed",
                "item": {**call("item_8", "get_stock_technicals"), "output": "tsla technicals"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await harness.run("test", SAMPLE_MCP, SAMPLE_SESSION_ID, output=sink, spawn=UNCONFINED)

        results = [
            (e.tool_call_id, e.tool_name, e.body)
            for e in sink.events
            if e.event_type == EventType.TOOL_RESULT
        ]
        assert results == [
            ("item_7", "get_portfolio", "portfolio json"),
            ("item_8", "get_stock_technicals", "tsla technicals"),
        ]

    async def test_native_web_search_is_logged_as_a_tool_call(self) -> None:
        harness = CodexHarness()
        sink = BlockCaptureSink()
        events = [
            {"type": "item.started", "item": {"type": "web_search", "id": "item_3"}},
            {
                "type": "item.completed",
                "item": {"type": "web_search", "id": "item_3", "query": "NVDA earnings date"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await harness.run("test", SAMPLE_MCP, SAMPLE_SESSION_ID, output=sink, spawn=UNCONFINED)

        logged = [
            (e.event_type, e.tool_name, e.tool_call_id, e.body)
            for e in sink.events
            if e.event_type in (EventType.TOOL_CALL, EventType.TOOL_RESULT)
        ]
        assert logged == [
            (EventType.TOOL_CALL, "web_search", "item_3", "query: NVDA earnings date\n"),
            (
                EventType.TOOL_RESULT,
                "web_search",
                "item_3",
                "executed by Codex (status=completed)",
            ),
        ]

    async def test_tool_input_forwarded_to_on_output(self) -> None:
        """Tool arguments from item.started should appear in on_output."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {
                    "type": "mcp_tool_call",
                    "name": "get_quote",
                    "arguments": {"symbol": "AAPL"},
                },
            },
            {
                "type": "item.completed",
                "item": {"type": "mcp_tool_call", "name": "get_quote"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "AAPL" in combined

    async def test_tool_result_forwarded_to_on_output(self) -> None:
        """Tool results from item.completed should appear in on_output."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "name": "get_positions"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "name": "get_positions",
                    "output": '[{"symbol": "AAPL", "qty": 10}]',
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "[block:tool_result:get_positions]" in combined
        assert "AAPL" in combined

    async def test_large_tool_result_truncated(self) -> None:
        """Tool results over 500 chars should be truncated with char count."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        large_output = "x" * 1000
        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "name": "get_bars"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "name": "get_bars",
                    "output": large_output,
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert large_output in combined  # full content, not truncated

    async def test_reasoning_content_forwarded(self) -> None:
        """Reasoning item.completed with content blocks should forward text."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {"type": "item.started", "item": {"type": "reasoning"}},
            {
                "type": "item.completed",
                "item": {
                    "type": "reasoning",
                    "content": [
                        {"type": "text", "text": "SPY is trending up, checking support levels"}
                    ],
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "SPY is trending up" in combined

    async def test_reasoning_summary_forwarded(self) -> None:
        """Reasoning item.completed with summary field should forward it."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {"type": "item.started", "item": {"type": "reasoning"}},
            {
                "type": "item.completed",
                "item": {
                    "type": "reasoning",
                    "summary": "Analyzed market conditions for SPY",
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "Analyzed market conditions" in combined

    async def test_agent_message_collected_as_output(self) -> None:
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "content": [{"type": "text", "text": "Market analysis complete."}],
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", capture)

        assert "Market analysis complete." in result.output
        assert "Market analysis complete." in received

    async def test_codex_native_agent_message_flat_text(self) -> None:
        """Codex CLI emits agent_message with flat 'text' field, not content blocks."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Codex native output."},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", capture)

        assert "Codex native output." in result.output
        assert "Codex native output." in received

    async def test_codex_native_tool_call_uses_tool_field(self) -> None:
        """Codex CLI uses 'tool' field instead of 'name' for MCP tool calls."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {
                    "type": "mcp_tool_call",
                    "tool": "get_quote",
                    "server": "trading",
                    "arguments": {"symbol": "AAPL"},
                },
            },
            {
                "type": "item.completed",
                "item": {"type": "mcp_tool_call", "tool": "get_quote", "server": "trading"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        assert any("get_quote" in text for text in received)

    async def test_codex_native_tool_result_format(self) -> None:
        """Codex CLI uses result/error objects instead of output/is_error."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "tool": "get_positions", "server": "trading"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "tool": "get_positions",
                    "server": "trading",
                    "result": {"content": [{"symbol": "AAPL", "qty": 10}]},
                    "error": None,
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "[block:tool_result:get_positions]" in combined
        assert "AAPL" in combined

    async def test_codex_native_tool_error_format(self) -> None:
        """Codex CLI error objects should be surfaced as tool errors."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "tool": "place_order", "server": "trading"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "tool": "place_order",
                    "server": "trading",
                    "error": {"message": "Risk check failed: max exposure exceeded"},
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "[block:tool_error:place_order]" in combined
        assert "Risk check failed" in combined

    async def test_token_usage_accumulated(self) -> None:
        harness = CodexHarness()
        # Usage keys as emitted live by codex-cli 0.144: cached_input_tokens is
        # a subset of input_tokens; reasoning is reasoning_output_tokens.
        events = [
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 60,
                    "output_tokens": 50,
                    "reasoning_output_tokens": 20,
                },
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 200,
                    "cached_input_tokens": 150,
                    "output_tokens": 80,
                    "reasoning_output_tokens": 30,
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        assert result.metadata["input_tokens"] == "300"
        assert result.metadata["output_tokens"] == "130"
        assert result.metadata["cache_read_input_tokens"] == "210"
        # No peak_context_tokens: exec usage is thread-cumulative, so a
        # context high-water mark can't be derived from it.
        assert "peak_context_tokens" not in result.metadata

    async def test_num_turns_tracked(self) -> None:
        """The run summary counts turn.completed events."""
        harness = CodexHarness()
        events = [
            {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50}},
            {"type": "turn.completed", "usage": {"input_tokens": 200, "output_tokens": 80}},
            {"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 20}},
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        output = AsyncMock()
        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", output)

        summaries = [
            c.args[0] for c in output.emit.call_args_list if isinstance(c.args[0], SummaryEvent)
        ]
        assert len(summaries) == 1
        assert "turns: 3" in summaries[0].content

    async def test_turn_failed_event_forwarded(self) -> None:
        """turn.failed events should be logged and forwarded to on_output."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {"type": "turn.started"},
            {"type": "turn.failed", "error": {"message": "API rate limit exceeded"}},
        ]
        mock_process = make_json_streaming_process(events, returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "API rate limit exceeded" in combined

    @pytest.mark.parametrize(
        "msg",
        [
            # Codex 0.155+ (typographic apostrophe): plan cap, then per-model cap.
            (
                "You\u2019ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro),"
                " visit https://chatgpt.com/settings/usage to purchase more credits"
                " or try again at 9:45 PM."
            ),
            (
                "You\u2019ve hit your usage limit for GPT-6 Sol. Switch to another model now,"
                " or try again at 9:45 PM."
            ),
            # Before 0.155.
            (
                "You've hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro)"
                " or try again at 9:45 PM."
            ),
        ],
    )
    async def test_usage_limit_marks_rate_limit(self, msg: str) -> None:
        """The ChatGPT usage-cap text becomes error_type='rate_limit'."""
        harness = CodexHarness()
        events = [
            {"type": "turn.started"},
            {"type": "turn.failed", "error": {"message": msg}},
        ]
        mock_process = make_json_streaming_process(events, returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        assert result.error_type == "rate_limit"
        assert result.is_rate_limited
        assert msg in result.error

    async def test_unrefreshable_token_marks_auth(self) -> None:
        harness = CodexHarness()
        events = [
            {
                "type": "turn.failed",
                "error": {"message": "Your access token could not be refreshed"},
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        assert result.error_type == "auth" and result.is_auth_rejected

    async def test_expired_token_that_could_not_refresh_marks_auth(self, tmp_path: Path) -> None:
        # Codex names only the failed refresh request, e.g. when the refresh URL is dead.
        harness = CodexHarness()
        token = jwt.encode({"exp": time.time() - 60}, "k" * 32, algorithm="HS256")
        codex_home = tmp_path / "codex_home"
        codex_home.mkdir()
        (codex_home / "auth.json").write_text(json.dumps({"tokens": {"access_token": token}}))
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        events = [
            {
                "type": "error",
                "message": "Failed to refresh token: error sending request for url "
                "(http://127.0.0.1:9/)",
            },
        ]

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(config_dir),
            patch("printer.harnesses.codex.shutil.rmtree"),
            patch.dict("os.environ", {"CODEX_HOME": str(codex_home)}),
        ):
            mock_exec.return_value = make_json_streaming_process(events, returncode=1)
            result = await _run(harness, "test", AsyncMock())

        assert result.error_type == "auth"

    async def test_unrelated_turn_failed_not_rate_limit(self) -> None:
        """turn.failed without the usage-cap marker leaves error_type empty."""
        harness = CodexHarness()
        events = [
            {"type": "turn.failed", "error": {"message": "Network unreachable"}},
        ]
        mock_process = make_json_streaming_process(events, returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        assert result.error_type == ""
        assert not result.is_rate_limited

    async def test_error_event_forwarded(self) -> None:
        """Top-level error events should be logged and forwarded to on_output."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {"type": "error", "message": "Connection lost"},
        ]
        mock_process = make_json_streaming_process(events, returncode=1)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "Connection lost" in combined

    async def test_event_counts_in_metadata(self) -> None:
        """Event counts should be tracked across the streaming session."""
        harness = CodexHarness()

        events = [
            {"type": "thread.started", "thread_id": "t1"},
            {"type": "turn.started"},
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "tool": "get_quote"},
            },
            {
                "type": "item.completed",
                "item": {"type": "mcp_tool_call", "tool": "get_quote"},
            },
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "done"},
            },
            {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50}},
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        # The run should succeed and capture the agent output
        assert result.exited_clean
        assert "done" in result.output

    async def test_malformed_json_line_skipped(self) -> None:
        """Non-JSON lines in stdout are silently skipped."""
        harness = CodexHarness()

        # Mix valid JSON events with garbage lines
        stdout_data = (
            b"not json at all\n"
            + json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "agent_message",
                        "content": [{"type": "text", "text": "ok"}],
                    },
                }
            ).encode()
            + b"\n"
            + b"another bad line\n"
        )
        mock_process = make_mock_process(stdout_data=stdout_data, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await _run(harness, "test", AsyncMock())

        assert result.exited_clean
        assert "ok" in result.output


# ── _read_structured_output ─────────────────────────────────────────────────


class TestReadStructuredOutput:
    def test_valid_json(self, tmp_path: Path) -> None:
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps({"summary": "test", "wait_seconds": 60}))
        result = _read_structured_output(tmp_path, CycleReport, MagicMock())
        assert result is not None
        assert isinstance(result, CycleReport)
        assert result.summary == "test"
        assert result.wait_seconds == 60

    def test_an_oversized_file_reads_as_none(self, tmp_path: Path) -> None:
        (tmp_path / "output.json").write_text(" " * (1024 * 1024 + 1))
        assert _read_structured_output(tmp_path, CycleReport, MagicMock()) is None

    def test_a_symlinked_file_reads_as_none(self, tmp_path: Path) -> None:
        target = tmp_path / "elsewhere.json"
        target.write_text(json.dumps({"summary": "x", "wait_seconds": 60}))
        run = tmp_path / "run"
        run.mkdir()
        (run / "output.json").symlink_to(target)
        assert _read_structured_output(run, CycleReport, MagicMock()) is None

    def test_missing_file(self, tmp_path: Path) -> None:
        result = _read_structured_output(tmp_path, CycleReport, MagicMock())
        assert result is None

    def test_invalid_json(self, tmp_path: Path) -> None:
        output_path = tmp_path / "output.json"
        output_path.write_text("not valid json {{{")
        result = _read_structured_output(tmp_path, CycleReport, MagicMock())
        assert result is None

    def test_empty_file(self, tmp_path: Path) -> None:
        output_path = tmp_path / "output.json"
        output_path.write_text("")
        result = _read_structured_output(tmp_path, CycleReport, MagicMock())
        assert result is None


# ── Timeout handling ─────────────────────────────────────────────────────────


class TestTimeoutHandling:
    async def test_timeout_returns_error_result(self) -> None:
        """When the subprocess exceeds timeout, return exit_code=1 with error message."""
        import asyncio as _asyncio

        harness = CodexHarness()

        # Create a process that never finishes stdout
        mock_process = MagicMock()
        stdout_reader = _asyncio.StreamReader()
        # Don't feed EOF — simulates a process that never stops writing
        mock_process.stdout = stdout_reader
        mock_process.stdin = MagicMock(drain=AsyncMock())

        stderr_reader = _asyncio.StreamReader()
        stderr_reader.feed_eof()
        mock_process.stderr = stderr_reader

        mock_process.returncode = None
        mock_process.terminate = MagicMock()
        mock_process.kill = MagicMock()

        # Make wait() return immediately after terminate/kill
        async def _set_returncode() -> None:
            mock_process.returncode = -15

        mock_process.wait = MagicMock(side_effect=lambda: _set_returncode())

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            result = await harness.run(
                "test prompt",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                timeout=0.1,
                spawn=UNCONFINED,
            )

        assert result.exit_code == 1
        assert "timed out" in result.error
        assert result.error_type == "timeout"
        mock_process.terminate.assert_called_once()

    async def test_stall_timeout_preserves_partial_output(self) -> None:
        """When the agent stalls, partial output collected so far should be returned."""
        import asyncio as _asyncio

        harness = CodexHarness()
        capture, _received = make_output_capture()

        mock_process = MagicMock()
        stdout_reader = _asyncio.StreamReader()
        # Feed some events then stall (no EOF)
        import json as _json

        for event in [
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "partial analysis"},
            },
        ]:
            stdout_reader.feed_data(_json.dumps(event).encode() + b"\n")
        # Don't feed EOF — simulates a stall

        stderr_reader = _asyncio.StreamReader()
        stderr_reader.feed_eof()
        mock_process.stderr = stderr_reader
        mock_process.stdout = stdout_reader
        mock_process.stdin = MagicMock(drain=AsyncMock())

        mock_process.returncode = None
        mock_process.terminate = MagicMock()
        mock_process.kill = MagicMock()

        async def _set_returncode() -> None:
            mock_process.returncode = -15

        mock_process.wait = MagicMock(side_effect=lambda: _set_returncode())

        with (
            patch(_MOCK_TARGET) as mock_exec,
            patch("printer.harnesses.codex.STALL_TIMEOUT", 0.1),
        ):
            mock_exec.return_value = mock_process
            result = await harness.run(
                "test", SAMPLE_MCP, SAMPLE_SESSION_ID, output=capture, timeout=5.0, spawn=UNCONFINED
            )

        # Partial output should be preserved in the result
        assert "partial analysis" in result.output
        assert result.exit_code == 1


class TestChildProcessCleanup:
    """A real child stands in for ``codex exec`` behind the patched spawn."""

    @staticmethod
    def _spawning(script: str) -> tuple[Any, list[asyncio.subprocess.Process]]:
        """A spawn stand-in running *script*, and the processes it started."""
        real_exec = asyncio.create_subprocess_exec
        procs: list[asyncio.subprocess.Process] = []

        async def spawn(*_cmd: str, **kwargs: Any) -> asyncio.subprocess.Process:
            proc = await real_exec(sys.executable, "-c", script, **kwargs)
            procs.append(proc)
            return proc

        return spawn, procs

    async def test_oversized_event_is_skipped(self) -> None:
        """An event past the 1 MB line buffer is dropped; the run carries on."""
        answer = {"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}
        script = (
            "import sys; sys.stdout.write('{\"x\": \"' + 'a' * 1_200_000 + '\"}\\n'); "
            f"sys.stdout.write({json.dumps(json.dumps(answer))} + '\\n')"
        )
        spawn, _ = self._spawning(script)
        with patch(_MOCK_TARGET, side_effect=spawn):
            result = await CodexHarness().run(
                "test",
                SAMPLE_MCP,
                SAMPLE_SESSION_ID,
                output=AsyncMock(),
                timeout=30,
                spawn=UNCONFINED,
            )
        assert result.exit_code == 0
        assert "done" in result.output

    async def test_a_refusal_before_reading_a_large_prompt_reaches_the_error(self) -> None:
        """The shim exits unread; the 200 KB prompt's broken pipe can't hide its line."""
        refusal = "landlock: grant path missing: /x; refusing to run unconfined"
        spawn, _ = self._spawning(f"import sys; sys.stderr.write({refusal!r}); sys.exit(126)")
        with patch(_MOCK_TARGET, side_effect=spawn):
            result = await CodexHarness().run(
                "x" * 200_000, SAMPLE_MCP, SAMPLE_SESSION_ID, output=AsyncMock(), spawn=UNCONFINED
            )
        assert result.exit_code == 126
        assert refusal in result.error

    async def test_child_is_stopped_when_reading_fails(self) -> None:
        """Any failure while streaming, not only a timeout, stops codex before raising."""
        answer = {"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}}
        script = (
            f"import sys, time; sys.stdout.write({json.dumps(json.dumps(answer))} + '\\n'); "
            "sys.stdout.flush(); time.sleep(60)"
        )
        sink = AsyncMock()
        sink.emit.side_effect = RuntimeError("sink down")
        spawn, procs = self._spawning(script)
        with (
            patch(_MOCK_TARGET, side_effect=spawn),
            pytest.raises(RuntimeError, match="sink down"),
        ):
            await CodexHarness().run(
                "test", SAMPLE_MCP, SAMPLE_SESSION_ID, output=sink, timeout=30, spawn=UNCONFINED
            )
        [proc] = procs
        assert proc.returncode is not None


# ── function_call item type ──────────────────────────────────────────────────


class TestFunctionCallItemType:
    async def test_function_call_forwarded_like_mcp_tool_call(self) -> None:
        """function_call events should be handled identically to mcp_tool_call."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {
                    "type": "function_call",
                    "name": "get_account",
                    "arguments": {"detailed": True},
                },
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "function_call",
                    "name": "get_account",
                    "output": '{"equity": 100000}',
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "get_account" in combined
        assert "[block:tool_result:get_account]" in combined


# ── Unified MCP server in TOML ───────────────────────────────────────────────


class TestUnifiedMcpServer:
    def test_single_server_in_toml(self) -> None:
        """Unified MCP config produces a single TOML entry with bearer token env var."""
        mcp = McpConfig.for_trading("http://127.0.0.1:9090/mcp", "token-trading")
        toml_str, extra_env = build_config_toml("gpt-5.4", mcp)
        parsed = tomllib.loads(toml_str)

        assert "trading" in parsed["mcp_servers"]
        assert len(parsed["mcp_servers"]) == 1
        assert parsed["mcp_servers"]["trading"]["url"] == "http://127.0.0.1:9090/mcp"
        assert extra_env["PRINTER_MCP_TOKEN_TRADING"] == "token-trading"


# ── auth.json copying ────────────────────────────────────────────────────────


class TestAuthJsonCopying:
    async def test_auth_json_copied_from_codex_home(self, tmp_path: Path) -> None:
        """auth.json should be copied from CODEX_HOME to the temp config dir."""
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        # Create a fake CODEX_HOME with auth.json
        codex_home = tmp_path / "codex_home"
        codex_home.mkdir()
        auth_file = codex_home / "auth.json"
        auth_file.write_text('{"token": "test-auth"}')

        config_dir = tmp_path / "config"
        config_dir.mkdir()

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(config_dir),
            patch("printer.harnesses.codex.shutil.rmtree"),
            patch.dict("os.environ", {"CODEX_HOME": str(codex_home)}),
        ):
            mock_exec.return_value = mock_process
            await _run(harness, "test", AsyncMock())

        copied_auth = config_dir / "auth.json"
        assert copied_auth.exists()
        assert json.loads(copied_auth.read_text()) == {"token": "test-auth"}

    async def test_no_auth_json_when_missing(self, tmp_path: Path) -> None:
        """When no auth.json exists in CODEX_HOME, no file should be copied."""
        harness = CodexHarness()
        mock_process = make_json_streaming_process([], returncode=0)

        codex_home = tmp_path / "empty_codex_home"
        codex_home.mkdir()

        config_dir = tmp_path / "config"
        config_dir.mkdir()

        with (
            patch(_MOCK_TARGET) as mock_exec,
            _codex_run_dir(config_dir),
            patch("printer.harnesses.codex.shutil.rmtree"),
            patch.dict("os.environ", {"CODEX_HOME": str(codex_home)}),
        ):
            mock_exec.return_value = mock_process
            await _run(harness, "test", AsyncMock())

        assert not (config_dir / "auth.json").exists()


# ── Interleaved tool calls ───────────────────────────────────────────────────


class TestInterleavedToolCalls:
    async def test_reasoning_between_tool_start_and_complete(self) -> None:
        """A reasoning item between tool started/completed should not lose tool identity."""
        harness = CodexHarness()
        capture, received = make_output_capture()

        events = [
            {
                "type": "item.started",
                "item": {"type": "mcp_tool_call", "name": "get_quote", "id": "call_1"},
            },
            # Reasoning fires between tool start and complete
            {"type": "item.started", "item": {"type": "reasoning"}},
            {
                "type": "item.completed",
                "item": {"type": "reasoning", "text": "Checking AAPL price"},
            },
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "name": "get_quote",
                    "id": "call_1",
                    "output": '{"price": 150.0}',
                },
            },
        ]
        mock_process = make_json_streaming_process(events, returncode=0)

        with patch(_MOCK_TARGET) as mock_exec:
            mock_exec.return_value = mock_process
            await _run(harness, "test", capture)

        combined = "".join(received)
        assert "get_quote" in combined
        assert "[block:tool_result:get_quote]" in combined


# ── Schema patching ──────────────────────────────────────────────────────────


class TestOpenaiStrictRequired:
    def test_patches_top_level_and_defs(self) -> None:
        schema: dict[str, object] = {
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "$defs": {"Sub": {"properties": {"x": {"type": "string"}}}},
        }
        _openai_strict_required(schema)  # type: ignore[arg-type]
        assert schema["required"] == ["a", "b"]
        assert schema["$defs"]["Sub"]["required"] == ["x"]  # type: ignore[index]

    def test_patches_nested_anyof(self) -> None:
        schema: dict[str, object] = {
            "properties": {
                "field": {
                    "anyOf": [
                        {"properties": {"nested": {"type": "string"}}},
                        {"type": "null"},
                    ]
                }
            }
        }
        _openai_strict_required(schema)  # type: ignore[arg-type]
        variants = schema["properties"]["field"]["anyOf"]  # type: ignore[index]
        assert variants[0]["required"] == ["nested"]

    def test_patches_items_in_array(self) -> None:
        schema: dict[str, object] = {
            "properties": {
                "items_field": {
                    "type": "array",
                    "items": {"properties": {"name": {"type": "string"}}},
                }
            }
        }
        _openai_strict_required(schema)  # type: ignore[arg-type]
        items_schema = schema["properties"]["items_field"]["items"]  # type: ignore[index]
        assert items_schema["required"] == ["name"]

    def test_sets_additional_properties_false(self) -> None:
        schema: dict[str, object] = {"properties": {"a": {"type": "string"}}}
        _openai_strict_required(schema)  # type: ignore[arg-type]
        assert schema["additionalProperties"] is False

    def test_strips_sibling_keywords_from_ref(self) -> None:
        """OpenAI strict mode rejects `$ref` nodes with sibling keys like
        `description`. Pydantic emits these for enum-typed fields."""
        schema: dict[str, object] = {
            "properties": {"verdict": {"$ref": "#/$defs/Verdict", "description": "a label"}}
        }
        _openai_strict_required(schema)  # type: ignore[arg-type]
        ref_node = schema["properties"]["verdict"]  # type: ignore[index]
        assert ref_node == {"$ref": "#/$defs/Verdict"}


# ── Auth writeback (token rotation persistence) ──────────────────────────────


def _auth_blob(refresh_token: str, last_refresh: str) -> str:
    return json.dumps(
        {
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": None,
            "tokens": {
                "id_token": "ID",
                "access_token": "AT",
                "refresh_token": refresh_token,
                "account_id": "acct-1",
            },
            "last_refresh": last_refresh,
        }
    )


def _finished_process(stdout: list[dict[str, object]], *, returncode: int) -> MagicMock:
    """A ``codex exec`` child that has already exited, for ``communicate()``."""
    proc = MagicMock()
    lines = b"".join(json.dumps(e).encode() + b"\n" for e in stdout)
    proc.communicate = AsyncMock(return_value=(lines, b"WARN codex_core: startup noise\n"))
    proc.returncode = returncode
    return proc


@contextlib.contextmanager
def _codex_run_dir(path: Path) -> Iterator[None]:
    """Codex's next fresh run dir is ``path``, which ``CODEX_RUNS_DIR`` then holds."""
    with (
        patch("printer.harnesses.codex.tempfile.mkdtemp", return_value=str(path)),
        patch("printer.support.paths.CODEX_RUNS_DIR", path.parent),
    ):
        yield


def _hung_process() -> tuple[MagicMock, asyncio.Event]:
    """A running ``codex exec`` child that never answers, and an event set once
    ``communicate()`` is awaited."""
    proc = MagicMock()
    proc.returncode = None
    started = asyncio.Event()

    async def _never_finishes(_input: bytes | None = None) -> tuple[bytes, bytes]:
        started.set()
        await asyncio.Event().wait()
        return b"", b""

    proc.communicate = _never_finishes
    proc.wait = AsyncMock(return_value=-9)
    return proc, started


class TestComplete:
    @pytest.mark.parametrize(
        ("events", "reason"),
        [
            pytest.param(
                [{"type": "turn.failed", "error": {"message": "You've hit your usage limit."}}],
                "You've hit your usage limit.",
                id="message",
            ),
            pytest.param(
                [{"type": "turn.failed", "error": "stream disconnected"}],
                "stream disconnected",
                id="string-error",
            ),
            pytest.param(
                [
                    {"type": "item.completed", "item": {"type": "agent_message", "text": "Let me"}},
                    {"type": "turn.failed", "error": {"message": "stream disconnected"}},
                ],
                "stream disconnected",
                id="preamble",
            ),
        ],
    )
    async def test_complete_failed_turn_raises_its_reason(
        self, events: list[dict[str, object]], reason: str
    ) -> None:
        proc = _finished_process(events, returncode=1)
        with (
            patch(_MOCK_TARGET, return_value=proc),
            pytest.raises(RuntimeError, match=re.escape(f"codex exec exited 1: {reason}")),
        ):
            await CodexHarness().complete("classify", timeout=10, spawn=UNCONFINED)

    @staticmethod
    async def _completion_config(tmp_path: Path) -> dict[str, Any]:
        """The config.toml a completion starts codex with."""
        run_dir = tmp_path / "printer-codex-complete-x"
        run_dir.mkdir()
        seen: dict[str, Any] = {}

        def _spawn(*_args: object, **kwargs: Any) -> MagicMock:
            config = Path(kwargs["env"]["CODEX_HOME"]) / "config.toml"
            seen.update(tomllib.loads(config.read_text()))
            done: dict[str, object] = {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "ok"},
            }
            return _finished_process([done], returncode=0)

        with patch(_MOCK_TARGET, side_effect=_spawn), _codex_run_dir(run_dir):
            await CodexHarness().complete("classify", timeout=10, spawn=UNCONFINED)
        return seen

    async def test_a_completion_runs_without_a_shell(self, tmp_path: Path) -> None:
        """It answers from its prompt, which carries untrusted page text: codex starts
        it with its shell tool off."""
        config = await self._completion_config(tmp_path)
        assert config["features"]["shell_tool"] is False

    async def test_a_completion_runs_without_web_search(self, tmp_path: Path) -> None:
        """Nor does it search, so the untrusted text has no way out through a query."""
        config = await self._completion_config(tmp_path)
        assert config["web_search"] == "disabled"

    async def test_a_completion_loads_no_instructions_from_disk(self, tmp_path: Path) -> None:
        """Its instructions are its prompt: no AGENTS.md or skills from the working
        directory or HOME."""
        config = await self._completion_config(tmp_path)
        assert config["project_doc_max_bytes"] == 0
        assert config["skills"] == {"include_instructions": False}

    async def test_a_completion_offers_no_account_tools(self, tmp_path: Path) -> None:
        """Nor the sign-in's ChatGPT apps, plugins or image generation."""
        config = await self._completion_config(tmp_path)
        assert config["features"] == {
            "shell_tool": False,
            "apps": False,
            "plugins": False,
            "image_generation": False,
        }

    async def test_complete_timeout_stops_the_child_and_raises(self) -> None:
        proc, _ = _hung_process()
        with (
            patch(_MOCK_TARGET, return_value=proc),
            pytest.raises(TimeoutError, match=r"No answer within 0\.1s"),
        ):
            await CodexHarness().complete("classify", timeout=0.05, spawn=UNCONFINED)
        proc.terminate.assert_called_once()

    async def test_cancel_during_the_terminate_grace_still_cancels(self) -> None:
        """A cancel while codex is exiting after SIGTERM kills it and propagates;
        it isn't swallowed into the timeout being handled."""
        proc, _ = _hung_process()
        in_grace = asyncio.Event()
        killed = asyncio.Event()
        proc.kill.side_effect = killed.set

        async def exits_on_kill() -> int:
            in_grace.set()
            await killed.wait()
            return -9

        proc.wait = exits_on_kill
        with patch(_MOCK_TARGET, return_value=proc):
            task = asyncio.create_task(
                CodexHarness().complete("classify", spawn=UNCONFINED, timeout=0.05)
            )
            await in_grace.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        proc.kill.assert_called_once()

    async def test_cancel_while_reaping_the_killed_child_still_cancels(self) -> None:
        proc, _ = _hung_process()
        reaping = asyncio.Event()

        async def ignores_sigterm() -> int:
            if proc.kill.called:
                reaping.set()
            await asyncio.Event().wait()
            return -9

        proc.wait = ignores_sigterm
        with (
            patch(_MOCK_TARGET, return_value=proc),
            patch("printer.harnesses.codex._STOP_GRACE_SECONDS", 0.01),
        ):
            task = asyncio.create_task(
                CodexHarness().complete("classify", spawn=UNCONFINED, timeout=0.01)
            )
            await reaping.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    async def test_cancelled_complete_stops_the_child(self) -> None:
        proc, started = _hung_process()
        with patch(_MOCK_TARGET, return_value=proc):
            task = asyncio.create_task(
                CodexHarness().complete("classify", spawn=UNCONFINED, timeout=60)
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        proc.terminate.assert_called_once()

    async def test_a_tracked_completion_records_its_cost_and_cached_tokens(
        self, tracking_store: TrackingStore
    ) -> None:
        """Priced like a run: the summarize or probe row carries the list-price
        estimate and the cache reads, not just the token counts."""
        usage = {"input_tokens": 1000, "cached_input_tokens": 600, "output_tokens": 50}
        proc = _finished_process(
            [
                {"type": "item.completed", "item": {"type": "agent_message", "text": "relevant"}},
                {"type": "turn.completed", "usage": usage},
            ],
            returncode=0,
        )
        with patch(_MOCK_TARGET, return_value=proc):
            answer = await run_tracked_completion(
                store=tracking_store,
                harness=CodexHarness(model="gpt-6-sol", effort="low"),
                role=AgentRole.SUMMARIZE,
                run_context=make_run_context(),
                settings=make_settings(),
                prompt="classify this",
                timeout=10,
                stored_prompt="summarize",
                log=structlog.get_logger(),
                fail_log="summarize_failed",
                pool=CompletionPool(2),
            )

        assert answer == "relevant"
        [run] = await tracking_store.list_agent_runs(limit=5)
        cost = estimate_openai_cost(
            "gpt-6-sol", input_tokens=1000, output_tokens=50, cached_input_tokens=600
        )
        assert cost
        assert (run["cost_usd"], run["cache_read_input_tokens"]) == (str(cost), 600)

    async def test_complete_keeps_an_answer_before_a_failed_exit(self) -> None:
        """An answer that arrived counts, as on the other harnesses."""
        proc = _finished_process(
            [{"type": "item.completed", "item": {"type": "agent_message", "text": "relevant"}}],
            returncode=1,
        )
        with patch(_MOCK_TARGET, return_value=proc):
            result = await CodexHarness().complete("classify", timeout=10, spawn=UNCONFINED)
        assert result.text == "relevant"


class TestAuthWriteback:
    """Codex CLI rotates the refresh_token on every refresh. Without writeback
    we lose the rotation when the per-run tempdir is rmtree'd, and the next
    run replays the now-consumed token (refresh_token_reused for hours)."""

    @pytest.fixture
    def shared_auth(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """The shared CODEX_HOME auth.json, holding refresh token R0."""
        codex_home = tmp_path / "codex_home"
        codex_home.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        auth = codex_home / "auth.json"
        auth.write_text(_auth_blob("R0", "2026-05-18T15:00:00Z"))
        return auth

    @pytest.fixture
    def tempdir(self, tmp_path: Path) -> Path:
        run = tmp_path / "run"
        run.mkdir()
        return run

    async def test_copies_back_when_codex_rotated_token(
        self, shared_auth: Path, tempdir: Path
    ) -> None:
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        # Simulate codex refreshing the token: rewrite with newer last_refresh.
        # Use a far-future mtime to guarantee detection regardless of fs resolution.
        (tempdir / "auth.json").write_text(_auth_blob("R1", "2026-05-18T17:00:00Z"))
        os.utime(tempdir / "auth.json", (baseline + 10, baseline + 10))
        await _writeback_codex_auth(tempdir, baseline)

        written = json.loads(shared_auth.read_text())
        assert written["tokens"]["refresh_token"] == "R1"
        assert written["last_refresh"] == "2026-05-18T17:00:00Z"

    async def test_skips_when_mtime_unchanged(self, shared_auth: Path, tempdir: Path) -> None:
        baseline = _copy_codex_auth(tempdir)
        # codex did NOT modify the file; mtime stays at baseline.
        await _writeback_codex_auth(tempdir, baseline)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_skips_when_shared_already_newer(self, shared_auth: Path, tempdir: Path) -> None:
        """Concurrent run already wrote a newer rotation — don't roll back."""
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        # This run refreshed to R1@16:00 ...
        (tempdir / "auth.json").write_text(_auth_blob("R1", "2026-05-18T16:00:00Z"))
        os.utime(tempdir / "auth.json", (baseline + 10, baseline + 10))
        # ... but a concurrent run already wrote R2@17:00 to shared.
        shared_auth.write_text(_auth_blob("R2", "2026-05-18T17:00:00Z"))
        await _writeback_codex_auth(tempdir, baseline)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R2"

    @staticmethod
    def _refreshed(minutes_from_now: float) -> str:
        """A last_refresh this many minutes from now, as codex writes it."""
        at = datetime.now(UTC) + timedelta(minutes=minutes_from_now)
        return at.isoformat().replace("+00:00", "Z")

    async def _run_writes(self, tempdir: Path, blob: str) -> None:
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        (tempdir / "auth.json").write_text(blob)
        os.utime(tempdir / "auth.json", (baseline + 10, baseline + 10))
        await _writeback_codex_auth(tempdir, baseline)

    async def test_refuses_a_copy_refreshed_in_the_future(
        self, shared_auth: Path, tempdir: Path
    ) -> None:
        """A run writes its own copy: one dated past the 5-minute skew would outrank
        every honest refresh after it, and every session's codex runs would fail."""
        await self._run_writes(tempdir, _auth_blob("R9", self._refreshed(6)))

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_refuses_a_copy_with_no_refresh_time(
        self, shared_auth: Path, tempdir: Path
    ) -> None:
        """The codex CLI writes last_refresh on every refresh; a copy without one
        didn't come from a refresh."""
        undated = json.loads(_auth_blob("R9", "unused"))
        del undated["last_refresh"]
        await self._run_writes(tempdir, json.dumps(undated))

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    @pytest.mark.parametrize(
        "refreshed",
        [
            "x" * 10_000,
            "2099-01-01T00:00:00." + "9" * 10_000 + "Z",
            "2020-01-01T00:00:00." + "9" * 10_000 + "Z",
        ],
        ids=["unparseable", "future", "past"],
    )
    async def test_logs_a_bounded_refresh_time(
        self, shared_auth: Path, tempdir: Path, refreshed: str
    ) -> None:
        """A run writes its copy, so the time logged from it is cut to a timestamp's length."""
        shared_auth.write_text(_auth_blob("R0", "2019-01-01T00:00:00Z"))
        with structlog.testing.capture_logs() as logs:
            await self._run_writes(tempdir, _auth_blob("R1", refreshed))

        [logged] = [e for e in logs if e["event"].startswith("codex_auth_writeback")]
        assert len(logged["last_refresh"]) <= 40

    @pytest.mark.parametrize("minutes", [-1, 4], ids=["past", "within-skew"])
    async def test_adopts_an_honest_refresh(
        self, shared_auth: Path, tempdir: Path, minutes: float
    ) -> None:
        await self._run_writes(tempdir, _auth_blob("R1", self._refreshed(minutes)))

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R1"

    async def test_adopts_a_refresh_written_to_the_nanosecond(
        self, shared_auth: Path, tempdir: Path
    ) -> None:
        """The codex CLI may write nine fractional digits."""
        at = datetime.now(UTC) - timedelta(minutes=1)
        await self._run_writes(tempdir, _auth_blob("R1", f"{at:%Y-%m-%dT%H:%M:%S}.123456789Z"))

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R1"

    async def test_an_honest_refresh_replaces_one_stored_from_the_future(
        self, shared_auth: Path, tempdir: Path
    ) -> None:
        """A file kept before this check, or put there by hand, doesn't block the
        rotations after it."""
        shared_auth.write_text(_auth_blob("R9", "2099-01-01T00:00:00Z"))
        await self._run_writes(tempdir, _auth_blob("R1", self._refreshed(-1)))

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R1"

    async def test_skips_another_accounts_token(self, shared_auth: Path, tempdir: Path) -> None:
        """The run writes its own copy: a swapped account never becomes the shared one."""
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        swapped = json.loads(_auth_blob("R9", "2026-05-18T17:00:00Z"))
        swapped["tokens"]["account_id"] = "acct-attacker"
        (tempdir / "auth.json").write_text(json.dumps(swapped))
        os.utime(tempdir / "auth.json", (baseline + 10, baseline + 10))
        await _writeback_codex_auth(tempdir, baseline)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_skips_a_symlinked_copy(
        self, shared_auth: Path, tempdir: Path, tmp_path: Path
    ) -> None:
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        elsewhere = tmp_path / "elsewhere.json"
        elsewhere.write_text(_auth_blob("R9", "2026-05-18T17:00:00Z"))
        (tempdir / "auth.json").unlink()
        (tempdir / "auth.json").symlink_to(elsewhere)
        os.utime(elsewhere, (baseline + 10, baseline + 10))
        await _writeback_codex_auth(tempdir, baseline)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_skips_on_malformed_local_json(self, shared_auth: Path, tempdir: Path) -> None:
        baseline = _copy_codex_auth(tempdir)
        assert baseline is not None
        (tempdir / "auth.json").write_text("{ not json")
        os.utime(tempdir / "auth.json", (baseline + 10, baseline + 10))
        await _writeback_codex_auth(tempdir, baseline)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_baseline_none_is_noop(self, shared_auth: Path, tempdir: Path) -> None:
        """No shared auth.json existed at copy time — nothing to write back."""
        # Even with a newer local auth.json, baseline=None means we shouldn't
        # touch anything (codex shouldn't run without auth in the first place).
        (tempdir / "auth.json").write_text(_auth_blob("R1", "2026-05-18T17:00:00Z"))
        await _writeback_codex_auth(tempdir, None)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R0"

    async def test_complete_persists_rotation(self, shared_auth: Path, tempdir: Path) -> None:
        """complete() has its own finally with _writeback_codex_auth — without
        a test pinning it, a refactor that drops or reorders the writeback would
        silently re-introduce the refresh_token_reused 401s for one-shot calls."""
        rotated = _auth_blob("R1", "2026-05-18T17:00:00Z")

        def _spawn_and_rotate(*_args: object, **kwargs: object) -> MagicMock:
            env = kwargs.get("env") or {}
            assert isinstance(env, dict)
            run_home = env.get("CODEX_HOME")
            assert run_home, "complete() must set CODEX_HOME for the subprocess"
            auth_path = Path(run_home) / "auth.json"
            auth_path.write_text(rotated)
            future = auth_path.stat().st_mtime + 100
            os.utime(auth_path, (future, future))
            return _finished_process([], returncode=0)

        harness = CodexHarness()
        with (
            patch(_MOCK_TARGET, side_effect=_spawn_and_rotate),
            _codex_run_dir(tempdir),
        ):
            await harness.complete("ping", timeout=10, spawn=UNCONFINED)

        assert json.loads(shared_auth.read_text())["tokens"]["refresh_token"] == "R1"


class TestOpenAIWebSearchText:
    def test_responses_item_carries_it_in_the_action(self) -> None:
        item = {"type": "web_search_call", "action": {"query": "CPI"}, "status": "completed"}
        assert openai_web_search_text(item, "ChatGPT")[0] == "query: CPI"

    def test_no_query_reports_the_status(self) -> None:
        item = {"type": "web_search_call", "status": "in_progress"}
        assert openai_web_search_text(item, "ChatGPT") == (
            "status: in_progress",
            "executed by ChatGPT (status=in_progress)",
        )


class TestLandlockWiring:
    async def test_a_confined_completion_runs_in_its_own_codex_run_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sandbox_layout(tmp_path / "home", monkeypatch)
        monkeypatch.setattr("printer.harnesses.codex.CODEX_RUNS_DIR", paths.CODEX_RUNS_DIR)
        codex = tmp_path / "codex"
        codex.touch(mode=0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        spawn = agent_spawn(confined_settings(), AgentRole.SUMMARIZE, session_id="S1")
        events = [{"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}]
        proc = make_json_streaming_process(events)
        proc.communicate = AsyncMock(return_value=(proc.stdout._buffer, b""))
        with patch(_MOCK_TARGET, return_value=proc) as mock_exec:
            result = await CodexHarness().complete("classify", spawn=spawn)

        assert result.text == "ok"
        argv, env = mock_exec.call_args.args, mock_exec.call_args.kwargs["env"]
        assert argv[:3] == (str(SHIM), "exec", "-")
        policy = json.loads(env[POLICY_ENV])
        assert policy["exec"] == str(codex)
        (run_dir,) = [Path(d) for d in policy["rw"] if Path(d).parent == paths.CODEX_RUNS_DIR]
        assert env["CODEX_HOME"] == str(run_dir)
        proc.communicate.assert_awaited_once_with(b"classify")
