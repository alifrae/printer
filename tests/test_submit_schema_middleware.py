"""Tests for ``SubmitOutputSchemaMiddleware`` — per-caller ``submit_output`` schema.

Covers the middleware logic directly (fast, mocked request) plus one real
in-process HTTP roundtrip through ``create_unified_mcp`` to prove the
``on_list_tools`` hook fires on a real ``tools/list`` and that the rewritten
``parameters`` reaches the wire ``inputSchema``.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastmcp.tools import Tool
from pydantic import BaseModel

from printer.config import RiskLimits, Settings
from printer.core.cycle import _build_run_context, cycle_budgets
from printer.harnesses.custom.mcp_client import MCPClient
from printer.harnesses.models import CycleReport
from printer.mcp.middleware.submit_schema import SubmitOutputSchemaMiddleware, wrap_output
from printer.mcp.run_context import (
    AgentRunContext,
    OutputCapture,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from tests.helpers import (
    harness_mock,
    loopback_socket,
    make_settings,
    make_strategy,
    mcp_client_roundtrip,
    production_mcp,
    running_mcp_server,
)


def _without_defs(schema: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in schema.items() if k != "$defs"}


def _make_session(
    output_model: type[BaseModel] | None, *, unrestricted: bool = False
) -> AgentRunContext:
    return AgentRunContext(
        cycle_id="c1",
        session_id="s1",
        strategy_name="t",
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=unrestricted,
        capital_allocation=Decimal("0"),
        market_types=frozenset({MarketType.STOCKS}),
        role=AgentRole.AGENT,
        harness=AgentHarnessType.CLAUDE_AGENT_SDK,
        model="sonnet",
        effort="low",
        run_id="c1",
        output_model=output_model,
        output_capture=OutputCapture(),
        strategy_tools=StrategyToolFilters(),
    )


def _fake_request(token: str) -> SimpleNamespace:
    return SimpleNamespace(
        headers={"authorization": f"Bearer {token}"},
        state=SimpleNamespace(),
    )


def _tools() -> list[Tool]:
    def _dummy(x: int) -> int:
        return x

    return [
        Tool.from_function(_dummy, name=SUBMIT_FN_NAME),
        Tool.from_function(_dummy, name="get_account"),
    ]


def _const_call_next(tools: list[Tool]) -> Callable[[object], Coroutine[Any, Any, list[Tool]]]:
    async def _call_next(_context: object) -> list[Tool]:
        return tools

    return _call_next


# ── wrap_output ─────────────────────────────────────────────────────────────


def test_wrap_output_types_output_to_model_and_lifts_defs() -> None:
    schema = CycleReport.model_json_schema()
    assert "$defs" in schema  # CycleReport nests WatcherSpec
    wrapped = wrap_output(schema)
    assert wrapped["type"] == "object"
    assert wrapped["required"] == ["output"]
    assert wrapped["additionalProperties"] is False
    # output is the model schema with $defs hoisted to the single wrapper root —
    # no duplicate copy left inside output.
    assert wrapped["$defs"] == schema["$defs"]
    assert "$defs" not in wrapped["properties"]["output"]
    assert wrapped["properties"]["output"] == _without_defs(schema)
    # Field docs survive — this is what the agent reads on tools/list.
    assert wrapped["properties"]["output"]["properties"]["summary"]["description"]


def test_wrap_output_without_defs_omits_key() -> None:
    class Flat(BaseModel):
        a: int

    schema = Flat.model_json_schema()
    assert "$defs" not in schema
    assert "$defs" not in wrap_output(schema)


# ── on_list_tools logic (mocked request) ────────────────────────────────────


@pytest.mark.asyncio
async def test_rewrites_only_submit_output_and_returns_copy() -> None:
    registry = RunContextRegistry()
    token = registry.register(_make_session(CycleReport, unrestricted=True), Settings())
    tools = _tools()
    submit_before = tools[0]
    middleware = SubmitOutputSchemaMiddleware(registry)

    with patch("printer.mcp.auth.get_http_request", return_value=_fake_request(token)):
        result = list(await middleware.on_list_tools(SimpleNamespace(), _const_call_next(tools)))

    submit_after = next(t for t in result if t.name == SUBMIT_FN_NAME)
    other_after = next(t for t in result if t.name == "get_account")
    # submit_output rewritten to the model schema ($defs hoisted to wrapper root)...
    schema = CycleReport.model_json_schema()
    assert submit_after.parameters["properties"]["output"] == _without_defs(schema)
    assert submit_after.parameters["$defs"] == schema["$defs"]
    # ...as a copy — the original stored tool (used for call-time validation) is untouched.
    assert submit_after is not submit_before
    assert set(submit_before.parameters["properties"]) == {"x"}
    # non-submit tools pass through by identity.
    assert other_after is tools[1]


@pytest.mark.asyncio
async def test_no_output_model_leaves_tools_unchanged() -> None:
    registry = RunContextRegistry()
    token = registry.register(_make_session(None), Settings())
    tools = _tools()
    middleware = SubmitOutputSchemaMiddleware(registry)

    with patch("printer.mcp.auth.get_http_request", return_value=_fake_request(token)):
        result = await middleware.on_list_tools(SimpleNamespace(), _const_call_next(tools))

    assert result is tools


@pytest.mark.asyncio
async def test_no_http_context_leaves_tools_unchanged() -> None:
    registry = RunContextRegistry()
    registry.register(_make_session(CycleReport), Settings())
    tools = _tools()
    middleware = SubmitOutputSchemaMiddleware(registry)

    with patch("printer.mcp.auth.get_http_request", side_effect=RuntimeError("no http")):
        result = await middleware.on_list_tools(SimpleNamespace(), _const_call_next(tools))

    assert result is tools


# ── de-risk: real HTTP roundtrip through create_unified_mcp ──────────────────


@pytest.mark.asyncio
async def test_advertised_schema_is_session_model_over_http() -> None:
    """The full production wiring: on_list_tools fires on a real tools/list and
    submit_output's wire inputSchema carries the session's model schema."""
    async with production_mcp() as (mcp, registry, _store):
        token = registry.register(_make_session(CycleReport), make_settings())
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            tools = await mcp_client_roundtrip(port, token, lambda c: c.list_tools())

    submit = next(t for t in tools if t.name == SUBMIT_FN_NAME)
    output_schema = submit.input_schema["properties"]["output"]
    # Real model schema, not a generic dict — its own properties are present...
    assert (
        output_schema["properties"].keys() == CycleReport.model_json_schema()["properties"].keys()
    )
    # ...with the field docs the agent reads on tools/list (not just structure).
    assert output_schema["properties"]["summary"]["description"]


# ── the watch script's fields, by deployment ─────────────────────────────────


async def _shown_report_schema(harness: AgentHarnessType, *, unrestricted: bool) -> dict[str, Any]:
    """The report schema a cycle's agent is shown on *harness*'s MCP path: the
    Claude CLI's tools/list for the SDK, the custom harness's own MCP client."""
    settings = make_settings(unrestricted=unrestricted)
    strategy = make_strategy(harness=harness.value)
    context = _build_run_context(
        "c1",
        "s1",
        strategy,
        settings,
        harness_mock(harness),
        settings.risk,
        cycle_budgets(strategy, settings),
        output_capture=OutputCapture(),
        has_subagents=False,
    )
    async with production_mcp() as (mcp, registry, _store):
        token = registry.register(context, settings)
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            if harness is AgentHarnessType.CUSTOM_OPENAI:
                async with MCPClient(url=f"http://127.0.0.1:{port}/mcp", bearer_token=token) as c:
                    [submit] = [d for d in c.list_descriptors() if d.name == SUBMIT_FN_NAME]
                    return submit.input_schema
            tools = await mcp_client_roundtrip(port, token, lambda c: c.list_tools())
    return next(t for t in tools if t.name == SUBMIT_FN_NAME).input_schema


@pytest.mark.parametrize(
    "harness", [AgentHarnessType.CLAUDE_AGENT_SDK, AgentHarnessType.CUSTOM_OPENAI]
)
async def test_only_a_deployment_running_scripts_shows_the_script_fields(
    harness: AgentHarnessType,
) -> None:
    """Without code execution the schema differs only by the two fields. With it,
    it is the tool catalog golden's, which pins it to the model's whole schema."""
    full = await _shown_report_schema(harness, unrestricted=True)
    shown = await _shown_report_schema(harness, unrestricted=False)

    # The wire schema inlines WatcherSpec as the watcher's first variant.
    watcher = full["properties"]["output"]["properties"]["watcher"]["anyOf"][0]["properties"]
    for name in ("script", "script_seconds"):
        del watcher[name]
    assert shown == full


async def test_a_report_naming_a_script_still_validates_where_none_runs() -> None:
    """Only the advertised schema changes: a report that sends the fields anyway
    (an older habit, a model that ignores the schema) is still accepted."""
    capture = OutputCapture()
    session = replace(_make_session(CycleReport), output_capture=capture)
    watcher = {"prompt": "", "symbols": [], "baseline": "", "script": "watch.py"}
    report = {"summary": "s", "wait_seconds": 60, "watcher": watcher}
    async with production_mcp() as (mcp, registry, _store):
        token = registry.register(session, make_settings())
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            result = await mcp_client_roundtrip(
                port, token, lambda c: c.call_tool(SUBMIT_FN_NAME, {"output": report})
            )

    assert not result.is_error
    assert isinstance(capture.value, CycleReport) and capture.value.watcher is not None
    assert capture.value.watcher.script == "watch.py"
