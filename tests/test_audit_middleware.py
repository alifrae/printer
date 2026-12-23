"""Tests for ``AuditMiddleware`` — one row and one log line for every tool-call outcome.

The end-to-end cases run through the production server (``production_mcp``)
over HTTP with real bearers, so the full middleware chain and fastmcp's own
error handling sit between the call and the row.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any
from unittest.mock import AsyncMock, patch

import anyio
import httpx
import mcp.types as mt
import pytest
import structlog.testing
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from pydantic import BaseModel, Field, validate_call
from pydantic import ValidationError as PydanticValidationError
from structlog.contextvars import merge_contextvars

from printer.config import RiskLimits
from printer.mcp.auth import bearer_token_from_request, request_from_script
from printer.mcp.errors import RefusedToolError
from printer.mcp.middleware.audit import AuditMiddleware, invalid_arguments_text
from printer.mcp.run_context import RunContextRegistry, ToolBudget
from printer.mcp.tools.market.execution import RISK_REJECTION_AUDIT_TOOL
from printer.mcp.tools.notes import note_not_found_message
from printer.support.types import AgentRole
from printer.tracking.models import ToolCallRecord
from printer.tracking.store import TrackingStore
from tests.helpers import (
    call_ctx,
    fake_request,
    loopback_socket,
    make_run_context,
    make_settings,
    mcp_client_roundtrip,
    production_mcp,
    running_mcp_server,
)

_PAST = datetime.now(UTC) - timedelta(seconds=5)


class _Strict(BaseModel):
    count: int


# Probe tools, added to the production server beside the real ones, for the
# outcomes no real tool produces on demand.
async def probe_text(size: int) -> str:
    return "x" * size


async def probe_image() -> Image:
    return Image(data=b"\xff\xd8\xff" + b"x" * 97, format="jpeg")


async def probe_boom() -> str:
    raise RuntimeError("boom")


async def probe_wrapped() -> str:
    raise ToolError("Broker rejected the order: insufficient buying power") from ValueError(
        "code 40310000"
    )


async def probe_body_pydantic() -> str:
    _Strict.model_validate({})
    return "unreachable"


async def probe_own_wrapper() -> str:
    try:
        _Strict.model_validate({})
    except PydanticValidationError as e:
        raise RuntimeError("upstream payload did not match") from e
    return "unreachable"


async def probe_timeout() -> str:
    raise httpx.ReadTimeout("The read operation timed out")


async def probe_429() -> str:
    request = httpx.Request("GET", "https://data.example.com/v2/bars")
    httpx.Response(429, request=request).raise_for_status()
    return "unreachable"


_PROBES = (
    probe_text,
    probe_image,
    probe_boom,
    probe_wrapped,
    probe_body_pydantic,
    probe_own_wrapper,
    probe_429,
    probe_timeout,
)


@dataclass
class _Server:
    mcp: FastMCP
    registry: RunContextRegistry
    store: TrackingStore
    port: int
    cycle_id: str

    def register(self, **overrides: Any) -> str:
        defaults: dict[str, Any] = {
            "cycle_id": self.cycle_id,
            "run_id": self.cycle_id,
            "read_only": False,
        }
        return self.registry.register(
            make_run_context(**{**defaults, **overrides}), make_settings()
        )

    async def call(
        self,
        token: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> mt.CallToolResult:
        return await mcp_client_roundtrip(
            self.port,
            token,
            lambda c: c.call_tool_mcp(tool, arguments or {}),
            headers=headers,
        )

    async def rows(self, run_id: str | None = None) -> list[ToolCallRecord]:
        rows = await self.store.get_tool_calls_by_run(run_id or self.cycle_id)
        return sorted(rows, key=lambda r: r.timestamp)


@asynccontextmanager
async def _serve() -> AsyncIterator[_Server]:
    sock, port = loopback_socket()
    async with production_mcp() as (mcp, registry, store):
        for probe in _PROBES:
            mcp.tool(probe, output_schema=None)
        cycle_id = await store.create_cycle(harness="test", model="m", agent_role=AgentRole.AGENT)
        async with running_mcp_server(mcp, sock):
            yield _Server(mcp, registry, store, port, cycle_id)


def _text(result: mt.CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, mt.TextContent)
    return block.text


def _tool_call_logs(logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in logs if e["event"] == "tool_call"]


# ── outcomes ─────────────────────────────────────────────────────────────────


async def test_success_writes_one_row_with_agent_visible_result() -> None:
    async with _serve() as server:
        token = server.register()
        notes = await server.call(token, "get_notes")
        await server.call(token, "probe_text", {"size": 5000})
        await server.call(token, "probe_image")
        notes_row, big_row, image_row = await server.rows()

    assert (notes_row.tool_name, notes_row.error, notes_row.result_text) == (
        "get_notes",
        None,
        _text(notes),
    )
    assert (notes_row.refused, notes_row.benign) == (False, False)
    assert big_row.result_text is not None
    assert len(big_row.result_text) == 4000
    assert big_row.result_text.endswith("...[truncated]")
    assert big_row.args_json == '{"size": 5000}'
    assert image_row.result_text == "[image 100 bytes]"


async def test_stored_result_excludes_notice_stamps() -> None:
    """The row holds the tool's own result: notices are stamped on outside the audit."""
    async with _serve() as server:
        token = server.register(soft_deadline=_PAST)  # warn mode: a wrap-up notice is due
        result = await server.call(token, "get_notes")
        [row] = await server.rows()

    texts = [b.text for b in result.content if isinstance(b, mt.TextContent)]
    assert any("<time_remaining>" in t for t in texts)
    assert row.result_text == texts[0]
    assert "<time_remaining>" not in (row.result_text or "")


async def test_invalid_arguments_audited_with_short_message() -> None:
    async with _serve() as server:
        token = server.register()
        result = await server.call(token, "get_trade_history", {"limit": 101, "symbol": "AAPL"})
        [row] = await server.rows()

    assert result.is_error
    assert _text(result) == (
        "Invalid arguments for get_trade_history: limit: Input should be less than or equal to 100"
    )
    assert row.error == _text(result)
    assert row.args_json == '{"limit": 101, "symbol": "AAPL"}'  # the raw request arguments
    assert (row.refused, row.benign) == (False, False)


async def test_bound_unknown_missing_and_keyword_only_messages() -> None:
    async with _serve() as server:
        token = server.register()
        texts = [
            _text(await server.call(token, tool, args))
            for tool, args in (
                ("get_trade_history", {"limit": 101}),
                ("get_stock_snapshots", {"symbols": "AAPL", "response_length": "short"}),
                ("place_stock_order", {"symbol": "AAPL", "qty": 1}),
            )
        ]

    assert texts == [
        "Invalid arguments for get_trade_history: limit: Input should be less than or equal to 100",
        'Invalid arguments for get_stock_snapshots: unknown "response_length" (accepted: symbols)',
        # side is keyword-only: pydantic's "keyword only" wording is dropped.
        "Invalid arguments for place_stock_order: side: Missing required argument",
    ]


async def test_unknown_tool_audited() -> None:
    async with _serve() as server:
        token = server.register()
        result = await server.call(token, "no_such_tool", {"x": 1})
        [row] = await server.rows()

    assert _text(result) == "Unknown tool: 'no_such_tool'"
    assert (row.tool_name, row.error, row.refused) == ("no_such_tool", _text(result), False)


@pytest.mark.parametrize(
    ("gate", "overrides"),
    [
        ("budget", {"role": AgentRole.DREAMER, "tool_budget": ToolBudget(call_limit=1, calls=1)}),
        ("deadline", {"deadline_mode": "block", "soft_deadline": _PAST}),
    ],
)
async def test_refused_call_writes_exactly_one_refused_row(
    gate: str, overrides: dict[str, Any]
) -> None:
    async with _serve() as server:
        token = server.register(**overrides)
        result = await server.call(token, "get_notes")
        rows = await server.rows()

    assert result.is_error, gate
    assert [(r.tool_name, r.refused, r.error) for r in rows] == [("get_notes", True, _text(result))]


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("get_stock_position", {"symbol": "PYPL"}, "No position in PYPL"),
        # A script's first load_state, before it has saved any state.
        ("get_note", {"key": "__script:last_buy"}, note_not_found_message("__script:last_buy")),
    ],
)
async def test_benign_error_marked_benign_and_logged_as_info(
    tool: str, arguments: dict[str, Any], message: str
) -> None:
    # fastmcp's own logger doesn't propagate to the root.
    fastmcp_log, records = logging.getLogger("fastmcp"), _Records()
    fastmcp_log.addHandler(records)
    try:
        async with _serve() as server:
            token = server.register()
            with structlog.testing.capture_logs() as logs:
                result = await server.call(token, tool, arguments)
            [row] = await server.rows()
    finally:
        fastmcp_log.removeHandler(records)

    assert result.is_error
    assert _text(result) == message
    assert (row.error, row.benign, row.refused) == (message, True, False)
    assert not row.is_failure
    [line] = _tool_call_logs(logs)
    assert line["log_level"] == "info"
    assert [r.getMessage() for r in records.records if r.levelno >= logging.WARNING] == []


# ── log lines for failures ───────────────────────────────────────────────────


async def _logged_failure(
    tool: str,
) -> tuple[mt.CallToolResult, ToolCallRecord, dict[str, Any]]:
    async with _serve() as server:
        token = server.register()
        with structlog.testing.capture_logs() as logs:
            result = await server.call(token, tool)
        [row] = await server.rows()
    [line] = _tool_call_logs(logs)
    return result, row, line


async def test_unexpected_body_error_logs_cause_and_traceback() -> None:
    _, row, line = await _logged_failure("probe_boom")
    assert row.error == "Error calling tool 'probe_boom': boom"
    assert line["log_level"] == "warning"
    assert line["cause"] == "RuntimeError: boom"
    assert isinstance(line["exc_info"], RuntimeError)


async def test_deliberate_wrapped_tool_error_logs_cause_without_traceback() -> None:
    _, row, line = await _logged_failure("probe_wrapped")
    assert row.error == "Broker rejected the order: insufficient buying power"
    assert line["cause"] == "ValueError: code 40310000"
    assert "exc_info" not in line


async def test_body_pydantic_error_reaches_caller_with_pydantic_text() -> None:
    """Unlike a bad argument, a tool body's pydantic error reaches the caller
    unrewritten; the log names it, not fastmcp's wrapper."""
    result, row, line = await _logged_failure("probe_body_pydantic")
    with pytest.raises(PydanticValidationError) as raised:
        _Strict.model_validate({})
    assert result.is_error
    assert _text(result) == f"Error calling tool 'probe_body_pydantic': {raised.value}"
    assert "input_value={}" in _text(result)
    assert row.error == _text(result)
    assert line["cause"].startswith("ValidationError: 1 validation error for _Strict")
    assert isinstance(line["exc_info"], PydanticValidationError)


async def test_own_wrapper_around_pydantic_error_stays_the_cause() -> None:
    _, _, line = await _logged_failure("probe_own_wrapper")
    assert line["cause"] == "RuntimeError: upstream payload did not match"
    assert isinstance(line["exc_info"], RuntimeError)


async def test_rewritten_429_cause_is_single_line() -> None:
    _, row, line = await _logged_failure("probe_429")
    assert row.error == "Rate limited by upstream API, please retry later"
    assert "\n" not in line["cause"]
    assert line["cause"].startswith("HTTPStatusError: Client error '429 Too Many Requests'")
    assert "https://data.example.com/v2/bars" in line["cause"]
    assert isinstance(line["exc_info"], httpx.HTTPStatusError)


async def test_rewritten_timeout_keeps_traceback() -> None:
    """A timeout's text carries no URL, so the traceback is the only detail."""
    _, row, line = await _logged_failure("probe_timeout")
    assert row.error == "Upstream request timed out, please retry"
    assert line["cause"] == "ReadTimeout: The read operation timed out"
    assert isinstance(line["exc_info"], httpx.ReadTimeout)


async def test_cancelled_call_records_row_in_anyio_scope(tracking_store: TrackingStore) -> None:
    """A call torn down inside an anyio scope (which re-cancels every await in
    the frame) still lands its row."""
    registry = RunContextRegistry()
    token = registry.register(make_run_context(cycle_id=None, run_id="run-x"), make_settings())
    middleware = AuditMiddleware(registry, tracking_store)
    entered = asyncio.Event()

    async def stuck(_context: object) -> Any:
        entered.set()
        await asyncio.sleep(3600)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        with anyio.CancelScope() as scope:

            async def cancel_once_entered() -> None:
                await entered.wait()
                scope.cancel()

            canceller = asyncio.ensure_future(cancel_once_entered())
            await middleware.on_call_tool(call_ctx("get_notes"), stuck)
        await canceller
    assert scope.cancelled_caught

    async with asyncio.timeout(5):
        while not (rows := await tracking_store.get_tool_calls_by_run("run-x")):
            await asyncio.sleep(0.01)
    assert [(r.tool_name, r.error) for r in rows] == [("get_notes", "Cancelled before completion")]


# ── attribution ──────────────────────────────────────────────────────────────


async def test_attribution_fields_and_log_context() -> None:
    async with _serve() as server:
        cycle_id = server.cycle_id
        agent = server.register(strategy_name="example-crypto-trader", session_id="sess-a")
        researcher = server.register(subagent_name="researcher")
        hook = server.register(cycle_id=None, run_id="hook-run", role=AgentRole.HOOK)
        with structlog.testing.capture_logs(processors=[merge_contextvars]) as logs:
            await server.call(agent, "get_notes")
        await server.call(researcher, "get_notes")
        await server.call(agent, "get_notes", headers={"X-Printer-Caller": "script"})
        await server.call(hook, "get_notes")
        agent_row, researcher_row, script_row = await server.rows()
        [hook_row] = await server.rows("hook-run")

    assert (agent_row.subagent_name, agent_row.from_script) == ("", False)
    assert researcher_row.subagent_name == "researcher"
    assert script_row.from_script is True
    assert (hook_row.cycle_id, hook_row.role) == (None, AgentRole.HOOK)
    [line] = _tool_call_logs(logs)
    assert {k: line[k] for k in ("strategy", "session_id", "cycle_id", "role")} == {
        "strategy": "example-crypto-trader",
        "session_id": "sess-a",
        "cycle_id": cycle_id,
        "role": AgentRole.AGENT,
    }
    assert "subagent_name" not in line


async def test_script_tag_and_bearer_reach_the_tool_body() -> None:
    """Under the audit, a tool body still reads who called it, and each row
    records whether that was the turn or its script."""
    seen: list[tuple[str | None, bool]] = []

    async def probe_caller() -> str:
        seen.append((bearer_token_from_request(), request_from_script()))
        return "ok"

    async with _serve() as server:
        token = server.register()
        server.mcp.tool(probe_caller, output_schema=None)
        await server.call(token, "probe_caller", headers={"X-Printer-Caller": "script"})
        await server.call(token, "probe_caller")
        script_row, turn_row = await server.rows()

    assert seen == [(token, True), (token, False)]
    assert (script_row.from_script, turn_row.from_script) == (True, False)


async def test_marketless_run_context_audited() -> None:
    """An ops-monitor run has no market state; its calls are audited all the same."""
    async with _serve() as server:
        token = server.register(
            market_types=frozenset(),
            only_these_tools=("query_database",),
            role=AgentRole.OPS_MONITOR,
            run_id="ops-run",
            cycle_id=None,
        )
        await server.call(token, "query_database")
        [row] = await server.rows("ops-run")

    assert (row.tool_name, row.role) == ("query_database", AgentRole.OPS_MONITOR)
    assert row.error is not None and row.error.startswith("Invalid arguments for query_database")


async def test_unattributable_context_is_log_only() -> None:
    async with _serve() as server:
        token = server.register(cycle_id=None, run_id=None)
        with structlog.testing.capture_logs() as logs:
            await server.call(token, "get_notes")
        assert await server.store.get_all_tool_calls(limit=10) == []
    assert len(_tool_call_logs(logs)) == 1


async def test_budget_calls_equal_unrefused_rows_across_subagents() -> None:
    """The run tree's budget counts exactly the calls audited as not refused —
    every outcome included — except the risk-rejection domain row, which the
    order tool writes beside its own."""
    async with _serve() as server:
        budget = ToolBudget.for_run(call_limit=6, delegate_share=0.5)
        parent_context = make_run_context(
            cycle_id=server.cycle_id,
            run_id=server.cycle_id,
            read_only=False,
            tool_budget=budget,
            risk_overrides=RiskLimits(blocked_symbols=["AAPL"]),
        )
        parent = server.registry.register(parent_context, make_settings())
        delegate = server.registry.register(
            replace(parent_context, delegated=True, subagent_name="researcher"), make_settings()
        )
        order = {"symbol": "AAPL", "qty": 1, "side": "buy", "order_type": "limit"}
        await server.call(parent, "get_notes")
        await server.call(delegate, "get_stock_snapshots", {"symbols": "AAPL"})
        await server.call(parent, "get_trade_history", {"limit": 101})
        refused = await server.call(delegate, "get_stock_snapshots", {"symbols": "AAPL"})
        await server.call(parent, "place_stock_order", {**order, "limit_price": 100})
        rows = await server.rows()

    assert refused is not None and refused.is_error
    counted = [r for r in rows if not r.refused and r.tool_name != RISK_REJECTION_AUDIT_TOOL]
    assert len(counted) == budget.calls == 4
    assert [r.tool_name for r in rows if r.refused] == ["get_stock_snapshots"]
    [domain_row] = [r for r in rows if r.tool_name == RISK_REJECTION_AUDIT_TOOL]
    assert domain_row.run_id == server.cycle_id


# ── the invalid-argument message ─────────────────────────────────────────────


def _validation_error(fn: Callable[..., Any], **kwargs: Any) -> PydanticValidationError:
    with pytest.raises(PydanticValidationError) as excinfo:
        validate_call(fn)(**kwargs)
    return excinfo.value


def _no_args() -> None: ...


def _bounded(limit: Annotated[int, Field(le=20)] = 5) -> None: ...


def _snapshots(symbols: str) -> None: ...


def _order(symbol: str, *, side: str) -> None: ...


def _bars(
    symbol: str, timeframe: str = "1Day", limit: Annotated[int, Field(le=1000)] = 1
) -> None: ...


class _Leg(BaseModel):
    symbol: str
    side: str
    ratio: int


def _spread(legs: list[_Leg]) -> None: ...


class TestInvalidArgumentsText:
    def test_renders_each_shape(self) -> None:
        cases = [
            (
                "get_notes",
                _validation_error(_no_args, notes=[], total_chars=1, budget_chars=2),
                [],
                'get_notes takes no arguments — got: "notes", "total_chars", "budget_chars".',
            ),
            (
                "get_cycle_history",
                _validation_error(_bounded, limit=50),
                ["limit"],
                (
                    "Invalid arguments for get_cycle_history: "
                    "limit: Input should be less than or equal to 20"
                ),
            ),
            (
                "get_stock_snapshots",
                _validation_error(_snapshots, symbols="AAPL", response_length="short", limit=5),
                ["symbols"],
                (
                    'Invalid arguments for get_stock_snapshots: unknown "response_length", "limit" '
                    "(accepted: symbols)"
                ),
            ),
            (
                "place_stock_order",
                _validation_error(_order, symbol="AAPL"),
                ["symbol", "side"],
                "Invalid arguments for place_stock_order: side: Missing required argument",
            ),
            (
                "get_stock_bars",
                _validation_error(_bars, symbol="AAPL", limit=5000, extra=1),
                ["symbol", "timeframe", "limit"],
                (
                    'Invalid arguments for get_stock_bars: unknown "extra" '
                    "(accepted: symbol, timeframe, limit); "
                    "limit: Input should be less than or equal to 1000"
                ),
            ),
        ]
        for tool, error, accepted, expected in cases:
            assert invalid_arguments_text(tool, error, accepted) == expected

    def test_empty_and_newline_keys_quoted_and_escaped(self) -> None:
        assert (
            invalid_arguments_text("get_trading_clock", _validation_error(_no_args, **{"": ""}), [])
            == 'get_trading_clock takes no arguments — got: "".'
        )
        assert (
            invalid_arguments_text(
                "get_trading_clock", _validation_error(_no_args, **{'}\n"x': 1}), []
            )
            == 'get_trading_clock takes no arguments — got: "}\\n\\"x".'
        )

    def test_long_name_clipped_before_quoting(self) -> None:
        text = invalid_arguments_text(
            "get_trading_clock", _validation_error(_no_args, **{"k" * 42: 1}), []
        )
        assert text == f'get_trading_clock takes no arguments — got: "{"k" * 40}".'

    def test_unknown_names_capped(self) -> None:
        error = _validation_error(_no_args, **{f"k{i}": i for i in range(11)})
        text = invalid_arguments_text("get_trading_clock", error, [])
        assert text.endswith('"k7" (+3 more).')
        assert '"k8"' not in text

    def test_details_capped(self) -> None:
        legs = [{"bad": i} for i in range(12)]
        text = invalid_arguments_text(
            "place_option_spread", _validation_error(_spread, legs=legs), ["legs"]
        )
        assert text.startswith(
            "Invalid arguments for place_option_spread: "
            "legs.0.symbol: Field required; legs.0.side: Field required; "
        )
        assert text.count("Field required") == 8
        assert text.endswith(" (+28 more)")


async def test_audit_write_failure_keeps_the_call_outcome() -> None:
    registry = RunContextRegistry()
    token = registry.register(make_run_context(), make_settings())
    tracker = AsyncMock()
    tracker.log_tool_call.side_effect = RuntimeError("db closed")
    middleware = AuditMiddleware(registry, tracker)

    async def refused(_context: object) -> Any:
        raise RefusedToolError("Research capacity for this run is spent")

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)),
        structlog.testing.capture_logs() as logs,
        pytest.raises(RefusedToolError, match="Research capacity"),
    ):
        await middleware.on_call_tool(call_ctx("get_notes"), refused)
    assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["tool_audit_failed"]
