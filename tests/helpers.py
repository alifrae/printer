"""Shared test helpers — importable by any test module."""

import asyncio
import dataclasses
import json
import os
import re
import socket
import uuid
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from decimal import Decimal
from functools import cache
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import mcp.types as mt
import pytest
import structlog
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from curl_cffi.const import CurlECode
from curl_cffi.requests import Response as CurlResponse
from curl_cffi.requests import exceptions as ce
from fastapi import FastAPI
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult

from evals.checkouts import git
from evals.scenarios import Scenario
from printer.agents.sleep.dream_deps import DreamDeps
from printer.agents.sleep.feed_streams import AlpacaNewsStream, FeedStreamManager, NewsSourceMonitor
from printer.agents.sleep.health import SleepAgentHealth
from printer.agents.sleep.numeric_triggers import OptimizedWatcher
from printer.agents.sleep.relevance import EmbeddingGate
from printer.brokers import SessionBrokers
from printer.brokers.kalshi.broker import KalshiBroker
from printer.config import RiskLimits, Settings
from printer.core.manager import StrategyManager
from printer.core.risk import RiskManager
from printer.core.services import SessionServices
from printer.core.sleep_phase import RoleHarnesses, SleepDeps
from printer.core.strategy import Strategy
from printer.core.virtual_book import VirtualBook
from printer.dashboard.deps import DashboardServices
from printer.harnesses.base import AgentResult
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.mcp.auth import SCRIPT_CALLER_HEADER
from printer.mcp.host import build_tool_catalog
from printer.mcp.notices import RunNotices
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.serve import bind_loopback, serving
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.research.web_fetch import WebFetchClient
from printer.prompts.builder import (
    BookRisk,
    CycleArrival,
    LiveCycleState,
    MemoryContext,
    build_cycle_prompt,
)
from printer.scripted.base import ScriptContext
from printer.support.alerts import NOOP_ALERTS, AlertManager
from printer.support.credentials import (
    Credential,
    Credentials,
    CredentialState,
    HarnessCredentials,
)
from printer.support.sandbox import Spawn
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.support.utils import generate_id
from printer.tracking._converters import row_to_watcher
from printer.tracking._helpers import _now, _now_iso
from printer.tracking._positions import _UPSERT_POSITION_SQL
from printer.tracking._runs import BudgetMetrics, TokenMetrics
from printer.tracking.models import (
    AgentRunStatus,
    CycleEvent,
    CycleStatus,
    SessionStatus,
    SettlementSource,
    StopReason,
    WatcherRowFull,
    split_metadata,
)
from printer.tracking.store import TrackingStore
from printer.trading.market_data import MarketDataProtocol
from printer.trading.models import (
    AccountSummary,
    Bar,
    MarketClock,
    MarketSnapshot,
    NewsArticle,
    OrderSide,
)
from printer.trading.sessions import ET
from tests.agent_fakes import (
    FakeOpenAIAuth,
    make_rate_limit_event,
    make_result_message,
    patch_sdk_client,
)

# ── Shared constants ─────────────────────────────────────────────────────────


def mock_response(status_code: int = 200, json_data: Any = None) -> httpx.Response:
    """Create a mock httpx.Response for testing HTTP clients."""
    return httpx.Response(
        status_code=status_code,
        json=json_data,
        request=httpx.Request("GET", "https://test"),
    )


def curl_transport_error(code: CurlECode, detail: str, *, status: int = 0) -> ce.RequestException:
    """A curl-level failure built the way curl_cffi raises one.

    ``status`` is what the partial response parsed: 0 when nothing arrived,
    200 when headers came before the body broke off.
    """
    msg = (
        f"Failed to perform, curl: ({int(code)}) {detail}. "
        "See https://curl.se/libcurl/c/libcurl-errors.html first for more details."
    )
    response = CurlResponse()
    response.status_code = status
    error: ce.RequestException = ce.code2error(code, msg)(msg, code, response)
    return error


def make_health() -> SleepAgentHealth:
    """Sleep-agent health tracker wired to the no-op alert manager."""
    return SleepAgentHealth(NOOP_ALERTS, session_id="test-session", strategy="test-strategy")


async def live_output(store: TrackingStore, run_id: str) -> str:
    """Every event's content for a run, joined, as the live stream delivers it."""
    events, _ = await store.get_live_output_incremental(run_id)
    return "".join(e.content for e in events)


async def closed_position_row(
    store: TrackingStore, session_id: str, symbol: str
) -> tuple[Decimal, Decimal]:
    """(qty, realized_pnl) from the raw store row.

    Fully-closed rows aren't visible via VirtualBook.get_position — read the
    store directly to assert on retained P&L history.
    """
    row = await store.get_session_position(session_id, symbol)
    assert row is not None
    return Decimal(row["qty"]), Decimal(row["realized_pnl"])


def frozen_datetime(instant: datetime) -> type[datetime]:
    """A ``datetime`` subclass whose ``now()`` returns *instant* in any tz.

    Monkeypatch a module's ``datetime`` attribute with it to pin wall-clock
    reads; parsing and construction still work: ``monkeypatch.setattr(
    "printer.core.risk.datetime", frozen_datetime(instant))``.
    """

    class _Frozen(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return instant.astimezone(tz) if tz is not None else instant

    return _Frozen


def ticking_datetime(start: datetime, step: timedelta) -> type[datetime]:
    """A ``datetime`` subclass whose ``now()`` moves *step* forward on every
    call, starting at ``start + step``; its ``last`` holds the latest reading.

    Patch it in like :func:`frozen_datetime` to give each write its own instant.
    """

    class _Ticking(datetime):
        last = start

        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            cls.last += step
            return cls.last.astimezone(tz) if tz is not None else cls.last

    return _Ticking


# ── Order and ledger journals ────────────────────────────────────────────────

_WRITE = re.compile(r"\s*(INSERT(?:\s+OR\s+\w+)?\s+INTO|UPDATE)\s+(?:main\.)?(\w+)", re.IGNORECASE)
_POSITION_JOURNALS = frozenset(
    {"fill_events", "settlements", "position_adjustments", "fee_corrections", "income_credits"}
)


class JournalGuard:
    """Checks each write a store runs keeps the order and position journals: an
    orders UPDATE follows its order_versions INSERT in the same transaction,
    and a transaction writing session_positions also writes a journal row.

    Runs as the connection's trace callback, seeing statements as SQLite
    executes them; violations collect for the fixture to fail on.
    """

    def __init__(self) -> None:
        self.violations: list[str] = []
        self.paused = False
        self._in_transaction = False
        self._begin()

    def _begin(self) -> None:
        self._archived = 0
        self._position_write: str | None = None
        self._journaled = False

    def _commit(self) -> None:
        if self._position_write is not None and not self._journaled:
            self.violations.append(f"position write with no journal row: {self._position_write}")
        self._begin()

    def trace(self, sql: str) -> None:
        if self.paused:
            return
        head = sql.lstrip().upper()
        if head.startswith("BEGIN"):
            self._in_transaction = True
            self._begin()
        elif head.startswith(("COMMIT", "END")):
            self._in_transaction = False
            self._commit()
        elif head.startswith("ROLLBACK"):
            self._in_transaction = False
            self._begin()
        elif write := _WRITE.match(sql):
            self._write(write.group(1).upper(), write.group(2).lower(), sql)
            if not self._in_transaction:
                self._commit()

    def _write(self, verb: str, table: str, sql: str) -> None:
        if table == "order_versions" and verb != "UPDATE":
            self._archived += 1
        elif table == "orders" and verb == "UPDATE":
            if self._archived:
                self._archived -= 1
            else:
                self.violations.append(f"orders UPDATE without its archived version: {sql}")
        elif table == "session_positions":
            self._position_write = sql
        elif table in _POSITION_JOURNALS and verb != "UPDATE":
            self._journaled = True


_GUARDS: weakref.WeakKeyDictionary[TrackingStore, JournalGuard] = weakref.WeakKeyDictionary()


async def guard_journals(store: TrackingStore) -> JournalGuard:
    """Trace *store*'s writes through a JournalGuard."""
    guard = JournalGuard()
    await store._conn.set_trace_callback(guard.trace)
    _GUARDS[store] = guard
    return guard


@asynccontextmanager
async def captured_sql(store: TrackingStore) -> AsyncIterator[list[str]]:
    """Every statement *store* runs inside, as SQLite expands it (parameters
    inlined); a journal guard on the store keeps tracing throughout."""
    guard = _GUARDS.get(store)
    statements: list[str] = []

    def trace(sql: str) -> None:
        statements.append(sql)
        if guard is not None:
            guard.trace(sql)

    await store._conn.set_trace_callback(trace)
    try:
        yield statements
    finally:
        await store._conn.set_trace_callback(guard.trace if guard is not None else None)


@contextmanager
def unguarded(store: TrackingStore) -> Iterator[None]:
    """Let *store* write around the journals — for tests that corrupt or seed
    ledger state on purpose."""
    guard = _GUARDS.get(store)
    if guard is None:
        yield
        return
    guard.paused = True
    try:
        yield
    finally:
        guard.paused = False


@contextmanager
def store_clock(instant: datetime) -> Iterator[None]:
    """Stamp every store write inside with *instant*, so a fixture written
    through the store's own methods — archived versions and journals
    included — lands at that time."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr("printer.tracking._helpers.datetime", frozen_datetime(instant))
        yield


# MAX_NOTES_CHARS's default: the notes budget a cycle states unless a strategy sets one.
NOTES_BUDGET = Settings.model_fields["max_notes_chars"].default


def make_arrival(**fields: Any) -> CycleArrival:
    """How a cycle arrives, as the session loop builds it: cycle 5 of a session
    started a day before, with *fields* in place of any part."""
    defaults: dict[str, Any] = {
        "cycle_number": 5,
        "session_started_at": datetime.now(UTC) - timedelta(days=1),
    }
    return CycleArrival(**(defaults | fields))


def cycle_prompt(
    performance_context: str = "",
    *,
    live: LiveCycleState,
    arrival: CycleArrival | None = None,
    risk: BookRisk | None = None,
    memory: MemoryContext | None = None,
    hook_output: str | None = None,
) -> str:
    """``build_cycle_prompt`` with what a cycle passes for any part not given:
    ``make_arrival()``, no risk limits, and the default notes budget."""
    return build_cycle_prompt(
        performance_context,
        live=live,
        arrival=arrival or make_arrival(),
        risk=risk or BookRisk(risk_limits=RiskLimits()),
        memory=memory or MemoryContext(notes_budget_chars=NOTES_BUDGET),
        hook_output=hook_output,
    )


@contextmanager
def prompt_clock(instant: datetime) -> Iterator[None]:
    """Pin the clock the cycle prompt reads to *instant*."""
    frozen = frozen_datetime(instant)
    with pytest.MonkeyPatch.context() as m:
        m.setattr("printer.prompts.builder.datetime", frozen)
        m.setattr("printer.support.utils.datetime", frozen)
        yield


def status_badge_html(word: str, css_class: str) -> str:
    """The status_badge macro's markup: a muted word behind a dot in its class's color."""
    dot = f"dot {css_class}".strip()
    return f'<span class="status-badge"><span class="{dot}" aria-hidden="true"></span>{word}</span>'


async def seed_position(
    store: TrackingStore,
    session_id: str,
    symbol: str,
    qty: str,
    avg_entry_price: str,
    realized_pnl: str,
    *,
    updated_at: str | None = None,
) -> None:
    """Write a ledger row directly, with no journal behind it (the replay check
    sees it as unjournaled)."""
    now = _now_iso()
    with unguarded(store):
        await store._write(
            _UPSERT_POSITION_SQL,
            (session_id, symbol, qty, avg_entry_price, realized_pnl, updated_at or now, now),
        )


TEST_MCP_URL = "http://127.0.0.1:9090/mcp"

SAMPLE_MCP = McpConfig.for_trading(TEST_MCP_URL, "test-token-abc")

SAMPLE_SESSION_ID = "test-session-123"


def loopback_socket() -> tuple[socket.socket, int]:
    """A listening loopback socket on a free port, and the port.

    Held until ``running_mcp_server`` serves it, so no other xdist worker can
    take the port in between — the race a probe-then-rebind port finder has.
    """
    sock = bind_loopback()
    return sock, int(sock.getsockname()[1])


@asynccontextmanager
async def running_mcp_server(mcp: FastMCP, sock: socket.socket) -> AsyncIterator[None]:
    """Serve a FastMCP over HTTP at ``/mcp`` on *sock* for the block's duration."""
    async with serving(mcp.http_app(path="/mcp"), sock):
        yield


# Generous bound for one roundtrip against a local in-process server.
_MCP_CLIENT_TIMEOUT = 60.0


# Generous for a loopback session bootstrap, which normally lands in <100ms.
_MCP_CONNECT_TIMEOUT = 15.0

# Teardown of a completed session; fastmcp bounds its own disconnect too.
_MCP_TEARDOWN_TIMEOUT = 10.0


@asynccontextmanager
async def production_mcp(
    web_fetch: WebFetchClient | None = None,
) -> AsyncIterator[tuple[FastMCP, RunContextRegistry, TrackingStore]]:
    """The unified MCP server with production middleware, over an in-memory store.

    Fake Alpaca creds let ``get_state`` resolve; broker and market data are mocks,
    so tools that never reach them (notes, anything refused) run for real. The
    store closes on exit even when the test fails — an open aiosqlite connection
    hangs the interpreter at exit.
    """
    registry = RunContextRegistry()
    store = await TrackingStore.create(db_path=Path(":memory:"))
    try:
        resources = UnifiedResources(
            settings=make_settings(),
            tracker=store,
            virtual_book=VirtualBook(store=store),
            registry=registry,
            mcp_http_url="http://127.0.0.1:0/mcp",
            brokers={MarketType.STOCKS: AsyncMock()},
            market_data={MarketType.STOCKS: AsyncMock()},
            web_fetch=web_fetch,
        )
        mcp = create_unified_mcp(resources)
        registry.set_tool_catalog(await build_tool_catalog(mcp))
        yield mcp, registry, store
    finally:
        await store.close()


async def mcp_client_roundtrip[T](
    port: int,
    token: str,
    fn: Callable[[Client[StreamableHttpTransport]], Awaitable[T]],
    *,
    headers: dict[str, str] | None = None,
    mode: str = "auto",
) -> T:
    """Run *fn* inside one bounded MCP client session against a local server.

    Bounds each phase — connect, the calls, and teardown — because the client
    has no overall timeout of its own, and an unbounded phase blocks the
    worker forever, which under xdist reads as the whole suite hanging. The
    connect bound is cancellation-safe: fastmcp's ``_connect`` tears down its
    half-started session task on ``CancelledError``. A teardown that outlives
    its bound after *fn* succeeded is suppressed — the result is in hand.
    """
    url = f"http://127.0.0.1:{port}/mcp"
    client: Client[StreamableHttpTransport] = Client(
        StreamableHttpTransport(
            url, headers={"Authorization": f"Bearer {token}", **(headers or {})}
        ),
        mode=mode,
    )
    await asyncio.wait_for(client.__aenter__(), timeout=_MCP_CONNECT_TIMEOUT)
    try:
        return await asyncio.wait_for(fn(client), timeout=_MCP_CLIENT_TIMEOUT)
    finally:
        with suppress(TimeoutError):
            await asyncio.wait_for(
                client.__aexit__(None, None, None), timeout=_MCP_TEARDOWN_TIMEOUT
            )


class CaptureEventSink:
    """Test EventSink that records block transitions and content as strings."""

    def __init__(self) -> None:
        self.received: list[str] = []

    async def emit(self, event: CycleEvent) -> None:
        tool_name, _, _ = split_metadata(event)
        parts = [str(event.event_type)]
        if tool_name:
            parts.append(tool_name)
        label = ":".join(parts)
        self.received.append(f"[block:{label}]")
        if event.content:
            self.received.append(event.content)


def make_output_capture() -> tuple[CaptureEventSink, list[str]]:
    """Create an EventSink that captures output and its collected list."""
    sink = CaptureEventSink()
    return sink, sink.received


@dataclass
class FakeToolResult:
    """Stand-in for the MCP ToolResult shape (text + is_error) used in script tests."""

    text: str
    is_error: bool = False


@dataclass
class DispatchMCPClient:
    """Async-context MCPClient stand-in that delegates ``call_tool`` to a callback."""

    dispatch: Callable[[str, dict[str, Any]], Awaitable[FakeToolResult]]

    async def __aenter__(self) -> DispatchMCPClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def call_tool(self, name: str, args: dict[str, Any]) -> FakeToolResult:
        return await self.dispatch(name, args)


@dataclass
class _BlockCapture:
    event_type: object
    tool_name: str | None = None
    tool_call_id: str | None = None
    parent_tool_use_id: str | None = None
    body: str = ""


@dataclass
class BlockCaptureSink:
    """EventSink that records each emitted event + body. Use when tests need
    to assert per-event types AND payloads (tool args, tool results)."""

    events: list[_BlockCapture] = field(default_factory=list)

    async def emit(self, event: CycleEvent) -> None:
        tool_name, tool_call_id, parent_tool_use_id = split_metadata(event)
        self.events.append(
            _BlockCapture(
                event_type=event.event_type,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                parent_tool_use_id=parent_tool_use_id,
                body=event.content,
            )
        )


class FakeScriptMCP:
    """MCP client stand-in for script tests: each tool call goes to the handler
    registered for it with ``on``, and is recorded in ``calls``.

    A handler is a value or a callable taking the args. A JSON-able result comes
    back as a successful tool result; a ``FakeToolResult`` comes back as is.
    """

    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def on(self, tool: str, handler: Any) -> None:
        self.handlers[tool] = handler

    async def call_tool(self, name: str, args: dict[str, Any]) -> FakeToolResult:
        self.calls.append((name, args))
        handler = self.handlers.get(name)
        if handler is None:
            raise AssertionError(f"unexpected tool call: {name}")
        result = handler(args) if callable(handler) else handler
        if isinstance(result, FakeToolResult):
            return result
        return FakeToolResult(text=json.dumps(result, default=str))


def script_context(mcp: FakeScriptMCP, sink: BlockCaptureSink | None = None) -> ScriptContext:
    """A ScriptContext whose tool calls go to *mcp*, its events to *sink*."""
    return ScriptContext(
        session_id="s1",
        mcp=mcp,  # type: ignore[arg-type]
        log=MagicMock(),
        sink=sink or BlockCaptureSink(),
    )


def make_mock_process(
    stdout_data: bytes = b"", stderr_data: bytes = b"", returncode: int = 0
) -> AsyncMock:
    """Create a mock async subprocess with StreamReader-based stdout/stderr."""
    mock_process = AsyncMock()

    stdout_reader = asyncio.StreamReader()
    stdout_reader.feed_data(stdout_data)
    stdout_reader.feed_eof()
    mock_process.stdout = stdout_reader

    stderr_reader = asyncio.StreamReader()
    stderr_reader.feed_data(stderr_data)
    stderr_reader.feed_eof()
    mock_process.stderr = stderr_reader

    mock_process.returncode = returncode
    mock_process.wait = AsyncMock()
    # A StreamWriter: write and close are plain calls, drain a coroutine.
    mock_process.stdin = MagicMock(drain=AsyncMock())

    return mock_process


def make_json_streaming_process(events: list[dict[str, object]], returncode: int = 0) -> AsyncMock:
    """Create a mock process that emits JSON Lines events on stdout."""
    import json as _json

    lines = [_json.dumps(e).encode() + b"\n" for e in events]
    stdout_data = b"".join(lines)
    return make_mock_process(stdout_data=stdout_data, returncode=returncode)


def harness_mock(
    harness_type: AgentHarnessType = AgentHarnessType.CLAUDE_AGENT_SDK,
    *,
    model: str = "test-model",
    effort: str = "medium",
) -> AsyncMock:
    """An AsyncMock harness that reports its type, model and effort as a real one does."""
    harness = AsyncMock()
    harness.harness_type = harness_type
    harness.model = model
    harness.effort = effort
    harness.credentials = None
    return harness


def capturing_alerts(
    url: str, *, dashboard_url: str | None = None
) -> tuple[AlertManager, list[httpx.Request]]:
    """An AlertManager for *url* whose POSTs land in the returned list."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    alerts = AlertManager(url, dashboard_url=dashboard_url)
    alerts._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return alerts, sent


def make_settings(**kwargs: object) -> Settings:
    """Create Settings with valid Alpaca credentials unless overridden."""
    defaults: dict[str, object] = {
        "alpaca_api_key": "test-key",
        "alpaca_secret_key": "test-secret",
        "kalshi_api_key_id": "",
        "kalshi_private_key": "",
    }
    defaults.update(kwargs)
    return Settings(**defaults)  # type: ignore[arg-type]


@cache
def kalshi_test_pem() -> str:
    """A throwaway RSA private key in PEM form (Kalshi auth parses one at construction)."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()


def make_kalshi_settings(**kwargs: object) -> Settings:
    """Create Settings with Kalshi credentials (no Alpaca)."""
    defaults: dict[str, object] = {
        "alpaca_api_key": "",
        "alpaca_secret_key": "",
        "kalshi_api_key_id": "test-kalshi-key",
        "kalshi_private_key": "test-kalshi-private-key",
    }
    defaults.update(kwargs)
    return Settings(**defaults)  # type: ignore[arg-type]


class KalshiRoutes:
    """Kalshi's HTTP API for a real ``KalshiBroker``: canned responses by path, requests recorded.

    A route serves its one response every time, or a list in order with the last
    repeating. Recorded query params are the strings sent on the wire.
    """

    def __init__(self, routes: Mapping[str, httpx.Response | list[httpx.Response]]) -> None:
        self._routes = {path: list(r) if isinstance(r, list) else r for path, r in routes.items()}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/trade-api/v2")
        self.calls.append((path, dict(request.url.params)))
        route = self._routes[path]
        if not isinstance(route, list):
            return route
        return route.pop(0) if len(route) > 1 else route[0]

    @property
    def paths(self) -> list[str]:
        return [path for path, _ in self.calls]


def kalshi_broker_over(routes: KalshiRoutes) -> KalshiBroker:
    """A real KalshiBroker whose HTTP requests go to ``routes``."""
    broker = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
    broker._client._http = httpx.AsyncClient(transport=httpx.MockTransport(routes))
    return broker


KALSHI_CUTOFF = datetime(2026, 9, 7, tzinfo=UTC)


def kalshi_cutoff_response() -> httpx.Response:
    """``/historical/cutoff`` with every boundary at ``KALSHI_CUTOFF``."""
    fields = (
        "market_settled_ts",
        "trades_created_ts",
        "orders_updated_ts",
        "market_positions_last_updated_ts",
    )
    return mock_response(json_data=dict.fromkeys(fields, KALSHI_CUTOFF.isoformat()))


def kalshi_trade_row(trade_id: str, created: str, ticker: str = "T") -> dict[str, object]:
    """A Kalshi public-trade payload: 1.50 YES contracts at $0.42."""
    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "taker_side": "yes",
        "count_fp": "1.50",
        "yes_price_dollars": "0.4200",
        "no_price_dollars": "0.5800",
        "created_time": created,
    }


def make_fmp_settings(**kwargs: object) -> Settings:
    """Create Settings with FMP credentials (no Alpaca or Kalshi)."""
    defaults: dict[str, object] = {
        "alpaca_api_key": "",
        "alpaca_secret_key": "",
        "kalshi_api_key_id": "",
        "kalshi_private_key": "",
        "fmp_api_key": "test-fmp-key",
    }
    defaults.update(kwargs)
    return Settings(**defaults)  # type: ignore[arg-type]


def mock_fmp_client() -> AsyncMock:
    """Create a mock FmpClient with async context manager support."""
    mock = AsyncMock()
    mock.__aenter__.return_value = mock
    return mock


def make_strategy(**overrides: object) -> Strategy:
    """Create a Strategy with sensible defaults."""
    defaults: dict[str, object] = {
        "name": "test-strategy",
        "strategy": "Buy tech stocks on dips",
        "harness": "claude_agent_sdk",
        "model": "opus",
    }
    defaults.update(overrides)
    return Strategy(**defaults)  # type: ignore[arg-type]


def make_services(
    store: TrackingStore,
    settings: Settings | None = None,
    *,
    run_context_registry: RunContextRegistry | None = None,
    mcp_http_url: str = "",
    alert_manager: AlertManager = NOOP_ALERTS,
    feed_streams: FeedStreamManager | None = None,
    embedding_gate: EmbeddingGate | None = None,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    openai_auth: OpenAIAuth | None = None,
) -> SessionServices:
    """``SessionServices`` over *store*: fresh registries, feeds and gate, no
    credentials, a fake OpenAI auth, no MCP URL and no-op alerts unless given."""
    return SessionServices(
        settings=make_settings() if settings is None else settings,
        store=store,
        run_context_registry=(
            RunContextRegistry() if run_context_registry is None else run_context_registry
        ),
        mcp_http_url=mcp_http_url,
        alert_manager=alert_manager,
        feed_streams=FeedStreamManager() if feed_streams is None else feed_streams,
        embedding_gate=EmbeddingGate() if embedding_gate is None else embedding_gate,
        background_tasks=BackgroundTaskRegistry() if background_tasks is None else background_tasks,
        credentials={} if credentials is None else credentials,
        openai_auth=FakeOpenAIAuth() if openai_auth is None else openai_auth,
    )


def make_sleep_deps(
    store: TrackingStore,
    stop_requested: asyncio.Event,
    *,
    services: SessionServices | None = None,
    session_id: str = "s1",
    strategy: Strategy | None = None,
    harnesses: RoleHarnesses | None = None,
    wake: asyncio.Event | None = None,
    log: Any = None,
) -> SleepDeps:
    """``SleepDeps`` for session *session_id* over *store*, with a no-op health
    tracker, and fresh services, a test strategy and mock role harnesses unless
    given."""
    if harnesses is None:
        harnesses = RoleHarnesses(
            watcher=harness_mock(),
            dreamer=harness_mock(),
            screen=harness_mock(),
            light=harness_mock(),
            advisor=harness_mock(),
            optimizer=harness_mock(),
        )
    return SleepDeps(
        services=make_services(store) if services is None else services,
        session_id=session_id,
        strategy=make_strategy() if strategy is None else strategy,
        harnesses=harnesses,
        stop_requested=stop_requested,
        wake=wake,
        log=structlog.get_logger() if log is None else log,
        health=make_health(),
    )


def make_dream_deps(
    store: TrackingStore,
    *,
    strategy: Strategy,
    settings: Settings,
    session_id: str = "s1",
    mcp_http_url: str = TEST_MCP_URL,
    risk_overrides: RiskLimits | None = None,
    run_context_registry: RunContextRegistry | None = None,
    log: Any = None,
    stop_requested: asyncio.Event | None = None,
) -> DreamDeps:
    """A ``DreamDeps`` for session *session_id* over *store*: the test MCP
    URL, default limits, a fresh registry and the default logger unless given."""
    return DreamDeps(
        session_id=session_id,
        strategy=strategy,
        risk_overrides=RiskLimits() if risk_overrides is None else risk_overrides,
        settings=settings,
        store=store,
        run_context_registry=(
            RunContextRegistry() if run_context_registry is None else run_context_registry
        ),
        mcp_http_url=mcp_http_url,
        log=structlog.get_logger() if log is None else log,
        stop_requested=stop_requested,
    )


# Without a password the dashboard answers only a loopback Host.
DASHBOARD_URL = "http://127.0.0.1:8080"


def fake_services(
    store: object, *, brokers: SessionBrokers | None = None, market_data: object = None
) -> DashboardServices:
    """The dashboard's services over *store*, with *brokers* (none by default) and
    *market_data* (none by default) and an MCP host nothing calls."""
    from printer.mcp.host import McpHost

    return DashboardServices(
        store=cast(TrackingStore, store),
        mcp_host=MagicMock(spec=McpHost),
        brokers=brokers or SessionBrokers(),
        market_data=cast(Any, market_data or {}),
    )


def override_services(app: FastAPI, **changes: Any) -> None:
    """Swap fields (``brokers``, ``market_data``) of the services *app*'s routes get,
    keeping the rest of its override."""
    from printer.dashboard.deps import get_services

    services = dataclasses.replace(app.dependency_overrides[get_services](), **changes)
    app.dependency_overrides[get_services] = lambda: services


def mock_session_brokers(
    *,
    alpaca: AsyncMock | None = None,
    kalshi: AsyncMock | None = None,
) -> SessionBrokers:
    """Build a ``SessionBrokers`` with the given mocks in ``stocks``/``crypto``/``prediction``.

    Dataclass annotations aren't enforced at runtime, so ``AsyncMock`` instances
    slot in fine.  Pass the result via ``session_brokers=mock_session_brokers(...)``
    to ``run_cycle`` / ``run_strategy_loop`` / ``resume_strategy_loop``.
    """
    from printer.brokers import SessionBrokers

    return SessionBrokers(
        stocks=alpaca,  # type: ignore[arg-type]
        crypto=alpaca,  # type: ignore[arg-type]
        prediction=kalshi,  # type: ignore[arg-type]
    )


async def make_populated_registry(
    *, settings: Settings, store: TrackingStore
) -> RunContextRegistry:
    """Build a ``RunContextRegistry`` with the real tool catalog populated.

    Spins up an ephemeral FastMCP server, registers every tool, and snapshots
    its tag set into the registry. The FastMCP instance is discarded; only the
    registry survives. Used by tests that need ``compute_run_context_tools`` /
    ``allowed_tools`` to return realistic results against the production tool
    set.
    """
    from contextlib import asynccontextmanager

    from fastmcp import FastMCP

    from printer.mcp.host import build_tool_catalog
    from printer.mcp.server import register_all_tools
    from printer.mcp.state import UnifiedResources

    registry = RunContextRegistry()
    resources = UnifiedResources(
        settings=settings,
        tracker=store,
        virtual_book=VirtualBook(store=store),
        registry=registry,
        mcp_http_url=TEST_MCP_URL,
    )

    @asynccontextmanager
    async def lifespan(_app: FastMCP):  # type: ignore[no-untyped-def]
        yield resources

    mcp = FastMCP("test-registry", lifespan=lifespan)
    register_all_tools(mcp, settings, registry)
    registry.set_tool_catalog(await build_tool_catalog(mcp))
    return registry


def mock_mcp_host(
    *,
    alpaca: AsyncMock | None = None,
    kalshi: AsyncMock | None = None,
) -> AsyncMock:
    """Build a duck-typed ``McpHost`` mock that yields the given broker mocks.

    Use with ``manager.configure_mcp(registry, url, host=mock_mcp_host(...))``
    so ``StrategyManager._session_brokers_for`` and ``_get_reconcile_brokers``
    can resolve a broker pool.
    """
    from printer.brokers.names import BrokerName

    host = AsyncMock()
    by_name: dict[BrokerName, object] = {}
    if alpaca is not None:
        by_name[BrokerName.ALPACA] = alpaca
    if kalshi is not None:
        by_name[BrokerName.KALSHI] = kalshi
    host.brokers_by_name = by_name
    host.session_brokers = lambda _markets=None: mock_session_brokers(alpaca=alpaca, kalshi=kalshi)
    return host


def mock_alpaca_client() -> AsyncMock:
    """Create a mock AlpacaClient with valid responses for all common methods.

    Configured as an async context manager that returns itself, matching
    the real ``async with AlpacaClient(settings) as client:`` pattern.
    """
    from printer.brokers.names import BrokerName

    mock = AsyncMock()
    mock.name = BrokerName.ALPACA
    now = datetime.now(UTC)
    mock.get_crypto_fee_activities.return_value = {}
    mock.get_corporate_actions.return_value = []
    mock.get_income_activities.return_value = []
    mock.get_clock.return_value = MarketClock(
        timestamp=now, is_open=True, next_open=now, next_close=now
    )
    mock.get_account.return_value = AccountSummary(
        equity=Decimal("100000"),
        cash=Decimal("50000"),
        buying_power=Decimal("200000"),
        portfolio_value=Decimal("100000"),
        daily_pnl=Decimal("0"),
    )
    # (equity, buying_power, cash) — margin account so buying_power > cash.
    mock.get_account_summary.return_value = (
        Decimal("100000"),
        Decimal("200000"),
        Decimal("50000"),
    )
    mock.get_positions.return_value = []
    mock.get_orders_since.return_value = []
    mock.cancel_order.return_value = None
    # estimate_fee_in_base is sync — AsyncMock would return a coroutine.
    mock.estimate_fee_in_base = Mock(return_value=Decimal("0"))
    mock.__aenter__.return_value = mock
    return mock


def batch_market_fetcher(
    get_market: Callable[[str], Awaitable[Any]],
) -> Callable[[list[str]], Awaitable[dict[str, Any]]]:
    """Adapt a per-ticker ``get_market`` callable into the batch ``ticker -> Market``
    fetcher that ``enrich_contract_positions`` / ``get_markets_by_tickers`` callers
    expect. Fail-soft like the real broker: a ticker whose fetch raises is simply
    absent from the map.
    """

    async def _fetch(tickers: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for t in tickers:
            try:
                market = await get_market(t)
            except Exception:
                continue
            out[market.ticker] = market
        return out

    return _fetch


def wire_batch_markets(client: AsyncMock) -> None:
    """Wire a mock Kalshi broker's ``get_markets_by_tickers`` to delegate to its
    per-ticker ``get_market`` mock, so settlement/enrichment tests can keep
    configuring ``client.get_market`` while production calls the batch fetcher.
    """
    client.get_markets_by_tickers.side_effect = batch_market_fetcher(client.get_market)


def mock_kalshi_client() -> AsyncMock:
    """Create a mock KalshiClient with valid responses for all common methods."""
    from printer.brokers.names import BrokerName
    from printer.trading.prediction import Balance, Market, MarketStatus

    mock = AsyncMock()
    mock.name = BrokerName.KALSHI
    # estimate_fee_in_base is sync — AsyncMock would return a coroutine.
    mock.estimate_fee_in_base = Mock(return_value=Decimal("0"))
    mock.get_balance.return_value = Balance(
        balance=Decimal("500"),
        portfolio_value=Decimal("500"),
    )
    # Kalshi has no margin — buying_power and cash are the same value.
    mock.get_account_summary.return_value = (Decimal("500"), Decimal("500"), Decimal("500"))
    mock.get_events.return_value = []
    mock.get_markets.return_value = ([], None)
    mock.get_market.return_value = Market(
        ticker="TEST-MARKET",
        event_ticker="TEST-EVENT",
        title="Test Market",
        status=MarketStatus.ACTIVE,
        yes_bid=Decimal("0.50"),
        yes_ask=Decimal("0.55"),
        no_bid=Decimal("0.45"),
        no_ask=Decimal("0.50"),
        last_price=Decimal("0.52"),
        volume=100,
        open_interest=50,
    )
    mock.get_orders.return_value = []
    mock.get_positions.return_value = []
    mock.submit_order.return_value = None
    mock.cancel_order.return_value = None
    mock.__aenter__.return_value = mock
    return mock


# ── Shared test infrastructure ──────────────────────────────────────────────


def make_ctx(state: object) -> Mock:
    """Create a mock MCP context that returns the given server state."""
    ctx = Mock()
    ctx.lifespan_context = state
    return ctx


async def create_test_cycle(store: TrackingStore, session_id: str = "test-session") -> str:
    """Create a test cycle in the tracking store (satisfies FK constraints)."""
    return await store.create_cycle(
        harness="test",
        model="test",
        agent_role=AgentRole.AGENT,
        strategy_name="test-strategy",
        session_id=session_id,
    )


_SENTINEL = object()


async def resolve_test_cycle_id(
    store: TrackingStore,
    cycle_id: str | object | None = _SENTINEL,
    session_id: str = "test-session",
) -> str | None:
    """Resolve cycle_id for test state factories.

    When cycle_id is the sentinel (default), creates a real cycle in the DB.
    Otherwise passes through the explicit value.
    """
    if cycle_id is _SENTINEL:
        return await create_test_cycle(store, session_id)
    return cycle_id  # type: ignore[return-value]


async def make_base_state_kwargs(
    tracking_store: TrackingStore,
    risk_limits: RiskLimits | None = None,
    cycle_id: str | object | None = _SENTINEL,
    session_id: str = "test-session",
    read_only: bool = False,
    settings_factory: Callable[..., Settings] | None = None,
    capital_allocation: Decimal | object | None = _SENTINEL,
) -> dict[str, Any]:
    """Build kwargs common to all server state constructors.

    Handles risk limits, settings, RiskManager, cycle_id resolution,
    virtual book creation, and all shared fields. Callers add broker-specific
    fields (trading/market_data clients) before constructing the state.
    """
    effective_risk = risk_limits or RiskLimits()
    factory = settings_factory or make_settings
    settings = factory(risk=effective_risk)
    resolved_cycle_id = await resolve_test_cycle_id(tracking_store, cycle_id, session_id)
    # Default: use max_exposure as capital_allocation for backward compat in tests
    alloc = effective_risk.max_exposure if capital_allocation is _SENTINEL else capital_allocation
    return {
        "settings": settings,
        "risk": RiskManager(effective_risk, settings.portfolio_risk),
        "tracker": tracking_store,
        "virtual_book": VirtualBook(tracking_store),
        "alert_manager": NOOP_ALERTS,
        "cycle_id": resolved_cycle_id,
        "session_id": session_id,
        "strategy_name": "test-strategy",
        "read_only": read_only,
        "capital_allocation": alloc,
        "role": AgentRole.AGENT,
        "run_id": None,
        "subagent_name": "",
        "unrestricted": False,
        "notes_budget_chars": settings.max_notes_chars,
    }


async def fake_loop(*args: object, **kwargs: object) -> None:
    """Fake strategy loop that waits for shutdown. Use as run_strategy_loop side_effect."""
    shutdown = args[2]  # shutdown is the 3rd positional arg
    await shutdown.wait()  # type: ignore[union-attr]


async def start_then_stop(manager: StrategyManager, name: str) -> str:
    """Start strategy *name* and stop it through ``stop_session``; returns the session's
    id once its loop has marked it STOPPED and exited, as the real loop does. Makes no
    manager call after the stop, so the finished loop's entry stays registered."""

    async def loop(
        _strategy: object,
        services: SessionServices,
        stop_requested: asyncio.Event,
        *,
        session_id: str,
        **_kwargs: object,
    ) -> None:
        await stop_requested.wait()
        await services.store.complete_session(session_id, SessionStatus.STOPPED)

    with patch("printer.core.manager.run_strategy_loop", side_effect=loop):
        session_id = await manager.start_strategy(name)
        [entry] = manager.list_active()
        assert await manager.stop_session(session_id)
        await entry.task
    return session_id


# ── Market data factories ────────────────────────────────────────────────


def make_bar(
    symbol: str = "SPY", close: Decimal = Decimal("540"), timestamp: datetime | None = None
) -> Bar:
    return Bar(
        symbol=symbol,
        timestamp=timestamp or datetime.now(UTC),
        open=Decimal("538"),
        high=Decimal("543"),
        low=Decimal("537"),
        close=close,
        volume=Decimal("1000000"),
    )


def summary_tiles(page: str) -> dict[str, str]:
    """Each summary tile on *page*, by label: the text under it, caption included."""
    tiles = re.findall(r"<strong>([^<]+)</strong><br>(.*?)</article>", page, re.S)
    return {
        unescape(label): " ".join(re.sub(r"<[^>]+>", "", unescape(body)).split())
        for label, body in tiles
    }


def money(figure: str) -> Decimal:
    """A dashboard dollar figure ("+$1,234.50", "$80.00") as a Decimal."""
    return Decimal(figure.replace("$", "").replace(",", ""))


#: A sessions-table row's equity: the first plain figure after its status cell.
ROW_EQUITY = re.compile(r'<td class="rc-meta">.*?</td>\s*<td class="num">([^<]+)</td>', re.S)


def make_snapshot(
    symbol: str = "SPY",
    price: Decimal = Decimal("542.31"),
    prev_close: Decimal = Decimal("540.12"),
    *,
    bar_close: Decimal | None = None,
    bar_timestamp: datetime | None = None,
) -> MarketSnapshot:
    """Snapshot whose daily bar closes at *price* unless ``bar_close`` splits them
    (a live print away from the bar's close); ``bar_timestamp`` backdates the bars."""
    return MarketSnapshot(
        symbol=symbol,
        latest_trade_price=price,
        bid_price=price - Decimal("0.01"),
        ask_price=price + Decimal("0.01"),
        daily_bar=make_bar(
            symbol, close=price if bar_close is None else bar_close, timestamp=bar_timestamp
        ),
        previous_daily_bar=make_bar(symbol, close=prev_close, timestamp=bar_timestamp),
    )


def make_news_article(headline: str = "Market rallies on Fed news") -> NewsArticle:
    return NewsArticle(
        id=1,
        headline=headline,
        source="Benzinga",
        summary="Summary text",
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


class ManualClock:
    """A clock a test moves by hand; pass the instance as a ``now_fn``."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def clock_datetime(clock: ManualClock) -> type[datetime]:
    """A ``datetime`` subclass whose ``now()`` reads *clock*; patch it in like
    :func:`frozen_datetime`."""

    class _Clocked(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return clock.now.astimezone(tz) if tz is not None else clock.now

    return _Clocked


class FakeNewsFeed:
    """Alpaca's news endpoint as the shared feed stream queries it.

    ``start`` filters on ``updated_at`` and results come newest ``updated_at``
    first. Ids in
    ``contentless`` are hidden when ``exclude_contentless`` is set, so an
    article can be visible headline-only first and gain its content later.
    ``during_fetch`` runs mid-request, to model a slow multi-page fetch.
    """

    def __init__(self) -> None:
        self.visible: list[NewsArticle] = []
        self.contentless: set[int] = set()
        self.during_fetch: Callable[[], None] | None = None
        self.error: Exception | None = None
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def get_news(
        self,
        symbols: list[str] | None = None,
        limit: int = 10,
        include_content: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
        exclude_contentless: bool = False,
    ) -> list[NewsArticle]:
        self.calls.append(
            {"limit": limit, "start": start, "exclude_contentless": exclude_contentless}
        )
        if self.error is not None:
            raise self.error
        if self.during_fetch is not None:
            self.during_fetch()
        found = [
            a
            for a in self.visible
            if (start is None or a.updated_at >= start)
            and not (exclude_contentless and a.id in self.contentless)
        ]
        found.sort(key=lambda a: (a.updated_at, a.id), reverse=True)
        return found[:limit]

    async def close(self) -> None:
        self.closed = True


class NewsFixture:
    """A real ``AlpacaNewsStream`` on a :class:`FakeNewsFeed`, driven poll by poll."""

    def __init__(self, start: datetime) -> None:
        self.feed = FakeNewsFeed()
        self.clock = ManualClock(start)
        self.alerts = MagicMock(spec=AlertManager)
        self.stream = AlpacaNewsStream(
            cast(MarketDataProtocol, self.feed),
            source_monitor=NewsSourceMonitor(self.alerts),
            now_fn=self.clock,
        )

    @classmethod
    async def seeded(cls, start: datetime) -> Self:
        """A fixture whose stream has completed a first fetch that found nothing."""
        news = cls(start)
        await news.fetch(advance=0)
        return news

    async def fetch(self, *articles: NewsArticle, advance: float = 5) -> None:
        """Move the clock, make *articles* visible and run one stream poll."""
        self.clock.advance(advance)
        self.feed.visible += articles
        await self.stream._fetch_once()


# ── MCP middleware test scaffolding ──────────────────────────────────────────
# Shared by the middleware suites (deadline, tool budget, …): a minimal run
# context, the request/call shapes the middlewares read, and a counting
# call_next stub.


def make_run_context(**overrides: Any) -> AgentRunContext:
    """A minimal ``AgentRunContext`` for middleware tests; override any field."""
    defaults: dict[str, Any] = {
        "cycle_id": "c1",
        "session_id": "s1",
        "strategy_name": "t",
        "read_only": True,
        "risk_overrides": RiskLimits(),
        "unrestricted": False,
        "capital_allocation": Decimal("0"),
        "market_types": frozenset({MarketType.STOCKS}),
        "role": AgentRole.AGENT,
        "harness": AgentHarnessType.CLAUDE_AGENT_SDK,
        "model": "sonnet",
        "effort": "low",
        "run_id": "c1",
        "strategy_tools": StrategyToolFilters(),
    }
    return AgentRunContext(**{**defaults, **overrides})


def fake_request(token: str, *, script: bool = False) -> Any:
    """The request shape ``bearer_token_from_request`` reads; *script* adds the
    tag the workspace ``mcp_tools.py`` client sends."""
    headers = {"authorization": f"Bearer {token}"}
    if script:
        headers[SCRIPT_CALLER_HEADER] = "script"
    return SimpleNamespace(headers=headers, state=SimpleNamespace())


def call_ctx(tool_name: str) -> Any:
    """The middleware-context shape ``on_call_tool`` reads."""
    return SimpleNamespace(message=SimpleNamespace(name=tool_name, arguments={"a": 1}))


class RecordingCallNext:
    """call_next stub that counts invocations — a refused call must never reach it."""

    def __init__(self, result: Any) -> None:
        self._result = result
        self.calls = 0

    async def __call__(self, _context: object) -> Any:
        self.calls += 1
        return self._result


def registered_contexts(registry: RunContextRegistry) -> list[AgentRunContext]:
    """The AgentRunContexts currently registered (live tokens only)."""
    return [entry.context for entry in registry._by_token.values()]


def seed_registry_token(
    registry: RunContextRegistry, token: str, run_context: AgentRunContext
) -> None:
    """Register *run_context* under a caller-chosen *token* (skips tool resolution)."""
    from printer.mcp.run_context import _RunEntry

    registry._by_token[token] = _RunEntry(
        context=run_context,
        allowed_tools=frozenset(),
        notices=RunNotices.for_context(run_context),
    )


def make_notice_board(**context_overrides: Any) -> RunNotices:
    """A ``RunNotices`` board built through the production factory path."""
    return RunNotices.for_context(make_run_context(**context_overrides))


def tool_result(text: str = "data") -> ToolResult:
    """The middleware-suite ToolResult fixture: one text block plus
    structuredContent carrying tool data that stamps must not clobber."""
    return ToolResult(
        content=[mt.TextContent(type="text", text=text)],
        structured_content={"value": 42},
    )


def result_texts(result: ToolResult) -> list[str]:
    """The text-block contents of a ToolResult, in order."""
    return [b.text for b in result.content if isinstance(b, mt.TextContent)]


# ── DB seed helpers ──────────────────────────────────────────────────────────

# Empty OptimizedWatcher serialization — for tests calling store.create_watcher
# that don't care about extracted triggers. Schema-derived so it stays in sync.
EMPTY_TRIGGERS_JSON = OptimizedWatcher().model_dump_json()


async def record_agent_run(
    store: TrackingStore,
    *,
    run_id: str,
    agent_type: AgentRole,
    session_id: str | None,
    cycle_id: str | None,
    started_at: datetime,
    ended_at: datetime,
    duration_ms: int,
    status: str,
    prompt: str = "",
    result_json: str | None = None,
    token_metrics: TokenMetrics | None = None,
    parent_run_id: str | None = None,
    error: str | None = None,
) -> None:
    """Seed a finished agent_runs row via the production start + complete writes."""
    await store.start_agent_run(
        run_id=run_id,
        agent_type=agent_type,
        session_id=session_id,
        cycle_id=cycle_id,
        started_at=started_at,
        prompt=prompt,
        parent_run_id=parent_run_id,
    )
    await store.complete_agent_run(
        run_id,
        status=status,
        ended_at=ended_at,
        duration_ms=duration_ms,
        result_json=result_json,
        token_metrics=token_metrics,
        error=error,
    )


async def seed_session(store: TrackingStore, *, harness: str = "claude_agent_sdk") -> str:
    """Create a minimal session in the store and mark it running."""
    session_id = uuid.uuid4().hex[:16]
    await store.create_session(session_id, "test-strategy", harness, "claude-opus-4-8")
    await store.mark_session_running(session_id)
    return session_id


async def seed_rate_limited(store: TrackingStore, session_id: str, since: datetime) -> None:
    """A session's rate-limit streak from *since*, asleep before its next try as the
    orchestrator leaves it."""
    cycle_id = await create_test_cycle(store, session_id)
    await store.set_next_wake_at(session_id, cycle_id, datetime.now(UTC) + timedelta(minutes=1))
    await store.set_streak_starts(
        session_id, rate_limited_since=since, failing_since=None, failing_reason=None
    )


async def backdate_session(store: TrackingStore, session_id: str, started_at: datetime) -> None:
    """Move a session's started_at into the past (for calendar range tests)."""
    await store._conn.execute(
        "UPDATE sessions SET started_at = ? WHERE id = ?",
        (started_at.isoformat(), session_id),
    )


async def backdate_session_end(
    store: TrackingStore, session_id: str, *, days: int = 0, hours: int = 0
) -> None:
    """Move a stopped session's ended_at into the past, as a long pause looks."""
    stopped_at = datetime.now(UTC) - timedelta(days=days, hours=hours)
    await store._conn.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        (stopped_at.isoformat(), session_id),
    )
    await store._conn.commit()


async def seed_recorded_close(
    store: TrackingStore,
    session_id: str,
    symbol: str,
    qty: str,
    entry: str,
    price: str,
    *,
    note: str | None = None,
) -> None:
    """A position the session bought through the journal, then closed outside
    Printer and recorded by the operator at *price*."""
    order_id = f"open-{symbol}"
    await store.virtual_book.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{session_id[:8]}-{order_id}",
        session_id=session_id,
        strategy_name="test-strategy",
        symbol=symbol,
        side=OrderSide.BUY,
        qty=Decimal(qty),
        order_type="limit",
        limit_price=Decimal(entry),
    )
    await store.virtual_book.record_fill_and_status(
        order_id, Decimal(qty), Decimal(entry), "filled"
    )
    await store.virtual_book.record_settlement(
        session_id, symbol, Decimal(price), source=SettlementSource.OPERATOR, note=note
    )


async def seed_stopped_session(
    store: TrackingStore,
    *,
    positions: dict[str, str] | None = None,
    market: MarketType | None = None,
    strategy: str = "test-strategy",
    reason: StopReason = StopReason.GRACEFUL,
    ended_hours_ago: int = 0,
) -> str:
    """A created→running→STOPPED session, optionally with open positions."""
    sid = uuid.uuid4().hex[:16]
    kwargs = {"market": market} if market is not None else {}
    await store.create_session(sid, strategy, "claude_agent_sdk", "opus", **kwargs)
    await store.mark_session_running(sid)
    await store.complete_session(sid, SessionStatus.STOPPED, reason=reason)
    if ended_hours_ago:
        await backdate_session_end(store, sid, hours=ended_hours_ago)
    for sym, qty in (positions or {}).items():
        await seed_position(store, sid, sym, qty, "100.00", "0")
    return sid


async def seed_idle(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    *,
    idle_days: float = 20,
    cash: str | None = "1000",
    equity: str | None = None,
) -> None:
    """Make a session idle enough to force a review: its runs backdated
    *idle_days* (no fills ever), plus a current snapshot unless *cash* is None."""
    await backdate_runs(store, session_id, datetime.now(UTC) - timedelta(days=idle_days))
    if cash is not None:
        await store.log_portfolio_snapshot(
            cycle_id,
            equity=Decimal(equity or cash),
            buying_power=Decimal(cash),
            total_pnl=Decimal("0"),
            session_id=session_id,
            cash=Decimal(cash),
        )


async def backdate_runs(store: TrackingStore, session_id: str, started_at: datetime) -> None:
    """Move every agent_runs row of a session into the past, in order: the
    newest lands at *started_at*."""
    cursor = await store._conn.execute(
        "SELECT id, started_at FROM agent_runs WHERE session_id = ?", (session_id,)
    )
    rows = [
        (row["id"], datetime.fromisoformat(row["started_at"])) for row in await cursor.fetchall()
    ]
    shift = started_at - max(at for _, at in rows)
    await store._conn.executemany(
        "UPDATE agent_runs SET started_at = ? WHERE id = ?",
        [((at + shift).isoformat(), run_id) for run_id, at in rows],
    )
    await store._conn.commit()


def at_et(day: date, hour: int = 12) -> datetime:
    """UTC instant for an ET wall-clock hour on the given ET date."""
    return datetime(day.year, day.month, day.day, hour, tzinfo=ET).astimezone(UTC)


async def seed_snapshot_at(
    store: TrackingStore,
    session_id: str,
    when: datetime,
    total_pnl: Decimal,
    *,
    capital_allocation: Decimal | None = None,
) -> None:
    """Insert a portfolio snapshot at an explicit timestamp (for window/range tests)."""
    await store._conn.execute(
        "INSERT INTO portfolio_snapshots "
        "(id, cycle_id, session_id, timestamp, equity, buying_power, cash, total_pnl, "
        "capital_allocation, benchmark_symbol, benchmark_price) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            generate_id(),
            None,
            session_id,
            when.isoformat(),
            "10000",
            "0",
            "0",
            str(total_pnl),
            str(capital_allocation) if capital_allocation is not None else None,
            None,
            None,
        ),
    )
    await store._conn.commit()


async def seed_fill_at(
    store: TrackingStore,
    session_id: str,
    order_id: str,
    when: datetime,
    *,
    side: str = "sell",
    symbol: str = "AAPL",
    qty: str = "1",
    price: str = "100",
) -> None:
    """Journal a fill at *when* with zero fees, and stamp it as the order's
    ``filled_at`` when the order exists — no ledger write, and no order row
    needed."""
    stamp = when.isoformat()
    async with store._transaction():
        await store._update_order(order_id, stamp, "filled_at = ?", (stamp,))
        await store._conn.execute(
            "INSERT INTO fill_events (id, session_id, order_id, symbol, side, fill_qty, "
            "fill_price, total_filled_qty, total_qty, order_type, limit_price, timestamp, fee, "
            "fee_in_base) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '0', '0')",
            (
                generate_id(),
                session_id,
                order_id,
                symbol,
                side,
                qty,
                price,
                qty,
                qty,
                "limit",
                price,
                stamp,
            ),
        )


async def seed_dream(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    *,
    prompt: str = "",
    reason: str = "",
    started_at: datetime | None = None,
) -> str:
    """Seed a deep-dream agent_runs row + dreams row in the 'running' state."""

    dream_id = generate_id()
    await store.start_agent_run(
        run_id=dream_id,
        agent_type=AgentRole.DREAMER,
        session_id=session_id,
        cycle_id=cycle_id,
        started_at=started_at or _now(),
        prompt=prompt,
        status=AgentRunStatus.RUNNING.value,
    )
    await store.save_dream_extras(dream_id, reason=reason)
    return dream_id


async def complete_seeded_dream(
    store: TrackingStore,
    dream_id: str,
    *,
    status: str | object,
    duration_ms: int,
    assessment: str | None = None,
    learnings_json: str | None = None,
    error: str | None = None,
    ended_at: datetime | None = None,
    budget: BudgetMetrics | None = None,
) -> None:
    """Test helper: complete a dream seeded via :func:`seed_dream`."""

    status_str = status.value if isinstance(status, AgentRunStatus) else str(status)
    await store.save_dream_extras(
        dream_id,
        assessment=assessment,
        learnings_json=learnings_json,
        error=error,
    )
    await store.complete_agent_run(
        dream_id,
        status=status_str,
        ended_at=ended_at or _now(),
        duration_ms=duration_ms,
        budget=budget,
    )


async def seed_review(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    *,
    started_days_ago: float,
    delivered_days_ago: float | None = None,
) -> datetime:
    """A completed review that started *started_days_ago* and ran 15 minutes,
    first delivered *delivered_days_ago* if set. Returns its completion time."""
    now = datetime.now(UTC)
    started = now - timedelta(days=started_days_ago)
    ended = started + timedelta(minutes=15)
    dream_id = await seed_dream(store, session_id, cycle_id, started_at=started)
    await complete_seeded_dream(
        store,
        dream_id,
        status=AgentRunStatus.COMPLETED,
        duration_ms=900_000,
        ended_at=ended,
    )
    if delivered_days_ago is not None:
        await store.mark_dream_delivered(dream_id, cycle_id=cycle_id)
        delivered = (now - timedelta(days=delivered_days_ago)).isoformat()
        await store._conn.execute(
            "UPDATE dreams SET delivered_at = ? WHERE id = ?", (delivered, dream_id)
        )
        await store._conn.commit()
    return ended


async def session_watchers(store: TrackingStore, session_id: str) -> list[WatcherRowFull]:
    """Every watcher the session armed, any status, newest first."""
    cursor = await store._conn.execute(
        "SELECT * FROM watchers WHERE session_id = ? ORDER BY created_at DESC", (session_id,)
    )
    return [row_to_watcher(row) for row in await cursor.fetchall()]


async def seed_watcher_check(
    store: TrackingStore,
    watcher_id: str,
    check_number: int,
    triggered: bool,
    summary: str,
    duration_ms: int,
    *,
    check_id: str = "",
    reason: str = "",
    error: str | None = None,
    prompt: str = "",
) -> str:
    """Seed a watcher-check agent_runs + watcher_checks row pair.

    Production writes these via ``RunsMixin.agent_run()`` +
    ``save_watcher_check_extras`` (or, for the timeout path, just
    ``save_watcher_check_extras`` against an already-cancelled agent_run);
    this fixture inlines the same two writes so tests can populate the DB
    without spinning up an agent.
    """

    check_id = check_id or generate_id()
    watcher = await store.get_watcher(watcher_id)
    session_id = watcher["session_id"] if watcher else None
    cycle_id = watcher["cycle_id"] if watcher else None
    now = _now()
    status = "error" if error else ("triggered" if triggered else "ok")
    result_json = json.dumps(
        {"triggered": triggered, "summary": summary, "reason": reason, "error": error}
    )
    await record_agent_run(
        store,
        run_id=check_id,
        agent_type=AgentRole.WATCHER,
        session_id=session_id,
        cycle_id=cycle_id,
        started_at=now,
        ended_at=now,
        duration_ms=duration_ms,
        status=status,
        prompt=prompt,
        result_json=result_json,
    )
    await store.save_watcher_check_extras(
        check_id,
        watcher_id=watcher_id,
        check_number=check_number,
        triggered=triggered,
        summary=summary,
        reason=reason,
        error=error,
    )
    return check_id


async def seed_dream_screen(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    *,
    approved: bool = True,
    reason: str = "",
    duration_ms: int = 0,
    run_id: str = "",
    prompt: str = "",
) -> str:
    """Seed a dream-screen agent_runs + dream_screens row pair.

    Production writes these via ``RunsMixin.agent_run()`` + ``save_dream_screen_extras``;
    this fixture inlines the same two writes so tests can populate the DB
    without spinning up an agent.
    """

    screen_id = run_id or generate_id()
    now = _now()
    status = "approved" if approved else "skipped"
    await record_agent_run(
        store,
        run_id=screen_id,
        agent_type=AgentRole.DREAMER_SCREEN,
        session_id=session_id,
        cycle_id=cycle_id,
        started_at=now,
        ended_at=now,
        duration_ms=duration_ms,
        status=status,
        prompt=prompt,
    )
    await store.save_dream_screen_extras(screen_id, approved=approved, reason=reason)
    return screen_id


async def seed_light_dream_entry(
    store: TrackingStore,
    *,
    session_id: str,
    content: str,
    cycle_id: str = "",
    cycle_number: int = 0,
    duration_ms: int = 0,
    run_id: str = "",
    prompt: str = "",
    started_at: datetime | None = None,
) -> str:
    """Seed a completed light_dream agent_runs row + running_memory_history row.

    Pass *started_at* to control ordering across multiple entries.
    """

    entry_id = run_id or generate_id()
    now = started_at or _now()
    await record_agent_run(
        store,
        run_id=entry_id,
        agent_type=AgentRole.LIGHT_DREAMER,
        session_id=session_id,
        cycle_id=cycle_id or None,
        started_at=now,
        ended_at=now,
        duration_ms=duration_ms,
        status="completed",
        prompt=prompt,
    )
    await store.save_running_memory_content(
        run_id=entry_id, cycle_number=cycle_number, content=content
    )
    return entry_id


async def seed_ops_run(
    store: TrackingStore, run_id: str, started_at: datetime, *, status: str = "running"
) -> None:
    """Seed an ops_monitor agent_runs row + ops_runs row, 'running' unless told otherwise."""

    await store.start_agent_run(
        run_id=run_id,
        agent_type=AgentRole.OPS_MONITOR,
        session_id=None,
        cycle_id=None,
        started_at=started_at,
        status=status,
    )
    await store.save_ops_run_extras(run_id, assessment=None)


async def seed_ops_attempt(
    store: TrackingStore, run_id: str, *, ago: timedelta, status: AgentRunStatus
) -> None:
    """Seed an ops run that started *ago* before now."""
    await seed_ops_run(store, run_id, datetime.now(UTC) - ago, status=status)


async def seed_ops_finding(
    store: TrackingStore,
    fid: str,
    *,
    run_id: str = "run1",
    severity: str = "warning",
    category: str = "test",
    strategy_name: str | None = None,
    finding: str | None = None,
    **fields: object,
) -> None:
    """Seed one ops finding, creating its run on first use."""
    if await store.get_ops_run(run_id) is None:
        await seed_ops_run(store, run_id, datetime(2026, 1, 1, tzinfo=UTC))
    await store.create_ops_findings_batch(
        [
            {
                "id": fid,
                "ops_run_id": run_id,
                "severity": severity,
                "category": category,
                "strategy_name": strategy_name,
                "finding": finding or f"Finding {fid}",
                **fields,
            }
        ]
    )


async def seed_feedback(
    store: TrackingStore,
    session_id: str,
    category: str,
    *,
    ago: timedelta = timedelta(0),
    message: str = "it broke",
) -> str:
    """Seed one agent feedback item filed ``ago`` before now; returns its id."""
    fid = await store.add_feedback(session_id, None, "test-strategy", category, message)
    when = (datetime.now(UTC) - ago).isoformat()
    await store._conn.execute("UPDATE agent_feedback SET created_at = ? WHERE id = ?", (when, fid))
    await store._conn.commit()
    return fid


async def complete_seeded_ops_run(
    store: TrackingStore,
    run_id: str,
    *,
    status: str,
    assessment: str | None,
    duration_ms: int,
    prompt: str,
    error: str | None = None,
    ended_at: datetime | None = None,
) -> None:
    """Test helper: complete an ops run seeded via :func:`seed_ops_run`."""

    await store.save_ops_run_extras(run_id, assessment=assessment, error=error)
    await store.complete_agent_run(
        run_id,
        status=status,
        ended_at=ended_at or _now(),
        duration_ms=duration_ms,
        prompt=prompt,
    )


async def seed_cycle(
    store: TrackingStore,
    session_id: str,
    *,
    output: str = "Analysis complete",
    harness: str = "claude_agent_sdk",
) -> str:
    """Create a cycle in the store, optionally seeding output events."""
    cid = await store.create_cycle(
        session_id=session_id,
        harness=harness,
        model="claude-opus-4-8",
        agent_role=AgentRole.AGENT,
        strategy_name="test-strategy",
        config_snapshot={"trading_mode": "paper"},
        prompt="Do some trading",
    )
    if output:
        await store.append_event(cid, seq=0, event_type="text", content=output)
    return cid


async def seed_report_cycle(
    store: TrackingStore,
    session_id: str,
    *,
    summary: str = "Held.",
    plan: str = "Wait.",
    watcher: dict[str, object] | None = None,
) -> str:
    """Create a completed agent cycle that delivered a report."""
    cid = await create_test_cycle(store, session_id)
    report: dict[str, object] = {"summary": summary, "next_cycle_plan": plan}
    if watcher is not None:
        report["watcher"] = watcher
    await store.complete_cycle(cid, CycleStatus.COMPLETED, structured_output=json.dumps(report))
    return cid


def init_git_repo(root: Path, monkeypatch: pytest.MonkeyPatch, files: Mapping[str, str]) -> str:
    """A new repo at *root* whose first commit holds *files*, with git isolated
    from the operator's config; returns the commit."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    return commit_files(root, files)


def commit_files(repo: Path, files: Mapping[str, str], message: str = "change") -> str:
    """Write *files* (paths relative to *repo*), commit everything, return the commit."""
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


def make_scenario(
    *, run_id: str, session_id: str, cycle_id: str, as_of: datetime, **fields: Any
) -> Scenario:
    """A dream-screen scenario; *fields* override the rest."""
    defaults: dict[str, Any] = {
        "role": AgentRole.DREAMER_SCREEN,
        "strategy": "example-stock-trader",
        "capture": "0" * 40,
        "trading_mode": TradingMode.LIVE,
        "event_cycles": 20,
        "prod_model": None,
        "prod_status": "skipped",
        "prod_result_json": None,
        "user_sha256": "",
        "system_sha256": "",
    }
    return Scenario(
        **defaults | fields, run_id=run_id, session_id=session_id, cycle_id=cycle_id, as_of=as_of
    )


def sandbox_layout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Re-root every path constant under ``~/.printer``, and the agent HOMEs, in a fresh
    tree under ``root``; returns the new ``PRINTER_DIR``."""
    from printer.support import paths

    old, printer_dir = paths.PRINTER_DIR, root / ".printer"
    for name, value in list(vars(paths).items()):
        if isinstance(value, Path) and value.is_relative_to(old):
            monkeypatch.setattr(paths, name, printer_dir / value.relative_to(old))
    monkeypatch.setattr(paths, "AGENT_HOMES_DIR", root / ".printer-homes")
    printer_dir.mkdir(parents=True)
    return printer_dir


def confined_settings(**overrides: object) -> Settings:
    """Settings in container mode: agent and parser spawns run Landlock-confined."""
    settings = make_settings(**overrides)
    settings.enable_agent_sandbox()
    return settings


# The spawn of a run in dev: harness tests that aren't about confinement run unconfined.
UNCONFINED = Spawn(confined=False)


def fake_playwright() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Return (async_playwright_factory, chromium, browser) wired for launch/fetch."""
    page = AsyncMock()
    page.content = AsyncMock(return_value="<html>ok</html>")
    page.url = "https://example.com/final"
    page.goto = AsyncMock()
    page.close = AsyncMock()

    context = AsyncMock()
    context.new_page = AsyncMock(return_value=page)

    browser = MagicMock()
    browser.version = "159.0.8154.58"
    browser.is_connected = MagicMock(return_value=True)
    browser.new_context = AsyncMock(return_value=context)
    browser.close = AsyncMock()

    chromium = MagicMock()
    chromium.launch = AsyncMock(return_value=browser)

    pw = MagicMock()
    pw.chromium = chromium
    pw.stop = AsyncMock()

    starter = MagicMock()
    starter.start = AsyncMock(return_value=pw)
    return MagicMock(return_value=starter), chromium, browser


def attention_needs_you(html: str) -> list[str]:
    """The dashboard attention line's red items, as text."""
    block = re.search(r'<ul class="attention-needs"[^>]*>(.*?)</ul>', html, re.S)
    return re.findall(r"<a [^>]*>([^<]*)</a>", block.group(1)) if block else []


def claude_sign_in(state: CredentialState, now: datetime) -> Credentials:
    """Claude credentials whose sign-in is in *state* at *now*: used 3 min ago; capped
    5 times in a row and cooling 12 min more; or refused 19 days, last tried 30 min ago."""
    match state:
        case "available":
            used = now - timedelta(minutes=3)
            cred = Credential(token="sk-ant-a", label="a", last_used=used)
        case "capped":
            cred = Credential(
                token="sk-ant-a",
                label="a",
                consecutive_caps=5,
                cooldown_until=now + timedelta(minutes=12),
            )
        case "refused":
            cred = Credential(
                token="sk-ant-a",
                label="a",
                refused_since=now - timedelta(days=19),
                refusal_error="Your organization has disabled Claude subscription access " * 5,
                last_check_at=now - timedelta(minutes=30),
            )
        case _:
            raise ValueError(f"Unknown credential state: {state!r}")
    return Credentials(cred, provider="Claude")


async def run_capped(
    harness: ClaudeAgentSdkHarness, session_id: str, *usage: dict[str, Any]
) -> AgentResult:
    """One run the provider refuses at a usage cap, through the harness's own run and
    settle path with only the SDK client faked: the CLI reports each of *usage* (raw
    ``rate_limit_info`` dicts), then the cap."""
    from claude_agent_sdk import AssistantMessage

    async def refused(prompt: str, options: Any) -> Any:
        for info in usage:
            yield make_rate_limit_event(**info)
        yield AssistantMessage(
            content=[], model="test", parent_tool_use_id=None, error="rate_limit"
        )
        yield make_result_message(result="", is_error=True)

    with patch_sdk_client(refused):
        return await harness.run(
            "prompt", SAMPLE_MCP, session_id, output=AsyncMock(), spawn=UNCONFINED
        )


async def run_served(harness: ClaudeAgentSdkHarness, session_id: str) -> AgentResult:
    """One run the account serves, through the harness's own run and settle path."""

    async def served(prompt: str, options: Any) -> Any:
        yield make_result_message(result="done")

    with patch_sdk_client(served):
        return await harness.run(
            "prompt", SAMPLE_MCP, session_id, output=AsyncMock(), spawn=UNCONFINED
        )


@dataclass(frozen=True)
class AccountSurfaces:
    """Every place an account's state shows, as rendered: the /ops panel's rows as
    (label, state, detail), the home page and its attention line's red items, and
    ``ctl status`` printed from the credentials API."""

    panel: list[tuple[str, ...]]
    needs_you: list[str]
    home: str
    ctl: str

    @property
    def summary(self) -> str:
        """The home status line's word on the Claude sign-in."""
        found = re.search(r">(Claude (?:available|capped|refused))</a>", self.home)
        assert found is not None
        return found.group(1)


async def account_surfaces(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> AccountSurfaces:
    """Render *app*'s accounts on each surface that shows them, now."""
    from rich.console import Console
    from typer.testing import CliRunner

    import printer.cli_ctl as cli_ctl
    from printer.cli import app as cli_app
    from tests.conftest import dashboard_client

    async with dashboard_client(app) as client:
        panel = (await client.get("/partials/ops/accounts")).text
        home = (await client.get("/")).text
        api = (await client.get("/api/ctl/credentials")).json()
    rows = re.findall(
        r'<span class="account-label">([^<]*)</span>\s*'
        r'<span class="account-state[^"]*">([^<]*)</span>\s*'
        r'<span class="account-detail">([^<]*)',
        panel,
    )
    # Wide enough that no detail wraps inside its cell.
    monkeypatch.setattr(cli_ctl, "console", Console(width=200))
    replies = [httpx.Response(200, json={"sessions": []}), httpx.Response(200, json=api)]
    with patch("printer.cli_ctl.httpx.request", side_effect=replies):
        printed = CliRunner().invoke(cli_app, ["ctl", "status"])
    assert printed.exit_code == 0, printed.output
    return AccountSurfaces(
        panel=[tuple(unescape(cell) for cell in row) for row in rows],
        needs_you=attention_needs_you(home),
        home=home,
        ctl=printed.output,
    )


def tool_mcp_host(mcp: object | None = None) -> MagicMock:
    """A mock McpHost for the tool routes: a real RunContextRegistry, serving *mcp*
    (a mock by default)."""
    host = MagicMock()
    host.registry = RunContextRegistry()
    host.mcp = mcp if mcp is not None else MagicMock()
    return host


def app_over_credentials(make_app: Callable[..., FastAPI], credentials: Credentials) -> FastAPI:
    """A dashboard app whose manager runs *credentials* for Claude."""
    from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin

    mgr = MagicMock(
        spec=StrategyManager,
        credentials={AgentHarnessType.CLAUDE_AGENT_SDK: credentials},
        openai_auth=FakeOpenAIAuth(),
        claude_code=ClaudeCodeLogin(),
        refused_keys={},
    )
    return make_app(manager=mgr)
