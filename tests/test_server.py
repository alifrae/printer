"""Tests for the MCP server tool handlers."""

import asyncio
import json
import math
import random
import re
import sqlite3
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import structlog
import structlog.testing
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from mcp.types import TextContent
from pydantic_core import to_json

from printer.brokers import BrokerName
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError, parse_order
from printer.brokers.alpaca.fees import estimate_usd_fee
from printer.brokers.alpaca.reconcile import reconcile_alpaca
from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.ledger_check import load_session_journals, replay_session, verify_session_ledger
from printer.dashboard.routes._formatting import format_fill_rows, format_order_rows
from printer.mcp.responses import PAGE_BUDGET_CHARS
from printer.mcp.state import StockServerState, get_state
from printer.mcp.tools.common import get_current_time
from printer.mcp.tools.history import (
    get_cycle_history,
    get_portfolio_history,
    get_session_metrics,
    get_trade_history,
    search_history,
)
from printer.mcp.tools.introspection import (
    get_cycle_events,
    get_cycle_tool_calls,
    get_tool_call,
)
from printer.mcp.tools.market.crypto import get_crypto_assets
from printer.mcp.tools.market.data import (
    MULTI_SNAPSHOTS_SYMBOLS_MAX,
    MULTI_TECHNICALS_SYMBOLS_MAX,
)
from printer.mcp.tools.market.execution import (
    CancelOutcome,
    cancel_and_record,
    collect_portfolio_risk_context,
    place_order_impl,
)
from printer.mcp.tools.market.trading import (
    close_stock_position,
    get_multi_stock_bars,
    get_multi_stock_technicals,
    get_stock_asset,
    get_stock_bars,
    get_stock_movers,
    get_stock_news,
    get_stock_position,
    get_stock_quote,
    get_stock_quotes,
    get_stock_snapshot,
    get_stock_snapshots,
    get_stock_technicals,
    get_trading_clock,
    place_stock_order,
    replace_stock_order,
)
from printer.mcp.tools.notes import (
    delete_note,
    get_note,
    get_notes,
    get_running_memory,
    save_note,
    send_feedback,
)
from printer.mcp.tools.orders import (
    cancel_all_orders,
    cancel_order,
    get_fill_history,
    get_order,
    get_orders,
    get_portfolio,
    get_positions,
)
from printer.prompts.builder import _format_recent_fills
from printer.prompts.order_lines import format_order_line
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import AgentRole, MarketType
from printer.support.utils import AGGREGATE_SESSION_ID, ZERO, opt_decimal
from printer.tracking.models import (
    FINISHED_CYCLE_STATUSES,
    REPORTING_CYCLE_STATUSES,
    CycleStatus,
    OrderLog,
    Session,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    AssetInfo,
    Bar,
    NewsArticle,
    Order,
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Quote,
    TimeInForce,
    TradingDay,
)
from printer.trading.sessions import et_midnight
from printer.trading.technicals import compute_technicals
from tests.helpers import (
    _SENTINEL,
    frozen_datetime,
    make_bar,
    make_base_state_kwargs,
    make_ctx,
    make_populated_registry,
    make_settings,
    make_snapshot,
    seed_position,
    seed_snapshot_at,
    store_clock,
)

# ── Test infrastructure ─────────────────────────────────────────────────────


def _calendar(days: Iterable[date]) -> list[TradingDay]:
    """Regular 09:30-16:00 ET sessions on *days*."""
    return [TradingDay(date=d.isoformat(), open_time="09:30", close_time="16:00") for d in days]


def _weekday_calendar() -> list[TradingDay]:
    """Every weekday of the past two weeks as a regular session."""
    today = datetime.now(UTC).date()
    span = (today - timedelta(days=n) for n in range(14, -1, -1))
    return _calendar(d for d in span if d.weekday() < 5)


async def _make_stock_state(
    tracking_store: TrackingStore,
    risk_limits: RiskLimits | None = None,
    cycle_id: str | object | None = _SENTINEL,
    session_id: str | None = "test-session",
) -> StockServerState:
    """Create a StockServerState with mock trading clients.

    Returns the narrowed subclass so ``state.broker`` is typed as
    ``StockBroker`` — tests can call stock-only methods like
    ``get_clock`` / ``get_calendar`` without mypy complaints.
    """
    base = await make_base_state_kwargs(
        tracking_store, risk_limits, cycle_id, session_id=session_id or "test-session"
    )
    base["session_id"] = session_id  # preserve None if passed
    broker = AsyncMock()
    broker.name = BrokerName.ALPACA
    broker.error_types = (AlpacaAPIError, ConnectionError, TimeoutError, OSError)
    broker.format_error = lambda e: str(e)
    broker.cancel_order.return_value = None
    broker.error_status_code = lambda e: e.status_code if isinstance(e, AlpacaAPIError) else None
    broker.estimate_fee = lambda **_kw: Decimal("0")
    broker.estimate_fee_in_base = lambda **_kw: Decimal("0")
    broker.classify_market = AlpacaBroker.classify_market
    # Default quote so market-order price estimation sees a real Quote (the
    # empty-book guard compares a side of it); tests override per scenario.
    broker.get_calendar.return_value = _weekday_calendar()
    market_data = AsyncMock()
    market_data.get_latest_quote.return_value = _sample_quote()
    return StockServerState(
        **base,
        broker=broker,
        market_data=market_data,
        market=MarketType.STOCKS,
    )


async def _reconcile_test_session(state: StockServerState, broker_orders: list[Order]) -> None:
    """One fast reconcile pass over ``test-session``, the broker reporting ``broker_orders``."""
    state.broker.get_orders_since.return_value = broker_orders
    session = Session(
        id="test-session",
        strategy_name="test-strategy",
        harness="noop",
        model="m",
        market="stocks",
    )
    await reconcile_alpaca(
        vbook=state.virtual_book,
        broker=state.broker,
        sessions={session.id: session},
        settings=make_settings(),
        log=structlog.get_logger(),
        full=False,
    )


def _sample_order(
    *,
    order_id: str = "ord-123",
    symbol: str = "AAPL",
    qty: Decimal = Decimal("10"),
    filled_qty: Decimal = Decimal("0"),
    filled_avg_price: Decimal | None = None,
    status: OrderStatus = OrderStatus.NEW,
    order_type: OrderType = OrderType.MARKET,
    client_order_id: str = "ptr-test-abc123",
) -> Order:
    return Order(
        id=order_id,
        symbol=symbol,
        qty=qty,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        side=OrderSide.BUY,
        order_type=order_type,
        time_in_force=TimeInForce.DAY,
        status=status,
        client_order_id=client_order_id,
    )


def _simulate_broker_cancels(
    state: StockServerState,
    *,
    before: Mapping[str, Order] | None = None,
    after: Mapping[str, Order] | None = None,
    spreads: Mapping[str, Iterable[str]] | None = None,
) -> None:
    """Broker orders read back as ``before`` until canceled, then as ``after`` —
    NEW and CANCELED for an order missing from either. A cancel of a spread's id
    (a key of ``spreads``) cancels its legs."""
    canceled: set[str] = set()

    async def cancel(order_id: str, *, symbol: str) -> None:
        canceled.add(order_id)
        canceled.update((spreads or {}).get(order_id, ()))

    def get_order(order_id: str) -> Order:
        if order_id in canceled:
            read = (after or {}).get(order_id)
            return read or _sample_order(order_id=order_id, status=OrderStatus.CANCELED)
        read = (before or {}).get(order_id)
        return read or _sample_order(order_id=order_id, status=OrderStatus.NEW)

    state.broker.cancel_order.side_effect = cancel
    state.broker.get_order.side_effect = get_order


_SPREAD_LEG_IDS = ("leg-a", "leg-b")


async def _record_working_spread(state: StockServerState) -> None:
    """A working call spread ``sp-1``: its buy leg reserves the spread's max loss."""
    legs = [
        ("leg-a", "SPY260320C00600000", OrderSide.BUY, Decimal("150")),
        ("leg-b", "SPY260320C00605000", OrderSide.SELL, None),
    ]
    for leg_id, symbol, side, risk_price in legs:
        await state.virtual_book.record_order(
            leg_id,
            f"c-{leg_id}",
            state.session_id,
            "test-strategy",
            symbol,
            side,
            Decimal("1"),
            order_class="mleg",
            status="new",
            spread_group_id="sp-1",
            risk_price=risk_price,
        )


async def _seed_filled_xyz_bracket(store: TrackingStore) -> None:
    """A filled 10-share XYZ bracket entry with its take-profit and stop still working."""
    await store.record_session_order(
        order_id="entry-1",
        client_order_id="ptr-test-entry",
        session_id="test-session",
        strategy_name="test-strategy",
        symbol="XYZ",
        side="buy",
        qty=Decimal("10"),
        order_type="limit",
        limit_price=Decimal("100"),
        order_class="bracket",
        status="filled",
    )
    for leg_id, kwargs in (
        ("tp-1", {"order_type": "limit", "limit_price": Decimal("120")}),
        ("sl-1", {"order_type": "stop", "stop_price": Decimal("90")}),
    ):
        await store.record_session_order(
            order_id=leg_id,
            client_order_id=f"{leg_id}-coid",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="XYZ",
            side="sell",
            qty=Decimal("10"),
            parent_order_id="entry-1",
            **kwargs,
        )


def _sample_quote(symbol: str = "AAPL") -> Quote:
    return Quote(
        symbol=symbol,
        bid_price=Decimal("149.50"),
        ask_price=Decimal("150.50"),
        bid_size=Decimal("100"),
        ask_size=Decimal("200"),
    )


def _quote_at(symbol: str, price: str) -> Quote:
    """A quote whose bid, ask and midpoint are all *price*."""
    return Quote(
        symbol=symbol,
        bid_price=Decimal(price),
        ask_price=Decimal(price),
        bid_size=Decimal("100"),
        ask_size=Decimal("100"),
    )


def _accept_unfilled(*states: StockServerState) -> None:
    """Answer each submit the way Alpaca answers a fresh order: accepted with
    nothing filled, a bracket's legs included. Ids are unique across *states*."""
    ids = iter(range(1, 1000))

    def submit(request: OrderRequest) -> Order:
        n = next(ids)
        legs = None
        if request.order_class == OrderClass.BRACKET:
            assert request.take_profit is not None and request.stop_loss is not None
            exit_side = OrderSide.BUY if request.side == OrderSide.SELL else OrderSide.SELL
            legs = [
                Order(
                    id=f"leg-tp-{n}",
                    symbol=request.symbol,
                    qty=request.qty or ZERO,
                    filled_qty=ZERO,
                    side=exit_side,
                    order_type=OrderType.LIMIT,
                    time_in_force=TimeInForce.DAY,
                    status=OrderStatus.NEW,
                    limit_price=request.take_profit.limit_price,
                ),
                Order(
                    id=f"leg-sl-{n}",
                    symbol=request.symbol,
                    qty=request.qty or ZERO,
                    filled_qty=ZERO,
                    side=exit_side,
                    order_type=OrderType.STOP,
                    time_in_force=TimeInForce.DAY,
                    status=OrderStatus.HELD,
                    stop_price=request.stop_loss.stop_price,
                ),
            ]
        return Order(
            id=f"ord-{n}",
            symbol=request.symbol,
            qty=request.qty or ZERO,
            filled_qty=ZERO,
            side=request.side,
            order_type=request.order_type,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            order_class=request.order_class,
            legs=legs,
        )

    for state in states:
        state.broker.submit_order.side_effect = submit


def _replaced_sell(qty: Decimal) -> Order:
    """The broker's answer to a replace of an XYZ limit sell, to *qty*."""
    return Order(
        id="replaced",
        symbol="XYZ",
        qty=qty,
        filled_qty=ZERO,
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        time_in_force=TimeInForce.DAY,
        status=OrderStatus.ACCEPTED,
        limit_price=Decimal("110"),
    )


async def _risk_price(store: TrackingStore, order_id: str) -> Decimal | None:
    cursor = await store._conn.execute(
        "SELECT risk_price FROM orders WHERE order_id = ?", (order_id,)
    )
    row = await cursor.fetchone()
    assert row is not None
    return Decimal(row[0]) if row[0] is not None else None


# ── get_state helper ─────────────────────────────────────────────────────────


class TestStateExtraction:
    async def test_extracts_state_from_context(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        assert get_state(ctx) is state


# ── get_cycle_events ───────────────────────────────────────────────────────


class TestGetCycleEvents:
    async def test_max_content_chars_truncates(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        long_text = "a" * 5000
        await tracking_store.append_event(
            state.cycle_id, seq=0, event_type="text", content=long_text
        )
        ctx = make_ctx(state)

        result = await get_cycle_events(cycle_number=1, max_content_chars=100, ctx=ctx)

        assert len(result.events) == 1
        entry = result.events[0]
        assert entry.total_chars == 5000
        assert entry.content.startswith("a" * 100)
        assert "truncated from 5000 chars" in entry.content

    async def test_max_content_chars_zero_is_seq_scoped(
        self, tracking_store: TrackingStore
    ) -> None:
        """Full-content mode needs seq — bulk paging at 0 clamps to the 50k max."""
        state = await _make_stock_state(tracking_store)
        long_text = "b" * 60_000
        await tracking_store.append_event(
            state.cycle_id, seq=0, event_type="text", content=long_text
        )
        ctx = make_ctx(state)

        paged = await get_cycle_events(cycle_number=1, max_content_chars=0, ctx=ctx)
        assert len(paged.events) == 1
        assert "truncated from 60000 chars" in paged.events[0].content

        full = await get_cycle_events(cycle_number=1, max_content_chars=0, seq=0, ctx=ctx)
        assert full.events[0].content == long_text


# ── place_stock_order ───────────────────────────────────────────────────────


class TestPlaceOrder:
    async def test_success_path(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        state.broker.submit_order.return_value = _sample_order()

        result = await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            ctx=ctx,
        )

        assert result.symbol == "AAPL"
        assert result.status.value == "new"
        state.broker.submit_order.assert_called_once()

        orders = await tracking_store.get_orders(cycle_id)
        assert len(orders) == 1
        assert orders[0].symbol == "AAPL"

    async def test_resting_buys_reserve_exposure(self, tracking_store: TrackingStore) -> None:
        """A resting buy's notional counts against max_exposure for the next buy."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("3000"))
        )
        ctx = make_ctx(state)
        # A $2,000 resting limit buy (20 @ $100), unfilled.
        await tracking_store.record_session_order(
            order_id="ord-resting",
            client_order_id="ptr-test-ses-1",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="MSFT",
            side="buy",
            qty=Decimal("20"),
            order_type="limit",
            limit_price=Decimal("100"),
        )

        with pytest.raises(ToolError, match="reserved by your unfilled buy orders"):
            await place_stock_order(
                symbol="AAPL",
                qty=15.0,
                side="buy",
                order_type="limit",
                limit_price=100.0,  # $1,500 + $2,000 resting > $3,000
                ctx=ctx,
            )

    async def test_resting_buys_reserve_against_short_opening_sell(
        self, tracking_store: TrackingStore
    ) -> None:
        """A short-opening sell is risk-adding — resting buys reserve against it too."""
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(max_exposure=Decimal("3000"), allow_short=True),
        )
        ctx = make_ctx(state)
        await tracking_store.record_session_order(
            order_id="ord-resting",
            client_order_id="ptr-test-ses-1",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="MSFT",
            side="buy",
            qty=Decimal("20"),
            order_type="limit",
            limit_price=Decimal("100"),
        )

        with pytest.raises(ToolError, match="reserved by your unfilled buy orders"):
            await place_stock_order(
                symbol="GOOG",
                qty=15.0,
                side="sell",  # no position → opens a short, valued at the $150 quote
                order_type="limit",
                limit_price=100.0,  # $2,250 short + $2,000 resting > $3,000
                ctx=ctx,
            )

    @pytest.mark.parametrize(
        ("limits", "refusal"),
        [
            (
                RiskLimits(allow_short=True, max_exposure=Decimal("1000")),
                r"includes \$800\.00 reserved by your unfilled buy and short-sale orders",
            ),
            (
                RiskLimits(allow_short=True, max_positions=1),
                r"counting 1 new symbol\(s\) with unfilled buy or short-sale orders",
            ),
        ],
        ids=["exposure", "slot"],
    )
    async def test_second_short_refused_while_the_first_rests(
        self, tracking_store: TrackingStore, limits: RiskLimits, refusal: str
    ) -> None:
        """A short sale resting above the market holds its exposure and its position
        slot until it fills, so a second one can't take them too."""
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "90")
        _accept_unfilled(state)
        ctx = make_ctx(state)

        await place_stock_order(
            symbol="XYZ", qty=8.0, side="sell", order_type="limit", limit_price=100.0, ctx=ctx
        )
        with pytest.raises(ToolError, match=refusal):
            await place_stock_order(
                symbol="QRS", qty=8.0, side="sell", order_type="limit", limit_price=100.0, ctx=ctx
            )
        assert state.broker.submit_order.call_count == 1

    async def test_replace_excludes_own_resting_notional(
        self, tracking_store: TrackingStore
    ) -> None:
        """Replacing the only resting buy must not double-count itself."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("3000"))
        )
        ctx = make_ctx(state)
        await tracking_store.record_session_order(
            order_id="ord-123",
            client_order_id="ptr-test-abc123",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("20"),
            order_type="limit",
            limit_price=Decimal("100"),
        )
        state.broker.replace_order.return_value = Order(
            id="ord-456",
            symbol="AAPL",
            qty=Decimal("25"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("100"),
            replaces="ord-123",
        )

        # 25 @ $100 = $2,500 <= $3,000 once the replaced order's own $2,000 is excluded
        # (naive double-count would see $2,000 + $2,500 = $4,500 and reject).
        result = await replace_stock_order(order_id="ord-123", qty=25, ctx=ctx)
        assert result.id == "ord-456"

    async def test_unbooked_market_buy_reserves_against_max_exposure(
        self, tracking_store: TrackingStore
    ) -> None:
        """A market buy reserves at its risk-check price until its fill is booked."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("2000"))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)
        ask = _sample_quote().ask_price

        first = await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        assert await _risk_price(tracking_store, first.id) == ask
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {
            "AAPL": 10 * ask
        }
        # $1,505 reserved + $1,505 > $2,000.
        with pytest.raises(ToolError, match=r"includes \$1505\.00 reserved by your unfilled buy"):
            await place_stock_order(symbol="MSFT", qty=10.0, side="buy", ctx=ctx)
        assert state.broker.submit_order.call_count == 1

    async def test_unbooked_market_buy_occupies_position_slot(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(max_positions=1))
        _accept_unfilled(state)
        ctx = make_ctx(state)

        await place_stock_order(symbol="AAPL", qty=1.0, side="buy", ctx=ctx)
        with pytest.raises(ToolError, match=r"counting 1 new symbol\(s\) with unfilled buy"):
            await place_stock_order(symbol="MSFT", qty=1.0, side="buy", ctx=ctx)
        assert state.broker.submit_order.call_count == 1

    async def test_unbooked_market_buys_reserve_under_capital_backstop(
        self, tracking_store: TrackingStore
    ) -> None:
        """With no explicit limit, the allocation backstop alone bounds a burst."""
        limits = RiskLimits().with_capital_backstop(Decimal("2000"), ZERO)
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        _accept_unfilled(state)
        ctx = make_ctx(state)

        await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        with pytest.raises(ToolError, match="would exceed max_exposure"):
            await place_stock_order(symbol="MSFT", qty=10.0, side="buy", ctx=ctx)

    async def test_same_symbol_market_buys_stack_into_position_value(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_position_value=Decimal("2000"))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)

        await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        with pytest.raises(
            ToolError, match=r"Position value \$3010\.00 for AAPL would exceed max_position_value"
        ):
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)

    async def test_parallel_market_buys_admit_only_what_fits(
        self, tracking_store: TrackingStore
    ) -> None:
        """Parallel tool calls serialize on the session lock; each later check sees
        the earlier unfilled buys."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("2000"))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)

        results = await asyncio.gather(
            *(
                place_stock_order(symbol=symbol, qty=10.0, side="buy", ctx=ctx)
                for symbol in ("AAPL", "MSFT", "NVDA")
            ),
            return_exceptions=True,
        )
        assert [type(r) for r in results].count(Order) == 1, results
        assert state.broker.submit_order.call_count == 1

    async def test_notional_market_buy_reserves_its_notional(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("2000"))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)

        await place_stock_order(symbol="AAPL", notional=1500.0, side="buy", ctx=ctx)
        pending = await tracking_store.get_pending_buy_notional_by_symbol("test-session")
        assert abs(pending["AAPL"] - Decimal("1500")) < Decimal("0.000001")
        with pytest.raises(ToolError, match="would exceed max_exposure"):
            await place_stock_order(symbol="MSFT", notional=600.0, side="buy", ctx=ctx)

    @pytest.mark.parametrize("held", [None, "10"], ids=["short", "exit"])
    async def test_market_sell_is_checked_at_the_bid(
        self, tracking_store: TrackingStore, held: str | None
    ) -> None:
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(max_exposure=Decimal("100000"), allow_short=True),
        )
        if held is not None:
            await seed_position(tracking_store, "test-session", "AAPL", held, "100", "0")
        _accept_unfilled(state)

        sell = await place_stock_order(symbol="AAPL", qty=5.0, side="sell", ctx=make_ctx(state))
        assert await _risk_price(tracking_store, sell.id) == _sample_quote().bid_price
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {}

    @pytest.mark.parametrize("held", ["5", None], ids=["through-zero", "from-flat"])
    async def test_refused_flip_says_to_close_first(
        self, tracking_store: TrackingStore, held: str | None
    ) -> None:
        """The broker refuses an order that takes the position through zero, in words
        that don't say so: only that refusal carries the two-order remedy."""
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        if held is not None:
            await seed_position(tracking_store, "test-session", "XYZ", held, "100", "0")
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "100")
        refusal = "insufficient qty available for order (requested: 8, available: 5)"
        state.broker.submit_order.side_effect = AlpacaAPIError(403, refusal)

        with pytest.raises(ToolError) as exc:
            await place_stock_order(symbol="XYZ", qty=8.0, side="sell", ctx=make_ctx(state))
        remedy = (
            " (close the position first, then open the other side with a second order: "
            "one order can't take a position through zero)"
        )
        assert str(exc.value) == (
            f"Order submission failed{remedy if held else ''}: Alpaca API error 403: {refusal}"
        )

    @pytest.mark.parametrize(
        ("cap", "accepted"), [("1504", False), ("1505", True)], ids=["over", "under"]
    )
    async def test_market_buy_is_checked_at_the_ask(
        self, tracking_store: TrackingStore, cap: str, accepted: bool
    ) -> None:
        """10 at a 149.50 / 150.50 quote is valued at $1,505, not the $1,500 mid."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_order_value=Decimal(cap))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)

        if not accepted:
            with pytest.raises(
                ToolError, match=r"Order value \$1505\.00 exceeds max_order_value \$1504\.00"
            ):
                await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
            state.broker.submit_order.assert_not_called()
            return
        order = await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        assert await _risk_price(tracking_store, order.id) == Decimal("150.50")

    @pytest.mark.parametrize(
        ("side", "bid", "ask", "checked"),
        [
            ("buy", "149.50", "0", "149.50"),
            ("sell", "0", "150.50", "150.50"),
            ("buy", "0", "0", None),
        ],
        ids=["buy-no-ask", "sell-no-bid", "empty"],
    )
    async def test_one_sided_quote_prices_at_the_side_quoted(
        self, tracking_store: TrackingStore, side: str, bid: str, ask: str, checked: str | None
    ) -> None:
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(allow_short=True, max_order_value=Decimal("100000")),
        )
        state.market_data.get_latest_quote.return_value = Quote(
            symbol="AAPL",
            bid_price=Decimal(bid),
            ask_price=Decimal(ask),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)

        if checked is None:
            with pytest.raises(ToolError, match="no price available"):
                await place_stock_order(symbol="AAPL", qty=10.0, side=side, ctx=ctx)
            state.broker.submit_order.assert_not_called()
            return
        order = await place_stock_order(symbol="AAPL", qty=10.0, side=side, ctx=ctx)
        assert await _risk_price(tracking_store, order.id) == Decimal(checked)

    @pytest.mark.parametrize("stop", ["200", "100"], ids=["above-quote", "below-quote"])
    async def test_buy_stop_checks_and_reserves_at_one_price(
        self, tracking_store: TrackingStore, stop: str
    ) -> None:
        """A buy stop is valued at the higher of its stop and the quote, and reserves
        at that same price until it fills."""
        state = await _make_stock_state(tracking_store)
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "150")
        _accept_unfilled(state)

        order = await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="buy",
            order_type="stop",
            stop_price=float(stop),
            ctx=make_ctx(state),
        )
        checked = max(Decimal(stop), Decimal("150"))
        assert await _risk_price(tracking_store, order.id) == checked
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {
            "XYZ": 10 * checked
        }

    async def test_buy_stop_with_a_stray_limit_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        """It would fill at the market once triggered, not at the limit it would be
        valued at."""
        state = await _make_stock_state(tracking_store)
        with pytest.raises(ToolError, match="limit_price applies to LIMIT and STOP_LIMIT"):
            await place_stock_order(
                symbol="XYZ",
                qty=10.0,
                side="buy",
                order_type="stop",
                stop_price=200.0,
                limit_price=1.0,
                ctx=make_ctx(state),
            )
        state.broker.submit_order.assert_not_called()

    async def test_long_only_limit_sell_fetches_no_quote(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("1000"))
        )
        await seed_position(tracking_store, "test-session", "XYZ", "10", "100", "0")
        _accept_unfilled(state)

        sell = await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="sell",
            order_type="limit",
            limit_price=110.0,
            ctx=make_ctx(state),
        )
        state.market_data.get_latest_quote.assert_not_called()
        assert await _risk_price(tracking_store, sell.id) == Decimal("110")

    @pytest.mark.parametrize("replace", [False, True], ids=["place", "replace"])
    async def test_exit_sell_in_a_shorting_session_fetches_no_quote(
        self, tracking_store: TrackingStore, replace: bool
    ) -> None:
        """A sell within the held long less pending sells can't open a short: it is
        never valued, so it doesn't wait on market data, here failing."""
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(allow_short=True, max_exposure=Decimal("1000")),
        )
        await seed_position(tracking_store, "test-session", "XYZ", "10", "100", "0")
        _accept_unfilled(state)
        state.broker.replace_order.return_value = _replaced_sell(Decimal("8"))
        state.market_data.get_latest_quote.side_effect = TimeoutError("market data down")

        sell = await place_stock_order(
            symbol="XYZ",
            qty=6.0,
            side="sell",
            order_type="limit",
            limit_price=110.0,
            ctx=make_ctx(state),
        )
        if replace:
            await replace_stock_order(order_id=sell.id, qty=8, ctx=make_ctx(state))
        state.market_data.get_latest_quote.assert_not_called()

    @pytest.mark.parametrize("replace", [False, True], ids=["place", "replace"])
    async def test_sell_past_the_held_long_fetches_a_quote(
        self, tracking_store: TrackingStore, replace: bool
    ) -> None:
        """Held 10 with 6 already selling: a sale of 6 more (or the 6 grown to 12)
        can open a short, so it is valued at the quote."""
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(allow_short=True, max_exposure=Decimal("100000")),
        )
        await seed_position(tracking_store, "test-session", "XYZ", "10", "100", "0")
        _accept_unfilled(state)
        state.broker.replace_order.return_value = _replaced_sell(Decimal("12"))
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "100")

        first = await place_stock_order(
            symbol="XYZ",
            qty=6.0,
            side="sell",
            order_type="limit",
            limit_price=110.0,
            ctx=make_ctx(state),
        )
        if replace:
            await replace_stock_order(order_id=first.id, qty=12, ctx=make_ctx(state))
        else:
            await place_stock_order(
                symbol="XYZ",
                qty=6.0,
                side="sell",
                order_type="limit",
                limit_price=110.0,
                ctx=make_ctx(state),
            )
        state.market_data.get_latest_quote.assert_called_once_with("XYZ")

    async def test_shortable_limit_sell_fetches_a_quote(
        self, tracking_store: TrackingStore
    ) -> None:
        """A short sale's limit is the least it fills at: 1,000 at a limit of 1 with
        the market at 100 is valued at the quote."""
        limit = Decimal("1000")
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(
                allow_short=True,
                max_order_value=limit,
                max_position_value=limit,
                max_exposure=limit,
            ),
        )
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "100")
        _accept_unfilled(state)

        with pytest.raises(
            ToolError, match=r"Order value \$100000\.00 exceeds max_order_value \$1000\.00"
        ):
            await place_stock_order(
                symbol="XYZ",
                qty=1000.0,
                side="sell",
                order_type="limit",
                limit_price=1.0,
                ctx=make_ctx(state),
            )
        state.market_data.get_latest_quote.assert_called_once_with("XYZ")
        state.broker.submit_order.assert_not_called()

    async def test_short_bracket_cover_legs_still_reserve(
        self, tracking_store: TrackingStore
    ) -> None:
        """A short bracket's entry records its check price (the bid, above its
        limit), and the bracket reserves through its buy-to-cover legs, counted once
        at the larger (the stop)."""
        state = await _make_stock_state(
            tracking_store,
            risk_limits=RiskLimits(max_exposure=Decimal("100000"), allow_short=True),
        )
        _accept_unfilled(state)

        entry = await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="sell",
            order_type="limit",
            limit_price=100.0,
            order_class="bracket",
            take_profit_limit_price=90.0,
            stop_loss_stop_price=110.0,
            ctx=make_ctx(state),
        )
        assert await _risk_price(tracking_store, entry.id) == _sample_quote().bid_price
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {
            "AAPL": Decimal("1100")
        }

    async def test_replace_market_buy_excludes_own_reservation(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("2000"))
        )
        _accept_unfilled(state)
        ctx = make_ctx(state)
        ask = _sample_quote().ask_price
        original = await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        state.broker.replace_order.return_value = Order(
            id="ord-new",
            symbol="AAPL",
            qty=Decimal("12"),
            filled_qty=ZERO,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
            replaces=original.id,
        )

        # 12 x $150.50 = $1,806 fits under $2,000 only with the original's own
        # $1,505 left out.
        await replace_stock_order(order_id=original.id, qty=12, ctx=ctx)

        assert await _risk_price(tracking_store, "ord-new") == ask
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {
            "AAPL": 12 * ask
        }

    async def test_account_symbol_cap_counts_other_sessions_market_buys(
        self, tracking_store: TrackingStore
    ) -> None:
        portfolio = PortfolioRiskLimits(max_symbol_exposure=Decimal("2000"))
        states = []
        for session_id in ("sess-a", "sess-b"):
            state = await _make_stock_state(tracking_store, session_id=session_id)
            state.settings = make_settings(portfolio_risk=portfolio)
            state.risk.portfolio = portfolio
            states.append(state)
        # Production shares one VirtualBook across sessions.
        states[1].virtual_book = states[0].virtual_book
        _accept_unfilled(*states)

        await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(states[0]))
        with pytest.raises(ToolError) as exc:
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(states[1]))
        assert (
            "Account-wide safety limit: the account has $1505.00 of AAPL held or on order "
            "across all strategies (limit $2000.00). This order adds $1505.00; $495.00 of room "
            "is left under the limit. Closing positions is allowed."
        ) in str(exc.value)

    async def test_thesis_and_invalidation_recorded(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.return_value = _sample_order()

        await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            thesis="Earnings beat priced in slowly",
            invalidation="Close below 148",
            ctx=ctx,
        )

        order = await tracking_store.get_session_order(_sample_order().id)
        assert order is not None
        assert order.thesis == "Earnings beat priced in slowly"
        assert order.invalidation == "Close below 148"

    async def test_oversized_thesis_clipped_not_rejected(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.return_value = _sample_order()

        await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            thesis="x" * 2000,
            ctx=ctx,
        )

        order = await tracking_store.get_session_order(_sample_order().id)
        assert order is not None
        assert order.thesis is not None
        assert len(order.thesis) <= 500
        assert order.thesis.endswith("…")  # clipped visibly, not silently

    async def test_extended_hours_threaded_to_broker(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.return_value = _sample_order()

        await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            order_type="limit",
            limit_price=150.0,
            extended_hours=True,
            ctx=ctx,
        )

        submitted = state.broker.submit_order.call_args.args[0]
        assert submitted.extended_hours is True

    async def test_extended_hours_requires_limit_day(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="extended_hours requires a limit order"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                extended_hours=True,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_risk_check_failure(self, tracking_store: TrackingStore) -> None:
        limits = RiskLimits(blocked_symbols=["AAPL"])
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_invalid_order_params(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid order"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="invalid_side",
                ctx=ctx,
            )

    async def test_no_cycle_id_skips_order_logging(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, cycle_id=None)
        ctx = make_ctx(state)

        state.broker.submit_order.return_value = _sample_order()

        result = await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            ctx=ctx,
        )

        assert result.symbol == "AAPL"
        # No cycle_id → no order logged, but order still placed
        state.broker.submit_order.assert_called_once()

    async def test_alpaca_connection_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.side_effect = ConnectionError("Alpaca unreachable")

        with pytest.raises(ToolError, match="Alpaca unreachable"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                ctx=ctx,
            )

    async def test_alpaca_timeout(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.side_effect = TimeoutError("request timed out")

        # No response: the order may be live, so the agent checks before resubmitting.
        with pytest.raises(ToolError) as exc:
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                ctx=ctx,
            )
        assert str(exc.value) == (
            "Order outcome unknown: the broker sent no response (request timed out), so the "
            "order may be live. Don't place it again until get_orders can show whether it "
            "landed: within minutes if you hold a position or another open order, "
            "otherwise at the start of a later cycle, usually your next."
        )

    @pytest.mark.parametrize("status", [500, 502, 503, 504])
    async def test_alpaca_server_error_is_unknown_outcome(
        self, tracking_store: TrackingStore, status: int
    ) -> None:
        """A 5xx says the server failed, not that it refused: the order may be live."""
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.side_effect = AlpacaAPIError(status, "<html>gateway</html>")

        with pytest.raises(ToolError) as exc:
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(state))
        assert str(exc.value).startswith(
            f"Order outcome unknown: the broker returned a server error (HTTP {status}), so "
            "the order may be live."
        )

    @pytest.mark.parametrize("status", [400, 403, 422, 429])
    async def test_alpaca_4xx_is_a_rejection(
        self, tracking_store: TrackingStore, status: int
    ) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.side_effect = AlpacaAPIError(status, "refused")

        with pytest.raises(ToolError) as exc:
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(state))
        assert str(exc.value) == f"Order submission failed: Alpaca API error {status}: refused"

    async def test_alpaca_rejection(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.side_effect = AlpacaAPIError(400, "insufficient buying power")

        with pytest.raises(ToolError, match="insufficient buying power"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                ctx=ctx,
            )

    @pytest.mark.parametrize("unbookable", ["fill_write_fails", "no_price_yet"])
    async def test_a_placement_fill_left_unbooked_is_booked_by_the_next_reconcile(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, unbookable: str
    ) -> None:
        """An order filled at placement whose fill can't be booked stays working,
        so the next reconcile pass books the fill and the book matches the broker."""
        state = await _make_stock_state(tracking_store)
        filled = _sample_order(
            status=OrderStatus.FILLED, filled_qty=Decimal("10"), filled_avg_price=Decimal("150")
        )
        with monkeypatch.context() as m:
            if unbookable == "fill_write_fails":
                state.broker.submit_order.return_value = filled
                locked = AsyncMock(side_effect=RuntimeError("database is locked"))
                m.setattr(tracking_store, "record_fill_atomic", locked)
            else:
                state.broker.submit_order.return_value = filled.model_copy(
                    update={"filled_avg_price": None}
                )
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(state))
        pending = await tracking_store.get_pending_session_orders("test-session")
        assert [o.order_id for o in pending] == [filled.id]

        await _reconcile_test_session(state, [filled])

        row = await tracking_store.get_session_order(filled.id)
        assert row is not None
        assert (row.status, row.filled_qty) == ("filled", Decimal("10"))
        pos = await state.virtual_book.get_position("test-session", "AAPL")
        assert pos is not None and pos.qty == Decimal("10")


# ── cancel_order ────────────────────────────────────────────────────────────


class TestCancelOrder:
    async def test_success(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Must record the order first so ownership check passes
        await state.virtual_book.record_order(
            "ord-456",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        _simulate_broker_cancels(state)
        result = await cancel_order(order_id="ord-456", ctx=ctx)

        assert result.status == "canceled"
        assert result.order_id == "ord-456"
        state.broker.cancel_order.assert_called_once_with("ord-456", symbol="AAPL")

    async def test_unanswered_cancel_reads_as_failed(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancel with no response says it failed: the order may still be working."""
        state = await _make_stock_state(tracking_store)
        alpaca = AlpacaBroker(make_settings())
        monkeypatch.setattr(state.broker, "error_types", alpaca.error_types)
        state.broker.format_error = alpaca.format_error
        await state.virtual_book.record_order(
            "ord-456",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )
        _simulate_broker_cancels(state)
        state.broker.cancel_order.side_effect = httpx.ReadTimeout("")

        with pytest.raises(ToolError) as exc:
            await cancel_order(order_id="ord-456", ctx=make_ctx(state))
        await alpaca.close()

        assert str(exc.value) == "Failed to cancel order: ReadTimeout (no response received)"

    async def test_rejects_other_strategy_order(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Record order for a different strategy
        await state.virtual_book.record_order(
            "ord-456",
            "ptr-other-a",
            "other-session",
            "other-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        with pytest.raises(ToolError, match="none of your orders has id ord-456"):
            await cancel_order(order_id="ord-456", ctx=ctx)
        state.broker.cancel_order.assert_not_called()

    async def test_unknown_id_names_the_remedy(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match=r"none of your orders has id .* use get_orders"):
            await cancel_order(order_id="5eed0003-0000-0000-0000-000000000000", ctx=ctx)
        state.broker.cancel_order.assert_not_called()

    @pytest.mark.parametrize("asked", ["sp-1", "leg-b"], ids=["spread-id", "leg-id"])
    async def test_spread_cancels_whole_through_its_parent(
        self, tracking_store: TrackingStore, asked: str
    ) -> None:
        """The broker refuses a leg's id: the spread is canceled by its own id, every
        leg's row follows the broker, and its reservation goes with it."""
        state = await _make_stock_state(tracking_store)
        await _record_working_spread(state)
        _simulate_broker_cancels(state, spreads={"sp-1": _SPREAD_LEG_IDS})
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session")

        result = await cancel_order(order_id=asked, ctx=make_ctx(state))

        state.broker.cancel_order.assert_called_once_with("sp-1", symbol="SPY260320C00600000")
        assert (result.order_id, result.status) == (asked, "canceled")
        assert [(o.order_id, o.status) for o in result.linked_orders] == [
            ("leg-a", "canceled"),
            ("leg-b", "canceled"),
        ]
        assert result.warning == (
            "The cancel covers the whole spread sp-1, not one leg: linked_orders lists every leg."
        )
        assert await tracking_store.get_pending_session_orders("test-session") == []
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {}

    async def test_refused_spread_cancel_leaves_it_working(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await _record_working_spread(state)
        _simulate_broker_cancels(state)
        state.broker.cancel_order.side_effect = AlpacaAPIError(422, "order is not cancelable")

        with pytest.raises(ToolError, match=r"^Cancel order sp-1 again: the broker refused"):
            await cancel_order(order_id="sp-1", ctx=make_ctx(state))
        pending = await tracking_store.get_pending_session_orders("test-session")
        assert sorted(o.order_id for o in pending) == list(_SPREAD_LEG_IDS)

    async def test_reports_linked_legs_read_back_from_broker(
        self, tracking_store: TrackingStore
    ) -> None:
        """Cancelling the stop leg of an OCO (parent = take-profit, child =
        stop): the take-profit's status comes from the broker now, not from
        the mirror's last reconcile pass, and a fill it took before the
        broker's group-cancel is booked before it goes terminal."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        vbook = state.virtual_book
        await vbook.record_order(
            "take-profit",
            "ptr-tp",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.SELL,
            Decimal("4"),
        )
        await vbook.record_order(
            "stop",
            "ptr-stop",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.SELL,
            Decimal("4"),
            parent_order_id="take-profit",
        )
        for oid in ("take-profit", "stop"):
            await vbook.record_order_status(oid, "new")

        def broker_order(order_id: str) -> Order:
            partial = order_id == "take-profit"
            return Order(
                id=order_id,
                symbol="AAPL",
                qty=Decimal("4"),
                filled_qty=Decimal("1") if partial else Decimal("0"),
                filled_avg_price=Decimal("150") if partial else None,
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.GTC,
                status=OrderStatus.CANCELED,
            )

        state.broker.get_order.side_effect = broker_order

        result = await cancel_order(order_id="stop", ctx=ctx)

        assert result.status == "canceled"
        assert [(o.order_id, o.status) for o in result.linked_orders] == [
            ("take-profit", "canceled")
        ]
        mirrored = await tracking_store.get_session_order("take-profit")
        assert mirrored is not None
        assert mirrored.status == "canceled"
        assert mirrored.filled_qty == Decimal("1")

    async def test_linked_leg_readback_failure_keeps_the_mirror(
        self, tracking_store: TrackingStore
    ) -> None:
        """The cancel succeeded; a failed read-back of a linked leg reports the
        mirrored status instead of failing the tool. A terminal leg is never
        re-read."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        vbook = state.virtual_book
        await vbook.record_order(
            "entry", "ptr-e", state.session_id, "test-strategy", "AAPL", OrderSide.BUY, Decimal("4")
        )
        await vbook.record_order_status("entry", "filled")
        for leg in ("stop", "take-profit"):
            await vbook.record_order(
                leg,
                f"ptr-{leg}",
                state.session_id,
                "test-strategy",
                "AAPL",
                OrderSide.SELL,
                Decimal("4"),
                parent_order_id="entry",
            )
            await vbook.record_order_status(leg, "new")

        def broker_order(order_id: str) -> Order:
            if order_id == "take-profit":
                raise AlpacaAPIError(500, "boom")
            return Order(
                id=order_id,
                symbol="AAPL",
                qty=Decimal("4"),
                filled_qty=Decimal("0"),
                side=OrderSide.SELL,
                order_type=OrderType.STOP,
                time_in_force=TimeInForce.GTC,
                status=OrderStatus.CANCELED,
            )

        state.broker.get_order.side_effect = broker_order

        result = await cancel_order(order_id="stop", ctx=ctx)

        assert result.status == "canceled"
        assert {(o.order_id, o.status) for o in result.linked_orders} == {
            ("entry", "filled"),
            ("take-profit", "new"),
        }
        assert [c.args[0] for c in state.broker.get_order.call_args_list] == [
            "stop",
            "take-profit",
        ]

    async def test_failure_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await state.virtual_book.record_order(
            "ord-999",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )
        state.broker.cancel_order.side_effect = AlpacaAPIError(404, "not found")

        with pytest.raises(ToolError, match="not found"):
            await cancel_order(order_id="ord-999", ctx=ctx)


class TestGetCycleHistory:
    async def test_returns_completed_cycles(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c1 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c1,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps(
                {"summary": "Bought AAPL", "next_cycle_plan": "Monitor fill"}
            ),
        )
        c2 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.record_session_order(
            order_id="ord-msft-1",
            client_order_id="ptr-sess1-msft1",
            session_id="sess1",
            strategy_name="test",
            symbol="MSFT",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            cycle_id=c2,
        )
        await tracking_store.complete_cycle(
            c2,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps(
                {"summary": "Bought MSFT", "next_cycle_plan": "Check news"}
            ),
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)

        assert len(result.cycles) == 2
        # Most recent first
        assert result.cycles[0].summary == "Bought MSFT"
        assert result.cycles[0].cycle_number == 2
        assert len(result.cycles[0].orders) == 1
        assert result.cycles[0].orders[0].symbol == "MSFT"
        assert result.cycles[1].summary == "Bought AAPL"
        assert result.cycles[1].cycle_number == 1
        assert result.cycles[1].orders == []

    async def test_option_order_prices_read_per_share(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        cid = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.record_session_order(
            order_id="ord-opt-1",
            client_order_id="ptr-sess1-opt1",
            session_id="sess1",
            strategy_name="test",
            symbol="SPY250127C00608000",
            side="buy",
            qty=Decimal("2"),
            order_type="limit",
            limit_price=Decimal("150"),
            cycle_id=cid,
        )
        await tracking_store.complete_cycle(
            cid,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps({"summary": "Bought calls", "next_cycle_plan": "Hold"}),
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")

        result = await get_cycle_history(ctx=make_ctx(state))

        order = result.cycles[0].orders[0]
        assert (order.qty, order.limit_price) == (Decimal("2"), Decimal("1.5"))

    async def test_respects_limit(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        for _ in range(5):
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(limit=2, ctx=ctx)
        assert len(result.cycles) == 2

    async def test_respects_offset(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        for i in range(3):
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(
                cid,
                status=CycleStatus.COMPLETED,
                structured_output=json.dumps({"summary": f"Cycle {i + 1}"}),
            )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(limit=2, offset=1, ctx=ctx)
        assert len(result.cycles) == 2
        # Offset 1 skips the most recent, so we get cycles 2 and 1
        assert result.cycles[0].summary == "Cycle 2"
        assert result.cycles[0].cycle_number == 2
        assert result.cycles[1].summary == "Cycle 1"
        assert result.cycles[1].cycle_number == 1

    async def test_without_session_id(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, cycle_id=None, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_cycle_history(ctx=ctx)

    async def test_excludes_running_cycles(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c1 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(c1, status=CycleStatus.COMPLETED)
        # c2 is still running (not completed)
        await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)
        assert len(result.cycles) == 1
        # cycle 3 is the caller's own in-flight cycle. The first page runs past
        # the newest report so every number up to the live one is accounted for.
        assert [(o.cycle_number, o.status) for o in result.omitted] == [
            (3, "running"),
            (2, "running"),
        ]

    async def test_session_with_no_reports_still_accounts_for_its_cycles(
        self, tracking_store: TrackingStore
    ) -> None:
        """Nothing to page over is exactly when silence misleads — a session
        whose every cycle aborted must still say that, not come back blank."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        for _ in range(2):
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(cid, status=CycleStatus.RATE_LIMITED)
        state = await _make_stock_state(tracking_store, session_id="sess1")  # cycle 3, running
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)
        assert result.cycles == []
        assert [(o.cycle_number, o.status) for o in result.omitted] == [
            (3, "running"),
            (2, "rate_limited"),
            (1, "rate_limited"),
        ]
        # Paging past the end stays silent — those cycles belong to page 0.
        past_end = await get_cycle_history(offset=5, ctx=ctx)
        assert past_end.cycles == []
        assert past_end.omitted == []

    async def test_unbroken_history_omits_only_the_live_cycle(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        for _ in range(3):
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)
        assert [c.cycle_number for c in result.cycles] == [3, 2, 1]
        assert [(o.cycle_number, o.status) for o in result.omitted] == [(4, "running")]

    async def test_paging_explains_every_cycle_number_exactly_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """Each page owns the gaps from its oldest entry up to the next
        reporting cycle above it, so paging leaves no number unaccounted for
        and never reports one twice."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        statuses = [
            CycleStatus.COMPLETED,  # 1
            CycleStatus.RATE_LIMITED,  # 2
            CycleStatus.COMPLETED,  # 3
            CycleStatus.RATE_LIMITED,  # 4
            CycleStatus.COMPLETED,  # 5
            CycleStatus.RATE_LIMITED,  # 6
        ]
        for status in statuses:
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(cid, status=status)
        state = await _make_stock_state(tracking_store, session_id="sess1")  # cycle 7, running
        ctx = make_ctx(state)

        newest = await get_cycle_history(limit=2, offset=0, ctx=ctx)
        assert [c.cycle_number for c in newest.cycles] == [5, 3]
        assert [(o.cycle_number, o.status) for o in newest.omitted] == [
            (7, "running"),
            (6, "rate_limited"),
            (4, "rate_limited"),
        ]

        older = await get_cycle_history(limit=2, offset=2, ctx=ctx)
        assert [c.cycle_number for c in older.cycles] == [1]
        # Cycle 2 sits between this page's entry and the page above it — it
        # must land on exactly one of them, not fall between the two.
        assert [(o.cycle_number, o.status) for o in older.omitted] == [(2, "rate_limited")]

        seen = [c.cycle_number for p in (newest, older) for c in p.cycles]
        seen += [o.cycle_number for p in (newest, older) for o in p.omitted]
        assert sorted(seen) == [1, 2, 3, 4, 5, 6, 7]

    async def test_cycles_before_the_first_report_land_on_the_oldest_page(
        self, tracking_store: TrackingStore
    ) -> None:
        """A session that opens on a capped account reports nothing for its
        first cycles; the page holding its oldest report accounts for them."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        statuses = [
            CycleStatus.RATE_LIMITED,  # 1
            CycleStatus.RATE_LIMITED,  # 2
            CycleStatus.COMPLETED,  # 3
            CycleStatus.RATE_LIMITED,  # 4
            CycleStatus.COMPLETED,  # 5
        ]
        for status in statuses:
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(cid, status=status)
        state = await _make_stock_state(tracking_store, session_id="sess1")  # cycle 6, running
        ctx = make_ctx(state)

        whole = await get_cycle_history(limit=5, ctx=ctx)
        assert [c.cycle_number for c in whole.cycles] == [5, 3]
        assert [o.cycle_number for o in whole.omitted] == [6, 4, 2, 1]

        newest = await get_cycle_history(limit=1, offset=0, ctx=ctx)
        oldest = await get_cycle_history(limit=1, offset=1, ctx=ctx)
        assert [o.cycle_number for o in newest.omitted] == [6]
        assert [c.cycle_number for c in oldest.cycles] == [3]
        assert [o.cycle_number for o in oldest.omitted] == [4, 2, 1]

    async def test_size_cut_paging_lists_every_cycle_exactly_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """Paging on from offset + len(cycles), through size-cut pages too,
        lists each finished cycle once and names each other cycle once."""
        rng = random.Random(0)
        outcomes = [
            CycleStatus.COMPLETED,
            CycleStatus.DEGRADED,
            CycleStatus.FAILED,
            CycleStatus.RATE_LIMITED,
        ]
        cut_pages = 0
        for trial in range(25):
            sid = f"sess{trial}"
            await tracking_store.create_session(sid, "test", "test", "test")
            statuses = [rng.choice(outcomes) for _ in range(rng.randint(0, 10))]
            if rng.random() < 0.5:
                statuses = [CycleStatus.RATE_LIMITED] * rng.randint(1, 3) + statuses
            for status in statuses:
                cid = await tracking_store.create_cycle(
                    harness="test", model="test", agent_role=AgentRole.AGENT, session_id=sid
                )
                report = None
                if status in REPORTING_CYCLE_STATUSES:
                    summary = "s" * rng.choice(
                        [100, PAGE_BUDGET_CHARS // 3, PAGE_BUDGET_CHARS // 2]
                    )
                    report = json.dumps({"summary": summary, "next_cycle_plan": "p"})
                await tracking_store.complete_cycle(cid, status=status, structured_output=report)
            running = rng.random() < 0.5
            state = await _make_stock_state(
                tracking_store, session_id=sid, cycle_id=_SENTINEL if running else None
            )
            ctx = make_ctx(state)
            finished = [n for n, s in enumerate(statuses, start=1) if s in FINISHED_CYCLE_STATUSES]
            others = sorted(set(range(1, len(statuses) + running + 1)) - set(finished))

            for limit in (1, 2, 3, 5):
                listed: list[int] = []
                omitted: list[int] = []
                offset = 0
                while True:
                    page = await get_cycle_history(limit=limit, offset=offset, ctx=ctx)
                    omitted += [o.cycle_number for o in page.omitted]
                    if not page.cycles:
                        break
                    cut_pages += page.truncated
                    listed += [c.cycle_number for c in page.cycles]
                    offset += len(page.cycles)
                context = (limit, running, [str(s) for s in statuses])
                assert sorted(listed) == finished, context
                assert sorted(omitted) == others, context
        assert cut_pages > 0

    async def test_excludes_rate_limited_cycles(self, tracking_store: TrackingStore) -> None:
        """Rate-limit aborts are infra throttling — hidden from the agent's
        history, but still counted in cycle numbering like running cycles."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        c1 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c1,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps({"summary": "First"}),
        )
        c2 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c2, status=CycleStatus.RATE_LIMITED, error="rate limit during cycle"
        )
        c3 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c3,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps({"summary": "Third"}),
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)
        assert len(result.cycles) == 2
        assert result.cycles[0].cycle_number == 3
        assert result.cycles[0].summary == "Third"
        assert result.cycles[1].cycle_number == 1
        assert result.cycles[1].summary == "First"
        # The hole at 2 is named, so throttling can't be read as lost history.
        # 4 is the caller's own in-flight cycle.
        assert [(o.cycle_number, o.status) for o in result.omitted] == [
            (4, "running"),
            (2, "rate_limited"),
        ]

    async def test_numbering_accounts_for_stuck_running_cycles(
        self, tracking_store: TrackingStore
    ) -> None:
        """Cycle numbers must include stuck RUNNING cycles so they match the
        orchestrator's counter. Regression test for light dream lookup failures."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        c1 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c1,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps({"summary": "First"}),
        )
        # c2 simulates a cycle stuck in RUNNING (process crash during cycle)
        await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        c3 = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.complete_cycle(
            c3,
            status=CycleStatus.COMPLETED,
            structured_output=json.dumps({"summary": "Third"}),
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        # get_cycle_history should number c1=1, (c2=2 running, omitted), c3=3
        result = await get_cycle_history(ctx=ctx)
        assert len(result.cycles) == 2
        assert result.cycles[0].cycle_number == 3
        assert result.cycles[0].summary == "Third"
        assert result.cycles[1].cycle_number == 1
        assert result.cycles[1].summary == "First"
        assert [(o.cycle_number, o.status) for o in result.omitted] == [
            (4, "running"),  # the caller's own in-flight cycle
            (2, "running"),
        ]

        # get_cycle_id_by_number should resolve cycle 3 to c3
        resolved = await tracking_store.get_cycle_id_by_number("sess1", 3)
        assert resolved == c3

        # get_cycle_number_map should include the running cycle in numbering
        num_map = await tracking_store.get_cycle_number_map("sess1", {c1, c3})
        assert num_map == {c1: 1, c3: 3}


# ── Passthrough tool handlers ───────────────────────────────────────────────


class TestCycleReadPageBudgets:
    """Size-bounded pages on the review-pipeline reads."""

    async def _seed_fat_cycles(self, tracking_store: TrackingStore, n: int) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        for i in range(n):
            cid = await tracking_store.create_cycle(
                harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
            )
            await tracking_store.complete_cycle(
                cid,
                status=CycleStatus.COMPLETED,
                structured_output=json.dumps(
                    {"summary": f"cycle {i} " + "s" * 4000, "next_cycle_plan": "p" * 4000}
                ),
            )

    async def test_cycle_history_oversized_page_truncates(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed_fat_cycles(tracking_store, 10)
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(limit=10, ctx=ctx)
        assert 0 < len(result.cycles) < 10
        assert result.truncated is True

        # Paging from where the cut landed reaches the rest.
        rest = await get_cycle_history(limit=10, offset=len(result.cycles), ctx=ctx)
        assert rest.cycles
        seen = {c.cycle_number for c in result.cycles} | {c.cycle_number for c in rest.cycles}
        assert len(seen) == len(result.cycles) + len(rest.cycles)

    async def test_cycle_history_small_page_not_truncated(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed_fat_cycles(tracking_store, 2)
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_history(ctx=ctx)
        assert len(result.cycles) == 2
        assert result.truncated is False

    async def test_cycle_tool_calls_oversized_page_cut(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        cid = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        for i in range(60):
            await tracking_store.log_tool_call(
                cid, f"tool_{i}", "a" * 600, 5, result_text="r" * 600
            )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_cycle_tool_calls(cycle_number=1, limit=60, ctx=ctx)
        assert 0 < len(result.tool_calls) < 60
        assert result.has_more is True
        assert result.total == 60

        rest = await get_cycle_tool_calls(
            cycle_number=1, limit=60, offset=len(result.tool_calls), ctx=ctx
        )
        assert len(result.tool_calls) + len(rest.tool_calls) == 60

    async def test_cycle_tool_calls_attribute_subagent_and_script_calls(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        cid = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.log_tool_call(cid, "get_notes", "{}", 5)
        await tracking_store.log_tool_call(cid, "get_stock_bars", "{}", 5, from_script=True)
        await tracking_store.log_tool_call(cid, "web_search", "{}", 5, subagent_name="researcher")
        state = await _make_stock_state(tracking_store, session_id="sess1")

        result = await get_cycle_tool_calls(cycle_number=1, ctx=make_ctx(state))

        assert {(c.tool_name, c.subagent_name, c.from_script) for c in result.tool_calls} == {
            ("get_notes", "", False),
            ("get_stock_bars", "", True),
            ("web_search", "researcher", False),
        }

    async def test_tool_call_detail_carries_full_attribution(
        self, tracking_store: TrackingStore
    ) -> None:
        """A validator handed a bare id never sees the listing, so the detail
        carries who made the call and whether its error was a designed outcome."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        cid = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        call_id = await tracking_store.log_tool_call(
            cid,
            "get_stock_bars",
            "{}",
            0,
            error="Refused: this run's tool-call limit is reached.",
            subagent_name="stock_analyst",
            refused=True,
            from_script=True,
        )
        ctx = make_ctx(await _make_stock_state(tracking_store, session_id="sess1"))

        detail = await get_tool_call(tool_call_id=call_id, ctx=ctx)

        assert (detail.subagent_name, detail.from_script, detail.refused, detail.benign) == (
            "stock_analyst",
            True,
            True,
            False,
        )


class TestGetPortfolio:
    async def test_returns_portfolio(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_portfolio(ctx=ctx)
        assert result.account.strategy_name == "test-strategy"
        assert result.account.invested == Decimal("0")
        assert result.account.realized_pnl == Decimal("0")
        assert result.position_count == 0

    async def test_with_capital_allocation(self, tracking_store: TrackingStore) -> None:
        limits = RiskLimits(max_exposure=Decimal("50000"))
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        ctx = make_ctx(state)

        result = await get_portfolio(ctx=ctx)
        assert result.account.capital_allocation == Decimal("50000")
        assert result.account.equity == Decimal("50000")
        assert result.account.buying_power == Decimal("50000")

    async def test_a_position_without_a_quote_is_marked(
        self, tracking_store: TrackingStore
    ) -> None:
        """It reads as unquoted, and the account says equity and P&L value it at cost;
        a priced position reads as before."""
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, state.session_id, "AAPL", "10", "150", "0")
        await seed_position(tracking_store, state.session_id, "MSFT", "5", "300", "0")
        state.market_data.get_snapshots.return_value = [make_snapshot("AAPL", Decimal("160"))]

        result = to_json(await get_portfolio(ctx=make_ctx(state))).decode()

        assert result.count('"no_quote":true') == 1
        assert '"symbol":"MSFT"' in result.split('"no_quote":true')[0].rsplit("{", 1)[1]
        assert result.endswith(',"note":"Equity and P&L value 1 position with no quote at cost"}')

    async def test_a_fully_priced_portfolio_has_no_markers(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, state.session_id, "AAPL", "10", "150", "0")
        state.market_data.get_snapshots.return_value = [make_snapshot("AAPL", Decimal("160"))]

        result = to_json(await get_portfolio(ctx=make_ctx(state))).decode()

        assert "no_quote" not in result
        assert result.endswith(',"position_count":1}')


class TestGetPositions:
    async def test_returns_empty_positions(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_positions(ctx=ctx)
        assert result.positions == []

    async def test_returns_virtual_positions(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Add a virtual position for this session
        await seed_position(tracking_store, state.session_id, "AAPL", "10", "150", "0")

        result = await get_positions(ctx=ctx)
        assert len(result.positions) == 1
        assert result.positions[0].symbol == "AAPL"
        assert result.positions[0].qty == Decimal("10")


class TestGetPosition:
    async def test_returns_virtual_position(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await seed_position(tracking_store, state.session_id, "AAPL", "10", "150", "0")

        result = await get_stock_position(symbol="AAPL", ctx=ctx)
        assert result.symbol == "AAPL"
        assert result.qty == Decimal("10")

    async def test_no_position_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No position"):
            await get_stock_position(symbol="AAPL", ctx=ctx)

    async def test_closed_zero_qty_position_returns_error(
        self, tracking_store: TrackingStore
    ) -> None:
        # A fully-closed row must read as no position, not a ghost holding.
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await seed_position(tracking_store, state.session_id, "AAPL", "0", "150", "25")

        with pytest.raises(ToolError, match="No position"):
            await get_stock_position(symbol="AAPL", ctx=ctx)


class TestGetOrdersPageBudget:
    """Size-bounded pages: a budget cut still reports more remaining."""

    async def _seed(self, state, n: int, thesis_chars: int) -> None:
        for i in range(n):
            await state.virtual_book.record_order(
                f"ord-{i}",
                f"ptr-test-{i}",
                state.session_id,
                "test-strategy",
                "AAPL",
                OrderSide.BUY,
                Decimal("10"),
                thesis="x" * thesis_chars,
            )

    async def test_oversized_page_cut_to_budget(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._seed(state, 60, thesis_chars=1900)

        result = await get_orders(limit=60, ctx=ctx)
        assert 0 < len(result.orders) < 60
        assert result.has_more is True
        assert result.total == 60

    async def test_offset_pages_through_everything(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._seed(state, 60, thesis_chars=1900)

        seen: set[str] = set()
        offset = 0
        while True:
            page = await get_orders(limit=60, offset=offset, ctx=ctx)
            if not page.orders:
                break
            seen.update(o.order_id for o in page.orders)
            offset += len(page.orders)
        assert len(seen) == 60

    async def test_small_listing_untouched(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._seed(state, 3, thesis_chars=100)

        result = await get_orders(ctx=ctx)
        assert len(result.orders) == 3
        assert result.has_more is False


class TestGetOrders:
    async def test_returns_empty_when_no_orders(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_orders(ctx=ctx)
        assert result.orders == []
        assert result.total == 0

    async def test_returns_only_strategy_orders(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Record an order for this session
        await state.virtual_book.record_order(
            "ord-1",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )
        # Record an order for a different session
        await state.virtual_book.record_order(
            "ord-2",
            "ptr-other-b",
            "other-session",
            "other-strategy",
            "MSFT",
            OrderSide.BUY,
            Decimal("5"),
        )

        result = await get_orders(ctx=ctx)
        assert len(result.orders) == 1
        assert result.orders[0].symbol == "AAPL"
        assert result.total == 1

    async def test_current_cycle_only_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Order in current cycle
        await state.virtual_book.record_order(
            "ord-1",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            cycle_id=state.cycle_id,
        )
        # Order with no cycle (e.g. from a different cycle)
        await state.virtual_book.record_order(
            "ord-2",
            "ptr-test-b",
            state.session_id,
            "test-strategy",
            "MSFT",
            OrderSide.BUY,
            Decimal("5"),
        )

        # Without filter — returns both
        result = await get_orders(ctx=ctx)
        assert result.total == 2

        # current_cycle_only — returns only the current cycle's order
        result = await get_orders(current_cycle_only=True, ctx=ctx)
        assert result.total == 1
        assert result.orders[0].symbol == "AAPL"

    async def test_no_session_raises(self, tracking_store: TrackingStore) -> None:
        """Sessionless callers (e.g. test-session tokens) get a clean error,
        not a silently-empty result keyed to an 'unknown' session."""
        state = await _make_stock_state(tracking_store, cycle_id=None, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_orders(ctx=ctx)

    async def test_session_without_strategy_reads(self, tracking_store: TrackingStore) -> None:
        """Read-only supporting contexts (advisor) carry a session but no
        strategy name — session-scoped reads must still work."""
        state = await _make_stock_state(tracking_store, cycle_id=None)
        state.strategy_name = None
        ctx = make_ctx(state)

        result = await get_orders(ctx=ctx)
        assert result.total == 0


class TestGetOrder:
    async def test_owned_order_returns_successfully(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await state.virtual_book.record_order(
            "ord-1",
            "ptr-test-a",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        result = await get_order(order_id="ord-1", ctx=ctx)
        assert result.symbol == "AAPL"

    async def test_unowned_order_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Order belongs to a different session
        await state.virtual_book.record_order(
            "ord-1",
            "ptr-other-a",
            "other-session",
            "other-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        with pytest.raises(ToolError, match="none of your orders has id ord-1"):
            await get_order(order_id="ord-1", ctx=ctx)


class TestOrderIdPrefix:
    """Order IDs resolve from an abbreviation the way short git hashes do."""

    @staticmethod
    async def _record(
        state: StockServerState, order_id: str, *, session_id: str | None = None
    ) -> None:
        await state.virtual_book.record_order(
            order_id,
            f"ptr-{order_id}",
            session_id or state.session_id,
            "test-strategy",
            "KXEXAMPLE-27MAR01-T70:yes",
            OrderSide.BUY,
            Decimal("40"),
            order_type="limit",
            limit_price=Decimal("0.35"),
            status="resting",
        )

    async def test_unique_prefix_resolves(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        await self._record(state, "5eed0001-1e60-4000-8000-000000000001")

        result = await get_order(order_id="5eed0001-1e", ctx=make_ctx(state))

        assert result.order_id == "5eed0001-1e60-4000-8000-000000000001"

    async def test_ambiguous_prefix_lists_every_candidate(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        ids = [f"5eed0001-0ad8-4000-8000-00000000000{n}" for n in (1, 2)]
        for oid in ids:
            await self._record(state, oid)

        with pytest.raises(ToolError) as exc:
            await get_order(order_id="5eed0001", ctx=make_ctx(state))

        message = str(exc.value)
        assert "5eed0001 matches several of your orders — pass the full ID" in message
        for oid in ids:
            assert re.search(
                r"- BUY 40 KXEXAMPLE-27MAR01-T70:yes limit @yes=\$0\.35 \(resting\) — .+ ago"
                rf" · id {oid}",
                message,
            )

    async def test_candidate_list_is_capped(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        for n in range(7):
            await self._record(state, f"5eed0002-0000-4000-8000-00000000000{n}")

        with pytest.raises(ToolError) as exc:
            await get_order(order_id="5eed0002", ctx=make_ctx(state))

        message = str(exc.value)
        assert message.count("· id 5eed0002-") == 5
        assert message.endswith("- …and more (get_orders lists them all)")

    async def test_other_sessions_orders_do_not_collide(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._record(state, "5eed0001-0ad8-4000-8000-000000000001")
        await self._record(
            state, "5eed0001-1e60-4000-8000-000000000002", session_id="other-session"
        )

        result = await get_order(order_id="5eed0001", ctx=make_ctx(state))

        assert result.order_id == "5eed0001-0ad8-4000-8000-000000000001"

    async def test_exact_match_wins_over_longer_ids_it_prefixes(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._record(state, "ord-cross-1")
        await self._record(state, "ord-cross-10")

        result = await get_order(order_id="ord-cross-1", ctx=make_ctx(state))

        assert result.order_id == "ord-cross-1"

    async def test_cancel_by_unique_prefix_uses_the_full_id(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        full_id = "5eed0003-c7e9-4a1b-9c2d-000000000001"
        await self._record(state, full_id)

        result = await cancel_order(order_id="5eed0003", ctx=make_ctx(state))

        assert result.order_id == full_id
        state.broker.cancel_order.assert_called_once_with(
            full_id, symbol="KXEXAMPLE-27MAR01-T70:yes"
        )

    async def test_cancel_by_ambiguous_prefix_cancels_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        for n in (1, 2):
            await self._record(state, f"5eed0001-0ad8-4000-8000-00000000000{n}")

        with pytest.raises(ToolError, match="matches several of your orders"):
            await cancel_order(order_id="5eed0001", ctx=make_ctx(state))
        state.broker.cancel_order.assert_not_called()

    @pytest.mark.parametrize("order_id", ["5eed000", "________", "5eed0001%"])
    async def test_short_or_pattern_input_matches_nothing(
        self, tracking_store: TrackingStore, order_id: str
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._record(state, "5eed0001-0ad8-4000-8000-000000000001")

        with pytest.raises(ToolError, match="none of your orders has id"):
            await get_order(order_id=order_id, ctx=make_ctx(state))


class TestCancelAllOrders:
    async def test_cancels_strategy_orders_only(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Two orders for this session, one for another
        await state.virtual_book.record_order(
            "o1", "c1", state.session_id, "test-strategy", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await state.virtual_book.record_order(
            "o2", "c2", state.session_id, "test-strategy", "MSFT", OrderSide.BUY, Decimal("5")
        )
        await state.virtual_book.record_order(
            "o3", "c3", "other-session", "other-strategy", "GOOG", OrderSide.BUY, Decimal("20")
        )

        _simulate_broker_cancels(state)
        result = await cancel_all_orders(ctx=ctx)
        assert result.status == "canceled"
        assert result.count == 2
        # Should only cancel the 2 orders belonging to test-strategy
        assert state.broker.cancel_order.call_count == 2

    async def test_no_orders_returns_zero(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await cancel_all_orders(ctx=ctx)
        assert result.count == 0

    async def test_working_spread_canceled_whole(self, tracking_store: TrackingStore) -> None:
        """A spread is canceled once, by its own id, and its legs counted like orders."""
        state = await _make_stock_state(tracking_store)
        await state.virtual_book.record_order(
            "o1", "c1", state.session_id, "test-strategy", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _record_working_spread(state)
        _simulate_broker_cancels(state, spreads={"sp-1": _SPREAD_LEG_IDS})

        result = await cancel_all_orders(ctx=make_ctx(state))

        assert (result.status, result.count) == ("canceled", 3)
        assert sorted(c.args[0] for c in state.broker.cancel_order.call_args_list) == [
            "o1",
            "sp-1",
        ]
        assert await tracking_store.get_pending_session_orders("test-session") == []

    async def test_broker_rejected_cancel_surfaced(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await state.virtual_book.record_order(
            "o1", "c1", state.session_id, "test-strategy", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await state.virtual_book.record_order(
            "o2", "c2", state.session_id, "test-strategy", "MSFT", OrderSide.BUY, Decimal("5")
        )

        async def _cancel(order_id: str, *, symbol: str) -> None:
            if order_id == "o2":
                raise RuntimeError("broker said no")

        state.broker.cancel_order.side_effect = _cancel
        state.broker.get_order.side_effect = lambda oid: _sample_order(
            order_id=oid, status=OrderStatus.CANCELED
        )

        result = await cancel_all_orders(ctx=ctx)
        assert result.status == "partial"
        assert result.count == 1
        assert result.failed_order_ids == ["o2"]

    async def test_pending_and_filled_results_classified(
        self, tracking_store: TrackingStore
    ) -> None:
        """Cancels stuck in pending_cancel, refused, or beaten by a fill must not
        be counted as canceled."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        for oid, coid, sym in [
            ("o1", "c1", "AAPL"),
            ("o2", "c2", "MSFT"),
            ("o3", "c3", "XLF"),
            ("o4", "c4", "IWM"),
        ]:
            await state.virtual_book.record_order(
                oid, coid, state.session_id, "test-strategy", sym, OrderSide.BUY, Decimal("1")
            )

        orders = {
            "o1": _sample_order(order_id="o1", qty=Decimal("1"), status=OrderStatus.CANCELED),
            "o2": _sample_order(
                order_id="o2", symbol="MSFT", qty=Decimal("1"), status=OrderStatus.PENDING_CANCEL
            ),
            "o3": _sample_order(
                order_id="o3",
                symbol="XLF",
                qty=Decimal("1"),
                filled_qty=Decimal("1"),
                filled_avg_price=Decimal("10"),
                status=OrderStatus.FILLED,
            ),
            "o4": _sample_order(
                order_id="o4", symbol="IWM", qty=Decimal("1"), status=OrderStatus.PENDING_NEW
            ),
        }

        async def cancel(order_id: str, *, symbol: str) -> None:
            if order_id == "o4":
                raise AlpacaAPIError(422, "order is not cancelable")

        state.broker.cancel_order.side_effect = cancel
        state.broker.get_order.side_effect = lambda oid: orders[oid]

        result = await cancel_all_orders(ctx=ctx)
        assert result.status == "partial"
        assert result.count == 1
        assert result.not_final_order_ids == ["o2"]
        assert result.filled_order_ids == ["o3"]
        assert result.failed_order_ids == ["o4"]


class TestCancelFilledOrder:
    """cancel_order must report the broker's real post-cancel status."""

    async def _setup_order(self, state: StockServerState) -> OrderLog:
        await state.virtual_book.record_order(
            "ord-filled",
            "ptr-test-filled",
            state.session_id,
            "test-strategy",
            "KO",
            OrderSide.BUY,
            Decimal("1"),
        )
        row = await state.tracker.get_session_order("ord-filled")
        assert row is not None
        return row

    def _filled_order(self) -> Order:
        return _sample_order(
            order_id="ord-filled",
            symbol="KO",
            qty=Decimal("1"),
            filled_qty=Decimal("1"),
            filled_avg_price=Decimal("61.40"),
            status=OrderStatus.FILLED,
            order_type=OrderType.LIMIT,
            client_order_id="ptr-test-filled",
        )

    def _canceled_order(
        self, filled_qty: Decimal = Decimal("0"), filled_avg_price: Decimal | None = None
    ) -> Order:
        return _sample_order(
            order_id="ord-filled",
            symbol="KO",
            qty=Decimal("1"),
            filled_qty=filled_qty,
            filled_avg_price=filled_avg_price,
            status=OrderStatus.CANCELED,
            order_type=OrderType.LIMIT,
            client_order_id="ptr-test-filled",
        )

    async def test_cancel_of_filled_order_raises(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_order(state)

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = self._filled_order()

        with pytest.raises(ToolError, match="already filled"):
            await cancel_order(order_id="ord-filled", ctx=ctx)

        # Verify vbook records the real status, not "canceled"
        orders = await tracking_store.get_session_orders("test-session")
        by_id = {o.order_id: o for o in orders}
        assert by_id["ord-filled"].status == "filled"

    async def test_cancel_of_pending_order_succeeds(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_order(state)

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = self._canceled_order()

        result = await cancel_order(order_id="ord-filled", ctx=ctx)
        assert result.status == "canceled"
        assert result.warning is None

    async def test_cancel_stuck_in_pending_cancel_reports_real_status(
        self, tracking_store: TrackingStore
    ) -> None:
        """A cancel the broker accepted but didn't finalize must not be
        reported as 'canceled' — the order is still live at the broker."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_order(state)

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = self._canceled_order().model_copy(
            update={"status": OrderStatus.PENDING_CANCEL}
        )

        result = await cancel_order(order_id="ord-filled", ctx=ctx)
        assert result.status == "pending_cancel"
        assert result.warning is not None

        # Non-terminal status keeps the order in reconciliation's pending set
        pending = await tracking_store.get_pending_session_orders("test-session")
        assert [o.order_id for o in pending] == ["ord-filled"]

    @pytest.mark.parametrize(
        ("read_back", "working"),
        [
            (OrderStatus.NEW, True),
            (OrderStatus.PENDING_NEW, True),
            (OrderStatus.PENDING_CANCEL, False),
            (OrderStatus.CANCELED, False),
        ],
        ids=["still-working", "just-replaced", "already-canceling", "already-canceled"],
    )
    async def test_refused_cancel_is_told_by_the_read_back(
        self, tracking_store: TrackingStore, read_back: OrderStatus, working: bool
    ) -> None:
        """The broker's 422 refuses a cancel it won't take now (a spread leg, an
        order a moment after its replace), and one racing the order's end; only
        the first leaves the order working."""
        state = await _make_stock_state(tracking_store)
        await self._setup_order(state)
        state.broker.cancel_order.side_effect = AlpacaAPIError(422, "order is not cancelable")
        state.broker.get_order.return_value = self._canceled_order().model_copy(
            update={"status": read_back}
        )

        if working:
            with pytest.raises(ToolError) as exc:
                await cancel_order(order_id="ord-filled", ctx=make_ctx(state))
            assert str(exc.value) == (
                "Cancel order ord-filled again: the broker refused this cancel, and the "
                f"order is still working ({read_back}). Its answer: Alpaca API error 422: "
                "order is not cancelable"
            )
            return
        result = await cancel_order(order_id="ord-filled", ctx=make_ctx(state))
        assert result.status == read_back.value
        if read_back is OrderStatus.PENDING_CANCEL:
            assert result.warning is not None
            assert result.warning.startswith("The broker accepted the cancel")

    async def test_cancel_and_record_returns_broker_status(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        row = await self._setup_order(state)

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = self._filled_order()

        log = structlog.get_logger()
        actual = await cancel_and_record(state, row, log)
        assert actual.status == "filled"

    async def test_cancel_records_partial_fill_fees(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        row = await self._setup_order(state)

        partial = self._canceled_order(Decimal("0.5"), Decimal("61.40"))
        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = partial
        state.broker.estimate_fee = lambda **_kw: Decimal("0.03")

        log = structlog.get_logger()
        await cancel_and_record(state, row, log)

        orders = await tracking_store.get_session_orders("test-session")
        by_id = {o.order_id: o for o in orders}
        assert by_id["ord-filled"].total_fees == Decimal("0.03")

    async def test_cancel_fee_follows_the_orders_own_market(
        self, tracking_store: TrackingStore
    ) -> None:
        """A cancel isn't market-scoped, so it can resolve another market's state;
        the fee follows the order, since one Alpaca broker serves every market."""
        state = await _make_stock_state(tracking_store)
        state.market = MarketType.OPTIONS
        row = await self._setup_order(state)

        partial = self._canceled_order(Decimal("0.5"), Decimal("61.40"))
        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = partial
        markets: list[MarketType] = []

        def estimate_fee(**kw: Any) -> Decimal:
            markets.append(kw["market"])
            return Decimal("0.03")

        state.broker.estimate_fee = estimate_fee

        await cancel_and_record(state, row, structlog.get_logger())

        assert markets == [MarketType.STOCKS]

    async def test_failed_read_back_leaves_the_order_for_reconciliation(
        self, tracking_store: TrackingStore
    ) -> None:
        """Assuming it canceled would lose a fill that beat the cancel."""
        state = await _make_stock_state(tracking_store)
        row = await self._setup_order(state)

        state.broker.cancel_order.return_value = None
        state.broker.get_order.side_effect = ConnectionError("network down")

        log = structlog.get_logger()
        actual = await cancel_and_record(state, row, log)
        assert actual.status == row.status
        pending = await tracking_store.get_pending_session_orders("test-session")
        assert [o.order_id for o in pending] == ["ord-filled"]

    async def test_partial_fill_before_the_cancel_is_reported(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._setup_order(state)
        state.broker.get_order.return_value = self._canceled_order(Decimal("0.5"), Decimal("61.40"))

        result = await cancel_order(order_id="ord-filled", ctx=make_ctx(state))

        assert result.status == "canceled"
        assert result.warning == "0.5 of 1 filled before the cancel landed — that fill stands."

    @pytest.mark.parametrize("unbookable", ["no_price_yet", "fill_write_fails"])
    async def test_a_partial_fill_the_cancel_cannot_book_posts_later(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, unbookable: str
    ) -> None:
        """The order stays working, as the pending warning promises, so the next
        reconcile pass books the fill and records the cancel."""
        state = await _make_stock_state(tracking_store)
        row = await self._setup_order(state)
        canceled = self._canceled_order(Decimal("0.5"), Decimal("61.40"))
        with monkeypatch.context() as m:
            if unbookable == "no_price_yet":
                state.broker.get_order.return_value = self._canceled_order(Decimal("0.5"))
            else:
                state.broker.get_order.return_value = canceled
                locked = AsyncMock(side_effect=RuntimeError("database is locked"))
                m.setattr(tracking_store, "record_fill_atomic", locked)
            outcome = await cancel_and_record(state, row, structlog.get_logger())

        assert outcome == CancelOutcome("canceled", Decimal("0.5"), fill_pending=True)
        pending = await tracking_store.get_pending_session_orders("test-session")
        assert [o.order_id for o in pending] == ["ord-filled"]

        await _reconcile_test_session(state, [canceled])

        booked = await tracking_store.get_session_order("ord-filled")
        assert booked is not None
        assert (booked.status, booked.filled_qty) == ("canceled", Decimal("0.5"))

    async def test_cancel_all_reports_a_partial_fill_that_beat_the_cancel(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._setup_order(state)
        state.broker.get_order.return_value = self._canceled_order(Decimal("0.5"), Decimal("61.40"))

        result = await cancel_all_orders(ctx=make_ctx(state))

        assert (result.status, result.count, result.filled_order_ids) == (
            "partial",
            0,
            ["ord-filled"],
        )


class TestCancelBracketEntry:
    """Canceling a bracket entry cancels its exit legs at the broker — even
    after the entry filled — so a filled entry is never sent a cancel."""

    async def _bracket(
        self, state: StockServerState, *, filled: bool = False, order_class: str = "bracket"
    ) -> None:
        vbook = state.virtual_book
        await vbook.record_order(
            "entry",
            "ptr-entry",
            state.session_id,
            "test-strategy",
            "SPY",
            OrderSide.BUY,
            Decimal("2"),
            order_type="limit",
            order_class=order_class,
        )
        await vbook.record_order_status("entry", "new")
        if filled:
            await vbook.record_fill("entry", Decimal("2"), Decimal("612"))
        for leg, status in (("stop", "held"), ("take-profit", "new")):
            await vbook.record_order(
                leg,
                f"ptr-{leg}",
                state.session_id,
                "test-strategy",
                "SPY",
                OrderSide.SELL,
                Decimal("2"),
                parent_order_id="entry",
            )
            await vbook.record_order_status(leg, status)

    def _broker_order(
        self, order_id: str, status: OrderStatus, filled_qty: Decimal = Decimal("0")
    ) -> Order:
        return _sample_order(
            order_id=order_id,
            symbol="SPY",
            qty=Decimal("2"),
            filled_qty=filled_qty,
            filled_avg_price=Decimal("612") if filled_qty else None,
            status=status,
            order_type=OrderType.LIMIT,
        )

    def _serve(
        self,
        state: StockServerState,
        entry: Order,
        canceled_entry: Order | None = None,
        legs: tuple[OrderStatus, OrderStatus] = (OrderStatus.HELD, OrderStatus.NEW),
    ) -> None:
        """The broker reads the entry as ``entry`` until it's canceled, then as
        ``canceled_entry``; the stop and take-profit read ``legs``."""
        exits = zip(("stop", "take-profit"), legs, strict=True)
        before = {"entry": entry} | {leg: self._broker_order(leg, st) for leg, st in exits}
        after = {"entry": canceled_entry} if canceled_entry else None
        _simulate_broker_cancels(state, before=before, after=after)

    @pytest.mark.parametrize("order_class", ["bracket", "oto"])
    async def test_filled_entry_is_never_sent_a_cancel(
        self, tracking_store: TrackingStore, order_class: str
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state, filled=True, order_class=order_class)
        self._serve(state, self._broker_order("entry", OrderStatus.FILLED, Decimal("2")))

        with pytest.raises(ToolError) as exc:
            await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_not_called()
        assert "already filled" in str(exc.value)
        assert "Its exit orders: " in str(exc.value)
        assert "stop held" in str(exc.value) and "take-profit new" in str(exc.value)

    async def test_fill_the_mirror_missed_is_booked_instead_of_canceled(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        self._serve(state, self._broker_order("entry", OrderStatus.FILLED, Decimal("2")))

        with pytest.raises(ToolError, match="already filled"):
            await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_not_called()
        positions = await state.virtual_book.get_positions(state.session_id)
        assert [(p.symbol, p.qty) for p in positions] == [("SPY", Decimal("2"))]

    async def test_cancel_that_reached_a_fill_flags_the_exits(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        self._serve(
            state,
            self._broker_order("entry", OrderStatus.NEW),
            self._broker_order("entry", OrderStatus.FILLED, Decimal("2")),
            legs=(OrderStatus.CANCELED, OrderStatus.CANCELED),
        )

        with pytest.raises(ToolError) as exc:
            await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_called_once_with("entry", symbol="SPY")
        assert "The cancel reached the broker as the order filled" in str(exc.value)
        assert "stop canceled" in str(exc.value) and "take-profit canceled" in str(exc.value)

    async def test_entry_that_already_ended_reports_its_fill_without_a_cancel(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        self._serve(state, self._broker_order("entry", OrderStatus.EXPIRED, Decimal("1")))

        result = await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_not_called()
        assert result.status == "expired"
        assert (
            result.warning
            == "The order was already expired, with 1 of 2 filled — that fill stands."
        )

    async def test_paused_entry_is_still_canceled(self, tracking_store: TrackingStore) -> None:
        """done_for_day is terminal for reconciliation, but the order can still fill."""
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        self._serve(
            state,
            self._broker_order("entry", OrderStatus.DONE_FOR_DAY),
            self._broker_order("entry", OrderStatus.CANCELED),
        )

        result = await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_called_once_with("entry", symbol="SPY")
        assert (result.status, result.warning) == ("canceled", None)

    async def test_failed_read_sends_no_cancel(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        state.broker.get_order.side_effect = AlpacaAPIError(500, "boom")

        with pytest.raises(ToolError, match="Failed to cancel order"):
            await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_not_called()

    async def test_partial_fill_cancel_says_the_exits_went_with_it(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._bracket(state)
        self._serve(
            state,
            self._broker_order("entry", OrderStatus.PARTIALLY_FILLED, Decimal("1")),
            self._broker_order("entry", OrderStatus.CANCELED, Decimal("1")),
            legs=(OrderStatus.CANCELED, OrderStatus.CANCELED),
        )

        result = await cancel_order(order_id="entry", ctx=make_ctx(state))

        state.broker.cancel_order.assert_called_once_with("entry", symbol="SPY")
        assert result.status == "canceled"
        assert result.warning == (
            "1 of 2 filled before the cancel landed — that fill stands. Its exit orders "
            "were canceled with it, so those shares have no exits."
        )


class TestClosePosition:
    async def _setup_virtual_position(
        self, store: TrackingStore, session_id: str = "test-session", qty: str = "10"
    ) -> None:
        """Set up a virtual position for test-session."""
        await seed_position(store, session_id, "AAPL", qty, "140", "0")

    async def test_success(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store)

        filled_order = _sample_order(
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.FILLED,
        )
        state.broker.submit_order.return_value = filled_order

        result = await close_stock_position(symbol="AAPL", ctx=ctx)
        assert result.order.symbol == "AAPL"
        state.broker.submit_order.assert_called_once()

    async def test_a_short_is_bought_back_with_a_day_market_order(
        self, tracking_store: TrackingStore
    ) -> None:
        """As the tool says: a short closes with a buy, and the close is a day market
        order in regular hours only, so placed after the close it waits for the open."""
        state = await _make_stock_state(tracking_store)
        await self._setup_virtual_position(tracking_store, qty="-10")
        state.broker.submit_order.return_value = _sample_order(status=OrderStatus.NEW)

        await close_stock_position(symbol="AAPL", ctx=make_ctx(state))

        [request] = state.broker.submit_order.call_args.args
        assert (request.side, request.qty, request.order_type) == (
            OrderSide.BUY,
            Decimal("10"),
            OrderType.MARKET,
        )
        assert request.time_in_force is TimeInForce.DAY and not request.extended_hours

    @pytest.mark.parametrize(
        ("status", "warned"),
        [
            (OrderStatus.NEW, False),
            (OrderStatus.ACCEPTED, False),
            (OrderStatus.ACCEPTED_FOR_BIDDING, False),
            (OrderStatus.PARTIALLY_FILLED, True),
            (OrderStatus.REJECTED, True),
        ],
    )
    async def test_a_working_close_is_not_flagged(
        self, tracking_store: TrackingStore, status: OrderStatus, warned: bool
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._setup_virtual_position(tracking_store)
        state.broker.submit_order.return_value = _sample_order(status=status)

        result = await close_stock_position(symbol="AAPL", ctx=make_ctx(state))

        assert (result.warning is not None) == warned

    async def test_no_position_returns_error(self, tracking_store: TrackingStore) -> None:
        """Close on symbol with no virtual position should raise ToolError."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No position"):
            await close_stock_position(symbol="AAPL", ctx=ctx)

    async def test_closed_zero_qty_position_returns_error(
        self, tracking_store: TrackingStore
    ) -> None:
        """Close on a fully-closed row reads as no position — nothing to close."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store, qty="0")

        with pytest.raises(ToolError, match="No position"):
            await close_stock_position(symbol="AAPL", ctx=ctx)
        state.broker.submit_order.assert_not_called()

    async def test_restricted_symbol_close_rejected(self, tracking_store: TrackingStore) -> None:
        """The one exit-path risk check: restricted symbols can't be closed
        by the agent, and the rejection must not strip resting orders."""
        state = await _make_stock_state(tracking_store)
        state.risk.portfolio = PortfolioRiskLimits(restricted_symbols=["ACME"])
        ctx = make_ctx(state)
        await seed_position(tracking_store, "test-session", "ACME", "6", "270", "0")

        with pytest.raises(ToolError, match="restricted"):
            await close_stock_position(symbol="ACME", ctx=ctx)
        state.broker.submit_order.assert_not_called()
        state.broker.cancel_order.assert_not_called()

    async def test_stuck_pre_close_cancel_surfaces_warning(
        self, tracking_store: TrackingStore
    ) -> None:
        """A pre-close cancel left in pending_cancel must show up in the
        close warning — the resting order could still fill — and the close
        sells only what it leaves."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store)
        await state.virtual_book.record_order(
            "stuck-1",
            "c-stuck",
            "test-session",
            "test-strategy",
            "AAPL",
            OrderSide.SELL,
            Decimal("5"),
        )

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = _sample_order(
            order_id="stuck-1", qty=Decimal("5"), status=OrderStatus.PENDING_CANCEL
        )
        state.broker.submit_order.return_value = _sample_order(
            qty=Decimal("5"), status=OrderStatus.NEW
        )

        result = await close_stock_position(symbol="AAPL", ctx=ctx)
        assert state.broker.submit_order.call_args.args[0].qty == Decimal("5")
        assert result.warning == (
            "Close sent for 5 of 10 AAPL: order(s) stuck-1 could not be canceled and "
            "already sell the rest. Retry the close in a few seconds."
        )

    async def test_close_not_sent_when_uncancelled_exits_cover_the_position(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled bracket's exits already sell the whole position: with their
        cancels failed, a close would sell it twice."""
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, "test-session", "XYZ", "10", "100", "0")
        await _seed_filled_xyz_bracket(tracking_store)
        state.broker.cancel_order.side_effect = AlpacaAPIError(500, "internal error")

        with pytest.raises(ToolError) as refused:
            await close_stock_position(symbol="XYZ", ctx=make_ctx(state))

        assert str(refused.value) == (
            "Close not submitted: order(s) tp-1, sl-1 could not be canceled and already "
            "sell all 10 XYZ. Retry the close in a few seconds."
        )
        state.broker.submit_order.assert_not_called()

    async def test_uncancelled_exits_of_one_bracket_cover_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """A bracket's take-profit and stop each sell its 10 shares, but only one can
        fill: with both uncancelled, a long of 15 closes the other 5."""
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, "test-session", "XYZ", "15", "100", "0")
        await _seed_filled_xyz_bracket(tracking_store)
        state.broker.cancel_order.side_effect = AlpacaAPIError(500, "internal error")
        state.broker.submit_order.return_value = _sample_order(
            symbol="XYZ", qty=Decimal("5"), status=OrderStatus.NEW
        )

        result = await close_stock_position(symbol="XYZ", ctx=make_ctx(state))

        [request] = state.broker.submit_order.call_args.args
        assert (request.side, request.qty) == (OrderSide.SELL, Decimal("5"))
        assert result.warning == (
            "Close sent for 5 of 15 XYZ: order(s) tp-1, sl-1 could not be canceled and "
            "already sell the rest. Retry the close in a few seconds."
        )

    async def test_short_close_buys_back_only_what_uncancelled_covers_leave(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        await seed_position(tracking_store, "test-session", "XYZ", "-10", "100", "0")
        await state.virtual_book.record_order(
            "cover-1",
            "c-cover",
            "test-session",
            "test-strategy",
            "XYZ",
            OrderSide.BUY,
            Decimal("3"),
        )
        stuck = _sample_order(
            order_id="cover-1", symbol="XYZ", qty=Decimal("3"), status=OrderStatus.PENDING_CANCEL
        )
        _simulate_broker_cancels(state, after={"cover-1": stuck})
        state.broker.submit_order.return_value = _sample_order(
            symbol="XYZ", qty=Decimal("7"), status=OrderStatus.NEW
        )

        result = await close_stock_position(symbol="XYZ", ctx=make_ctx(state))

        [request] = state.broker.submit_order.call_args.args
        assert (request.side, request.qty) == (OrderSide.BUY, Decimal("7"))
        assert result.warning == (
            "Close sent for 7 of 10 XYZ: order(s) cover-1 could not be canceled and "
            "already buy back the rest. Retry the close in a few seconds."
        )

    async def test_close_is_sized_after_a_fill_the_cancel_uncovers(
        self, tracking_store: TrackingStore
    ) -> None:
        """A resting sell that part-filled before its pre-close cancel landed has
        already sold those shares: the close sells only what is left."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store)
        await state.virtual_book.record_order(
            "rest-1",
            "c-rest",
            "test-session",
            "test-strategy",
            "AAPL",
            OrderSide.SELL,
            Decimal("5"),
        )

        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = _sample_order(
            order_id="rest-1",
            qty=Decimal("5"),
            filled_qty=Decimal("2"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.CANCELED,
        )
        state.broker.submit_order.return_value = _sample_order(status=OrderStatus.NEW)

        await close_stock_position(symbol="AAPL", ctx=ctx)

        state.broker.submit_order.assert_called_once()
        assert state.broker.submit_order.call_args.args[0].qty == Decimal("8")

    async def test_unreadable_open_orders_block_the_close(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without the open-order list no resting sell gets canceled, so the close
        could oversell: the tool fails instead of submitting, and the log keeps why."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store)
        monkeypatch.setattr(
            state.virtual_book,
            "get_open_symbol_orders",
            AsyncMock(side_effect=sqlite3.OperationalError("database is locked")),
        )

        with (
            structlog.testing.capture_logs() as logs,
            pytest.raises(ToolError) as refused,
        ):
            await close_stock_position(symbol="AAPL", ctx=ctx)

        assert str(refused.value) == (
            "Close not submitted: your open AAPL orders couldn't be read to cancel them "
            "first. Retry the close."
        )

        state.broker.submit_order.assert_not_called()
        [lookup] = [e for e in logs if e["event"] == "pre_close_cancel_lookup_failed"]
        assert lookup["error"] == "database is locked"

    async def test_logs_sell_side_for_long(self, tracking_store: TrackingStore) -> None:
        """Long position close should submit a SELL order."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_virtual_position(tracking_store, qty="10")

        filled_order = _sample_order(
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.FILLED,
        )
        state.broker.submit_order.return_value = filled_order

        await close_stock_position(symbol="AAPL", ctx=ctx)

        orders = await tracking_store.get_orders(state.cycle_id)
        assert len(orders) == 1
        assert orders[0].side == OrderSide.SELL
        assert orders[0].qty == Decimal("10")


class TestReadOnlyMode:
    """Write tools should raise ToolError when read_only=True."""

    async def _make_read_only_ctx(self, tracking_store: TrackingStore) -> Mock:
        state = await _make_stock_state(tracking_store)
        state.read_only = True
        return make_ctx(state)

    async def test_place_order_blocked(self, tracking_store: TrackingStore) -> None:
        ctx = await self._make_read_only_ctx(tracking_store)
        with pytest.raises(ToolError, match="read-only"):
            await place_stock_order(symbol="SPY", qty=1, side="buy", ctx=ctx)

    async def test_cancel_order_blocked(self, tracking_store: TrackingStore) -> None:
        ctx = await self._make_read_only_ctx(tracking_store)
        with pytest.raises(ToolError, match="read-only"):
            await cancel_order(order_id="ord-1", ctx=ctx)

    async def test_cancel_all_orders_blocked(self, tracking_store: TrackingStore) -> None:
        ctx = await self._make_read_only_ctx(tracking_store)
        with pytest.raises(ToolError, match="read-only"):
            await cancel_all_orders(ctx=ctx)

    async def test_close_position_blocked(self, tracking_store: TrackingStore) -> None:
        ctx = await self._make_read_only_ctx(tracking_store)
        with pytest.raises(ToolError, match="read-only"):
            await close_stock_position(symbol="SPY", ctx=ctx)

    async def test_read_tools_still_work(self, tracking_store: TrackingStore) -> None:
        """Read-only mode should not block read tools like get_stock_quote."""
        state = await _make_stock_state(tracking_store)
        state.read_only = True
        ctx = make_ctx(state)
        state.market_data.get_latest_quote.return_value = _sample_quote("SPY")

        result = await get_stock_quote(symbol="SPY", ctx=ctx)
        assert result.symbol == "SPY"


class TestGetQuote:
    async def test_returns_quote(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_latest_quote.return_value = _sample_quote("AAPL")

        result = await get_stock_quote(symbol="aapl", ctx=ctx)
        assert result.symbol == "AAPL"


class TestGetQuotes:
    async def test_returns_multiple_quotes(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_latest_quotes.return_value = [
            _sample_quote("AAPL"),
            _sample_quote("MSFT"),
        ]

        result = await get_stock_quotes(symbols="AAPL,MSFT", ctx=ctx)
        assert len(result.quotes) == 2


class TestGetBars:
    async def test_returns_bars(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_bars.return_value = []

        result = await get_stock_bars(symbol="AAPL", ctx=ctx)
        assert result.bars == []
        assert result.forming_last_bar is False

    @staticmethod
    def _bar(ts: datetime) -> Bar:
        return Bar(
            symbol="AAPL",
            timestamp=ts,
            open=Decimal("150"),
            high=Decimal("152"),
            low=Decimal("148"),
            close=Decimal("151"),
            volume=Decimal("1000"),
        )

    async def test_flags_forming_last_bar(self, tracking_store: TrackingStore) -> None:
        """A 5Min bar stamped 2 minutes ago hasn't closed — flag it."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        now = datetime.now(UTC)
        state.market_data.get_bars.return_value = [
            self._bar(now - timedelta(minutes=7)),
            self._bar(now - timedelta(minutes=2)),
        ]

        result = await get_stock_bars(symbol="AAPL", timeframe="5Min", ctx=ctx)
        assert result.forming_last_bar is True

    async def test_closed_bars_not_flagged(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        now = datetime.now(UTC)
        state.market_data.get_bars.return_value = [
            self._bar(now - timedelta(minutes=12)),
            self._bar(now - timedelta(minutes=7)),
        ]

        result = await get_stock_bars(symbol="AAPL", timeframe="5Min", ctx=ctx)
        assert result.forming_last_bar is False


# NYSE full closures and early closes (not counted as sessions) from Oct 2024 on.
_NON_SESSIONS = {
    date.fromisoformat(d)
    for d in [
        "2024-11-28",
        "2024-11-29",
        "2024-12-24",
        "2024-12-25",
        "2025-01-01",
        "2025-01-09",
        "2025-01-20",
        "2025-02-17",
        "2025-04-18",
        "2025-05-26",
        "2025-06-19",
        "2025-07-03",
        "2025-07-04",
        "2025-09-01",
        "2025-11-27",
        "2025-11-28",
        "2025-12-24",
        "2025-12-25",
        "2026-01-01",
        "2026-01-19",
        "2026-02-16",
        "2026-04-03",
        "2026-05-25",
        "2026-06-19",
        "2026-07-03",
        "2026-09-07",
    ]
}


@pytest.mark.parametrize(
    "now",
    [
        datetime(2026, 9, 8, 13, tzinfo=UTC),  # Tue pre-market, after Labor Day
        datetime(2026, 1, 5, 13, tzinfo=UTC),  # Mon pre-market, after New Year
        datetime(2025, 12, 1, 13, tzinfo=UTC),  # Mon pre-market, after Thanksgiving
    ],
)
@pytest.mark.parametrize("timeframe", ["1Min", "5Min", "15Min", "30Min", "1Hour"])
@pytest.mark.parametrize("limit", [1, 25, 100, 400, 1000])
def test_intraday_stock_window_spans_enough_sessions(
    now: datetime, timeframe: str, limit: int
) -> None:
    """Complete regular sessions strictly inside the window hold *limit* bars."""
    from printer.mcp.tools.market.data import _bars_start
    from printer.trading.market_data import BAR_MINUTES

    start = _bars_start(timeframe, limit, now=now)
    day, sessions = start.date() + timedelta(days=1), 0
    while day < now.date():
        sessions += day.weekday() < 5 and day not in _NON_SESSIONS
        day += timedelta(days=1)
    assert sessions >= math.ceil(limit / math.ceil(390 / BAR_MINUTES[timeframe]))


def test_daily_windows_are_twice_their_span() -> None:
    """A small daily limit still reaches past a long weekend."""
    from printer.mcp.tools.market.data import _bars_start

    now = datetime(2026, 9, 8, 13, tzinfo=UTC)
    assert _bars_start("1Day", 30, now=now) == now - timedelta(days=60)
    assert _bars_start("1Day", 1, now=now) == now - timedelta(days=5)


class TestGetMultiBars:
    async def test_keys_by_symbol_with_forming_and_no_bars(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        now = datetime.now(UTC)
        state.market_data.get_multi_bars.return_value = {
            "AAPL": [
                make_bar("AAPL", timestamp=now - timedelta(minutes=7)),
                make_bar("AAPL", timestamp=now),
            ],
            "MSFT": [make_bar("MSFT", timestamp=now - timedelta(minutes=12))],
        }

        result = await get_multi_stock_bars(
            symbols="aapl, MSFT,ZZZZ,AAPL", timeframe="5Min", limit=2, ctx=ctx
        )

        assert list(result.bars) == ["AAPL", "MSFT"]
        assert result.bars["AAPL"].forming_last_bar is True
        assert result.bars["MSFT"].forming_last_bar is False
        assert result.no_bars == ["ZZZZ"]
        args = state.market_data.get_multi_bars.call_args
        assert args.args[0] == ["AAPL", "MSFT", "ZZZZ"]
        assert args.kwargs["limit"] == 2
        assert args.kwargs["start"] is not None

    async def test_over_cap_refused_with_chunk_size(self, tracking_store: TrackingStore) -> None:
        from fastmcp.exceptions import ToolError

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        symbols = ",".join(f"S{i}" for i in range(9))

        with pytest.raises(ToolError, match="at most 8 symbols per call"):
            await get_multi_stock_bars(symbols=symbols, timeframe="5Min", limit=25, ctx=ctx)
        state.market_data.get_multi_bars.assert_not_called()

    def test_docstring_states_the_cap(self) -> None:
        from printer.mcp.tools.market.data import MULTI_BARS_MAX

        assert f"{MULTI_BARS_MAX} bars per call" in (get_multi_stock_bars.__doc__ or "")


class TestGetMultiTechnicals:
    async def test_computes_each_symbol_and_lists_no_bars(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_multi_bars.return_value = {
            "AAPL": [make_bar("AAPL", close=Decimal(100 + i)) for i in range(30)],
            "MSFT": [make_bar("MSFT")],
        }

        result = await get_multi_stock_technicals(symbols="aapl, MSFT,ZZZZ", limit=250, ctx=ctx)

        assert list(result.technicals) == ["AAPL", "MSFT"]
        assert result.technicals["AAPL"].price == Decimal("129")
        assert result.technicals["AAPL"].sma_20 == pytest.approx(119.5)
        assert result.technicals["MSFT"].sma_20 is None  # one bar covers no period
        assert result.no_bars == ["ZZZZ"]
        args = state.market_data.get_multi_bars.call_args
        assert args.args[0] == ["AAPL", "MSFT", "ZZZZ"]
        assert args.kwargs["timeframe"] == "1Day"
        assert args.kwargs["limit"] == 250

    async def test_dates_only_rows_whose_newest_bar_predates_the_last_session(
        self, tracking_store: TrackingStore
    ) -> None:
        """A ticker gone quiet keeps its old bars in the lookback; its row says when they end.
        A bar from the latest completed session is current however old it is."""
        today = datetime.now(UTC).date()
        last_session, earlier = today - timedelta(days=3), today - timedelta(days=60)
        live_bars = [make_bar("BNY", timestamp=et_midnight(last_session))]
        state = await _make_stock_state(tracking_store)
        state.broker.get_calendar.return_value = _calendar([earlier, last_session])
        state.market_data.get_multi_bars.return_value = {
            "BNY": live_bars,
            "BK": [make_bar("BK", timestamp=et_midnight(earlier))],
        }

        result = await get_multi_stock_technicals(symbols="BNY,BK", ctx=make_ctx(state))

        assert result.technicals["BK"].last_bar_date == earlier
        assert f'"last_bar_date":"{earlier.isoformat()}"' in to_json(result).decode()
        assert to_json(result.technicals["BNY"]) == to_json(compute_technicals(live_bars, "BNY"))

    @pytest.mark.parametrize(
        "calendar",
        [AsyncMock(side_effect=ConnectionError("trading API down")), AsyncMock(return_value=[])],
        ids=["raises", "empty"],
    )
    async def test_calendar_failure_leaves_rows_undated(
        self, tracking_store: TrackingStore, calendar: AsyncMock
    ) -> None:
        """The date is a label: without a calendar, rows go out undated instead of failing."""
        dead_bars = [make_bar("BK", timestamp=datetime(2026, 5, 20, 4, tzinfo=UTC))]
        state = await _make_stock_state(tracking_store)
        state.broker.get_calendar = calendar
        state.market_data.get_multi_bars.return_value = {"BK": dead_bars}

        with structlog.testing.capture_logs() as logs:
            result = await get_multi_stock_technicals(symbols="BK", ctx=make_ctx(state))

        assert to_json(result.technicals["BK"]) == to_json(compute_technicals(dead_bars, "BK"))
        assert [e["event"] for e in logs] == ["technicals_calendar_unavailable"]


class TestGetSnapshots:
    async def test_keys_by_symbol_and_lists_not_found(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_snapshots.return_value = [
            make_snapshot("MSFT"),
            make_snapshot("AAPL"),
        ]

        result = await get_stock_snapshots(symbols="msft,AAPL, ZZZZ,MSFT", ctx=ctx)

        assert set(result.snapshots) == {"AAPL", "MSFT"}
        assert result.snapshots["AAPL"].symbol == "AAPL"
        assert result.not_found == ["ZZZZ"]
        state.market_data.get_snapshots.assert_awaited_once_with(["MSFT", "AAPL", "ZZZZ"])

    async def test_dash_share_classes_take_the_dot_form(
        self, tracking_store: TrackingStore
    ) -> None:
        # Screeners print BRK-B; the broker fails the whole batch on the dash.
        state = await _make_stock_state(tracking_store)
        state.market_data.get_snapshots.return_value = [make_snapshot("BRK.B")]

        result = await get_stock_snapshots(symbols="brk-b,BF.B", ctx=make_ctx(state))

        state.market_data.get_snapshots.assert_awaited_once_with(["BRK.B", "BF.B"])
        assert list(result.snapshots) == ["BRK.B"]


@pytest.mark.parametrize(
    ("tool", "fetch", "cap"),
    [
        (get_multi_stock_technicals, lambda md: md.get_multi_bars, MULTI_TECHNICALS_SYMBOLS_MAX),
        (get_stock_snapshots, lambda md: md.get_snapshots, MULTI_SNAPSHOTS_SYMBOLS_MAX),
    ],
)
async def test_batch_tools_refuse_over_the_symbol_cap(
    tracking_store: TrackingStore,
    tool: Callable[..., Awaitable[object]],
    fetch: Callable[[Any], AsyncMock],
    cap: int,
) -> None:
    state = await _make_stock_state(tracking_store)
    symbols = ",".join(f"S{i}" for i in range(cap + 1))

    with pytest.raises(ToolError, match=f"send at most {cap} per call"):
        await tool(symbols=symbols, ctx=make_ctx(state))
    fetch(state.market_data).assert_not_called()
    assert f"At most {cap} tickers per" in (tool.__doc__ or "")


class TestGetMarketClock:
    async def test_returns_clock(self, tracking_store: TrackingStore) -> None:
        from datetime import UTC, datetime

        from printer.trading.models import MarketClock

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        now = datetime.now(UTC)
        state.broker.get_clock.return_value = MarketClock(
            timestamp=now,
            is_open=True,
            next_open=now,
            next_close=now,
        )

        result = await get_trading_clock(ctx=ctx)
        assert result.is_open is True

    async def test_populates_overnight_session(self, tracking_store: TrackingStore) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from printer.trading.models import MarketClock, MarketSession, TradingDay

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        # 21:00 ET on a trading night → overnight (next day trades).
        ts = datetime(2026, 6, 24, 21, tzinfo=ZoneInfo("America/New_York"))
        state.broker.get_clock.return_value = MarketClock(
            timestamp=ts, is_open=False, next_open=ts, next_close=ts
        )
        state.broker.get_calendar.return_value = [
            TradingDay(date="2026-06-24", open_time="09:30", close_time="16:00"),
            TradingDay(date="2026-06-25", open_time="09:30", close_time="16:00"),
        ]

        result = await get_trading_clock(ctx=ctx)
        assert result.is_open is False
        assert result.session is MarketSession.OVERNIGHT


# ── get_trading_calendar ──────────────────────────────────────────────────


class TestGetTradingCalendar:
    async def test_returns_calendar(self, tracking_store: TrackingStore) -> None:
        from printer.mcp.tools.market.trading import get_trading_calendar
        from printer.trading.models import TradingDay

        state = await _make_stock_state(tracking_store)
        state.broker.get_calendar.return_value = [
            TradingDay(date="2026-03-19", open_time="09:30", close_time="16:00"),
            TradingDay(date="2026-03-20", open_time="09:30", close_time="16:00"),
        ]
        ctx = make_ctx(state)

        result = await get_trading_calendar(start_date="2026-03-19", end_date="2026-03-20", ctx=ctx)
        assert len(result.trading_days) == 2
        assert result.trading_days[0].date == "2026-03-19"

    async def test_defaults_start_to_the_market_date(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At 10pm ET the UTC date is already tomorrow; the default still
        starts on today's row."""
        from printer.mcp.tools.market.trading import get_trading_calendar

        evening = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)  # Dec 11, 22:00 ET
        monkeypatch.setattr("printer.mcp.tools.market.trading.datetime", frozen_datetime(evening))
        state = await _make_stock_state(tracking_store)
        state.broker.get_calendar.return_value = []
        ctx = make_ctx(state)

        await get_trading_calendar(ctx=ctx)
        state.broker.get_calendar.assert_awaited_once_with(start="2026-12-11", end="2026-12-25")


# ── Agent Memory tools ─────────────────────────────────────────────────────


class TestSaveNote:
    async def test_save_and_retrieve(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await save_note(key="watchlist", content="AAPL, MSFT", ctx=ctx)
        assert result.status == "saved"
        assert result.key == "watchlist"

        # Verify note was persisted
        notes = await tracking_store.get_notes("test-session")
        assert len(notes) == 1
        assert notes[0].content == "AAPL, MSFT"

    async def test_no_session_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await save_note(key="k", content="v", ctx=ctx)


class TestListNotes:
    async def test_returns_keys_only(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("test-session", "key1", "value1")
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_notes(ctx=ctx)
        assert len(result.notes) == 1
        assert result.notes[0].key == "key1"
        assert not hasattr(result.notes[0], "content")

    async def test_no_session_raises_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_notes(ctx=ctx)


class TestGetNote:
    async def test_returns_full_content(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("test-session", "key1", "value1")
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_note(key="key1", ctx=ctx)
        assert result.key == "key1"
        assert result.content == "value1"

    async def test_not_found_raises_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match=r"not found.*get_notes"):
            await get_note(key="nonexistent", ctx=ctx)

    async def test_no_session_raises_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_note(key="k", ctx=ctx)


class TestDeleteNote:
    async def test_delete_existing(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("test-session", "old", "stale")
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await delete_note(key="old", ctx=ctx)
        assert result.status == "deleted"

    async def test_delete_missing(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await delete_note(key="nonexistent", ctx=ctx)
        assert result.status == "not_found"

    async def test_no_session_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await delete_note(key="k", ctx=ctx)


class TestSearchHistory:
    async def test_note_versions_end_to_end(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await save_note(key="nvda_thesis", content="NVDA dip buy under 150", ctx=ctx)
        await save_note(key="nvda_thesis", content="NVDA thesis: took profit", ctx=ctx)

        result = await search_history(query="NVDA", ctx=ctx)
        assert {m.source for m in result.matches} == {"note", "note_history"}
        note = next(m for m in result.matches if m.source == "note")
        assert note.note_key == "nvda_thesis"
        assert ">>NVDA<<" in note.snippet
        assert result.total_matches == 2
        assert result.has_more is False

    async def test_cycle_report_carries_cycle_number(self, tracking_store: TrackingStore) -> None:
        import json

        from printer.tracking.models import CycleStatus

        await tracking_store.create_session("test-session", "test", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="noop",
            model="m",
            agent_role=AgentRole.AGENT,
            session_id="test-session",
        )
        await tracking_store.complete_cycle(
            cid,
            CycleStatus.COMPLETED,
            structured_output=json.dumps(
                {"summary": "Bought TSLA calls into earnings", "next_cycle_plan": "Watch IV"}
            ),
        )
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await search_history(query="TSLA earnings", ctx=ctx)
        assert [m.source for m in result.matches] == ["cycle_report"]
        assert result.matches[0].cycle_number == 1
        assert result.matches[0].date

    async def test_broadens_to_any_term_when_strict_matches_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await save_note(key="nvda_dip", content="NVDA dip buy plan", ctx=ctx)

        strict = await search_history(query="NVDA dip", ctx=ctx)
        assert strict.match_mode == "all_terms"
        assert len(strict.matches) == 1

        broadened = await search_history(query="NVDA earnings thesis stop loss", ctx=ctx)
        assert broadened.match_mode == "any_term"
        assert [m.note_key for m in broadened.matches] == ["nvda_dip"]

        nothing = await search_history(query="zzznope", ctx=ctx)
        assert nothing.match_mode == "all_terms"
        assert nothing.matches == []

    async def test_unsearchable_query_raises(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="No searchable terms"):
            await search_history(query="$$$ ***", ctx=ctx)

    async def test_no_session_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="No session context"):
            await search_history(query="NVDA", ctx=ctx)


# ── Running Memory ─────────────────────────────────────────────────────────


class TestGetRunningMemory:
    async def test_returns_content(self, tracking_store: TrackingStore) -> None:
        from tests.helpers import seed_light_dream_entry

        await seed_light_dream_entry(
            tracking_store,
            session_id="test-session",
            content="Agent is building AAPL thesis.",
            cycle_id="c1",
            cycle_number=1,
        )
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_running_memory(ctx=ctx)
        assert result.available is True
        assert result.content == "Agent is building AAPL thesis."

    async def test_no_memory_returns_unavailable(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_running_memory(ctx=ctx)
        assert result.available is False
        assert result.content == ""

    async def test_no_session_raises_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_running_memory(ctx=ctx)

    @pytest.mark.parametrize("light_dream", [True, False])
    async def test_registered_only_with_the_light_dream_on(
        self, tracking_store: TrackingStore, light_dream: bool
    ) -> None:
        """Off, no role or cycle-start hook can read a memory the light dream left behind."""
        registry = await make_populated_registry(
            settings=make_settings(light_dream_enabled=light_dream), store=tracking_store
        )
        assert ("get_running_memory" in registry.tool_catalog) is light_dream


class TestGetCurrentTime:
    async def test_returns_utc_eastern_and_weekday(self) -> None:
        result = await get_current_time()

        # utc is ISO 8601 Zulu and round-trips through fromisoformat
        assert result.utc.endswith("Z")
        parsed = datetime.fromisoformat(result.utc.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None

        # eastern carries a DST-aware US Eastern abbreviation
        assert result.eastern.endswith(("EDT", "EST"))

        assert result.weekday in {
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        }


# ── New Market Data tools ──────────────────────────────────────────────────


class TestGetSnapshot:
    async def test_returns_snapshot(self, tracking_store: TrackingStore) -> None:
        from printer.trading.models import MarketSnapshot

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_snapshot.return_value = MarketSnapshot(
            symbol="AAPL",
            latest_trade_price=Decimal("150.25"),
        )

        result = await get_stock_snapshot(symbol="aapl", ctx=ctx)
        assert result.symbol == "AAPL"
        assert result.latest_trade_price == Decimal("150.25")
        state.market_data.get_snapshot.assert_called_once_with("AAPL")


class TestGetNews:
    async def test_returns_news(self, tracking_store: TrackingStore) -> None:
        from datetime import UTC, datetime

        from printer.trading.models import NewsArticle

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        now = datetime.now(UTC)
        state.market_data.get_news.return_value = [
            NewsArticle(
                id=1,
                headline="AAPL beats earnings",
                source="Benzinga",
                summary="Apple reported strong Q4.",
                created_at=now,
                updated_at=now,
                symbols=["AAPL"],
            ),
        ]

        result = await get_stock_news(symbols="AAPL", ctx=ctx)
        assert len(result.articles) == 1
        assert result.articles[0].headline == "AAPL beats earnings"
        state.market_data.get_news.assert_called_once_with(
            symbols=["AAPL"], limit=10, include_content=False, start=None, end=None
        )

    async def test_empty_symbols_passes_none(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_news.return_value = []

        await get_stock_news(symbols="", ctx=ctx)
        state.market_data.get_news.assert_called_once_with(
            symbols=None, limit=10, include_content=False, start=None, end=None
        )

    async def test_occ_symbol_rejected(self, tracking_store: TrackingStore) -> None:
        """Plural-symbol tools apply the same OCC routing guard as singles."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="OCC option symbol"):
            await get_stock_news(symbols="AAPL,SPY250127C00608000", ctx=ctx)
        with pytest.raises(ToolError, match="OCC option symbol"):
            await get_stock_quotes(symbols="AAPL,SPY250127C00608000", ctx=ctx)
        state.market_data.get_news.assert_not_called()

    async def test_limit_capped_at_50(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_news.return_value = []

        await get_stock_news(symbols="", limit=100, ctx=ctx)
        state.market_data.get_news.assert_called_once_with(
            symbols=None, limit=50, include_content=False, start=None, end=None
        )

    async def test_date_params_parsed(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_news.return_value = []

        await get_stock_news(
            symbols="AAPL", start="2026-03-01T00:00:00", end="2026-03-15T23:59:59", ctx=ctx
        )
        call_kwargs = state.market_data.get_news.call_args.kwargs
        # Naive inputs are normalized to UTC before hitting the data client.
        assert call_kwargs["start"] == datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC)
        assert call_kwargs["end"] == datetime(2026, 3, 15, 23, 59, 59, tzinfo=UTC)

    async def test_invalid_date_raises_tool_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid date format"):
            await get_stock_news(symbols="", start="not-a-date", ctx=ctx)

    @staticmethod
    def _article(idx: int, content: str | None) -> NewsArticle:
        now = datetime.now(UTC)
        return NewsArticle(
            id=idx,
            headline=f"headline {idx}",
            source="Benzinga",
            summary="summary",
            created_at=now,
            updated_at=now,
            symbols=["AAPL"],
            content=content,
        )

    async def test_content_converted_to_markdown(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_news.return_value = [
            self._article(1, '<p>Big <strong>news</strong> <a href="https://x.com/a">here</a></p>')
        ]

        result = await get_stock_news(symbols="AAPL", include_content=True, ctx=ctx)
        content = result.articles[0].content
        assert content is not None
        assert "<p>" not in content and "<strong>" not in content
        assert "**news**" in content
        assert "[here](https://x.com/a)" in content

    async def test_content_bounded_across_many_articles(
        self, tracking_store: TrackingStore
    ) -> None:
        from printer.mcp.tools.market.data import _NEWS_CONTENT_BUDGET_CHARS

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        # 50 oversized articles — the abuse case that previously blew context.
        state.market_data.get_news.return_value = [
            self._article(i, f"<p>{'word ' * 4000}</p>") for i in range(50)
        ]

        result = await get_stock_news(symbols="AAPL", limit=50, include_content=True, ctx=ctx)
        total = sum(len(a.content or "") for a in result.articles)
        # Each article shares the budget; total stays comfortably bounded.
        assert total <= _NEWS_CONTENT_BUDGET_CHARS + 50 * 100
        assert any((a.content or "").endswith("for full text]") for a in result.articles)

    async def test_single_article_keeps_full_content(self, tracking_store: TrackingStore) -> None:
        # The recovery path: a narrow query (one match) gets the whole budget,
        # so a normal-length article comes back untruncated.
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        body = "word " * 500
        state.market_data.get_news.return_value = [self._article(1, f"<p>{body}</p>")]

        result = await get_stock_news(symbols="AAPL", limit=1, include_content=True, ctx=ctx)
        content = result.articles[0].content
        assert content is not None
        assert not content.endswith("for full text]")
        assert "word" in content

    async def test_no_content_left_as_none(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_news.return_value = [self._article(1, None)]

        result = await get_stock_news(symbols="AAPL", include_content=True, ctx=ctx)
        assert result.articles[0].content is None

    async def test_budget_divides_by_content_count_not_article_count(
        self, tracking_store: TrackingStore
    ) -> None:
        # The budget is split across articles that HAVE content, not the total
        # count — one sizeable article among many empty ones still gets the whole
        # budget and comes back untruncated.
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        articles = [self._article(0, f"<p>{'word ' * 4000}</p>")] + [
            self._article(i, None) for i in range(1, 10)
        ]
        state.market_data.get_news.return_value = articles

        result = await get_stock_news(symbols="AAPL", limit=10, include_content=True, ctx=ctx)
        content = result.articles[0].content
        assert content is not None
        assert not content.endswith("for full text]")  # full budget → not truncated
        assert all(a.content is None for a in result.articles[1:])

    async def test_body_mode_returns_the_headline_items_plus_bodies(
        self, tracking_store: TrackingStore
    ) -> None:
        """Headline-only flashes (EPS, guidance) come back in body mode too, content empty."""
        from printer.brokers.alpaca.market_data import MarketDataClient

        stamp = "2026-10-27T11:01:00Z"
        rows = [
            {"id": 1, "headline": "Corning Reports Q3", "content": "<p>Sales <b>beat</b></p>"},
            {"id": 2, "headline": "Corning Q3 Adj. EPS $0.91 Beats", "content": ""},
        ]

        async def alpaca_news(*args: object, **_: object) -> list[dict[str, object]]:
            params = args[2]
            assert isinstance(params, dict)
            served = [
                {**r, "source": "benzinga", "summary": "", "created_at": stamp, "updated_at": stamp}
                for r in rows
                if r["content"] or params["exclude_contentless"] == "false"
            ]
            if params["include_content"] == "false":
                served = [{**r, "content": ""} for r in served]
            return served

        state = await _make_stock_state(tracking_store)
        with patch("printer.brokers.alpaca.data_common.httpx.AsyncClient"):
            state.market_data = MarketDataClient(make_settings())
        ctx = make_ctx(state)
        with patch("printer.brokers.alpaca.data_common.fetch_all_pages", side_effect=alpaca_news):
            headline = await get_stock_news(symbols="GLW", ctx=ctx)
            body = await get_stock_news(symbols="GLW", include_content=True, ctx=ctx)

        assert [a.id for a in body.articles] == [a.id for a in headline.articles] == [1, 2]
        assert body.articles[0].content == "Sales **beat**"
        assert body.articles[1].content == ""


class TestGetMovers:
    async def test_returns_movers(self, tracking_store: TrackingStore) -> None:
        from printer.trading.models import ActiveStock, MarketMover

        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_market_movers.return_value = {
            "gainers": [
                MarketMover(
                    symbol="NVDA",
                    percent_change=Decimal("5.2"),
                    change=Decimal("10"),
                    price=Decimal("200"),
                )
            ],
            "losers": [
                MarketMover(
                    symbol="INTC",
                    percent_change=Decimal("-3.1"),
                    change=Decimal("-1.5"),
                    price=Decimal("30"),
                )
            ],
        }
        state.market_data.get_most_actives.return_value = [
            ActiveStock(symbol="TSLA", volume=Decimal("50000000"), trade_count=Decimal("100000")),
        ]

        result = await get_stock_movers(top=5, ctx=ctx)
        assert len(result.gainers) == 1
        assert result.gainers[0].symbol == "NVDA"
        assert len(result.losers) == 1
        assert len(result.most_active) == 1


# ── New Analysis tools ─────────────────────────────────────────────────────


class TestGetSessionMetrics:
    async def test_with_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.record_session_order(
            order_id="ord-buy-1",
            client_order_id="ptr-sess1-buy1",
            session_id="sess1",
            strategy_name="test",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=c,
        )
        await tracking_store.virtual_book.record_fill("ord-buy-1", Decimal("10"), Decimal("150"))
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_session_metrics(ctx=ctx)
        assert result.order_count == 1

    async def test_round_trip_metrics(self, tracking_store: TrackingStore) -> None:
        """Round-trip order metrics (win rate, profit factor, expectancy) should be populated."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        # Buy then sell — a complete round trip with profit
        await tracking_store.record_session_order(
            order_id="ord-buy-rt",
            client_order_id="ptr-sess1-buyrt",
            session_id="sess1",
            strategy_name="test",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=c,
        )
        await tracking_store.virtual_book.record_fill("ord-buy-rt", Decimal("10"), Decimal("150"))
        await tracking_store.record_session_order(
            order_id="ord-sell-rt",
            client_order_id="ptr-sess1-sellrt",
            session_id="sess1",
            strategy_name="test",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=c,
        )
        await tracking_store.virtual_book.record_fill("ord-sell-rt", Decimal("10"), Decimal("160"))
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_session_metrics(ctx=ctx)
        assert result.order_count == 2
        assert result.win_rate_pct == Decimal("100.00")
        assert result.expectancy is not None
        assert float(result.expectancy) > 0

    async def test_returns_are_percents(self, tracking_store: TrackingStore) -> None:
        """+$500 on $10k is 5.00 (percent, 2 dp); the benchmark's +1% is 1.00."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        for minute, equity, pnl, spy in ((0, "10000", "0", "100"), (5, "10500", "500", "101")):
            with store_clock(datetime(2026, 10, 1, 14, minute, tzinfo=UTC)):
                await tracking_store.log_portfolio_snapshot(
                    None,
                    Decimal(equity),
                    Decimal(equity),
                    Decimal(pnl),
                    session_id="sess1",
                    benchmark_symbol="SPY",
                    benchmark_price=Decimal(spy),
                )
        state = await _make_stock_state(tracking_store, session_id="sess1")

        result = await get_session_metrics(ctx=make_ctx(state))
        assert result.return_pct == Decimal("5.00")
        assert result.benchmark_return_pct == Decimal("1.00")
        assert result.alpha_pct == Decimal("4.00")

    async def test_no_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No data"):
            await get_session_metrics(ctx=ctx)

    async def test_no_session(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session"):
            await get_session_metrics(ctx=ctx)


class TestGetPortfolioHistory:
    async def test_with_snapshots(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=c,
            equity=Decimal("100000"),
            buying_power=Decimal("50000"),
            total_pnl=Decimal("200"),
            session_id="sess1",
        )
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_portfolio_history(ctx=ctx)
        assert len(result.snapshots) == 1
        assert result.snapshots[0].equity == Decimal("100000")
        assert (result.offset, result.has_more) == (0, False)

    async def test_pages_stay_within_budget_and_reach_every_snapshot(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        start = datetime(2026, 12, 1, tzinfo=UTC)
        for i in range(600):
            await seed_snapshot_at(tracking_store, "sess1", start + timedelta(minutes=i), ZERO)
        ctx = make_ctx(await _make_stock_state(tracking_store, session_id="sess1"))

        seen: list[datetime] = []
        has_more = True
        while has_more:
            page = await get_portfolio_history(limit=2000, offset=len(seen), ctx=ctx)
            assert page.offset == len(seen)
            assert sum(len(s.model_dump_json()) for s in page.snapshots) <= PAGE_BUDGET_CHARS
            seen += [s.timestamp for s in page.snapshots]
            has_more = page.has_more

        assert seen == [start + timedelta(minutes=i) for i in reversed(range(600))]

    async def test_no_session(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_portfolio_history(ctx=ctx)


# ── Unrestricted mode ──────────────────────────────────────────────────────


class TestRiskAlwaysEnforced:
    async def test_blocked_symbol_always_rejected(self, tracking_store: TrackingStore) -> None:
        """Risk checks always reject — unrestricted mode only controls tool access, not risk."""
        limits = RiskLimits(blocked_symbols=["AAPL"])
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)
        state.broker.submit_order.assert_not_called()

    async def test_risk_rejection_logged_to_audit(self, tracking_store: TrackingStore) -> None:
        """Risk rejections are logged to the audit trail."""
        limits = RiskLimits(blocked_symbols=["AAPL"])
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        with pytest.raises(ToolError):
            await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx)

        calls = await tracking_store.get_tool_calls(cycle_id)
        risk_calls = [c for c in calls if c.tool_name == "place_order:risk_rejected"]
        assert len(risk_calls) == 1


class TestCoverAfterShortingTurnedOff:
    """The session went short while allow_short was on; it is off now and the
    loss breaker has tripped. Buying back the short is still an exit."""

    @staticmethod
    async def _short_and_tripped(store: TrackingStore) -> StockServerState:
        state = await _make_stock_state(store, risk_limits=RiskLimits(max_loss=Decimal("100")))
        _accept_unfilled(state)
        await seed_position(store, "test-session", "MSFT", "0", "100", "-500")
        await seed_position(store, "test-session", "AAPL", "-10", "150", "0")
        return state

    async def _buy(self, state: StockServerState, qty: float) -> Order:
        return await place_stock_order(
            symbol="AAPL",
            qty=qty,
            side="buy",
            order_type="limit",
            limit_price=150.0,
            ctx=make_ctx(state),
        )

    async def test_partial_cover_passes(self, tracking_store: TrackingStore) -> None:
        state = await self._short_and_tripped(tracking_store)
        await self._buy(state, 4)
        await self._buy(state, 6)
        assert state.broker.submit_order.await_count == 2

    async def test_cover_beyond_the_short_is_refused(self, tracking_store: TrackingStore) -> None:
        state = await self._short_and_tripped(tracking_store)
        with pytest.raises(ToolError, match="max_loss"):
            await self._buy(state, 15)

    async def test_working_cover_uses_up_the_short(self, tracking_store: TrackingStore) -> None:
        state = await self._short_and_tripped(tracking_store)
        await self._buy(state, 10)
        with pytest.raises(ToolError, match="max_loss"):
            await self._buy(state, 5)

    async def test_an_oto_cover_is_judged_as_an_entry(self, tracking_store: TrackingStore) -> None:
        """Its sell stop would put the short back on, so the breaker refuses it."""
        state = await self._short_and_tripped(tracking_store)
        with pytest.raises(ToolError, match="max_loss"):
            await place_stock_order(
                symbol="AAPL",
                qty=10,
                side="buy",
                order_type="limit",
                limit_price=150.0,
                order_class="oto",
                stop_loss_stop_price=140.0,
                ctx=make_ctx(state),
            )

    async def test_an_oco_cover_is_still_an_exit(self, tracking_store: TrackingStore) -> None:
        """Both an OCO's legs are buys, so it can only close the short."""
        state = await self._short_and_tripped(tracking_store)
        await place_stock_order(
            symbol="AAPL",
            qty=10,
            side="buy",
            order_type="limit",
            limit_price=140.0,
            order_class="oco",
            stop_loss_stop_price=160.0,
            ctx=make_ctx(state),
        )


class TestBracketAgainstAHeldLong:
    """The long-side mirror: a sell bracket against a held long closes it, and its
    take-profit buy would open a long again once the parent fills. It is judged as an
    entry; a plain sell, or an OCO for the exits, stays an exit."""

    @staticmethod
    async def _long_and_tripped(store: TrackingStore, *, allow_short: bool) -> StockServerState:
        state = await _make_stock_state(
            store, risk_limits=RiskLimits(max_loss=Decimal("100"), allow_short=allow_short)
        )
        _accept_unfilled(state)
        await seed_position(store, "test-session", "ZZZZ", "0", "100", "-500")
        await seed_position(store, "test-session", "AAPL", "10", "150", "0")
        return state

    @staticmethod
    async def _sell(state: StockServerState, order_class: str = "simple", **exits: float) -> Order:
        return await place_stock_order(
            symbol="AAPL",
            qty=10,
            side="sell",
            order_type="limit",
            limit_price=150.0,
            order_class=order_class,
            ctx=make_ctx(state),
            **exits,  # type: ignore[arg-type]
        )

    @pytest.mark.parametrize("allow_short", [False, True])
    async def test_a_sell_bracket_is_refused_and_told_what_works(
        self, tracking_store: TrackingStore, allow_short: bool
    ) -> None:
        state = await self._long_and_tripped(tracking_store, allow_short=allow_short)
        with pytest.raises(ToolError) as refused:
            await self._sell(
                state, "bracket", take_profit_limit_price=140.0, stop_loss_stop_price=160.0
            )
        assert str(refused.value) == (
            "Risk check failed: Session realized loss $500.00 has reached max_loss $100.00 — "
            "new entries blocked (a bracket or OTO counts as a new entry: to reduce this "
            "position, place a plain sell, or an OCO to set its exits)"
        )

    async def test_a_buy_bracket_cover_is_told_what_works(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await TestCoverAfterShortingTurnedOff._short_and_tripped(tracking_store)
        with pytest.raises(ToolError, match=r"place a plain buy to cover, or an OCO"):
            await place_stock_order(
                symbol="AAPL",
                qty=10,
                side="buy",
                order_type="limit",
                limit_price=150.0,
                order_class="bracket",
                take_profit_limit_price=160.0,
                stop_loss_stop_price=140.0,
                ctx=make_ctx(state),
            )

    async def test_a_bracket_opening_a_position_gets_no_note(
        self, tracking_store: TrackingStore
    ) -> None:
        """Nothing held to reduce, so the refusal is the plain entry one."""
        state = await self._long_and_tripped(tracking_store, allow_short=False)
        with pytest.raises(ToolError) as refused:
            await place_stock_order(
                symbol="MSFT",
                qty=10,
                side="buy",
                order_type="limit",
                limit_price=300.0,
                order_class="bracket",
                take_profit_limit_price=320.0,
                stop_loss_stop_price=280.0,
                ctx=make_ctx(state),
            )
        assert str(refused.value) == (
            "Risk check failed: Session realized loss $500.00 has reached max_loss $100.00 — "
            "new entries blocked"
        )

    async def test_a_sell_bracket_from_flat_is_told_shorting_is_off(
        self, tracking_store: TrackingStore
    ) -> None:
        """Nothing held to reduce, so the reason is the one a plain sell gets."""
        state = await self._long_and_tripped(tracking_store, allow_short=False)
        with pytest.raises(ToolError) as refused:
            await place_stock_order(
                symbol="MSFT",
                qty=10,
                side="sell",
                order_type="limit",
                limit_price=300.0,
                order_class="bracket",
                take_profit_limit_price=280.0,
                stop_loss_stop_price=320.0,
                ctx=make_ctx(state),
            )
        assert str(refused.value) == (
            "Risk check failed: Cannot sell 10 MSFT — 0 available (no position held) — "
            "short selling is not enabled for this strategy"
        )

    async def test_a_sell_bracket_beyond_the_long_is_told_what_is_available(
        self, tracking_store: TrackingStore
    ) -> None:
        """Selling more than is held is refused whatever else passes, so that reason
        comes first, as it does for a plain sell."""
        state = await self._long_and_tripped(tracking_store, allow_short=False)
        with pytest.raises(ToolError) as refused:
            await place_stock_order(
                symbol="AAPL",
                qty=11,
                side="sell",
                order_type="limit",
                limit_price=150.0,
                order_class="bracket",
                take_profit_limit_price=140.0,
                stop_loss_stop_price=160.0,
                ctx=make_ctx(state),
            )
        assert str(refused.value) == ("Risk check failed: Cannot sell 11 AAPL — only 10 available")

    async def test_a_plain_sell_and_an_oco_still_exit(self, tracking_store: TrackingStore) -> None:
        state = await self._long_and_tripped(tracking_store, allow_short=False)
        await self._sell(state, "oco", stop_loss_stop_price=140.0)
        state.broker.cancel_order.return_value = None
        oco = await tracking_store.get_session_orders("test-session", open_only=True)
        for row in oco:
            await state.virtual_book.record_order_status(row.order_id, "canceled")
        await self._sell(state)
        assert state.broker.submit_order.await_count == 2


# A buy bracket of 10 against a held short of 10: its parent covers the short, and once
# it fills its sell exits would put the short back on, unchecked. allow_short, the limit
# in force, whether max_loss is tripped, and the refusal expected (None: accepted).
_BRACKET_COVER_MATRIX = {
    "off_max_loss": (False, {"max_loss": Decimal("100")}, True, "max_loss"),
    "off_exposure_full": (False, {"max_exposure": Decimal("1")}, False, "max_exposure"),
    "off_allowlist": (False, {"allowed_symbols": ["MSFT"]}, False, "not in allowed list"),
    "off_blocklist": (False, {"blocked_symbols": ["AAPL"]}, False, "is blocked"),
    # No limit refuses an entry here; a bracket's exits aren't checked against allow_short.
    "off_no_limits": (False, {}, False, None),
    "on_max_loss": (True, {"max_loss": Decimal("100")}, True, "max_loss"),
    "on_exposure_full": (True, {"max_exposure": Decimal("1")}, False, "max_exposure"),
}


@pytest.mark.parametrize("case", _BRACKET_COVER_MATRIX)
async def test_bracket_cover_matrix(tracking_store: TrackingStore, case: str) -> None:
    allow_short, limits, trip, refusal = _BRACKET_COVER_MATRIX[case]
    state = await _make_stock_state(
        tracking_store,
        risk_limits=RiskLimits(allow_short=allow_short, **limits),  # type: ignore[arg-type]
    )
    _accept_unfilled(state)
    if trip:
        await seed_position(tracking_store, "test-session", "ZZZZ", "0", "100", "-500")
    await seed_position(tracking_store, "test-session", "AAPL", "-10", "150", "0")

    async def bracket() -> Order:
        return await place_stock_order(
            symbol="AAPL",
            qty=10,
            side="buy",
            order_type="limit",
            limit_price=150.0,
            order_class="bracket",
            take_profit_limit_price=160.0,
            stop_loss_stop_price=140.0,
            ctx=make_ctx(state),
        )

    if refusal is not None:
        with pytest.raises(ToolError, match=refusal):
            await bracket()
        return
    placed = await bracket()
    await state.virtual_book.record_fill_and_status(
        placed.id, Decimal("10"), Decimal("150"), "filled"
    )
    take_profit = next(
        o
        for o in await tracking_store.get_session_orders("test-session")
        if o.parent_order_id == placed.id and o.order_type == "limit"
    )
    await state.virtual_book.record_fill_and_status(
        take_profit.order_id, Decimal("10"), Decimal("160"), "filled"
    )
    position = await state.virtual_book.get_position("test-session", "AAPL")
    assert position is not None and position.qty == Decimal("-10")


# ── Concurrent operations ────────────────────────────────────────────────────


class TestConcurrentOperations:
    async def test_concurrent_place_orders_both_succeed(
        self, tracking_store: TrackingStore
    ) -> None:
        """Two simultaneous orders for different symbols should both succeed."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        # Each order must return a unique order ID to avoid UNIQUE constraint conflicts
        order1 = _sample_order()
        order2 = Order(
            id="ord-456",
            symbol="MSFT",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            filled_avg_price=None,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            client_order_id="ptr-test-def456",
        )
        state.broker.submit_order.side_effect = [order1, order2]

        results = await asyncio.gather(
            place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx),
            place_stock_order(symbol="MSFT", qty=5.0, side="buy", ctx=ctx),
        )

        for r in results:
            assert isinstance(r, Order)
        assert state.broker.submit_order.call_count == 2

    async def test_concurrent_place_order_and_get_orders(
        self, tracking_store: TrackingStore
    ) -> None:
        """A place_stock_order and get_orders running concurrently should not interfere."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.return_value = _sample_order()

        results = await asyncio.gather(
            place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=ctx),
            get_orders(ctx=ctx),
        )

        assert isinstance(results[0], Order)
        assert isinstance(results[1].orders, list)


# ── Fee Estimation ─────────────────────────────────────────────────────────


class TestAlpacaBrokerEstimateFee:
    """Fee estimation via AlpacaBroker — exercises the adapter directly."""

    @pytest.fixture
    def broker(self) -> AlpacaBroker:
        return AlpacaBroker(make_settings())

    def test_crypto_buy_fee_zero_in_usd(self, broker: AlpacaBroker) -> None:
        """Alpaca charges crypto BUY fees in the base asset — USD fee is ZERO.

        The base-asset fee is reported separately via ``estimate_fee_in_base``
        and applied to position qty, not cash.
        """
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("100.00"),
            side=OrderSide.BUY,
            market=MarketType.CRYPTO,
        )
        assert fee == Decimal("0")

    def test_crypto_sell_fee(self, broker: AlpacaBroker) -> None:
        """0.25% of notional on crypto sells (charged in USD)."""
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("100.00"),
            side=OrderSide.SELL,
            market=MarketType.CRYPTO,
        )
        assert fee == Decimal("25.00")

    def test_equity_sell_fee(self, broker: AlpacaBroker) -> None:
        """FINRA TAF + SEC fees on equity sells (100 shares @ $150)."""
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("150.00"),
            side=OrderSide.SELL,
            market=MarketType.STOCKS,
        )
        # TAF = 100 * 0.000195 = 0.02, SEC = 15000 * 0.0000206 = 0.31
        assert fee == Decimal("0.33")

    def test_equity_buy_no_fee(self, broker: AlpacaBroker) -> None:
        """FINRA TAF / SEC §31 only apply to sells."""
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("150.00"),
            side=OrderSide.BUY,
            market=MarketType.STOCKS,
        )
        assert fee == Decimal("0")

    def test_no_fill_price(self, broker: AlpacaBroker) -> None:
        """No fee when fill price is None (unfilled order)."""
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=None,
            side=OrderSide.BUY,
            market=MarketType.CRYPTO,
        )
        assert fee == Decimal("0")

    def test_equity_sell_all_fees(self, broker: AlpacaBroker) -> None:
        """FINRA TAF + SEC fee both apply on equity sells (100 shares @ $500)."""
        fee = broker.estimate_fee(
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("500.00"),
            side=OrderSide.SELL,
            market=MarketType.STOCKS,
        )
        # TAF = 100 * 0.000195 = 0.02, SEC = 50000 * 0.0000206 = 1.03
        assert fee == Decimal("1.05")

    def test_prediction_market_raises(self, broker: AlpacaBroker) -> None:
        """AlpacaBroker cannot estimate fees for prediction markets (not its market)."""
        with pytest.raises(ValueError, match="Cannot estimate Alpaca fee for market: prediction"):
            broker.estimate_fee(
                filled_qty=Decimal("100"),
                filled_avg_price=Decimal("100.00"),
                side=OrderSide.BUY,
                market=MarketType.PREDICTION,
            )


# ── Bracket order helpers ──────────────────────────────────────────────


def _sample_leg_order(
    *,
    order_id: str = "leg-1",
    side: OrderSide = OrderSide.SELL,
    order_type: OrderType = OrderType.LIMIT,
    limit_price: Decimal | None = Decimal("170"),
    stop_price: Decimal | None = None,
    status: OrderStatus = OrderStatus.HELD,
) -> Order:
    return Order(
        id=order_id,
        symbol="AAPL",
        qty=Decimal("10"),
        filled_qty=Decimal("0"),
        side=side,
        order_type=order_type,
        time_in_force=TimeInForce.GTC,
        status=status,
        limit_price=limit_price,
        stop_price=stop_price,
        client_order_id=f"leg-{id}",
        order_class=OrderClass.SIMPLE,
    )


def _sample_bracket_order(
    *,
    status: OrderStatus = OrderStatus.NEW,
    filled_qty: Decimal = Decimal("0"),
    filled_avg_price: Decimal | None = None,
) -> Order:
    tp_leg = _sample_leg_order(
        order_id="leg-tp-1",
        order_type=OrderType.LIMIT,
        limit_price=Decimal("170"),
    )
    sl_leg = _sample_leg_order(
        order_id="leg-sl-1",
        order_type=OrderType.STOP,
        limit_price=None,
        stop_price=Decimal("140"),
    )
    return Order(
        id="ord-bracket-1",
        symbol="AAPL",
        qty=Decimal("10"),
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        time_in_force=TimeInForce.DAY,
        status=status,
        limit_price=Decimal("150"),
        client_order_id="ptr-test-bracket",
        order_class=OrderClass.BRACKET,
        legs=[tp_leg, sl_leg],
    )


# ── Bracket place_stock_order ─────────────────────────────────────────


class TestPlaceOrderBracket:
    async def test_bracket_order_records_parent_and_legs(
        self, tracking_store: TrackingStore
    ) -> None:
        """Bracket order should record parent + legs in vbook."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        state.broker.submit_order.return_value = _sample_bracket_order()

        result = await place_stock_order(
            symbol="AAPL",
            qty=10.0,
            side="buy",
            order_type="limit",
            limit_price=150.0,
            order_class="bracket",
            take_profit_limit_price=170.0,
            stop_loss_stop_price=140.0,
            ctx=ctx,
        )

        assert result.order_class == OrderClass.BRACKET
        assert len(result.legs) == 2

        # Verify parent order recorded in vbook
        parent = await tracking_store.get_session_order("ord-bracket-1")
        assert parent is not None
        assert parent.order_class == "bracket"

        # Verify legs recorded in vbook with parent_order_id
        leg_tp = await tracking_store.get_session_order("leg-tp-1")
        assert leg_tp is not None
        assert leg_tp.parent_order_id == "ord-bracket-1"

        leg_sl = await tracking_store.get_session_order("leg-sl-1")
        assert leg_sl is not None
        assert leg_sl.parent_order_id == "ord-bracket-1"

    async def test_bracket_legs_are_recorded_under_the_order_lock(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A short bracket reserves through its cover legs, so the next order's
        check must not run before they are recorded."""
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        _accept_unfilled(state)
        vbook = state.virtual_book
        record_legs = vbook.record_leg_orders
        held: list[bool] = []

        async def record_under_lock(**kwargs: Any) -> None:
            held.append(vbook.session_order_lock("test-session").locked())
            await record_legs(**kwargs)

        monkeypatch.setattr(vbook, "record_leg_orders", record_under_lock)

        await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="sell",
            order_type="limit",
            limit_price=100.0,
            order_class="bracket",
            take_profit_limit_price=90.0,
            stop_loss_stop_price=110.0,
            ctx=make_ctx(state),
        )
        assert held == [True]

    async def test_bracket_risk_checks_on_parent_only(self, tracking_store: TrackingStore) -> None:
        """Risk checks should only run on the parent entry order."""
        limits = RiskLimits(blocked_symbols=["AAPL"])
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                order_type="limit",
                limit_price=150.0,
                order_class="bracket",
                take_profit_limit_price=170.0,
                stop_loss_stop_price=140.0,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_bracket_invalid_missing_legs(self, tracking_store: TrackingStore) -> None:
        """Bracket order without both legs should fail validation."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid order"):
            await place_stock_order(
                symbol="AAPL",
                qty=10.0,
                side="buy",
                order_type="limit",
                limit_price=150.0,
                order_class="bracket",
                take_profit_limit_price=170.0,
                # Missing stop_loss_stop_price
                ctx=ctx,
            )


class TestUnrecordedOrderAlerts:
    """A broker-accepted order the book couldn't save reserves nothing until a
    reconcile adopts it, so it pages the operator."""

    @staticmethod
    def _failing_save(monkeypatch: pytest.MonkeyPatch, target: object, method: str) -> AsyncMock:
        failing = AsyncMock(side_effect=sqlite3.OperationalError("database is locked"))
        monkeypatch.setattr(target, method, failing)
        return failing

    @staticmethod
    def _one_alert(state: StockServerState, order_id: str) -> None:
        [alert] = state.alert_manager.send_nowait.call_args_list  # type: ignore[attr-defined]
        assert alert.args[0] is AlertEvent.ORDER_UNRECORDED
        assert alert.kwargs["severity"] == "critical"
        assert alert.kwargs["cooldown_scope"] == order_id
        assert order_id in alert.args[2]

    async def test_unrecorded_order_alerts(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = await _make_stock_state(tracking_store)
        state.alert_manager = Mock()
        _accept_unfilled(state)
        record = self._failing_save(monkeypatch, state.virtual_book, "record_order")

        order = await place_stock_order(symbol="XYZ", qty=10.0, side="buy", ctx=make_ctx(state))

        assert order.id == "ord-1"
        assert record.await_count == 2
        self._one_alert(state, "ord-1")

    async def test_unrecorded_bracket_legs_alert(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = await _make_stock_state(tracking_store)
        state.alert_manager = Mock()
        _accept_unfilled(state)
        self._failing_save(monkeypatch, state.virtual_book, "record_leg_orders")

        order = await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="buy",
            order_type="limit",
            limit_price=100.0,
            order_class="bracket",
            take_profit_limit_price=110.0,
            stop_loss_stop_price=90.0,
            ctx=make_ctx(state),
        )

        assert await tracking_store.get_session_order(order.id) is not None
        self._one_alert(state, order.id)

    async def test_unrecorded_replacement_alerts(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = await _make_stock_state(tracking_store)
        state.alert_manager = Mock()
        await tracking_store.record_session_order(
            order_id="ord-old",
            client_order_id="ptr-test-old",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="XYZ",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("100"),
        )
        state.broker.replace_order.return_value = Order(
            id="ord-new",
            symbol="XYZ",
            qty=Decimal("10"),
            filled_qty=ZERO,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("105"),
            replaces="ord-old",
        )
        self._failing_save(monkeypatch, state.virtual_book, "record_replacement")

        result = await replace_stock_order(
            order_id="ord-old", limit_price=105.0, ctx=make_ctx(state)
        )

        assert result.id == "ord-new"
        self._one_alert(state, "ord-new")

    async def test_two_unrecorded_orders_alert_twice(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each order has its own cooldown, so a second one inside the window pages too."""
        state = await _make_stock_state(tracking_store)
        alerts = AlertManager("https://hooks.slack.com/services/T/B/X")
        state.alert_manager = alerts
        _accept_unfilled(state)
        self._failing_save(monkeypatch, state.virtual_book, "record_order")
        delivered = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))

        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=delivered
        ) as post:
            for symbol in ("XYZ", "QRS"):
                await place_stock_order(symbol=symbol, qty=1.0, side="buy", ctx=make_ctx(state))
                await alerts.close()  # delivered, so the cooldown is armed before the next

        assert post.call_count == 2


# ── Replace order ─────────────────────────────────────────────────────


class TestReplaceOrder:
    async def _setup_order(
        self,
        tracking_store: TrackingStore,
        state: StockServerState,
        order_id: str = "ord-123",
        order_type: str = "limit",
        limit_price: str | None = "150.00",
        stop_price: str | None = None,
        parent_order_id: str | None = None,
        thesis: str | None = None,
        invalidation: str | None = None,
        side: str = "buy",
    ) -> None:
        """Record an order in the vbook so replace_stock_order can find it."""
        await tracking_store.record_session_order(
            order_id=order_id,
            client_order_id="ptr-test-abc123",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side=side,
            qty=Decimal("10"),
            order_type=order_type,
            limit_price=opt_decimal(limit_price),
            stop_price=opt_decimal(stop_price),
            cycle_id=state.cycle_id,
            parent_order_id=parent_order_id,
            thesis=thesis,
            invalidation=invalidation,
        )

    @staticmethod
    def _cap_account(state: StockServerState, cap: str) -> None:
        portfolio = PortfolioRiskLimits(max_symbol_exposure=Decimal(cap))
        state.settings = make_settings(portfolio_risk=portfolio)
        state.risk.portfolio = portfolio

    @staticmethod
    def _replacement(limit_price: str, qty: str = "10") -> Order:
        return Order(
            id="ord-456",
            symbol="AAPL",
            qty=Decimal(qty),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal(limit_price),
            replaces="ord-123",
        )

    async def test_replace_success(self, tracking_store: TrackingStore) -> None:
        """Replace should call broker and record replacement in vbook."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_order(tracking_store, state)

        new_order = Order(
            id="ord-456",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("155"),
            replaces="ord-123",
        )
        state.broker.replace_order.return_value = new_order

        result = await replace_stock_order(
            order_id="ord-123",
            limit_price=155.0,
            ctx=ctx,
        )

        assert result.id == "ord-456"
        assert result.replaces == "ord-123"

        # Old order should be marked replaced
        old = await tracking_store.get_session_order("ord-123")
        assert old is not None
        assert old.status == "replaced"

        # New order should be recorded
        new = await tracking_store.get_session_order("ord-456")
        assert new is not None
        assert new.symbol == "AAPL"

    async def test_replace_of_filled_order_names_the_status(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled order has nothing to replace — not a risk rejection that
        counts its filled shares twice."""
        state = await _make_stock_state(tracking_store)
        await self._setup_order(tracking_store, state)
        await state.virtual_book.record_fill("ord-123", Decimal("10"), Decimal("150"))
        await state.virtual_book.record_order_status("ord-123", "filled")

        with pytest.raises(ToolError, match="Order ord-123 is already filled"):
            await replace_stock_order(order_id="ord-123", limit_price=145.0, ctx=make_ctx(state))

        state.broker.replace_order.assert_not_called()

    async def test_replace_by_unique_prefix_sends_the_full_id(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        full_id = "5eed0003-c7e9-4a1b-9c2d-000000000001"
        await self._setup_order(tracking_store, state, order_id=full_id)
        state.broker.replace_order.return_value = Order(
            id="ord-456",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("155"),
            replaces=full_id,
        )

        await replace_stock_order(order_id="5eed0003", limit_price=155.0, ctx=make_ctx(state))

        assert state.broker.replace_order.call_args.args[0] == full_id
        old = await tracking_store.get_session_order(full_id)
        assert old is not None
        assert old.status == "replaced"

    async def test_replace_by_ambiguous_prefix_replaces_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        for n in (1, 2):
            await self._setup_order(
                tracking_store, state, order_id=f"5eed0001-0ad8-4000-8000-00000000000{n}"
            )

        with pytest.raises(ToolError, match="matches several of your orders"):
            await replace_stock_order(order_id="5eed0001", limit_price=155.0, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_called()

    async def test_replace_inherits_thesis(self, tracking_store: TrackingStore) -> None:
        """A replacement is the same intent at a new price — thesis carries."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await self._setup_order(
            tracking_store, state, thesis="Breakout hold", invalidation="Loses VWAP"
        )
        state.broker.replace_order.return_value = Order(
            id="ord-456",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("155"),
            replaces="ord-123",
        )

        await replace_stock_order(order_id="ord-123", limit_price=155.0, ctx=ctx)

        new = await tracking_store.get_session_order("ord-456")
        assert new is not None
        assert new.thesis == "Breakout hold"
        assert new.invalidation == "Loses VWAP"

    async def test_replace_raise_qty_past_account_cap_rejected(
        self, tracking_store: TrackingStore
    ) -> None:
        """Raising qty on a replace is new exposure — the account concentration
        cap checks the increment (the original qty was capped at placement)."""
        state = await _make_stock_state(tracking_store)
        self._cap_account(state, "2000")
        ctx = make_ctx(state)
        # The original resting order commits 10 x $150 = $1500 of pending buys;
        # raising to 15 adds 5 x $150 = $750 → $2250 > $2000 cap.
        await self._setup_order(tracking_store, state)

        with pytest.raises(ToolError, match="Account-wide safety limit"):
            await replace_stock_order(order_id="ord-123", qty=15, ctx=ctx)
        state.broker.replace_order.assert_not_called()

    async def test_replace_reprice_up_past_account_cap_rejected(
        self, tracking_store: TrackingStore
    ) -> None:
        """A higher limit reserves more for the same qty — new exposure."""
        state = await _make_stock_state(tracking_store)
        # The resting order reserves 10 x $150 = $1500; at $170 it reserves $1700.
        self._cap_account(state, "1600")
        await self._setup_order(tracking_store, state)

        with pytest.raises(ToolError) as exc:
            await replace_stock_order(order_id="ord-123", limit_price=170.0, ctx=make_ctx(state))
        assert (
            "Account-wide safety limit: besides the $1500.00 this order reserves, the account "
            "has $0.00 of AAPL held or on order across all strategies (limit $1600.00). This "
            "change adds $200.00; $100.00 of room is left under the limit. Closing positions "
            "is allowed."
        ) in str(exc.value)
        state.broker.replace_order.assert_not_called()

    async def test_replace_reprice_up_within_account_cap_passes(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        self._cap_account(state, "1600")
        await self._setup_order(tracking_store, state)
        state.broker.replace_order.return_value = self._replacement("155")

        ctx = make_ctx(state)
        result = await replace_stock_order(order_id="ord-123", limit_price=155.0, ctx=ctx)
        assert result.id == "ord-456"

    @pytest.mark.parametrize(
        ("change", "replacement"),
        [({"limit_price": 145.0}, ("145", "10")), ({"qty": 5}, ("150", "5"))],
        ids=["reprice-down", "qty-cut"],
    )
    async def test_replace_that_commits_less_passes_over_cap(
        self,
        tracking_store: TrackingStore,
        change: dict[str, float],
        replacement: tuple[str, str],
    ) -> None:
        """Lowering the price or the qty reduces exposure — it passes even when
        the account already sits over the concentration cap."""
        state = await _make_stock_state(tracking_store)
        # The resting order alone ($1500 pending) exceeds the $1000 cap.
        self._cap_account(state, "1000")
        await self._setup_order(tracking_store, state)
        state.broker.replace_order.return_value = self._replacement(*replacement)

        result = await replace_stock_order(order_id="ord-123", ctx=make_ctx(state), **change)
        assert result.id == "ord-456"

    async def test_replace_of_short_cover_passes_over_cap(
        self, tracking_store: TrackingStore
    ) -> None:
        """Raising a buy-to-cover's limit commits more, but covering a short
        reduces risk, so the account cap lets it through as it does at placement."""
        for sid in ("test-session", "other-session"):
            await tracking_store.create_session(sid, "s", "test", "test", MarketType.STOCKS)
        await seed_position(tracking_store, "test-session", "AAPL", "-10", "150", "0")
        # Another session's 20 shares put the account past the cap on its own.
        await seed_position(tracking_store, "other-session", "AAPL", "20", "150", "0")
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        self._cap_account(state, "1000")
        await self._setup_order(tracking_store, state)
        state.broker.replace_order.return_value = self._replacement("170")

        result = await replace_stock_order(
            order_id="ord-123", limit_price=170.0, ctx=make_ctx(state)
        )
        assert result.id == "ord-456"

    @pytest.mark.parametrize("stop", [160.0, 140.0], ids=["raised", "lowered"])
    async def test_replace_stop_buy_without_quote_fails_closed(
        self, tracking_store: TrackingStore, stop: float
    ) -> None:
        """A stop buy is valued at the higher of its stop and the quote. With no
        quote, a new stop either way can't be valued, so the replace fails closed."""
        state = await _make_stock_state(tracking_store)
        self._cap_account(state, "100000")
        state.market_data.get_latest_quote.side_effect = ConnectionError("no quotes")
        await self._setup_order(
            tracking_store, state, order_type="stop", limit_price=None, stop_price="150.00"
        )

        with pytest.raises(ToolError, match="no price available"):
            await replace_stock_order(order_id="ord-123", stop_price=stop, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_called()

    async def test_replace_rechecks_a_buy_stop_at_its_new_stop(
        self, tracking_store: TrackingStore
    ) -> None:
        """Raising a buy stop above the market is checked at the new stop, not the quote."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_order_value=Decimal("600"))
        )
        state.market_data.get_latest_quote.return_value = _quote_at("XYZ", "50")
        await tracking_store.record_session_order(
            order_id="ord-stop",
            client_order_id="ptr-test-stop",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="XYZ",
            side="buy",
            qty=Decimal("10"),
            order_type="stop",
            stop_price=Decimal("55"),
            cycle_id=state.cycle_id,
        )

        with pytest.raises(
            ToolError, match=r"Order value \$1000\.00 exceeds max_order_value \$600\.00"
        ):
            await replace_stock_order(order_id="ord-stop", stop_price=100.0, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_called()

    async def test_replace_of_partial_fill_checks_only_the_unfilled_remainder(
        self, tracking_store: TrackingStore
    ) -> None:
        """4 of 10 filled: the 4 shares sit in the position aggregate and only
        6 x $150 = $900 in pending notional, so a re-price moves only those 6."""
        await tracking_store.create_session(
            "test-session", "test-strategy", "test", "test", MarketType.STOCKS
        )
        state = await _make_stock_state(tracking_store)
        self._cap_account(state, "1620")
        await self._setup_order(tracking_store, state)
        await state.virtual_book.record_fill("ord-123", Decimal("4"), Decimal("150"))
        await state.virtual_book.record_order_status("ord-123", "partially_filled")
        ctx = make_ctx(state)

        # At $170: 4 x $170 held + $900 pending + 6 x $20 growth = $1700 > $1620.
        with pytest.raises(ToolError, match="Account-wide safety limit"):
            await replace_stock_order(order_id="ord-123", limit_price=170.0, ctx=ctx)
        state.broker.replace_order.assert_not_called()

        # At $160: 4 x $160 held + $900 pending + 6 x $10 growth = $1600 <= $1620.
        state.broker.replace_order.return_value = self._replacement("160")
        result = await replace_stock_order(order_id="ord-123", limit_price=160.0, ctx=ctx)
        assert result.id == "ord-456"

    # An order of 10 AAPL has filled 4, which are booked; re-pricing it is checked at
    # the 6 left to fill, and the broker gets the replace as the agent sent it.
    async def _partly_filled(
        self, store: TrackingStore, risk_limits: RiskLimits, side: str, held: str
    ) -> StockServerState:
        state = await _make_stock_state(store, risk_limits=risk_limits)
        await seed_position(store, "test-session", "AAPL", held, "150", "0")
        await self._setup_order(store, state, side=side)
        await state.virtual_book.record_fill_and_status(
            "ord-123", Decimal("4"), Decimal("150"), "partially_filled"
        )
        state.broker.replace_order.return_value = self._replacement("155")
        return state

    @staticmethod
    async def _reprice(state: StockServerState) -> None:
        await replace_stock_order(order_id="ord-123", limit_price=155.0, ctx=make_ctx(state))
        sent = state.broker.replace_order.await_args
        assert sent is not None
        assert sent.args == ("ord-123",)
        assert sent.kwargs["qty"] is None
        assert sent.kwargs["limit_price"] == Decimal("155")

    async def test_sell_reprices_within_what_is_left(self, tracking_store: TrackingStore) -> None:
        """Held 10, a sell of 10 has sold 4: the 6 left are the 6 held."""
        state = await self._partly_filled(tracking_store, RiskLimits(), "sell", "10")
        await self._reprice(state)

    async def test_cover_reprices_past_a_tripped_breaker(
        self, tracking_store: TrackingStore
    ) -> None:
        """Short 10, a cover of 10 has bought 4: the 6 left still only cover."""
        state = await self._partly_filled(
            tracking_store, RiskLimits(max_loss=Decimal("100")), "buy", "-10"
        )
        await seed_position(tracking_store, "test-session", "MSFT", "0", "100", "-500")
        await self._reprice(state)

    async def test_buy_is_valued_at_what_is_left(self, tracking_store: TrackingStore) -> None:
        """Held 4 bought by the order, 6 left: (4 + 6) x $155 fits $1,600; at $170
        it does not."""
        state = await self._partly_filled(
            tracking_store, RiskLimits(max_position_value=Decimal("1600")), "buy", "0"
        )
        with pytest.raises(ToolError, match="max_position_value"):
            await replace_stock_order(order_id="ord-123", limit_price=170.0, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_called()
        await self._reprice(state)

    async def test_replace_short_sell_still_drawdown_checked(
        self, tracking_store: TrackingStore
    ) -> None:
        """A sell replace with no position (short-open under allow_short) is
        risk-adding — the account drawdown breaker must still apply."""
        await _seed_breached_drawdown(tracking_store)
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        portfolio = PortfolioRiskLimits(max_account_drawdown=Decimal("0.05"))
        state.settings = make_settings(portfolio_risk=portfolio)
        state.risk.portfolio = portfolio
        ctx = make_ctx(state)
        await tracking_store.record_session_order(
            order_id="ord-short",
            client_order_id="ptr-test-short",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("150.00"),
            cycle_id=state.cycle_id,
        )

        with pytest.raises(ToolError, match="Account-wide safety limit"):
            await replace_stock_order(order_id="ord-short", limit_price=155.0, ctx=ctx)
        state.broker.replace_order.assert_not_called()

    async def test_replace_wrong_session_rejected(self, tracking_store: TrackingStore) -> None:
        """Replace should fail if order doesn't belong to session."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        # Don't set up any order — order_id won't be found
        with pytest.raises(ToolError, match="not found"):
            await replace_stock_order(
                order_id="nonexistent-order",
                limit_price=155.0,
                ctx=ctx,
            )
        state.broker.replace_order.assert_not_called()

    async def test_replace_risk_check_on_effective_values(
        self, tracking_store: TrackingStore
    ) -> None:
        """Risk checks should use effective (merged) values."""
        limits = RiskLimits(blocked_symbols=["AAPL"])
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_order(tracking_store, state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await replace_stock_order(
                order_id="ord-123",
                limit_price=155.0,
                ctx=ctx,
            )
        state.broker.replace_order.assert_not_called()

    @pytest.mark.parametrize(
        ("error", "message"),
        [
            (AlpacaAPIError(422, "order already filled"), "replacement failed"),
            (TimeoutError("request timed out"), "outcome unknown.*may be live"),
        ],
        ids=["rejected", "no-response"],
    )
    async def test_replace_broker_error(
        self, tracking_store: TrackingStore, error: Exception, message: str
    ) -> None:
        """A rejection says the replacement failed; no response says it may be live."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_order(tracking_store, state)

        state.broker.replace_order.side_effect = error

        with pytest.raises(ToolError, match=message):
            await replace_stock_order(
                order_id="ord-123",
                limit_price=155.0,
                ctx=ctx,
            )

    async def test_replace_carries_forward_parent_order_id(
        self, tracking_store: TrackingStore
    ) -> None:
        """Replacing a bracket leg should carry forward parent_order_id."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_order(
            tracking_store,
            state,
            order_id="leg-tp-1",
            parent_order_id="parent-bracket-1",
        )

        new_order = Order(
            id="leg-tp-2",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("175"),
            replaces="leg-tp-1",
        )
        state.broker.replace_order.return_value = new_order

        await replace_stock_order(
            order_id="leg-tp-1",
            limit_price=175.0,
            ctx=ctx,
        )

        # New replacement should have parent_order_id carried forward
        new = await tracking_store.get_session_order("leg-tp-2")
        assert new is not None
        assert new.parent_order_id == "parent-bracket-1"


class TestReplaceStopOrder:
    async def test_replace_stop_order_recovers_stop_price(
        self, tracking_store: TrackingStore
    ) -> None:
        """Replacing a stop order without passing stop_price should recover it from original."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        # Record a STOP order with stop_price
        await tracking_store.record_session_order(
            order_id="stop-ord-1",
            client_order_id="ptr-test-stop1",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="stop",
            stop_price=Decimal("140.00"),
            cycle_id=cycle_id,
        )

        new_order = Order(
            id="stop-ord-2",
            symbol="AAPL",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.STOP,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            stop_price=Decimal("140"),
            replaces="stop-ord-1",
        )
        state.broker.replace_order.return_value = new_order

        # Replace only qty, not stop_price — should succeed by recovering original
        result = await replace_stock_order(
            order_id="stop-ord-1",
            qty=5,
            ctx=ctx,
        )

        assert result.id == "stop-ord-2"
        # Verify the original stop_price was persisted and recoverable
        original = await tracking_store.get_session_order("stop-ord-1")
        assert original is not None
        assert original.stop_price == Decimal("140.00")

    async def test_replacement_row_holds_the_terms_the_broker_works(
        self, tracking_store: TrackingStore
    ) -> None:
        """A trailing stop sell of 20 at 4%, replaced asking qty 19 and a 2% trail:
        the broker's answer works 19 at 4%, and so does the row the agent reads."""
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, "test-session", "AAPL", "20", "150", "0")
        await tracking_store.record_session_order(
            order_id="trail-1",
            client_order_id="ptr-test-trail1",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("20"),
            order_type="trailing_stop",
            trail_percent=Decimal("4"),
        )
        state.broker.replace_order.return_value = Order(
            id="trail-2",
            symbol="AAPL",
            qty=Decimal("19"),
            filled_qty=ZERO,
            side=OrderSide.SELL,
            order_type=OrderType.TRAILING_STOP,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            trail_percent=Decimal("4"),
            stop_price=Decimal("144"),
            replaces="trail-1",
        )

        await replace_stock_order(order_id="trail-1", qty=19, trail_percent=2, ctx=make_ctx(state))

        assert state.broker.replace_order.call_args.kwargs["trail_percent"] == Decimal("2")
        shown = await get_order(order_id="trail-2", ctx=make_ctx(state))
        assert (shown.qty, shown.trail_percent, shown.stop_price) == (
            Decimal("19"),
            Decimal("4"),
            Decimal("144"),
        )


class TestReplaceSellPendingSellQty:
    async def test_replace_sell_accounts_for_other_pending_sells(
        self, tracking_store: TrackingStore
    ) -> None:
        """Replace sell should reject if total pending sells would exceed position."""
        limits = RiskLimits(max_position_value=Decimal("100000"))
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        # Position: 100 shares
        await seed_position(tracking_store, "test-session", "AAPL", "100", "150", "0")
        # Sell order A (being replaced): 50 shares
        await tracking_store.record_session_order(
            order_id="ord-sell-a",
            client_order_id="ptr-test-sella",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("50"),
            order_type="limit",
            limit_price=Decimal("155.00"),
            cycle_id=cycle_id,
        )
        # Sell order B (another pending sell): 40 shares
        await tracking_store.record_session_order(
            order_id="ord-sell-b",
            client_order_id="ptr-test-sellb",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("40"),
            order_type="limit",
            limit_price=Decimal("155.00"),
            cycle_id=cycle_id,
        )

        # Replace order A with 70 shares. Total pending = 40 (B) + 70 (new) = 110 > 100
        with pytest.raises(ToolError, match="Risk check failed"):
            await replace_stock_order(
                order_id="ord-sell-a",
                qty=70,
                limit_price=155.0,
                ctx=ctx,
            )
        state.broker.replace_order.assert_not_called()

    async def test_replace_sell_subtracts_original_unfilled_from_pending(
        self, tracking_store: TrackingStore
    ) -> None:
        """Replacing a sell order should subtract the original's unfilled qty from pending_sell_qty.

        This prevents double-counting: the order being replaced is already
        included in the pending sell total from the vbook, so its unfilled
        portion must be removed before running risk checks on the replacement.
        """
        from unittest.mock import patch

        limits = RiskLimits(max_position_value=Decimal("100000"))
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        # Position: 100 shares of AAPL
        await seed_position(tracking_store, "test-session", "AAPL", "100", "150", "0")

        # Original sell order: 30 shares, 10 already filled → 20 unfilled
        await tracking_store.record_session_order(
            order_id="ord-sell-x",
            client_order_id="ptr-test-sellx",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("30"),
            order_type="limit",
            limit_price=Decimal("155.00"),
            cycle_id=cycle_id,
        )
        await tracking_store.virtual_book.record_fill(
            "ord-sell-x", Decimal("10"), Decimal("155.00")
        )

        # Another pending sell order: 15 shares
        await tracking_store.record_session_order(
            order_id="ord-sell-y",
            client_order_id="ptr-test-selly",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("15"),
            order_type="limit",
            limit_price=Decimal("155.00"),
            cycle_id=cycle_id,
        )

        # Prepare broker to return a new order
        new_order = Order(
            id="ord-sell-x2",
            symbol="AAPL",
            qty=Decimal("25"),
            filled_qty=Decimal("0"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("155"),
            replaces="ord-sell-x",
        )
        state.broker.replace_order.return_value = new_order

        # Spy on check_order to capture the pending_sell_qty argument
        original_check = state.risk.check_order
        captured_kwargs: dict[str, object] = {}

        def spy_check_order(*args: object, **kwargs: object) -> object:
            captured_kwargs.update(kwargs)
            return original_check(*args, **kwargs)

        with patch.object(state.risk, "check_order", side_effect=spy_check_order):
            await replace_stock_order(
                order_id="ord-sell-x",
                qty=25,
                limit_price=155.0,
                ctx=ctx,
            )

        # Vbook pending sell total for AAPL:
        #   unfilled(ord-sell-x) + unfilled(ord-sell-y) = (30-10) + 15 = 35
        # Replace logic subtracts original's unfilled qty (20),
        # so check_order receives pending_sell_qty = 35 - 20 = 15
        assert captured_kwargs["pending_sell_qty"] == Decimal("15")


class TestReplaceBracketLeg:
    """A protective leg stays amendable while its bracket entry is still resting.

    A parent BUY 5 @ $250.00 accepted-unfilled, take-profit SELL 5 amended to
    $263.50.
    """

    @staticmethod
    async def _setup_bracket(
        tracking_store: TrackingStore,
        parent_status: str = "accepted",
    ) -> None:
        await tracking_store.record_session_order(
            order_id="ord-parent",
            client_order_id="ptr-test-parent",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="IBM",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("250.00"),
            order_class="bracket",
            status=parent_status,
        )
        for oid, otype, limit, stop in (
            ("leg-tp", "limit", Decimal("266.00"), None),
            ("leg-sl", "stop", None, Decimal("242.00")),
        ):
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"ptr-test-{oid}",
                session_id="test-session",
                strategy_name="test-strategy",
                symbol="IBM",
                side="sell",
                qty=Decimal("5"),
                order_type=otype,
                limit_price=limit,
                stop_price=stop,
                parent_order_id="ord-parent",
                status="held",
            )

    @staticmethod
    async def _setup_oco(tracking_store: TrackingStore, held: str) -> None:
        """Hold *held* PEP with an OCO selling 5: take-profit oco-tp at $168, its stop
        leg oco-sl at $160 held behind it."""
        await tracking_store.record_session_order(
            order_id="oco-tp",
            client_order_id="ptr-test-oco-tp",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="PEP",
            side="sell",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("168.00"),
            order_class="oco",
        )
        await tracking_store.record_session_order(
            order_id="oco-sl",
            client_order_id="ptr-test-oco-sl",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="PEP",
            side="sell",
            qty=Decimal("5"),
            order_type="stop",
            stop_price=Decimal("160.00"),
            parent_order_id="oco-tp",
            status="held",
        )
        await seed_position(tracking_store, "test-session", "PEP", held, "160", "0")

    async def _amend_take_profit(
        self, tracking_store: TrackingStore, risk_limits: RiskLimits | None = None
    ) -> Order:
        state = await _make_stock_state(tracking_store, risk_limits=risk_limits)
        state.broker.replace_order.return_value = Order(
            id="leg-tp-2",
            symbol="IBM",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("263.50"),
            replaces="leg-tp",
        )
        await self._setup_bracket(tracking_store)
        return await replace_stock_order(order_id="leg-tp", limit_price=263.50, ctx=make_ctx(state))

    async def test_replace_take_profit_leg_long_only(self, tracking_store: TrackingStore) -> None:
        """Long-only: the leg used to fail the sell-qty check against a flat book."""
        assert (await self._amend_take_profit(tracking_store)).id == "leg-tp-2"

    async def test_replace_take_profit_leg_allow_short(self, tracking_store: TrackingStore) -> None:
        """allow_short: the leg used to be billed as a short on top of its own parent."""
        limits = RiskLimits(allow_short=True, max_position_value=Decimal("1500.00"))
        assert (await self._amend_take_profit(tracking_store, limits)).id == "leg-tp-2"

    @staticmethod
    async def _reprice_entry(tracking_store: TrackingStore, state: StockServerState) -> None:
        """Re-price the resting entry to $251: the broker's replacement ord-parent-2
        works the same two exits."""
        await TestReplaceBracketLeg._setup_bracket(tracking_store)
        state.broker.replace_order.return_value = Order(
            id="ord-parent-2",
            symbol="IBM",
            qty=Decimal("5"),
            filled_qty=ZERO,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("251"),
            order_class=OrderClass.BRACKET,
            replaces="ord-parent",
        )
        await replace_stock_order(order_id="ord-parent", limit_price=251.0, ctx=make_ctx(state))

    async def test_exits_follow_a_repriced_entry_and_stay_amendable(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._reprice_entry(tracking_store, state)

        linked = await tracking_store.get_linked_orders("ord-parent-2")
        assert sorted(o.order_id for o in linked) == ["leg-sl", "leg-tp"]
        # The exits sell nothing until the entry fills; the entry reserves 5 x $251.
        assert await tracking_store.get_pending_sell_qty("test-session", "IBM") == ZERO
        assert await tracking_store.get_pending_buy_notional_by_symbol("test-session") == {
            "IBM": Decimal("1255")
        }
        state.broker.replace_order.return_value = Order(
            id="leg-tp-2",
            symbol="IBM",
            qty=Decimal("5"),
            filled_qty=ZERO,
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("263.50"),
            replaces="leg-tp",
        )
        result = await replace_stock_order(
            order_id="leg-tp", limit_price=263.50, ctx=make_ctx(state)
        )
        assert result.id == "leg-tp-2"

    async def test_cancel_of_a_repriced_entry_reports_its_exits(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._reprice_entry(tracking_store, state)
        _simulate_broker_cancels(state)

        result = await cancel_order(order_id="ord-parent-2", ctx=make_ctx(state))

        assert {o.order_id for o in result.linked_orders} == {"leg-tp", "leg-sl"}

    async def test_filled_repriced_entry_names_its_exits(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._reprice_entry(tracking_store, state)
        filled = _sample_order(
            order_id="ord-parent-2",
            symbol="IBM",
            qty=Decimal("5"),
            filled_qty=Decimal("5"),
            filled_avg_price=Decimal("251"),
            status=OrderStatus.FILLED,
        )
        _simulate_broker_cancels(state, before={"ord-parent-2": filled})

        with pytest.raises(ToolError) as exc:
            await cancel_order(order_id="ord-parent-2", ctx=make_ctx(state))
        assert "leg-tp" in str(exc.value) and "leg-sl" in str(exc.value)

    async def test_replace_leg_beyond_parent_qty_rejected(
        self, tracking_store: TrackingStore
    ) -> None:
        """The exemption stops at the qty the parent reserved."""
        state = await _make_stock_state(tracking_store)
        await self._setup_bracket(tracking_store)

        with pytest.raises(ToolError, match="only 5 available"):
            await replace_stock_order(
                order_id="leg-tp", qty=20.0, limit_price=263.50, ctx=make_ctx(state)
            )
        state.broker.replace_order.assert_not_called()

    async def test_canceled_parent_reserves_nothing(self, tracking_store: TrackingStore) -> None:
        """A dead parent will never deliver shares, so its leg is a naked sell again."""
        state = await _make_stock_state(tracking_store)
        await self._setup_bracket(tracking_store, parent_status="canceled")

        with pytest.raises(ToolError, match="0 available"):
            await replace_stock_order(order_id="leg-tp", limit_price=263.50, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_called()

    async def test_oco_leg_reserves_nothing_from_same_side_parent(
        self, tracking_store: TrackingStore
    ) -> None:
        """An OCO's 'parent' is the other exit, not an entry — it reserves nothing."""
        state = await _make_stock_state(tracking_store)
        await self._setup_oco(tracking_store, held="5")
        state.broker.replace_order.return_value = Order(
            id="oco-sl-2",
            symbol="PEP",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            side=OrderSide.SELL,
            order_type=OrderType.STOP,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            stop_price=Decimal("162"),
            replaces="oco-sl",
        )

        # The held 5 shares carry it. Reserving -5 off the same-side sibling
        # would net them to zero and reject.
        result = await replace_stock_order(order_id="oco-sl", stop_price=162.0, ctx=make_ctx(state))
        assert result.id == "oco-sl-2"

    async def test_replaced_oco_parent_keeps_order_class(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        await self._setup_oco(tracking_store, held="5")
        state.broker.replace_order.return_value = Order(
            id="oco-tp-2",
            symbol="PEP",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.NEW,
            limit_price=Decimal("172"),
            replaces="oco-tp",
        )

        await replace_stock_order(order_id="oco-tp", limit_price=172.0, ctx=make_ctx(state))

        new = await tracking_store.get_session_order("oco-tp-2")
        assert new is not None
        assert new.order_class == "oco"

    @pytest.mark.parametrize("replaced", ["oco-tp", "oco-sl"])
    async def test_repriced_oco_leg_stays_one_group(
        self, tracking_store: TrackingStore, replaced: str
    ) -> None:
        """Hold 10 with an OCO on 5: after either leg is re-priced the pair still
        sells 5, so a plain sell of the other 5 passes."""
        state = await _make_stock_state(tracking_store)
        await self._setup_oco(tracking_store, held="10")
        is_limit = replaced == "oco-tp"
        state.broker.replace_order.return_value = Order(
            id=f"{replaced}-2",
            symbol="PEP",
            qty=Decimal("5"),
            filled_qty=Decimal("0"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT if is_limit else OrderType.STOP,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.NEW,
            limit_price=Decimal("172") if is_limit else None,
            stop_price=None if is_limit else Decimal("162"),
            replaces=replaced,
        )
        new_price = {"limit_price": 172.0} if is_limit else {"stop_price": 162.0}
        await replace_stock_order(order_id=replaced, ctx=make_ctx(state), **new_price)

        other = "oco-sl" if is_limit else "oco-tp"
        linked = await tracking_store.get_linked_orders(f"{replaced}-2")
        assert [o.order_id for o in linked] == [other]
        assert await tracking_store.get_pending_sell_qty("test-session", "PEP") == Decimal("5")
        _accept_unfilled(state)
        await place_stock_order(
            symbol="PEP",
            qty=5.0,
            side="sell",
            order_type="limit",
            limit_price=175.0,
            ctx=make_ctx(state),
        )


class TestBracketExitsPendingSells:
    """A bracket's exits sell only what its entry has bought: while the entry rests
    they hold back none of the shares the session already holds, as at the broker."""

    @staticmethod
    async def _bracket(store: TrackingStore, entry_side: str, filled: str) -> None:
        """A 10-share bracket entry on *entry_side* with *filled* of it filled, its
        two exits held."""
        exit_side = "sell" if entry_side == "buy" else "buy"
        await store.record_session_order(
            order_id="entry",
            client_order_id="ptr-test-entry",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="XYZ",
            side=entry_side,
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("40"),
            order_class="bracket",
            status="accepted",
        )
        for leg, kind, price in (("tp", "limit", "44"), ("sl", "stop", "36")):
            await store.record_session_order(
                order_id=leg,
                client_order_id=f"ptr-test-{leg}",
                session_id="test-session",
                strategy_name="test-strategy",
                symbol="XYZ",
                side=exit_side,
                qty=Decimal("10"),
                order_type=kind,
                limit_price=Decimal(price) if kind == "limit" else None,
                stop_price=Decimal(price) if kind == "stop" else None,
                parent_order_id="entry",
                status="held",
            )
        if filled != "0":
            await store.virtual_book.record_fill("entry", Decimal(filled), Decimal("40"))
            if filled == "10":
                await store.update_session_order("entry", status="filled")

    @pytest.mark.parametrize("filled", ["0", "4", "10"], ids=["resting", "part-filled", "filled"])
    async def test_held_shares_stay_sellable(
        self, tracking_store: TrackingStore, filled: str
    ) -> None:
        """Hold 10, then a bracket buy of 10: the exits hold back what the entry
        filled, so the 10 held before it stay sellable."""
        state = await _make_stock_state(tracking_store)
        await seed_position(tracking_store, "test-session", "XYZ", "10", "40", "0")
        await self._bracket(tracking_store, "buy", filled)
        assert await tracking_store.get_pending_sell_qty("test-session", "XYZ") == Decimal(filled)
        _accept_unfilled(state)

        with pytest.raises(ToolError, match="only 10 available"):
            await place_stock_order(
                symbol="XYZ",
                qty=11.0,
                side="sell",
                order_type="limit",
                limit_price=45.0,
                ctx=make_ctx(state),
            )
        await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="sell",
            order_type="limit",
            limit_price=45.0,
            ctx=make_ctx(state),
        )

    async def test_a_short_brackets_exits_leave_the_short_coverable(
        self, tracking_store: TrackingStore
    ) -> None:
        """Short 10, then a short bracket of 10 resting: buying back the 10 held
        short still covers, so a limit meant for new positions doesn't apply."""
        limits = RiskLimits(allow_short=True, max_order_value=Decimal("100"))
        state = await _make_stock_state(tracking_store, risk_limits=limits)
        await seed_position(tracking_store, "test-session", "XYZ", "-10", "40", "0")
        await self._bracket(tracking_store, "sell", "0")
        assert await tracking_store.get_pending_buy_qty("test-session", "XYZ") == ZERO
        _accept_unfilled(state)

        await place_stock_order(
            symbol="XYZ",
            qty=10.0,
            side="buy",
            order_type="limit",
            limit_price=40.0,
            ctx=make_ctx(state),
        )


class TestReplaceOrderReadOnly:
    async def test_replace_blocked_in_read_only(self, tracking_store: TrackingStore) -> None:
        """Replace order should be blocked in read-only mode."""
        state = await _make_stock_state(tracking_store)
        state.read_only = True
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="read-only"):
            await replace_stock_order(order_id="ord-123", limit_price=155.0, ctx=ctx)


class TestReplacePartFilled:
    """The broker's replacement of a part-filled order carries the original's fills
    in its own cumulative totals: a buy of 20 with 7 filled, replaced to 25, starts
    at 7 of 25. Each fill is booked once, on the order that took it."""

    @staticmethod
    def _order(
        order_id: str,
        *,
        side: OrderSide = OrderSide.BUY,
        qty: str = "20",
        filled: str = "0",
        avg: str | None = None,
        status: OrderStatus = OrderStatus.NEW,
        limit: str = "12.00",
        replaces: str | None = None,
    ) -> Order:
        return Order(
            id=order_id,
            symbol="XYZ",
            qty=Decimal(qty),
            filled_qty=Decimal(filled),
            filled_avg_price=opt_decimal(avg),
            side=side,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=status,
            limit_price=Decimal(limit),
            replaces=replaces,
        )

    @staticmethod
    async def _state(tracking_store: TrackingStore) -> StockServerState:
        state = await _make_stock_state(tracking_store)
        state.broker.estimate_fee = lambda *, market, **kw: estimate_usd_fee(market, **kw) or ZERO
        return state

    @staticmethod
    async def _place(state: StockServerState, answer: Order) -> None:
        state.broker.submit_order.return_value = answer
        assert answer.side is not None and answer.qty is not None
        await place_stock_order(
            symbol="XYZ",
            qty=float(answer.qty),
            side="buy" if answer.side == OrderSide.BUY else "sell",
            order_type="limit",
            limit_price=float(answer.limit_price or 0),
            ctx=make_ctx(state),
        )

    @staticmethod
    async def _replace(
        state: StockServerState, order_id: str, answer: Order, **change: Any
    ) -> Order:
        state.broker.replace_order.return_value = answer
        return await replace_stock_order(order_id=order_id, ctx=make_ctx(state), **change)

    @staticmethod
    async def _held(state: StockServerState) -> Decimal:
        pos = await state.virtual_book.get_position("test-session", "XYZ")
        return ZERO if pos is None else pos.qty

    @staticmethod
    async def _fills(store: TrackingStore, order_id: str) -> list[tuple[Decimal, Decimal]]:
        events = await store.get_fill_events("test-session", order_id=order_id)
        return [(f.fill_qty, f.fill_price) for f in events]

    async def _replace_part_filled_buy(self, state: StockServerState) -> Order:
        """Buy 20 @ $12, 7 fill @ $11.99, replaced to 25; one pass after it.
        Returns the broker's answer to the replace."""
        await self._place(state, self._order("a"))
        part = self._order("a", filled="7", avg="11.99", status=OrderStatus.PARTIALLY_FILLED)
        await _reconcile_test_session(state, [part])
        answer = self._order(
            "b",
            qty="25",
            filled="7",
            avg="11.99",
            status=OrderStatus.PARTIALLY_FILLED,
            replaces="a",
        )
        assert await self._replace(state, "a", answer, qty=25) == answer
        replaced = part.model_copy(update={"status": OrderStatus.REPLACED})
        await _reconcile_test_session(state, [replaced, answer])
        return answer

    async def test_replace_of_a_part_filled_buy_books_its_fills_once(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._replace_part_filled_buy(state)

        assert await self._held(state) == Decimal("7")
        assert await self._fills(tracking_store, "a") == [(Decimal("7"), Decimal("11.99"))]
        assert await self._fills(tracking_store, "b") == []
        # The agent reads the broker's count, and the rest works: 18 at $12.
        shown = await get_order(order_id="b", ctx=make_ctx(state))
        assert (shown.filled_qty, shown.qty, shown.filled_avg_price) == (
            Decimal("7"),
            Decimal("25"),
            Decimal("11.99"),
        )
        reserved = await tracking_store.get_pending_buy_notional_by_symbol("test-session")
        assert reserved == {"XYZ": Decimal("216")}
        assert await verify_session_ledger(tracking_store, "test-session") == []

    async def test_a_later_fill_on_the_replacement_books_only_its_new_shares(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        answer = await self._replace_part_filled_buy(state)

        # 18 more at $12.00: the broker's average over all 25 is $11.9972.
        filled = answer.model_copy(
            update={
                "filled_qty": Decimal("25"),
                "filled_avg_price": Decimal("11.9972"),
                "status": OrderStatus.FILLED,
            }
        )
        replaced = self._order("a", filled="7", avg="11.99", status=OrderStatus.REPLACED)
        await _reconcile_test_session(state, [replaced, filled])

        assert await self._fills(tracking_store, "b") == [(Decimal("18"), Decimal("12.00"))]
        pos = await state.virtual_book.get_position("test-session", "XYZ")
        assert pos is not None
        assert (pos.qty, pos.avg_entry_price) == (Decimal("25"), Decimal("11.9972"))
        assert await verify_session_ledger(tracking_store, "test-session") == []

    async def test_a_chain_of_replaces_books_the_fills_once(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._place(state, self._order("a"))
        part = self._order("a", filled="3", avg="12.00", status=OrderStatus.PARTIALLY_FILLED)
        await _reconcile_test_session(state, [part])
        b = self._order(
            "b",
            filled="3",
            avg="12.00",
            status=OrderStatus.PARTIALLY_FILLED,
            limit="11.70",
            replaces="a",
        )
        await self._replace(state, "a", b, limit_price=11.70)
        a_done = part.model_copy(update={"status": OrderStatus.REPLACED})
        await _reconcile_test_session(state, [a_done, b])
        c = b.model_copy(update={"id": "c", "qty": Decimal("25"), "replaces": "b"})
        await self._replace(state, "b", c, qty=25)
        b_done = b.model_copy(update={"status": OrderStatus.REPLACED})
        await _reconcile_test_session(state, [a_done, b_done, c])

        assert await self._held(state) == Decimal("3")
        assert await self._fills(tracking_store, "b") == []
        assert await self._fills(tracking_store, "c") == []
        # 22 left to fill, at the re-priced limit.
        reserved = await tracking_store.get_pending_buy_notional_by_symbol("test-session")
        assert reserved == {"XYZ": Decimal("22") * Decimal("11.70")}
        assert await verify_session_ledger(tracking_store, "test-session") == []

    async def test_fills_the_book_had_not_seen_at_the_replace_book_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """The book has 3 of the original's fills when the broker's answer carries 7."""
        state = await self._state(tracking_store)
        await self._place(state, self._order("a"))
        part = self._order("a", filled="3", avg="12.00", status=OrderStatus.PARTIALLY_FILLED)
        await _reconcile_test_session(state, [part])
        answer = self._order(
            "b",
            filled="7",
            avg="11.99",
            status=OrderStatus.PARTIALLY_FILLED,
            limit="11.70",
            replaces="a",
        )
        await self._replace(state, "a", answer, limit_price=11.70)
        replaced = self._order("a", filled="7", avg="11.99", status=OrderStatus.REPLACED)
        await _reconcile_test_session(state, [replaced, answer])

        assert await self._held(state) == Decimal("7")
        # The 4 it hadn't seen, at their own price: (7 x 11.99 - 3 x 12.00) / 4.
        assert sorted(await self._fills(tracking_store, "a")) == [
            (Decimal("3"), Decimal("12.00")),
            (Decimal("4"), Decimal("11.9825")),
        ]
        assert await self._fills(tracking_store, "b") == []

    async def test_replace_of_an_unfilled_order_books_the_replacement_fills(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._place(state, self._order("a"))
        await _reconcile_test_session(state, [self._order("a")])
        answer = self._order("b", replaces="a", limit="11.95")
        await self._replace(state, "a", answer, limit_price=11.95)
        row = await tracking_store.get_session_order("b")
        assert row is not None
        assert (row.filled_qty, row.filled_avg_price, row.total_fees) == (ZERO, None, ZERO)

        replaced = self._order("a", status=OrderStatus.REPLACED)
        filled = answer.model_copy(
            update={
                "filled_qty": Decimal("20"),
                "filled_avg_price": Decimal("11.95"),
                "status": OrderStatus.FILLED,
            }
        )
        await _reconcile_test_session(state, [replaced, filled])

        assert await self._held(state) == Decimal("20")
        assert await self._fills(tracking_store, "b") == [(Decimal("20"), Decimal("11.95"))]

    async def _hold_and_part_sell(self, state: StockServerState) -> Order:
        """Hold 1000 @ $40; sell 600 @ $41, 240 fill; re-priced to $40.50, one pass
        after it. Returns the broker's answer to the replace."""
        await self._place(
            state,
            self._order(
                "buy",
                qty="1000",
                filled="1000",
                avg="40.00",
                status=OrderStatus.FILLED,
                limit="40.00",
            ),
        )
        sell = self._order("s", side=OrderSide.SELL, qty="600", limit="41.00")
        await self._place(state, sell)
        part = sell.model_copy(
            update={
                "filled_qty": Decimal("240"),
                "filled_avg_price": Decimal("41.00"),
                "status": OrderStatus.PARTIALLY_FILLED,
            }
        )
        await _reconcile_test_session(state, [part])
        answer = part.model_copy(
            update={"id": "s2", "limit_price": Decimal("40.50"), "replaces": "s"}
        )
        await self._replace(state, "s", answer, limit_price=40.50)
        replaced = part.model_copy(update={"status": OrderStatus.REPLACED})
        await _reconcile_test_session(state, [replaced, answer])
        return answer

    async def test_a_part_filled_sell_replaced_leaves_the_rest_sellable(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        answer = await self._hold_and_part_sell(state)

        assert await self._held(state) == Decimal("760")
        assert await self._fills(tracking_store, "s2") == []
        # The replacement holds back only its unfilled 360.
        assert await tracking_store.get_pending_sell_qty("test-session", "XYZ") == Decimal("360")
        repriced = answer.model_copy(
            update={"id": "s3", "limit_price": Decimal("40.40"), "replaces": "s2"}
        )
        assert (await self._replace(state, "s2", repriced, limit_price=40.40)).id == "s3"
        _accept_unfilled(state)
        with pytest.raises(ToolError, match=r"only 400 available \(760 held, 360 pending sell\)"):
            await place_stock_order(
                symbol="XYZ",
                qty=401.0,
                side="sell",
                order_type="limit",
                limit_price=41.0,
                ctx=make_ctx(state),
            )
        await place_stock_order(
            symbol="XYZ",
            qty=400.0,
            side="sell",
            order_type="limit",
            limit_price=41.0,
            ctx=make_ctx(state),
        )

    async def test_a_part_filled_sell_replaced_pays_its_fees_once(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        answer = await self._hold_and_part_sell(state)

        # The other 360 at $40.50: the broker's average over all 600 is $40.70.
        filled = answer.model_copy(
            update={
                "filled_qty": Decimal("600"),
                "filled_avg_price": Decimal("40.70"),
                "status": OrderStatus.FILLED,
            }
        )
        replaced = self._order(
            "s",
            side=OrderSide.SELL,
            qty="600",
            filled="240",
            avg="41.00",
            status=OrderStatus.REPLACED,
            limit="41.00",
        )
        await _reconcile_test_session(state, [replaced, filled])

        # Regulatory fees on 240 @ $41 are $0.25, on all 600 @ $40.70 $0.62: the
        # replacement pays the $0.37 past what it opened with.
        events = await tracking_store.get_fill_events("test-session", symbols=["XYZ"])
        fees = {(e.order_id, e.fill_qty, e.fill_price): e.fee for e in events if e.side == "sell"}
        assert fees == {
            ("s", Decimal("240"), Decimal("41.00")): Decimal("0.25"),
            ("s2", Decimal("360"), Decimal("40.50")): Decimal("0.37"),
        }
        pos = await state.virtual_book.get_position("test-session", "XYZ")
        assert pos is not None
        # 240 x $1.00 + 360 x $0.50, less $0.62 of fees.
        assert (pos.qty, pos.realized_pnl) == (Decimal("400"), Decimal("419.38"))
        assert await verify_session_ledger(tracking_store, "test-session") == []
        replayed = replay_session(await load_session_journals(tracking_store, "test-session"))
        assert replayed["XYZ"].fully_journaled


# ── close_stock_position bracket leg cleanup ────────────────────────────


class TestClosePositionBracketCleanup:
    async def _setup_bracket(
        self,
        tracking_store: TrackingStore,
        state: StockServerState,
    ) -> None:
        """Set up a virtual position with bracket legs."""
        await seed_position(tracking_store, "test-session", "AAPL", "10", "140", "0")
        # Record parent order
        await tracking_store.record_session_order(
            order_id="ord-parent-1",
            client_order_id="ptr-test-parent",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            cycle_id=state.cycle_id,
            order_class="bracket",
        )
        # Record bracket legs
        await tracking_store.record_session_order(
            order_id="leg-tp-1",
            client_order_id="leg-tp-1-coid",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("170"),
            cycle_id=state.cycle_id,
            parent_order_id="ord-parent-1",
        )
        await tracking_store.record_session_order(
            order_id="leg-sl-1",
            client_order_id="leg-sl-1-coid",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="stop",
            cycle_id=state.cycle_id,
            parent_order_id="ord-parent-1",
        )

    async def test_close_cancels_open_orders(self, tracking_store: TrackingStore) -> None:
        """Closing a position should cancel all open orders for the symbol."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_bracket(tracking_store, state)

        filled_order = _sample_order(
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.FILLED,
        )
        state.broker.submit_order.return_value = filled_order

        _simulate_broker_cancels(state)

        await close_stock_position(symbol="AAPL", ctx=ctx)

        # All open orders (parent + both legs) should have been cancel-attempted
        assert state.broker.cancel_order.call_count == 3
        cancel_ids = {call.args[0] for call in state.broker.cancel_order.call_args_list}
        assert cancel_ids == {"ord-parent-1", "leg-tp-1", "leg-sl-1"}

    async def test_close_goes_ahead_when_uncancelled_orders_cover_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        """The exits of an unfilled bracket sell only what its entry buys, so with
        every cancel failed the close still sells the whole position."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_bracket(tracking_store, state)

        filled_order = _sample_order(
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.FILLED,
        )
        state.broker.submit_order.return_value = filled_order
        state.broker.cancel_order.side_effect = AlpacaAPIError(500, "internal error")

        result = await close_stock_position(symbol="AAPL", ctx=ctx)
        assert state.broker.submit_order.call_args.args[0].qty == Decimal("10")
        assert result.warning == (
            "Pre-close cancel is not final for order(s) ord-parent-1, leg-tp-1, leg-sl-1 — "
            "they may still be live at the broker and could fill. Check them next cycle."
        )

    async def test_partial_fill_cancels_orders_and_warns(
        self, tracking_store: TrackingStore
    ) -> None:
        """Partial fill should still cancel open orders and include a warning."""
        state = await _make_stock_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)
        await self._setup_bracket(tracking_store, state)

        partial_order = _sample_order(
            filled_qty=Decimal("5"),
            filled_avg_price=Decimal("150"),
            status=OrderStatus.PARTIALLY_FILLED,
        )
        state.broker.submit_order.return_value = partial_order

        _simulate_broker_cancels(state)

        result = await close_stock_position(symbol="AAPL", ctx=ctx)

        # All open orders should still be cancelled
        assert state.broker.cancel_order.call_count == 3
        cancel_ids = {call.args[0] for call in state.broker.cancel_order.call_args_list}
        assert cancel_ids == {"ord-parent-1", "leg-tp-1", "leg-sl-1"}

        # Response should include a warning about partial fill
        assert result.warning is not None
        assert "5" in result.warning  # filled qty
        assert "10" in result.warning  # total qty


# ── get_fill_history ───────────────────────────────────────────────────────


async def _seed_fill(
    store: TrackingStore,
    session_id: str,
    order_id: str,
    fill_id: str,
    symbol: str = "AAPL",
    side: str = "buy",
    fill_qty: str = "10",
    fill_price: str = "150.00",
) -> None:
    """Helper: record an order + fill event in the tracking store."""
    await store.record_session_order(
        order_id=order_id,
        client_order_id=f"ptr-{order_id}",
        session_id=session_id,
        strategy_name="test-strategy",
        symbol=symbol,
        side=side,
        qty=Decimal(fill_qty),
    )
    await store.record_fill_atomic(
        order_id=order_id,
        filled_qty=Decimal(fill_qty),
        filled_avg_price=Decimal(fill_price),
        qty=Decimal(fill_qty),
        avg_entry_price=Decimal(fill_price),
        realized_pnl=Decimal("0"),
        total_fees=Decimal("0"),
        fill_event_id=fill_id,
        fill_qty=Decimal(fill_qty),
        fill_price=Decimal(fill_price),
        fill_fee=Decimal("0"),
        fill_fee_in_base=Decimal("0"),
    )


class TestGetFillHistory:
    async def test_returns_fills(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await _seed_fill(tracking_store, "test-session", "ord-1", "fill-1")

        result = await get_fill_history(ctx=ctx)

        assert len(result.fills) == 1
        assert result.fills[0].order_id == "ord-1"
        assert result.fills[0].symbol == "AAPL"
        assert not result.has_more

    async def test_filter_by_symbol(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await _seed_fill(tracking_store, "test-session", "ord-1", "fill-1", symbol="AAPL")
        await _seed_fill(tracking_store, "test-session", "ord-2", "fill-2", symbol="MSFT")

        result = await get_fill_history(symbol="MSFT", ctx=ctx)

        assert len(result.fills) == 1
        assert result.fills[0].symbol == "MSFT"

    async def test_filter_by_order_id(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await _seed_fill(tracking_store, "test-session", "ord-1", "fill-1")
        await _seed_fill(tracking_store, "test-session", "ord-2", "fill-2")

        result = await get_fill_history(order_id="ord-2", ctx=ctx)

        assert len(result.fills) == 1
        assert result.fills[0].order_id == "ord-2"

    async def test_order_id_resolves_like_get_order(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        full_id = "5eed0003-c7e9-4a1b-9c2d-000000000001"
        await _seed_fill(tracking_store, "test-session", full_id, "fill-1")
        await _seed_fill(tracking_store, "test-session", "ord-2", "fill-2")

        result = await get_fill_history(order_id="5eed0003", ctx=ctx)
        assert [f.order_id for f in result.fills] == [full_id]

        with pytest.raises(ToolError, match="none of your orders has id"):
            await get_fill_history(order_id="deadbeef", ctx=ctx)

        unfiltered = await get_fill_history(order_id="", ctx=ctx)
        assert len(unfiltered.fills) == 2

    async def test_filter_by_several_symbols(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        for n, sym in enumerate(("AAPL", "MSFT", "GOOG")):
            await _seed_fill(tracking_store, "test-session", f"ord-{n}", f"fill-{n}", symbol=sym)

        result = await get_fill_history(symbol="AAPL,GOOG", ctx=ctx)

        assert {f.symbol for f in result.fills} == {"AAPL", "GOOG"}

    async def test_pagination_has_more(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        # Seed 3 fills, request limit=2
        for i in range(3):
            await _seed_fill(tracking_store, "test-session", f"ord-{i}", f"fill-{i}", symbol="AAPL")

        result = await get_fill_history(limit=2, ctx=ctx)

        assert len(result.fills) == 2
        assert result.has_more is True

    async def test_pagination_no_more(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        await _seed_fill(tracking_store, "test-session", "ord-1", "fill-1")

        result = await get_fill_history(limit=10, ctx=ctx)

        assert len(result.fills) == 1
        assert result.has_more is False

    async def test_no_session_raises(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store, session_id=None)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No session context"):
            await get_fill_history(ctx=ctx)


# ── send_feedback ──────────────────────────────────────────────────────────


class TestSendFeedback:
    async def test_returns_logged_status(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        result = await send_feedback(
            message="Need real-time order book data",
            category="missing_capability",
            ctx=ctx,
        )

        assert result.status == "logged"
        assert result.category == "missing_capability"

    async def test_all_categories_accepted(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        for cat in ("issue", "suggestion", "missing_capability", "observation"):
            result = await send_feedback(message="test", category=cat, ctx=ctx)  # type: ignore[arg-type]
            assert result.status == "logged"
            assert result.category == cat

    async def test_persists_to_database(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await send_feedback(
            message="Something is broken",
            category="issue",
            ctx=ctx,
        )

        rows = await tracking_store.get_feedback(state.session_id or "")
        assert len(rows) == 1
        assert rows[0].message == "Something is broken"
        assert rows[0].category == "issue"
        assert rows[0].session_id == state.session_id

    async def test_alert_opens_the_feedback_tab(self, tracking_store: TrackingStore) -> None:
        """A tap on the alert lands on the item's outcome controls."""
        state = await _make_stock_state(tracking_store)
        state.alert_manager = Mock()

        await send_feedback(message="Something is broken", category="issue", ctx=make_ctx(state))

        kwargs = state.alert_manager.send_nowait.call_args.kwargs
        assert kwargs["link_path"] == f"/sessions/{state.session_id}#tab-feedback"


# ── get_stock_technicals ──────────────────────────────────────────────────


class TestGetStockTechnicals:
    async def test_returns_technicals(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        bars = [
            Bar(
                symbol="AAPL",
                timestamp=datetime.now(UTC),
                open=Decimal(str(150 + i)),
                high=Decimal(str(152 + i)),
                low=Decimal(str(148 + i)),
                close=Decimal(str(151 + i)),
                volume=Decimal("1000"),
                vwap=Decimal(str(150 + i)),
            )
            for i in range(50)
        ]
        state.market_data.get_bars.return_value = bars
        ctx = make_ctx(state)
        result = await get_stock_technicals("AAPL", ctx=ctx)
        assert result.symbol == "AAPL"

    async def test_no_bars_raises(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        state.market_data.get_bars.return_value = []
        ctx = make_ctx(state)
        with pytest.raises(ToolError):
            await get_stock_technicals("AAPL", ctx=ctx)

    async def test_stale_ticker_carries_its_last_bar_date(
        self, tracking_store: TrackingStore
    ) -> None:
        dead = datetime(2026, 5, 20, 4, tzinfo=UTC)
        state = await _make_stock_state(tracking_store)
        state.market_data.get_bars.return_value = [make_bar("BK", timestamp=dead)]

        result = await get_stock_technicals("BK", ctx=make_ctx(state))

        assert result.last_bar_date == date(2026, 5, 20)


# ── get_stock_asset ───────────────────────────────────────────────────────


class TestGetStockAsset:
    async def test_returns_asset_info(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.get_asset.return_value = AssetInfo(
            symbol="AAPL",
            name="Apple Inc.",
            asset_class="us_equity",
            exchange="NASDAQ",
            status="active",
            tradable=True,
            fractionable=True,
        )
        ctx = make_ctx(state)
        result = await get_stock_asset("AAPL", ctx=ctx)
        assert result.symbol == "AAPL"
        assert result.tradable is True

    async def test_not_found_raises(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.get_asset.side_effect = AlpacaAPIError(404, "Not found")
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="Asset not found"):
            await get_stock_asset("INVALID", ctx=ctx)


# ── get_crypto_assets ────────────────────────────────────────────────────


class TestListCryptoAssets:
    async def test_returns_tradeable_assets(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.get_assets.return_value = [
            AssetInfo(
                symbol="BTC/USD",
                name="Bitcoin / US Dollar",
                asset_class="crypto",
                exchange="CRYPTO",
                status="active",
                tradable=True,
                fractionable=True,
            ),
            AssetInfo(
                symbol="ETH/USD",
                name="Ethereum / US Dollar",
                asset_class="crypto",
                exchange="CRYPTO",
                status="active",
                tradable=True,
                fractionable=True,
            ),
        ]
        ctx = make_ctx(state)
        result = await get_crypto_assets(ctx=ctx)
        assert len(result.assets) == 2
        assert result.assets[0].symbol == "BTC/USD"
        assert result.assets[1].symbol == "ETH/USD"

    async def test_filters_non_tradeable(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.get_assets.return_value = [
            AssetInfo(
                symbol="BTC/USD",
                name="Bitcoin / US Dollar",
                asset_class="crypto",
                exchange="CRYPTO",
                status="active",
                tradable=True,
                fractionable=True,
            ),
            AssetInfo(
                symbol="DEFUNCT/USD",
                name="Defunct Coin",
                asset_class="crypto",
                exchange="CRYPTO",
                status="active",
                tradable=False,
                fractionable=False,
            ),
        ]
        ctx = make_ctx(state)
        result = await get_crypto_assets(ctx=ctx)
        assert len(result.assets) == 1
        assert result.assets[0].symbol == "BTC/USD"


# ── get_orders symbol filter ──────────────────────────────────────────────────


class TestGetOrdersSymbolFilter:
    async def test_symbol_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        for sym, oid in [("AAPL", "ord-1"), ("MSFT", "ord-2"), ("AAPL", "ord-3")]:
            await state.virtual_book.record_order(
                oid,
                f"ptr-test-{oid}",
                state.session_id,
                "test-strategy",
                sym,
                OrderSide.BUY,
                Decimal("10"),
            )

        result = await get_orders(symbol="AAPL", ctx=ctx)
        assert result.total == 2
        assert all(o.symbol == "AAPL" for o in result.orders)

        result = await get_orders(symbol="MSFT", ctx=ctx)
        assert result.total == 1
        assert result.orders[0].symbol == "MSFT"

        result = await get_orders(symbol="GOOG", ctx=ctx)
        assert result.total == 0

        result = await get_orders(symbol="AAPL, MSFT", ctx=ctx)
        assert result.total == 3

    async def test_symbol_filter_with_current_cycle(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)

        await state.virtual_book.record_order(
            "ord-1",
            "ptr-test-1",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            cycle_id=state.cycle_id,
        )
        await state.virtual_book.record_order(
            "ord-2",
            "ptr-test-2",
            state.session_id,
            "test-strategy",
            "AAPL",
            OrderSide.BUY,
            Decimal("5"),
        )

        # Both filters combined
        result = await get_orders(symbol="AAPL", current_cycle_only=True, ctx=ctx)
        assert result.total == 1


# ── get_trade_history ─────────────────────────────────────────────────────────


async def _create_round_trip(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    symbol: str,
    buy_price: str,
    sell_price: str,
    qty: str = "10",
    prefix: str = "",
) -> None:
    """Helper to create a filled buy+sell pair."""
    buy_id = f"ord-buy-{prefix}{symbol.lower()}"
    sell_id = f"ord-sell-{prefix}{symbol.lower()}"
    await store.record_session_order(
        order_id=buy_id,
        client_order_id=f"ptr-{buy_id}",
        session_id=session_id,
        strategy_name="test",
        symbol=symbol,
        side="buy",
        qty=Decimal(qty),
        order_type="market",
        cycle_id=cycle_id,
    )
    await store.virtual_book.record_fill(buy_id, Decimal(qty), Decimal(buy_price))
    await store.record_session_order(
        order_id=sell_id,
        client_order_id=f"ptr-{sell_id}",
        session_id=session_id,
        strategy_name="test",
        symbol=symbol,
        side="sell",
        qty=Decimal(qty),
        order_type="market",
        cycle_id=cycle_id,
    )
    await store.virtual_book.record_fill(sell_id, Decimal(qty), Decimal(sell_price))


class TestGetTradeHistory:
    async def test_empty_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_trade_history(ctx=ctx)
        assert result.round_trips == []
        assert result.total == 0
        assert result.total_pnl == Decimal("0")

    async def test_single_round_trip(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await _create_round_trip(tracking_store, "sess1", c, "AAPL", "150", "160")

        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_trade_history(ctx=ctx)
        assert result.total == 1
        rt = result.round_trips[0]
        assert rt.symbol == "AAPL"
        assert rt.entry_price == Decimal("150")
        assert rt.exit_price == Decimal("160")
        assert rt.pnl == Decimal("100")  # 10 * (160-150)
        assert result.total_pnl == Decimal("100")

    async def test_round_trip_analysis_carries_entry_thesis(
        self, tracking_store: TrackingStore
    ) -> None:
        from printer.mcp.tools.introspection import get_round_trip_analysis

        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.record_session_order(
            order_id="ord-buy-t",
            client_order_id="ptr-ord-buy-t",
            session_id="sess1",
            strategy_name="test",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=c,
            thesis="Oversold bounce",
            invalidation="Breaks 145",
        )
        await tracking_store.virtual_book.record_fill("ord-buy-t", Decimal("10"), Decimal("150"))
        await tracking_store.record_session_order(
            order_id="ord-sell-t",
            client_order_id="ptr-ord-sell-t",
            session_id="sess1",
            strategy_name="test",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=c,
        )
        await tracking_store.virtual_book.record_fill("ord-sell-t", Decimal("10"), Decimal("160"))

        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_round_trip_analysis(ctx=ctx)
        assert result.total == 1
        rt = result.round_trips[0]
        assert rt.entry_thesis == "Oversold bounce"
        assert rt.entry_invalidation == "Breaks 145"

    async def test_symbol_filter(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await _create_round_trip(tracking_store, "sess1", c, "AAPL", "150", "160", prefix="1-")
        await _create_round_trip(tracking_store, "sess1", c, "MSFT", "300", "290", prefix="2-")

        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_trade_history(symbol="AAPL", ctx=ctx)
        assert result.total == 1
        assert result.round_trips[0].symbol == "AAPL"
        # total_pnl should reflect only filtered results
        assert result.total_pnl == Decimal("100")

    async def test_pagination(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await _create_round_trip(tracking_store, "sess1", c, "AAPL", "150", "160", prefix="1-")
        await _create_round_trip(tracking_store, "sess1", c, "MSFT", "300", "310", prefix="2-")

        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_trade_history(limit=1, ctx=ctx)
        assert len(result.round_trips) == 1
        assert result.total == 2
        assert result.has_more is True

        result = await get_trade_history(limit=1, offset=1, ctx=ctx)
        assert len(result.round_trips) == 1
        assert result.has_more is False

    async def test_most_recent_first_within_symbol(self, tracking_store: TrackingStore) -> None:
        """Within a symbol, most recent round trip should appear first."""
        await tracking_store.create_session("sess1", "test", "test", "test")
        c = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        # Two round trips on AAPL: first at 150->160, then at 170->180
        await _create_round_trip(tracking_store, "sess1", c, "AAPL", "150", "160", prefix="1-")
        await _create_round_trip(tracking_store, "sess1", c, "AAPL", "170", "180", prefix="2-")

        state = await _make_stock_state(tracking_store, session_id="sess1")
        ctx = make_ctx(state)

        result = await get_trade_history(ctx=ctx)
        assert result.total == 2
        # Second trade (170->180) should appear first after reverse
        assert result.round_trips[0].entry_price == Decimal("170")
        assert result.round_trips[1].entry_price == Decimal("150")


def _alpaca_order_json(**overrides: object) -> dict[str, Any]:
    """Alpaca's response to a simple day market buy of AAPL by quantity."""
    data: dict[str, Any] = {
        "id": "ord-1",
        "client_order_id": "ptr-test",
        "symbol": "AAPL",
        "qty": "2",
        "notional": None,
        "filled_qty": "0",
        "filled_avg_price": None,
        "side": "buy",
        "type": "market",
        "time_in_force": "day",
        "status": "pending_new",
        "order_class": "",
        "position_intent": "buy_to_open",
        "submitted_at": "2026-03-02T15:00:00Z",
        "filled_at": None,
        "expires_at": "2026-03-02T21:00:00Z",
        "extended_hours": False,
        "legs": None,
    }
    return data | overrides


def _agent_reads(tool: Callable[..., Any], result: object) -> str:
    """The text an agent reads when *tool* returns *result*, registered as the server does."""
    content = Tool.from_function(tool, output_schema=None).convert_result(result).content
    assert len(content) == 1 and isinstance(content[0], TextContent)
    return content[0].text


async def _filled_order_surfaces(state: StockServerState, broker_fill: Order) -> dict[str, object]:
    """Reconcile the broker's filled order, then read it back off every surface that
    shows a finished order (fields that change per run left out)."""
    await _reconcile_test_session(state, [broker_fill])
    store, ctx = state.tracker, make_ctx(state)
    row = await store.get_session_order(broker_fill.id)
    assert row is not None
    fills = await store.get_fill_events("test-session")
    volatile = {"client_order_id", "created_at", "updated_at", "timestamp"}
    order_json = (await get_order(order_id=broker_fill.id, ctx=ctx)).model_dump(mode="json")
    fill_json = (await get_fill_history(ctx=ctx)).fills[0].model_dump(mode="json")
    cursor = await store._conn.execute(
        "SELECT COUNT(*) FROM order_versions WHERE order_id = ?", (broker_fill.id,)
    )
    versions = await cursor.fetchone()
    assert versions is not None
    return {
        "journal": format_order_line(row),
        "recent_fills": _format_recent_fills(fills),
        "get_order": {k: v for k, v in order_json.items() if k not in volatile},
        "get_fill_history": {k: v for k, v in fill_json.items() if k not in volatile},
        "dashboard_order_qty": format_order_rows([row])[0]["qty"],
        "dashboard_fill_progress": format_fill_rows(fills)[0]["progress"],
        "order_versions": versions[0],
    }


class TestNotionalOrders:
    async def test_qty_order_result_unchanged(self, tracking_store: TrackingStore) -> None:
        """An order sized by quantity reads exactly as it always has: no notional key."""
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.return_value = parse_order(_alpaca_order_json())

        result = await place_stock_order(symbol="AAPL", qty=2, side="buy", ctx=make_ctx(state))

        assert _agent_reads(place_stock_order, result) == (
            '{"id":"ord-1","symbol":"AAPL","qty":"2","filled_qty":"0","side":"buy",'
            '"order_type":"market","time_in_force":"day","status":"pending_new",'
            '"limit_price":null,"stop_price":null,"trail_percent":null,"trail_price":null,'
            '"hwm":null,"filled_avg_price":null,"submitted_at":"2026-03-02T15:00:00Z",'
            '"filled_at":null,"expires_at":"2026-03-02T21:00:00Z","client_order_id":"ptr-test",'
            '"extended_hours":false,"order_class":"simple","legs":null,"replaced_by":null,'
            '"replaces":null,"position_intent":"buy_to_open","ratio_qty":null}'
        )

    async def test_notional_result_states_the_amount_not_a_zero_qty(
        self, tracking_store: TrackingStore
    ) -> None:
        """A working dollar-amount order reads back the amount ordered and no quantity:
        the broker sizes it at the fill."""
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.return_value = parse_order(
            _alpaca_order_json(qty=None, notional="300")
        )

        result = await place_stock_order(
            symbol="AAPL", notional=300.0, side="buy", ctx=make_ctx(state)
        )

        body = json.loads(_agent_reads(place_stock_order, result))
        assert list(body)[:4] == ["id", "symbol", "notional", "filled_qty"]
        assert "qty" not in body
        assert (body["notional"], body["filled_qty"], body["status"]) == ("300", "0", "pending_new")
        # The scripted client parses the result back into the model.
        assert Order.model_validate(body) == result

    async def test_notional_result_after_fill_shows_the_filled_qty(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.return_value = parse_order(
            _alpaca_order_json(
                qty=None,
                notional="300",
                status="filled",
                filled_qty="1.993355481",
                filled_avg_price="150.5",
                filled_at="2026-03-02T15:00:01Z",
            )
        )

        result = await place_stock_order(
            symbol="AAPL", notional=300.0, side="buy", ctx=make_ctx(state)
        )

        body = json.loads(_agent_reads(place_stock_order, result))
        assert "qty" not in body
        assert (body["notional"], body["filled_qty"], body["filled_avg_price"]) == (
            "300",
            "1.993355481",
            "150.5",
        )

    async def test_filled_notional_order_reads_as_the_qty_that_filled(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled dollar-amount order reads as the quantity that filled, never as a
        partial fill of the estimate it was placed at; the books still come from the fill."""
        state = await _make_stock_state(tracking_store)  # mid 150: 300 estimates 2 shares
        state.broker.submit_order.return_value = parse_order(
            _alpaca_order_json(qty=None, notional="300")
        )
        await place_stock_order(symbol="AAPL", notional=300.0, side="buy", ctx=make_ctx(state))

        surfaces = await _filled_order_surfaces(
            state,
            parse_order(
                _alpaca_order_json(
                    qty=None,
                    notional="300",
                    status="filled",
                    filled_qty="1.99",
                    filled_avg_price="150.5",
                )
            ),
        )

        assert surfaces["journal"] == "BUY 1.99 AAPL market fill@$150.50 (filled)"
        assert surfaces["recent_fills"] == "- AAPL: BUY 1.99 filled @ $150.50"
        order, fill = surfaces["get_order"], surfaces["get_fill_history"]
        assert isinstance(order, dict) and isinstance(fill, dict)
        assert (order["qty"], order["filled_qty"], order["status"]) == ("1.99", "1.99", "filled")
        assert (fill["total_filled_qty"], fill["total_qty"]) == ("1.99", "1.99")
        assert surfaces["dashboard_order_qty"] == "1.99"
        assert surfaces["dashboard_fill_progress"] == "1.99/1.99"
        position = await state.virtual_book.get_position("test-session", "AAPL")
        assert position is not None and position.qty == Decimal("1.99")
        assert await verify_session_ledger(tracking_store, "test-session") == []

    async def test_filled_qty_order_reads_as_before(self, tracking_store: TrackingStore) -> None:
        """An order placed by quantity reads exactly as it always has once filled, and
        its row isn't rewritten."""
        state = await _make_stock_state(tracking_store)
        state.broker.submit_order.return_value = parse_order(_alpaca_order_json())
        await place_stock_order(symbol="AAPL", qty=2, side="buy", ctx=make_ctx(state))

        surfaces = await _filled_order_surfaces(
            state,
            parse_order(
                _alpaca_order_json(status="filled", filled_qty="2", filled_avg_price="150.5")
            ),
        )

        assert surfaces == {
            "journal": "BUY 2 AAPL market fill@$150.50 (filled)",
            "recent_fills": "- AAPL: BUY 2 filled @ $150.50",
            "get_order": {
                "order_id": "ord-1",
                "symbol": "AAPL",
                "side": "buy",
                "order_type": "market",
                "qty": "2",
                "limit_price": None,
                "stop_price": None,
                "trail_percent": None,
                "time_in_force": "day",
                "expires_at": "2026-03-02T21:00:00+00:00",
                "extended_hours": False,
                "filled_qty": "2",
                "filled_avg_price": "150.5",
                "status": "filled",
                "total_fees": "0",
                "parent_order_id": None,
                "order_class": "simple",
                "thesis": None,
                "invalidation": None,
            },
            "get_fill_history": {
                "order_id": "ord-1",
                "symbol": "AAPL",
                "side": "buy",
                "fill_qty": "2",
                "fill_price": "150.5",
                "total_filled_qty": "2",
                "total_qty": "2",
                "order_type": "market",
                "limit_price": None,
            },
            "dashboard_order_qty": "2",
            "dashboard_fill_progress": "2/2",
            "order_versions": 2,
        }

    async def test_notional_buy_submits_dollars_records_synthetic_qty(
        self, tracking_store: TrackingStore
    ) -> None:
        """The broker receives the exact dollar amount; risk and the vbook get
        a synthetic qty derived from the live ask so caps still apply."""
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_latest_quote.return_value = _quote_at("AAPL", "150")
        state.broker.submit_order.return_value = Order(
            id="ord-notional",
            symbol="AAPL",
            notional=Decimal("300"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
        )

        await place_order_impl(
            ctx,
            symbol="AAPL",
            qty=None,
            notional=300.0,
            side="buy",
            market=MarketType.STOCKS,
        )

        submitted = state.broker.submit_order.call_args.args[0]
        assert submitted.notional == Decimal("300")
        assert submitted.qty is None

        recorded = await tracking_store.get_session_order("ord-notional")
        assert recorded is not None
        assert Decimal(recorded.qty) == Decimal("2")  # 300 / 150

    async def test_notional_fails_closed_without_price(self, tracking_store: TrackingStore) -> None:
        state = await _make_stock_state(tracking_store)
        ctx = make_ctx(state)
        state.market_data.get_latest_quote.side_effect = ConnectionError("no quotes")

        with pytest.raises(ToolError, match="live price"):
            await place_order_impl(
                ctx,
                symbol="AAPL",
                qty=None,
                notional=300.0,
                side="buy",
                market=MarketType.STOCKS,
            )
        state.broker.submit_order.assert_not_called()

    async def test_notional_counts_toward_risk_caps(self, tracking_store: TrackingStore) -> None:
        """Synthetic qty x price == the notional exactly, so value caps bind."""
        state = await _make_stock_state(
            tracking_store, risk_limits=RiskLimits(max_order_value=Decimal("200"))
        )
        ctx = make_ctx(state)
        state.market_data.get_latest_quote.return_value = _sample_quote("AAPL")

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_order_impl(
                ctx,
                symbol="AAPL",
                qty=None,
                notional=300.0,
                side="buy",
                market=MarketType.STOCKS,
            )
        state.broker.submit_order.assert_not_called()


async def _seed_breached_drawdown(tracking_store: TrackingStore) -> None:
    """~13.6% account drawdown: sentinel peak +1000; one live session now at -500
    on 10k capital, so 1500 / (10000 + 1000)."""
    await tracking_store.create_session("dd-live", "strat-dd", "t", "t", MarketType.STOCKS)
    await tracking_store.log_portfolio_snapshot(
        cycle_id=None,
        equity=Decimal("11000"),
        buying_power=ZERO,
        total_pnl=Decimal("1000"),
        session_id=AGGREGATE_SESSION_ID,
    )
    await tracking_store.log_portfolio_snapshot(
        cycle_id=None,
        equity=Decimal("9500"),
        buying_power=ZERO,
        total_pnl=Decimal("-500"),
        session_id="dd-live",
    )


class TestPortfolioRiskContext:
    """Integration: collect_portfolio_risk_context aggregates account-wide state."""

    async def _state(
        self, tracking_store: TrackingStore, portfolio: PortfolioRiskLimits
    ) -> StockServerState:
        state = await _make_stock_state(tracking_store)
        # Keep settings and the already-built RiskManager in sync, mirroring how
        # production _resolve_risk builds both from the same settings.portfolio_risk.
        state.settings = make_settings(portfolio_risk=portfolio)
        state.risk.portfolio = portfolio
        return state

    async def test_inactive_is_noop(self, tracking_store: TrackingStore) -> None:
        state = await self._state(tracking_store, PortfolioRiskLimits())
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        assert pctx.account_drawdown == ZERO
        assert pctx.account_symbol_notional == ZERO
        assert pctx.account_symbol_cap is None

    async def test_sell_is_noop(self, tracking_store: TrackingStore) -> None:
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure=Decimal("1000"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=True)
        assert pctx.account_symbol_cap is None
        assert pctx.account_symbol_notional == ZERO

    async def test_aggregates_symbol_across_sessions(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess-1", "strat-a", "t", "t", MarketType.STOCKS)
        await tracking_store.create_session("sess-2", "strat-b", "t", "t", MarketType.STOCKS)
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        await seed_position(tracking_store, "sess-2", "AAPL", "20", "155", "0")
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure=Decimal("5000"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        # 30 shares total across both sessions * 100 price estimate.
        assert pctx.account_symbol_notional == Decimal("3000")
        assert pctx.account_symbol_cap == Decimal("5000")

    async def test_symbol_exposure_pct_resolves_against_broker_equity(
        self, tracking_store: TrackingStore
    ) -> None:
        # Exercises the 3-coroutine gather path: drawdown + positions + broker equity.
        await tracking_store.create_session("sess-1", "strat-a", "t", "t", MarketType.STOCKS)
        await seed_position(tracking_store, "sess-1", "AAPL", "30", "150", "0")
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure_pct=Decimal("25"))
        )
        state.broker.get_account_summary = AsyncMock(
            return_value=(Decimal("200000"), Decimal("0"), Decimal("0"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        assert pctx.account_symbol_notional == Decimal("3000")  # 30 shares * 100
        assert pctx.account_symbol_cap == Decimal("50000")  # 25% of 200k equity

    async def test_account_drawdown_from_aggregate_snapshots(
        self, tracking_store: TrackingStore
    ) -> None:
        await _seed_breached_drawdown(tracking_store)
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_account_drawdown=Decimal("0.05"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        # (sentinel peak 1000 - current -500) / (live capital 10000 + peak 1000) ≈ 0.136
        assert Decimal("0.13") < pctx.account_drawdown < Decimal("0.15")

    async def test_options_market_skips_concentration(self, tracking_store: TrackingStore) -> None:
        # Concentration is spot-only; an options order gets drawdown but no symbol cap.
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure=Decimal("5000"))
        )
        state.market = MarketType.OPTIONS
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        assert pctx.account_symbol_cap is None
        assert pctx.account_symbol_notional == ZERO

    async def test_account_equity_falls_back_to_aggregate_on_broker_error(
        self, tracking_store: TrackingStore
    ) -> None:
        # pct cap with the broker down → equity resolves from the aggregate snapshot.
        await tracking_store.create_session("s1", "strat", "t", "t", MarketType.STOCKS)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("100000"),
            buying_power=ZERO,
            total_pnl=ZERO,
            session_id="s1",
        )
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure_pct=Decimal("25"))
        )
        state.broker.get_account_summary = AsyncMock(side_effect=ConnectionError("broker down"))
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        assert pctx.account_symbol_cap == Decimal("25000")  # 25% of aggregate equity 100k

    async def test_total_exposure_spans_sessions_and_unfilled_orders(
        self, tracking_store: TrackingStore
    ) -> None:
        portfolio = PortfolioRiskLimits(max_total_exposure=Decimal("4010"))
        await tracking_store.create_session("other", "strat", "t", "t", MarketType.STOCKS)
        await seed_position(tracking_store, "other", "MSFT", "10", "100", "0")
        states = []
        for session_id in ("sess-a", "sess-b"):
            state = await _make_stock_state(tracking_store, session_id=session_id)
            state.settings = make_settings(portfolio_risk=portfolio)
            state.risk.portfolio = portfolio
            states.append(state)
        states[1].virtual_book = states[0].virtual_book
        _accept_unfilled(*states)

        # $1000 held elsewhere plus sess-a's unfilled $1505 (at the ask) leave $1505 of room.
        await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(states[0]))
        with pytest.raises(ToolError, match=r"\$2505\.00 is held or on order"):
            await place_stock_order(symbol="AAPL", qty=11.0, side="buy", ctx=make_ctx(states[1]))
        states[1].broker.submit_order.assert_not_called()
        await place_stock_order(symbol="AAPL", qty=10.0, side="buy", ctx=make_ctx(states[1]))
        states[1].broker.submit_order.assert_called_once()

    async def test_place_order_rejects_over_concentration(
        self, tracking_store: TrackingStore
    ) -> None:
        # End-to-end through place_order_impl: another session holds $900 of AAPL,
        # a $500 buy pushes the account-wide total past the $1000 cap.
        await tracking_store.create_session("other", "strat", "t", "t", MarketType.STOCKS)
        await seed_position(tracking_store, "other", "AAPL", "9", "100", "0")
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure=Decimal("1000"))
        )
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match=r"\$100\.00 of room is left under the limit"):
            await place_order_impl(
                ctx,
                symbol="AAPL",
                qty=5,
                side="buy",
                order_type="limit",
                limit_price=100.0,
                market=MarketType.STOCKS,
            )
        state.broker.submit_order.assert_not_called()

    async def test_place_order_rejects_account_drawdown(
        self, tracking_store: TrackingStore
    ) -> None:
        # End-to-end: aggregate book drawdown breaches the limit → buy rejected.
        await _seed_breached_drawdown(tracking_store)
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_account_drawdown=Decimal("0.05"))
        )
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="account-wide"):
            await place_order_impl(
                ctx,
                symbol="AAPL",
                qty=1,
                side="buy",
                order_type="limit",
                limit_price=100.0,
                market=MarketType.STOCKS,
            )
        state.broker.submit_order.assert_not_called()

    async def test_sell_carries_account_drawdown(self, tracking_store: TrackingStore) -> None:
        """Sells skip concentration but must still see the account drawdown —
        a short-opening sell is risk-adding."""
        await _seed_breached_drawdown(tracking_store)
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_account_drawdown=Decimal("0.05"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=True)
        assert pctx.account_symbol_cap is None
        assert Decimal("0.13") < pctx.account_drawdown < Decimal("0.15")

    async def test_short_entry_rejected_on_account_drawdown(
        self, tracking_store: TrackingStore
    ) -> None:
        """End-to-end: with allow_short, a fresh short entry (a SELL) must not
        slip past a breached max_account_drawdown."""
        await _seed_breached_drawdown(tracking_store)
        state = await _make_stock_state(tracking_store, risk_limits=RiskLimits(allow_short=True))
        portfolio = PortfolioRiskLimits(max_account_drawdown=Decimal("0.05"))
        state.settings = make_settings(portfolio_risk=portfolio)
        state.risk.portfolio = portfolio
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="Account-wide safety limit"):
            await place_order_impl(
                ctx,
                symbol="AAPL",
                qty=5,
                side="sell",
                order_type="limit",
                limit_price=100.0,
                market=MarketType.STOCKS,
            )
        state.broker.submit_order.assert_not_called()

    async def test_pending_buys_count_toward_concentration(
        self, tracking_store: TrackingStore
    ) -> None:
        """Another session's resting (unfilled) buy is committed capital."""
        await tracking_store.record_session_order(
            order_id="ord-resting",
            client_order_id="ptr-other-abc",
            session_id="other-session",
            strategy_name="other-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("9"),
            order_type="limit",
            limit_price=Decimal("100"),
            cycle_id=None,
        )
        state = await self._state(
            tracking_store, PortfolioRiskLimits(max_symbol_exposure=Decimal("5000"))
        )
        pctx = await collect_portfolio_risk_context(state, "AAPL", Decimal("100"), is_sell=False)
        # 9 resting shares x $100 limit — no filled positions exist.
        assert pctx.account_symbol_notional == Decimal("900")

    async def test_concurrent_buys_across_sessions_admit_exactly_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """Two sessions racing a cap that admits one order: the account lock
        serializes the read → check → record window, and the loser sees the
        winner's resting buy."""
        portfolio = PortfolioRiskLimits(max_symbol_exposure=Decimal("900"))

        async def _session_state(session_id: str, order_id: str) -> StockServerState:
            state = await _make_stock_state(tracking_store, session_id=session_id)
            state.settings = make_settings(portfolio_risk=portfolio)
            state.risk.portfolio = portfolio
            state.broker.submit_order.return_value = Order(
                id=order_id,
                symbol="AAPL",
                qty=Decimal("5"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.NEW,
                limit_price=Decimal("100"),
            )
            return state

        state_a = await _session_state("sess-a", "ord-a")
        state_b = await _session_state("sess-b", "ord-b")
        # Production shares one VirtualBook across sessions — mirror that so the
        # account lock actually serializes the two placements.
        state_b.virtual_book = state_a.virtual_book

        async def _place(state: StockServerState) -> Order:
            return await place_order_impl(
                make_ctx(state),
                symbol="AAPL",
                qty=5,
                side="buy",
                order_type="limit",
                limit_price=100.0,
                market=MarketType.STOCKS,
            )

        results = await asyncio.gather(_place(state_a), _place(state_b), return_exceptions=True)
        rejections = [r for r in results if isinstance(r, ToolError)]
        fills = [r for r in results if isinstance(r, Order)]
        assert len(rejections) == 1, results
        assert "account-wide" in str(rejections[0]).lower()
        assert len(fills) == 1
