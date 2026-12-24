"""Alpaca reconciliation tests — phase gating, orphan-info construction,
expired-option settlement, and drift alerting.

The entry-point gating tests double as the contract for both brokers: a full
pass with no sessions still detects drift, and a failed session pass skips
drift instead of acting on a book it just failed to update.
"""

import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog
import structlog.testing

from printer.brokers.alpaca.reconcile import (
    _build_orphan_broker_infos,
    _reconcile_alpaca_drift,
    _settle_expired_options,
    reconcile_alpaca,
)
from printer.core.virtual_book import VirtualBook
from printer.support.alerts import AlertEvent
from printer.support.types import MarketType
from printer.tracking.models import OrderLog, Session
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    Bar,
    Order,
    OrderClass,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    TimeInForce,
)
from tests.helpers import make_settings, mock_alpaca_client, seed_position

log = structlog.get_logger()

# Expired relative to any test run date (repo era is 2026+).
_EXPIRED_CALL = "AAPL250710C00200000"  # AAPL 2025-07-10 C 200
_LIVE_CALL = "AAPL991231C00200000"  # far-future expiry


def _order(
    order_id: str = "o1",
    symbol: str | None = "AAPL",
    side: OrderSide | None = OrderSide.BUY,
    *,
    qty: str = "10",
    filled_qty: str = "0",
    order_class: OrderClass = OrderClass.SIMPLE,
    limit_price: str | None = None,
    stop_price: str | None = None,
    client_order_id: str | None = "ptr-abc12345-x",
    legs: list[Order] | None = None,
) -> Order:
    return Order(
        id=order_id,
        symbol=symbol,
        qty=Decimal(qty),
        filled_qty=Decimal(filled_qty),
        side=side,
        order_type=OrderType.LIMIT if limit_price else OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
        status=OrderStatus.NEW,
        limit_price=Decimal(limit_price) if limit_price else None,
        stop_price=Decimal(stop_price) if stop_price else None,
        client_order_id=client_order_id,
        order_class=order_class,
        legs=legs,
        submitted_at=datetime.now(UTC),
    )


def _position(symbol: str, qty: str) -> Position:
    return Position(
        symbol=symbol,
        qty=Decimal(qty),
        side=OrderSide.BUY,
        avg_entry_price=Decimal("100"),
        cost_basis=Decimal("100") * Decimal(qty),
        realized_pnl=Decimal("0"),
    )


def _session(session_id: str, market: str = "stocks") -> Session:
    return Session(
        id=session_id,
        strategy_name="test-strategy",
        harness="noop",
        model="m",
        market=market,
    )


class TestReconcileAlpacaPhaseGating:
    """Which passes run drift, and — critically — which must not."""

    async def test_full_pass_without_sessions_runs_drift_detection(
        self, tracking_store: TrackingStore
    ) -> None:
        """Account drift must be detected even when no session is active."""
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_awaited_once()

    async def test_fast_pass_without_sessions_does_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={},
            settings=make_settings(),
            log=log,
            full=False,
        )
        broker.get_positions.assert_not_awaited()

    async def test_full_pass_with_sessions_runs_drift_exactly_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """The session path runs phase 3 itself; the global fallback must not double-run it."""
        vbook = VirtualBook(tracking_store)
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_awaited_once()

    async def test_failed_pending_reconcile_skips_drift(
        self, tracking_store: TrackingStore
    ) -> None:
        """A failed phase 1 leaves the book stale, so unbooked fills would read as drift."""
        vbook = VirtualBook(tracking_store)
        vbook.reconcile_pending_orders = AsyncMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("db unavailable")
        )
        broker = mock_alpaca_client()
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=True,
        )
        broker.get_positions.assert_not_awaited()


class TestOrderGoneAtTheBroker:
    """An order the broker answers 404 for (a paper account reset drops every
    order) reads as canceled once past the read-lag grace."""

    @pytest.mark.parametrize(
        ("grace", "status"),
        [(timedelta(0), "canceled"), (None, "submitted")],
        ids=["after-grace", "within-grace"],
    )
    async def test_404_reads_as_canceled_after_the_grace(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        grace: timedelta | None,
        status: str,
    ) -> None:
        from printer.brokers.alpaca.client import AlpacaAPIError
        from printer.support import retry

        if grace is not None:
            monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", grace)
        await tracking_store.create_session("s1", "test-strategy", "noop", "m")
        await tracking_store.record_session_order(
            order_id="gone",
            client_order_id="ptr-gone",
            session_id="s1",
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("100"),
        )
        reserved = {"AAPL": Decimal("1000")}
        assert await tracking_store.get_pending_buy_notional_by_symbol("s1") == reserved
        broker = mock_alpaca_client()
        broker.get_order.side_effect = AlpacaAPIError(404, "order not found")

        with structlog.testing.capture_logs() as logs:
            await reconcile_alpaca(
                vbook=VirtualBook(tracking_store),
                broker=broker,
                sessions={"s1": _session("s1")},
                settings=make_settings(),
                log=log,
                full=False,
            )

        row = await tracking_store.get_session_order("gone")
        assert row is not None and row.status == status
        still_reserved = reserved if status == "submitted" else {}
        assert await tracking_store.get_pending_buy_notional_by_symbol("s1") == still_reserved
        gone = [
            e["log_level"] for e in logs if e["event"] == "alpaca_order_gone_treating_as_canceled"
        ]
        # It releases the order's reservation, so it is worth a look.
        assert gone == (["warning"] if status == "canceled" else [])


class TestReconcileSettlement:
    """A working buy ``o1`` the broker reports on, across passes."""

    _FILLED = _order(filled_qty="10", limit_price="100").model_copy(
        update={"status": OrderStatus.FILLED, "filled_avg_price": Decimal("100")}
    )

    async def _seed(self, tracking_store: TrackingStore, status: str = "accepted") -> VirtualBook:
        vbook = VirtualBook(tracking_store)
        await vbook.record_order(
            "o1", "ptr-abc12345-x", "s1", "test-strategy", "AAPL", OrderSide.BUY, Decimal("10"),
            order_type="limit", limit_price=Decimal("100"), status=status,
        )  # fmt: skip
        return vbook

    async def _reconcile_pass(self, vbook: VirtualBook, *reported: Order) -> None:
        broker = mock_alpaca_client()
        broker.get_orders_since.return_value = list(reported)
        await reconcile_alpaca(
            vbook=vbook,
            broker=broker,
            sessions={"s1": _session("s1")},
            settings=make_settings(),
            log=log,
            full=False,
        )

    async def _assert_pending(self, tracking_store: TrackingStore) -> None:
        pending = await tracking_store.get_pending_session_orders(session_id="s1")
        assert [o.order_id for o in pending] == ["o1"]

    async def _assert_settled(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        row = await tracking_store.get_session_order("o1")
        assert row is not None
        assert (row.status, row.filled_qty) == ("filled", Decimal("10"))
        pos = await vbook.get_position("s1", "AAPL")
        assert pos is not None and pos.qty == Decimal("10")

    @pytest.mark.parametrize("failing", ["record_fill_atomic", "update_session_order"])
    async def test_failed_write_leaves_an_unbooked_fill_for_the_next_pass(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, failing: str
    ) -> None:
        """A failed fill or status write leaves a filled order pending, never
        terminal at zero filled, and the next pass settles it."""
        vbook = await self._seed(tracking_store)
        real = getattr(tracking_store, failing)
        calls = 0

        async def fail_once(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise sqlite3.OperationalError("disk I/O error")
            return await real(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(tracking_store, failing, fail_once)
            await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_pending(tracking_store)

        await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_settled(vbook, tracking_store)

    async def test_a_fill_reported_without_a_price_waits_for_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled order whose fill has no price yet stays pending, writing
        nothing while it waits, and settles on the pass that sees the price."""
        vbook = await self._seed(tracking_store)
        unpriced = self._FILLED.model_copy(update={"filled_avg_price": None})

        async def versions() -> int:
            return await tracking_store._count(
                "SELECT COUNT(*) FROM order_versions WHERE order_id = 'o1'", ()
            )

        await self._reconcile_pass(vbook, unpriced)
        held = await versions()
        await self._reconcile_pass(vbook, unpriced)
        await self._assert_pending(tracking_store)
        assert await versions() == held

        await self._reconcile_pass(vbook, self._FILLED)
        await self._assert_settled(vbook, tracking_store)

    async def test_a_replaced_order_fill_without_a_price_waits_for_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """A replaced order the broker reports part filled with no price stays
        unchecked, and its fill books on the pass that sees the price."""
        vbook = await self._seed(tracking_store)
        original = await tracking_store.get_session_order("o1")
        assert original is not None
        await vbook.record_replacement(
            original, "o2", "ptr-abc12345-y", qty=Decimal("10"), order_type="limit",
            limit_price=Decimal("101"), stop_price=None, trail_percent=None, time_in_force="day",
            expires_at=None, extended_hours=False, cycle_id=None, risk_price=None,
            filled_qty=Decimal("0"), filled_avg_price=None, total_fees=Decimal("0"),
        )  # fmt: skip
        unpriced = _order("o1", filled_qty="4", limit_price="100").model_copy(
            update={"status": OrderStatus.REPLACED}
        )
        working = _order("o2", limit_price="101", client_order_id="ptr-abc12345-y")

        async def checked() -> int:
            row = await tracking_store.get_session_order("o1")
            assert row is not None
            return row.replacement_fill_checked

        await self._reconcile_pass(vbook, unpriced, working)
        assert await checked() == 0
        assert await vbook.get_position("s1", "AAPL") is None

        priced = unpriced.model_copy(update={"filled_avg_price": Decimal("100")})
        await self._reconcile_pass(vbook, priced, working)
        assert await checked() == 1
        pos = await vbook.get_position("s1", "AAPL")
        assert pos is not None and pos.qty == Decimal("4")

    @pytest.mark.parametrize("read_status", ["accepted", "new"])
    async def test_a_cancel_landing_mid_pass_is_not_reverted(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, read_status: str
    ) -> None:
        """The agent's cancel, written after the pass read the order, outranks the
        pass's older broker report, whether or not that report changed the status."""
        vbook = await self._seed(tracking_store, read_status)
        read_pending = tracking_store.get_pending_session_orders

        async def read_then_cancel(*args: Any, **kwargs: Any) -> list[OrderLog]:
            rows = await read_pending(*args, **kwargs)
            await vbook.record_confirmed_cancel(rows[0], Decimal("10"))
            return rows

        monkeypatch.setattr(tracking_store, "get_pending_session_orders", read_then_cancel)
        stale = _order().model_copy(update={"status": OrderStatus.ACCEPTED})
        await self._reconcile_pass(vbook, stale)

        row = await tracking_store.get_session_order("o1")
        assert row is not None and row.status == "canceled"


class TestBuildOrphanBrokerInfos:
    def test_stock_order_passes_through(self) -> None:
        infos = _build_orphan_broker_infos([_order(limit_price="101.50")])
        assert len(infos) == 1
        assert infos[0].symbol == "AAPL"
        assert str(infos[0].limit_price) == "101.50"
        assert infos[0].order_class == "simple"
        assert infos[0].spread_group_id is None

    def test_single_leg_option_prices_scale_to_premium_notional(self) -> None:
        infos = _build_orphan_broker_infos(
            [_order(symbol=_LIVE_CALL, limit_price="2.50", stop_price="1.25")]
        )
        # Per-contract, at the scale the order row stores.
        assert str(infos[0].limit_price) == "250.00"
        assert str(infos[0].stop_price) == "125.00"

    def test_mleg_parent_expands_into_legs(self) -> None:
        legs = [
            _order("leg1", _LIVE_CALL, OrderSide.BUY, client_order_id="broker-uuid-1"),
            _order("leg2", _EXPIRED_CALL, OrderSide.SELL, client_order_id="broker-uuid-2"),
        ]
        parent = _order(
            "parent1",
            symbol=None,
            side=None,
            order_class=OrderClass.MLEG,
            client_order_id="ptr-abc12345-spread",
            legs=legs,
        )
        infos = _build_orphan_broker_infos([parent])
        assert [i.order_id for i in infos] == ["leg1", "leg2"]
        # Legs inherit the parent's session-prefixed id; broker leg UUIDs don't carry it.
        assert all(i.client_order_id == "ptr-abc12345-spread" for i in infos)
        assert all(i.spread_group_id == "parent1" for i in infos)
        assert all(i.limit_price is None for i in infos)
        assert all(i.order_class == "mleg" for i in infos)

    def test_mleg_parent_without_legs_is_skipped(self) -> None:
        parent = _order("p", symbol=None, side=None, order_class=OrderClass.MLEG, legs=None)
        assert _build_orphan_broker_infos([parent]) == []


def _patched_market_data(bars: list[Bar]) -> Any:
    """Patch the reconcile module's MarketDataClient with a canned get_bars."""
    client = AsyncMock()
    client.get_bars.return_value = bars
    cm = MagicMock()
    cm.return_value.__aenter__ = AsyncMock(return_value=client)
    cm.return_value.__aexit__ = AsyncMock(return_value=False)
    return patch("printer.brokers.alpaca.reconcile.MarketDataClient", cm)


class TestSettleExpiredOptions:
    async def _seed_option(
        self, store: TrackingStore, symbol: str, qty: str = "2", entry: str = "500"
    ) -> str:
        sid = "opt-sess-1"
        await store.create_session(sid, "test-strategy", "noop", "m", market=MarketType.OPTIONS)
        await seed_position(store, sid, symbol, qty, entry, "0")
        return sid

    async def test_unexpired_position_untouched(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _LIVE_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(vbook, make_settings(), {}, log)
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")

    async def test_broker_still_holding_defers_settlement(
        self, tracking_store: TrackingStore
    ) -> None:
        """Overnight expiry processing in flight — never front-run the broker."""
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(
                vbook, make_settings(), {_EXPIRED_CALL: Decimal("2")}, log
            )
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")

    async def test_expired_itm_settles_at_intrinsic(self, tracking_store: TrackingStore) -> None:
        """Strike 200, close 208 → $8/share intrinsic → $800/contract settlement."""
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL, qty="2", entry="500")
        bar = Bar(
            symbol="AAPL",
            timestamp=datetime(2025, 7, 10, 20, 0, tzinfo=UTC),
            open=Decimal("205"),
            high=Decimal("209"),
            low=Decimal("204"),
            close=Decimal("208"),
            volume=Decimal("1000"),
        )
        with _patched_market_data([bar]):
            await _settle_expired_options(vbook, make_settings(), {}, log)
        assert await vbook.get_positions(sid) == []
        realized = await vbook.get_total_realized_pnl(sid)
        assert realized == Decimal("600")  # (800 - 500) * 2

    async def test_expired_otm_settles_worthless(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL, qty="1", entry="300")
        bar = Bar(
            symbol="AAPL",
            timestamp=datetime(2025, 7, 10, 20, 0, tzinfo=UTC),
            open=Decimal("195"),
            high=Decimal("199"),
            low=Decimal("194"),
            close=Decimal("198"),
            volume=Decimal("1000"),
        )
        with _patched_market_data([bar]):
            await _settle_expired_options(vbook, make_settings(), {}, log)
        assert await vbook.get_positions(sid) == []
        realized = await vbook.get_total_realized_pnl(sid)
        assert realized == Decimal("-300")

    async def test_no_usable_bar_retries_next_pass(self, tracking_store: TrackingStore) -> None:
        vbook = VirtualBook(tracking_store)
        sid = await self._seed_option(tracking_store, _EXPIRED_CALL)
        with _patched_market_data([]):
            await _settle_expired_options(vbook, make_settings(), {}, log)
        positions = await vbook.get_positions(sid)
        assert positions and positions[0].qty == Decimal("2")


@pytest.mark.usefixtures("drift_clock")
class TestAlpacaDriftAlerts:
    """Drift alerts once persistent, and reconcile never trades on it."""

    async def _run_drift(self, vbook: VirtualBook, broker: AsyncMock, *, passes: int) -> MagicMock:
        alerts = MagicMock()
        for _ in range(passes):
            await _reconcile_alpaca_drift(vbook, broker, make_settings(), log, alert_manager=alerts)
        return alerts

    async def test_first_sighting_does_not_alert(self, tracking_store: TrackingStore) -> None:
        broker = mock_alpaca_client()
        broker.get_positions.return_value = [_position("AAPL", "5")]
        alerts = await self._run_drift(VirtualBook(tracking_store), broker, passes=1)
        alerts.send_nowait.assert_not_called()

    @pytest.mark.parametrize("symbol", ["AAPL", "BTC/USD", _LIVE_CALL])
    async def test_persistent_unclaimed_drift_alerts_without_trading(
        self, tracking_store: TrackingStore, symbol: str
    ) -> None:
        """No session claims the position: the operator is alerted, and nothing
        is closed or canceled."""
        broker = mock_alpaca_client()
        broker.get_positions.return_value = [_position(symbol, "5")]
        alerts = await self._run_drift(VirtualBook(tracking_store), broker, passes=2)
        events = [c.args[0] for c in alerts.send_nowait.call_args_list]
        assert events == [AlertEvent.POSITION_DRIFT_DETECTED]
        broker.close_position.assert_not_awaited()
        broker.cancel_order.assert_not_awaited()
        broker.submit_order.assert_not_awaited()
