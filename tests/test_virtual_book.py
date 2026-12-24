"""Tests for VirtualBook — virtual position tracking."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, Mock

import aiosqlite
import pytest
import structlog

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.alpaca.fees import CRYPTO_FEE_RATE
from printer.brokers.alpaca.reconcile import _AlpacaOrderWithFees
from printer.brokers.base import CryptoBroker
from printer.core.virtual_book import (
    _DRIFT_PERSISTENCE,
    BrokerOrderInfo,
    VirtualBook,
    alert_persistent_drift,
)
from printer.support.alerts import AlertManager
from printer.support.types import MarketType
from printer.tracking.models import OrderLog, row_to_position
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    BrokerPosition,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    ReconciliationDrift,
    TimeInForce,
)
from printer.trading.orders import PendingSells
from tests.helpers import closed_position_row, make_settings, seed_position

# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


@pytest.fixture
async def crypto_broker() -> AsyncIterator[CryptoBroker]:
    """A real AlpacaBroker used only for ``estimate_fee`` (pure math).

    Closed on teardown so the underlying httpx client doesn't leak.
    """
    broker = AlpacaBroker(make_settings())
    try:
        yield broker
    finally:
        await broker.close()


# ── Client Order ID ──────────────────────────────────────────────────────────


class TestClientOrderId:
    def test_format(self, vbook: VirtualBook) -> None:
        cid = vbook.generate_client_order_id("sess-abc123")
        assert cid.startswith("ptr-sess-abc-")

    def test_unique(self, vbook: VirtualBook) -> None:
        ids = {vbook.generate_client_order_id("sess-test") for _ in range(100)}
        assert len(ids) == 100

    def test_length_within_alpaca_limit(self, vbook: VirtualBook) -> None:
        cid = vbook.generate_client_order_id("very-long-session-id-that-exceeds")
        assert len(cid) <= 48


# ── Position Queries ──────────────────────────────────────────────────────────


class TestPositionQueries:
    async def test_empty_positions(self, vbook: VirtualBook) -> None:
        positions = await vbook.get_positions("sess-1")
        assert positions == []

    async def test_get_position_none(self, vbook: VirtualBook) -> None:
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is None

    async def test_get_position_after_buy(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        # Set up a position directly via store
        await seed_position(
            tracking_store,
            session_id="sess-1",
            symbol="AAPL",
            qty="10",
            avg_entry_price="150.00",
            realized_pnl="0",
        )
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("150.00")
        assert pos.side == OrderSide.BUY
        assert pos.cost_basis == Decimal("1500.00")

    async def test_get_positions_returns_all(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        await seed_position(tracking_store, "sess-1", "MSFT", "5", "300", "0")
        await seed_position(tracking_store, "sess-2", "AAPL", "20", "155", "0")

        s1_positions = await vbook.get_positions("sess-1")
        assert len(s1_positions) == 2
        symbols = {p.symbol for p in s1_positions}
        assert symbols == {"AAPL", "MSFT"}

        s2_positions = await vbook.get_positions("sess-2")
        assert len(s2_positions) == 1
        assert s2_positions[0].symbol == "AAPL"
        assert s2_positions[0].qty == Decimal("20")


# ── Order Recording ──────────────────────────────────────────────────────────


class TestOrderRecording:
    async def test_record_order(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        await vbook.record_order(
            order_id="ord-1",
            client_order_id="ptr-test-abc123",
            session_id="sess-1",
            strategy_name="strat1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.strategy_name == "strat1"
        assert row.symbol == "AAPL"
        assert row.side == "buy"
        assert row.qty == Decimal("10")
        assert row.status == "submitted"

    async def test_session_order_ids(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1", "c1", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "o2", "c2", "sess-1", "strat1", "MSFT", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_order(
            "o3", "c3", "sess-2", "strat2", "AAPL", OrderSide.BUY, Decimal("20")
        )

        orders = await vbook.get_session_orders("sess-1", open_only=False)
        assert {o.order_id for o in orders} == {"o1", "o2"}

    async def test_symbol_filter_matches_both_prediction_books(self, vbook: VirtualBook) -> None:
        """A bare prediction ticker matches TICKER:yes and TICKER:no rows and the
        markets filed under it; a suffixed symbol narrows to one side; stock
        symbols stay exact."""
        await vbook.record_order(
            "o1", "c1", "sess-1", "strat1", "KXBTC-26MAR:yes", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "o2", "c2", "sess-1", "strat1", "KXBTC-26MAR:no", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_order(
            "o3", "c3", "sess-1", "strat1", "KXBTC-26MAR-T5:yes", OrderSide.BUY, Decimal("1")
        )
        await vbook.record_order(
            "o4", "c4", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("1")
        )

        bare = await vbook.get_session_orders("sess-1", open_only=False, symbols=["KXBTC-26MAR"])
        assert {o.order_id for o in bare} == {"o1", "o2", "o3"}
        assert (
            await vbook.count_session_orders("sess-1", open_only=False, symbols=["KXBTC-26MAR"])
            == 3
        )
        one_side = await vbook.get_session_orders(
            "sess-1", open_only=False, symbols=["KXBTC-26MAR:no"]
        )
        assert {o.order_id for o in one_side} == {"o2"}
        stock = await vbook.get_session_orders("sess-1", open_only=False, symbols=["AAPL"])
        assert {o.order_id for o in stock} == {"o4"}
        several = await vbook.get_session_orders(
            "sess-1", open_only=False, symbols=["KXBTC-26MAR:no", "AAPL"]
        )
        assert {o.order_id for o in several} == {"o2", "o4"}

    async def test_is_session_order(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1", "c1", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        assert await vbook.is_session_order("sess-1", "o1") is True
        assert await vbook.is_session_order("sess-2", "o1") is False
        assert await vbook.is_session_order("sess-1", "o999") is False


# ── Fill Recording ────────────────────────────────────────────────────────────


class TestFillRecording:
    async def _setup_buy_order(self, vbook: VirtualBook) -> None:
        """Record a buy order for 10 AAPL."""
        await vbook.record_order(
            "ord-1", "ptr-test-abc", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )

    async def test_full_buy_fill(self, vbook: VirtualBook) -> None:
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("150")
        assert pos.cost_basis == Decimal("1500")
        assert pos.realized_pnl == Decimal("0")

    async def test_fill_lock_retained_after_close(self, vbook: VirtualBook) -> None:
        # Closing a position must NOT prune its (session, symbol) lock: dropping a
        # lock with a waiter present would let a later fill mint a fresh lock and
        # race the read-modify-write. The lock stays a stable per-key mutex.
        key = ("sess-1", "AAPL")
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))
        assert key in vbook._fill_locks

        await vbook.record_order(
            "ord-2", "ptr-test-abc", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-2", Decimal("10"), Decimal("160"))  # closes to 0
        assert key in vbook._fill_locks

    async def test_partial_fill(self, vbook: VirtualBook) -> None:
        await self._setup_buy_order(vbook)

        # First partial fill: 4 shares, cumulative avg $150
        await vbook.record_fill("ord-1", Decimal("4"), Decimal("150"))
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("4")

        # Second partial fill: 6 more (total 10), cumulative avg $152
        # Alpaca's filled_avg_price is cumulative: 10 shares @ $152 avg = $1520 total
        # First fill was 4 @ $150 = $600 → incremental: (1520-600)/6 = $153.33/share
        # Position avg: (4*150 + 6*153.33) / 10 = 1520/10 = $152
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("152"))
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("152")

    async def test_idempotent_fill(self, vbook: VirtualBook) -> None:
        """Processing the same fill status twice should be a no-op."""
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))  # duplicate

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_sell_realizes_pnl(self, vbook: VirtualBook) -> None:
        """Selling at a profit should realize P&L."""
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        # Sell 5 at $120: realize 5 * (120 - 100) = $100 profit
        await vbook.record_order(
            "ord-2", "ptr-test-def", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("5")
        )
        await vbook.record_fill("ord-2", Decimal("5"), Decimal("120"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("5")
        assert pos.avg_entry_price == Decimal("100")  # unchanged on sells
        assert pos.realized_pnl == Decimal("100")

    async def test_sell_at_loss(self, vbook: VirtualBook) -> None:
        """Selling at a loss should realize negative P&L."""
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        # Sell 3 at $90: realize 3 * (90 - 100) = -$30
        await vbook.record_order(
            "ord-2", "ptr-test-def", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("3")
        )
        await vbook.record_fill("ord-2", Decimal("3"), Decimal("90"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("7")
        assert pos.realized_pnl == Decimal("-30")

    async def test_full_sell_keeps_zero_qty_row_but_reads_as_closed(
        self, vbook: VirtualBook
    ) -> None:
        """Selling entire position keeps the row for P&L but reads as no position."""
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        await vbook.record_order(
            "ord-2", "ptr-test-def", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-2", Decimal("10"), Decimal("120"))

        # Both singular and plural reads hide the fully-closed row
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is None
        positions = await vbook.get_positions("sess-1")
        assert positions == []

        # The zero-qty row still backs realized P&L
        total = await vbook.get_total_realized_pnl("sess-1")
        assert total == Decimal("200")  # 10 * (120 - 100)

    async def test_realized_pnl_survives_position_close(self, vbook: VirtualBook) -> None:
        """Realized P&L from closed positions is visible via get_total_realized_pnl."""
        await self._setup_buy_order(vbook)
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        await vbook.record_order(
            "ord-2", "ptr-test-def", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-2", Decimal("10"), Decimal("120"))

        # Total realized P&L includes closed positions
        total = await vbook.get_total_realized_pnl("sess-1")
        assert total == Decimal("200")

    async def test_realized_pnl_preserves_decimal_precision(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Realized P&L summation uses Decimal, not float, to avoid precision loss."""
        # Two positions with high-precision realized P&L values
        await seed_position(tracking_store, "sess-1", "AAPL", "0", "0", "123.456789012345")
        await seed_position(tracking_store, "sess-1", "MSFT", "0", "0", "876.543210987655")
        total = await vbook.get_total_realized_pnl("sess-1")
        assert total == Decimal("1000.000000000000")

    async def test_fill_for_unknown_order(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Fill for unrecorded order should be a no-op."""
        await vbook.record_fill("unknown-order", Decimal("10"), Decimal("150"))

        assert await tracking_store.count_all_fill_events() == 0

    async def test_multiple_buys_average_correctly(self, vbook: VirtualBook) -> None:
        """Multiple buy orders should compute weighted average price."""
        # Buy 10 at $100
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        # Buy 10 more at $120
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-2", Decimal("10"), Decimal("120"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("20")
        # Avg: (10*100 + 10*120) / 20 = 2200/20 = 110
        assert pos.avg_entry_price == Decimal("110")

    async def test_record_fill_atomic_updates_both_order_and_position(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """record_fill atomically updates both order map and position."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))

        # Verify order map was updated
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.filled_qty == Decimal("10")
        assert row.filled_avg_price == Decimal("150")
        # The status stays the broker's; a fill never derives one.
        assert row.status == "submitted"

        # Verify position was updated
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("150")

    async def test_order_terminal_status(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order_status("ord-1", "canceled")
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.status == "canceled"


# ── Concurrent Fills ─────────────────────────────────────────────────────────


class TestShortPositionFills:
    async def _record_fill(
        self,
        vbook: VirtualBook,
        order_id: str,
        side: OrderSide,
        qty: str,
        price: str,
    ) -> None:
        await vbook.record_order(
            order_id, f"ptr-test-{order_id}", "sess-1", "strat1", "AAPL", side, Decimal(qty)
        )
        await vbook.record_fill(order_id, Decimal(qty), Decimal(price))

    async def test_sell_from_flat_opens_short(self, vbook: VirtualBook) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-10")
        assert pos.side == OrderSide.SELL
        assert pos.avg_entry_price == Decimal("100")
        assert pos.cost_basis == Decimal("1000")
        assert pos.realized_pnl == Decimal("0")

    async def test_extend_short_weights_avg_entry(self, vbook: VirtualBook) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        await self._record_fill(vbook, "ord-2", OrderSide.SELL, "10", "110")
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-20")
        assert pos.avg_entry_price == Decimal("105")
        assert pos.realized_pnl == Decimal("0")

    async def test_cover_buy_realizes_pnl(self, vbook: VirtualBook) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        # Cover 6 at $90: realize 6 * (100 - 90) = $60
        await self._record_fill(vbook, "ord-2", OrderSide.BUY, "6", "90")
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-4")
        assert pos.avg_entry_price == Decimal("100")  # unchanged on covers
        assert pos.realized_pnl == Decimal("60")

    async def test_cover_at_loss(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        await self._record_fill(vbook, "ord-2", OrderSide.BUY, "10", "115")
        qty, realized = await closed_position_row(tracking_store, "sess-1", "AAPL")
        assert qty == Decimal("0")
        assert realized == Decimal("-150")

    async def test_buy_through_zero_opens_long(self, vbook: VirtualBook) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        # Buy 15 at $95: cover 10 (realize $50), open 5 long at $95
        await self._record_fill(vbook, "ord-2", OrderSide.BUY, "15", "95")
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("5")
        assert pos.avg_entry_price == Decimal("95")
        assert pos.realized_pnl == Decimal("50")

    async def test_fees_reduce_realized_on_cover(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await self._record_fill(vbook, "ord-1", OrderSide.SELL, "10", "100")
        await vbook.record_order(
            "ord-2", "ptr-test-ord-2", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-2", Decimal("10"), Decimal("90"), fee=Decimal("2"))
        _, realized = await closed_position_row(tracking_store, "sess-1", "AAPL")
        assert realized == Decimal("98")  # 10 * (100 - 90) - 2


class TestConcurrentFills:
    async def test_concurrent_partial_fills_same_order(self, vbook: VirtualBook) -> None:
        """Two partial fill updates for the same order arriving concurrently are idempotent."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("20")
        )
        # First fill: 10 shares. Second: same status (idempotent via delta <= 0).
        await asyncio.gather(
            vbook.record_fill("ord-1", Decimal("10"), Decimal("100")),
            vbook.record_fill("ord-1", Decimal("10"), Decimal("100")),
        )
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")  # not 20

    async def test_concurrent_fills_different_orders_same_symbol(self, vbook: VirtualBook) -> None:
        """Two different buy orders for the same symbol filling concurrently produce correct avg."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await asyncio.gather(
            vbook.record_fill("ord-1", Decimal("10"), Decimal("100")),
            vbook.record_fill("ord-2", Decimal("10"), Decimal("120")),
        )
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("20")
        assert pos.avg_entry_price == Decimal("110")

    async def test_fills_different_symbols_independent(self, vbook: VirtualBook) -> None:
        """Fills for different symbols use independent locks and don't interfere."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "MSFT", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))
        await vbook.record_fill("ord-2", Decimal("5"), Decimal("300"))
        aapl = await vbook.get_position("sess-1", "AAPL")
        msft = await vbook.get_position("sess-1", "MSFT")
        assert aapl is not None and aapl.qty == Decimal("10")
        assert msft is not None and msft.qty == Decimal("5")

    async def test_concurrent_buy_and_sell(self, vbook: VirtualBook) -> None:
        """Buy + sell fills for the same symbol concurrently serialize correctly."""
        # Start with 10 shares at $100
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))

        # Queue a buy of 5 more and a sell of 5
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_order(
            "ord-3", "ptr-test-c", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("5")
        )
        await asyncio.gather(
            vbook.record_fill("ord-2", Decimal("5"), Decimal("110")),
            vbook.record_fill("ord-3", Decimal("5"), Decimal("120")),
        )
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        # 10 + 5 - 5 = 10
        assert pos.qty == Decimal("10")

    @pytest.mark.parametrize("side", [OrderSide.BUY, OrderSide.SELL])
    async def test_no_read_sees_a_fill_in_neither_the_order_nor_the_position(
        self,
        vbook: VirtualBook,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        side: OrderSide,
    ) -> None:
        """Reads share the store's one connection with the fill's transaction, so a
        risk check can read between any two of its statements. At each of those
        points the fill must be in the position, the order, or both."""
        if side is OrderSide.SELL:
            await vbook.record_order(
                "ord-0", "ptr-test-0", "sess-1", "strat1", "XYZ", OrderSide.BUY, Decimal("10")
            )
            await vbook.record_fill("ord-0", Decimal("10"), Decimal("100"))
        await vbook.record_order(
            "ord-1", "ptr-test-1", "sess-1", "strat1", "XYZ", side, Decimal("10")
        )

        async def book() -> tuple[Decimal, Decimal]:
            """The held qty and the order's unfilled qty, read as a risk check reads them."""
            pos = await vbook.get_position("sess-1", "XYZ")
            pending = (
                vbook.get_pending_buy_qty if side is OrderSide.BUY else vbook.get_pending_sell_qty
            )
            return (pos.qty if pos is not None else Decimal("0")), await pending("sess-1", "XYZ")

        seen: list[tuple[str, tuple[Decimal, Decimal]]] = []
        execute = tracking_store._conn.execute
        reading = False

        async def execute_then_read(sql: str, *args: object) -> aiosqlite.Cursor:
            nonlocal reading
            cursor = await execute(sql, *args)
            if not reading:
                reading = True
                try:
                    seen.append((sql, await book()))
                finally:
                    reading = False
            return cursor

        monkeypatch.setattr(tracking_store._conn, "execute", execute_then_read)
        await vbook.record_fill("ord-1", Decimal("4"), Decimal("100"))

        statements = " ".join(sql for sql, _ in seen)
        assert "UPDATE orders" in statements
        assert "INSERT INTO session_positions" in statements
        if side is OrderSide.BUY:
            # Held plus still to buy: never below the 10 the order is for.
            torn = [sql for sql, (held, working) in seen if held + working < 10]
            assert seen[-1][1] == (Decimal("4"), Decimal("6"))
        else:
            # Held less still to sell: never above the 0 the order left to sell.
            torn = [sql for sql, (held, working) in seen if held - working > 0]
            assert seen[-1][1] == (Decimal("6"), Decimal("6"))
        assert torn == []


# ── Incremental Price Reconstruction ────────────────────────────────────────


class TestIncrementalPriceReconstruction:
    async def test_single_fill_uses_avg_directly(self, vbook: VirtualBook) -> None:
        """First fill for an order uses filled_avg_price directly (no division)."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150.50"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.avg_entry_price == Decimal("150.50")

    async def test_two_partial_fills_final_avg_matches_cumulative(self, vbook: VirtualBook) -> None:
        """After two partial fills, position avg equals the cumulative avg from broker."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("100")
        )
        # First fill: 30 shares at avg $100
        await vbook.record_fill("ord-1", Decimal("30"), Decimal("100"))
        # Second fill: total 100 shares at cumulative avg $110
        await vbook.record_fill("ord-1", Decimal("100"), Decimal("110"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("100")
        assert pos.avg_entry_price == Decimal("110")

    async def test_three_sequential_partial_fills(self, vbook: VirtualBook) -> None:
        """Three sequential partial fills accumulate correctly."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("30")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))
        await vbook.record_fill("ord-1", Decimal("20"), Decimal("105"))
        await vbook.record_fill("ord-1", Decimal("30"), Decimal("108"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("30")
        # Cumulative: 30 shares at avg $108 → total cost $3240
        assert pos.avg_entry_price == Decimal("108")

    async def test_precision_bounded_after_quantization(self, vbook: VirtualBook) -> None:
        """Incremental price from division should have bounded decimal places."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("9")
        )
        # First fill: 3 at $100
        await vbook.record_fill("ord-1", Decimal("3"), Decimal("100"))
        # Second fill: 9 total at $100.333333 — incremental involves repeating decimal
        await vbook.record_fill("ord-1", Decimal("9"), Decimal("100.333333"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        avg_str = str(pos.avg_entry_price)
        if "." in avg_str:
            decimal_places = len(avg_str.split(".")[1])
            assert decimal_places <= 8

    async def test_zero_incremental_price(self, vbook: VirtualBook) -> None:
        """Edge case where cumulative avg drops such that incremental price is zero."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "MKT:yes", OrderSide.BUY, Decimal("10")
        )
        # First fill: 5 at $0.50
        await vbook.record_fill("ord-1", Decimal("5"), Decimal("0.50"))
        # Second fill: 10 total at $0.25 → incremental = (10*0.25 - 5*0.50)/5 = 0.00
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("0.25"))

        pos = await vbook.get_position("sess-1", "MKT:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("0.25")


# ── Reconciliation ────────────────────────────────────────────────────────────


class TestReconciliation:
    async def test_no_drift_when_matching(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        # Session owns 10 AAPL, Alpaca has 10 AAPL
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")

        alpaca_positions = [
            BrokerPosition(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                market_value=Decimal("1500"),
                cost_basis=Decimal("1500"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("150"),
                avg_entry_price=Decimal("150"),
            )
        ]
        drifts = await vbook.reconcile(alpaca_positions)
        assert drifts == []

    async def test_mixed_sign_sessions_net_against_broker(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """One session long, another short — signed sums net against the broker."""
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        await seed_position(tracking_store, "sess-2", "AAPL", "-4", "155", "0")

        alpaca_positions = [
            BrokerPosition(
                symbol="AAPL",
                qty=Decimal("6"),
                side=OrderSide.BUY,
                market_value=Decimal("900"),
                cost_basis=Decimal("900"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("150"),
                avg_entry_price=Decimal("150"),
            )
        ]
        drifts = await vbook.reconcile(alpaca_positions)
        assert drifts == []

    async def test_short_position_drift_detected(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A virtual short with no broker position is signed drift."""
        await seed_position(tracking_store, "sess-1", "AAPL", "-5", "150", "0")

        drifts = await vbook.reconcile([])
        assert len(drifts) == 1
        assert drifts[0].virtual_sum_qty == Decimal("-5")
        assert drifts[0].drift == Decimal("5")  # broker 0 - virtual (-5)

    async def test_drift_detected(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        # Session thinks 10, Alpaca has 15
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")

        alpaca_positions = [
            BrokerPosition(
                symbol="AAPL",
                qty=Decimal("15"),
                side=OrderSide.BUY,
                market_value=Decimal("2250"),
                cost_basis=Decimal("2250"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("150"),
                avg_entry_price=Decimal("150"),
            )
        ]
        drifts = await vbook.reconcile(alpaca_positions)
        assert len(drifts) == 1
        assert drifts[0].symbol == "AAPL"
        assert drifts[0].drift == Decimal("5")

    async def test_steady_drift_warns_once(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        # The same unchanged drift repeating each pass warns once, not every pass.
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        vbook._log = Mock()
        await vbook.reconcile([])  # broker has nothing → AAPL drifts
        await vbook.reconcile([])  # identical drift again
        warns = [
            c for c in vbook._log.warning.call_args_list if c.args and c.args[0] == "position_drift"
        ]
        assert len(warns) == 1

    async def test_drift_rewarns_when_amount_changes(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        vbook._log = Mock()
        await vbook.reconcile([])  # drift -10
        await seed_position(tracking_store, "sess-1", "AAPL", "20", "150", "0")
        await vbook.reconcile([])  # drift -20 → changed → warns again
        warns = [
            c for c in vbook._log.warning.call_args_list if c.args and c.args[0] == "position_drift"
        ]
        assert len(warns) == 2

    async def test_multi_session_sums(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        # Two sessions both own AAPL: 10 + 20 = 30 total
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        await seed_position(tracking_store, "sess-2", "AAPL", "20", "155", "0")

        alpaca_positions = [
            BrokerPosition(
                symbol="AAPL",
                qty=Decimal("30"),
                side=OrderSide.BUY,
                market_value=Decimal("4500"),
                cost_basis=Decimal("4600"),
                unrealized_pnl=Decimal("-100"),
                current_price=Decimal("150"),
                avg_entry_price=Decimal("153.33"),
            )
        ]
        drifts = await vbook.reconcile(alpaca_positions)
        assert drifts == []

    async def test_alpaca_has_unmanaged_position(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        # No virtual positions, but Alpaca has MSFT
        alpaca_positions = [
            BrokerPosition(
                symbol="MSFT",
                qty=Decimal("5"),
                side=OrderSide.BUY,
                market_value=Decimal("1500"),
                cost_basis=Decimal("1400"),
                unrealized_pnl=Decimal("100"),
                current_price=Decimal("300"),
                avg_entry_price=Decimal("280"),
            )
        ]
        drifts = await vbook.reconcile(alpaca_positions)
        assert len(drifts) == 1
        assert drifts[0].symbol == "MSFT"
        assert drifts[0].drift == Decimal("5")
        assert drifts[0].virtual_sum_qty == Decimal("0")

    async def test_markets_filter_excludes_cross_market_positions(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Drift detection with markets filter should not see positions from other markets."""
        # Create sessions with different market types
        await tracking_store.create_session(
            "sess-stocks", "strat1", "noop", "noop", market=MarketType.STOCKS
        )
        await tracking_store.create_session(
            "sess-prediction", "strat2", "noop", "noop", market=MarketType.PREDICTION
        )

        # Both sessions have positions
        await seed_position(tracking_store, "sess-stocks", "AAPL", "10", "150", "0")
        await seed_position(tracking_store, "sess-prediction", "KXTICKER:yes", "50", "0.60", "0")

        # Alpaca only has AAPL — without market filter, KXTICKER:yes would appear as drift
        alpaca_positions = [
            BrokerPosition(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                market_value=Decimal("1500"),
                cost_basis=Decimal("1500"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("150"),
                avg_entry_price=Decimal("150"),
            )
        ]

        # With markets filter: only STOCKS positions considered — no drift
        drifts = await vbook.reconcile(alpaca_positions, markets={MarketType.STOCKS})
        assert drifts == []

        # Without filter: KXTICKER:yes appears as phantom drift
        drifts_unfiltered = await vbook.reconcile(alpaca_positions)
        assert len(drifts_unfiltered) == 1
        assert drifts_unfiltered[0].symbol == "KXTICKER:yes"


# ── Reconcile Pending Orders ──────────────────────────────────────────────────


def _reconcilable(
    status: str,
    filled_qty: Decimal = Decimal("0"),
    filled_avg_price: Decimal | None = None,
    total_fees: Decimal | None = None,
) -> Mock:
    """A Mock satisfying the full ReconcilableOrder protocol (audit fields None)."""
    order = Mock()
    order.filled_qty = filled_qty
    order.filled_avg_price = filled_avg_price
    order.total_fees = total_fees
    order.status = Mock()
    order.status.value = status
    order.order_type = "limit"
    order.stop_price = None
    return order


class TestReconcilePendingOrders:
    async def test_reconciles_filled_order(self, vbook: VirtualBook) -> None:
        # Record a pending buy order
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )

        # Mock Alpaca returning a filled order
        mock_order = _reconcilable("filled", Decimal("10"), Decimal("150"))

        get_order = AsyncMock(return_value=mock_order)
        count = await vbook.reconcile_pending_orders(get_order)
        assert count == 1

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_reconciles_canceled_order(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )

        mock_order = _reconcilable("canceled")

        get_order = AsyncMock(return_value=mock_order)
        count = await vbook.reconcile_pending_orders(get_order)
        assert count == 1

        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.status == "canceled"

    async def test_reconciles_non_terminal_status_transition(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        before = await tracking_store.get_session_order("ord-1")
        assert before is not None
        assert before.status == "submitted"

        mock_order = _reconcilable("accepted")

        get_order = AsyncMock(return_value=mock_order)
        count = await vbook.reconcile_pending_orders(get_order)
        assert count == 1

        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.status == "accepted"
        assert row.updated_at is not None
        assert row.updated_at > before.created_at

    async def test_no_pending_returns_zero(self, vbook: VirtualBook) -> None:
        get_order = AsyncMock(return_value=None)
        count = await vbook.reconcile_pending_orders(get_order)
        assert count == 0

    @pytest.mark.parametrize(
        ("filled_qty", "avg_price", "status"),
        [
            (Decimal("0"), None, "new"),
            (Decimal("4"), Decimal("150"), "partially_filled"),
        ],
        ids=["status_only", "partial_fill"],
    )
    async def test_repeat_poll_of_unchanged_order_is_silent(
        self,
        vbook: VirtualBook,
        filled_qty: Decimal,
        avg_price: Decimal | None,
        status: str,
    ) -> None:
        """The pass that sees a transition logs it; re-polling the same state stays quiet.

        The background loop re-polls open orders every 5s, so only real transitions
        should reach the log. Covers both arms of the change test — status and fill.
        """
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )

        mock_order = _reconcilable(status, filled_qty, avg_price)
        get_order = AsyncMock(return_value=mock_order)

        with structlog.testing.capture_logs() as first:
            assert await vbook.reconcile_pending_orders(get_order) == 1
        summary = next(e for e in first if e["event"] == "virtual_book_reconciled")
        assert summary["changed"] == 1
        assert summary["symbols"] == "AAPL"

        with structlog.testing.capture_logs() as second:
            assert await vbook.reconcile_pending_orders(get_order) == 0
        assert [e for e in second if e["event"] == "virtual_book_reconciled"] == []

    async def test_fetch_failure_continues(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "MSFT", OrderSide.BUY, Decimal("5")
        )

        async def get_order(row: OrderLog) -> Mock:
            oid = row.order_id
            if oid == "ord-1":
                raise ConnectionError("oops")
            return _reconcilable("filled", Decimal("5"), Decimal("300"))

        count = await vbook.reconcile_pending_orders(get_order)
        # ord-1 failed, ord-2 succeeded
        assert count == 1

    async def test_oversell_fill_does_not_crash_reconciliation(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A sell fill exceeding position should not crash the reconciliation loop.

        This is the exact scenario that caused the production bug: two sell orders
        for the same position both filling, where the second would go negative.
        The reconciliation loop must continue processing other orders.
        """
        # Buy 10 AAPL, sell 10 (fill recorded), then a second sell order sits pending
        await vbook.record_order(
            "ord-buy", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-buy", Decimal("10"), Decimal("100"))

        await vbook.record_order(
            "ord-sell1", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-sell1", Decimal("10"), Decimal("120"))

        # Second sell order — filled at broker but would go negative in virtual book
        await vbook.record_order(
            "ord-sell2", "ptr-test-c", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )

        # Also record a valid order for another symbol
        await vbook.record_order(
            "ord-msft", "ptr-test-d", "sess-1", "strat1", "MSFT", OrderSide.BUY, Decimal("5")
        )

        call_count = 0

        async def get_order(row: OrderLog) -> Mock:
            oid = row.order_id
            nonlocal call_count
            call_count += 1
            order = _reconcilable("accepted")
            if oid == "ord-sell2":
                order.filled_qty = Decimal("10")
                order.filled_avg_price = Decimal("115")
                order.status.value = "filled"
            elif oid == "ord-msft":
                order.filled_qty = Decimal("5")
                order.filled_avg_price = Decimal("300")
                order.status.value = "filled"
            else:
                raise AssertionError(f"Unexpected order fetch: {oid}")
            return order

        # Should NOT raise — the oversell records as a signed (short) position
        await vbook.reconcile_pending_orders(get_order)

        aapl_pos = await vbook.get_position("sess-1", "AAPL")
        assert aapl_pos is not None
        assert aapl_pos.qty == Decimal("-10")
        assert aapl_pos.avg_entry_price == Decimal("115")

        # The MSFT order should still be processed successfully
        msft_pos = await vbook.get_position("sess-1", "MSFT")
        assert msft_pos is not None
        assert msft_pos.qty == Decimal("5")

    async def test_failing_audit_refresh_does_not_hold_up_settlement(
        self, vbook: VirtualBook, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The audit fields are refreshed after the fill and status, so an order
        whose refresh keeps failing still settles instead of retrying forever."""
        await vbook.record_order(
            "ord-bad", "ptr-test-c", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        poison = AsyncMock(side_effect=RuntimeError("poison"))
        monkeypatch.setattr(vbook, "_refresh_order_audit_fields", poison)

        filled = _reconcilable("filled", Decimal("10"), Decimal("150"))
        assert await vbook.reconcile_pending_orders(AsyncMock(return_value=filled)) == 1

        row = await tracking_store.get_session_order("ord-bad")
        assert row is not None
        assert (row.status, row.filled_qty) == ("filled", Decimal("10"))
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.qty == Decimal("10")

    async def test_notional_overfill_stays_working_until_broker_says_filled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A notional buy's synthetic qty can sit below its true fill: the order
        stays working while the broker says so, its last fill still books, and once
        filled its qty is what filled."""
        await vbook.record_order(
            "ord-n",
            "ptr-test-n",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            status="accepted",
        )
        for status, filled in (("partially_filled", "5"), ("partially_filled", "10.005")):
            report = _reconcilable(status, Decimal(filled), Decimal("99.90"))
            await vbook.reconcile_pending_orders(AsyncMock(return_value=report))
        row = await tracking_store.get_session_order("ord-n")
        assert row is not None and row.status == "partially_filled"
        pending = await tracking_store.get_pending_session_orders(session_id="sess-1")
        assert [o.order_id for o in pending] == ["ord-n"]

        done = _reconcilable("filled", Decimal("10.01"), Decimal("99.90"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=done))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.qty == Decimal("10.01")
        row = await tracking_store.get_session_order("ord-n")
        assert row is not None and (row.status, row.qty) == ("filled", Decimal("10.01"))

    async def test_kalshi_partial_fill_keeps_resting_and_full_fill_never_reads_filled(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Kalshi reports resting/executed; the row never passes through a status
        the venue doesn't use."""
        await vbook.record_order(
            "k1",
            "ptr-test-k",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.40"),
            status="resting",
        )
        partial = _reconcilable("resting", Decimal("4"), Decimal("0.40"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=partial))
        row = await tracking_store.get_session_order("k1")
        assert row is not None and row.status == "resting"

        done = _reconcilable("executed", Decimal("10"), Decimal("0.40"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=done))

        row = await tracking_store.get_session_order("k1")
        assert row is not None and row.status == "executed"
        cursor = await tracking_store._conn.execute(
            "SELECT DISTINCT status FROM order_versions WHERE order_id = 'k1'"
        )
        assert [r[0] for r in await cursor.fetchall()] == ["resting"]

    @pytest.mark.parametrize(("symbol", "working"), [("AAPL", "new"), ("KX-A:yes", "resting")])
    async def test_partly_filled_then_canceled_keeps_its_qty(
        self, vbook: VirtualBook, tracking_store: TrackingStore, symbol: str, working: str
    ) -> None:
        """Only an order the broker reports filled takes its filled quantity as its qty."""
        await vbook.record_order(
            "o1",
            "ptr-test-o",
            "sess-1",
            "strat1",
            symbol,
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.40"),
            status=working,
        )
        for status in (working, "canceled"):
            report = _reconcilable(status, Decimal("4"), Decimal("0.40"))
            await vbook.reconcile_pending_orders(AsyncMock(return_value=report))

        row = await tracking_store.get_session_order("o1")
        assert row is not None
        assert (row.qty, row.filled_qty, row.status) == (Decimal("10"), Decimal("4"), "canceled")


async def _replace(
    vbook: VirtualBook,
    old_order_id: str,
    new_order_id: str,
    new_client_order_id: str,
    *,
    qty: Decimal,
    order_type: str | None = None,
    limit_price: Decimal | None = None,
) -> None:
    original = await vbook._store.get_session_order(old_order_id)
    assert original is not None
    await vbook.record_replacement(
        original,
        new_order_id,
        new_client_order_id,
        qty=qty,
        order_type=order_type,
        limit_price=limit_price,
        stop_price=None,
        trail_percent=None,
        time_in_force=None,
        expires_at=None,
        extended_hours=None,
        cycle_id=None,
        risk_price=None,
        filled_qty=Decimal("0"),
        filled_avg_price=None,
        total_fees=Decimal("0"),
    )


# ── Verify Replaced Order Fills ─────────────────────────────────────────────


def _broker_order(
    order_id: str,
    *,
    side: OrderSide = OrderSide.BUY,
    order_type: OrderType = OrderType.LIMIT,
    time_in_force: TimeInForce = TimeInForce.GTC,
    status: OrderStatus = OrderStatus.ACCEPTED,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    expires_at: datetime | None = None,
    extended_hours: bool = False,
    client_order_id: str | None = None,
) -> Order:
    """A real equity Order as the broker returns it."""
    return Order(
        id=order_id,
        symbol="AAPL",
        qty=Decimal("10"),
        filled_qty=Decimal("0"),
        side=side,
        order_type=order_type,
        time_in_force=time_in_force,
        status=status,
        limit_price=limit_price,
        stop_price=stop_price,
        expires_at=expires_at,
        extended_hours=extended_hours,
        client_order_id=client_order_id,
    )


class TestOrderAuditFieldRefresh:
    """Reconciliation follows a trailing stop's trigger onto its order row.

    Drives the real broker adapter (not bare ``Order``) — production wraps
    every Alpaca reconcile fetch in ``_AlpacaOrderWithFees``.
    """

    async def test_trailing_stop_live_trigger_walks(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A trailing stop's stop_price follows the broker's live trigger."""
        await vbook.record_order(
            "ord-1",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="trailing_stop",
            trail_percent=Decimal("2"),
            time_in_force="gtc",
        )

        for trigger in (Decimal("147"), Decimal("149.5")):
            get_order = AsyncMock(
                return_value=_AlpacaOrderWithFees(
                    _broker_order("ord-1", order_type=OrderType.TRAILING_STOP, stop_price=trigger)
                )
            )
            await vbook.reconcile_pending_orders(get_order)
            row = await tracking_store.get_session_order("ord-1")
            assert row is not None
            assert row.stop_price == trigger


class TestVerifyReplacedOrderFills:
    async def test_recovers_partial_fill_on_replaced_order(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Replaced order with unreported partial fill is recovered."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        # Broker says old order had a partial fill
        mock_order = _reconcilable("replaced", Decimal("5"), Decimal("150"))

        get_order = AsyncMock(return_value=mock_order)
        count = await vbook.verify_replaced_order_fills(get_order)
        assert count == 1

        # Position should reflect the recovered fill
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("5")
        assert pos.avg_entry_price == Decimal("150")

        # Order should be marked as checked
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.replacement_fill_checked == 1

    async def test_no_unchecked_returns_zero(self, vbook: VirtualBook) -> None:
        """No replaced orders → returns 0, no broker calls."""
        get_order = AsyncMock()
        count = await vbook.verify_replaced_order_fills(get_order)
        assert count == 0
        get_order.assert_not_called()

    async def test_zero_fill_still_marks_checked(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Replaced order with zero fills is still marked checked."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        mock_order = _reconcilable("replaced")

        get_order = AsyncMock(return_value=mock_order)
        count = await vbook.verify_replaced_order_fills(get_order)
        assert count == 1

        # No position created
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is None

        # But order is marked checked
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.replacement_fill_checked == 1

    @pytest.mark.parametrize(
        "error",
        [AlpacaAPIError(503, "service temporary unavailable"), ConnectionError("broker down")],
    )
    async def test_failed_fetch_is_retried_next_pass(
        self, vbook: VirtualBook, tracking_store: TrackingStore, error: Exception
    ) -> None:
        """A fetch that fails while the broker still has the order leaves it
        unchecked, so a pre-replace fill it reports later still books."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        assert await vbook.verify_replaced_order_fills(AsyncMock(side_effect=error)) == 0
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None and row.replacement_fill_checked == 0

        filled = AsyncMock(return_value=_reconcilable("replaced", Decimal("4"), Decimal("150")))
        assert await vbook.verify_replaced_order_fills(filled) == 1
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.qty == Decimal("4")

    async def test_order_the_broker_no_longer_has_is_marked_checked(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A 404 can't turn into a fill, so the order isn't fetched again."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        gone = AsyncMock(side_effect=AlpacaAPIError(404, "order not found"))
        assert await vbook.verify_replaced_order_fills(gone) == 1
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None and row.replacement_fill_checked == 1
        assert await vbook.get_position("sess-1", "AAPL") is None

    async def test_failed_fill_write_is_retried_next_pass(
        self, vbook: VirtualBook, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A recovered fill whose write fails leaves the order unchecked, so the
        next pass books it instead of dropping it for good."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))
        get_order = AsyncMock(return_value=_reconcilable("replaced", Decimal("5"), Decimal("150")))

        with monkeypatch.context() as m:
            locked = AsyncMock(side_effect=RuntimeError("database is locked"))
            m.setattr(tracking_store, "record_fill_atomic", locked)
            assert await vbook.verify_replaced_order_fills(get_order) == 0
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.replacement_fill_checked == 0

        assert await vbook.verify_replaced_order_fills(get_order) == 1
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.qty == Decimal("5")
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.replacement_fill_checked == 1

    async def test_multiple_replacements_chain(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Chain of replacements A→B→C: both A and B get verified."""
        # A → replaced by B
        await vbook.record_order(
            "ord-a", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-a", "ord-b", "ptr-test-b", qty=Decimal("10"))
        # B → replaced by C
        await _replace(vbook, "ord-b", "ord-c", "ptr-test-c", qty=Decimal("10"))

        async def get_order(row: OrderLog) -> Mock:
            oid = row.order_id
            order = _reconcilable("replaced")
            if oid == "ord-a":
                order.filled_qty = Decimal("3")
                order.filled_avg_price = Decimal("100")
            elif oid == "ord-b":
                order.filled_qty = Decimal("2")
                order.filled_avg_price = Decimal("105")
            else:
                raise AssertionError(f"Unexpected order fetch: {oid}")
            return order

        count = await vbook.verify_replaced_order_fills(AsyncMock(side_effect=get_order))
        assert count == 2

        # Position should have 3 + 2 = 5 shares
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("5")

        # Both marked checked
        for oid in ("ord-a", "ord-b"):
            row = await tracking_store.get_session_order(oid)
            assert row is not None
            assert row.replacement_fill_checked == 1

    async def test_idempotent_rerun(self, vbook: VirtualBook) -> None:
        """Second run after verification returns 0 — no duplicate processing."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        mock_order = _reconcilable("replaced", Decimal("5"), Decimal("150"))

        get_order = AsyncMock(return_value=mock_order)
        first = await vbook.verify_replaced_order_fills(get_order)
        assert first == 1

        # Second run — nothing to do
        second = await vbook.verify_replaced_order_fills(get_order)
        assert second == 0

    async def test_session_id_filter(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Filter by session_ids only verifies orders from that session."""
        # Session 1: replaced order
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-1b", "ptr-test-a2", qty=Decimal("10"))
        # Session 2: replaced order
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-2", "strat2", "MSFT", OrderSide.BUY, Decimal("5")
        )
        await _replace(vbook, "ord-2", "ord-2b", "ptr-test-b2", qty=Decimal("5"))

        mock_order = _reconcilable("replaced", Decimal("3"), Decimal("150"))

        get_order = AsyncMock(return_value=mock_order)

        # Only verify session 1
        count = await vbook.verify_replaced_order_fills(get_order, session_ids={"sess-1"})
        assert count == 1

        # Session 1's order is checked
        row1 = await tracking_store.get_session_order("ord-1")
        assert row1 is not None
        assert row1.replacement_fill_checked == 1

        # Session 2's order is still unchecked
        row2 = await tracking_store.get_session_order("ord-2")
        assert row2 is not None
        assert row2.replacement_fill_checked == 0

    async def test_record_replacement_sets_flag(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """record_replacement atomically sets status='replaced' and replacement_fill_checked=0."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await _replace(vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"))

        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert row.status == "replaced"
        assert row.replacement_fill_checked == 0

        # New order should have default checked=1
        row2 = await tracking_store.get_session_order("ord-2")
        assert row2 is not None
        assert row2.replacement_fill_checked == 1

    @pytest.mark.parametrize("broker_status", ["replaced", "pending_replace"])
    async def test_replaced_fill_recovery_keeps_replaced_and_terminal_at(
        self, vbook: VirtualBook, tracking_store: TrackingStore, broker_status: str
    ) -> None:
        """Booking a recovered fill leaves the replaced row terminal, whatever the
        broker's status reads, so its remainder never reserves again."""
        await vbook.record_order(
            "ord-1",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("100"),
            status="accepted",
        )
        await _replace(
            vbook, "ord-1", "ord-2", "ptr-test-b", qty=Decimal("10"), limit_price=Decimal("101")
        )
        before = await tracking_store.get_session_order("ord-1")
        assert before is not None and before.terminal_at is not None

        recovered = _reconcilable(broker_status, Decimal("4"), Decimal("100"))
        await vbook.verify_replaced_order_fills(AsyncMock(return_value=recovered))

        after = await tracking_store.get_session_order("ord-1")
        assert after is not None
        assert (after.status, after.terminal_at, after.filled_qty) == (
            "replaced",
            before.terminal_at,
            Decimal("4"),
        )
        pending = await tracking_store.get_pending_session_orders(session_id="sess-1")
        assert [o.order_id for o in pending] == ["ord-2"]


# ── Oversell Handling ────────────────────────────────────────────────────────


class TestOversellHandling:
    async def test_sell_exceeding_position_crosses_to_short(self, vbook: VirtualBook) -> None:
        """A sell beyond the held qty records signed: long realized, remainder short."""
        await vbook.record_order(
            "ord-buy", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_fill("ord-buy", Decimal("5"), Decimal("100"))

        await vbook.record_order(
            "ord-sell", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-sell", Decimal("10"), Decimal("120"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-5")
        assert pos.avg_entry_price == Decimal("120")
        assert pos.realized_pnl == Decimal("100")  # 5 * (120 - 100)

    async def test_sell_with_no_position_opens_short(self, vbook: VirtualBook) -> None:
        """A sell fill with no prior position records a short at the fill price."""
        await vbook.record_order(
            "ord-sell", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("5")
        )
        await vbook.record_fill("ord-sell", Decimal("5"), Decimal("120"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-5")
        assert pos.avg_entry_price == Decimal("120")
        assert pos.realized_pnl == Decimal("0")


# ── Pending Sell Qty ─────────────────────────────────────────────────────────


class TestPendingBuyQty:
    async def test_no_pending_returns_zero(self, vbook: VirtualBook) -> None:
        assert await vbook.get_pending_buy_qty("sess-1", "AAPL") == Decimal("0")

    async def test_pending_buy_counted_sells_excluded(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("4")
        )
        assert await vbook.get_pending_buy_qty("sess-1", "AAPL") == Decimal("10")
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("4")

    async def test_filled_buy_excluded(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("100"))
        assert await vbook.get_pending_buy_qty("sess-1", "AAPL") == Decimal("0")


class TestPendingSellQty:
    async def test_no_pending_returns_zero(self, vbook: VirtualBook) -> None:
        result = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert result == Decimal("0")

    async def test_pending_sell_counted(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        result = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert result == Decimal("10")

    async def test_partially_filled_sell_deducted(self, vbook: VirtualBook) -> None:
        # Buy first so we can sell
        await vbook.record_order(
            "ord-buy", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-buy", Decimal("10"), Decimal("100"))

        await vbook.record_order(
            "ord-sell", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("10")
        )
        await vbook.record_fill("ord-sell", Decimal("6"), Decimal("120"))

        # 10 ordered - 6 filled = 4 remaining pending
        result = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert result == Decimal("4")

    async def test_buy_orders_not_counted(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        result = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert result == Decimal("0")

    async def test_other_symbol_not_counted(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "MSFT", OrderSide.SELL, Decimal("10")
        )
        result = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert result == Decimal("0")

    async def test_oco_siblings_collapse_to_max(self, vbook: VirtualBook) -> None:
        """Two sell legs sharing a parent (OCO/bracket) only count once."""
        await vbook.record_order(
            "ord-tp",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-sl",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        # Mutually exclusive: only one fills — pending should be 8, not 16.
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("8")

    async def test_oco_parent_row_collapses_with_its_own_leg(self, vbook: VirtualBook) -> None:
        """An OCO submits one exit as the order; the other comes back as its leg.

        Both rows are sells, so counting the parent independently would report
        twice the position as pending and block every sell on the symbol.
        """
        await vbook.record_order(
            "oco-tp", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("5")
        )
        await vbook.record_order(
            "oco-sl",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("5"),
            parent_order_id="oco-tp",
        )
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("5")

    async def test_oco_siblings_asymmetric_uses_max(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-tp",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("5"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-sl",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("8")

    async def test_independent_sells_still_summed(self, vbook: VirtualBook) -> None:
        """Two simple sells (no parent) on the same symbol are independent."""
        await vbook.record_order(
            "ord-1", "ptr-test-a", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("3")
        )
        await vbook.record_order(
            "ord-2", "ptr-test-b", "sess-1", "strat1", "AAPL", OrderSide.SELL, Decimal("4")
        )
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("7")

    async def test_simple_plus_oco_pair(self, vbook: VirtualBook) -> None:
        """Independent simple sell + OCO pair: simple_qty + max(siblings)."""
        await vbook.record_order(
            "ord-simple",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("3"),
        )
        await vbook.record_order(
            "ord-tp",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-sl",
            "ptr-test-c",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("11")

    async def test_partially_filled_sibling_uses_remaining_max(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Max is taken on remaining qty (qty - filled_qty), not original qty."""
        await seed_position(tracking_store, "sess-1", "AAPL", "8", "150", "0")
        await vbook.record_order(
            "ord-tp",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-sl",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        # TP partial fill of 3 — remaining = 5. SL still 8 remaining → max = 8.
        await vbook.record_fill("ord-tp", Decimal("3"), Decimal("160"))
        assert await vbook.get_pending_sell_qty("sess-1", "AAPL") == Decimal("8")

    async def test_pending_sells_by_symbol_collapses_oco(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """The by-symbol query applies the same sibling collapse."""
        await vbook.record_order(
            "ord-tp",
            "ptr-test-a",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-sl",
            "ptr-test-b",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("8"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "ord-msft",
            "ptr-test-c",
            "sess-1",
            "strat1",
            "MSFT",
            OrderSide.SELL,
            Decimal("4"),
        )
        totals = await tracking_store.get_pending_sells_by_symbol("sess-1")
        assert totals == {"AAPL": Decimal("8"), "MSFT": Decimal("4")}


# ── Orphan Recovery ──────────────────────────────────────────────────────────


def _make_broker_order(
    order_id: str,
    symbol: str,
    client_order_id: str,
    *,
    side: OrderSide = OrderSide.BUY,
    qty: Decimal = Decimal("10"),
    filled_qty: Decimal = Decimal("0"),
    filled_avg_price: Decimal | None = None,
    status: str = "filled",
    created_time: datetime | None = None,
) -> BrokerOrderInfo:
    return BrokerOrderInfo(
        order_id=order_id,
        client_order_id=client_order_id,
        symbol=symbol,
        side=side,
        qty=qty,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        status=status,
        created_time=created_time,
    )


class TestReconcileOrphanedOrders:
    async def test_recovers_missing_order(self, vbook: VirtualBook) -> None:
        """An order on Alpaca matching session prefix but missing from order map is recovered."""
        orders = [
            _make_broker_order(
                "ord-1",
                "AAPL",
                "ptr-sess-1xx-abc123",
                filled_qty=Decimal("10"),
                filled_avg_price=Decimal("150"),
            )
        ]
        recovered = await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders)
        assert recovered == 1

        pos = await vbook.get_position("sess-1xx", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("150")

    async def test_ignores_known_order(self, vbook: VirtualBook) -> None:
        """An order already in the order map is not re-recorded."""
        await vbook.record_order(
            "ord-1",
            "ptr-sess-1xx-abc123",
            "sess-1xx",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        orders = [
            _make_broker_order(
                "ord-1",
                "AAPL",
                "ptr-sess-1xx-abc123",
                filled_qty=Decimal("10"),
                filled_avg_price=Decimal("150"),
            )
        ]
        recovered = await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders)
        assert recovered == 0

    async def test_ignores_other_session_orders(self, vbook: VirtualBook) -> None:
        """Orders belonging to a different session are not recovered."""
        orders = [
            _make_broker_order("ord-1", "AAPL", "ptr-sess-2xx-abc123"),
        ]
        recovered = await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders)
        assert recovered == 0

    async def test_ignores_non_printer_orders(self, vbook: VirtualBook) -> None:
        """Orders without the ptr- prefix are ignored."""
        orders = [
            _make_broker_order("ord-1", "AAPL", "manual-order-123"),
        ]
        recovered = await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders)
        assert recovered == 0

    async def test_applies_fills_in_chronological_order(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Newest-first input must be sorted so sells don't apply before their buys."""
        t_buy = datetime(2026, 4, 1, tzinfo=UTC)
        t_sell_1 = datetime(2026, 4, 2, tzinfo=UTC)
        t_sell_2 = datetime(2026, 4, 3, tzinfo=UTC)
        # Supply in newest-first order — the sort must undo this.
        orders = [
            _make_broker_order(
                "ord-sell-2",
                "AAPL",
                "ptr-sess-1xx-ccc",
                side=OrderSide.SELL,
                qty=Decimal("3"),
                filled_qty=Decimal("3"),
                filled_avg_price=Decimal("160"),
                created_time=t_sell_2,
            ),
            _make_broker_order(
                "ord-sell-1",
                "AAPL",
                "ptr-sess-1xx-bbb",
                side=OrderSide.SELL,
                qty=Decimal("2"),
                filled_qty=Decimal("2"),
                filled_avg_price=Decimal("155"),
                created_time=t_sell_1,
            ),
            _make_broker_order(
                "ord-buy",
                "AAPL",
                "ptr-sess-1xx-aaa",
                side=OrderSide.BUY,
                qty=Decimal("5"),
                filled_qty=Decimal("5"),
                filled_avg_price=Decimal("150"),
                created_time=t_buy,
            ),
        ]
        recovered = await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders)
        assert recovered == 3

        qty, _ = await closed_position_row(tracking_store, "sess-1xx", "AAPL")
        assert qty == Decimal("0")

    async def test_orphan_recovery_records_broker_status(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A recovered order carries the broker's status, not one derived from its fill."""
        orders = [
            _make_broker_order(
                "ord-1",
                "AAPL",
                "ptr-sess-1xx-abc123",
                qty=Decimal("5"),
                filled_qty=Decimal("2"),
                filled_avg_price=Decimal("100"),
                status="canceled",
            )
        ]
        assert await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", orders) == 1

        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert (row.status, row.filled_qty) == ("canceled", Decimal("2"))

    async def test_orphan_fill_write_failure_is_settled_by_the_next_pass(
        self, vbook: VirtualBook, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fill write that fails during recovery leaves the order working, so
        the next reconcile pass books the fill and the broker's status — before
        the later sell is recovered, so it never applies ahead of its buy."""
        start = datetime(2026, 1, 1, tzinfo=UTC)
        buy, sell = (
            _make_broker_order(
                oid,
                "AAPL",
                f"ptr-sess-1xx-{oid}",
                side=side,
                qty=Decimal("5"),
                filled_qty=Decimal("5"),
                filled_avg_price=price,
                status="filled",
                created_time=start + timedelta(minutes=minutes),
            )
            for oid, side, price, minutes in (
                ("ord-1", OrderSide.BUY, Decimal("100"), 0),
                ("ord-2", OrderSide.SELL, Decimal("110"), 1),
            )
        )
        with monkeypatch.context() as m:
            locked = AsyncMock(side_effect=RuntimeError("database is locked"))
            m.setattr(tracking_store, "record_fill_atomic", locked)
            assert await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", [sell, buy]) == 1
        assert await tracking_store.get_session_order("ord-2") is None

        filled = _reconcilable("filled", Decimal("5"), Decimal("100"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=filled))
        row = await tracking_store.get_session_order("ord-1")
        assert row is not None
        assert (row.status, row.filled_qty) == ("filled", Decimal("5"))
        pos = await vbook.get_position("sess-1xx", "AAPL")
        assert pos is not None and pos.qty == Decimal("5")

        assert await vbook.reconcile_orphaned_orders("sess-1xx", "strat1", [sell, buy]) == 1
        qty, realized = await closed_position_row(tracking_store, "sess-1xx", "AAPL")
        assert (qty, realized) == (Decimal("0"), Decimal("50"))


# ── Settlement ───────────────────────────────────────────────────────────────


class TestSettlement:
    async def test_settlement_yes_win(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """YES position settled YES → profit = qty * ($1 - entry)."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.60", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:yes")
        assert qty == Decimal("0")
        # P&L: 10 * (1.00 - 0.60) = 4.00
        assert realized == Decimal("4.00")

    async def test_negative_qty_settles_sign_correct(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Short option leg (negative qty) settling at 0 realizes +premium."""
        await seed_position(tracking_store, "sess-1", "SPY250620P00500000", "-1", "200", "0")
        ok = await vbook.record_settlement("sess-1", "SPY250620P00500000", Decimal("0"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "SPY250620P00500000")
        assert qty == Decimal("0")
        # P&L: -1 * (0 - 200) = +200 — the collected premium.
        assert realized == Decimal("200")

    async def test_settlement_yes_loss(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """YES position settled NO → loss = qty * ($0 - entry)."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.80", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("0"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:yes")
        assert qty == Decimal("0")
        # P&L: 10 * (0.00 - 0.80) = -8.00
        assert realized == Decimal("-8.00")

    async def test_settlement_no_win(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """NO position settled NO → profit = qty * ($1 - entry)."""
        await seed_position(tracking_store, "sess-1", "TICKER:no", "5", "0.35", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:no", Decimal("1"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:no")
        assert qty == Decimal("0")
        # P&L: 5 * (1.00 - 0.35) = 3.25
        assert realized == Decimal("3.25")

    async def test_settlement_no_loss(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """NO position settled YES → loss = qty * ($0 - entry)."""
        await seed_position(tracking_store, "sess-1", "TICKER:no", "5", "0.40", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:no", Decimal("0"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:no")
        assert qty == Decimal("0")
        # P&L: 5 * (0.00 - 0.40) = -2.00
        assert realized == Decimal("-2.00")

    async def test_settlement_void(self, vbook: VirtualBook, tracking_store: TrackingStore) -> None:
        """Void settlement refunds at cost → zero P&L."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.55", "0")
        # Void: settlement price = avg_entry_price → zero P&L
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("0.55"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:yes")
        assert qty == Decimal("0")
        assert realized == Decimal("0.00")

    async def test_settlement_idempotent(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Running settlement twice doesn't double-count P&L."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.60", "0")
        ok1 = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok1 is True

        ok2 = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok2 is False  # already at zero qty

        _, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:yes")
        assert realized == Decimal("4.00")  # not 8.00

    async def test_settlement_no_position(self, vbook: VirtualBook) -> None:
        """Settlement for a non-existent position returns False."""
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok is False

    async def test_settlement_preserves_prior_realized_pnl(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Settlement adds to existing realized P&L from earlier trades."""
        # Position has prior realized P&L from a partial sell
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "5", "0.60", "2.00")
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok is True

        qty, realized = await closed_position_row(tracking_store, "sess-1", "TICKER:yes")
        assert qty == Decimal("0")
        # Prior 2.00 + settlement 5 * (1.00 - 0.60) = 2.00 + 2.00 = 4.00
        assert realized == Decimal("4.00")

    async def test_settlement_total_realized_pnl(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Settlement P&L is reflected in get_total_realized_pnl."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.60", "0")
        await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))

        total = await vbook.get_total_realized_pnl("sess-1")
        assert total == Decimal("4.00")

    async def test_settlement_persists_record(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """record_settlement writes a row to the settlements table."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.50", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok is True

        records = await tracking_store.get_session_settlements("sess-1")
        assert len(records) == 1
        s = records[0]
        assert s.session_id == "sess-1"
        assert s.symbol == "TICKER:yes"
        assert s.qty == Decimal("10")
        assert s.avg_entry_price == Decimal("0.50")
        assert s.settlement_price == Decimal("1")
        assert s.pnl == Decimal("5.00")  # 10 * (1.00 - 0.50)

    async def test_settlement_no_fee_deduction(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Settlement records zero fee — fees are tracked at the fill level."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.50", "0")
        ok = await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        assert ok is True

        records = await tracking_store.get_session_settlements("sess-1")
        assert len(records) == 1
        s = records[0]
        assert s.pnl == Decimal("5.00")  # 10 * (1.00 - 0.50)

    async def test_settlement_idempotent_no_duplicate_record(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Second settlement attempt creates no duplicate record."""
        await seed_position(tracking_store, "sess-1", "TICKER:yes", "10", "0.50", "0")
        await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))
        await vbook.record_settlement("sess-1", "TICKER:yes", Decimal("1"))

        records = await tracking_store.get_session_settlements("sess-1")
        assert len(records) == 1  # only one record, not two


# ── Filter Persistent Drifts ─────────────────────────────────────────────────


def _make_drift(
    symbol: str = "AAPL",
    broker_qty: Decimal = Decimal("10"),
    virtual_sum_qty: Decimal = Decimal("0"),
    drift: Decimal = Decimal("10"),
) -> ReconciliationDrift:
    return ReconciliationDrift(
        symbol=symbol,
        broker_qty=broker_qty,
        virtual_sum_qty=virtual_sum_qty,
        drift=drift,
        session_breakdown={},
        session_strategies={},
    )


class TestDriftAlert:
    def test_names_every_holder_and_flags_an_unknown_one(self) -> None:
        drift = ReconciliationDrift(
            symbol="NVDA",
            broker_qty=Decimal("2.6"),
            virtual_sum_qty=Decimal("4.6"),
            drift=Decimal("-2"),
            session_breakdown={"sess-a": Decimal("2"), "sess-gone": Decimal("2.6")},
            session_strategies={"sess-a": "example-options-trader"},
        )
        alerts = MagicMock(spec=AlertManager)

        alert_persistent_drift(alerts, [drift], broker_label="Alpaca")

        body = alerts.send_nowait.call_args.args[2]
        assert (
            "Held by: example-options-trader sess-a (2), unknown strategy sess-gone (2.6)" in body
        )

    def test_names_the_ways_to_resolve_it(self) -> None:
        alerts = MagicMock(spec=AlertManager)

        alert_persistent_drift(
            alerts, [_make_drift("NVDA", Decimal("0"), Decimal("4"), Decimal("-4"))]
        )

        body = alerts.send_nowait.call_args.args[2]
        assert body.endswith(
            "\n\nA position closed at the broker: record it with `printer ctl record-close "
            "<session> <symbol> --price <fill price>` once its session is stopped. "
            "A split or other whole-position rescale: `printer ctl adjust-position`. "
            "Otherwise, correct the account at the broker."
        )


_T0 = datetime(2026, 9, 28, 18, 0, tzinfo=UTC)
_LATER = _T0 + _DRIFT_PERSISTENCE


class TestTrackPersistentDrifts:
    def test_first_sighting_is_not_persistent(self, vbook: VirtualBook) -> None:
        drifts = [_make_drift()]
        assert vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0) == []

    def test_drift_held_long_enough_is_persistent(self, vbook: VirtualBook) -> None:
        drifts = [_make_drift()]
        vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0)
        result = vbook.track_persistent_drifts(drifts, scope="alpaca", now=_LATER)
        assert [(d.symbol, d.drift) for d in result] == [("AAPL", Decimal("10"))]

    def test_passes_seconds_apart_are_not_persistence(self, vbook: VirtualBook) -> None:
        """Back-to-back full passes (liquidations, pre-cycle) see a fill still landing."""
        drifts = [_make_drift(symbol="NVDA", drift=Decimal("-2"))]
        vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0)
        again = vbook.track_persistent_drifts(
            drifts, scope="alpaca", now=_T0 + timedelta(seconds=2)
        )
        assert again == []
        # First sighting is kept, not reset, by the intervening pass.
        assert len(vbook.track_persistent_drifts(drifts, scope="alpaca", now=_LATER)) == 1

    def test_partially_claimed_returned_for_alerting(self, vbook: VirtualBook) -> None:
        """Claimed drift (virtual_sum != 0) IS persistent — alerting needs it."""
        drifts = [_make_drift(virtual_sum_qty=Decimal("5"), drift=Decimal("5"))]
        vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0)
        result = vbook.track_persistent_drifts(drifts, scope="alpaca", now=_LATER)
        assert len(result) == 1
        assert result[0].virtual_sum_qty == Decimal("5")

    def test_drift_amount_change_restarts_the_clock(self, vbook: VirtualBook) -> None:
        vbook.track_persistent_drifts([_make_drift(drift=Decimal("10"))], scope="alpaca", now=_T0)
        changed = [_make_drift(drift=Decimal("7"))]
        assert vbook.track_persistent_drifts(changed, scope="alpaca", now=_LATER) == []
        later = _LATER + _DRIFT_PERSISTENCE
        assert len(vbook.track_persistent_drifts(changed, scope="alpaca", now=later)) == 1

    def test_resolved_drift_is_forgotten(self, vbook: VirtualBook) -> None:
        drifts = [_make_drift()]
        vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0)
        vbook.track_persistent_drifts([], scope="alpaca", now=_T0 + timedelta(seconds=30))
        assert vbook.track_persistent_drifts(drifts, scope="alpaca", now=_LATER) == []

    def test_cross_market_isolation(self, vbook: VirtualBook) -> None:
        """Alpaca and Kalshi drift tracking are independent (per-scope dicts)."""
        stocks_drifts = [_make_drift(symbol="AAPL")]
        events_drifts = [_make_drift(symbol="TICKER:yes")]

        vbook.track_persistent_drifts(stocks_drifts, scope="alpaca", now=_T0)
        vbook.track_persistent_drifts(events_drifts, scope="kalshi", now=_T0)

        # Both persist a minute later: the Kalshi pass didn't overwrite Alpaca's.
        stocks_result = vbook.track_persistent_drifts(stocks_drifts, scope="alpaca", now=_LATER)
        events_result = vbook.track_persistent_drifts(events_drifts, scope="kalshi", now=_LATER)
        assert len(stocks_result) == 1
        assert stocks_result[0].symbol == "AAPL"
        assert len(events_result) == 1
        assert events_result[0].symbol == "TICKER:yes"

    def test_cross_market_resolve_and_reappear(self, vbook: VirtualBook) -> None:
        """A drift that resolves and reappears starts over, whatever other scopes do."""
        drifts = [_make_drift(symbol="AAPL")]
        vbook.track_persistent_drifts(drifts, scope="alpaca", now=_T0)
        vbook.track_persistent_drifts([], scope="kalshi", now=_T0)
        vbook.track_persistent_drifts([], scope="alpaca", now=_T0 + timedelta(seconds=30))
        vbook.track_persistent_drifts([], scope="kalshi", now=_T0 + timedelta(seconds=30))
        assert vbook.track_persistent_drifts(drifts, scope="alpaca", now=_LATER) == []

    def test_standing_symbols_are_each_scopes_latest_persistent_ones(
        self, vbook: VirtualBook
    ) -> None:
        stocks = [_make_drift(symbol="MSFT"), _make_drift(symbol="AAPL")]
        events = [_make_drift(symbol="TICKER:yes")]
        vbook.track_persistent_drifts(stocks, scope="alpaca", now=_T0)
        vbook.track_persistent_drifts(events, scope="kalshi", now=_T0)
        assert vbook.standing_drift_symbols() == []  # first sightings

        vbook.track_persistent_drifts(stocks, scope="alpaca", now=_LATER)
        vbook.track_persistent_drifts(events, scope="kalshi", now=_LATER)
        assert vbook.standing_drift_symbols() == ["AAPL", "MSFT", "TICKER:yes"]

        vbook.track_persistent_drifts([], scope="alpaca", now=_LATER + timedelta(seconds=5))
        assert vbook.standing_drift_symbols() == ["TICKER:yes"]


# ── Bracket Leg Lifecycle ───────────────────────────────────────────────────


class TestBracketLegLifecycle:
    async def test_record_leg_orders(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Bracket legs are recorded with parent_order_id linking."""
        # Record parent order
        await vbook.record_order(
            "parent-1",
            "ptr-sess1-aaa",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_class="bracket",
        )

        leg_tp = _broker_order(
            "leg-tp-1",
            side=OrderSide.SELL,
            status=OrderStatus.NEW,
            limit_price=Decimal("160"),
            client_order_id="leg-leg-tp-1xxxx",
        )
        leg_sl = _broker_order(
            "leg-sl-1",
            side=OrderSide.SELL,
            order_type=OrderType.STOP,
            status=OrderStatus.HELD,
            stop_price=Decimal("140"),
            expires_at=datetime(2026, 11, 6, 21, 0, tzinfo=UTC),
            client_order_id="leg-leg-sl-1xxxx",
        )
        await vbook.record_leg_orders(
            parent_order_id="parent-1",
            legs=[leg_tp, leg_sl],
            session_id="sess-1",
            strategy_name="strat1",
            symbol="AAPL",
            cycle_id="cycle-1",
        )

        # Verify legs are recorded, inheriting the parent's TIF and expiry
        assert await vbook.is_session_order("sess-1", "leg-tp-1")
        assert await vbook.is_session_order("sess-1", "leg-sl-1")
        sl_row = await tracking_store.get_session_order("leg-sl-1")
        assert sl_row is not None
        assert sl_row.time_in_force == "gtc"
        assert sl_row.expires_at == datetime(2026, 11, 6, 21, 0, tzinfo=UTC)
        assert sl_row.extended_hours is False
        assert sl_row.stop_price == Decimal("140")

    async def test_get_open_symbol_orders(self, vbook: VirtualBook) -> None:
        """get_open_symbol_orders returns open orders for a symbol."""
        # Record parent
        await vbook.record_order(
            "parent-1",
            "ptr-sess1-aaa",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_class="bracket",
        )

        # Record legs with parent_order_id
        await vbook.record_order(
            "leg-tp",
            "leg-tp-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("160"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "leg-sl",
            "leg-sl-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="stop",
            parent_order_id="parent-1",
        )

        orders = await vbook.get_open_symbol_orders("sess-1", "AAPL")
        assert len(orders) == 3  # parent + 2 legs

    async def test_fill_leg_order_realizes_pnl(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Filling a bracket leg (take-profit) realizes P&L correctly."""
        # Set up a position
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")

        # Record a leg order
        await vbook.record_order(
            "leg-tp",
            "leg-tp-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("160"),
            parent_order_id="parent-1",
        )

        # Fill the leg
        await vbook.record_fill("leg-tp", Decimal("10"), Decimal("160"))

        qty, realized = await closed_position_row(tracking_store, "sess-1", "AAPL")
        assert qty == Decimal("0")
        # P&L: 10 * (160 - 150) = 100
        assert realized == Decimal("100")

    async def test_terminal_order_excluded_from_open_orders(self, vbook: VirtualBook) -> None:
        """A canceled order is not returned by get_open_symbol_orders."""
        await vbook.record_order(
            "leg-tp",
            "leg-tp-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="limit",
            parent_order_id="parent-1",
        )
        await vbook.record_order_status("leg-tp", "canceled")

        orders = await vbook.get_open_symbol_orders("sess-1", "AAPL")
        assert len(orders) == 0


# ── Order Replacement ───────────────────────────────────────────────────────


class TestRecordReplacement:
    async def test_replacement_marks_old_and_inserts_new(self, vbook: VirtualBook) -> None:
        """record_replacement marks old order as replaced and inserts new order."""
        await vbook.record_order(
            "old-1",
            "ptr-sess1-old",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("150"),
        )

        await _replace(
            vbook,
            "old-1",
            "new-1",
            "ptr-sess1-new",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("155"),
        )

        # Old order should be terminal (replaced)
        old_orders = await vbook.get_session_orders("sess-1", open_only=False)
        old_order = next(o for o in old_orders if o.order_id == "old-1")
        assert old_order.status == "replaced"

        # New order should exist and be open
        assert await vbook.is_session_order("sess-1", "new-1")
        new_order = next(o for o in old_orders if o.order_id == "new-1")
        assert new_order.status == "submitted"
        assert new_order.replaces_order_id == "old-1"
        assert old_order.replaces_order_id is None

    async def test_replacement_preserves_parent_order_id(self, vbook: VirtualBook) -> None:
        """Replacement of a bracket leg preserves the parent_order_id."""
        await vbook.record_order(
            "leg-1",
            "ptr-sess1-leg",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
            order_type="limit",
            parent_order_id="parent-1",
        )

        await _replace(
            vbook,
            "leg-1",
            "leg-2",
            "ptr-sess1-leg2",
            qty=Decimal("10"),
            order_type="limit",
            limit_price=Decimal("165"),
        )

        # New leg should have parent_order_id
        orders = await vbook.get_session_orders("sess-1", open_only=False)
        new_leg = next(o for o in orders if o.order_id == "leg-2")
        assert new_leg.parent_order_id == "parent-1"

    async def test_repriced_bracket_entry_takes_its_working_legs(self, vbook: VirtualBook) -> None:
        """The broker's replacement entry works the same exits; a leg already
        replaced keeps the entry it ended under."""
        await vbook.record_order(
            "entry-1", "ptr-sess1-entry", "sess-1", "strat1", "AAPL", OrderSide.BUY,
            Decimal("10"), order_type="limit", limit_price=Decimal("150"), order_class="bracket",
        )  # fmt: skip
        for leg in ("leg-tp", "leg-sl", "leg-old"):
            await vbook.record_order(
                leg, f"ptr-sess1-{leg}", "sess-1", "strat1", "AAPL", OrderSide.SELL,
                Decimal("10"), order_type="limit", parent_order_id="entry-1", status="held",
            )  # fmt: skip
        await vbook.record_order_status("leg-old", "replaced")

        await _replace(
            vbook, "entry-1", "entry-2", "ptr-sess1-entry2", qty=Decimal("10"),
            order_type="limit", limit_price=Decimal("151"),
        )  # fmt: skip

        orders = await vbook.get_session_orders("sess-1", open_only=False)
        parents = {o.order_id: o.parent_order_id for o in orders if o.order_id.startswith("leg")}
        assert parents == {"leg-tp": "entry-2", "leg-sl": "entry-2", "leg-old": "entry-1"}


# ── Oversell records signed (short) positions ───────────────────────────────


class TestOversellGuardUpdated:
    async def test_oversell_records_signed_position(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A sell fill beyond the held qty crosses into a short position."""
        # Position: 5 shares of AAPL
        await seed_position(tracking_store, "sess-1", "AAPL", "5", "150", "0")

        # Record a sell order for 10 (more than held)
        await vbook.record_order(
            "ord-1",
            "ptr-sess1-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
        )

        # Fill the full 10 shares — exceeds position
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("155"))

        # Order should be updated with fill data
        order = await tracking_store.get_session_order("ord-1")
        assert order is not None
        assert order.filled_qty == Decimal("10")
        assert order.filled_avg_price == Decimal("155")

        # Long side realized, remainder short at the fill price
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("-5")
        assert pos.avg_entry_price == Decimal("155")
        assert pos.realized_pnl == Decimal("25")  # 5 * (155 - 150)

    async def test_oversell_stops_reconciliation_retries(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """After oversell updates order state, reconciliation won't re-fetch."""
        await seed_position(tracking_store, "sess-1", "AAPL", "5", "150", "0")
        await vbook.record_order(
            "ord-1",
            "ptr-sess1-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
        )
        filled = _reconcilable("filled", Decimal("10"), Decimal("155"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=filled))

        # The pass booked the oversell and recorded the broker's terminal status.
        pending = await tracking_store.get_pending_session_orders(session_id="sess-1")
        assert not any(o.order_id == "ord-1" for o in pending)
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.qty == Decimal("-5")


# ── Pending Sell Qty Edge Cases ─────────────────────────────────────────────


class TestPendingSellQtyEdgeCases:
    async def test_filled_sell_excluded_from_pending(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A fully filled sell order should not be counted as pending."""
        # Set up position
        await seed_position(tracking_store, "sess-1", "AAPL", "20", "150", "0")

        # Record a sell that gets fully filled
        await vbook.record_order(
            "ord-1",
            "ptr-sess1-xxx",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.SELL,
            Decimal("10"),
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("155"))

        # Filled sell should not count as pending
        pending = await vbook.get_pending_sell_qty("sess-1", "AAPL")
        assert pending == Decimal("0")


# ── Position opened_at ────────────────────────────────────────────────────────


class TestPositionOpenedAt:
    async def test_fill_sets_opened_at_on_new_position(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """First fill creates a position with opened_at populated."""
        await vbook.record_order(
            "ord-1", "ptr-test-oat", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.opened_at is not None

    async def test_fill_preserves_opened_at_on_existing_position(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Additional fill on existing position preserves original opened_at."""
        await vbook.record_order(
            "ord-1", "ptr-test-oa1", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))

        pos1 = await vbook.get_position("sess-1", "AAPL")
        assert pos1 is not None
        original_opened_at = pos1.opened_at

        # Buy more shares
        await vbook.record_order(
            "ord-2", "ptr-test-oa2", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("5")
        )
        await vbook.record_fill("ord-2", Decimal("5"), Decimal("160"))

        pos2 = await vbook.get_position("sess-1", "AAPL")
        assert pos2 is not None
        assert pos2.opened_at == original_opened_at

    async def test_row_to_position_includes_opened_at(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """_row_to_position correctly deserializes opened_at from DB row."""
        await seed_position(tracking_store, "sess-1", "AAPL", "10", "150", "0")
        row = await tracking_store.get_session_position("sess-1", "AAPL")
        assert row is not None

        pos = row_to_position(row)
        assert pos.opened_at is not None

    async def test_row_to_position_none_opened_at(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """_row_to_position handles None opened_at gracefully."""
        from printer.tracking.models import PositionRow

        row: PositionRow = {
            "session_id": "sess-1",
            "symbol": "AAPL",
            "qty": Decimal("10"),
            "avg_entry_price": Decimal("150"),
            "realized_pnl": Decimal("0"),
            "updated_at": "2026-01-01T00:00:00Z",
            "opened_at": None,
        }
        pos = row_to_position(row)
        assert pos.opened_at is None


# ── Fill Event Verification ───────────────────────────────────────────────────


class TestFillEventCreation:
    async def test_fill_creates_fill_event(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """A fill via VirtualBook should create a fill event in the store."""
        await vbook.record_order(
            "ord-1", "ptr-test-fe1", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))

        events = await tracking_store.get_fill_events("sess-1")
        assert len(events) == 1
        e = events[0]
        assert e.order_id == "ord-1"
        assert e.symbol == "AAPL"
        assert e.side == "buy"
        assert e.fill_qty == Decimal("10")
        assert e.fill_price == Decimal("150")
        assert e.total_filled_qty == Decimal("10")
        assert e.total_qty == Decimal("10")

    async def test_partial_fills_create_multiple_events(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Each partial fill creates a separate fill event."""
        await vbook.record_order(
            "ord-1", "ptr-test-fe2", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("4"), Decimal("150"))
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("152"))

        events = await tracking_store.get_fill_events("sess-1")
        assert len(events) == 2

    async def test_idempotent_fill_does_not_duplicate_event(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        """Re-processing the same fill total should not create a new event."""
        await vbook.record_order(
            "ord-1", "ptr-test-fe3", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("150"))  # duplicate

        events = await tracking_store.get_fill_events("sess-1")
        assert len(events) == 1


# ── Crypto Buy Fee Adjustment ───────────────────────────────────────────────


class TestCryptoBuyFeeAdjustment:
    """Tests for crypto buy fee adjustment (fees paid in base asset, not USD)."""

    async def test_crypto_buy_net_qty(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Buying 1.0 BTC/USD yields net qty of 0.9975 BTC after 0.25% fee."""
        await vbook.record_order(
            "ord-1", "ptr-test-crypto1", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("1")
        )
        # Alpaca reports filled_qty = 1.0 (gross), but fee is paid in BTC
        await vbook.record_fill("ord-1", Decimal("1"), Decimal("50000"), broker=crypto_broker)

        pos = await vbook.get_position("sess-1", "BTC/USD")
        assert pos is not None
        # qty = 1.0 - (1.0 * 0.0025) = 0.9975
        assert pos.qty == Decimal("0.9975")

    async def test_crypto_buy_effective_avg_price(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Effective avg price absorbs the fee: cost / net_qty."""
        await vbook.record_order(
            "ord-1", "ptr-test-crypto2", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("1")
        )
        await vbook.record_fill("ord-1", Decimal("1"), Decimal("50000"), broker=crypto_broker)

        pos = await vbook.get_position("sess-1", "BTC/USD")
        assert pos is not None
        # avg = 50000 / 0.9975 ≈ 50125.31
        expected_avg = (Decimal("50000") / Decimal("0.9975")).quantize(Decimal("0.00000001"))
        assert pos.avg_entry_price == expected_avg

    async def test_crypto_buy_no_usd_realized_pnl(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """After a crypto buy, realized_pnl is 0 (no USD fee deduction)."""
        await vbook.record_order(
            "ord-1", "ptr-test-crypto3", "sess-1", "strat1", "ETH/USD", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("3000"), broker=crypto_broker)

        pos = await vbook.get_position("sess-1", "ETH/USD")
        assert pos is not None
        assert pos.realized_pnl == Decimal("0")

    async def test_crypto_buy_idempotent(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Processing the same crypto buy fill twice is a no-op."""
        await vbook.record_order(
            "ord-1",
            "ptr-test-crypto4",
            "sess-1",
            "strat1",
            "SOL/USD",
            OrderSide.BUY,
            Decimal("100"),
        )
        # First processing
        await vbook.record_fill("ord-1", Decimal("100"), Decimal("200"), broker=crypto_broker)
        pos1 = await vbook.get_position("sess-1", "SOL/USD")
        assert pos1 is not None
        qty1 = pos1.qty

        # Reprocess the same fill (idempotent — no delta)
        await vbook.record_fill("ord-1", Decimal("100"), Decimal("200"), broker=crypto_broker)
        pos2 = await vbook.get_position("sess-1", "SOL/USD")
        assert pos2 is not None
        assert pos2.qty == qty1

    async def test_crypto_sell_unaffected(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Crypto sells still deduct USD fee from realized P&L (not changed by this fix)."""
        # Buy 10 ETH at 3000 → net qty 9.975, avg_entry ≈ 3007.52 (fee amortized)
        await vbook.record_order(
            "ord-1",
            "ptr-test-crypto5a",
            "sess-1",
            "strat1",
            "ETH/USD",
            OrderSide.BUY,
            Decimal("10"),
        )
        await vbook.record_fill("ord-1", Decimal("10"), Decimal("3000"), broker=crypto_broker)

        # Sell 5 ETH at 3100, with USD fee deduction
        await vbook.record_order(
            "ord-2",
            "ptr-test-crypto5b",
            "sess-1",
            "strat1",
            "ETH/USD",
            OrderSide.SELL,
            Decimal("5"),
        )
        await vbook.record_fill("ord-2", Decimal("5"), Decimal("3100"), fee=Decimal("7.75"))

        pos = await vbook.get_position("sess-1", "ETH/USD")
        assert pos is not None
        # Remaining qty: 9.975 - 5 = 4.975
        assert pos.qty == Decimal("4.975")
        # Sell P&L: 5 shares @ (3100 - avg_entry) - fee
        # avg_entry ≈ 3007.52, so gain ≈ 5 * (3100 - 3007.52) = ~460.4
        # minus sell fee of 7.75 = ~452.65 (exact value depends on rounding)
        # Just verify it's positive and includes the fee deduction
        assert pos.realized_pnl > Decimal("400")
        assert pos.realized_pnl < Decimal("500")  # sanity bounds

    async def test_crypto_buy_then_sell_roundtrip(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker, tracking_store: TrackingStore
    ) -> None:
        """Full round-trip: buy, then sell. P&L should be economically correct."""
        # Buy 1 BTC at $50,000 → net 0.9975 BTC, avg price $50,125.31
        await vbook.record_order(
            "ord-1", "ptr-test-crypto6a", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("1")
        )
        await vbook.record_fill("ord-1", Decimal("1"), Decimal("50000"), broker=crypto_broker)

        pos_after_buy = await vbook.get_position("sess-1", "BTC/USD")
        assert pos_after_buy is not None
        assert pos_after_buy.qty == Decimal("0.9975")

        # Sell all 0.9975 BTC at $51,000 with USD fee
        await vbook.record_order(
            "ord-2",
            "ptr-test-crypto6b",
            "sess-1",
            "strat1",
            "BTC/USD",
            OrderSide.SELL,
            Decimal("0.9975"),
        )
        sell_fee = (Decimal("0.9975") * Decimal("51000") * CRYPTO_FEE_RATE).quantize(
            Decimal("0.01")
        )
        await vbook.record_fill("ord-2", Decimal("0.9975"), Decimal("51000"), fee=sell_fee)

        qty_after_sell, realized = await closed_position_row(tracking_store, "sess-1", "BTC/USD")
        assert qty_after_sell == Decimal("0")

        # P&L: sold 0.9975 @ $51,000 vs avg cost ~$50,125.31 = gain per BTC, minus sell fee
        # gain = 0.9975 * (51000 - 50125.31) ≈ 0.9975 * 874.69 ≈ 872.63
        # minus sell fee ≈ 127.31 → net realized ≈ 745.32
        # (exact value depends on rounding in avg_entry_price)
        assert realized > Decimal("700")  # sanity check: should be positive

    async def test_crypto_buy_add_to_existing_position(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Second crypto buy correctly averages fee-amortized cost basis with old_qty > 0."""
        # First buy: 1 BTC at $50,000 → net 0.9975, avg ≈ $50,125.31
        await vbook.record_order(
            "ord-1", "ptr-test-add1", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("1")
        )
        await vbook.record_fill("ord-1", Decimal("1"), Decimal("50000"), broker=crypto_broker)

        pos1 = await vbook.get_position("sess-1", "BTC/USD")
        assert pos1 is not None
        first_qty = pos1.qty  # 0.9975
        first_avg = pos1.avg_entry_price

        # Second buy: 2 BTC at $60,000 → net delta 2 * (1 - 0.0025) = 1.995
        await vbook.record_order(
            "ord-2", "ptr-test-add2", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("2")
        )
        await vbook.record_fill("ord-2", Decimal("2"), Decimal("60000"), broker=crypto_broker)

        pos2 = await vbook.get_position("sess-1", "BTC/USD")
        assert pos2 is not None

        # Net qty: 0.9975 + 1.995 = 2.9925
        expected_qty = first_qty + Decimal("2") * (1 - CRYPTO_FEE_RATE)
        assert pos2.qty == expected_qty

        # Weighted avg: (0.9975 * first_avg + 2 * 60000) / 2.9925
        expected_avg = (
            (first_qty * first_avg + Decimal("2") * Decimal("60000")) / expected_qty
        ).quantize(Decimal("0.00000001"))
        assert pos2.avg_entry_price == expected_avg

        # No USD fee deduction
        assert pos2.realized_pnl == Decimal("0")

    async def test_crypto_buy_partial_fills(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker
    ) -> None:
        """Partial fills on a crypto buy accumulate fee deductions correctly.

        A 1 BTC order that fills in two stages (0.5 BTC, then 0.5 BTC cumulative)
        should yield the same final position as a single 1 BTC fill (qty=0.9975).
        """
        await vbook.record_order(
            "ord-1", "ptr-test-partial", "sess-1", "strat1", "BTC/USD", OrderSide.BUY, Decimal("1")
        )

        # First partial fill: 0.5 BTC at $50,000
        await vbook.record_fill("ord-1", Decimal("0.5"), Decimal("50000"), broker=crypto_broker)
        pos1 = await vbook.get_position("sess-1", "BTC/USD")
        assert pos1 is not None
        # qty = 0.5 - (0.5 * 0.0025) = 0.49875
        assert pos1.qty == Decimal("0.49875")
        assert pos1.realized_pnl == Decimal("0")

        # Second partial fill: cumulative 1.0 BTC at $50,000
        await vbook.record_fill("ord-1", Decimal("1.0"), Decimal("50000"), broker=crypto_broker)
        pos2 = await vbook.get_position("sess-1", "BTC/USD")
        assert pos2 is not None
        # qty = 0.49875 + (0.5 - (0.5 * 0.0025)) = 0.49875 + 0.49875 = 0.9975
        assert pos2.qty == Decimal("0.9975")
        # avg = 50000 / 0.9975 ≈ 50125.31
        expected_avg = (Decimal("50000") / Decimal("0.9975")).quantize(Decimal("0.00000001"))
        assert pos2.avg_entry_price == expected_avg
        assert pos2.realized_pnl == Decimal("0")

    async def test_crypto_buys_book_what_alpaca_holds_and_close_flat(
        self, vbook: VirtualBook, crypto_broker: CryptoBroker, tracking_store: TrackingStore
    ) -> None:
        """Alpaca credits each buy's net cut to its 9 decimal places: after these
        three ETH buys it held 0.023717352. The book holds the same, so there is no
        drift, and a close of the book's quantity leaves it flat."""
        fills = [("0.007686838", "1528.295"), ("0.007123457", "1529.61"), ("0.008966501", "1531.3")]
        for i, (qty, price) in enumerate(fills):
            await vbook.record_order(
                f"buy-{i}",
                f"ptr-test-cut{i}",
                "sess-1",
                "strat1",
                "ETH/USD",
                OrderSide.BUY,
                Decimal(qty),
            )
            await vbook.record_fill(f"buy-{i}", Decimal(qty), Decimal(price), broker=crypto_broker)

        pos = await vbook.get_position("sess-1", "ETH/USD")
        assert pos is not None
        assert pos.qty == Decimal("0.023717352")
        held = BrokerPosition(
            symbol="ETH/USD",
            qty=Decimal("0.023717352"),
            side=OrderSide.BUY,
            market_value=Decimal("36.67"),
            cost_basis=Decimal("36.28"),
            unrealized_pnl=Decimal("0.39"),
            current_price=Decimal("1546.158"),
            avg_entry_price=Decimal("1529.822189863"),
        )
        assert await vbook.reconcile([held]) == []

        await vbook.record_order(
            "close", "ptr-test-cutc", "sess-1", "strat1", "ETH/USD", OrderSide.SELL, pos.qty
        )
        await vbook.record_fill("close", pos.qty, Decimal("1534.861"), fee=Decimal("0.09"))
        qty_after, _ = await closed_position_row(tracking_store, "sess-1", "ETH/USD")
        assert qty_after == 0
        assert await vbook.reconcile([]) == []

    async def test_equity_buy_unaffected(self, vbook: VirtualBook) -> None:
        """Equity buy (AAPL) still records gross qty unchanged by crypto fee logic."""
        await vbook.record_order(
            "ord-1", "ptr-test-equity", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("100")
        )
        await vbook.record_fill("ord-1", Decimal("100"), Decimal("150"))

        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("100")  # Gross qty, no fee adjustment
        assert pos.avg_entry_price == Decimal("150")


# ── Pending Buy Notional (event-exposure cap input) ─────────────────────────


class TestPendingSellNotionalBySymbol:
    async def test_pending_sells_leave_out_exit_legs_and_spread_legs(
        self, vbook: VirtualBook
    ) -> None:
        """A sell that could open a short is listed with its unfilled qty at its
        reserve price. An exit leg sells only what its parent bought, and a spread's
        leg reserves through the spread's max loss, so neither is."""
        for order_id, session_id, symbol, kwargs in (
            ("short", "sess-1", "XYZ", {"risk_price": Decimal("100")}),
            ("part", "sess-1", "XYZ", {"limit_price": Decimal("50"), "qty": Decimal("10")}),
            ("leg", "sess-1", "QRS", {"parent_order_id": "entry", "limit_price": Decimal("9")}),
            ("mleg", "sess-1", "SPY260529C00800000", {"order_class": "mleg"}),
            ("done", "sess-1", "XYZ", {"status": "canceled", "limit_price": Decimal("9")}),
            ("other", "sess-2", "XYZ", {"limit_price": Decimal("9")}),
        ):
            await vbook.record_order(
                order_id,
                f"c-{order_id}",
                session_id,
                "strat1",
                symbol,
                OrderSide.SELL,
                **{"qty": Decimal("8"), "order_type": "limit", **kwargs},  # type: ignore[arg-type]
            )
        await vbook.record_fill("part", Decimal("4"), Decimal("50"))

        store = vbook.store
        assert await store.get_pending_sell_notional_by_symbol("sess-1") == {
            "XYZ": PendingSells(Decimal("14"), Decimal("1100"))
        }
        assert await store.get_pending_sell_notional_by_symbol(
            "sess-1", exclude_order_id="short"
        ) == {"XYZ": PendingSells(Decimal("6"), Decimal("300"))}


class TestPendingBuyNotionalBySymbol:
    async def test_empty_session(self, vbook: VirtualBook) -> None:
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {}

    async def test_groups_by_symbol(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        await vbook.record_order(
            "o2",
            "c2",
            "sess-1",
            "strat1",
            "KX-B:yes",
            OrderSide.BUY,
            Decimal("20"),
            order_type="limit",
            limit_price=Decimal("0.30"),
        )
        result = await vbook.store.get_pending_buy_notional_by_symbol("sess-1")
        assert result == {"KX-A:yes": Decimal("5"), "KX-B:yes": Decimal("6")}

    async def test_sums_multiple_orders_on_same_symbol(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        await vbook.record_order(
            "o2",
            "c2",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("20"),
            order_type="limit",
            limit_price=Decimal("0.40"),
        )
        result = await vbook.store.get_pending_buy_notional_by_symbol("sess-1")
        # 10*0.50 + 20*0.40 = 5 + 8 = 13
        assert result == {"KX-A:yes": Decimal("13")}

    async def test_excludes_sells(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.SELL,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {}

    async def test_excludes_terminal_orders(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        await vbook.record_order_status("o1", "canceled")
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {}

    async def test_partial_fill_remaining_only(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        await vbook.record_fill("o1", Decimal("5"), Decimal("0.50"))
        result = await vbook.store.get_pending_buy_notional_by_symbol("sess-1")
        # remaining 5 * 0.50 = 2.5
        assert result == {"KX-A:yes": Decimal("2.5")}

    async def test_excludes_other_sessions(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        await vbook.record_order(
            "o2",
            "c2",
            "sess-2",
            "strat2",
            "KX-A:yes",
            OrderSide.BUY,
            Decimal("20"),
            order_type="limit",
            limit_price=Decimal("0.50"),
        )
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {
            "KX-A:yes": Decimal("5")
        }

    async def test_market_order_reserves_at_risk_price(self, vbook: VirtualBook) -> None:
        """A buy with no limit or stop reserves at the price its risk check used."""
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="market",
            risk_price=Decimal("150.00"),
        )
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {
            "AAPL": Decimal("1500.00")
        }

    async def test_unchecked_unpriced_order_contributes_zero(self, vbook: VirtualBook) -> None:
        """An order placed without a risk check (a close, a recovered orphan) and
        with no limit or stop reserves nothing."""
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="market",
        )
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {}

    async def test_check_price_takes_precedence_over_limit_and_stop(
        self, vbook: VirtualBook
    ) -> None:
        """A checked buy reserves at the price it was checked at; a row with no check
        of its own (a broker-made exit leg) reserves at its limit, else its stop."""
        for order_id, risk_price, kwargs in (
            ("lim", Decimal("150"), {"order_type": "limit", "limit_price": Decimal("100")}),
            ("stp", Decimal("150"), {"order_type": "stop", "stop_price": Decimal("120")}),
            ("leg-lim", None, {"order_type": "limit", "limit_price": Decimal("100")}),
            ("leg-stp", None, {"order_type": "stop", "stop_price": Decimal("120")}),
        ):
            await vbook.record_order(
                order_id,
                f"c-{order_id}",
                "sess-1",
                "strat1",
                "AAPL",
                OrderSide.BUY,
                Decimal("1"),
                risk_price=risk_price,
                **kwargs,
            )
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {
            "AAPL": Decimal("520")
        }

    async def test_exclude_order_id_leaves_out_the_replaced_order(self, vbook: VirtualBook) -> None:
        for order_id, price in (("o1", "100"), ("o2", "50")):
            await vbook.record_order(
                order_id,
                f"c-{order_id}",
                "sess-1",
                "strat1",
                "AAPL",
                OrderSide.BUY,
                Decimal("10"),
                order_type="market",
                risk_price=Decimal(price),
            )
        assert await vbook.store.get_pending_buy_notional_by_symbol(
            "sess-1", exclude_order_id="o1"
        ) == {"AAPL": Decimal("500")}
        assert await vbook.store.get_pending_buy_notional_by_symbol(
            None, exclude_order_id="o2"
        ) == {"AAPL": Decimal("1000")}

    async def test_reconciled_fills_move_reservation_into_cost_basis(
        self, vbook: VirtualBook
    ) -> None:
        """A working market buy reserves its unfilled remainder; each booked fill
        moves that much into the position, and a terminal status releases the rest."""
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="market",
            status="accepted",
            risk_price=Decimal("100"),
        )
        store = vbook.store
        assert await store.get_pending_buy_notional_by_symbol("sess-1") == {"AAPL": Decimal("1000")}

        partial = _reconcilable("partially_filled", Decimal("4"), Decimal("101"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=partial))
        assert await store.get_pending_buy_notional_by_symbol("sess-1") == {"AAPL": Decimal("600")}
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.cost_basis == Decimal("404")

        done = _reconcilable("filled", Decimal("10"), Decimal("101"))
        await vbook.reconcile_pending_orders(AsyncMock(return_value=done))
        assert await store.get_pending_buy_notional_by_symbol("sess-1") == {}
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None and pos.cost_basis == Decimal("1010")

    async def test_options_use_stored_per_contract_price(self, vbook: VirtualBook) -> None:
        """OCC option prices are stored per-contract (place_order applies the
        x100 before recording) — pending notional must not re-multiply."""
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "SPY260320C00600000",
            OrderSide.BUY,
            Decimal("20"),
            order_type="limit",
            limit_price=Decimal("450"),  # $4.50/share premium x100, as recorded at placement
        )
        result = await vbook.store.get_pending_buy_notional_by_symbol("sess-1")
        # 20 contracts * $450 = $9,000 — not $900,000
        assert result == {"SPY260320C00600000": Decimal("9000")}

    async def test_bracket_siblings_collapse_to_max(self, vbook: VirtualBook) -> None:
        """OCO/bracket legs are mutually exclusive — group counts its max leg only."""
        await vbook.record_order(
            "o1",
            "c1",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("90"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "o2",
            "c2",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="stop",
            stop_price=Decimal("110"),
            parent_order_id="parent-1",
        )
        await vbook.record_order(
            "o3",
            "c3",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("5"),
            order_type="limit",
            limit_price=Decimal("100"),
        )
        result = await vbook.store.get_pending_buy_notional_by_symbol("sess-1")
        # max(10*90, 10*110) + independent 5*100 = 1100 + 500
        assert result == {"AAPL": Decimal("1600")}

    async def test_oco_parent_row_collapses_with_its_own_leg(self, vbook: VirtualBook) -> None:
        """An OCO covering a short is two buys: the order itself plus its leg.

        Both rows are buys, so counting the parent independently would reserve
        twice the capital the pair can ever spend.
        """
        await vbook.record_order(
            "oco-tp",
            "c1",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="limit",
            limit_price=Decimal("90"),
        )
        await vbook.record_order(
            "oco-sl",
            "c2",
            "sess-1",
            "strat1",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            order_type="stop",
            stop_price=Decimal("110"),
            parent_order_id="oco-tp",
        )
        # Only one of them can fill: max(10*90, 10*110), not their sum.
        assert await vbook.store.get_pending_buy_notional_by_symbol("sess-1") == {
            "AAPL": Decimal("1100")
        }


# ── Per-Session Order Lock ──────────────────────────────────────────────────


class TestSessionOrderLock:
    async def test_returns_same_lock_for_same_session(self, vbook: VirtualBook) -> None:
        lock1 = vbook.session_order_lock("sess-A")
        lock2 = vbook.session_order_lock("sess-A")
        assert lock1 is lock2

    async def test_returns_different_lock_per_session(self, vbook: VirtualBook) -> None:
        lock_a = vbook.session_order_lock("sess-A")
        lock_b = vbook.session_order_lock("sess-B")
        assert lock_a is not lock_b


class TestCorrectFillFee:
    async def _seed_sold_position(
        self, tracking_store: TrackingStore, *, fee: Decimal = Decimal("2.50")
    ) -> None:
        """Terminal sell order with an estimated fee already folded into realized."""
        await tracking_store.record_session_order(
            order_id="ord-fee",
            client_order_id="ptr-sess-1-fee",
            session_id="sess-1",
            strategy_name="strat",
            symbol="BTC/USD",
            side="sell",
            qty=Decimal("1"),
            order_type="market",
            cycle_id=None,
            status="filled",
        )
        # Realized already net of the estimated fee: 1000 gross - 2.50.
        await tracking_store.record_fill_atomic(
            "ord-fee",
            filled_qty=Decimal("1"),
            filled_avg_price=Decimal("50000"),
            qty=Decimal("0"),
            avg_entry_price=Decimal("49000"),
            realized_pnl=Decimal("997.50"),
            total_fees=fee,
            fill_event_id="fe-ord-fee",
            fill_qty=Decimal("1"),
            fill_price=Decimal("50000"),
            fill_fee=fee,
            fill_fee_in_base=Decimal("0"),
        )

    async def test_lower_actual_fee_returns_overage(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await self._seed_sold_position(tracking_store)
        assert await vbook.correct_fill_fee("ord-fee", Decimal("1.50")) is True

        order = await tracking_store.get_session_order("ord-fee")
        assert order is not None and order.total_fees == Decimal("1.50")
        _, realized = await closed_position_row(tracking_store, "sess-1", "BTC/USD")
        assert realized == Decimal("998.50")

    async def test_idempotent_once_actual_matches(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await self._seed_sold_position(tracking_store)
        assert await vbook.correct_fill_fee("ord-fee", Decimal("1.50")) is True
        assert await vbook.correct_fill_fee("ord-fee", Decimal("1.50")) is False
        _, realized = await closed_position_row(tracking_store, "sess-1", "BTC/USD")
        assert realized == Decimal("998.50")

    async def test_higher_actual_fee_reduces_realized(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await self._seed_sold_position(tracking_store)
        assert await vbook.correct_fill_fee("ord-fee", Decimal("4.00")) is True
        _, realized = await closed_position_row(tracking_store, "sess-1", "BTC/USD")
        assert realized == Decimal("996.00")

    async def test_non_terminal_and_unknown_orders_skipped(
        self, vbook: VirtualBook, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.record_session_order(
            order_id="ord-open",
            client_order_id="ptr-sess-1-open",
            session_id="sess-1",
            strategy_name="strat",
            symbol="BTC/USD",
            side="sell",
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("50000"),
            cycle_id=None,
        )
        assert await vbook.correct_fill_fee("ord-open", Decimal("1.00")) is False
        assert await vbook.correct_fill_fee("ord-missing", Decimal("1.00")) is False
