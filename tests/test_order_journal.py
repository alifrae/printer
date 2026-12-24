"""The order and fee journals: every orders rewrite archives the prior row, every
fill journals the fees it applied, and any past instant rebuilds exactly from them."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock

import pytest

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.fees import CRYPTO_FEE_RATE
from printer.core.ledger_check import load_session_journals, replay_session, verify_session_ledger
from printer.core.virtual_book import AdjustmentPlan, BrokerOrderInfo, VirtualBook
from printer.support.utils import ZERO
from printer.tracking.models import OrderLog
from printer.tracking.slice import SliceSpec, build_session_slice
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderSide, OrderStatus, OrderType, TimeInForce
from tests.helpers import (
    JournalGuard,
    guard_journals,
    make_settings,
    store_clock,
    ticking_datetime,
    unguarded,
)

_SID = "s-journal"
T0 = datetime(2026, 9, 28, 14, 0, tzinfo=UTC)
_TICK = timedelta(seconds=1)
_MICRO = timedelta(microseconds=1)


def _columns(conn: sqlite3.Connection, table: str) -> dict[str, tuple[object, ...]]:
    """Each column's type, NOT NULL and default."""
    return {r[1]: (r[2], r[3], r[4]) for r in conn.execute(f"PRAGMA table_info('{table}')")}


async def _rows(
    store: TrackingStore, sql: str, params: tuple[object, ...] = ()
) -> list[dict[str, object]]:
    cursor = await store._conn.execute(sql, params)
    return [dict(r) for r in await cursor.fetchall()]


class TestSchema:
    async def test_order_versions_mirror_every_orders_column(self, tmp_path: Path) -> None:
        async with await TrackingStore.create(db_path=tmp_path / "t.db"):
            pass
        conn = sqlite3.connect(tmp_path / "t.db")
        try:
            orders = _columns(conn, "orders")
            versions = _columns(conn, "order_versions")
            fills = _columns(conn, "fill_events")
        finally:
            conn.close()
        # Every orders column, defined alike; versions add only their key and stamp.
        assert {c: versions[c] for c in orders if c in versions} == orders
        assert set(versions) - set(orders) == {"id", "superseded_at"}
        assert (fills["fee"], fills["fee_in_base"]) == (("TEXT", 0, None), ("TEXT", 0, None))

    async def test_archive_follows_the_live_schema(self, tmp_path: Path) -> None:
        """A column a later migration adds to both tables is archived by code
        that predates it."""
        db = tmp_path / "t.db"
        async with await TrackingStore.create(db_path=db):
            pass
        conn = sqlite3.connect(db)
        conn.executescript(
            "ALTER TABLE orders ADD COLUMN venue TEXT; "
            "ALTER TABLE order_versions ADD COLUMN venue TEXT;"
        )
        conn.close()
        async with await TrackingStore.create(db_path=db) as store:
            await _record(store, "o1")
            with unguarded(store):
                await store._write("UPDATE orders SET venue = 'arca' WHERE order_id = 'o1'")
            await store.update_session_order("o1", status="accepted")
            [version] = await _rows(store, "SELECT venue FROM order_versions")
        assert version["venue"] == "arca"


class TestJournalGuard:
    def _run(self, *statements: str) -> list[str]:
        guard = JournalGuard()
        for sql in statements:
            guard.trace(sql)
        return guard.violations

    def test_archived_update_and_journaled_ledger_write_pass(self) -> None:
        assert not self._run(
            "BEGIN IMMEDIATE",
            "INSERT INTO order_versions (superseded_at, order_id) SELECT 't', order_id FROM orders",
            "UPDATE orders SET status = 'filled' WHERE order_id = 'o1'",
            "INSERT INTO session_positions (session_id) VALUES ('s')",
            "INSERT INTO fill_events (id) VALUES ('f')",
            "COMMIT",
        )

    def test_unarchived_update_and_unjournaled_ledger_write_flagged(self) -> None:
        violations = self._run(
            "BEGIN IMMEDIATE",
            "INSERT INTO order_versions (superseded_at, order_id) SELECT 't', order_id FROM orders",
            "UPDATE orders SET status = 'filled' WHERE order_id = 'o1'",
            "UPDATE orders SET status = 'canceled' WHERE order_id = 'o1'",
            "COMMIT",
            "UPDATE session_positions SET qty = '1'",
        )
        assert [v.split(":")[0] for v in violations] == [
            "orders UPDATE without its archived version",
            "position write with no journal row",
        ]

    def test_rolled_back_writes_are_not_checked(self) -> None:
        assert not self._run(
            "BEGIN IMMEDIATE", "UPDATE session_positions SET qty = '1'", "ROLLBACK"
        )

    async def test_unguarded_lets_a_test_write_around_the_journals(self, tmp_path: Path) -> None:
        async with await TrackingStore.create(db_path=tmp_path / "t.db") as store:
            guard = await guard_journals(store)
            await _record(store, "o1")
            with unguarded(store):
                await store._write("UPDATE orders SET status = 'x' WHERE order_id = 'o1'")
            assert not guard.violations
            await store._write("UPDATE orders SET status = 'y' WHERE order_id = 'o1'")
            assert len(guard.violations) == 1


async def _record(store: TrackingStore, order_id: str, *, symbol: str = "AAPL") -> None:
    await store.record_session_order(
        order_id=order_id,
        client_order_id=f"c-{order_id}",
        session_id=_SID,
        strategy_name="st",
        symbol=symbol,
        side="buy",
        qty=Decimal("10"),
        status="accepted",
    )


class TestStoreWrites:
    async def test_order_update_archives_the_prior_row_at_its_own_time(
        self, tracking_store: TrackingStore
    ) -> None:
        with store_clock(T0):
            await _record(tracking_store, "o1")
        prior = (await _rows(tracking_store, "SELECT * FROM orders"))[0]
        with store_clock(T0 + _TICK):
            await tracking_store.update_session_order("o1", status="canceled")

        [version] = await _rows(tracking_store, "SELECT * FROM order_versions")
        assert version.pop("superseded_at") == (T0 + _TICK).isoformat()
        assert version.pop("id") == 1
        assert version == prior
        order = await tracking_store.get_session_order("o1")
        assert order is not None and order.updated_at == T0 + _TICK

    async def test_conditional_status_write_misses_a_row_that_moved_on(
        self, tracking_store: TrackingStore
    ) -> None:
        """A status write conditioned on a status the row no longer holds
        changes nothing and archives nothing."""
        await _record(tracking_store, "o1")
        await tracking_store.update_session_order("o1", status="canceled")

        assert not await tracking_store.update_session_order(
            "o1", status="accepted", if_status="new"
        )
        assert await tracking_store.update_session_order(
            "o1", status="expired", if_status="canceled"
        )

        versions = await _rows(tracking_store, "SELECT status FROM order_versions ORDER BY id")
        assert [v["status"] for v in versions] == ["accepted", "canceled"]
        order = await tracking_store.get_session_order("o1")
        assert order is not None and order.status == "expired"

    async def test_fill_journals_its_fees_with_one_timestamp(
        self, tracking_store: TrackingStore
    ) -> None:
        await _record(tracking_store, "o1")
        with store_clock(T0):
            await tracking_store.record_fill_atomic(
                "o1",
                Decimal("10"),
                Decimal("150"),
                Decimal("10"),
                Decimal("150"),
                Decimal("-0.05"),
                Decimal("0.05"),
                fill_event_id="f1",
                fill_qty=Decimal("10"),
                fill_price=Decimal("150"),
                fill_fee=Decimal("0.05"),
                fill_fee_in_base=Decimal("0"),
            )
        [fill] = await tracking_store.get_fill_events_for_replay(_SID)
        assert (fill.fee, fill.fee_in_base, fill.timestamp) == (Decimal("0.05"), ZERO, T0)
        # The order row supplies the rest of the fill's record.
        assert (fill.session_id, fill.symbol, fill.side, fill.total_qty, fill.order_type) == (
            _SID,
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
            "market",
        )
        [version] = await _rows(tracking_store, "SELECT superseded_at FROM order_versions")
        [position] = await tracking_store.get_session_positions(_SID)
        order = await tracking_store.get_session_order("o1")
        assert order is not None
        assert {version["superseded_at"], position["updated_at"]} == {T0.isoformat()}
        assert order.updated_at == order.filled_at == T0

    async def test_fee_correction_is_journaled_without_bumping_the_order(
        self, tracking_store: TrackingStore
    ) -> None:
        vbook = VirtualBook(tracking_store)
        with store_clock(T0):
            await _record(tracking_store, "o1", symbol="BTC/USD")
            await vbook.record_fill("o1", Decimal("10"), Decimal("100"), Decimal("2.50"))
            await vbook.record_order_status("o1", "filled")
        with store_clock(T0 + _TICK):
            assert await vbook.correct_fill_fee("o1", Decimal("1.75"))

        [correction] = await tracking_store.get_fee_corrections_for_replay(_SID)
        assert (correction.fees_before, correction.fees_after, correction.corrected_at) == (
            Decimal("2.50"),
            Decimal("1.75"),
            T0 + _TICK,
        )
        order = await tracking_store.get_session_order("o1")
        assert order is not None and order.total_fees == Decimal("1.75")
        assert order.updated_at == T0  # a true-up isn't an order event
        versions = await _rows(tracking_store, "SELECT * FROM order_versions ORDER BY id")
        assert (versions[-1]["total_fees"], versions[-1]["superseded_at"]) == (
            "2.50",
            (T0 + _TICK).isoformat(),
        )
        [position] = await tracking_store.get_session_positions(_SID)
        assert (str(position["realized_pnl"]), position["updated_at"]) == (
            "-1.75",
            (T0 + _TICK).isoformat(),
        )

    async def test_fee_correction_without_an_order_or_position_raises_and_writes_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        await _record(tracking_store, "o1")
        for order_id in ("o1", "missing"):
            with pytest.raises(RuntimeError, match=order_id):
                await tracking_store.apply_fee_correction(
                    order_id=order_id, total_fees=Decimal("1")
                )
        order = await tracking_store.get_session_order("o1")
        assert order is not None and order.total_fees == ZERO
        for table in ("order_versions", "fee_corrections"):
            assert await tracking_store._count(f"SELECT COUNT(*) FROM {table}") == 0

    async def test_fill_on_a_missing_order_raises_and_writes_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        with pytest.raises(RuntimeError, match="missing"):
            await tracking_store.record_fill_atomic(
                "missing",
                Decimal("1"),
                Decimal("100"),
                Decimal("1"),
                Decimal("100"),
                Decimal("0"),
                Decimal("0"),
                fill_event_id="f1",
                fill_qty=Decimal("1"),
                fill_price=Decimal("100"),
                fill_fee=Decimal("0"),
                fill_fee_in_base=Decimal("0"),
            )
        for table in ("fill_events", "session_positions", "order_versions"):
            assert await tracking_store._count(f"SELECT COUNT(*) FROM {table}") == 0


class TestVirtualBookFeeJournal:
    """Each fill journals exactly what it applied to the position."""

    async def _fill(
        self,
        vbook: VirtualBook,
        order_id: str,
        side: OrderSide,
        qty: str,
        price: str,
        fee: str = "0",
        *,
        symbol: str = "AAPL",
        in_base: str = "0",
    ) -> None:
        if await vbook._store.get_session_order(order_id) is None:
            await vbook.record_order(
                order_id, f"c-{order_id}", _SID, "st", symbol, side, Decimal("10")
            )
        broker = Mock()
        broker.estimate_fee_in_base = Mock(return_value=Decimal(in_base))
        await vbook.record_fill(order_id, Decimal(qty), Decimal(price), Decimal(fee), broker=broker)

    async def _journal(self, store: TrackingStore) -> list[tuple[Decimal | None, ...]]:
        return [(f.fee, f.fee_in_base) for f in await store.get_fill_events_for_replay(_SID)]

    async def test_in_base_buy_journals_its_base_fee_and_no_usd(
        self, tracking_store: TrackingStore
    ) -> None:
        vbook = VirtualBook(tracking_store)
        await self._fill(
            vbook, "o1", OrderSide.BUY, "1", "60000", "150", symbol="BTC/USD", in_base="0.0025"
        )
        assert await self._journal(tracking_store) == [(ZERO, Decimal("0.0025"))]

    async def test_buy_covering_a_short_journals_the_base_fee_charged(
        self, tracking_store: TrackingStore
    ) -> None:
        """The cover applies no base-asset fee, and its replay doesn't either."""
        vbook = VirtualBook(tracking_store)
        await self._fill(vbook, "o1", OrderSide.SELL, "5", "100", "0.01")
        await self._fill(vbook, "o2", OrderSide.BUY, "5", "90", in_base="0.0125")
        assert await self._journal(tracking_store) == [
            (Decimal("0.01"), ZERO),
            (ZERO, Decimal("0.0125")),
        ]
        position = await tracking_store.get_session_position(_SID, "AAPL")
        assert position is not None and Decimal(position["qty"]) == 0
        replayed = replay_session(await load_session_journals(tracking_store, _SID))["AAPL"]
        assert replayed.fully_journaled
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_partial_fills_journal_each_fee_delta_and_a_decrease_as_zero(
        self, tracking_store: TrackingStore
    ) -> None:
        vbook = VirtualBook(tracking_store)
        await self._fill(vbook, "o1", OrderSide.BUY, "4", "100", "0.02")
        await self._fill(vbook, "o1", OrderSide.BUY, "8", "100", "0.05")
        await self._fill(vbook, "o1", OrderSide.BUY, "10", "100", "0.04")
        assert await self._journal(tracking_store) == [
            (Decimal("0.02"), ZERO),
            (Decimal("0.03"), ZERO),
            (ZERO, ZERO),
        ]


# ── Time travel: every instant of a scripted book rebuilds exactly ────────────


class _State(NamedTuple):
    """The orders and ledger rows at one instant, as stored."""

    orders: tuple[tuple[object, ...], ...]
    positions: tuple[tuple[object, ...], ...]


async def _state(conn: sqlite3.Connection | TrackingStore) -> _State:
    queries = (
        "SELECT * FROM orders ORDER BY order_id",
        "SELECT * FROM session_positions ORDER BY symbol",
    )
    if isinstance(conn, TrackingStore):
        rows = [
            tuple(tuple(r) for r in await (await conn._conn.execute(q)).fetchall()) for q in queries
        ]
    else:
        rows = [tuple(tuple(r) for r in conn.execute(q).fetchall()) for q in queries]
    return _State(*rows)


@dataclass
class _Status:
    value: str


@dataclass
class _BrokerView:
    """One order as reconciliation reads it from the broker."""

    status: _Status
    filled_qty: Decimal = ZERO
    filled_avg_price: Decimal | None = None
    total_fees: Decimal | None = None
    order_type: str | None = None
    stop_price: Decimal | None = None
    time_in_force: str | None = None
    expires_at: datetime | None = None
    extended_hours: bool | None = None


class _Broker:
    """What the broker shows per order; an order not set shows as recorded."""

    def __init__(self) -> None:
        self.views: dict[str, _BrokerView] = {}

    def show(self, order_id: str, status: OrderStatus, **fields: object) -> None:
        self.views[order_id] = _BrokerView(_Status(status.value), **fields)  # type: ignore[arg-type]

    async def fetch(self, row: OrderLog) -> _BrokerView:
        return self.views.get(row.order_id) or _BrokerView(
            _Status(row.status),
            filled_qty=row.filled_qty or ZERO,
            filled_avg_price=row.filled_avg_price,
            total_fees=row.total_fees,
        )


def _leg(order_id: str, order_type: OrderType, **prices: Decimal) -> Order:
    return Order(
        id=order_id,
        symbol="MSFT",
        qty=Decimal("5"),
        filled_qty=ZERO,
        side=OrderSide.SELL,
        order_type=order_type,
        time_in_force=TimeInForce.GTC,
        status=OrderStatus.HELD,
        client_order_id=f"leg-{order_id}",
        **prices,
    )


class _Book(NamedTuple):
    db: Path
    store: TrackingStore
    # Each committed write's instant and the state it left, in order.
    history: list[tuple[datetime, _State]]


async def _script(store: TrackingStore, alpaca: AlpacaBroker) -> None:
    """A session's book through every kind of order and ledger write."""
    vbook = VirtualBook(store)
    broker = _Broker()

    async def reconcile() -> None:
        await vbook.reconcile_pending_orders(broker.fetch, broker=alpaca)

    async def order(order_id: str, symbol: str, side: OrderSide, qty: str, **kw: object) -> None:
        await vbook.record_order(
            order_id, f"ptr-{_SID[:8]}-{order_id}", _SID, "st", symbol, side, Decimal(qty), **kw
        )  # type: ignore[arg-type]

    # Statuses walk; a TIF is backfilled; a partial fill (plus the redundant
    # status write after it), then the rest.
    await order("buy", "AAPL", OrderSide.BUY, "10", order_type="limit", limit_price=Decimal("150"))
    broker.show("buy", OrderStatus.ACCEPTED, time_in_force="day")
    await reconcile()
    broker.show("buy", OrderStatus.NEW, time_in_force="day")
    await reconcile()
    for status, filled, average, fees in (
        (OrderStatus.PARTIALLY_FILLED, "4", "150", "0.02"),
        (OrderStatus.FILLED, "10", "151", "0.05"),
    ):
        broker.show(
            "buy",
            status,
            filled_qty=Decimal(filled),
            filled_avg_price=Decimal(average),
            total_fees=Decimal(fees),
        )
        await reconcile()

    # A trailing stop walks, then is canceled.
    await order(
        "trail",
        "AAPL",
        OrderSide.SELL,
        "10",
        order_type="trailing_stop",
        trail_percent=Decimal("2"),
    )
    for trigger in ("147", "148.25", "149.5"):
        broker.show(
            "trail",
            OrderStatus.NEW,
            order_type=OrderType.TRAILING_STOP,
            stop_price=Decimal(trigger),
            time_in_force="gtc",
        )
        await reconcile()
    await vbook.record_order_status("trail", "canceled")

    # A sell re-priced; the broker had filled part of the original first.
    await order("sell", "AAPL", OrderSide.SELL, "5", order_type="limit", limit_price=Decimal("160"))
    original = await store.get_session_order("sell")
    assert original is not None
    await vbook.record_replacement(
        original,
        "sell-2",
        "ptr-sell-2",
        qty=Decimal("5"),
        order_type="limit",
        limit_price=Decimal("158"),
        stop_price=None,
        trail_percent=None,
        time_in_force="day",
        expires_at=None,
        extended_hours=False,
        cycle_id=None,
        risk_price=None,
        filled_qty=Decimal("0"),
        filled_avg_price=None,
        total_fees=Decimal("0"),
    )
    broker.show(
        "sell",
        OrderStatus.REPLACED,
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("160"),
        total_fees=Decimal("0.01"),
    )
    await vbook.verify_replaced_order_fills(broker.fetch, broker=alpaca)
    broker.show("sell-2", OrderStatus.CANCELED)
    await reconcile()

    # A bracket: the entry fills, the take-profit fills, the stop is canceled.
    await order("entry", "MSFT", OrderSide.BUY, "5", order_class="bracket")
    await vbook.record_leg_orders(
        "entry",
        [
            _leg("tp", OrderType.LIMIT, limit_price=Decimal("420")),
            _leg("sl", OrderType.STOP, stop_price=Decimal("390")),
        ],
        _SID,
        "st",
        "MSFT",
    )
    broker.show(
        "entry", OrderStatus.FILLED, filled_qty=Decimal("5"), filled_avg_price=Decimal("400")
    )
    broker.show("tp", OrderStatus.NEW)
    await reconcile()
    broker.show(
        "tp",
        OrderStatus.FILLED,
        filled_qty=Decimal("5"),
        filled_avg_price=Decimal("420"),
        total_fees=Decimal("0.03"),
    )
    broker.show("sl", OrderStatus.CANCELED)
    await reconcile()

    # An order the book never recorded, recovered from the broker with its fill.
    await vbook.reconcile_orphaned_orders(
        _SID,
        "st",
        [
            BrokerOrderInfo(
                order_id="orphan",
                client_order_id=f"ptr-{_SID[:8]}-orphan",
                symbol="NVDA",
                side=OrderSide.BUY,
                qty=Decimal("3"),
                filled_qty=Decimal("3"),
                filled_avg_price=Decimal("100"),
                status="filled",
                total_fees=Decimal("0.01"),
                order_type="market",
            )
        ],
        broker=alpaca,
    )

    # A Kalshi order partly filled, the rest canceled by the venue; then settled.
    contract = "KXJOURNAL-26DEC31:yes"
    await order(
        "kx", contract, OrderSide.BUY, "10", order_type="limit", limit_price=Decimal("0.40")
    )
    await vbook.record_fill("kx", Decimal("4"), Decimal("0.40"), Decimal("0.07"))
    kx = await store.get_session_order("kx")
    assert kx is not None
    assert not await vbook.record_confirmed_cancel(kx, Decimal("6"))

    # Crypto: the buy's fee in BTC, the sell's in USD, flat to exactly zero; the
    # sell's estimated fee later trued up.
    await order("btc-buy", "BTC/USD", OrderSide.BUY, "0.1")
    await vbook.record_fill("btc-buy", Decimal("0.1"), Decimal("70000"), broker=alpaca)
    net = Decimal("0.1") * (1 - CRYPTO_FEE_RATE)
    await order("btc-sell", "BTC/USD", OrderSide.SELL, str(net))
    usd_fee = (net * Decimal("71000") * CRYPTO_FEE_RATE).quantize(Decimal("0.01"))
    await vbook.record_fill("btc-sell", net, Decimal("71000"), usd_fee, broker=alpaca)
    await vbook.record_order_status("btc-sell", "filled")
    assert await vbook.correct_fill_fee("btc-sell", usd_fee - Decimal("0.40"))

    assert await vbook.record_settlement(_SID, contract, Decimal("1"))
    [adjusted] = await vbook.record_position_adjustments(
        [
            AdjustmentPlan(
                session_id=_SID,
                symbol="NVDA",
                kind="forward_split",
                old_rate=Decimal("1"),
                new_rate=Decimal("2"),
                expected_qty=Decimal("3"),
                expected_avg=Decimal("100"),
                source="alpaca_announcement",
                corporate_action_id="ca-1",
            )
        ]
    )
    assert adjusted.qty_after == Decimal("6")


@pytest.fixture
async def book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Book]:
    clock = ticking_datetime(T0, _TICK)
    monkeypatch.setattr("printer.tracking._helpers.datetime", clock)
    db = tmp_path / "book.db"
    store = await TrackingStore.create(db_path=db)
    alpaca = AlpacaBroker(make_settings())
    guard = await guard_journals(store)
    await store.create_session(_SID, "st", "noop", "m")
    history: list[tuple[datetime, _State]] = []
    committed = store._transaction

    @asynccontextmanager
    async def recording() -> AsyncIterator[None]:
        outermost = store._tx_owner is not asyncio.current_task()
        async with committed():
            yield
        if outermost:
            history.append((clock.last, await _state(store)))

    monkeypatch.setattr(store, "_transaction", recording)
    try:
        await _script(store, alpaca)
        monkeypatch.undo()
        yield _Book(db, store, history)
    finally:
        await alpaca.close()
        await store.close()
    assert not guard.violations


def _instants(history: list[tuple[datetime, _State]]) -> Iterator[tuple[datetime, _State]]:
    """Every write's instant and the moment before it, with the state then."""
    before = _State((), ())
    for written, state in history:
        yield written - _MICRO, before
        yield written, state
        before = state


class TestTimeTravel:
    async def test_the_script_covers_every_journaled_write(self, book: _Book) -> None:
        store = book.store
        writes = [w for w, _ in book.history]
        assert writes == sorted(set(writes)), "each write needs its own instant"
        counts = {
            table: await store._count(f"SELECT COUNT(*) FROM {table}")
            for table in (
                "order_versions",
                "fee_corrections",
                "settlements",
                "position_adjustments",
            )
        }
        assert counts["order_versions"] >= 20 and counts["fee_corrections"] == 1
        assert counts["settlements"] == counts["position_adjustments"] == 1
        btc = await store.get_session_position(_SID, "BTC/USD")
        assert btc is not None and Decimal(btc["qty"]) == 0
        assert await verify_session_ledger(store, _SID) == []
        replayed = replay_session(await load_session_journals(store, _SID))
        assert all(p.fully_journaled for p in replayed.values())

    async def test_slices_rebuild_every_instant_exactly(self, book: _Book, tmp_path: Path) -> None:
        for n, (at, expected) in enumerate(_instants(book.history)):
            dest = tmp_path / f"slice-{n}.db"
            assert await build_session_slice(book.db, dest, SliceSpec(_SID, at, None, 0)) == 0
            conn = sqlite3.connect(dest)
            try:
                assert await _state(conn) == expected, at
            finally:
                conn.close()

    async def test_replay_rebuilds_every_instant_exactly(self, book: _Book) -> None:
        journals = await load_session_journals(book.store, _SID)
        for at, expected in _instants(book.history):
            replayed = replay_session(journals, at)
            assert all(p.fully_journaled for p in replayed.values())
            assert {
                symbol: (
                    str(p.qty),
                    str(p.avg_entry_price),
                    str(p.realized_pnl),
                    p.updated_at.isoformat(),
                    p.opened_at.isoformat() if p.opened_at else None,
                )
                for symbol, p in replayed.items()
            } == {row[1]: row[2:] for row in expected.positions}, at
