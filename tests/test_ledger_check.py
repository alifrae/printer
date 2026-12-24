"""Tests for the ledger replay invariant."""

import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, Mock

import pytest

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.fees import CRYPTO_FEE_RATE
from printer.core.ledger_check import (
    ReplayedPosition,
    SessionJournals,
    load_session_journals,
    replay_position,
    replay_session,
    run_ledger_check,
    verify_session_ledger,
)
from printer.core.virtual_book import IncomeAttribution, IncomePlan, IncomeStatus, VirtualBook
from printer.support.alerts import AlertEvent, AlertManager
from printer.tracking.models import (
    FeeCorrection,
    FillEvent,
    IncomeCredit,
    OrderFee,
    Session,
    SettlementRecord,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import IncomeActivity, OrderSide
from tests.helpers import make_settings, seed_position, unguarded

_SID = "sess-ledger1"


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


async def _place_and_fill(
    vbook: VirtualBook,
    order_id: str,
    symbol: str,
    side: OrderSide,
    qty: Decimal,
    price: Decimal,
    fee: Decimal = Decimal("0"),
    broker: object = None,
) -> None:
    await vbook.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{_SID[:8]}-{order_id}",
        session_id=_SID,
        strategy_name="strat",
        symbol=symbol,
        side=side,
        qty=qty,
    )
    await vbook.record_fill(order_id, qty, price, fee, broker=broker)  # type: ignore[arg-type]


async def _unjournal_fees(store: TrackingStore, *order_ids: str) -> None:
    """Blank these orders' fill fees, as code from before the fee journal wrote them."""
    for order_id in order_ids:
        await store._write(
            "UPDATE fill_events SET fee = NULL, fee_in_base = NULL WHERE order_id = ?", (order_id,)
        )


async def _replayed(store: TrackingStore, symbol: str) -> ReplayedPosition:
    return replay_session(await load_session_journals(store, _SID))[symbol]


async def _corrupt(store: TrackingStore, column: str, value: str, symbol: str) -> None:
    with unguarded(store):
        await store._write(
            f"UPDATE session_positions SET {column} = ? WHERE session_id = ? AND symbol = ?",
            (value, _SID, symbol),
        )


@pytest.fixture
async def alpaca() -> AsyncIterator[AlpacaBroker]:
    """A real AlpacaBroker, for its fee math only."""
    broker = AlpacaBroker(make_settings())
    try:
        yield broker
    finally:
        await broker.close()


class TestVerifySessionLedger:
    async def test_clean_history_reconciles(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        # Long round trip with fees, partial close, then a short round trip.
        await _place_and_fill(
            vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"), Decimal("0.05")
        )
        await _place_and_fill(
            vbook, "o2", "AAPL", OrderSide.SELL, Decimal("4"), Decimal("160"), Decimal("0.02")
        )
        await _place_and_fill(vbook, "o3", "AAPL", OrderSide.SELL, Decimal("6"), Decimal("155"))
        await _place_and_fill(vbook, "o4", "TSLA", OrderSide.SELL, Decimal("5"), Decimal("200"))
        await _place_and_fill(vbook, "o5", "TSLA", OrderSide.BUY, Decimal("5"), Decimal("190"))
        assert await verify_session_ledger(tracking_store, _SID) == []
        assert (await _replayed(tracking_store, "AAPL")).fully_journaled

    async def test_fee_correction_stays_clean(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(
            vbook, "o1", "BTC/USD", OrderSide.SELL, Decimal("0.5"), Decimal("60000"), Decimal("75")
        )
        await tracking_store.update_session_order("o1", status="filled")
        assert await vbook.correct_fill_fee("o1", Decimal("61.50"))
        assert await verify_session_ledger(tracking_store, _SID) == []
        assert (await _replayed(tracking_store, "BTC/USD")).fully_journaled

    async def test_settlement_and_reopen_reconciles(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        symbol = "KXTEST-26DEC31:yes"
        await _place_and_fill(vbook, "o1", symbol, OrderSide.BUY, Decimal("10"), Decimal("0.40"))
        assert await vbook.record_settlement(_SID, symbol, Decimal("1"))
        await _place_and_fill(vbook, "o2", symbol, OrderSide.BUY, Decimal("5"), Decimal("0.30"))
        assert await verify_session_ledger(tracking_store, _SID) == []

    @pytest.mark.parametrize(
        ("side", "close", "price", "left", "realized"),
        [
            (OrderSide.BUY, "4", "110", "6", "40"),  # long 10 @ 100: sell 4 at 110
            (OrderSide.SELL, "-4", "90", "-6", "40"),  # short 10 @ 100: cover 4 at 90
            (OrderSide.BUY, "10", "95", "0", "-50"),  # the whole position, named
        ],
        ids=["long_part", "short_part", "whole"],
    )
    async def test_part_settlement_reconciles(
        self,
        tracking_store: TrackingStore,
        vbook: VirtualBook,
        side: OrderSide,
        close: str,
        price: str,
        left: str,
        realized: str,
    ) -> None:
        """A settlement of part of a position closes that part at its price; the
        rest stays at its entry, and the replay agrees."""
        await _place_and_fill(vbook, "o1", "AAPL", side, Decimal("10"), Decimal("100"))
        assert await vbook.record_settlement(_SID, "AAPL", Decimal(price), qty=Decimal(close))
        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None
        assert (row["qty"], row["avg_entry_price"], row["realized_pnl"]) == (
            Decimal(left),
            Decimal("100"),
            Decimal(realized),
        )
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_settlement_pnl_replays_rounded_or_not(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A settlement booked before its P&L was rounded to 8 places, and one booked
        after, both replay to the ledger exactly: the replay adds each row's P&L."""
        qty, entry, payout = Decimal("250.37"), Decimal("0.61234567"), Decimal("1")
        for symbol in ("KX-OLD:no", "KX-NEW:no"):
            await _place_and_fill(vbook, f"o-{symbol}", symbol, OrderSide.BUY, qty, entry)
        row = await tracking_store.get_session_position(_SID, "KX-OLD:no")
        assert row is not None
        unrounded = qty * (payout - entry)
        # As record_settlement wrote it before rounding.
        await tracking_store.record_settlement(
            _SID,
            "KX-OLD:no",
            row["realized_pnl"] + unrounded,
            remaining_qty=Decimal(0),
            settlement_id="settle-old",
            qty=qty,
            avg_entry_price=entry,
            settlement_price=payout,
            pnl=unrounded,
        )
        assert await vbook.record_settlement(_SID, "KX-NEW:no", payout)

        pnls = {s.symbol: str(s.pnl) for s in await tracking_store.get_session_settlements(_SID)}
        assert pnls == {"KX-OLD:no": "97.0570146021", "KX-NEW:no": "97.05701460"}
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_settlements_carry_no_source_unless_given(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "KX-1:yes", OrderSide.BUY, Decimal("10"), Decimal("0.4"))
        assert await vbook.record_settlement(_SID, "KX-1:yes", Decimal("1"))
        [settled] = await tracking_store.get_session_settlements(_SID)
        assert (settled.source, settled.note) == (None, None)

    async def test_an_unknown_source_is_refused_on_read(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("100"))
        assert await vbook.record_settlement(_SID, "AAPL", Decimal("110"))
        with unguarded(tracking_store):
            await tracking_store._write("UPDATE settlements SET source = 'anyone'")
        with pytest.raises(ValueError, match="anyone"):
            await tracking_store.get_session_settlements(_SID)

    @pytest.mark.parametrize("close", ["12", "-4", "0"])
    async def test_settlement_beyond_or_against_the_position_is_refused(
        self, tracking_store: TrackingStore, vbook: VirtualBook, close: str
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("100"))
        with pytest.raises(ValueError, match="AAPL"):
            await vbook.record_settlement(_SID, "AAPL", Decimal("110"), qty=Decimal(close))
        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None and row["qty"] == Decimal("10")

    async def test_corrupted_realized_detected(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _corrupt(tracking_store, "realized_pnl", "25", "AAPL")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["realized_pnl"]
        assert mismatches[0].ledger == "25"

    async def test_corrupted_qty_detected(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _corrupt(tracking_store, "qty", "11", "AAPL")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["qty"]

    async def test_deleted_fill_row_detected(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _place_and_fill(vbook, "o2", "AAPL", OrderSide.SELL, Decimal("10"), Decimal("160"))
        await tracking_store._write("DELETE FROM fill_events WHERE order_id = 'o2'", ())
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert {m.field for m in mismatches} == {"qty", "realized_pnl"}

    async def test_unjournaled_nonzero_row_flagged(self, tracking_store: TrackingStore) -> None:
        await seed_position(tracking_store, _SID, "GHOST", "5", "100", "42")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["unjournaled_row"]

    async def test_unjournaled_all_zero_row_is_inert(self, tracking_store: TrackingStore) -> None:
        await seed_position(tracking_store, _SID, "GHOST", "0", "100", "0")
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_crypto_in_base_buy_replays_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        broker = Mock()
        broker.estimate_fee_in_base = Mock(return_value=Decimal("0.0025"))
        await _place_and_fill(
            vbook,
            "o1",
            "BTC/USD",
            OrderSide.BUY,
            Decimal("1"),
            Decimal("60000"),
            broker=broker,
        )
        replayed = await _replayed(tracking_store, "BTC/USD")
        assert (replayed.qty, replayed.fully_journaled) == (Decimal("0.9975"), True)
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_crypto_buy_with_phantom_usd_fee_stays_clean(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Reconcile-path shape: a gross USD fee estimate arrives alongside an
        in-base fee. The USD fee never touched realized, so it must not be
        persisted as applied — else the replay false-alarms forever."""
        broker = Mock()
        broker.estimate_fee_in_base = Mock(return_value=Decimal("0.0025"))
        await _place_and_fill(
            vbook,
            "o1",
            "BTC/USD",
            OrderSide.BUY,
            Decimal("1"),
            Decimal("60000"),
            fee=Decimal("150.00"),
            broker=broker,
        )
        order = await tracking_store.get_session_order("o1")
        assert order is not None
        assert order.total_fees == Decimal("0")
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_unjournaled_crypto_qty_drift_beyond_fee_bound_detected(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        broker = Mock()
        broker.estimate_fee_in_base = Mock(return_value=Decimal("0.02"))  # 2% — way past 0.5%
        await _place_and_fill(
            vbook,
            "o1",
            "BTC/USD",
            OrderSide.BUY,
            Decimal("1"),
            Decimal("60000"),
            broker=broker,
        )
        await _unjournal_fees(tracking_store, "o1")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["qty"]

    async def test_alpaca_crypto_round_trip_replays_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook, alpaca: AlpacaBroker
    ) -> None:
        """Buy 0.1 BTC with the fee taken in BTC, sell the net qty with a USD
        fee: the ledger closes to exactly 0 and the replay reproduces it. The
        same fills without their fee journal replay the gross buy — the
        realized gap that used to alert on every such round trip."""
        await _place_and_fill(
            vbook, "buy", "BTC/USD", OrderSide.BUY, Decimal("0.1"), Decimal("70000"), broker=alpaca
        )
        net = Decimal("0.1") * (1 - CRYPTO_FEE_RATE)
        usd_fee = (net * Decimal("70000") * CRYPTO_FEE_RATE).quantize(Decimal("0.01"))
        await _place_and_fill(
            vbook, "sell", "BTC/USD", OrderSide.SELL, net, Decimal("70000"), usd_fee, alpaca
        )
        row = await tracking_store.get_session_position(_SID, "BTC/USD")
        assert row is not None and Decimal(row["qty"]) == 0
        replayed = await _replayed(tracking_store, "BTC/USD")
        assert replayed.fully_journaled
        assert (replayed.qty, replayed.realized_pnl) == (Decimal(0), Decimal(row["realized_pnl"]))
        assert await verify_session_ledger(tracking_store, _SID) == []

        await _unjournal_fees(tracking_store, "buy", "sell")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["realized_pnl"]
        assert Decimal(mismatches[0].delta) > Decimal("17")

    async def test_alpaca_crypto_cut_buys_replay_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook, alpaca: AlpacaBroker
    ) -> None:
        """Buys whose net Alpaca cuts to 9 places, then a sale of all of it: the
        journaled in-base fees replay the cut quantities and the flat close."""
        for order_id, qty, price in (
            ("b1", "0.197859163", "59.471"),
            ("b2", "0.214347427", "59.4511"),
            ("b3", "0.230874519", "59.47"),
        ):
            await _place_and_fill(
                vbook,
                order_id,
                "SOL/USD",
                OrderSide.BUY,
                Decimal(qty),
                Decimal(price),
                broker=alpaca,
            )
        assert (await _replayed(tracking_store, "SOL/USD")).qty == Decimal("0.641473405")
        await _place_and_fill(
            vbook,
            "s1",
            "SOL/USD",
            OrderSide.SELL,
            Decimal("0.641473405"),
            Decimal("59.3"),
            Decimal("0.10"),
            alpaca,
        )
        replayed = await _replayed(tracking_store, "SOL/USD")
        assert (replayed.qty, replayed.fully_journaled) == (Decimal(0), True)
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_journaled_position_compares_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Drift inside the old tolerances is caught once a position is fully
        journaled, and still passes on one that isn't."""
        await _place_and_fill(
            vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"), Decimal("0.05")
        )
        await _place_and_fill(vbook, "o2", "MSFT", OrderSide.BUY, Decimal("10"), Decimal("400"))
        await _unjournal_fees(tracking_store, "o2")
        for symbol in ("AAPL", "MSFT"):
            row = await tracking_store.get_session_position(_SID, symbol)
            assert row is not None
            await _corrupt(
                tracking_store,
                "realized_pnl",
                str(Decimal(row["realized_pnl"]) + Decimal("0.005")),
                symbol,
            )
            await _corrupt(
                tracking_store,
                "avg_entry_price",
                str(Decimal(row["avg_entry_price"]) + Decimal("0.005")),
                symbol,
            )
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert {(m.symbol, m.field) for m in mismatches} == {
            ("AAPL", "realized_pnl"),
            ("AAPL", "avg_entry_price"),
        }

    async def test_journaled_crypto_qty_compares_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook, alpaca: AlpacaBroker
    ) -> None:
        await _place_and_fill(
            vbook, "o1", "BTC/USD", OrderSide.BUY, Decimal("1"), Decimal("60000"), broker=alpaca
        )
        await _corrupt(tracking_store, "qty", "0.99750001", "BTC/USD")
        mismatches = await verify_session_ledger(tracking_store, _SID)
        assert [m.field for m in mismatches] == ["qty"]

    async def test_legacy_fills_replay_as_a_fee_lump(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """Fills from before the fee journal apply no fees; their orders'
        total_fees come off realized as one lump, as the replay always did."""
        await _place_and_fill(
            vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"), Decimal("0.05")
        )
        await _place_and_fill(
            vbook, "o2", "AAPL", OrderSide.SELL, Decimal("4"), Decimal("160"), Decimal("0.02")
        )
        await _unjournal_fees(tracking_store, "o1", "o2")
        replayed = await _replayed(tracking_store, "AAPL")
        assert not replayed.fully_journaled
        assert replayed.realized_pnl == Decimal("40") - Decimal("0.07")
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_mixed_history_carries_the_unjournaled_residual(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(
            vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"), Decimal("0.05")
        )
        await _unjournal_fees(tracking_store, "o1")
        await _place_and_fill(
            vbook, "o2", "AAPL", OrderSide.SELL, Decimal("4"), Decimal("160"), Decimal("0.02")
        )
        replayed = await _replayed(tracking_store, "AAPL")
        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None and not replayed.fully_journaled
        assert replayed.realized_pnl == Decimal(row["realized_pnl"]) == Decimal("39.93")
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_a_replacement_opening_with_carried_fees_replays_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A replacement opens at the replaced order's fills and their $0.25 of
        fees, which that order booked: no residual, before or after its own fill."""
        await _place_and_fill(vbook, "buy", "AAPL", OrderSide.BUY, Decimal("1000"), Decimal("40"))
        await _place_and_fill(
            vbook, "s", "AAPL", OrderSide.SELL, Decimal("240"), Decimal("41"), Decimal("0.25")
        )
        original = await tracking_store.get_session_order("s")
        assert original is not None
        await vbook.record_replacement(
            original, "s2", f"ptr-{_SID[:8]}-s2", qty=Decimal("600"), order_type="limit",
            limit_price=Decimal("40.50"), stop_price=None, trail_percent=None,
            time_in_force="day", expires_at=None, extended_hours=False, cycle_id=None,
            risk_price=None, filled_qty=Decimal("240"), filled_avg_price=Decimal("41"),
            total_fees=Decimal("0.25"),
        )  # fmt: skip
        for total, avg, fee in (("240", "41", "0.25"), ("600", "40.70", "0.62")):
            await vbook.record_fill("s2", Decimal(total), Decimal(avg), Decimal(fee))
            assert await verify_session_ledger(tracking_store, _SID) == []
            assert (await _replayed(tracking_store, "AAPL")).fully_journaled
        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None and Decimal(row["realized_pnl"]) == Decimal("419.38")

    async def test_rollback_residual_lands_at_the_orders_fills(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A fill written during a rollback to pre-journal code leaves its fee
        unjournaled; it lands as a residual at the order's last fill by the
        instant — the whole order's, once it has any."""
        await vbook.record_order(
            order_id="o1",
            client_order_id=f"ptr-{_SID[:8]}-o1",
            session_id=_SID,
            strategy_name="strat",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("o1", Decimal("4"), Decimal("150"), Decimal("0.02"))
        await vbook.record_fill("o1", Decimal("10"), Decimal("150"), Decimal("0.05"))
        fills = await tracking_store.get_fill_events_for_replay(_SID)
        await tracking_store._write(
            "UPDATE fill_events SET fee = NULL, fee_in_base = NULL WHERE id = ?", (fills[1].id,)
        )
        journals = await load_session_journals(tracking_store, _SID)
        full = replay_session(journals)["AAPL"]
        assert (full.realized_pnl, full.fully_journaled) == (Decimal("-0.05"), False)
        assert await verify_session_ledger(tracking_store, _SID) == []
        between = replay_session(journals, fills[0].timestamp)["AAPL"]
        assert between.realized_pnl == Decimal("-0.05")

    async def test_fee_decrease_keeps_the_tolerance(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        """A broker's cumulative fee falling between fills refunds nothing to
        realized but lowers total_fees: a residual, so the position stays on
        the tolerance comparison rather than raising an exact mismatch."""
        await vbook.record_order(
            order_id="o1",
            client_order_id=f"ptr-{_SID[:8]}-o1",
            session_id=_SID,
            strategy_name="strat",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("o1", Decimal("4"), Decimal("150"), Decimal("0.05"))
        await vbook.record_fill("o1", Decimal("10"), Decimal("150"), Decimal("0.045"))
        replayed = await _replayed(tracking_store, "AAPL")
        assert not replayed.fully_journaled
        assert replayed.realized_pnl == Decimal("-0.045")
        assert await verify_session_ledger(tracking_store, _SID) == []


def _fill(
    ts: datetime,
    side: OrderSide,
    qty: str,
    price: str,
    *,
    order_id: str = "o",
    fee: str | None = None,
) -> FillEvent:
    return FillEvent(
        id=f"f-{ts.isoformat()}-{side}",
        session_id=_SID,
        order_id=order_id,
        symbol="S",
        side=side,
        fill_qty=Decimal(qty),
        fill_price=Decimal(price),
        total_filled_qty=Decimal(qty),
        total_qty=Decimal(qty),
        timestamp=ts,
        fee=Decimal(fee) if fee is not None else None,
        fee_in_base=Decimal(0) if fee is not None else None,
    )


def _settlement(ts: datetime, pnl: str, qty: str = "10") -> SettlementRecord:
    """A settlement of ``qty`` — the position it closes, as the book records it."""
    return SettlementRecord(
        id=f"s-{ts.isoformat()}",
        session_id=_SID,
        symbol="S",
        qty=Decimal(qty),
        avg_entry_price=Decimal("0.4"),
        settlement_price=Decimal("1"),
        pnl=Decimal(pnl),
        settled_at=ts,
    )


class TestReplayPositionMerge:
    def test_tie_applies_fill_before_settlement(self) -> None:
        ts = datetime(2026, 7, 1, tzinfo=UTC)
        fills = [_fill(ts, OrderSide.BUY, "10", "0.40")]
        settlements = [_settlement(ts, "6")]
        result = replay_position(fills, settlements, [], [], [], [])
        # Fill first (position opens), then settlement zeroes it and books pnl.
        assert result.qty == Decimal("0")
        assert result.realized_pnl == Decimal("6")

    def test_interleaved_reopen_orders_by_time(self) -> None:
        t0 = datetime(2026, 7, 1, tzinfo=UTC)
        fills = [
            _fill(t0, OrderSide.BUY, "10", "0.40"),
            _fill(t0 + timedelta(hours=2), OrderSide.BUY, "4", "0.30"),
        ]
        settlements = [_settlement(t0 + timedelta(hours=1), "6")]
        result = replay_position(fills, settlements, [], [], [], [])
        assert result.qty == Decimal("4")
        assert result.avg_entry_price == Decimal("0.30")
        assert result.realized_pnl == Decimal("6")
        assert result.bought_qty == Decimal("14")


class TestRunLedgerCheck:
    def _session(self) -> Session:
        return Session(id=_SID, strategy_name="strat", harness="noop", model="m")

    async def test_alerts_once_per_corrupted_session(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _corrupt(tracking_store, "realized_pnl", "99", "AAPL")
        alerts = AlertManager(None)
        alerts.send_nowait = MagicMock()  # type: ignore[method-assign]
        log = MagicMock()
        await run_ledger_check(tracking_store, {_SID: self._session()}, log, alerts)
        alerts.send_nowait.assert_called_once()
        event, title, body = alerts.send_nowait.call_args.args
        assert event is AlertEvent.LEDGER_REPLAY_MISMATCH
        assert "strat" in title
        assert "AAPL realized_pnl" in body
        log.warning.assert_called_once()

    async def test_clean_session_no_alert(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        alerts = AlertManager(None)
        alerts.send_nowait = MagicMock()  # type: ignore[method-assign]
        await run_ledger_check(tracking_store, {_SID: self._session()}, MagicMock(), alerts)
        alerts.send_nowait.assert_not_called()


class TestReplaySessionAsOf:
    T0 = datetime(2026, 9, 1, 14, tzinfo=UTC)

    def _journals(
        self,
        *,
        fills: list[FillEvent],
        fees: list[OrderFee],
        corrections: list[FeeCorrection] | None = None,
    ) -> SessionJournals:
        return SessionJournals(
            fills=fills,
            settlements=[],
            adjustments=[],
            corrections=corrections or [],
            income=[],
            fees=fees,
        )

    def test_replays_events_and_fees_up_to_the_instant(self) -> None:
        t0 = self.T0
        journals = self._journals(
            fills=[
                _fill(t0, OrderSide.BUY, "10", "100", order_id="a"),
                _fill(t0 + timedelta(hours=2), OrderSide.SELL, "4", "110", order_id="b"),
            ],
            fees=[
                OrderFee("a", "S", Decimal("1"), t0),
                OrderFee("b", "S", Decimal("2"), t0 + timedelta(hours=2)),
                OrderFee("c", "S", Decimal("0.5"), None),  # filled before the fill journal
            ],
        )

        mid = replay_session(journals, t0 + timedelta(hours=1))["S"]
        assert (mid.qty, mid.realized_pnl) == (Decimal("10"), Decimal("-1.5"))
        full = replay_session(journals)["S"]
        assert (full.qty, full.realized_pnl) == (Decimal("6"), Decimal("40") - Decimal("3.5"))
        assert replay_session(journals, t0 - timedelta(hours=1)) == {}

    def test_journaled_fees_apply_at_their_fills(self) -> None:
        t0 = self.T0
        journals = self._journals(
            fills=[
                _fill(t0, OrderSide.BUY, "4", "100", order_id="a", fee="0.4"),
                _fill(t0 + timedelta(hours=2), OrderSide.BUY, "6", "100", order_id="a", fee="0.6"),
            ],
            fees=[OrderFee("a", "S", Decimal("1"), t0 + timedelta(hours=2))],
        )
        mid = replay_session(journals, t0 + timedelta(hours=1))["S"]
        assert (mid.qty, mid.realized_pnl, mid.fully_journaled) == (
            Decimal(4),
            Decimal("-0.4"),
            True,
        )
        full = replay_session(journals)["S"]
        assert (full.qty, full.realized_pnl, full.fully_journaled) == (
            Decimal(10),
            Decimal("-1.0"),
            True,
        )

    def test_unjournaled_fees_land_at_the_orders_last_fill_by_the_instant(self) -> None:
        t0 = self.T0
        journals = self._journals(
            fills=[
                _fill(t0, OrderSide.BUY, "4", "100", order_id="a"),
                _fill(t0 + timedelta(hours=2), OrderSide.BUY, "6", "100", order_id="a"),
            ],
            fees=[OrderFee("a", "S", Decimal("1"), t0 + timedelta(hours=2))],
        )
        mid = replay_session(journals, t0 + timedelta(hours=1))["S"]
        assert (mid.qty, mid.realized_pnl, mid.fully_journaled) == (
            Decimal(4),
            Decimal("-1"),
            False,
        )

    def test_fee_correction_applies_when_made(self) -> None:
        t0 = self.T0
        corrected_at = t0 + timedelta(hours=3)
        journals = self._journals(
            fills=[_fill(t0, OrderSide.SELL, "1", "100", order_id="a", fee="2.50")],
            corrections=[
                FeeCorrection(
                    id="c1",
                    session_id=_SID,
                    order_id="a",
                    symbol="S",
                    fees_before=Decimal("2.50"),
                    fees_after=Decimal("1.50"),
                    corrected_at=corrected_at,
                )
            ],
            fees=[OrderFee("a", "S", Decimal("1.50"), t0)],
        )
        before = replay_session(journals, corrected_at - timedelta(microseconds=1))["S"]
        assert (before.realized_pnl, before.updated_at) == (Decimal("-2.50"), t0)
        after = replay_session(journals, corrected_at)["S"]
        assert (after.realized_pnl, after.updated_at) == (Decimal("-1.50"), corrected_at)
        assert after.fully_journaled


async def test_replay_reproduces_ledger_timestamps(
    tracking_store: TrackingStore, vbook: VirtualBook
) -> None:
    await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
    await _place_and_fill(vbook, "o2", "AAPL", OrderSide.SELL, Decimal("10"), Decimal("155"))
    await _place_and_fill(vbook, "o3", "AAPL", OrderSide.BUY, Decimal("5"), Decimal("152"))
    await _place_and_fill(vbook, "o4", "AAPL", OrderSide.BUY, Decimal("5"), Decimal("153"))

    replayed = replay_session(await load_session_journals(tracking_store, _SID))["AAPL"]
    row = await tracking_store.get_session_position(_SID, "AAPL")

    assert row is not None and replayed.opened_at is not None
    reopened_at = (await tracking_store.get_fill_events_for_replay(_SID))[2].timestamp
    assert replayed.opened_at == reopened_at
    assert (replayed.opened_at, replayed.updated_at.isoformat()) == (
        row["opened_at"],
        row["updated_at"],
    )


def _activity(activity_id: str = "div-1", symbol: str = "AAPL") -> IncomeActivity:
    return IncomeActivity(
        activity_id=activity_id,
        activity_type="DIV",
        symbol=symbol,
        pay_date=date(2026, 12, 4),
        net_amount=Decimal("2.5"),
        per_share_amount=Decimal("0.25"),
        account_qty=Decimal("10"),
        record_date=date(2026, 11, 16),
        description="Cash DIV @ 0.25, Pos QTY: 10, Rec Date: 2026-11-16",
    )


async def _credit(
    vbook: VirtualBook, amount: str, *, activity_id: str = "div-1", symbol: str = "AAPL"
) -> IncomeCredit:
    plan = IncomePlan(_SID, symbol, Decimal("10"), Decimal(amount))
    [written] = await vbook.record_income(
        _activity(activity_id, symbol), IncomeAttribution(IncomeStatus.MATCHED, [plan])
    )
    return written


class TestIncomeCredits:
    async def test_income_credit_replays_exactly(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(
            vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"), Decimal("0.05")
        )
        credit = await _credit(vbook, "2.5")
        await _place_and_fill(
            vbook, "o2", "AAPL", OrderSide.SELL, Decimal("4"), Decimal("151.333"), Decimal("0.01")
        )

        assert await verify_session_ledger(tracking_store, _SID) == []
        replayed = await _replayed(tracking_store, "AAPL")
        assert replayed.fully_journaled
        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None and replayed.realized_pnl == Decimal(row["realized_pnl"])
        assert credit.credited_at < replayed.updated_at

    async def test_credit_on_a_flat_row_sets_its_updated_at(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _place_and_fill(vbook, "o2", "AAPL", OrderSide.SELL, Decimal("10"), Decimal("151"))
        credit = await _credit(vbook, "2.5")

        row = await tracking_store.get_session_position(_SID, "AAPL")
        assert row is not None
        assert (row["qty"], row["realized_pnl"]) == (Decimal("0"), Decimal("12.5"))
        assert row["updated_at"] == credit.credited_at.isoformat()
        replayed = await _replayed(tracking_store, "AAPL")
        assert replayed.updated_at == credit.credited_at
        assert await verify_session_ledger(tracking_store, _SID) == []

    async def test_unjournaled_realized_change_mismatches(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _credit(vbook, "2.5")
        await tracking_store._write("DELETE FROM income_credits")

        mismatches = await verify_session_ledger(tracking_store, _SID)

        assert [(m.field, m.delta) for m in mismatches] == [("realized_pnl", "-2.5")]

    async def test_replay_session_at_excludes_a_later_credit(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        credit = await _credit(vbook, "2.5")
        journals = await load_session_journals(tracking_store, _SID)

        before = replay_session(journals, credit.credited_at - timedelta(microseconds=1))
        at = replay_session(journals, credit.credited_at)

        assert before["AAPL"].realized_pnl == Decimal("0")
        assert at["AAPL"].realized_pnl == Decimal("2.5")

    async def test_a_payment_journals_once(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        await _credit(vbook, "2.5")

        with pytest.raises(sqlite3.IntegrityError):
            await _credit(vbook, "2.5")

        assert await tracking_store.get_session_realized_pnl(_SID) == Decimal("2.5")
        assert await tracking_store.get_processed_income_ids(["div-1", "div-2"]) == {"div-1"}

    async def test_missing_position_row_rolls_back_the_whole_payment(
        self, tracking_store: TrackingStore, vbook: VirtualBook
    ) -> None:
        await _place_and_fill(vbook, "o1", "AAPL", OrderSide.BUY, Decimal("10"), Decimal("150"))
        plans = [
            IncomePlan(_SID, "AAPL", Decimal("10"), Decimal("2.5")),
            IncomePlan("sess-other", "AAPL", Decimal("10"), Decimal("2.5")),
        ]

        with pytest.raises(RuntimeError, match="No AAPL position"):
            await vbook.record_income(_activity(), IncomeAttribution(IncomeStatus.MATCHED, plans))

        assert await tracking_store.get_processed_income_ids(["div-1"]) == set()
        assert await tracking_store.get_session_realized_pnl(_SID) == Decimal("0")
