"""Ledger replay invariant — session_positions must be reproducible from journals.

Replays each session's ``fill_events``, ``settlements``, ``position_adjustments``,
``fee_corrections`` and ``income_credits`` through the same pure math the
virtual book uses and compares the result against the ``session_positions``
ledger. A divergence
means a journal row and the ledger disagree — a partial write, an out-of-band
mutation, a bad migration, or a code path that updated one side and not the
other. Mismatches are logged and alerted, never auto-corrected.

This deliberately reuses ``apply_buy_fill``/``apply_sell_fill``: it verifies
journal↔ledger *integrity*, not the fill formulas — those have their own unit
tests. Each fill applies the USD fee and base-asset fee it journaled, and each
fee correction moves realized by the fees it replaced minus the new ones.
Fills recorded before fees were journaled carry none: the part of an order's
``total_fees`` the journals don't account for is its residual, subtracted from
realized as a lump. A replacement's ``total_fees`` opens with the fees of the
fills it carried over, which the replaced order's journal holds: they are no
part of its residual.

A position whose fills all journaled their fees, and whose orders all carry a
zero residual, replays the ledger's own operations, so it is compared exactly.
Any other is compared within tolerances: realized to $0.01 ($0.25 for crypto),
and crypto qty and avg entry to the in-base fee rate on gross buys — a crypto
buy whose in-base fee wasn't journaled replays its gross qty at gross cost. A
closed round trip of such buys can still differ in realized by more than the
tolerance and alert.

Scope note: a session whose history predates the settlements journal has ledger
rows with no journal counterpart; discovery never selects it once it is stopped
and flat.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import NamedTuple

import structlog

from printer.core.virtual_book import apply_buy_fill, apply_position_adjustment, apply_sell_fill
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.utils import ZERO, is_crypto_symbol
from printer.tracking.models import (
    FeeCorrection,
    FillEvent,
    IncomeCredit,
    OrderFee,
    PositionAdjustment,
    PositionRow,
    Session,
    SettlementRecord,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide

_REALIZED_TOL = Decimal("0.01")
_CRYPTO_REALIZED_TOL = Decimal("0.25")
# A crypto buy whose in-base fee wasn't journaled replays its gross qty, so
# replayed qty runs high by at most the fee rate on gross buys.
_CRYPTO_QTY_FEE_RATE = Decimal("0.005")
_CRYPTO_QTY_FLOOR = Decimal("1E-8")
_AVG_TOL = Decimal("0.01")
_ALERT_MAX_LINES = 10


class LedgerMismatch(NamedTuple):
    """One field where the ledger and the journal replay disagree."""

    session_id: str
    symbol: str
    field: str  # qty | realized_pnl | avg_entry_price | unjournaled_row | missing_ledger_row
    ledger: str
    replayed: str
    delta: str


class ReplayedPosition(NamedTuple):
    """Position state reconstructed from the journals."""

    qty: Decimal
    avg_entry_price: Decimal
    realized_pnl: Decimal
    bought_qty: Decimal  # gross cumulative buys — bounds crypto in-base fee drift
    # The ledger row's timestamps as its writes set them.
    opened_at: datetime | None
    updated_at: datetime
    # Every fill journaled its fees and no order carries a residual: the
    # replay ran the ledger's own operations.
    fully_journaled: bool


JournalEvent = FillEvent | SettlementRecord | PositionAdjustment | FeeCorrection | IncomeCredit


def _event_sort_key(event: JournalEvent) -> tuple[datetime, int]:
    """Timestamp plus a kind rank encoding the tie rules: fills apply before
    settlements, adjustments, fee corrections and income credits at the same
    instant (all are computed from post-fill state). Explicit over an isinstance
    else-chain so an unhandled event type raises here instead of silently
    mis-sorting.
    """
    match event:
        case FillEvent():
            return (event.timestamp, 0)
        case SettlementRecord():
            return (event.settled_at, 1)
        case PositionAdjustment():
            return (event.adjusted_at, 2)
        case FeeCorrection():
            return (event.corrected_at, 3)
        case IncomeCredit():
            return (event.credited_at, 4)
        case _:
            raise ValueError(f"Unknown replay event type: {type(event).__name__}")


def in_application_order(*streams: Iterable[JournalEvent]) -> list[JournalEvent]:
    """Merge journal streams, each already in application order, into the
    order the book applied them. The sort is stable, so same-key events keep
    their stream's (timestamp, rowid) order."""
    events = [event for stream in streams for event in stream]
    events.sort(key=_event_sort_key)
    return events


def replay_position(
    fills: Sequence[FillEvent],
    settlements: Sequence[SettlementRecord],
    adjustments: Sequence[PositionAdjustment],
    corrections: Sequence[FeeCorrection],
    income: Sequence[IncomeCredit],
    residuals: Sequence[Decimal],
) -> ReplayedPosition:
    """Replay one symbol's journal history, at least one event, into a position state.

    *residuals* are its orders' fees the journals don't account for, taken
    from realized after the events. Inputs must be pre-sorted in application
    order; the merge sorts by timestamp with fills first on ties (see
    ``_event_sort_key``).
    """
    qty = ZERO
    avg = ZERO
    realized = ZERO
    bought = ZERO
    opened_at: datetime | None = None
    events = in_application_order(fills, settlements, adjustments, corrections, income)
    for event in events:
        match event:
            case FillEvent():
                if qty == ZERO:
                    # A fill onto a flat row reopens it; nothing else moves opened_at.
                    opened_at = event.timestamp
                fee = event.fee if event.fee is not None else ZERO
                if event.side == OrderSide.BUY:
                    bought += event.fill_qty
                    qty, avg, realized = apply_buy_fill(
                        qty,
                        avg,
                        event.fill_qty,
                        event.fill_price,
                        realized,
                        fee,
                        event.fee_in_base if event.fee_in_base is not None else ZERO,
                    )
                else:
                    qty, avg, realized = apply_sell_fill(
                        qty, avg, event.fill_qty, event.fill_price, realized, fee
                    )
            case SettlementRecord():
                realized += event.pnl
                qty -= event.qty
            case PositionAdjustment():
                # Same op as the write path (apply_position_adjustment), so replay
                # matches the ledger exactly. `bought` is untouched: it only feeds
                # the crypto in-base-fee tolerance and adjustments are stocks-only.
                qty, avg = apply_position_adjustment(qty, avg, event.old_rate, event.new_rate)
            case FeeCorrection():
                realized += event.fees_before - event.fees_after
            case IncomeCredit():
                realized += event.amount
            case _:
                raise ValueError(f"Unknown replay event type: {type(event).__name__}")
    fully_journaled = all(f.fees_journaled for f in fills) and not any(residuals)
    # Even a zero residual can change the Decimal exponent, breaking an exact string match.
    if not fully_journaled:
        realized -= sum(residuals, ZERO)
    return ReplayedPosition(
        qty,
        avg,
        realized,
        bought,
        opened_at,
        _event_sort_key(events[-1])[0],
        fully_journaled,
    )


def compare_position(
    session_id: str,
    symbol: str,
    ledger: PositionRow,
    replayed: ReplayedPosition,
) -> list[LedgerMismatch]:
    """Compare a ledger row against its journal replay: exactly when the
    replay is fully journaled, else within the fee tolerances."""
    ledger_qty = ledger["qty"]
    ledger_avg = ledger["avg_entry_price"]
    ledger_realized = ledger["realized_pnl"]
    if replayed.fully_journaled:
        qty_tol = realized_tol = avg_tol = ZERO
    elif is_crypto_symbol(symbol):
        # Unjournaled in-base fees shift qty and avg (gross cost / net qty)
        # by at most the fee rate on gross buys.
        qty_tol = max(replayed.bought_qty * _CRYPTO_QTY_FEE_RATE, _CRYPTO_QTY_FLOOR)
        realized_tol = _CRYPTO_REALIZED_TOL
        avg_tol = max(abs(ledger_avg) * _CRYPTO_QTY_FEE_RATE, _AVG_TOL)
    else:
        qty_tol, realized_tol, avg_tol = ZERO, _REALIZED_TOL, _AVG_TOL

    def mismatch(field: str, ledger_v: Decimal, replayed_v: Decimal) -> LedgerMismatch:
        return LedgerMismatch(
            session_id, symbol, field, str(ledger_v), str(replayed_v), str(replayed_v - ledger_v)
        )

    mismatches: list[LedgerMismatch] = []
    qty_ok = abs(replayed.qty - ledger_qty) <= qty_tol
    if not qty_ok:
        mismatches.append(mismatch("qty", ledger_qty, replayed.qty))
    if abs(replayed.realized_pnl - ledger_realized) > realized_tol:
        mismatches.append(mismatch("realized_pnl", ledger_realized, replayed.realized_pnl))
    # Flat rows keep a stale avg by design; a qty mismatch makes avg noise.
    if (
        ledger_qty != ZERO
        and replayed.qty != ZERO
        and qty_ok
        and abs(replayed.avg_entry_price - ledger_avg) > avg_tol
    ):
        mismatches.append(mismatch("avg_entry_price", ledger_avg, replayed.avg_entry_price))
    return mismatches


class SessionJournals(NamedTuple):
    """A session's position journals, each in application order, and its orders' fees."""

    fills: list[FillEvent]
    settlements: list[SettlementRecord]
    adjustments: list[PositionAdjustment]
    corrections: list[FeeCorrection]
    income: list[IncomeCredit]
    fees: list[OrderFee]


async def load_session_journals(store: TrackingStore, session_id: str) -> SessionJournals:
    return SessionJournals(
        fills=await store.get_fill_events_for_replay(session_id),
        settlements=await store.get_settlements_for_replay(session_id),
        adjustments=await store.get_position_adjustments_for_replay(session_id),
        corrections=await store.get_fee_corrections_for_replay(session_id),
        income=await store.get_income_credits_for_replay(session_id),
        fees=await store.get_order_fees_for_replay(session_id),
    )


def _residuals(journals: SessionJournals, at: datetime | None) -> dict[str, list[Decimal]]:
    """Each order's fees past those it opened with that the fill and correction
    journals don't account for, by symbol: every order's when *at* is None,
    else those landed by *at* — at the order's last fill by then, or its
    ``filled_at`` without one (always for orders filled before the fill journal)."""
    accounted: dict[str, Decimal] = defaultdict(lambda: ZERO)
    filled_by_at: set[str] = set()
    for f in journals.fills:
        if f.fee is not None:
            accounted[f.order_id] += f.fee
        if at is None or f.timestamp <= at:
            filled_by_at.add(f.order_id)
    for c in journals.corrections:
        accounted[c.order_id] += c.fees_after - c.fees_before
    residuals: dict[str, list[Decimal]] = defaultdict(list)
    for fee in journals.fees:
        if (
            at is None
            or fee.order_id in filled_by_at
            or fee.filled_at is None
            or fee.filled_at <= at
        ):
            residuals[fee.symbol].append(fee.fees - fee.opening_fees - accounted[fee.order_id])
    return residuals


def _by_symbol[E: JournalEvent](
    events: Iterable[E], at: datetime | None
) -> defaultdict[str, list[E]]:
    """*events* applied by *at* (all when None), by symbol, in their order."""
    by_symbol: defaultdict[str, list[E]] = defaultdict(list)
    for event in events:
        if at is None or _event_sort_key(event)[0] <= at:
            by_symbol[event.symbol].append(event)
    return by_symbol


def replay_session(
    journals: SessionJournals, at: datetime | None = None
) -> dict[str, ReplayedPosition]:
    """Every journaled symbol's position, replayed from events up to *at* (all when None)."""
    fills = _by_symbol(journals.fills, at)
    settlements = _by_symbol(journals.settlements, at)
    adjustments = _by_symbol(journals.adjustments, at)
    corrections = _by_symbol(journals.corrections, at)
    income = _by_symbol(journals.income, at)
    residuals = _residuals(journals, at)
    return {
        symbol: replay_position(
            fills[symbol],
            settlements[symbol],
            adjustments[symbol],
            corrections[symbol],
            income[symbol],
            residuals[symbol],
        )
        for symbol in fills.keys()
        | settlements.keys()
        | adjustments.keys()
        | corrections.keys()
        | income.keys()
    }


async def verify_session_ledger(store: TrackingStore, session_id: str) -> list[LedgerMismatch]:
    """Replay one session's journals and diff every ledger row."""
    replayed = replay_session(await load_session_journals(store, session_id))
    ledger_rows = {row["symbol"]: row for row in await store.get_session_positions(session_id)}

    mismatches: list[LedgerMismatch] = []
    for symbol in sorted(replayed.keys() | ledger_rows.keys()):
        position = replayed.get(symbol)
        ledger = ledger_rows.get(symbol)
        if ledger is None:
            # record_fill_atomic upserts ledger and journal together, so a
            # journaled symbol with no ledger row means the row was deleted.
            if position is not None and (position.qty != ZERO or position.realized_pnl != ZERO):
                mismatches.append(
                    LedgerMismatch(
                        session_id,
                        symbol,
                        "missing_ledger_row",
                        "<missing>",
                        f"qty={position.qty} realized={position.realized_pnl}",
                        "",
                    )
                )
            continue
        if position is None:
            # Ledger row with no journal history — flag only when it carries value.
            if ledger["qty"] != ZERO or ledger["realized_pnl"] != ZERO:
                mismatches.append(
                    LedgerMismatch(
                        session_id,
                        symbol,
                        "unjournaled_row",
                        f"qty={ledger['qty']} realized={ledger['realized_pnl']}",
                        "<no journal rows>",
                        "",
                    )
                )
            continue
        mismatches.extend(compare_position(session_id, symbol, ledger, position))
    return mismatches


async def run_ledger_check(
    store: TrackingStore,
    sessions: Mapping[str, Session],
    log: structlog.stdlib.BoundLogger,
    alert_manager: AlertManager,
) -> None:
    """Verify every discovered session's ledger; log and alert on mismatches.

    Fills land concurrently with reconciliation, so a session that mismatches
    is re-verified once and only mismatches present both times are reported —
    a fill between the journal read and the ledger read can tear a transient
    false positive. The same guard can defer detection of a real mismatch by
    one pass when a concurrent fill shifts the symbol's values between the two
    verifications; the next full pass catches it.
    """
    for session_id, session in sessions.items():
        mismatches = await verify_session_ledger(store, session_id)
        if not mismatches:
            continue
        confirmed = set(await verify_session_ledger(store, session_id))
        mismatches = [m for m in mismatches if m in confirmed]
        if not mismatches:
            continue
        for m in mismatches:
            log.warning(
                "ledger_replay_mismatch",
                session_id=session_id,
                strategy=session.strategy_name,
                symbol=m.symbol,
                field=m.field,
                ledger=m.ledger,
                replayed=m.replayed,
                delta=m.delta,
            )
        lines = [
            f"{m.symbol} {m.field}: ledger={m.ledger} replayed={m.replayed}" for m in mismatches
        ]
        if len(lines) > _ALERT_MAX_LINES:
            lines = [*lines[:_ALERT_MAX_LINES], f"(+{len(mismatches) - _ALERT_MAX_LINES} more)"]
        alert_manager.send_nowait(
            AlertEvent.LEDGER_REPLAY_MISMATCH,
            f"Ledger replay mismatch — {session.strategy_name}",
            "\n".join(lines),
            severity="warning",
            session_id=session_id,
            strategy=session.strategy_name,
        )
