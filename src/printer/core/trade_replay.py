"""Round trips and position-effect labels replayed from a session's fill journal.

The book applies fills, settlements and split adjustments in journal order
(``ledger_check.in_application_order``), so trips are matched in that order
rather than order placement, and each lot opens through the book's own fill
math. Matching is FIFO per symbol, which keeps each trip tied to the entry
order it closed; the ledger is average-cost, so a symbol's trips sum to its
realized P&L once it is flat, excluding dividend credits, which reach realized
P&L but not trips.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, NamedTuple

from printer.core.ledger_check import in_application_order
from printer.core.virtual_book import apply_buy_fill, apply_position_adjustment, apply_sell_fill
from printer.support.utils import ZERO, is_options_symbol, parse_occ
from printer.tracking.metrics import RoundTrip, is_equity_symbol
from printer.tracking.models import FillEvent, OrderLog, PositionAdjustment, SettlementRecord
from printer.trading.models import OrderSide

if TYPE_CHECKING:
    from printer.tracking.store import TrackingStore


class TradeJournal(NamedTuple):
    """A session's orders and the position journals they replay through."""

    orders: list[OrderLog]  # newest first, as get_session_orders returns
    fills: list[FillEvent]  # application order
    settlements: list[SettlementRecord]  # application order
    adjustments: list[PositionAdjustment]  # application order


async def load_trade_journal(
    store: TrackingStore, session_id: str, *, symbols: list[str] | None = None
) -> TradeJournal:
    """A session's trade journal: all of it, or *symbols*' under the store's
    symbol filter (a bare prediction ticker covers both of its books)."""
    fills, settlements, adjustments = await asyncio.gather(
        store.get_fill_events_for_replay(session_id, symbols=symbols),
        store.get_settlements_for_replay(session_id, symbols=symbols),
        store.get_position_adjustments_for_replay(session_id, symbols=symbols),
    )
    # Orders last: a fill is journaled only after its order row exists, so every
    # fill read above has its order in this read, even with writes in between.
    orders = await store.get_session_orders(session_id, symbols=symbols)
    return TradeJournal(orders, fills, settlements, adjustments)


class TradeReplay(NamedTuple):
    """What a journal replay yields."""

    round_trips: list[RoundTrip]
    actions: dict[str, str]  # equity order_id -> buy | sell | short | cover


@dataclass
class _Lot:
    """An open slice of one entry order's fills, at the book's basis for it."""

    order_id: str
    qty: Decimal  # positive; the symbol book's side says long or short
    price: Decimal
    fee: Decimal  # fee dollars the lot still carries


class _Match(NamedTuple):
    """One lot piece closed by one exit fill or settlement."""

    symbol: str
    entry_order_id: str
    exit_ref: str  # the exit order's id, or the settlement's
    settled: bool
    direction: str
    qty: Decimal
    entry_price: Decimal
    exit_price: Decimal
    pnl: Decimal
    at: datetime


@dataclass
class _SymbolBook:
    """One symbol's open lots, oldest first — all long or all short."""

    symbol: str
    lots: deque[_Lot] = field(default_factory=deque)
    long: bool = True

    @property
    def open_qty(self) -> Decimal:
        return sum((lot.qty for lot in self.lots), ZERO)

    def close(
        self,
        qty: Decimal,
        price: Decimal,
        exit_fee_per_unit: Decimal,
        *,
        exit_ref: str,
        settled: bool,
        at: datetime,
        out: list[_Match],
    ) -> Decimal:
        """Close up to *qty* of the oldest lots at *price*; return the qty left over."""
        remaining = qty
        direction = "long" if self.long else "short"
        while remaining > ZERO and self.lots:
            lot = self.lots[0]
            piece = min(lot.qty, remaining)
            entry_fee = lot.fee * piece / lot.qty
            gross = piece * (price - lot.price) if self.long else piece * (lot.price - price)
            out.append(
                _Match(
                    self.symbol,
                    lot.order_id,
                    exit_ref,
                    settled,
                    direction,
                    piece,
                    lot.price,
                    price,
                    gross - entry_fee - exit_fee_per_unit * piece,
                    at,
                )
            )
            if piece == lot.qty:
                self.lots.popleft()
            else:
                lot.qty -= piece
                lot.fee -= entry_fee
            remaining -= piece
        return remaining

    def open(self, fill: FillEvent, qty: Decimal, fee: Decimal) -> None:
        """Open *qty* of *fill* as a lot at the basis the book would give it alone."""
        if fill.side == OrderSide.BUY:
            fee_in_base = fill.fee_in_base if fill.fee_in_base is not None else ZERO
            lot_qty, price, _ = apply_buy_fill(
                ZERO, ZERO, qty, fill.fill_price, ZERO, ZERO, fee_in_base
            )
        else:
            short_qty, price, _ = apply_sell_fill(ZERO, ZERO, qty, fill.fill_price, ZERO, ZERO)
            lot_qty = -short_qty
        if lot_qty <= ZERO:
            return
        self.long = fill.side == OrderSide.BUY
        self.lots.append(_Lot(fill.order_id, lot_qty, price, fee))

    def rescale(self, old_rate: Decimal, new_rate: Decimal) -> None:
        """Apply a split to every open lot; the newest absorbs the rounding so
        the lots sum to the book's own rescaled qty."""
        if not self.lots:
            return
        target, _ = apply_position_adjustment(self.open_qty, ZERO, old_rate, new_rate)
        for lot in self.lots:
            lot.qty, lot.price = apply_position_adjustment(lot.qty, lot.price, old_rate, new_rate)
        self.lots[-1].qty += target - self.open_qty


def _fee_per_unit(order: OrderLog) -> Decimal:
    """Per-unit fee for an order, so a partially matched fill carries only its share."""
    if order.filled_qty <= 0:
        return ZERO
    return order.total_fees / order.filled_qty


def replay_trades(journal: TradeJournal) -> TradeReplay:
    """Round trips and equity position-effect labels from a session's journal.

    Each fill first closes opposite-side lots FIFO, then opens its remainder;
    a settlement closes its qty of open lots FIFO at the settlement price; a split
    rescales the open lots. Fees are each order's ``total_fees`` spread per
    unit, so fee corrections (already folded into ``total_fees``) need no
    replay. A trip is one entry order matched against one exit order or one
    settlement. Equity orders are labelled by the strict majority of their
    fills: a buy that mostly closed short lots is ``cover``, a sell that
    mostly opened them is ``short``; otherwise (ties, unfilled) the plain side.
    """
    orders_by_id = {o.order_id: o for o in journal.orders}
    books: dict[str, _SymbolBook] = {}
    matches: list[_Match] = []
    closed_qty: dict[str, Decimal] = defaultdict(Decimal)
    opened_qty: dict[str, Decimal] = defaultdict(Decimal)

    def book_for(symbol: str) -> _SymbolBook:
        if (book := books.get(symbol)) is None:
            book = books[symbol] = _SymbolBook(symbol)
        return book

    for event in in_application_order(journal.fills, journal.settlements, journal.adjustments):
        match event:
            case FillEvent():
                book = book_for(event.symbol)
                # record_fill_atomic refuses a fill with no order: a miss is corruption.
                per_unit = _fee_per_unit(orders_by_id[event.order_id])
                left = event.fill_qty
                if book.lots and book.long != (event.side == OrderSide.BUY):
                    left = book.close(
                        event.fill_qty,
                        event.fill_price,
                        per_unit,
                        exit_ref=event.order_id,
                        settled=False,
                        at=event.timestamp,
                        out=matches,
                    )
                closed_qty[event.order_id] += event.fill_qty - left
                if left > ZERO:
                    book.open(event, left, per_unit * left)
                    opened_qty[event.order_id] += left
            case SettlementRecord():
                book = book_for(event.symbol)
                book.close(
                    min(abs(event.qty), book.open_qty),
                    event.settlement_price,
                    ZERO,
                    exit_ref=event.id,
                    settled=True,
                    at=event.settled_at,
                    out=matches,
                )
            case PositionAdjustment():
                book_for(event.symbol).rescale(event.old_rate, event.new_rate)
            case _:
                raise ValueError(f"Unexpected trade journal event: {type(event).__name__}")

    groups: dict[tuple[str, str, str, str], list[_Match]] = {}
    for m in matches:
        groups.setdefault((m.symbol, m.entry_order_id, m.exit_ref, m.direction), []).append(m)
    trips = [_aggregate(group) for group in groups.values()]

    actions: dict[str, str] = {}
    for order in journal.orders:
        if not is_equity_symbol(order.symbol):
            continue
        # Its own fills: a replacement's filled_qty counts those it carried over.
        closed, opened = closed_qty[order.order_id], opened_qty[order.order_id]
        if order.side == OrderSide.BUY:
            actions[order.order_id] = "cover" if closed > opened else "buy"
        else:
            actions[order.order_id] = "short" if opened > closed else "sell"
    return TradeReplay(_merge_spread_round_trips(trips, journal.orders), actions)


def _aggregate(group: list[_Match]) -> RoundTrip:
    """One trip from one (entry order, exit) pair's matched pieces."""
    first = group[0]
    qty = sum((m.qty for m in group), ZERO)
    return RoundTrip(
        first.symbol,
        qty,
        sum((m.qty * m.entry_price for m in group), ZERO) / qty,
        sum((m.qty * m.exit_price for m in group), ZERO) / qty,
        sum((m.pnl for m in group), ZERO),
        max(m.at for m in group),
        entry_order_id=first.entry_order_id,
        exit_order_id=None if first.settled else first.exit_ref,
        direction=first.direction,
    )


def _merge_spread_round_trips(
    round_trips: list[RoundTrip], orders: list[OrderLog]
) -> list[RoundTrip]:
    """Collapse per-leg round trips of one spread into a single net trip.

    Grouping keys off the *entry* order's ``spread_group_id`` — spread exits
    are placed leg-by-leg without one. Non-spread trips pass through unchanged,
    in their original order; each merged spread takes its first trip's slot.
    """
    entry_group: dict[str, str] = {
        o.order_id: o.spread_group_id for o in orders if o.spread_group_id
    }
    if not entry_group:
        return round_trips

    by_group: dict[str, list[RoundTrip]] = defaultdict(list)
    for rt in round_trips:
        if (group := entry_group.get(rt.entry_order_id)) is not None:
            by_group[group].append(rt)

    merged: list[RoundTrip] = []
    emitted: set[str] = set()
    for rt in round_trips:
        group = entry_group.get(rt.entry_order_id)
        if group is None:
            merged.append(rt)
        elif group not in emitted:
            emitted.add(group)
            merged.extend(_net_spread_trips(by_group[group]))
    return merged


def _net_spread_trips(trips: list[RoundTrip]) -> list[RoundTrip]:
    """Net one spread group's trips into a single trip.

    A leg is one (symbol, direction); a leg closed across several fills yields
    several trips, so per-leg premiums are qty-weighted averages — summing per
    trip would double-count the leg. Until a second leg has realized trips the
    group passes through unmerged (a lone leg isn't a spread outcome yet). The
    spread counts as traded out when any leg was — a settled leg emitted first
    must not mark it settled.
    """
    legs: dict[tuple[str, str], list[RoundTrip]] = defaultdict(list)
    for t in trips:
        legs[(t.symbol, t.direction)].append(t)
    if len(legs) < 2:
        return trips

    # Net per-unit premium: long legs paid, short legs collected
    # (debit positive, credit negative — the platform's spread convention).
    net_entry = ZERO
    net_exit = ZERO
    qty = ZERO
    for (_symbol, direction), leg_trips in legs.items():
        leg_qty = sum((t.qty for t in leg_trips), ZERO)
        leg_entry = sum((t.qty * t.entry_price for t in leg_trips), ZERO) / leg_qty
        leg_exit = sum((t.qty * t.exit_price for t in leg_trips), ZERO) / leg_qty
        sign = 1 if direction == "long" else -1
        net_entry += sign * leg_entry
        net_exit += sign * leg_exit
        qty = max(qty, leg_qty)

    first = trips[0]
    symbol = first.symbol
    if is_options_symbol(symbol):
        underlying = parse_occ(symbol)[0]
        symbol = f"{underlying} spread ({len(legs)} legs)"
    return [
        RoundTrip(
            symbol,
            qty,
            net_entry,
            net_exit,
            sum((t.pnl for t in trips), ZERO),
            max(t.closed_at for t in trips),
            entry_order_id=first.entry_order_id,
            exit_order_id=next((t.exit_order_id for t in trips if t.exit_order_id), None),
            direction="spread",
        )
    ]
