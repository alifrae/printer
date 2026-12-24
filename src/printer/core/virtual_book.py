"""Virtual position book — tracks per-session positions within a shared broker account."""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import structlog

from printer.support.alerts import AlertEvent, AlertManager
from printer.support.retry import ORDER_GONE_STATUSES, BrokerAPIError
from printer.support.text import truncate
from printer.support.types import MarketType
from printer.support.utils import (
    ZERO,
    dec_str,
    error_text,
    generate_id,
    is_options_symbol,
    position_unit_price,
)
from printer.tracking.models import (
    AdjustmentKind,
    AdjustmentSource,
    IncomeCredit,
    OrderLog,
    PositionAdjustment,
    PositionRow,
    SettlementSource,
    row_to_position,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    TERMINAL_ORDER_STATUSES,
    IncomeActivity,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    ReconciliationDrift,
)
from printer.trading.prediction import MarketResult, is_prediction_vbook_symbol

if TYPE_CHECKING:
    # Annotation-only; importing it at runtime pulls in the brokers package,
    # whose registry imports back from this module (circular). See module note.
    from printer.brokers.base import Broker

logger = structlog.get_logger()
_PRICE_QUANT = Decimal("0.00000001")  # 8 decimal places for price precision
# How long a drift must hold before it counts as persistent. Twice the slowest
# fill-booking reconcile tick (60s idle), so a fill in flight is booked first even
# when a tick waits behind a slow pass; well under the 5-minute full pass, which
# then confirms real drift.
_DRIFT_PERSISTENCE = timedelta(seconds=120)

# Thesis/invalidation are short claims, not essays — clip rather than reject.
THESIS_MAX = 500


class ReconcilablePosition(Protocol):
    """Minimal interface for broker positions used in drift reconciliation."""

    symbol: str
    qty: Decimal


def session_order_prefix(session_id: str) -> str:
    """The client_order_id prefix that marks an order as this session's."""
    return f"ptr-{session_id[:8]}-"


# ── Pure computation helpers ──────────────────────────────────────────────────


def _compute_fill_delta(
    prev_filled: Decimal,
    prev_avg: Decimal | None,
    total_filled: Decimal,
    avg_price: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute incremental fill quantity and price from cumulative broker totals.

    Returns ``(delta_qty, incremental_price)``.

    Brokers report cumulative filled_qty and a running weighted-average price.
    This back-computes the incremental fill price for the new shares so the
    virtual book can update cost basis correctly.
    """
    delta_qty = total_filled - prev_filled
    if prev_filled > ZERO and prev_avg is not None and prev_avg > ZERO:
        prev_cost = prev_filled * prev_avg
        total_cost = total_filled * avg_price
        incremental_price = ((total_cost - prev_cost) / delta_qty).quantize(_PRICE_QUANT)
        if incremental_price < ZERO:
            # Negative incremental price is nonsensical — fall back to cumulative avg
            logger.warning(
                "negative_incremental_price",
                prev_filled=str(prev_filled),
                prev_avg=str(prev_avg),
                total_filled=str(total_filled),
                avg_price=str(avg_price),
            )
            incremental_price = avg_price
    else:
        # First fill for this order — cumulative avg IS the fill price
        incremental_price = avg_price
    return delta_qty, incremental_price


def apply_buy_fill(
    old_qty: Decimal,
    old_avg: Decimal,
    delta: Decimal,
    price: Decimal,
    old_realized: Decimal,
    fee_delta: Decimal,
    fee_in_base: Decimal = ZERO,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute new position state after a buy fill.

    Returns ``(new_qty, new_avg_entry, new_realized_pnl)``.

    For equity buys and crypto sells: fees reduce realized P&L (fee_delta in USD).
    For crypto buys: fees are paid in the base asset (BTC for BTC/USD). Pass
    fee_in_base > 0 to adjust qty downward; fee_delta should be zero.
    The cost basis absorbs the fee: avg_entry_price = (gross_cost / net_qty).

    A buy against a short position covers it, realizing P&L against the short
    entry; buying through zero opens the remainder long at the fill price.
    """
    if old_qty < ZERO:
        # Covering a short (fee_in_base is crypto-buy-only; shorts are stocks-only).
        cover = min(delta, -old_qty)
        new_realized = (old_realized + cover * (old_avg - price) - fee_delta).quantize(_PRICE_QUANT)
        new_qty = old_qty + delta
        new_avg = price if new_qty > ZERO else old_avg
        return new_qty, new_avg, new_realized
    net_delta = delta - fee_in_base
    new_qty = old_qty + net_delta
    if new_qty != ZERO:
        new_avg = ((old_qty * old_avg + delta * price) / new_qty).quantize(_PRICE_QUANT)
    else:
        new_avg = ZERO
    new_realized = old_realized - fee_delta
    return new_qty, new_avg, new_realized


def apply_sell_fill(
    old_qty: Decimal,
    old_avg: Decimal,
    delta: Decimal,
    price: Decimal,
    old_realized: Decimal,
    fee_delta: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute new position state after a sell fill.

    Returns ``(new_qty, new_avg_entry, new_realized_pnl)``.

    Selling within the held long realizes ``delta * (price - avg_entry)``.
    Selling beyond it (or from flat/short) opens or extends a short: the
    short portion re-weights the average entry at the fill price and realizes
    nothing until covered.
    """
    new_qty = old_qty - delta
    close_qty = min(delta, max(old_qty, ZERO))
    open_qty = delta - close_qty
    new_realized = (old_realized + close_qty * (price - old_avg) - fee_delta).quantize(_PRICE_QUANT)
    if open_qty == ZERO:
        return new_qty, old_avg, new_realized  # avg entry doesn't change on closing sells
    if old_qty >= ZERO:
        # Opened a fresh short (possibly crossing zero) — entry is the fill price.
        return new_qty, price, new_realized
    # Extending an existing short — weight the short entry like a long add.
    new_avg = ((-old_qty * old_avg + open_qty * price) / -new_qty).quantize(_PRICE_QUANT)
    return new_qty, new_avg, new_realized


def drift_holders(drift: ReconciliationDrift) -> str:
    """The sessions whose book holds the drifted symbol, or that none does."""
    if not drift.session_breakdown:
        return "no session"
    return ", ".join(
        f"{drift.session_strategies.get(sid, 'unknown strategy')} {sid} ({qty})"
        for sid, qty in drift.session_breakdown.items()
    )


def alert_persistent_drift(
    alert_manager: AlertManager,
    drifts: Sequence[ReconciliationDrift],
    *,
    broker_label: str | None = None,
) -> None:
    """Send the aggregated persistent-drift alert for one broker pass.

    One message per pass (the alert cooldown is per event, session and scope, so
    per-symbol sends would suppress each other), always carrying the operator
    remediation pointer — shared so it can't drift apart between brokers. The
    label scopes the cooldown, so one broker's standing drift can't hold
    another's alert in it.
    """
    if not drifts:
        return
    body = "\n\n".join(
        f"Symbol: {d.symbol}\nBroker qty: {d.broker_qty}\n"
        f"Vbook qty: {d.virtual_sum_qty}\nDrift: {d.drift}\nHeld by: {drift_holders(d)}"
        for d in drifts
    )
    label = f"{broker_label}, " if broker_label else ""
    alert_manager.send_nowait(
        AlertEvent.POSITION_DRIFT_DETECTED,
        f"Position drift detected ({label}{len(drifts)} symbol(s))",
        f"{body}\n\nA position closed at the broker: record it with `printer ctl "
        "record-close <session> <symbol> --price <fill price>` once its session is "
        "stopped. A split or other whole-position rescale: `printer ctl adjust-position`. "
        "Otherwise, correct the account at the broker.",
        severity="warning",
        cooldown_scope=broker_label,
    )


# Agent-facing prose (ships in the cycle prompt as a system notice) — lives
# beside the adjustment math so the two adjustment paths can't drift apart.
def format_position_adjustment_notice(adj: PositionAdjustment, *, lead: str) -> str:
    """One notice body for any position adjustment; callers supply the lead
    sentence explaining the cause (announced split vs. operator correction)."""
    return (
        f"{lead} Your {adj.symbol} position is now {dec_str(adj.qty_after)} @ "
        f"${dec_str(adj.avg_entry_after)} avg entry (was {dec_str(adj.qty_before)} @ "
        f"${dec_str(adj.avg_entry_before)}). Total cost basis is unchanged. Open "
        f"{adj.symbol} orders were not resized — review your resting exits, notes, "
        f"and watch levels for {adj.symbol} against the new share count and price scale."
    )


def apply_position_adjustment(
    qty: Decimal, avg: Decimal, old_rate: Decimal, new_rate: Decimal
) -> tuple[Decimal, Decimal]:
    """Scale a position for a rate-pair adjustment: qty by new/old, avg by old/new.

    Multiply-before-divide keeps whole-share splits exact; avg quantizes at the
    same 8dp as the fill math. The ledger write and the replay check both call
    this, so they run identical Decimal ops and always agree.
    """
    return qty * new_rate / old_rate, (avg * old_rate / new_rate).quantize(_PRICE_QUANT)


class AdjustmentPlan(NamedTuple):
    """One session's pending out-of-band position adjustment (split or operator).

    expected_qty/expected_avg are the values the caller's gate math was computed
    on; the write compares-and-sets against them so a fill landing between gate
    and write can't be multiplied into the adjustment.
    """

    session_id: str
    symbol: str
    kind: AdjustmentKind
    old_rate: Decimal
    new_rate: Decimal
    expected_qty: Decimal
    expected_avg: Decimal
    source: AdjustmentSource
    corporate_action_id: str
    note: str | None = None


class IncomePlan(NamedTuple):
    """One session's share of a broker income payment, ready to credit."""

    session_id: str
    symbol: str
    qty: Decimal  # signed shares held at the record-date cutoff
    amount: Decimal  # signed USD to add to realized P&L


class IncomeStatus(StrEnum):
    """How fully the session books account for one income payment."""

    MATCHED = "matched"  # the books hold the account's share count
    MISMATCH = "mismatch"  # they hold a different count; credited by book shares
    UNOWNED = "unowned"  # no session held the shares at the record date
    UNATTRIBUTED = "unattributed"  # no share count or record date on the payment


class IncomeAttribution(NamedTuple):
    """How one broker income payment splits across session books."""

    status: IncomeStatus
    plans: list[IncomePlan]


class FillStatusResult(NamedTuple):
    """What ``record_fill_and_status`` did to an order."""

    changed: bool  # booked a fill or wrote a status
    fill_pending: bool  # a reported fill is left for reconciliation


class BookedFill(NamedTuple):
    """A fill just booked to a session's virtual book."""

    session_id: str
    strategy: str
    order_id: str
    symbol: str
    side: OrderSide
    qty: Decimal
    price: Decimal  # per position unit (x100 for options)
    spread_group_id: str | None


class BrokerOrderInfo(NamedTuple):
    """Broker-agnostic order fields needed for orphaned order recovery."""

    order_id: str
    client_order_id: str | None
    symbol: str
    side: OrderSide
    qty: Decimal
    filled_qty: Decimal
    filled_avg_price: Decimal | None
    status: str
    total_fees: Decimal | None = None
    order_type: str | None = None
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    trail_percent: Decimal | None = None
    time_in_force: str | None = None
    expires_at: datetime | None = None
    extended_hours: bool | None = None
    order_class: str = "simple"
    created_time: datetime | None = None
    spread_group_id: str | None = None
    risk_price: Decimal | None = None


@runtime_checkable
class ReconcilableOrder(Protocol):
    """Minimal interface for orders used in reconciliation.

    Satisfied by both equity ``Order`` and prediction-contract order adapters.
    The audit fields (``order_type`` and ``stop_price``) feed the per-pass row
    refresh; adapters return None for anything their broker doesn't report.
    """

    @property
    def filled_qty(self) -> Decimal: ...
    @property
    def filled_avg_price(self) -> Decimal | None: ...
    @property
    def status(self) -> Any: ...  # StrEnum with .value
    @property
    def total_fees(self) -> Decimal | None: ...  # None when broker doesn't report fees
    @property
    def order_type(self) -> str | None: ...
    @property
    def stop_price(self) -> Decimal | None: ...


class VirtualBook:
    """Virtual position book — tracks per-session positions within a shared broker account.

    All monetary values use Decimal. Methods are async because they hit SQLite.
    """

    def __init__(self, store: TrackingStore) -> None:
        self._store = store
        self._log = logger.bind(component="virtual_book")
        # Per-(session, symbol) mutex serializing the read-modify-write of a
        # position row (its primary key). Deliberately never pruned: removing a
        # lock with a waiter present lets a later caller mint a fresh lock for
        # the same key, so two coroutines would mutate one position concurrently.
        # Keeping every lock makes each key a stable mutex. The map grows
        # monotonically (one small Lock per distinct (session, symbol) ever
        # filled, no eviction), but per-lock cost is negligible at realistic scale.
        self._fill_locks: defaultdict[tuple[str, str], asyncio.Lock] = defaultdict(asyncio.Lock)
        # Per-session lock spanning risk-check → submit → record, to bound cumulative caps.
        self._session_order_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Account-wide lock serializing the portfolio-backstop read → check →
        # submit window across sessions (the per-session lock can't stop two
        # sessions from jointly breaching an account cap). Acquired inside the
        # session lock — session → account ordering is fixed everywhere, so no
        # deadlock — and only for risk-adding orders when the backstop is
        # configured, so it never throttles unconfigured deployments.
        self.account_order_lock = asyncio.Lock()
        # Serializes run_reconciliation() calls so that background and pre-cycle
        # reconciliation don't race on _previous_drifts or orphan recovery.
        self.reconcile_lock = asyncio.Lock()
        # Drift persistence: broker scope → {symbol → (drift amount, first seen)}.
        # Keyed by scope so different brokers' reconciliation passes don't
        # overwrite each other's state within a single run_reconciliation() call.
        self._previous_drifts: dict[str, dict[str, tuple[Decimal, datetime]]] = {}
        # Broker scope → the symbols its latest pass found persistent.
        self._standing_drifts: dict[str, list[str]] = {}
        # Per-symbol last-warned drift amount, so a steady-state drift (e.g. a
        # stopped session's stale position) warns once instead of every pass.
        self._last_drift_warned: dict[str, Decimal] = {}
        # Claimed drifts already evaluated for corporate actions with no match,
        # keyed symbol → drift amount. Standing claimed drift is a long-lived
        # state; without this memo it would re-query the broker's announcements
        # feed (and re-log gate rejections) on every full pass forever.
        self._ca_no_action: dict[str, Decimal] = {}
        self._fill_listener: Callable[[BookedFill], None] | None = None

    @property
    def store(self) -> TrackingStore:
        return self._store

    def on_fill(self, listener: Callable[[BookedFill], None]) -> None:
        """Hand each fill to *listener* once it is booked. The listener must
        return at once; an error from it is logged and the fill stays booked."""
        self._fill_listener = listener

    @contextlib.asynccontextmanager
    async def _holding_fill_locks(self, keys: Iterable[tuple[str, str]]) -> AsyncIterator[None]:
        """Hold the fill locks of *keys* — (session, symbol) pairs — taken in sorted
        order, so concurrent multi-lock callers can't deadlock (``record_fill``
        only ever holds one)."""
        async with contextlib.AsyncExitStack() as stack:
            for key in sorted(set(keys)):
                await stack.enter_async_context(self._fill_locks[key])
            yield

    def session_order_lock(self, session_id: str) -> asyncio.Lock:
        """Return the per-session lock spanning risk-check → submit → record-fill."""
        return self._session_order_locks[session_id]

    # ── Client Order ID ────────────────────────────────────────────────────

    def generate_client_order_id(self, session_id: str) -> str:
        """Generate a unique client_order_id tagged with the session ID."""
        return f"{session_order_prefix(session_id)}{generate_id()}"

    # ── Position Queries ───────────────────────────────────────────────────

    async def get_positions(self, session_id: str) -> list[Position]:
        """Get all open (non-zero qty) positions for a session."""
        rows = await self._store.get_session_positions(session_id)
        return [row_to_position(r) for r in rows if r["qty"] != ZERO]

    async def get_position(self, session_id: str, symbol: str) -> Position | None:
        """Get a single open position, or None if the session has none.

        Fully-closed rows (qty 0) read as no position, matching get_positions.
        """
        row = await self._store.get_session_position(session_id, symbol)
        if row is None or row["qty"] == ZERO:
            return None
        return row_to_position(row)

    async def get_total_realized_pnl(self, session_id: str) -> Decimal:
        """Sum realized P&L across ALL positions (including closed zero-qty rows)."""
        return await self._store.get_session_realized_pnl(session_id)

    async def get_pending_sell_qty(self, session_id: str, symbol: str) -> Decimal:
        """Sum unfilled sell qty for pending orders on a symbol."""
        return await self._store.get_pending_sell_qty(session_id, symbol)

    async def get_pending_buy_qty(self, session_id: str, symbol: str) -> Decimal:
        """Sum unfilled buy qty for pending orders on a symbol."""
        return await self._store.get_pending_buy_qty(session_id, symbol)

    # ── Order Lifecycle ────────────────────────────────────────────────────

    async def record_order(
        self,
        order_id: str,
        client_order_id: str,
        session_id: str,
        strategy_name: str,
        symbol: str,
        side: OrderSide,
        qty: Decimal,
        order_type: str | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        time_in_force: str | None = None,
        expires_at: datetime | None = None,
        extended_hours: bool | None = None,
        cycle_id: str | None = None,
        parent_order_id: str | None = None,
        order_class: str = "simple",
        status: str = "submitted",
        spread_group_id: str | None = None,
        thesis: str | None = None,
        invalidation: str | None = None,
        replaces_order_id: str | None = None,
        risk_price: Decimal | None = None,
        filled_qty: Decimal = ZERO,
        filled_avg_price: Decimal | None = None,
        total_fees: Decimal = ZERO,
    ) -> None:
        """Record a newly submitted order in the session order map.

        ``thesis``/``invalidation`` are clipped, never rejected — they're
        recorded context and must not fail an order. ``risk_price`` is the
        per-position-unit price a risk-checked order was valued at, which a buy
        reserves at while it works; on a spread's first buy leg, the spread's
        max loss per contract of that leg. ``filled_qty``, ``filled_avg_price``
        (per position unit) and ``total_fees`` are cumulative fill totals the
        order opens at without booking them: a replacement's, carried over from
        the order it replaced.
        """
        await self._store.record_session_order(
            order_id=order_id,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy_name=strategy_name,
            symbol=symbol,
            side=side.value,
            qty=qty,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_percent=trail_percent,
            time_in_force=time_in_force,
            expires_at=expires_at,
            extended_hours=extended_hours,
            cycle_id=cycle_id,
            parent_order_id=parent_order_id,
            order_class=order_class,
            status=status,
            spread_group_id=spread_group_id,
            thesis=truncate(thesis, THESIS_MAX) if thesis else None,
            invalidation=truncate(invalidation, THESIS_MAX) if invalidation else None,
            replaces_order_id=replaces_order_id,
            risk_price=risk_price,
            filled_qty=filled_qty,
            filled_avg_price=filled_avg_price,
            total_fees=total_fees,
        )
        self._log.info(
            "order_recorded",
            order_id=order_id,
            session_id=session_id,
            strategy=strategy_name,
            symbol=symbol,
            side=side.value,
            qty=str(qty),
        )

    async def record_fill(
        self,
        order_id: str,
        total_filled_qty: Decimal,
        filled_avg_price: Decimal,
        fee: Decimal = ZERO,
        *,
        broker: Broker | None = None,
    ) -> None:
        """Record a fill (full or partial) and update the virtual position.

        Books the fill only; the caller records the broker's status, which is
        never derived from quantities (a notional order's synthetic qty can sit
        below its true fill).

        This method is idempotent on total_filled_qty — it computes the delta
        from the last known filled_qty in the order map, so re-processing
        the same fill status is safe.

        ``fee`` is the **cumulative** total fees for this order (not a delta).
        The method computes the incremental fee from the previous recorded
        total_fees on the order row, so re-processing is safe.

        ``broker`` is consulted via ``estimate_fee_in_base`` for any
        base-asset fee deduction (e.g. Alpaca crypto buys).  When None or
        when the broker doesn't charge in-base fees for this symbol, no
        base-unit fee is deducted.

        A per-(session_id, symbol) lock prevents concurrent fills from reading
        stale position state during the read-modify-write cycle.
        """
        # Read order metadata (outside lock — just identifies the position key)
        order = await self._store.get_session_order(order_id)
        if order is None:
            self._log.warning("fill_for_unknown_order", order_id=order_id)
            return

        session_id = order.session_id
        symbol = order.symbol

        # Central multiplier — every record_fill caller gets per-contract dollars for options.
        filled_avg_price = position_unit_price(symbol, filled_avg_price)

        async with self._fill_locks[(session_id, symbol)]:
            # Re-read order under lock to get fresh filled_qty
            order = await self._store.get_session_order(order_id)
            if order is None:
                return

            side = order.side
            prev_filled = order.filled_qty

            raw_delta = total_filled_qty - prev_filled
            if raw_delta <= ZERO:
                return  # No new fills to process

            # Compute incremental fee (cumulative fees - previously recorded fees)
            prev_fees = order.total_fees
            fee_delta = max(ZERO, fee - prev_fees)

            # Back-compute the incremental fill price from broker's cumulative avg.
            prev_order_avg = order.filled_avg_price
            delta, incremental_price = _compute_fill_delta(
                prev_filled, prev_order_avg, total_filled_qty, filled_avg_price
            )

            # Compute new virtual position
            pos_row = await self._store.get_session_position(session_id, symbol)
            old_qty = pos_row["qty"] if pos_row else ZERO
            old_avg = pos_row["avg_entry_price"] if pos_row else ZERO
            old_realized = pos_row["realized_pnl"] if pos_row else ZERO

            strategy_name = order.strategy_name

            fee_in_base = ZERO
            if broker is not None:
                fee_in_base = broker.estimate_fee_in_base(
                    symbol=symbol,
                    filled_qty=delta,
                    filled_avg_price=incremental_price,
                    side=side,
                )
                if fee_in_base > ZERO:
                    # Broker deducts the fee in base — so the gross ``fee``
                    # it reports (if any) doesn't apply to USD realized_pnl,
                    # and must not be persisted as USD-applied on the order
                    # row either (fee metrics and the ledger replay read
                    # total_fees as dollars taken out of realized).
                    fee_delta = ZERO
                    fee = prev_fees

            if side == OrderSide.BUY:
                new_qty, new_avg, new_realized = apply_buy_fill(
                    old_qty, old_avg, delta, incremental_price, old_realized, fee_delta, fee_in_base
                )
            else:
                new_qty, new_avg, new_realized = apply_sell_fill(
                    old_qty, old_avg, delta, incremental_price, old_realized, fee_delta
                )
                if old_qty >= ZERO and new_qty < ZERO:
                    # Expected for allow_short strategies opening a short; for
                    # long-only sessions this marks an over-sell worth investigating
                    # (risk checks should have rejected the order).
                    self._log.info(
                        "position_went_short",
                        order_id=order_id,
                        session_id=session_id,
                        symbol=symbol,
                        sell_qty=str(delta),
                        prev_qty=str(old_qty),
                        new_qty=str(new_qty),
                    )

            # Atomically update order, position, and fill event in one transaction
            await self._store.record_fill_atomic(
                order_id=order_id,
                filled_qty=total_filled_qty,
                filled_avg_price=filled_avg_price,
                qty=new_qty,
                avg_entry_price=new_avg,
                realized_pnl=new_realized,
                total_fees=fee,
                fill_event_id=generate_id(),
                fill_qty=delta,
                fill_price=incremental_price,
                fill_fee=fee_delta,
                fill_fee_in_base=fee_in_base,
            )

            self._log.info(
                "fill_recorded",
                order_id=order_id,
                session_id=session_id,
                strategy=strategy_name,
                symbol=symbol,
                side=side.value,
                delta=str(delta),
                new_qty=str(new_qty),
                avg_entry=str(new_avg) if new_qty != ZERO else "closed",
            )
            # Note: the fill lock is intentionally never popped (see __init__).

        if self._fill_listener is not None:
            try:
                self._fill_listener(
                    BookedFill(
                        session_id=session_id,
                        strategy=strategy_name,
                        order_id=order_id,
                        symbol=symbol,
                        side=side,
                        qty=delta,
                        price=incremental_price,
                        spread_group_id=order.spread_group_id,
                    )
                )
            except Exception:
                self._log.warning("fill_listener_failed", order_id=order_id, exc_info=True)

    async def record_fill_and_status(
        self,
        order_id: str,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        status: str,
        *,
        fee: Decimal = ZERO,
        broker: Broker | None = None,
        expected_status: str | None = None,
    ) -> FillStatusResult:
        """Book the broker's cumulative fill, then record its status if it changed.

        An order reported ``filled`` first takes its filled quantity as its qty:
        a notional order's qty is an estimate until it fills.
        A fill past what's booked that can't be booked (no price, or a failed
        write) keeps a terminal status off the order: reconciliation revisits
        only working orders, so it stays working until a pass books the fill.
        With ``expected_status``, the status the caller judged its broker report
        against, the status is written only while the row still holds it, so a
        write landing since outranks the report.
        """
        row = await self._store.get_session_order(order_id)
        if row is None:
            raise RuntimeError(f"No order {order_id} to record")
        if status == OrderStatus.FILLED and filled_qty != row.qty:
            await self._store.update_session_order(order_id, qty=filled_qty)
        booked, unbooked = await self._book_reported_fill(
            row, filled_qty, filled_avg_price, fee=fee, broker=broker
        )
        if status == row.status:
            return FillStatusResult(changed=booked, fill_pending=unbooked)
        if unbooked and status in TERMINAL_ORDER_STATUSES:
            self._log.warning(
                "terminal_status_held_for_unbooked_fill",
                order_id=order_id,
                status=status,
                filled_qty=str(filled_qty),
            )
            return FillStatusResult(changed=False, fill_pending=True)
        written = await self.record_order_status(order_id, status, if_status=expected_status)
        return FillStatusResult(changed=booked or written, fill_pending=unbooked)

    async def _book_reported_fill(
        self,
        row: OrderLog,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        *,
        fee: Decimal,
        broker: Broker | None,
    ) -> tuple[bool, bool]:
        """Book a broker-reported cumulative fill past what ``row`` has booked.

        Returns (booked, unbooked): whether this call booked it, and whether a
        reported fill is still unbooked — no price yet, or a failed write.
        """
        if filled_qty <= row.filled_qty:
            return False, False
        if filled_avg_price is None:
            return False, True
        try:
            await self.record_fill(
                row.order_id, filled_qty, filled_avg_price, fee=fee, broker=broker
            )
        except Exception as e:
            self._log.error("fill_record_failed", order_id=row.order_id, error=error_text(e))
            return False, True
        return True, False

    async def record_order_status(
        self, order_id: str, status: str, *, if_status: str | None = None
    ) -> bool:
        """Record an order's broker status — usually terminal (canceled,
        expired, rejected, etc.), but a non-terminal status like
        ``pending_cancel`` is legal input and keeps the order in
        reconciliation's pending set. With *if_status*, only while the order
        holds that status. Returns whether it was written."""
        return await self._store.update_session_order(order_id, status=status, if_status=if_status)

    async def record_confirmed_cancel(self, order: OrderLog, canceled_qty: Decimal) -> bool:
        """Settle an order the venue confirmed it canceled ``canceled_qty`` of.

        The rest of the order had filled. With all of that fill booked the order
        is recorded canceled now; otherwise it stays pending (its reservation
        over-covering) until reconciliation books the fill. Returns whether a
        fill is still unbooked.
        """
        if order.unfilled_qty > canceled_qty:
            return True
        await self.record_order_status(order.order_id, "canceled")
        return False

    async def _refresh_order_audit_fields(self, row: OrderLog, order: ReconcilableOrder) -> None:
        """Follow a trailing stop's live trigger: the broker walks its stop_price as the
        market moves. No write when the row already matches."""
        if order.order_type != OrderType.TRAILING_STOP or order.stop_price is None:
            return
        # OrderLog stores per-position-unit prices (matches place_order_impl).
        live_trigger = position_unit_price(row.symbol, order.stop_price)
        if row.stop_price != live_trigger:
            await self._store.update_session_order(row.order_id, stop_price=live_trigger)

    async def record_leg_orders(
        self,
        parent_order_id: str,
        legs: list[Order],
        session_id: str,
        strategy_name: str,
        symbol: str,
        cycle_id: str | None = None,
    ) -> None:
        """Record bracket order legs in the virtual book.

        Legs are exit orders (take-profit / stop-loss) created by the broker
        and linked to the parent via ``parent_order_id``.  They are tracked
        as normal orders so reconciliation handles their fills automatically.
        """
        if is_options_symbol(symbol):
            # Options brackets aren't exposed by the typed wrapper; revisit
            # premium-notional handling for legs when they are.
            raise NotImplementedError("OCC bracket legs not supported")
        for leg in legs:
            # Only mleg parents lack a side, and notional orders a qty; bracket legs never do.
            if leg.side is None or leg.qty is None:
                raise RuntimeError("Bracket leg missing side/qty")
            await self.record_order(
                order_id=leg.id,
                client_order_id=leg.client_order_id or f"leg-{leg.id[:12]}",
                session_id=session_id,
                strategy_name=strategy_name,
                symbol=symbol,
                side=leg.side,
                qty=leg.qty,
                order_type=leg.order_type.value,
                limit_price=leg.limit_price,
                stop_price=leg.stop_price,
                time_in_force=leg.time_in_force.value,
                expires_at=leg.expires_at,
                extended_hours=leg.extended_hours,
                cycle_id=cycle_id,
                parent_order_id=parent_order_id,
            )

    async def record_replacement(
        self,
        original: OrderLog,
        new_order_id: str,
        new_client_order_id: str,
        *,
        qty: Decimal,
        order_type: str | None,
        limit_price: Decimal | None,
        stop_price: Decimal | None,
        trail_percent: Decimal | None,
        time_in_force: str | None,
        expires_at: datetime | None,
        extended_hours: bool | None,
        cycle_id: str | None,
        risk_price: Decimal | None,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        total_fees: Decimal,
    ) -> None:
        """Record an order replacement: mark ``original`` 'replaced', insert the new order.

        A replacement is the same intent on new terms, so its session, symbol,
        side, order class, bracket parent, spread group, and thesis/invalidation
        carry over from ``original``, and every working order that named
        ``original`` its parent (a bracket or OTO entry's exits, an OCO's other
        leg) names the replacement instead, as the broker's group does.

        ``filled_qty``, ``filled_avg_price`` (per position unit) and
        ``total_fees`` are the fills the broker reports the new order with when
        it accepts the replace: ``original``'s, carried over in its cumulative
        totals. The new order opens at them without booking them, so its fills
        book only past them; ``original``'s own row books its fills.
        """
        # Mark as replaced AND flag for fill verification in one update —
        # reconciliation will check if the broker partially filled this order
        # before the replacement was processed.
        await self._store.update_session_order(
            original.order_id, status="replaced", replacement_fill_checked=0
        )
        await self.record_order(
            order_id=new_order_id,
            client_order_id=new_client_order_id,
            session_id=original.session_id,
            strategy_name=original.strategy_name,
            symbol=original.symbol,
            side=original.side,
            qty=qty,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_percent=trail_percent,
            time_in_force=time_in_force,
            expires_at=expires_at,
            extended_hours=extended_hours,
            cycle_id=cycle_id,
            parent_order_id=original.parent_order_id,
            order_class=original.order_class,
            spread_group_id=original.spread_group_id,
            thesis=original.thesis,
            invalidation=original.invalidation,
            replaces_order_id=original.order_id,
            risk_price=risk_price,
            filled_qty=filled_qty,
            filled_avg_price=filled_avg_price,
            total_fees=total_fees,
        )
        await self._store.reparent_orders(original.order_id, new_order_id)
        self._log.info(
            "order_replaced",
            old_order_id=original.order_id,
            new_order_id=new_order_id,
            session_id=original.session_id,
            symbol=original.symbol,
            carried_filled_qty=str(filled_qty),
        )

    async def get_open_symbol_orders(self, session_id: str, symbol: str) -> list[OrderLog]:
        """Get all open (non-terminal) orders for a symbol in a session."""
        return await self._store.get_open_symbol_orders(session_id, symbol)

    async def correct_fill_fee(self, order_id: str, actual_fee: Decimal) -> bool:
        """True-up a terminal order's fees to the broker-reported actual.

        Idempotent set-to-actual: once ``total_fees`` matches, later passes
        no-op. The difference flows into realized P&L (recorded fees reduced
        it, so a lower actual gives the overage back). Non-terminal orders are
        skipped — their fees are still accumulating via ``record_fill``.
        """
        # Read outside the lock only to identify the position key.
        order = await self._store.get_session_order(order_id)
        if order is None or order.status not in TERMINAL_ORDER_STATUSES:
            return False
        async with self._fill_locks[(order.session_id, order.symbol)]:
            # Re-read under lock so the check runs against fresh state (mirrors record_fill).
            order = await self._store.get_session_order(order_id)
            if order is None or order.status not in TERMINAL_ORDER_STATUSES:
                return False
            recorded = order.total_fees
            if recorded == actual_fee:
                return False
            await self._store.apply_fee_correction(order_id=order_id, total_fees=actual_fee)
        self._log.info(
            "fee_corrected",
            order_id=order_id,
            symbol=order.symbol,
            recorded=str(recorded),
            actual=str(actual_fee),
        )
        return True

    async def record_settlement(
        self,
        session_id: str,
        symbol: str,
        settlement_price: Decimal,
        market_result: MarketResult | None = None,
        *,
        qty: Decimal | None = None,
        source: SettlementSource | None = None,
        note: str | None = None,
    ) -> bool:
        """Record a market settlement for a position, or for ``qty`` of it.

        Computes realized P&L as ``qty * (settlement_price - avg_entry_price)``,
        takes that qty off the position (all of it when ``qty`` is None), and
        atomically persists the result. Idempotent — returns False (and does
        nothing) if the position is already at zero qty. Negative qty (short
        option legs) settles sign-correctly. Raises ``ValueError`` for a ``qty``
        that is zero, against the position's side, or larger than it.
        ``source`` and ``note`` mark a settlement someone recorded by hand.

        No fee is deducted here — fees are tracked at the fill level (buy/sell).
        The P&L is rounded to 8 places, as a fill's is.

        Uses the same per-(session_id, symbol) lock as ``record_fill`` to prevent
        races with concurrent fills or duplicate settlement processing.
        """
        async with self._fill_locks[(session_id, symbol)]:
            pos_row = await self._store.get_session_position(session_id, symbol)
            if pos_row is None:
                return False

            held = pos_row["qty"]
            if held == ZERO:
                return False
            if qty is None:
                qty = held
            elif qty == ZERO or (qty < ZERO) != (held < ZERO) or abs(qty) > abs(held):
                msg = f"Can't settle {qty} of {symbol}: the position holds {held}"
                raise ValueError(msg)
            if qty < ZERO:
                # Settle anyway — the formula below is sign-correct for shorts
                # (a short leg settling below entry realizes +premium), and
                # refusing would wedge the position open forever. Short OCC legs
                # are normal (spreads); negative *prediction* qty can only come
                # from bookkeeping corruption, so flag that loudly.
                level = self._log.error if is_prediction_vbook_symbol(symbol) else self._log.info
                level(
                    "settlement_negative_qty",
                    session_id=session_id,
                    symbol=symbol,
                    qty=str(qty),
                )

            avg_entry = pos_row["avg_entry_price"]
            old_realized = pos_row["realized_pnl"]
            settlement_pnl = (qty * (settlement_price - avg_entry)).quantize(_PRICE_QUANT)
            new_realized = old_realized + settlement_pnl

            await self._store.record_settlement(
                session_id=session_id,
                symbol=symbol,
                realized_pnl=new_realized,
                remaining_qty=held - qty,
                settlement_id=generate_id(),
                qty=qty,
                avg_entry_price=avg_entry,
                settlement_price=settlement_price,
                pnl=settlement_pnl,
                market_result=market_result,
                source=source,
                note=note,
            )

        # Note: the fill lock is intentionally never popped (see __init__).
        self._log.info(
            "settlement_recorded",
            session_id=session_id,
            symbol=symbol,
            qty=str(qty),
            settlement_price=str(settlement_price),
            pnl=str(settlement_pnl),
            new_realized=str(new_realized),
        )
        return True

    async def record_position_adjustments(
        self, plans: Sequence[AdjustmentPlan]
    ) -> list[PositionAdjustment]:
        """Apply out-of-band position adjustments (corporate action or operator).

        Acquires every plan's (session, symbol) fill lock first, then
        compare-and-sets each row against the plan's expected values: a row
        that moved since the caller's gate math is skipped, as is one already
        journaled for this corporate action (the
        UNIQUE journal key makes retry after a partial application safe).
        Survivors are applied atomically in one transaction. Returns what was
        applied.
        """
        if not plans:
            return []
        ordered = sorted(plans, key=lambda p: (p.session_id, p.symbol))
        applied: list[PositionAdjustment] = []
        async with self._holding_fill_locks((p.session_id, p.symbol) for p in ordered):
            already_by_action = {
                key: await self._store.get_adjusted_session_ids(*key)
                for key in {(p.symbol, p.corporate_action_id) for p in ordered}
            }
            for plan in ordered:
                if plan.session_id in already_by_action[(plan.symbol, plan.corporate_action_id)]:
                    self._log.info(
                        "position_adjustment_already_applied",
                        session_id=plan.session_id,
                        symbol=plan.symbol,
                        corporate_action_id=plan.corporate_action_id,
                    )
                    continue
                row = await self._store.get_session_position(plan.session_id, plan.symbol)
                if row is None:
                    self._log.warning(
                        "position_adjustment_missing_row",
                        session_id=plan.session_id,
                        symbol=plan.symbol,
                    )
                    continue
                qty = row["qty"]
                avg = row["avg_entry_price"]
                if qty != plan.expected_qty or avg != plan.expected_avg:
                    self._log.warning(
                        "position_adjustment_skipped_stale_qty",
                        session_id=plan.session_id,
                        symbol=plan.symbol,
                        expected_qty=str(plan.expected_qty),
                        actual_qty=str(qty),
                        expected_avg=str(plan.expected_avg),
                        actual_avg=str(avg),
                    )
                    continue
                new_qty, new_avg = apply_position_adjustment(qty, avg, plan.old_rate, plan.new_rate)
                applied.append(
                    PositionAdjustment(
                        id=generate_id(),
                        session_id=plan.session_id,
                        symbol=plan.symbol,
                        kind=plan.kind,
                        old_rate=plan.old_rate,
                        new_rate=plan.new_rate,
                        qty_before=qty,
                        qty_after=new_qty,
                        avg_entry_before=avg,
                        avg_entry_after=new_avg,
                        source=plan.source,
                        corporate_action_id=plan.corporate_action_id,
                        note=plan.note,
                        adjusted_at=datetime.now(UTC),
                    )
                )
            if applied:
                await self._store.record_position_adjustments(applied)
        for adj in applied:
            self._log.info(
                "position_adjustment_recorded",
                session_id=adj.session_id,
                symbol=adj.symbol,
                kind=adj.kind,
                qty_before=str(adj.qty_before),
                qty_after=str(adj.qty_after),
                avg_before=str(adj.avg_entry_before),
                avg_after=str(adj.avg_entry_after),
                source=adj.source,
                corporate_action_id=adj.corporate_action_id,
            )
        return applied

    async def record_income(
        self, activity: IncomeActivity, attribution: IncomeAttribution
    ) -> list[IncomeCredit]:
        """Journal one broker income payment and credit each planned session's
        realized P&L, atomically, holding every planned fill lock so no fill
        interleaves with the credits. Returns the credits written.

        Raises sqlite3.IntegrityError if the payment is already journaled.
        """
        plans = attribution.plans
        async with self._holding_fill_locks((p.session_id, p.symbol) for p in plans):
            # Stamped under the locks, so the credit sorts after every fill it follows.
            now = datetime.now(UTC)
            income_credits = [
                IncomeCredit(
                    id=generate_id(),
                    activity_id=activity.activity_id,
                    session_id=plan.session_id,
                    symbol=plan.symbol,
                    qty=plan.qty,
                    amount=plan.amount,
                    credited_at=now,
                )
                for plan in plans
            ]
            await self._store.record_income(
                activity, status=attribution.status, income_credits=income_credits
            )
        return income_credits

    # ── Session Order Filtering ────────────────────────────────────────────

    async def get_session_orders(
        self,
        session_id: str,
        *,
        open_only: bool = False,
        cycle_id: str | None = None,
        symbols: list[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[OrderLog]:
        """Get full order details from orders table."""
        return await self._store.get_session_orders(
            session_id,
            open_only=open_only,
            cycle_ids=[cycle_id] if cycle_id is not None else None,
            symbols=symbols,
            limit=limit,
            offset=offset,
        )

    async def count_session_orders(
        self,
        session_id: str,
        *,
        open_only: bool = False,
        cycle_id: str | None = None,
        symbols: list[str] | None = None,
    ) -> int:
        """Count orders for a session (for pagination metadata)."""
        return await self._store.count_session_orders(
            session_id,
            open_only=open_only,
            cycle_ids=[cycle_id] if cycle_id is not None else None,
            symbols=symbols,
        )

    async def is_session_order(self, session_id: str, order_id: str) -> bool:
        """Check if an order belongs to a specific session."""
        owner = await self._store.get_order_session(order_id)
        return owner == session_id

    # ── Reconciliation ─────────────────────────────────────────────────────

    async def reconcile(
        self,
        broker_positions: Sequence[ReconcilablePosition],
        *,
        markets: set[MarketType] | None = None,
    ) -> list[ReconciliationDrift]:
        """Compare virtual position sums against actual broker positions.

        When *markets* is provided, only virtual positions from sessions of those
        market types are considered.  This prevents cross-market contamination
        (e.g. prediction positions appearing as phantom drift in equity checks).

        Returns a list of drifts (empty = perfect match).
        """
        all_virtual = await self._store.get_all_virtual_positions_by_symbol(markets=markets)

        broker_by_symbol = {p.symbol: p.qty for p in broker_positions}
        all_symbols = set(broker_by_symbol.keys()) | set(all_virtual.keys())

        mismatched: list[tuple[str, Decimal, Decimal, dict[str, Decimal]]] = []
        for symbol in sorted(all_symbols):
            broker_qty = broker_by_symbol.get(symbol, ZERO)
            virtual_entries = all_virtual.get(symbol, [])
            virtual_sum = sum((e["qty"] for e in virtual_entries), ZERO)
            if broker_qty != virtual_sum:
                breakdown = {e["session_id"]: e["qty"] for e in virtual_entries}
                mismatched.append((symbol, broker_qty, virtual_sum, breakdown))

        holders = sorted({sid for *_, breakdown in mismatched for sid in breakdown})
        strategy_names = {
            s.id: s.strategy_name for s in await self._store.get_sessions_bulk(holders)
        }

        drifts: list[ReconciliationDrift] = []
        for symbol, broker_qty, virtual_sum, breakdown in mismatched:
            drift = ReconciliationDrift(
                symbol=symbol,
                broker_qty=broker_qty,
                virtual_sum_qty=virtual_sum,
                drift=broker_qty - virtual_sum,
                session_breakdown=breakdown,
                session_strategies={
                    sid: strategy_names[sid] for sid in breakdown if sid in strategy_names
                },
            )
            drifts.append(drift)
            # Warn only when the drift is new or its amount changed — a
            # steady-state drift repeating every pass (e.g. a stopped
            # session's stale position) is noise that masks real drift.
            if self._last_drift_warned.get(symbol) != drift.drift:
                self._log.warning(
                    "position_drift",
                    symbol=symbol,
                    broker_qty=str(broker_qty),
                    virtual_sum=str(virtual_sum),
                    drift=str(drift.drift),
                    held_by=drift_holders(drift),
                )
                self._last_drift_warned[symbol] = drift.drift

        # Forget symbols that no longer drift (among those just checked) so a
        # later recurrence warns again. A symbol that vanishes entirely (gone from
        # both broker and book) keeps its entry, so an identical-magnitude
        # re-drift after full resolution may not re-warn — accepted as a cosmetic
        # gap to avoid per-market dedup state; the drift is still detected here.
        drifted = {d.symbol for d in drifts}
        for symbol in all_symbols - drifted:
            self._last_drift_warned.pop(symbol, None)
            # Also forget completed corporate-action evaluations, so a future
            # re-drift at the same amount is evaluated fresh.
            self._ca_no_action.pop(symbol, None)

        return drifts

    def track_persistent_drifts(
        self,
        drifts: list[ReconciliationDrift],
        *,
        scope: str,
        now: datetime,
    ) -> list[ReconciliationDrift]:
        """Return drifts that have held the same amount for ``_DRIFT_PERSISTENCE``.

        Persistence is measured in time, not passes: passes can run seconds apart,
        faster than fills are booked, so a fill still landing would otherwise look
        persistent. A changed amount restarts the clock.

        *scope* is the broker pass (e.g. "alpaca", "kalshi"): each maintains an
        independent tracking dict, wholesale-replaced per call — so different
        brokers' passes don't overwrite each other. Pass the scope's full drift
        list: a symbol left out counts as resolved and is forgotten.
        """
        prev = self._previous_drifts.get(scope, {})
        current: dict[str, tuple[Decimal, datetime]] = {}
        for d in drifts:
            seen = prev.get(d.symbol)
            current[d.symbol] = seen if seen is not None and seen[0] == d.drift else (d.drift, now)

        # Full replacement for THIS scope — clears resolved symbols
        self._previous_drifts[scope] = current

        persistent = [d for d in drifts if now - current[d.symbol][1] >= _DRIFT_PERSISTENCE]
        self._standing_drifts[scope] = [d.symbol for d in persistent]
        return persistent

    def standing_drift_symbols(self) -> list[str]:
        """Every broker's persistent drift as of its latest pass: the symbols, sorted."""
        return sorted({s for symbols in self._standing_drifts.values() for s in symbols})

    def should_evaluate_corporate_action(self, symbol: str, drift: Decimal) -> bool:
        """True unless this exact drift state was already evaluated with no match."""
        return self._ca_no_action.get(symbol) != drift

    def mark_corporate_action_no_match(self, symbol: str, drift: Decimal) -> None:
        """Record a completed no-match evaluation so it isn't repeated every pass."""
        self._ca_no_action[symbol] = drift

    async def get_virtual_position_rows_by_symbol(
        self, *, markets: set[MarketType] | None = None
    ) -> dict[str, list[PositionRow]]:
        """Open virtual position rows across all sessions, grouped by symbol."""
        return await self._store.get_all_virtual_positions_by_symbol(markets=markets)

    async def count_fills_for_symbol_since(self, symbol: str, since: datetime) -> int:
        """Fills in a symbol across all sessions at or after *since*."""
        return await self._store.count_fill_events_for_symbol_since(symbol, since)

    async def add_system_notice(self, session_id: str, message: str) -> str:
        """Queue a system-authored notice for the agent's next cycle prompt (a
        passthrough to the store's MessagesMixin)."""
        return await self._store.add_system_notice(session_id, message)

    async def get_all_positions_by_symbol(
        self, *, markets: set[MarketType] | None = None
    ) -> dict[str, Decimal]:
        """Aggregate virtual positions across ALL sessions, summed by symbol.

        When *markets* is provided, only positions from sessions of those market
        types are included.
        """
        all_virtual = await self._store.get_all_virtual_positions_by_symbol(markets=markets)
        return {
            symbol: sum((e["qty"] for e in entries), ZERO)
            for symbol, entries in all_virtual.items()
        }

    async def get_session_qtys_by_symbol(
        self, *, markets: set[MarketType] | None = None
    ) -> dict[str, dict[str, Decimal]]:
        """Open virtual position qty per session, by symbol: ``{symbol: {session_id: qty}}``.

        When *markets* is provided, only positions from sessions of those market
        types are included.
        """
        all_virtual = await self._store.get_all_virtual_positions_by_symbol(markets=markets)
        return {
            symbol: {e["session_id"]: e["qty"] for e in entries}
            for symbol, entries in all_virtual.items()
        }

    async def reconcile_pending_orders(
        self,
        get_order_fn: Callable[[OrderLog], Awaitable[ReconcilableOrder]],
        session_ids: set[str] | None = None,
        *,
        broker: Broker | None = None,
    ) -> int:
        """Reconcile all pending orders in the virtual book.

        Fetches current status from the broker for each non-terminal order.
        Updates fills and terminal statuses.

        Args:
            get_order_fn: Fetches the broker's current order for a pending row. It
                gets the whole row because a broker may need the order's own record
                (e.g. which contract it holds) to report its fills.
            session_ids: If set, only reconcile orders from these sessions.
            broker: Forwarded to the fill booking so base-unit fees come
                from the broker's ``estimate_fee_in_base``.

        Returns the number of orders whose fill or status actually changed.
        """
        if session_ids is not None:
            pending: list[OrderLog] = []
            for sid in session_ids:
                pending.extend(await self._store.get_pending_session_orders(session_id=sid))
        else:
            pending = await self._store.get_pending_session_orders()
        if not pending:
            return 0

        changed = 0
        symbols: set[str] = set()
        for pending_order in pending:
            oid = pending_order.order_id
            try:
                order = await get_order_fn(pending_order)
            except Exception as e:
                self._log.warning("reconcile_order_fetch_failed", order_id=oid, error=error_text(e))
                continue

            try:
                result = await self.record_fill_and_status(
                    oid,
                    order.filled_qty,
                    order.filled_avg_price,
                    order.status.value,
                    fee=order.total_fees or ZERO,
                    broker=broker,
                    expected_status=pending_order.status,
                )
            except Exception as e:
                # The order stays working, so the next pass retries it.
                self._log.error("reconcile_order_update_failed", order_id=oid, error=error_text(e))
                continue
            if result.changed:
                changed += 1
                symbols.add(pending_order.symbol)
            try:
                await self._refresh_order_audit_fields(pending_order, order)
            except Exception as e:
                self._log.warning("order_audit_refresh_failed", order_id=oid, error=error_text(e))

        if changed:
            self._log.info(
                "virtual_book_reconciled",
                changed=changed,
                symbols=",".join(sorted(symbols)),
            )
        return changed

    async def verify_replaced_order_fills(
        self,
        get_order_fn: Callable[[OrderLog], Awaitable[ReconcilableOrder]],
        session_ids: set[str] | None = None,
        *,
        broker: Broker | None = None,
    ) -> int:
        """Verify broker fills on replaced orders that haven't been checked.

        When an order is replaced, partial fills may exist at the broker
        that weren't recorded before the old order was marked terminal.
        This fetches the broker's final state and records any missed fills. An
        order stays unchecked while its fetch fails (unless the broker no longer
        has it) or it has a fill that can't be booked yet (no price, or a failed
        write), so a later pass books it.
        """
        unchecked = await self._store.get_unchecked_replaced_orders(session_ids)
        if not unchecked:
            return 0

        verified = 0
        for order_log in unchecked:
            oid = order_log.order_id
            try:
                broker_order = await get_order_fn(order_log)
            except Exception as e:
                status = e.status_code if isinstance(e, BrokerAPIError) else None
                self._log.warning(
                    "replaced_order_fetch_failed", order_id=oid, status=status, error=error_text(e)
                )
                if status in ORDER_GONE_STATUSES:
                    await self._store.update_session_order(oid, replacement_fill_checked=1)
                    verified += 1
                continue

            booked, unbooked = await self._book_reported_fill(
                order_log,
                broker_order.filled_qty,
                broker_order.filled_avg_price,
                fee=broker_order.total_fees or ZERO,
                broker=broker,
            )
            if unbooked:  # left unchecked for the next pass; a failed write logged already
                if broker_order.filled_avg_price is None:
                    self._log.warning(
                        "replaced_order_fill_unpriced",
                        order_id=oid,
                        filled_qty=str(broker_order.filled_qty),
                    )
                continue
            if booked:
                self._log.info(
                    "replaced_order_fill_recovered",
                    order_id=oid,
                    filled_qty=str(broker_order.filled_qty),
                    session_id=order_log.session_id,
                    symbol=order_log.symbol,
                )

            await self._store.update_session_order(oid, replacement_fill_checked=1)
            verified += 1

        if verified:
            self._log.info("replaced_orders_verified", count=verified)
        return verified

    async def reconcile_orphaned_orders(
        self,
        session_id: str,
        strategy_name: str,
        broker_orders: list[BrokerOrderInfo],
        *,
        broker: Broker | None = None,
    ) -> int:
        """Recover orders on the broker that are missing from the session order map.

        Scans broker orders whose client_order_id matches this session's
        prefix (ptr-{session_id[:8]}-).
        If an order is not tracked, it is recorded and any fills are processed.

        Args:
            broker_orders: Broker-agnostic order infos (use ``BrokerOrderInfo``).

        Returns count of recovered orders.
        """
        session_prefix = session_order_prefix(session_id)
        recovered = 0

        # Sort chronologically so a sell never applies before its buy (newest-first APIs).
        sorted_orders = sorted(
            broker_orders,
            key=lambda o: o.created_time or datetime.min.replace(tzinfo=UTC),
        )

        for order in sorted_orders:
            if order.client_order_id is None:
                continue
            if not order.client_order_id.startswith(session_prefix):
                continue

            if await self.is_session_order(session_id, order.order_id):
                continue

            self._log.warning(
                "orphaned_order_recovered",
                order_id=order.order_id,
                client_order_id=order.client_order_id,
                session_id=session_id,
                strategy=strategy_name,
                symbol=order.symbol,
            )
            await self.record_order(
                order_id=order.order_id,
                client_order_id=order.client_order_id,
                session_id=session_id,
                strategy_name=strategy_name,
                symbol=order.symbol,
                side=order.side,
                qty=order.qty,
                order_type=order.order_type,
                limit_price=order.limit_price,
                stop_price=order.stop_price,
                trail_percent=order.trail_percent,
                time_in_force=order.time_in_force,
                expires_at=order.expires_at,
                extended_hours=order.extended_hours,
                order_class=order.order_class,
                spread_group_id=order.spread_group_id,
                risk_price=order.risk_price,
            )

            result = await self.record_fill_and_status(
                order.order_id,
                order.filled_qty,
                order.filled_avg_price,
                order.status,
                fee=order.total_fees or ZERO,
                broker=broker,
            )
            recovered += 1
            if result.fill_pending:
                # A later order may sell what this one bought: the next pass books
                # this fill before it recovers them.
                break

        return recovered
