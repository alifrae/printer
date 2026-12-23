"""Alpaca reconciliation.

``reconcile_alpaca`` is the reconcile entry point registered via
``BrokerSpec.reconcile``; the ``reconciliation.py`` dispatcher calls it once per
broker. A pass covers every session at once, in this order:

1. Pending orders: each working order's fills and status from the broker.
2. Replaced orders: fills an order took before it was replaced.

A full pass goes on to:

3. Crypto fees: sell fees, charged in dollars, trued up to the broker's
   actuals; buy fees, taken in the coin, keep the taker-rate estimate.
4. Orphans: a session's orders the broker has and its book doesn't.
5. Expired options: settled at intrinsic value once the broker drops them.
6. Drift: books against broker positions, announced splits applied.
7. Income: dividends and distributions credited to the sessions that held.

When step 1 fails, steps 2-6 are skipped: the book is stale, so unbooked fills
would read as drift. With no sessions, a full pass runs steps 5-7.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

import structlog

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.alpaca.corporate_actions import CorporateAction, plan_split_adjustments
from printer.brokers.alpaca.fees import estimate_alpaca_order_fee
from printer.brokers.alpaca.market_data import MarketDataClient
from printer.core import income
from printer.core.virtual_book import (
    BrokerOrderInfo,
    IncomeAttribution,
    IncomeStatus,
    VirtualBook,
    alert_persistent_drift,
    format_position_adjustment_notice,
)
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.retry import order_read_gone
from printer.support.types import MarketType
from printer.support.utils import (
    ZERO,
    dec_str,
    error_text,
    is_options_symbol,
    make_cached_fetcher,
    parse_occ,
    position_unit_price,
)
from printer.tracking.models import AdjustmentKind, OrderLog, Session
from printer.trading.models import (
    BrokerPosition,
    IncomeActivity,
    Order,
    OrderClass,
    OrderStatus,
    OrderType,
    ReconciliationDrift,
    TimeInForce,
    intrinsic_value,
    spread_order_max_loss,
)
from printer.trading.orders import spread_leg_risk_prices
from printer.trading.sessions import ET, trading_date

if TYPE_CHECKING:
    from printer.config import Settings

# The market types this broker's drift pass owns. The corporate-action row
# fetch must use the same filter as the reconcile() that produced the drifts,
# or the gate math runs on mismatched inputs.
_ALPACA_MARKETS: set[MarketType] = {MarketType.STOCKS, MarketType.CRYPTO, MarketType.OPTIONS}

# How far back to search announcements for a drifted symbol.
_CA_LOOKBACK = timedelta(days=30)

# Daily-bar lookback when pricing an expired option's intrinsic value —
# wide enough to bridge a holiday-shifted OCC expiry date.
_EXPIRY_BAR_LOOKBACK_DAYS = 5

# CFEE activities land same-day, so this only needs to cover downtime and
# stop/resume gaps before the next full pass corrects the fills; the bound
# keeps old high-volume sessions under the activities page cap. Fills whose
# sessions get no full pass within the window keep their estimated fee.
_FEE_LOOKBACK = timedelta(days=30)

# Orphans are recovered within one full pass of creation, so the order fetch
# only needs to cover downtime and stop/resume gaps — not the oldest session's
# lifetime. Anything older surfaces as position drift.
_ORDER_LOOKBACK = timedelta(days=30)


def _gone_order(row: OrderLog) -> Order:
    """*row*'s order, which the broker no longer has, as canceled with the fill
    already booked."""
    return Order(
        id=row.order_id,
        symbol=row.symbol,
        side=row.side,
        qty=row.qty,
        filled_qty=row.filled_qty,
        order_type=OrderType(row.order_type),
        time_in_force=TimeInForce(row.time_in_force or TimeInForce.DAY),
        status=OrderStatus.CANCELED,
    )


class _AlpacaOrderWithFees:
    """Wraps an Alpaca Order to satisfy ReconcilableOrder including total_fees."""

    __slots__ = ("_order", "_total_fees")

    def __init__(self, order: Order) -> None:
        self._order = order
        self._total_fees = estimate_alpaca_order_fee(order)

    @property
    def filled_qty(self) -> Decimal:
        return self._order.filled_qty

    @property
    def filled_avg_price(self) -> Decimal | None:
        return self._order.filled_avg_price

    @property
    def status(self) -> OrderStatus:
        return self._order.status

    @property
    def total_fees(self) -> Decimal | None:
        return self._total_fees

    @property
    def order_type(self) -> str:
        return self._order.order_type.value

    @property
    def stop_price(self) -> Decimal | None:
        return self._order.stop_price


async def reconcile_alpaca(
    *,
    vbook: VirtualBook,
    broker: AlpacaBroker,
    sessions: dict[str, Session],
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
    full: bool,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Reconcile Alpaca-backed sessions and drift, in the module docstring's steps.

    A failed order-batch, positions or income fetch raises, failing the broker's pass.
    """
    if sessions:
        # The session pass runs the drift steps itself, and skips them when the
        # pending-order step fails.
        await _reconcile_alpaca_sessions(
            vbook,
            broker,
            settings,
            sessions,
            log,
            full=full,
            alert_manager=alert_manager,
        )
    elif full:
        # No sessions: the drift steps still run, so drift alerts fire on an
        # otherwise idle broker.
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=alert_manager)
    if full:
        # Account-level, and safe after a failed pending-order step: attribution
        # reads only the journal before each record date, which can no longer change.
        await _credit_income(vbook, broker, log, alert_manager)


async def _credit_income(
    vbook: VirtualBook,
    broker: AlpacaBroker,
    log: structlog.stdlib.BoundLogger,
    alert_manager: AlertManager,
) -> None:
    """Credit dividend and distribution payments to session books.

    Payments land days to weeks after the record date, often after a session
    stopped, so the fetch covers every payment since the first session; each is
    journaled exactly once.
    """
    since = await vbook.store.get_earliest_session_start()
    if since is None:
        return
    activities = await broker.get_income_activities(since.date().isoformat())
    processed = await vbook.store.get_processed_income_ids([a.activity_id for a in activities])
    credited: list[tuple[IncomeActivity, IncomeAttribution]] = []
    for activity in activities:
        if activity.activity_id in processed:
            continue
        # One payment's failure mustn't hold back the others.
        try:
            credited.append((activity, await income.credit_income(vbook, activity)))
        except Exception:
            log.error("income_credit_failed", activity_id=activity.activity_id, exc_info=True)
    if credited:
        log.info(
            "income_activities_processed",
            count=len(credited),
            statuses=dict(Counter(attribution.status.value for _, attribution in credited)),
        )
    income.alert_income_exceptions(
        alert_manager, [c for c in credited if c[1].status != IncomeStatus.MATCHED]
    )


async def _reconcile_alpaca_sessions(
    vbook: VirtualBook,
    broker: AlpacaBroker,
    settings: Settings,
    sessions: dict[str, Session],
    log: structlog.stdlib.BoundLogger,
    *,
    full: bool,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Steps 1-6 of the module docstring for ``sessions``, from one order batch."""
    oldest_start = min(s.started_at for s in sessions.values())
    order_after = max(oldest_start, datetime.now(UTC) - _ORDER_LOOKBACK)
    # No per-order fallback on a failed batch: it would multiply a dead broker's
    # timeout, under the lock every other broker's pass waits on.
    all_orders = await broker.get_orders_since(order_after.isoformat(), status="all")
    fetcher = make_cached_fetcher(all_orders, lambda o: o.id, broker.get_order)

    async def fetcher_with_fees(row: OrderLog) -> _AlpacaOrderWithFees:
        try:
            order = await fetcher(row.order_id)
        except AlpacaAPIError as e:
            # A paper account reset drops every order.
            if not order_read_gone(e, row.created_at):
                raise
            log.warning("alpaca_order_gone_treating_as_canceled", order_id=row.order_id)
            order = _gone_order(row)
        return _AlpacaOrderWithFees(order)

    session_ids = set(sessions.keys())

    try:
        await vbook.reconcile_pending_orders(
            fetcher_with_fees,
            session_ids=session_ids,
            broker=broker,
        )
    except Exception as e:
        log.error(
            "virtual_book_reconciliation_failed",
            error=error_text(e),
            hint="Skipping orphan recovery and drift detection" if full else None,
            exc_info=True,
        )
        return

    try:
        await vbook.verify_replaced_order_fills(
            fetcher_with_fees, session_ids=session_ids, broker=broker
        )
    except Exception as e:
        log.warning("replaced_order_fill_verification_failed", error=error_text(e))

    if not full:
        return

    await _true_up_crypto_fees(vbook, broker, sessions, oldest_start, log)

    broker_infos = _build_orphan_broker_infos(all_orders)
    for sid, session in sessions.items():
        try:
            recovered = await vbook.reconcile_orphaned_orders(
                sid,
                session.strategy_name,
                broker_infos,
                broker=broker,
            )
            if recovered:
                log.warning("orphaned_orders_recovered", session_id=sid, count=recovered)
        except Exception as e:
            log.warning("orphan_reconciliation_failed", session_id=sid, error=error_text(e))

    await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=alert_manager)


async def _true_up_crypto_fees(
    vbook: VirtualBook,
    broker: AlpacaBroker,
    sessions: dict[str, Session],
    oldest_start: datetime,
    log: structlog.stdlib.BoundLogger,
) -> None:
    """True up crypto fees from actual CFEE activities, when a session trades crypto.

    Alpaca doesn't report fees on orders, so every crypto fill books the taker-rate
    estimate; the activities feed attributes actual USD fees per order_id
    (live-verified; equity FEE rows are daily aggregates and stay estimated).
    Full passes only — fee bookkeeping doesn't need the fast-tick cadence.
    """
    if any(MarketType.CRYPTO in s.market_types for s in sessions.values()):
        fee_after = max(oldest_start, datetime.now(UTC) - _FEE_LOOKBACK)
        try:
            actual_fees = await broker.get_crypto_fee_activities(fee_after.isoformat())
        except Exception as e:
            log.warning("crypto_fee_activities_failed", error=error_text(e))
            actual_fees = {}
        corrected = 0
        for order_id, actual in actual_fees.items():
            # One order's broken ledger state mustn't hold back the others' true-ups.
            try:
                if await vbook.correct_fill_fee(order_id, actual):
                    corrected += 1
            except Exception:
                log.error("crypto_fee_correction_failed", order_id=order_id, exc_info=True)
        if corrected:
            log.info("crypto_fees_corrected", count=corrected)


def _build_orphan_broker_infos(all_orders: list[Order]) -> list[BrokerOrderInfo]:
    """Convert broker orders into ``BrokerOrderInfo`` for orphan recovery.

    Single-leg orders pass through directly. Mleg parents are skipped (empty
    symbol/side would pollute the orders table) but their ``legs`` are expanded
    into individual ``BrokerOrderInfo`` entries so any per-leg orphan can be
    recovered. Each leg inherits the parent's session-prefixed ``client_order_id``
    (the legs get broker-assigned UUIDs that don't carry our prefix), and the
    parent's broker id is recorded as the ``spread_group_id`` so the leg-pair
    linkage is preserved through reconciliation.

    Limit/stop on single-leg options are scaled to premium-notional to match
    ``place_order_impl``. Mleg legs have null per-leg limit price (the net price
    is on the parent and isn't carried into the leg row); they carry the
    ``risk_price`` a placed spread's legs carry, from the parent's max loss,
    unless the spread is of a shape Printer doesn't place.
    """
    infos: list[BrokerOrderInfo] = []
    for o in all_orders:
        if o.order_class is OrderClass.MLEG:
            if not o.legs:
                continue
            spread: list[BrokerOrderInfo] = []
            for leg in o.legs:
                # Legs always have symbol, side and qty (an mleg parent lacks the first two,
                # a notional order the qty).
                if leg.symbol is None or leg.side is None or leg.qty is None:
                    raise RuntimeError("Spread leg missing symbol/side/qty")
                spread.append(
                    BrokerOrderInfo(
                        order_id=leg.id,
                        client_order_id=o.client_order_id,
                        symbol=leg.symbol,
                        side=leg.side,
                        qty=leg.qty,
                        filled_qty=leg.filled_qty,
                        filled_avg_price=leg.filled_avg_price,
                        status=leg.status.value,
                        total_fees=estimate_alpaca_order_fee(leg),
                        order_type=leg.order_type.value,
                        limit_price=None,
                        stop_price=None,
                        trail_percent=None,
                        time_in_force=leg.time_in_force.value,
                        expires_at=leg.expires_at,
                        extended_hours=leg.extended_hours,
                        order_class=OrderClass.MLEG.value,
                        created_time=leg.submitted_at,
                        spread_group_id=o.id,
                    )
                )
            max_loss = spread_order_max_loss(o)
            if max_loss is not None:
                prices = spread_leg_risk_prices([(i.qty, i.side) for i in spread], max_loss)
                spread = [i._replace(risk_price=p) for i, p in zip(spread, prices, strict=True)]
            infos.extend(spread)
            continue
        # Non-mleg single-leg orders always populate symbol/side.
        if o.symbol is None or o.side is None:
            raise RuntimeError("Non-mleg order missing symbol/side")
        infos.append(
            BrokerOrderInfo(
                order_id=o.id,
                client_order_id=o.client_order_id,
                symbol=o.symbol,
                side=o.side,
                qty=o.qty or ZERO,  # a notional order reports none
                filled_qty=o.filled_qty,
                filled_avg_price=o.filled_avg_price,
                status=o.status.value,
                total_fees=estimate_alpaca_order_fee(o),
                order_type=o.order_type.value,
                limit_price=position_unit_price(o.symbol, o.limit_price) if o.limit_price else None,
                stop_price=position_unit_price(o.symbol, o.stop_price) if o.stop_price else None,
                trail_percent=o.trail_percent or None,
                time_in_force=o.time_in_force.value,
                expires_at=o.expires_at,
                extended_hours=o.extended_hours,
                order_class=o.order_class.value if o.order_class else "simple",
                created_time=o.submitted_at,
            )
        )
    return infos


async def _expiry_close(
    market_data: MarketDataClient,
    underlying: str,
    expiry: date,
    log: structlog.stdlib.BoundLogger,
) -> Decimal | None:
    """Daily close of *underlying* on *expiry* (ET), for intrinsic-value settlement.

    Prefers the exact expiry-date bar; falls back to the latest earlier bar in
    the lookback window (an OCC date can sit on a holiday-shifted session).
    None when no usable bar exists — caller skips and retries next pass.
    """
    start = datetime.combine(expiry - timedelta(days=_EXPIRY_BAR_LOOKBACK_DAYS), time(), tzinfo=ET)
    end = datetime.combine(expiry + timedelta(days=1), time(), tzinfo=ET)
    bars = await market_data.get_bars(
        underlying, "1Day", start=start, end=end, limit=_EXPIRY_BAR_LOOKBACK_DAYS + 1
    )
    dated = {trading_date(b.timestamp): b.close for b in bars}
    if expiry in dated:
        return dated[expiry]
    earlier = [d for d in dated if d < expiry]
    if earlier:
        used = max(earlier)
        log.info(
            "options_settlement_prior_session_close",
            underlying=underlying,
            expiry=str(expiry),
            bar_date=str(used),
        )
        return dated[used]
    return None


async def _settle_expired_options(
    vbook: VirtualBook,
    settings: Settings,
    broker_qty_by_symbol: dict[str, Decimal],
    log: structlog.stdlib.BoundLogger,
) -> None:
    """Settle expired OCC positions the broker no longer holds.

    Alpaca removes expired contracts overnight (OTM expires worthless, ITM
    auto-exercises into shares) but nothing told the virtual book — the
    position lingered forever with its P&L unrealized. Settles each
    (session, symbol) at intrinsic value on the expiry date through the same
    ``record_settlement`` path Kalshi resolutions use; short legs settle
    sign-correctly, so per-leg settlement nets spread P&L.

    Gated on expiry strictly before today (ET) AND the broker no longer
    reporting the contract, so in-flight overnight expiry processing is never
    front-run. The shares an ITM exercise delivers land as stock drift for the
    operator. Fail-soft — anything unpriceable retries next pass.
    """
    holdings = await vbook.get_session_qtys_by_symbol(markets={MarketType.OPTIONS})
    today_et = datetime.now(ET).date()
    expired: list[tuple[str, dict[str, Decimal]]] = []
    for symbol, by_session in holdings.items():
        # The OPTIONS-market filter is session-scoped: a stocks,options session
        # returns its stock rows too, and parse_occ would raise on those.
        if not is_options_symbol(symbol):
            continue
        if parse_occ(symbol)[1] >= today_et:
            continue
        if broker_qty_by_symbol.get(symbol):
            continue  # broker still holds it — expiry processing not finished
        expired.append((symbol, by_session))
    if not expired:
        return

    # Spread legs share (underlying, expiry) — one bar fetch prices them all.
    close_cache: dict[tuple[str, date], Decimal | None] = {}
    async with MarketDataClient(settings) as market_data:
        for symbol, by_session in expired:
            underlying, expiry, option_type, strike = parse_occ(symbol)
            cache_key = (underlying, expiry)
            if cache_key not in close_cache:
                try:
                    close_cache[cache_key] = await _expiry_close(
                        market_data, underlying, expiry, log
                    )
                except Exception as e:
                    log.warning(
                        "options_settlement_price_fetch_failed", symbol=symbol, error=error_text(e)
                    )
                    close_cache[cache_key] = None
            close = close_cache[cache_key]
            if close is None:
                log.warning(
                    "options_settlement_skipped_no_price", symbol=symbol, expiry=str(expiry)
                )
                continue
            intrinsic = intrinsic_value(option_type, strike, close)
            per_contract = position_unit_price(symbol, intrinsic)
            for session_id in by_session:
                ok = await vbook.record_settlement(session_id, symbol, per_contract)
                if ok:
                    log.info(
                        "expired_option_settled",
                        symbol=symbol,
                        session_id=session_id,
                        expiry=str(expiry),
                        underlying_close=str(close),
                        settlement_price=str(per_contract),
                    )


def _split_lead(action: CorporateAction) -> str:
    """Lead sentence for the split notice — world-framed, never bookkeeping-framed."""
    forward = action.kind == AdjustmentKind.FORWARD_SPLIT
    kind_h = "forward stock split" if forward else "reverse stock split"
    return (
        f"{action.symbol} executed a {dec_str(action.new_rate)}-for-"
        f"{dec_str(action.old_rate)} {kind_h} (ex-date {action.ex_date.isoformat()}). "
        f"Any P&L jump caused by the price rescale is an artifact of the split, "
        f"not a real gain or loss."
    )


async def _apply_corporate_actions(
    vbook: VirtualBook,
    broker: AlpacaBroker,
    drifts: list[ReconciliationDrift],
    positions: list[BrokerPosition],
    log: structlog.stdlib.BoundLogger,
    alert_manager: AlertManager,
) -> bool:
    """Detect announced splits behind claimed stock drifts and adjust books.

    Only claimed stock drifts (sessions hold the symbol, broker disagrees) are
    candidates; every gate lives in ``plan_split_adjustments``. Returns True
    when any adjustment was applied, so the caller recomputes drift.
    """
    candidates = [
        d
        for d in drifts
        if d.virtual_sum_qty > ZERO
        and d.broker_qty > ZERO
        and AlpacaBroker.classify_market(d.symbol) == MarketType.STOCKS
        # Standing claimed drift persists until resolved; skip states already
        # evaluated with no matching action, or every full pass re-queries the
        # announcements feed and re-logs the same gate rejections forever.
        and vbook.should_evaluate_corporate_action(d.symbol, d.drift)
    ]
    if not candidates:
        return False

    positions_by_symbol = {p.symbol: p for p in positions}
    virtual_rows = await vbook.get_virtual_position_rows_by_symbol(markets=_ALPACA_MARKETS)
    now = datetime.now(UTC)
    applied_any = False
    for drift in candidates:
        rows = virtual_rows.get(drift.symbol, [])
        broker_position = positions_by_symbol.get(drift.symbol)
        if not rows or broker_position is None:
            continue
        # Window floor: earliest opener (opened_at survives fills, unlike
        # updated_at, which a post-split fill would push past the announcement),
        # bounded to the lookback cap. Pre-m0012 rows have no opened_at.
        opened = [oa for r in rows if (oa := r["opened_at"]) is not None]
        start = max(min(opened, default=now - _CA_LOOKBACK), now - _CA_LOOKBACK).date()
        end = now.date()
        try:
            actions = await broker.get_corporate_actions(
                [drift.symbol], start.isoformat(), end.isoformat()
            )
        except Exception as e:
            log.warning("corporate_actions_fetch_failed", symbol=drift.symbol, error=error_text(e))
            continue
        log.info(
            "corporate_actions_checked",
            symbol=drift.symbol,
            start=start.isoformat(),
            end=end.isoformat(),
            count=len(actions),
        )
        matched = False
        for action in actions:
            if action.symbol != drift.symbol:
                continue
            fills_since = await vbook.count_fills_for_symbol_since(
                drift.symbol, datetime.combine(action.ex_date, time(), tzinfo=UTC)
            )
            plans = plan_split_adjustments(drift, action, broker_position, rows, fills_since)
            if plans is None:
                continue
            applied = await vbook.record_position_adjustments(plans)
            if not applied:
                continue
            matched = True
            applied_any = True
            log.info(
                "corporate_action_applied",
                symbol=drift.symbol,
                kind=action.kind,
                ratio=f"{action.new_rate}:{action.old_rate}",
                corporate_action_id=action.id,
                session_ids=[a.session_id for a in applied],
            )
            for adj in applied:
                await vbook.add_system_notice(
                    adj.session_id,
                    format_position_adjustment_notice(adj, lead=_split_lead(action)),
                )
            alert_manager.send_nowait(
                AlertEvent.POSITION_ADJUSTED,
                f"Position adjusted: {drift.symbol} {action.kind}",
                "\n".join(
                    f"Session {a.session_id}: {a.qty_before} @ {a.avg_entry_before} "
                    f"-> {a.qty_after} @ {a.avg_entry_after}"
                    for a in applied
                ),
                severity="info",
            )
            break  # one action per symbol per pass
        if not matched:
            # Completed evaluation, nothing applied — don't repeat it while
            # this exact drift persists. (A fetch failure above `continue`s
            # before this point, so transient errors retry next pass.)
            vbook.mark_corporate_action_no_match(drift.symbol, drift.drift)
    return applied_any


async def _reconcile_alpaca_drift(
    vbook: VirtualBook,
    broker: AlpacaBroker,
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
    *,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Drift detection and corporate-action adjustment (steps 5 and 6).

    Settles expired options first so freshly settled symbols drop out of this
    pass's drift report. Broker-announced splits behind claimed stock drift are
    auto-adjusted (journaled); residual drift that holds long enough to be
    persistent alerts, for the operator to resolve.
    """
    positions = await broker.get_positions()

    try:
        await _settle_expired_options(vbook, settings, {p.symbol: p.qty for p in positions}, log)
    except Exception:
        log.warning("options_settlement_failed", exc_info=True)

    drifts = await vbook.reconcile(positions, markets=_ALPACA_MARKETS)

    # Corporate-action pass: a broker-announced split behind a claimed
    # stock drift is applied to the books (journaled), then drift is
    # recomputed so alerting sees post-adjustment reality.
    # Scoped try/except: a failure here must still fall through to the
    # drift alert below, not abort the phase.
    if drifts:
        try:
            if await _apply_corporate_actions(vbook, broker, drifts, positions, log, alert_manager):
                drifts = await vbook.reconcile(positions, markets=_ALPACA_MARKETS)
        except Exception:
            log.warning("corporate_action_pass_failed", exc_info=True)

    # Persistence, on this pass's full drift list: the tracker replaces its
    # scope's state, and its time gate keeps fills still landing out of the alert.
    persistent = vbook.track_persistent_drifts(drifts, scope="alpaca", now=datetime.now(UTC))
    alert_persistent_drift(alert_manager, persistent)
