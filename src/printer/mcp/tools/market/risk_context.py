"""Risk-check inputs gathered before an order is gated.

Collects what ``RiskManager`` needs that it can't compute itself: the session's
virtual positions, pending order quantities and reserved notional, realized P&L,
drawdown, and the account-level aggregates the portfolio backstop reads across
every session sharing the broker account.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import structlog

from printer.brokers.base import PredictionBroker
from printer.core.risk import ContractEventContext, RiskManager
from printer.core.virtual_book import VirtualBook
from printer.mcp.state import BaseServerState, EquityServerState
from printer.support.types import OptionType
from printer.support.utils import (
    ZERO,
    is_options_symbol,
    parse_occ,
    position_unit_price,
    underlying_symbol,
)
from printer.tracking.models import OrderLog, PositionRow, row_to_position
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    TERMINAL_ORDER_STATUSES,
    OrderSide,
    Position,
    position_values,
)
from printer.trading.orders import PendingSells
from printer.trading.prediction import (
    decompose_contract_positions,
    is_prediction_vbook_symbol,
    parse_vbook_symbol,
)

logger = structlog.get_logger()


@dataclass(frozen=True)
class RiskContext:
    """Pre-fetched state needed by risk checks."""

    virtual_positions: list[Position]
    pending_sell_qty: Decimal
    realized_pnl: Decimal
    current_drawdown: Decimal
    pending_buy_qty: Decimal = ZERO
    pending_buy_notional: dict[str, Decimal] = field(default_factory=dict)
    # The part of pending_buy_notional working spreads hold, with every working leg.
    pending_spread_notional: dict[str, Decimal] = field(default_factory=dict)
    parent_reserved_qty: Decimal = ZERO
    # Working sells that could open a short; empty unless the session may short.
    pending_sell_notional: dict[str, PendingSells] = field(default_factory=dict)
    # Unfilled sell qty by symbol, fetched for a sell of an option.
    pending_sells: dict[str, Decimal] = field(default_factory=dict)


async def collect_risk_context(
    vbook: VirtualBook,
    tracker: TrackingStore,
    risk: RiskManager,
    session_id: str,
    symbol: str,
    is_sell: bool,
    replacing: OrderLog | None = None,
) -> RiskContext:
    """Fetch positions, pending sells, P&L, and drawdown — gathered for one round-trip.

    ``replacing`` is the stored row a replace is amending: its own unfilled
    notional is left out, and the reservation its bracket parent holds pulled
    in. Absent on the placement paths.
    """

    async def _zero() -> Decimal:
        return ZERO

    async def _empty_map[V]() -> dict[str, V]:
        return {}

    # Pending sells gate over-selling (and stack into the projected short).
    # Pending buys consume the cover capacity of a held short (check_order's
    # covers_short_buy). Fetched for every buy: held_qty isn't known until
    # positions load, and over-fetching is safe.
    # Pending buy NOTIONAL (per symbol) is reserved by the exposure/position
    # checks on risk-adding orders (buys AND short-opening sells) — committed
    # capital counts before it fills. Fetched only when a consuming limit is set,
    # with the part working spreads hold, whose legs also hold position slots, and,
    # when the session may short, the working sells that can open one.
    want_buy_qty = not is_sell
    want_pending_notional = (
        risk.limits.max_exposure is not None
        or risk.limits.max_position_value is not None
        or risk.limits.max_positions is not None
        or risk.limits.max_event_exposure is not None
    )
    exclude_order_id = replacing.order_id if replacing is not None else None
    # Nested because asyncio.gather only preserves element types up to six.
    (
        (
            virtual_positions,
            pending_sell_qty,
            pending_buy_qty,
            pending_buy_notional,
            realized_pnl,
            current_drawdown,
        ),
        parent_reserved_qty,
        pending_spread_notional,
        pending_sell_notional,
        pending_sells,
    ) = await asyncio.gather(
        asyncio.gather(
            vbook.get_positions(session_id),
            vbook.get_pending_sell_qty(session_id, symbol) if is_sell else _zero(),
            vbook.get_pending_buy_qty(session_id, symbol) if want_buy_qty else _zero(),
            tracker.get_pending_buy_notional_by_symbol(
                session_id, exclude_order_id=exclude_order_id
            )
            if want_pending_notional
            else _empty_map(),
            tracker.get_session_realized_pnl(session_id),
            tracker.get_current_drawdown(session_id)
            if risk.limits.max_drawdown is not None
            else _zero(),
        ),
        _parent_reservation(tracker, replacing) if replacing is not None else _zero(),
        tracker.get_pending_spread_notional_by_symbol(session_id, exclude_order_id=exclude_order_id)
        if want_pending_notional
        else _empty_map(),
        tracker.get_pending_sell_notional_by_symbol(session_id, exclude_order_id=exclude_order_id)
        if want_pending_notional and risk.limits.allow_short
        else _empty_map(),
        leg_sale_pending_sells(vbook, session_id)
        if is_sell and is_options_symbol(symbol)
        else _empty_map(),
    )
    return RiskContext(
        virtual_positions=virtual_positions,
        pending_sell_qty=pending_sell_qty,
        realized_pnl=realized_pnl,
        current_drawdown=current_drawdown,
        pending_buy_qty=pending_buy_qty,
        pending_buy_notional=pending_buy_notional,
        pending_spread_notional=pending_spread_notional,
        parent_reserved_qty=parent_reserved_qty,
        pending_sell_notional=pending_sell_notional,
        pending_sells=pending_sells,
    )


async def leg_sale_pending_sells(vbook: VirtualBook, session_id: str) -> dict[str, Decimal]:
    """Unfilled sell qty by symbol, for the leg-sale rule. A working spread order whose
    unfilled legs are net long on each side covers itself (the broker fills its legs
    together) and is left out; one whose long leg's fill was booked first is not."""
    orders = await vbook.get_session_orders(session_id, open_only=True)
    net: dict[tuple[str, OptionType], Decimal] = defaultdict(lambda: ZERO)
    for o in orders:
        if o.spread_group_id is not None:
            signed = o.unfilled_qty if o.side is OrderSide.BUY else -o.unfilled_qty
            net[o.spread_group_id, parse_occ(o.symbol)[2]] += signed
    uncovered = {group for (group, _), qty in net.items() if qty < ZERO}
    sells: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for o in orders:
        if o.side is OrderSide.SELL and (
            o.spread_group_id is None or o.spread_group_id in uncovered
        ):
            sells[o.symbol] += o.unfilled_qty
    return dict(sells)


async def _parent_reservation(tracker: TrackingStore, order: OrderLog) -> Decimal:
    """Qty an unfilled bracket/OTO parent entry reserves for its exit leg, signed by parent side.

    ZERO for a terminal parent (its fill is already in the position) — including
    one that was itself replaced — for a missing one, and for OCO, whose parent
    row is another exit on the same side rather than an entry.
    """
    if order.parent_order_id is None:
        return ZERO
    parent = await tracker.get_session_order(order.parent_order_id)
    if parent is None or parent.status in TERMINAL_ORDER_STATUSES or parent.side == order.side:
        return ZERO
    return parent.unfilled_qty if parent.side == OrderSide.BUY else -parent.unfilled_qty


@dataclass(frozen=True)
class PortfolioRiskContext:
    """Account-wide risk state for the portfolio backstop.

    Defaults are the all-clear case (no drawdown, no exposure, no cap) so paths
    with no configured account limit, and sells, pass straight through.
    """

    account_drawdown: Decimal = ZERO
    account_symbol_notional: Decimal = ZERO
    account_symbol_cap: Decimal | None = None
    account_exposure: Decimal = ZERO


async def account_drawdown_value(state: BaseServerState) -> Decimal:
    """Account-wide drawdown (see ``get_account_drawdown``), or ZERO when the limit is off."""
    if state.settings.portfolio_risk.max_account_drawdown is None:
        return ZERO
    return await state.tracker.get_account_drawdown()


async def account_exposure_value(state: BaseServerState) -> Decimal:
    """Dollars held or on order across every session, at cost, or ZERO when the
    limit is off."""
    if state.settings.portfolio_risk.max_total_exposure is None:
        return ZERO
    # Orders before positions: a fill booked between the two reads counts twice, never zero.
    pending = await state.tracker.get_pending_buy_notional_by_symbol(None)
    by_symbol = await state.tracker.get_all_virtual_positions_by_symbol()
    by_session: defaultdict[str, list[PositionRow]] = defaultdict(list)
    for rows in by_symbol.values():
        for row in rows:
            by_session[row["session_id"]].append(row)
    held = sum(
        (
            value
            for rows in by_session.values()
            for value in position_values(row_to_position(row) for row in rows)
        ),
        ZERO,
    )
    return held + sum(pending.values(), ZERO)


async def _account_equity(state: EquityServerState) -> Decimal:
    """Total account equity for resolving percentage-of-equity portfolio limits.

    Prefers the live broker balance; falls back to the sessions' aggregate
    equity (capital still at work plus lifetime P&L, so on the conservative
    side) so a transient broker error doesn't silently disable the backstop.
    """
    try:
        equity, _buying_power, _cash = await state.broker.get_account_summary()
        return equity
    except state.broker_errors:
        aggregate = await state.tracker.get_aggregate_equity()
        return aggregate.equity if aggregate is not None else ZERO


async def collect_portfolio_risk_context(
    state: EquityServerState,
    symbol: str,
    price: Decimal | None,
    is_sell: bool,
) -> PortfolioRiskContext:
    """Account-wide drawdown, capital in use and per-underlying exposure for the
    portfolio backstop.

    No-op (all-clear default) when no account-wide limit is set — the
    cross-session queries only run when a limit is actually configured.

    Symbol concentration applies to risk-adding buys in spot markets
    (stocks/crypto) where a per-underlying notional is well-defined — one
    fungible unit at one price summed across all sessions. Options
    (heterogeneous per-contract premiums) and prediction markets (covered by
    the per-event exposure cap) get drawdown only, as do sells — but sells DO
    carry the account drawdown, since a short-opening sell is risk-adding and
    must not slip past the account breaker.
    """
    portfolio = state.settings.portfolio_risk
    if not portfolio.is_active():
        return PortfolioRiskContext()

    account_exposure = ZERO if is_sell else await account_exposure_value(state)
    if is_sell or not (portfolio.symbol_exposure_configured and state.market.is_spot):
        return PortfolioRiskContext(
            account_drawdown=await account_drawdown_value(state),
            account_exposure=account_exposure,
        )

    # Fan out the independent account-wide reads — drawdown, cross-session
    # positions and unfilled buys, and (only when a pct cap is set) account equity.
    need_equity = portfolio.max_symbol_exposure_pct is not None
    coros: list[Awaitable[Any]] = [
        account_drawdown_value(state),
        state.virtual_book.get_all_positions_by_symbol(markets={state.market}),
        state.tracker.get_pending_buy_notional_by_symbol(None),
    ]
    if need_equity:
        coros.append(_account_equity(state))
    account_drawdown, by_symbol, pending_by_symbol, *rest = await asyncio.gather(*coros)
    equity = rest[0] if need_equity else ZERO

    account_symbol_notional = ZERO
    unit_price = position_unit_price(symbol, price)
    if unit_price is not None:
        target = underlying_symbol(symbol).upper()
        agg_qty = sum(
            (qty for sym, qty in by_symbol.items() if underlying_symbol(sym).upper() == target),
            ZERO,
        )
        account_symbol_notional = agg_qty * unit_price
        # Unfilled buys across all sessions are committed capital whose fills
        # haven't landed yet — without them, sessions placing seconds apart
        # jointly breach the cap. Spot symbols only, mirroring the position
        # aggregate above.
        account_symbol_notional += sum(
            (
                notional
                for sym, notional in pending_by_symbol.items()
                if not is_options_symbol(sym)
                and not is_prediction_vbook_symbol(sym)
                and underlying_symbol(sym).upper() == target
            ),
            ZERO,
        )

    cap = portfolio.resolved_symbol_cap(equity)
    if cap is None and need_equity and equity <= ZERO:
        # pct-only cap couldn't resolve (equity unavailable) — the limit is
        # inert this cycle. Surface it so the silent fail-open is visible.
        logger.warning(
            "portfolio_symbol_cap_unresolved_zero_equity",
            symbol=symbol,
            market=state.market.value,
        )

    return PortfolioRiskContext(
        account_drawdown=account_drawdown,
        account_symbol_notional=account_symbol_notional,
        account_symbol_cap=cap,
        account_exposure=account_exposure,
    )


async def collect_contract_event_context(
    broker: PredictionBroker,
    contract_ticker: str,
    virtual_positions: list[Position],
    pending_by_vbook_symbol: Mapping[str, Decimal],
) -> ContractEventContext:
    """Resolve event_ticker for the new order, existing positions, and pending
    buys, then pre-sum the same-event filled cost basis and pending-buy notional.

    Fail-closed: any broker resolution failure raises. The caller wraps in
    ToolError — the cap is mandatory and we can't safely place the order
    without knowing its event group.

    ``pending_by_vbook_symbol`` is the session's unfilled-buy notional map
    (already fetched by ``collect_risk_context``) so unfilled limit buys count
    toward the cap *before* any sibling has filled.
    """
    symbol_map, position_tickers = decompose_contract_positions(virtual_positions)

    new_event_ticker = await broker.resolve_event_ticker(contract_ticker)

    # Single pass over pending buys: classify, parse, and remember underlying ticker.
    pending_parsed: dict[str, tuple[str, Decimal]] = {
        sym: (parse_vbook_symbol(sym)[0], notional)
        for sym, notional in pending_by_vbook_symbol.items()
        if is_prediction_vbook_symbol(sym)
    }
    all_tickers: dict[str, None] = dict.fromkeys(position_tickers)
    for ticker, _ in pending_parsed.values():
        all_tickers.setdefault(ticker, None)

    resolved = await broker.resolve_event_tickers(list(all_tickers))

    same_event_filled_cost = sum(
        (
            p.cost_basis
            for p in virtual_positions
            if (info := symbol_map.get(p.symbol)) is not None
            and resolved[info[0]] == new_event_ticker
        ),
        ZERO,
    )
    same_event_pending_buy_notional = sum(
        (
            notional
            for ticker, notional in pending_parsed.values()
            if resolved[ticker] == new_event_ticker
        ),
        ZERO,
    )

    return ContractEventContext(
        event_ticker=new_event_ticker,
        same_event_filled_cost=same_event_filled_cost,
        same_event_pending_buy_notional=same_event_pending_buy_notional,
    )
