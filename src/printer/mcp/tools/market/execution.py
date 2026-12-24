"""Shared MCP server execution logic — _impl functions and vbook helpers."""

import asyncio
import functools
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
import structlog.stdlib
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import BaseModel

from printer.core.risk import RejectionKind, ReservationChange, RiskCheckResult
from printer.core.virtual_book import THESIS_MAX, VirtualBook
from printer.mcp.auth import request_from_script
from printer.mcp.errors import BenignToolError
from printer.mcp.responses import (
    ClosePositionResult,
    LinkedOrderStatus,
)
from printer.mcp.state import (
    BaseServerState,
    EquityServerState,
    OptionsServerState,
    check_writable,
    get_state,
    require_session,
    state_broker,
)
from printer.mcp.tools.market.risk_context import (
    account_drawdown_value,
    account_exposure_value,
    collect_portfolio_risk_context,
    collect_risk_context,
    leg_sale_pending_sells,
)
from printer.mcp.tools.market.symbols import canonical_symbol, order_symbol
from printer.prompts.order_lines import order_journal_line
from printer.support.alerts import AlertEvent
from printer.support.retry import BrokerAPIError
from printer.support.types import AgentRole, MarketType
from printer.support.utils import (
    ZERO,
    error_text,
    format_validation_error,
    is_options_symbol,
    opt_decimal,
    position_unit_price,
    share_price,
    to_decimal,
)
from printer.tracking.models import OrderLog
from printer.trading.models import (
    FILLED_ORDER_STATUSES,
    TERMINAL_ORDER_STATUSES,
    MultilegLeg,
    MultilegOrderRequest,
    Order,
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionIntent,
    StopLoss,
    StrategyAccount,
    TakeProfit,
    TimeInForce,
    build_strategy_account,
    compute_spread_max_loss,
    options_close_intent,
)
from printer.trading.orders import (
    reserve_price,
    reserved_notional,
    spread_leg_risk_prices,
    working_qty,
)
from printer.trading.prediction import (
    ContractOrder,
    parse_vbook_symbol,
)

logger = structlog.get_logger()

# Synthetic-qty precision for notional orders (Alpaca supports 9dp fractionals).
_NOTIONAL_QTY_QUANT = Decimal("0.000000001")

THESIS_DESCRIPTION = (
    "Why this trade, why now — reviewed later against the outcome. "
    f"{THESIS_MAX} chars max; longer is cut"
)
INVALIDATION_DESCRIPTION = (
    "The condition that proves the thesis wrong and triggers your exit — put the numeric "
    f"trigger first. {THESIS_MAX} chars max; longer is cut"
)


def no_position_error(symbol: str) -> str:
    return f"No position in {symbol}"


def split_mleg_legs(orders: list[OrderLog]) -> tuple[list[OrderLog], list[OrderLog]]:
    """Partition into (cancellable, mleg_legs) — the broker rejects DELETE on
    individual spread-leg ids; the spread owner cancels via parent."""
    cancellable = [o for o in orders if o.order_class != OrderClass.MLEG.value]
    legs = [o for o in orders if o.order_class == OrderClass.MLEG.value]
    return cancellable, legs


def _extract_cancel_fills(
    broker_order: Order | ContractOrder, row: OrderLog
) -> tuple[Decimal, Decimal | None]:
    """Extract filled qty and avg price (per contract/share ``row`` holds) from any broker order."""
    if isinstance(broker_order, Order):
        return broker_order.filled_qty, broker_order.filled_avg_price
    if isinstance(broker_order, ContractOrder) and broker_order.filled_count > 0:
        _, held_side = parse_vbook_symbol(row.symbol)
        return broker_order.filled_count, broker_order.fill_price_for(held_side)
    return ZERO, None


@asynccontextmanager
async def order_locks(
    state: BaseServerState, session_id: str, side: OrderSide
) -> AsyncIterator[None]:
    """Locks spanning risk-check → submit → record for the order paths.

    Session lock always; account lock nested inside it only for buys with the
    account backstop active (ordering rationale on VirtualBook.account_order_lock).
    """
    vbook = state.virtual_book
    async with vbook.session_order_lock(session_id):
        if side == OrderSide.BUY and state.settings.portfolio_risk.is_active():
            async with vbook.account_order_lock:
                yield
        else:
            yield


def _cancel_fill_fee(
    state: BaseServerState,
    broker_order: Order | ContractOrder,
    filled_qty: Decimal,
    filled_avg: Decimal,
) -> Decimal:
    """Cumulative fees for a cancel-recovered partial fill.

    Kalshi reports actual fees on the order; Alpaca doesn't, so estimate with
    the same routine the live fill path uses.
    """
    if isinstance(broker_order, ContractOrder):
        return broker_order.total_fees
    if isinstance(broker_order, Order) and isinstance(state, EquityServerState):
        # The order's own market: a request that isn't market-scoped resolves an
        # arbitrary state, and one Alpaca broker serves stocks, crypto and options.
        # Mleg parents carry no symbol or side; OPTIONS fee routing ignores side.
        market = (
            MarketType.OPTIONS
            if broker_order.order_class == OrderClass.MLEG
            else state.broker.classify_market(broker_order.symbol or "")
        )
        if market is None:
            msg = f"No market for order {broker_order.id} ({broker_order.symbol!r})"
            raise ValueError(msg)
        return state.broker.estimate_fee(
            filled_qty=filled_qty,
            filled_avg_price=filled_avg,
            side=broker_order.side or OrderSide.SELL,
            market=market,
        )
    return ZERO


@dataclass(frozen=True, slots=True)
class CancelOutcome:
    """An order's state after a cancel request."""

    status: str
    # Filled before the order ended; zero or None when nothing filled or the venue doesn't say.
    filled_before_cancel: Decimal | None = None
    # That fill isn't in the book yet — reconciliation books it next pass.
    fill_pending: bool = False
    # The venue's answer when it refused the cancel (a 422).
    refusal: str | None = None

    @property
    def refused(self) -> bool:
        """Whether the venue refused the cancel of an order still working. A refusal
        of one already canceling or ended was a cancel racing that end."""
        return (
            self.refusal is not None
            and self.status not in TERMINAL_ORDER_STATUSES
            and self.status != OrderStatus.PENDING_CANCEL
        )


async def cancel_and_record(
    state: BaseServerState,
    order: OrderLog,
    log: structlog.stdlib.BoundLogger,
) -> CancelOutcome:
    """Cancel an order, record any partial fills, and record its real status.

    A venue that confirms the cancel (Kalshi) reports how much it removed, which
    settles the order without a read-back — reads can lag the cancel. Otherwise
    the order is read back: the status may be non-terminal (``pending_cancel``)
    when the broker accepted the cancel but hasn't finalized it, and recording
    that keeps the order in reconciliation's pending set so the true terminal
    state lands eventually. A failed read-back leaves the order as it was for
    reconciliation to settle — assuming it canceled would lose a fill that beat it.

    A cancel the venue refuses with a 422 is read back too, since an order already
    canceling or ended draws one: the outcome carries the refusal, and ``refused``
    says whether the order is still working.
    """
    canceled, refusal = await _request_cancel(state, order.order_id, order.symbol, log)
    if canceled is not None:
        pending = await state.virtual_book.record_confirmed_cancel(order, canceled)
        return CancelOutcome(
            "canceled", filled_before_cancel=order.qty - canceled, fill_pending=pending
        )
    return await _read_back_cancel(state, order, refusal, log)


async def cancel_spread_and_record(
    state: BaseServerState,
    legs: list[OrderLog],
    log: structlog.stdlib.BoundLogger,
) -> list[CancelOutcome]:
    """Cancel a spread order whole, through its parent (the broker refuses a leg's
    id), and record each working leg's real status as ``cancel_and_record`` does;
    the outcomes are in ``legs``' order."""
    first = legs[0]
    cancel_id = first.spread_group_id or first.order_id
    _, refusal = await _request_cancel(state, cancel_id, first.symbol, log)

    async def outcome(leg: OrderLog) -> CancelOutcome:
        if leg.status in TERMINAL_ORDER_STATUSES:
            return CancelOutcome(leg.status)
        return await _read_back_cancel(state, leg, refusal, log)

    return list(await asyncio.gather(*(outcome(leg) for leg in legs)))


async def _request_cancel(
    state: BaseServerState, order_id: str, symbol: str, log: structlog.stdlib.BoundLogger
) -> tuple[Decimal | None, str | None]:
    """Send a cancel: the quantity the venue confirms it removed, and its answer
    when it refused the cancel with a 422."""
    try:
        return await state_broker(state).cancel_order(order_id, symbol=symbol), None
    except BrokerAPIError as e:
        if e.status_code != 422:
            raise
        refusal = state.format_broker_error(e)
        log.info("cancel_refused", order_id=order_id, reason=refusal)
        return None, refusal


async def _read_back_cancel(
    state: BaseServerState,
    order: OrderLog,
    refusal: str | None,
    log: structlog.stdlib.BoundLogger,
) -> CancelOutcome:
    """``order``'s outcome after a cancel, read back from the broker."""
    try:
        outcome = await record_broker_readback(state, order)
    except Exception as e:
        log.warning("cancel_fill_check_failed", order_id=order.order_id, error=error_text(e))
        outcome = CancelOutcome(order.status)
    return replace(outcome, refusal=refusal)


async def record_broker_readback(state: BaseServerState, order: OrderLog) -> CancelOutcome:
    """Read an order back from the broker, book any fill, and record its status."""
    broker_order = await state.get_broker_order(order.order_id)
    filled_qty, filled_avg = _extract_cancel_fills(broker_order, order)
    fee = ZERO
    if filled_qty > ZERO and filled_avg is not None:
        fee = _cancel_fill_fee(state, broker_order, filled_qty, filled_avg)
    status = broker_order.status.value
    pending = (
        await state.virtual_book.record_fill_and_status(
            order.order_id, filled_qty, filled_avg, status, fee=fee, broker=state_broker(state)
        )
    ).fill_pending
    if (
        filled_qty > ZERO
        and status in TERMINAL_ORDER_STATUSES
        and status not in FILLED_ORDER_STATUSES
    ):
        return CancelOutcome(status, filled_before_cancel=filled_qty, fill_pending=pending)
    return CancelOutcome(status, fill_pending=pending)


async def refresh_linked_orders(
    state: BaseServerState,
    order_id: str,
    log: structlog.stdlib.BoundLogger,
) -> list[LinkedOrderStatus]:
    """Re-read the other legs of ``order_id``'s bracket/OCO group from the broker.

    The broker cancels linked legs itself, but the mirror only learns that on
    the next reconcile pass — reading them back now lets a cancel response
    report the group's real state, with any fill booked before the leg goes
    terminal. A leg whose broker fetch fails keeps its mirrored status.
    """

    async def readback(leg: OrderLog) -> str:
        if leg.status in TERMINAL_ORDER_STATUSES:
            return leg.status
        try:
            return (await record_broker_readback(state, leg)).status
        except Exception as e:
            # Post-hoc on an already-successful cancel: keep the mirrored status.
            log.warning("linked_order_refresh_failed", order_id=leg.order_id, error=error_text(e))
            return leg.status

    linked = await state.tracker.get_linked_orders(order_id)
    statuses = await asyncio.gather(*(readback(leg) for leg in linked))
    return [
        LinkedOrderStatus(order_id=leg.order_id, status=status)
        for leg, status in zip(linked, statuses, strict=True)
    ]


_MAX_ORDER_ID_CANDIDATES = 5


async def require_session_order(state: BaseServerState, order_id: str) -> OrderLog:
    """This session's order with ID ``order_id``, or the one order it abbreviates.

    Raises when no order matches, or when the prefix matches several — listing
    them, so the caller can pick the full ID without another lookup.
    """
    _, session_id = require_session(state)
    matches = await state.tracker.match_session_orders(
        session_id, order_id, limit=_MAX_ORDER_ID_CANDIDATES + 1
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ToolError(
            f"Order not found: none of your orders has id {order_id}. Pass an ID as "
            "shown on get_orders rows; to find orders by symbol, use get_orders with "
            "the symbol filter."
        )
    now = datetime.now(UTC)
    lines = [
        f"{order_journal_line(o, now)} · id {o.order_id}"
        for o in matches[:_MAX_ORDER_ID_CANDIDATES]
    ]
    if len(matches) > _MAX_ORDER_ID_CANDIDATES:
        lines.append("- …and more (get_orders lists them all)")
    raise ToolError(
        f"Order ID {order_id} matches several of your orders — pass the full ID:\n"
        + "\n".join(lines)
    )


async def cancel_and_record_safe(
    state: BaseServerState,
    order: OrderLog,
    log: structlog.stdlib.BoundLogger,
) -> None:
    """Cancel an order, logging failures instead of raising."""
    try:
        await cancel_and_record(state, order, log)
    except Exception as e:
        log.warning("pre_close_cancel_failed", order_id=order.order_id, error=error_text(e))


def _order_call_error(state: BaseServerState, e: BaseException, error_msg: str) -> str:
    """What the agent is told when an order call raises *e*: ``error_msg`` with the
    broker's reason for a rejection (4xx); for no response or a server error (5xx),
    that the order may be live."""
    if not isinstance(e, BrokerAPIError):
        cause = f"sent no response ({error_text(e)})"
    elif e.status_code >= 500:
        # A 5xx says the server failed, not that it refused: the order may have been accepted.
        cause = f"returned a server error (HTTP {e.status_code})"
    else:
        return f"{error_msg}: {state.format_broker_error(e)}"
    # Orphan recovery adopts it on a full pass that covers the session: the background
    # one (every 5 min) covers only sessions with a position or a working order; any other
    # waits for a pre-cycle pass, which can fail.
    return (
        f"Order outcome unknown: the broker {cause}, so the order may be live. Don't place "
        "it again until get_orders can show whether it landed: within minutes if you hold a "
        "position or another open order, otherwise at the start of a later cycle, usually "
        "your next."
    )


async def execute_broker_call[T](
    state: BaseServerState,
    log: structlog.stdlib.BoundLogger,
    *,
    broker_fn: Callable[[], Awaitable[T]],
    error_msg: str,
) -> T:
    """Call the broker to place an order, raising ``ToolError`` if the call fails.

    A rejection's text comes from ``state.format_broker_error`` so each broker owns
    its own formatting.
    """
    try:
        return await broker_fn()
    except state.broker_errors as e:
        log.error("broker_call_failed", error=state.format_broker_error(e))
        raise ToolError(_order_call_error(state, e, error_msg)) from e


# The audit row a risk rejection adds beside the failed order call's own row.
RISK_REJECTION_AUDIT_TOOL = "place_order:risk_rejected"


def _alert_unrecorded(state: BaseServerState, order_id: str, what: str, error: str) -> None:
    """Page the operator about a broker-accepted order the book couldn't save."""
    strategy = state.strategy_name or "unknown"
    state.alert_manager.send_nowait(
        AlertEvent.ORDER_UNRECORDED,
        "Order accepted but not recorded",
        f"Strategy: {strategy}\nThe broker accepted {what} {order_id}, but saving failed: "
        f"{error}\nAn order reserves nothing until a full reconcile that covers its session "
        "adopts it, and a bracket's exit legs are never adopted: a fill on one shows as drift.",
        severity="critical",
        session_id=state.session_id,
        strategy=strategy,
        cooldown_scope=order_id,
    )


async def log_risk_rejection(
    state: BaseServerState,
    order_model: BaseModel,
    reason: str,
    *,
    circuit_breaker: bool = False,
    rejection_kind: RejectionKind | None = None,
) -> None:
    """Log a risk check rejection to the audit trail and alert on circuit breakers."""
    if state.cycle_id:
        args_payload: dict[str, Any] = {"order": order_model.model_dump(mode="json")}
        if rejection_kind is not None:
            args_payload["rejection_kind"] = rejection_kind
        await state.tracker.log_tool_call(
            cycle_id=state.cycle_id,
            tool_name=RISK_REJECTION_AUDIT_TOOL,
            args_json=json.dumps(args_payload, default=str),
            duration_ms=0,
            error=reason,
            role=state.role or AgentRole.AGENT,
            run_id=state.run_id or "",
            subagent_name=state.subagent_name,
            from_script=request_from_script(),
        )
    if circuit_breaker:
        # Inline fallback (not require_session) so the alert itself can't fail.
        strategy = state.strategy_name or "unknown"
        state.alert_manager.send_nowait(
            AlertEvent.CIRCUIT_BREAKER,
            "Circuit Breaker: Order Rejected",
            f"Strategy: {strategy}\n{reason}",
            severity="critical",
            session_id=state.session_id,
            strategy=strategy,
        )


async def raise_on_risk_failure(
    state: BaseServerState,
    log: structlog.stdlib.BoundLogger,
    risk_result: RiskCheckResult,
    request_obj: BaseModel,
    *,
    log_event: str = "order_rejected",
    **log_extras: Any,
) -> None:
    """Log, audit, and raise when a risk check failed. No-op when it passed.

    Split from the submit half so the paths that can't use it — a replace, which
    calls the broker's replace, and a contract order, which returns a different
    order type — still share the rejection handling.
    """
    if risk_result.passed:
        return
    log.info(
        log_event,
        reason=risk_result.reason,
        kind=risk_result.rejection_kind,
        **log_extras,
    )
    await log_risk_rejection(
        state,
        request_obj,
        risk_result.reason,
        circuit_breaker=risk_result.circuit_breaker,
        rejection_kind=risk_result.rejection_kind,
    )
    raise ToolError(f"Risk check failed: {risk_result.reason}")


async def _check_risk_and_submit(
    state: BaseServerState,
    log: structlog.stdlib.BoundLogger,
    *,
    risk_result: RiskCheckResult,
    request_obj: BaseModel,
    broker_fn: Callable[[], Awaitable[Order]],
    error_msg: str,
    rejected_log_extras: dict[str, Any],
) -> Order:
    """Gate on risk, submit on pass, raise ``ToolError`` on fail.

    Encapsulates the rejection log + audit + broker-submit dance shared by
    ``place_order_impl`` and ``place_spread_impl``. The caller still builds
    its own request and handles recording afterward — those paths differ.
    """
    await raise_on_risk_failure(state, log, risk_result, request_obj, **rejected_log_extras)
    return await execute_broker_call(state, log, broker_fn=broker_fn, error_msg=error_msg)


def _build_place_order_request(
    *,
    symbol: str,
    qty: float | None,
    side: str,
    notional: float | None = None,
    order_type: str,
    time_in_force: str,
    limit_price: float | None,
    stop_price: float | None,
    trail_percent: float | None,
    order_class: str,
    take_profit_limit_price: float | None,
    stop_loss_stop_price: float | None,
    stop_loss_limit_price: float | None,
    client_order_id: str,
    position_intent: PositionIntent | None = None,
    extended_hours: bool = False,
) -> OrderRequest:
    """Build an OrderRequest for ``place_order_impl``.

    Raises ``ToolError`` on invalid input — caller doesn't need to wrap.
    """
    take_profit: TakeProfit | None = None
    if take_profit_limit_price is not None:
        take_profit = TakeProfit(limit_price=to_decimal(take_profit_limit_price))
    stop_loss: StopLoss | None = None
    if stop_loss_stop_price is not None:
        stop_loss = StopLoss(
            stop_price=to_decimal(stop_loss_stop_price),
            limit_price=opt_decimal(stop_loss_limit_price),
        )

    try:
        return OrderRequest(
            symbol=symbol,
            qty=opt_decimal(qty),
            notional=opt_decimal(notional),
            side=OrderSide(side.lower()),
            order_type=OrderType(order_type.lower()),
            time_in_force=TimeInForce(time_in_force.lower()),
            limit_price=opt_decimal(limit_price),
            stop_price=opt_decimal(stop_price),
            trail_percent=opt_decimal(trail_percent),
            client_order_id=client_order_id,
            order_class=OrderClass(order_class.lower()),
            take_profit=take_profit,
            stop_loss=stop_loss,
            position_intent=position_intent,
            extended_hours=extended_hours,
        )
    except (ValueError, KeyError) as e:
        raise ToolError(f"Invalid order: {format_validation_error(e)}") from None


async def _quote_for_check(
    state: EquityServerState,
    order: OrderRequest,
    log: structlog.stdlib.BoundLogger,
    *,
    needed: bool,
) -> Decimal | None:
    """The side of the latest quote *order* crosses (the ask for a buy, the bid for a
    sell), when the price it is checked at needs one (``RiskManager.needs_quote``).
    A one-sided book (thin extended hours) gives the side it quotes.

    Returns ``None`` when no quote is needed, and (with a warning logged) on quote
    failure or an empty book — callers handle the no-price path via RiskManager's
    null-tolerance, and notional sizing fails closed instead of dividing by 0.
    """
    if not needed:
        return None
    symbol = order.symbol
    try:
        quote = await state.market_data.get_latest_quote(symbol)
    except Exception as e:
        log.warning(
            "price_estimate_failed",
            symbol=symbol,
            market=state.market.value,
            error=error_text(e),
        )
        return None
    crossed, other = (
        (quote.ask_price, quote.bid_price)
        if order.side is OrderSide.BUY
        else (quote.bid_price, quote.ask_price)
    )
    price = crossed if crossed > 0 else other
    if price <= 0:
        log.warning("price_estimate_empty_quote", symbol=symbol, market=state.market.value)
        return None
    return price


async def place_order_impl(
    ctx: Context | None,
    *,
    symbol: str,
    qty: float | None,
    side: str,
    notional: float | None = None,
    order_type: str = "market",
    time_in_force: str | None = None,
    limit_price: float | None = None,
    stop_price: float | None = None,
    trail_percent: float | None = None,
    order_class: str = "simple",
    take_profit_limit_price: float | None = None,
    stop_loss_stop_price: float | None = None,
    stop_loss_limit_price: float | None = None,
    position_intent: PositionIntent | None = None,
    extended_hours: bool = False,
    thesis: str | None = None,
    invalidation: str | None = None,
    log_component: str = "order",
    market: MarketType,
) -> Order:
    """Shared implementation of the stock, crypto and single-leg option order tools.

    Builds an OrderRequest, runs risk checks, submits to broker via
    execute_broker_call, and records in the virtual book.
    """
    symbol = order_symbol(symbol, market)
    check_writable(ctx)
    state: EquityServerState = get_state(ctx, market=market)
    strategy, session_id = require_session(state)
    vbook = state.virtual_book
    log = logger.bind(component=log_component, symbol=symbol, strategy=strategy)

    client_order_id = vbook.generate_client_order_id(session_id)

    # Resolve time_in_force: explicit param > state default
    tif = time_in_force if time_in_force is not None else state.default_time_in_force.value

    try:
        order_req = _build_place_order_request(
            symbol=symbol,
            qty=qty,
            side=side,
            notional=notional,
            order_type=order_type,
            time_in_force=tif,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_percent=trail_percent,
            order_class=order_class,
            take_profit_limit_price=take_profit_limit_price,
            stop_loss_stop_price=stop_loss_stop_price,
            stop_loss_limit_price=stop_loss_limit_price,
            client_order_id=client_order_id,
            position_intent=position_intent,
            extended_hours=extended_hours,
        )
    except ToolError as e:
        log.warning("order_invalid", error=error_text(e), side=side, qty=qty, notional=notional)
        raise

    async with order_locks(state, session_id, order_req.side):
        rctx = await collect_risk_context(
            vbook,
            state.tracker,
            state.risk,
            session_id,
            order_req.symbol,
            order_req.side == OrderSide.SELL,
        )

        # RiskManager applies the per-position-unit multiplier internally — don't pre-multiply.
        quote = await _quote_for_check(
            state,
            order_req,
            log,
            needed=state.risk.needs_quote(order_req, rctx.virtual_positions, rctx.pending_sell_qty),
        )
        price = state.risk.check_price(order_req, quote)
        pctx = await collect_portfolio_risk_context(
            state, order_req.symbol, price, order_req.side == OrderSide.SELL
        )

        # Notional sizing resolves to a synthetic qty for risk and vbook math;
        # the broker still receives the exact dollar amount. Risk sees the
        # notional exactly (qty * price == notional by construction) and fails
        # closed without a live price. The order row persists the synthetic qty
        # until the fill sizes it, so pending accounting has a real quantity; the
        # broker's reported status stays authoritative when actual fills deviate.
        if order_req.notional is not None:
            if price is None:
                raise ToolError(
                    "Notional sizing needs a live price for risk evaluation and "
                    "none is available — retry shortly or size by qty."
                )
            synthetic_qty = (order_req.notional / price).quantize(_NOTIONAL_QTY_QUANT)
            risk_req = order_req.model_copy(update={"qty": synthetic_qty, "notional": None})
            eff_qty = synthetic_qty
        else:
            if order_req.qty is None:  # unreachable — exactly-one-of validator
                raise RuntimeError("order has neither qty nor notional")
            risk_req = order_req
            eff_qty = order_req.qty

        # Risk check — always mandatory. For bracket/OTO/OCO, the parent is checked;
        # legs are exits that reduce position so no leg-level risk check.
        risk_result = state.risk.check_order(
            risk_req,
            virtual_positions=rctx.virtual_positions,
            quote=quote,
            pending_sell_qty=rctx.pending_sell_qty,
            pending_buy_qty=rctx.pending_buy_qty,
            pending_buy_notional=rctx.pending_buy_notional,
            pending_spread_notional=rctx.pending_spread_notional,
            pending_sell_notional=rctx.pending_sell_notional,
            pending_sells=rctx.pending_sells,
            realized_pnl=rctx.realized_pnl,
            current_drawdown=rctx.current_drawdown,
            account_drawdown=pctx.account_drawdown,
            account_symbol_notional=pctx.account_symbol_notional,
            account_symbol_cap=pctx.account_symbol_cap,
            account_exposure=pctx.account_exposure,
        )
        error_msg = "Order submission failed"
        held = next((p.qty for p in rctx.virtual_positions if p.symbol == order_req.symbol), ZERO)
        closing = held if order_req.side is OrderSide.SELL else -held
        if ZERO < closing < eff_qty:
            # The broker refuses an order through zero, in words that don't say so.
            error_msg += (
                " (close the position first, then open the other side with a second order: "
                "one order can't take a position through zero)"
            )
        order = await _check_risk_and_submit(
            state,
            log,
            risk_result=risk_result,
            request_obj=risk_req,
            broker_fn=functools.partial(state.broker.submit_order, order_req),
            error_msg=error_msg,
            rejected_log_extras={"qty": str(eff_qty), "side": side},
        )

        # OrderLog stores prices per-position-unit (premium notional for options).
        # stop_price prefers the response: a trailing stop's request has none,
        # but the broker reports the live trigger it derived.
        log_limit_price = position_unit_price(order_req.symbol, order_req.limit_price)
        log_stop_price = position_unit_price(
            order_req.symbol,
            order.stop_price if order.stop_price is not None else order_req.stop_price,
        )
        await _record_broker_order(
            state,
            log,
            order,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy=strategy,
            symbol=order_req.symbol,
            side=order_req.side,
            qty=eff_qty,
            order_type=order_req.order_type,
            order_class=order_req.order_class,
            limit_price=log_limit_price,
            stop_price=log_stop_price,
            trail_percent=order_req.trail_percent,
            thesis=thesis,
            invalidation=invalidation,
            risk_price=position_unit_price(order_req.symbol, price),
        )

        # Record bracket legs in virtual book so reconciliation handles their fills
        if order.legs:
            try:
                await vbook.record_leg_orders(
                    parent_order_id=order.id,
                    legs=order.legs,
                    session_id=session_id,
                    strategy_name=strategy,
                    symbol=order_req.symbol,
                    cycle_id=state.cycle_id,
                )
            except Exception as e:
                log.critical(
                    "vbook_leg_record_failed",
                    order_id=order.id,
                    leg_count=len(order.legs),
                    error=error_text(e),
                )
                _alert_unrecorded(state, order.id, "the exit legs of order", error_text(e))

    if not state.cycle_id:
        log.warning("order_not_tracked", order_id=order.id, reason="no cycle_id")

    log.info(
        "order_placed",
        order_id=order.id,
        client_order_id=client_order_id,
        side=order_req.side.value,
        qty=str(eff_qty),
        order_type=order_req.order_type.value,
        order_class=order_req.order_class.value,
        status=order.status.value,
        legs=len(order.legs) if order.legs else 0,
    )
    return order


async def _record_broker_order(
    state: EquityServerState,
    log: structlog.stdlib.BoundLogger,
    order: Order,
    *,
    client_order_id: str,
    session_id: str,
    strategy: str,
    symbol: str,
    side: OrderSide,
    qty: Decimal,
    order_type: OrderType,
    risk_price: Decimal | None,
    order_class: OrderClass = OrderClass.SIMPLE,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    trail_percent: Decimal | None = None,
    spread_group_id: str | None = None,
    thesis: str | None = None,
    invalidation: str | None = None,
) -> None:
    """Record a broker-accepted ``order``, and any fill it came back with at the
    broker's estimated fee, in the virtual book (see ``record_vbook_order_and_fill``)."""
    await record_vbook_order_and_fill(
        state,
        log,
        order_id=order.id,
        client_order_id=client_order_id,
        session_id=session_id,
        strategy_name=strategy,
        symbol=symbol,
        side=side,
        qty=qty,
        filled_qty=order.filled_qty,
        filled_avg_price=order.filled_avg_price,
        fee=state.broker.estimate_fee(
            filled_qty=order.filled_qty,
            filled_avg_price=order.filled_avg_price,
            side=side,
            market=state.market,
        ),
        order_type=order_type.value,
        limit_price=limit_price,
        stop_price=stop_price,
        trail_percent=trail_percent,
        time_in_force=order.time_in_force.value,
        expires_at=order.expires_at,
        extended_hours=order.extended_hours,
        order_class=order_class.value,
        status=order.status.value,
        spread_group_id=spread_group_id,
        thesis=thesis,
        invalidation=invalidation,
        risk_price=risk_price,
    )


async def place_spread_impl(
    ctx: Context | None,
    *,
    legs: list[MultilegLeg],
    qty: int,
    limit_price: float,
    thesis: str | None = None,
    invalidation: str | None = None,
    log_component: str = "option_spread",
) -> Order:
    """Submit a multi-leg options order; persists only the legs, linked via spread_group_id."""
    check_writable(ctx)
    state: OptionsServerState = get_state(ctx, market=MarketType.OPTIONS)
    strategy, session_id = require_session(state)
    vbook = state.virtual_book
    log = logger.bind(component=log_component, strategy=strategy)

    client_order_id = vbook.generate_client_order_id(session_id)

    try:
        order_req = MultilegOrderRequest(
            legs=legs,
            qty=qty,
            limit_price=to_decimal(limit_price),
            client_order_id=client_order_id,
        )
    except ValueError as e:
        clean = format_validation_error(e)
        log.warning("spread_invalid", error=clean)
        raise ToolError(f"Invalid spread request: {clean}") from e

    underlying = order_req.underlying
    log = log.bind(underlying=underlying)

    # Lock spans risk-check → submit → record so concurrent placements can't bypass cumulative caps.
    async with order_locks(state, session_id, OrderSide.BUY):
        rctx = await collect_risk_context(
            vbook,
            state.tracker,
            state.risk,
            session_id,
            underlying,
            is_sell=False,
        )

        risk_result = state.risk.check_multileg_order(
            order_req,
            virtual_positions=rctx.virtual_positions,
            pending_buy_notional=rctx.pending_buy_notional,
            pending_spread_notional=rctx.pending_spread_notional,
            pending_sell_notional=rctx.pending_sell_notional,
            realized_pnl=rctx.realized_pnl,
            current_drawdown=rctx.current_drawdown,
            account_drawdown=await account_drawdown_value(state),
            account_exposure=await account_exposure_value(state),
        )
        order = await _check_risk_and_submit(
            state,
            log,
            risk_result=risk_result,
            request_obj=order_req,
            broker_fn=functools.partial(state.broker.submit_multileg_order, order_req),
            error_msg="Spread submission failed",
            rejected_log_extras={
                "qty": order_req.qty,
                "limit_price": str(order_req.limit_price),
            },
        )

        if not order.legs:
            # Broker accepted the spread but returned no legs — fail-soft so the
            # agent isn't tempted to retry and double-position. Reconcile recovers.
            log.critical(
                "spread_submitted_without_legs",
                order_id=order.id,
                status=order.status.value,
            )
            _alert_unrecorded(state, order.id, "spread order", "the broker returned no legs")
            return order

        # Legs always have symbol, side and qty (an mleg parent lacks the first two,
        # a notional order the qty).
        checked_legs: list[tuple[Order, str, OrderSide, Decimal]] = []
        for leg in order.legs:
            if leg.symbol is None or leg.side is None or leg.qty is None:
                raise RuntimeError("Spread leg missing symbol/side/qty")
            checked_legs.append((leg, leg.symbol, leg.side, leg.qty))
        risk_prices = spread_leg_risk_prices(
            [(qty, side) for _, _, side, qty in checked_legs], compute_spread_max_loss(order_req)
        )
        await asyncio.gather(
            *[
                _record_broker_order(
                    state,
                    log,
                    leg,
                    client_order_id=leg.client_order_id or "",
                    session_id=session_id,
                    strategy=strategy,
                    symbol=symbol,
                    side=side,
                    qty=qty,
                    order_type=leg.order_type,
                    order_class=OrderClass.MLEG,
                    spread_group_id=order.id,
                    thesis=thesis,
                    invalidation=invalidation,
                    risk_price=risk_price,
                )
                for (leg, symbol, side, qty), risk_price in zip(
                    checked_legs, risk_prices, strict=True
                )
            ]
        )

    if not state.cycle_id:
        log.warning("order_not_tracked", order_id=order.id, reason="no cycle_id")

    log.info(
        "spread_placed",
        order_id=order.id,
        client_order_id=client_order_id,
        qty=order_req.qty,
        limit_price=str(order_req.limit_price),
        legs=len(order.legs),
        status=order.status.value,
    )
    return order


def _replacement_reservation(
    original: OrderLog, eff_qty: Decimal, price: Decimal | None
) -> ReservationChange:
    """The account reservation of ``original`` and of its replacement, which
    reserves at its per-share check *price*; a sell reserves nothing.

    The original prices as the pending-buy reservation does (``reserve_price``).
    Its filled part is already held, so it reserves only its unfilled remainder,
    and the replacement works the rest of ``eff_qty``.
    """
    if original.side == OrderSide.SELL:
        return ReservationChange(before=ZERO, after=ZERO)
    symbol = original.symbol
    held_back = reserve_price(original.limit_price, original.stop_price, original.risk_price)
    before = reserved_notional(symbol, original.unfilled_qty, held_back)
    new_price = position_unit_price(symbol, price)
    if new_price is None:
        return ReservationChange(before=before, after=None)
    working = max(eff_qty - original.filled_qty, ZERO)
    return ReservationChange(before=before, after=reserved_notional(symbol, working, new_price))


async def replace_order_impl(
    ctx: Context | None,
    *,
    order_id: str,
    qty: float | None = None,
    limit_price: float | None = None,
    stop_price: float | None = None,
    trail_percent: float | None = None,
    time_in_force: str | None = None,
    log_component: str = "replace_order",
    market: MarketType,
) -> Order:
    """Replace an existing open order with new parameters.

    Verifies session ownership, runs risk checks on the effective
    post-replacement values, calls the broker, and updates the virtual book.
    """
    check_writable(ctx)
    state: EquityServerState = get_state(ctx, market=market)
    strategy, session_id = require_session(state)
    vbook = state.virtual_book
    original = await require_session_order(state, order_id)
    order_id = original.order_id
    if original.status in TERMINAL_ORDER_STATUSES:
        raise ToolError(
            f"Order {order_id} is already {original.status}, so there is nothing to "
            "replace — get_orders lists your open orders."
        )
    # A leg re-priced alone would leave the package and reserve its own premium
    # in place of the spread's max loss.
    if original.order_class == OrderClass.MLEG.value:
        raise ToolError(
            f"Order {order_id} is one leg of a spread order, which can't be re-priced: "
            "cancel_order on it cancels the whole spread, then place the spread again at "
            "the new price."
        )
    log = logger.bind(component=log_component, order_id=order_id, strategy=strategy)

    # The stored symbol: a tool can't amend another market's order.
    canonical_symbol(original.symbol, state.market)

    # OrderLog stores per-position-unit; invert via share_price() so the risk
    # check sees per-share input.
    eff_symbol = original.symbol
    eff_side = original.side
    eff_qty = to_decimal(qty) if qty is not None else original.qty
    eff_limit = (
        to_decimal(limit_price)
        if limit_price is not None
        else share_price(eff_symbol, original.limit_price)
    )
    eff_stop = (
        to_decimal(stop_price)
        if stop_price is not None
        else share_price(eff_symbol, original.stop_price)
    )
    eff_trail = to_decimal(trail_percent) if trail_percent is not None else original.trail_percent

    eff_order_type = original.order_type or "limit"
    # A replace's qty is the order's total and its fills are held, so the check is of
    # what is left to fill. A total at or under the fills is the broker's to refuse.
    left_to_fill = eff_qty - original.filled_qty
    try:
        risk_req = OrderRequest(
            symbol=eff_symbol,
            qty=left_to_fill if left_to_fill > ZERO else eff_qty,
            side=eff_side,
            order_type=OrderType(eff_order_type),
            time_in_force=TimeInForce(
                time_in_force.lower() if time_in_force else state.default_time_in_force.value
            ),
            limit_price=eff_limit,
            stop_price=eff_stop,
            trail_percent=eff_trail,
        )
    except (ValueError, KeyError) as e:
        raise ToolError(f"Invalid replacement parameters: {format_validation_error(e)}") from None

    async with order_locks(state, session_id, eff_side):
        rctx = await collect_risk_context(
            vbook,
            state.tracker,
            state.risk,
            session_id,
            eff_symbol,
            eff_side == OrderSide.SELL,
            replacing=original,
        )

        # Leave the order being replaced out of the pending qty.
        pending_sell_qty = rctx.pending_sell_qty
        pending_buy_qty = rctx.pending_buy_qty
        orig_unfilled = original.unfilled_qty
        if eff_side == OrderSide.SELL:
            pending_sell_qty = max(ZERO, pending_sell_qty - orig_unfilled)
        else:
            pending_buy_qty = max(ZERO, pending_buy_qty - orig_unfilled)

        # RiskManager applies the per-position-unit multiplier internally.
        quote = await _quote_for_check(
            state,
            risk_req,
            log,
            needed=state.risk.needs_quote(
                risk_req, rctx.virtual_positions, pending_sell_qty, rctx.parent_reserved_qty
            ),
        )
        price = state.risk.check_price(risk_req, quote)

        pctx = await collect_portfolio_risk_context(
            state, eff_symbol, price, eff_side == OrderSide.SELL
        )

        risk_result = state.risk.check_order(
            risk_req,
            virtual_positions=rctx.virtual_positions,
            quote=quote,
            pending_sell_qty=pending_sell_qty,
            pending_buy_qty=pending_buy_qty,
            pending_buy_notional=rctx.pending_buy_notional,
            pending_spread_notional=rctx.pending_spread_notional,
            pending_sell_notional=rctx.pending_sell_notional,
            pending_sells=rctx.pending_sells,
            parent_reserved_qty=rctx.parent_reserved_qty,
            realized_pnl=rctx.realized_pnl,
            current_drawdown=rctx.current_drawdown,
            account_drawdown=pctx.account_drawdown,
            account_symbol_notional=pctx.account_symbol_notional,
            account_symbol_cap=pctx.account_symbol_cap,
            account_exposure=pctx.account_exposure,
            replacing=_replacement_reservation(original, eff_qty, price),
        )
        await raise_on_risk_failure(state, log, risk_result, risk_req, log_event="replace_rejected")

        # Session-prefixed, so orphan recovery finds the replacement if recording it fails.
        new_client_order_id = vbook.generate_client_order_id(session_id)

        try:
            new_order = await state.broker.replace_order(
                order_id,
                qty=opt_decimal(qty),
                limit_price=opt_decimal(limit_price),
                stop_price=opt_decimal(stop_price),
                trail_percent=opt_decimal(trail_percent),
                time_in_force=(
                    TimeInForce(time_in_force.lower()) if time_in_force is not None else None
                ),
                client_order_id=new_client_order_id,
            )
        except state.broker_errors as e:
            log.warning("replace_failed", error=state.format_broker_error(e))
            raise ToolError(_order_call_error(state, e, "Order replacement failed")) from None

        # The row takes the broker's answer, not the request: the terms and fills
        # it reports are the ones it works. OrderLog stores prices
        # per-position-unit (premium notional for options).
        new_log_limit = position_unit_price(eff_symbol, new_order.limit_price)
        new_log_stop = position_unit_price(eff_symbol, new_order.stop_price)
        try:
            await vbook.record_replacement(
                original,
                new_order.id,
                new_client_order_id,
                qty=new_order.qty if new_order.qty is not None else eff_qty,
                order_type=new_order.order_type.value,
                limit_price=new_log_limit,
                stop_price=new_log_stop,
                trail_percent=new_order.trail_percent,
                time_in_force=new_order.time_in_force.value,
                expires_at=new_order.expires_at,
                extended_hours=new_order.extended_hours,
                cycle_id=state.cycle_id,
                risk_price=position_unit_price(eff_symbol, price),
                filled_qty=new_order.filled_qty,
                filled_avg_price=position_unit_price(eff_symbol, new_order.filled_avg_price),
                total_fees=state.broker.estimate_fee(
                    filled_qty=new_order.filled_qty,
                    filled_avg_price=new_order.filled_avg_price,
                    side=eff_side,
                    market=state.market,
                ),
            )
        except Exception as e:
            log.critical(
                "vbook_replacement_record_failed",
                old_order_id=order_id,
                new_order_id=new_order.id,
                error=error_text(e),
            )
            _alert_unrecorded(state, new_order.id, "replacement order", error_text(e))

    log.info(
        "order_replaced",
        old_order_id=order_id,
        new_order_id=new_order.id,
        new_status=new_order.status.value,
    )
    return new_order


# ── Shared position / market-data impl functions ─────────────────────────────
# Used by equity and crypto wrapper functions in their respective server modules.


async def get_position_impl(
    ctx: Context,
    *,
    symbol: str,
    market: MarketType,
) -> Position:
    """Get details of a strategy's position in a specific symbol."""
    symbol = canonical_symbol(symbol, market)
    state: EquityServerState = get_state(ctx, market=market)
    _, session_id = require_session(state)
    position = await state.virtual_book.get_position(session_id, symbol)
    if position is None:
        # Flat is an expected outcome, not a failure (see BenignToolError).
        raise BenignToolError(no_position_error(symbol))
    enriched = await state.enrich_positions([position])
    return enriched[0]


async def close_position_impl(
    ctx: Context,
    *,
    symbol: str,
    market: MarketType,
) -> ClosePositionResult:
    """Close an entire position in a symbol."""
    sym = canonical_symbol(symbol, market)
    check_writable(ctx)
    state: EquityServerState = get_state(ctx, market=market)
    strategy, session_id = require_session(state)
    vbook = state.virtual_book
    log = logger.bind(component="close_position", symbol=sym, strategy=strategy)

    # Serialize cancel → re-read → submit → record. Without this, two closes on
    # the same symbol each read the pre-close qty and each sell all of it,
    # flipping the book short. Session lock only: the account lock guards
    # risk-adding orders, and a close reduces risk. That is also why there is no
    # check_order here — a drawdown breaker or concentration cap must never block
    # an exit (check_close runs no limit).
    async with vbook.session_order_lock(session_id):
        # Look up the session's position
        vpos = await vbook.get_position(session_id, sym)
        if vpos is None:
            raise ToolError(no_position_error(sym))

        # Only the sale of a long option reads more: what it is held with.
        positions: list[Position] = []
        pending_sells: dict[str, Decimal] = {}
        if vpos.qty > 0 and is_options_symbol(sym):
            positions, pending_sells = await asyncio.gather(
                vbook.get_positions(session_id),
                leg_sale_pending_sells(vbook, session_id),
            )
            pending_sells.pop(sym, None)  # the close cancels this symbol's own sells
        # Before the pre-close cancels, so a rejection doesn't strip the
        # position's protective orders.
        await raise_on_risk_failure(
            state,
            log,
            state.risk.check_close(sym, abs(vpos.qty), vpos.qty > 0, positions, pending_sells),
            OrderRequest(
                symbol=sym,
                qty=abs(vpos.qty),
                side=OrderSide.SELL if vpos.qty > 0 else OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=state.default_time_in_force,
            ),
            log_event="close_rejected",
        )

        # Cancel open orders before closing to prevent overselling.
        try:
            open_orders = await vbook.get_open_symbol_orders(session_id, sym)
        except Exception as e:
            log.warning("pre_close_cancel_lookup_failed", symbol=sym, error=error_text(e))
            raise ToolError(
                f"Close not submitted: your open {sym} orders couldn't be read to cancel "
                "them first. Retry the close."
            ) from e
        cancellable, skipped_mleg = split_mleg_legs(open_orders)

        if skipped_mleg:
            log.warning(
                "pre_close_skipped_mleg_legs",
                count=len(skipped_mleg),
                symbol=sym,
                order_ids=[o.order_id for o in skipped_mleg],
            )
        if cancellable:
            await asyncio.gather(*[cancel_and_record_safe(state, o, log) for o in cancellable])

        # Read after the cancels, which may have booked fills, and together: a fill
        # booked between two reads would shrink the order and not the position.
        vpos, still_open = await asyncio.gather(
            vbook.get_position(session_id, sym), vbook.get_open_symbol_orders(session_id, sym)
        )
        stuck, _ = split_mleg_legs(still_open)
        if cancellable:
            stuck_ids = {o.order_id for o in stuck}
            log.info(
                "pre_close_orders_canceled",
                count=sum(1 for o in cancellable if o.order_id not in stuck_ids),
                symbol=sym,
            )
            if stuck:
                log.warning(
                    "pre_close_cancels_not_final",
                    symbol=sym,
                    order_ids=[o.order_id for o in stuck],
                )
        if vpos is None:
            raise ToolError(
                f"Position in {sym} was fully closed by cancelled order fills — no close needed"
            )

        close_side = OrderSide.SELL if vpos.qty > 0 else OrderSide.BUY
        held = abs(vpos.qty)
        # An exit leg of an entry that is still working has nothing to sell yet.
        open_ids = {o.order_id for o in still_open}
        covering: list[OrderLog] = []
        stuck_cancels: list[str] = []
        for o in stuck:
            if o.side == close_side and o.parent_order_id not in open_ids:
                covering.append(o)
            else:
                stuck_cancels.append(o.order_id)
        covering_ids = ", ".join(o.order_id for o in covering)
        does = "sell" if close_side == OrderSide.SELL else "buy back"
        close_qty = held - working_qty(
            (o.parent_order_id, o.order_id, o.unfilled_qty) for o in covering
        )
        if close_qty <= ZERO:
            raise ToolError(
                f"Close not submitted: order(s) {covering_ids} could not be canceled and "
                f"already {does} all {held} {sym}. Retry the close in a few seconds."
            )
        client_order_id = vbook.generate_client_order_id(session_id)
        order_req = OrderRequest(
            symbol=sym,
            qty=close_qty,
            side=close_side,
            order_type=OrderType.MARKET,
            time_in_force=state.default_time_in_force,
            client_order_id=client_order_id,
            position_intent=options_close_intent(sym, close_side),
        )

        order = await execute_broker_call(
            state,
            log,
            broker_fn=functools.partial(state.broker.submit_order, order_req),
            error_msg="Failed to close position",
        )

        await _record_broker_order(
            state,
            log,
            order,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy=strategy,
            symbol=sym,
            side=close_side,
            qty=close_qty,
            order_type=OrderType.MARKET,
            risk_price=None,
        )

    warning_parts: list[str] = []
    ok = {
        OrderStatus.FILLED,
        OrderStatus.NEW,
        OrderStatus.ACCEPTED,
        OrderStatus.ACCEPTED_FOR_BIDDING,
        OrderStatus.PENDING_NEW,
    }
    if order.status not in ok:
        warning_parts.append(
            f"Position may not be fully closed — order status is '{order.status.value}'. "
            f"Filled {order.filled_qty}/{order.qty}. Check back next cycle."
        )
    if covering:
        warning_parts.append(
            f"Close sent for {close_qty} of {held} {sym}: order(s) {covering_ids} could not "
            f"be canceled and already {does} the rest. Retry the close in a few seconds."
        )
    if stuck_cancels:
        warning_parts.append(
            f"Pre-close cancel is not final for order(s) {', '.join(stuck_cancels)} — "
            "they may still be live at the broker and could fill. Check them next cycle."
        )
    return ClosePositionResult(order=order, warning=" ".join(warning_parts) or None)


async def build_account_from_vbook(
    vbook: VirtualBook,
    strategy: str,
    session_id: str,
    positions: list[Position],
    capital_allocation: Decimal | None,
    max_exposure: Decimal | None = None,
) -> StrategyAccount:
    """Build a StrategyAccount from open positions + total realized P&L."""
    realized = await vbook.get_total_realized_pnl(session_id)
    return build_strategy_account(
        strategy, positions, realized, capital_allocation, max_exposure=max_exposure
    )


# ── Virtual Book Retry Helpers ────────────────────────────────────────


async def _with_single_retry(
    fn: Callable[[], Awaitable[None]],
    log: structlog.stdlib.BoundLogger,
    event_first: str,
    event_retry: str,
    **log_ctx: Any,
) -> None:
    """Try an async operation twice, logging on first failure, raising on second."""
    for attempt in range(2):
        try:
            await fn()
            return
        except Exception as e:
            if attempt == 0:
                log.error(event_first, error=error_text(e), **log_ctx)
            else:
                log.error(
                    event_retry,
                    error=error_text(e),
                    order_id=log_ctx["order_id"],
                )
                raise


async def record_vbook_order_and_fill(
    state: BaseServerState,
    log: structlog.stdlib.BoundLogger,
    *,
    order_id: str,
    client_order_id: str,
    session_id: str,
    strategy_name: str,
    symbol: str,
    side: OrderSide,
    qty: Decimal,
    filled_qty: Decimal,
    filled_avg_price: Decimal | None,
    fee: Decimal = ZERO,
    order_type: str | None = None,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    trail_percent: Decimal | None = None,
    time_in_force: str | None = None,
    expires_at: datetime | None = None,
    extended_hours: bool | None = None,
    order_class: str = "simple",
    status: str = "submitted",
    spread_group_id: str | None = None,
    thesis: str | None = None,
    invalidation: str | None = None,
    risk_price: Decimal | None,
) -> None:
    """Record order and optional immediate fill in virtual book.

    ``risk_price`` is the price a risk-checked order was checked at
    (``RiskManager.check_price``), from ``spread_leg_risk_prices`` for a
    spread's leg, and None for one placed without a check. The broker order
    already succeeded — if virtual book recording fails, log and alert but
    still return so the agent doesn't re-submit. Reconciliation will recover
    orphaned orders next cycle.
    """
    vbook = state.virtual_book
    has_fill = filled_qty > 0
    try:
        await _with_single_retry(
            lambda: vbook.record_order(
                order_id=order_id,
                client_order_id=client_order_id,
                session_id=session_id,
                strategy_name=strategy_name,
                symbol=symbol,
                side=side,
                qty=qty,
                order_type=order_type,
                limit_price=limit_price,
                stop_price=stop_price,
                trail_percent=trail_percent,
                time_in_force=time_in_force,
                expires_at=expires_at,
                extended_hours=extended_hours,
                cycle_id=state.cycle_id,
                order_class=order_class,
                # Working until its fill is booked, so reconcile retries a failed fill write.
                status="submitted" if has_fill else status,
                spread_group_id=spread_group_id,
                thesis=thesis,
                invalidation=invalidation,
                risk_price=risk_price,
            ),
            log,
            "vbook_order_record_failed",
            "vbook_order_record_retry_failed",
            order_id=order_id,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy=strategy_name,
            symbol=symbol,
            side=side.value,
            qty=str(qty),
        )
    except Exception as e:
        log.critical(
            "vbook_record_failed_after_broker_submit",
            order_id=order_id,
            error=error_text(e),
        )
        _alert_unrecorded(state, order_id, "order", error_text(e))
        return

    if not has_fill:
        return
    try:
        await vbook.record_fill_and_status(
            order_id, filled_qty, filled_avg_price, status, fee=fee, broker=state_broker(state)
        )
    except Exception as e:
        # Not lost: the order stays working, so the next reconcile pass settles it.
        log.error(
            "vbook_fill_or_status_failed_after_broker_submit",
            order_id=order_id,
            error=error_text(e),
        )
