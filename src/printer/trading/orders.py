"""Order arithmetic: the price an order is checked at, unit costs of stored prices, and
capital committed to working buys."""

from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal
from typing import NamedTuple

from printer.support.utils import ONE, ZERO
from printer.trading.models import OrderRequest, OrderSide, OrderType
from printer.trading.prediction import ContractSide, is_prediction_vbook_symbol, parse_vbook_symbol


def contract_unit_price(symbol: str, stored_price: Decimal) -> Decimal:
    """Per-unit cost of an order's stored price. A NO contract's price is stored as
    its YES equivalent, so its cost is the complement."""
    if is_prediction_vbook_symbol(symbol) and parse_vbook_symbol(symbol)[1] == ContractSide.NO:
        return ONE - stored_price
    return stored_price


def exclusivity_key(parent_order_id: str | None, order_id: str) -> str:
    """Group id for mutually exclusive legs — the parent's id, else the row's own.

    An OCO's parent row is itself an exit on the same side, so keying unparented
    rows by their own id collapses the pair instead of double-counting it.
    """
    return parent_order_id if parent_order_id is not None else order_id


def working_qty(orders: Iterable[tuple[str | None, str, Decimal]]) -> Decimal:
    """The unfilled amount (qty, or its notional) of working orders, each given as
    (parent_order_id, order_id, amount): a bracket or OCO group counts once, at its
    largest."""
    groups: dict[str, Decimal] = {}
    for parent_order_id, order_id, amount in orders:
        key = exclusivity_key(parent_order_id, order_id)
        if amount > groups.get(key, ZERO):
            groups[key] = amount
    return sum(groups.values(), ZERO)


def reserve_price(
    limit_price: Decimal | None, stop_price: Decimal | None, risk_price: Decimal | None
) -> Decimal | None:
    """The stored price a working buy reserves at: the price its risk check valued
    it at (a spread's buy leg: the spread's max loss per contract of it), else, for
    a row with no check of its own, its limit, else its stop; None when it has
    none of them."""
    return risk_price or limit_price or stop_price


def check_price(order: OrderRequest, quote: Decimal | None, *, may_short: bool) -> Decimal | None:
    """Per-share price *order* is risk-checked and reserves at: the most it can fill
    at, slippage aside. *quote* is the side of the market's quote the order
    crosses (the ask for a buy, the bid for a sell); None when that is needed
    and there is none.

    A buy fills at most at its limit. Without one it fills at the market once
    triggered, at the quote or at its stop if that is higher; a trailing stop
    triggers at most its trail above the quote. A sell's limit is the least it
    fills at, so a sell that can open a short (*may_short*) takes the higher of
    its limit and the quote; any other sell, its limit, else the quote.
    """
    limit = order.limit_price
    if order.side is OrderSide.BUY:
        if limit is not None:
            return limit
        if quote is None:
            return None
        if order.order_type is OrderType.TRAILING_STOP and order.trail_percent is not None:
            return quote * (1 + order.trail_percent / 100)
        return max(quote, order.stop_price or ZERO)
    if not may_short:
        return limit if limit is not None else quote
    if quote is None:
        return None
    return max(quote, limit or ZERO)


def reserved_notional(symbol: str, remaining: Decimal, stored_price: Decimal | None) -> Decimal:
    """Capital a working buy's unfilled ``remaining`` commits at its ``reserve_price``.
    An unpriced buy commits nothing."""
    if remaining <= ZERO or not stored_price:
        return ZERO
    return remaining * contract_unit_price(symbol, stored_price)


class PendingSells(NamedTuple):
    """One symbol's working sells that are no other order's exit leg."""

    qty: Decimal  # unfilled
    notional: Decimal  # that qty at each order's reserve_price


class WorkingBuy(NamedTuple):
    """The unfilled remainder of a working buy order."""

    order_id: str
    parent_order_id: str | None
    symbol: str
    remaining: Decimal
    stored_price: Decimal | None  # reserve_price() of the order


def committed_buy_notional(buys: Iterable[WorkingBuy]) -> dict[str, Decimal]:
    """Capital committed to working buys, by symbol.

    Mutually exclusive bracket/OCO legs count once, at their largest. Unpriced
    orders commit nothing. Symbols with nothing committed are omitted.
    """
    by_symbol: dict[str, list[tuple[str | None, str, Decimal]]] = defaultdict(list)
    for b in buys:
        notional = reserved_notional(b.symbol, b.remaining, b.stored_price)
        by_symbol[b.symbol].append((b.parent_order_id, b.order_id, notional))
    return {s: total for s, rows in by_symbol.items() if (total := working_qty(rows)) > ZERO}


def spread_leg_risk_prices(
    legs: list[tuple[Decimal, OrderSide]], max_loss: Decimal
) -> list[Decimal | None]:
    """The ``risk_price`` of each recorded leg, given as (qty, side), of a spread
    checked at ``max_loss``.

    The first buy leg carries the max loss per contract of it, so its unfilled
    part reserves the unfilled share of the spread's max loss (the legs fill
    together); every other leg reserves nothing. A bounded spread always has a
    buy leg. The book records leg fills one at a time: between the reserving
    leg's fill being booked and the others', the spread counts at its booked
    legs' value only.
    """
    prices: list[Decimal | None] = [None] * len(legs)
    first_buy = next(
        (i for i, (qty, side) in enumerate(legs) if side == OrderSide.BUY and qty > ZERO), None
    )
    if first_buy is not None:
        prices[first_buy] = max_loss / legs[first_buy][0]
    return prices
