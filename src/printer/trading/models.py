"""Domain models for trading, market data, and portfolio tracking."""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, BeforeValidator, Field, computed_field, model_validator

from printer.support.types import OptionType
from printer.support.utils import (
    ZERO,
    Dec,
    is_crypto_symbol,
    is_options_symbol,
    parse_occ,
    percent,
    pluralize,
    underlying_symbol,
)
from printer.support.utils import ensure_utc as _ensure_utc

# Annotated types that auto-normalize datetimes to UTC on construction.
UtcDatetime = Annotated[datetime, BeforeValidator(_ensure_utc)]
UtcDatetimeOpt = Annotated[
    datetime | None, BeforeValidator(lambda v: _ensure_utc(v) if v is not None else None)
]


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class TimeInForce(StrEnum):
    DAY = "day"
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"
    # Opening and closing auction orders. Printer never places one; they parse so an
    # account order placed elsewhere can be read.
    OPG = "opg"
    CLS = "cls"


class OrderClass(StrEnum):
    SIMPLE = "simple"
    BRACKET = "bracket"
    OCO = "oco"
    OTO = "oto"
    MLEG = "mleg"


# The entry of an exit group: its exits, on the other side, are placed once it fills.
EXIT_GROUP_ENTRY_CLASSES = frozenset({OrderClass.BRACKET, OrderClass.OTO})


class PositionIntent(StrEnum):
    """Explicit open/close intent for an option order leg."""

    BUY_TO_OPEN = "buy_to_open"
    SELL_TO_OPEN = "sell_to_open"
    BUY_TO_CLOSE = "buy_to_close"
    SELL_TO_CLOSE = "sell_to_close"


def options_close_intent(symbol: str, close_side: OrderSide) -> PositionIntent | None:
    """Pick the explicit close intent for an option close on *symbol*.

    Returns ``None`` for non-OCC symbols (equity / crypto). For options,
    SELL closes a long (sell_to_close); BUY closes a short (buy_to_close).
    Without this, the broker may infer ``buy_to_open`` against a short leg
    and grow the short instead of closing it.
    """
    if not is_options_symbol(symbol):
        return None
    if close_side is OrderSide.SELL:
        return PositionIntent.SELL_TO_CLOSE
    return PositionIntent.BUY_TO_CLOSE


class OrderStatus(StrEnum):
    NEW = "new"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    DONE_FOR_DAY = "done_for_day"
    CANCELED = "canceled"
    EXPIRED = "expired"
    REPLACED = "replaced"
    PENDING_NEW = "pending_new"
    ACCEPTED = "accepted"
    ACCEPTED_FOR_BIDDING = "accepted_for_bidding"
    PENDING_CANCEL = "pending_cancel"
    PENDING_REPLACE = "pending_replace"
    STOPPED = "stopped"
    REJECTED = "rejected"
    SUSPENDED = "suspended"
    CALCULATED = "calculated"
    HELD = "held"


FILLED_ORDER_STATUSES: frozenset[str] = frozenset({"filled", "executed"})
"""Successful terminal statuses — equity ``filled`` and prediction ``executed``."""

TERMINAL_ORDER_STATUSES: frozenset[str] = frozenset(
    {
        "filled",
        "canceled",
        "expired",
        "rejected",
        "failed",
        "replaced",
        # Pauses, not ends (see FINAL_ORDER_STATUSES): reconciliation stops polling an
        # order here, so a later fill on it isn't booked and surfaces as position drift.
        "done_for_day",
        "suspended",
        "stopped",
        "executed",  # prediction-broker terminal status (equivalent to "filled")
    }
)
"""The statuses at which Printer stops treating an order as working: equity and
prediction-contract statuses, and the internal ``failed``. Not all are final:
``FINAL_ORDER_STATUSES`` holds those that are. Import this constant instead of keeping
your own list.
"""

FINAL_ORDER_STATUSES: frozenset[str] = TERMINAL_ORDER_STATUSES - {
    "done_for_day",
    "suspended",
    "stopped",
}
"""Terminal statuses after which an order can never fill — the others are
pauses an order can still resume or fill from."""


class AccountSummary(BaseModel):
    """Subset of account info relevant to trading decisions."""

    equity: Dec
    cash: Dec
    buying_power: Dec
    portfolio_value: Dec
    daily_pnl: Dec = Decimal("0")
    currency: str = "USD"


class BrokerPosition(BaseModel):
    """A current holding from the broker."""

    symbol: str
    qty: Dec
    side: OrderSide
    market_value: Dec
    cost_basis: Dec
    unrealized_pnl: Dec
    current_price: Dec
    avg_entry_price: Dec


class TakeProfit(BaseModel):
    """Take-profit leg for bracket/OTO orders."""

    limit_price: Dec

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.limit_price <= 0:
            raise ValueError("take_profit.limit_price must be positive")
        return self


class StopLoss(BaseModel):
    """Stop-loss leg for bracket/OTO/OCO orders."""

    stop_price: Dec
    limit_price: Dec | None = None  # If set, stop-limit; otherwise stop

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if self.stop_price <= 0:
            raise ValueError("stop_loss.stop_price must be positive")
        if self.limit_price is not None and self.limit_price <= 0:
            raise ValueError("stop_loss.limit_price must be positive")
        return self


_INTENT_SIDE: dict[PositionIntent, OrderSide] = {
    PositionIntent.BUY_TO_OPEN: OrderSide.BUY,
    PositionIntent.SELL_TO_OPEN: OrderSide.SELL,
    PositionIntent.BUY_TO_CLOSE: OrderSide.BUY,
    PositionIntent.SELL_TO_CLOSE: OrderSide.SELL,
}


class OrderRequest(BaseModel):
    """What we send to place an order.

    Sized by ``qty`` or, for simple market buys, by ``notional`` dollars —
    the broker executes the exact dollar amount (fractional fills).
    """

    symbol: str
    qty: Dec | None = None
    notional: Dec | None = None
    side: OrderSide
    order_type: OrderType = OrderType.MARKET
    time_in_force: TimeInForce = TimeInForce.DAY
    limit_price: Dec | None = None
    stop_price: Dec | None = None
    trail_percent: Dec | None = None
    client_order_id: str | None = None
    order_class: OrderClass = OrderClass.SIMPLE
    take_profit: TakeProfit | None = None
    stop_loss: StopLoss | None = None
    position_intent: PositionIntent | None = None
    extended_hours: bool = False

    @model_validator(mode="after")
    def _validate_prices_for_order_type(self) -> Self:
        if (self.qty is None) == (self.notional is None):
            raise ValueError("exactly one of qty or notional is required")
        if self.qty is not None and self.qty <= 0:
            raise ValueError("qty must be positive")
        if self.notional is not None:
            # Alpaca's notional constraint set; also sidesteps sell-qty and
            # options premium-notional ambiguity in the virtual book.
            if self.notional <= 0:
                raise ValueError("notional must be positive")
            if self.side is not OrderSide.BUY:
                raise ValueError("notional sizing applies to buys — sells specify qty")
            if self.order_type is not OrderType.MARKET:
                raise ValueError("notional sizing requires a market order")
            if self.order_class is not OrderClass.SIMPLE:
                raise ValueError("notional sizing doesn't support bracket/oco/oto legs")
            if is_options_symbol(self.symbol):
                raise ValueError("notional sizing applies to stocks and crypto only")
            if not is_crypto_symbol(self.symbol) and self.time_in_force is not TimeInForce.DAY:
                # Alpaca requires day tif on notional/fractional equity orders.
                raise ValueError("stock notional orders require time_in_force 'day'")
        if self.extended_hours:
            if is_options_symbol(self.symbol) or is_crypto_symbol(self.symbol):
                raise ValueError("extended_hours only applies to stock orders")
            if self.order_type is not OrderType.LIMIT:
                raise ValueError("extended_hours requires a limit order")
            if self.time_in_force not in (TimeInForce.DAY, TimeInForce.GTC):
                raise ValueError("extended_hours requires time_in_force 'day' or 'gtc'")
            if self.order_class is not OrderClass.SIMPLE:
                raise ValueError("extended_hours requires a simple order (no bracket/oco/oto legs)")
        if self.position_intent is not None:
            if not is_options_symbol(self.symbol):
                raise ValueError("position_intent only applies to OCC option symbols")
            if self.position_intent is PositionIntent.SELL_TO_OPEN:
                raise ValueError("sell_to_open is not allowed on single-leg orders")
            if _INTENT_SIDE[self.position_intent] != self.side:
                raise ValueError(
                    f"position_intent {self.position_intent.value} doesn't match "
                    f"side {self.side.value}"
                )
        if self.limit_price is not None and self.limit_price <= 0:
            raise ValueError("limit_price must be positive")
        if self.limit_price is not None and self.order_type not in (
            OrderType.LIMIT,
            OrderType.STOP_LIMIT,
        ):
            raise ValueError("limit_price applies to LIMIT and STOP_LIMIT orders")
        if self.stop_price is not None and self.stop_price <= 0:
            raise ValueError("stop_price must be positive")
        if self.trail_percent is not None and self.trail_percent <= 0:
            raise ValueError("trail_percent must be positive")
        match self.order_type:
            case OrderType.MARKET:
                pass
            case OrderType.LIMIT:
                if self.limit_price is None:
                    raise ValueError("limit_price is required for LIMIT orders")
            case OrderType.STOP:
                if self.stop_price is None:
                    raise ValueError("stop_price is required for STOP orders")
            case OrderType.STOP_LIMIT:
                if self.limit_price is None or self.stop_price is None:
                    raise ValueError(
                        "Both limit_price and stop_price are required for STOP_LIMIT orders"
                    )
            case OrderType.TRAILING_STOP:
                if self.trail_percent is None:
                    raise ValueError("trail_percent is required for TRAILING_STOP orders")
            case _:
                raise ValueError(f"Unsupported order type: {self.order_type}")
        # OCO has no entry leg — its limit price IS the take-profit exit. Agents
        # routinely set only limit_price; derive the take-profit leg from it.
        if (
            self.order_class is OrderClass.OCO
            and self.take_profit is None
            and self.limit_price is not None
        ):
            self.take_profit = TakeProfit(limit_price=self.limit_price)
        # Validate bracket/OTO/OCO leg requirements
        match self.order_class:
            case OrderClass.SIMPLE:
                if self.take_profit is not None or self.stop_loss is not None:
                    raise ValueError(
                        "take_profit and stop_loss require order_class bracket/oco/oto"
                    )
            case OrderClass.BRACKET:
                if self.take_profit is None or self.stop_loss is None:
                    raise ValueError("bracket orders require both take_profit and stop_loss")
            case OrderClass.OCO:
                if self.take_profit is None or self.stop_loss is None:
                    raise ValueError("OCO orders require both take_profit and stop_loss")
            case OrderClass.OTO:
                if self.take_profit is None and self.stop_loss is None:
                    raise ValueError("OTO orders require at least one of take_profit or stop_loss")
            case _:
                raise ValueError(f"Unsupported order_class: {self.order_class}")
        return self


class MultilegLeg(BaseModel):
    """One leg of a multi-leg options order."""

    symbol: str
    side: OrderSide
    position_intent: PositionIntent
    ratio_qty: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_intent_matches_side(self) -> Self:
        if _INTENT_SIDE[self.position_intent] != self.side:
            raise ValueError(
                f"position_intent {self.position_intent.value} doesn't match side {self.side.value}"
            )
        return self

    def payoff_terms(self) -> tuple[int, OptionType, Decimal, int]:
        """Return (sign, option_type, strike, ratio_qty) for payoff math.

        ``sign`` is +1 for ``buy_to_open``, -1 for ``sell_to_open``. Used by
        both the bounded-structure validator and the max-loss calculator.
        """
        _, _, option_type, strike = parse_occ(self.symbol)
        sign = 1 if self.position_intent is PositionIntent.BUY_TO_OPEN else -1
        return sign, option_type, strike, self.ratio_qty


class MultilegOrderRequest(BaseModel):
    """Multi-leg options spread (2-4 legs).

    Supports any combination of buy-to-open / sell-to-open legs on the same
    underlying and expiry, including mixed call/put structures (iron condors,
    straddles, strangles). Net premium can be debit (positive limit_price),
    credit (negative), or zero. Bounded structures only — no net-short on
    either side (no naked shorts, no ratio-short backspreads).
    """

    legs: list[MultilegLeg]
    qty: int  # number of spreads
    limit_price: Dec  # net premium per spread; positive = debit, negative = credit
    time_in_force: TimeInForce = TimeInForce.DAY
    client_order_id: str | None = None

    @model_validator(mode="after")
    def _validate_spread(self) -> Self:
        if self.qty < 1:
            raise ValueError("qty must be >= 1")
        if self.time_in_force != TimeInForce.DAY:
            raise ValueError("multi-leg option orders are time-in-force day only")
        if not (2 <= len(self.legs) <= 4):
            raise ValueError(f"multi-leg spread requires 2-4 legs, got {len(self.legs)}")

        open_intents = {PositionIntent.BUY_TO_OPEN, PositionIntent.SELL_TO_OPEN}
        for leg in self.legs:
            if not is_options_symbol(leg.symbol):
                raise ValueError(f"leg symbol must be OCC option format: {leg.symbol!r}")
            if leg.position_intent not in open_intents:
                raise ValueError(
                    f"multi-leg legs must be opens — got {leg.position_intent.value} "
                    f"on {leg.symbol}"
                )

        gcd = math.gcd(*(leg.ratio_qty for leg in self.legs))
        if gcd != 1:
            raise ValueError(
                f"leg ratios must reduce to GCD=1; got GCD={gcd}, divide all ratios by {gcd}"
            )

        parsed = [parse_occ(leg.symbol) for leg in self.legs]
        underlyings = {p[0] for p in parsed}
        expiries = {p[1] for p in parsed}
        if len(underlyings) > 1:
            raise ValueError(f"all legs must share underlying: {sorted(underlyings)}")
        if len(expiries) > 1:
            raise ValueError(f"all legs must share expiry: {sorted(str(e) for e in expiries)}")

        # Bounded-structure rule: net long on each side (calls and puts).
        net_call = 0
        net_put = 0
        for leg in self.legs:
            sign, option_type, _, ratio_qty = leg.payoff_terms()
            contrib = sign * ratio_qty
            if option_type is OptionType.CALL:
                net_call += contrib
            else:
                net_put += contrib
        if net_call < 0:
            raise ValueError(
                f"net short call exposure (net_call_ratio={net_call}) is unbounded; "
                "add a covering long call at a higher strike"
            )
        if net_put < 0:
            raise ValueError(
                f"net short put exposure (net_put_ratio={net_put}) has catastrophic "
                "loss at S=0; add a covering long put at a lower strike"
            )
        return self

    @property
    def underlying(self) -> str:
        return underlying_symbol(self.legs[0].symbol)


def intrinsic_value(option_type: OptionType, strike: Decimal, spot: Decimal) -> Decimal:
    """Per-share intrinsic value of an option at *spot*. Non-negative."""
    if option_type is OptionType.CALL:
        return max(spot - strike, ZERO)
    return max(strike - spot, ZERO)


type OptionLeg = tuple[Decimal, OptionType, Decimal]
"""Signed contracts (long positive), type and strike of one option leg."""

_CONTRACT_SHARES = Decimal(100)


def option_leg(symbol: str, qty: Decimal) -> OptionLeg:
    """The ``OptionLeg`` of *qty* signed contracts of OCC *symbol*."""
    _, _, option_type, strike = parse_occ(symbol)
    return qty, option_type, strike


def worst_intrinsic(legs: Iterable[OptionLeg]) -> Decimal | None:
    """Lowest total intrinsic value, per share and at most zero, that legs on one
    underlying and expiry can have; None when net short calls leave it unbounded.

    The payoff is piecewise linear: its minimum is at zero or at a strike, unless
    it falls without end past the top strike, which only net short calls do. Value
    the legs are certain to keep (a long call struck below a long put) counts for
    nothing, so what was paid for them counts in full.
    """
    legs = list(legs)
    if sum((qty for qty, option_type, _ in legs if option_type is OptionType.CALL), ZERO) < ZERO:
        return None
    return min(
        ZERO,
        *(
            sum((qty * intrinsic_value(kind, strike, spot) for qty, kind, strike in legs), ZERO)
            for spot in {ZERO, *(strike for _, _, strike in legs)}
        ),
    )


def compute_spread_max_loss(req: MultilegOrderRequest) -> Decimal:
    """Dollar max loss of a multi-leg options order: its net premium less the
    least its legs can be worth (``worst_intrinsic``), over all its spreads.
    Never negative."""
    floor = worst_intrinsic(
        (Decimal(sign * ratio_qty), option_type, strike)
        for sign, option_type, strike, ratio_qty in (leg.payoff_terms() for leg in req.legs)
    )
    if floor is None:  # unreachable: _validate_spread refuses net short calls
        raise ValueError("spread has no max loss: net short calls")
    return max(ZERO, req.limit_price - floor) * Decimal(req.qty) * _CONTRACT_SHARES


class Order(BaseModel):
    """An order returned from the broker.

    ``symbol`` and ``side`` are ``None`` for multi-leg parents — the broker
    returns empty strings on those, and the spread's per-leg symbols/sides
    live in ``legs[]``. Every other order shape populates both.
    """

    id: str
    symbol: str | None = None
    # None on an order sized by notional, which the broker reports without a qty.
    qty: Dec | None = Field(default=None, exclude_if=lambda v: v is None)
    notional: Dec | None = Field(default=None, exclude_if=lambda v: v is None)
    filled_qty: Dec
    side: OrderSide | None = None
    order_type: OrderType
    time_in_force: TimeInForce
    status: OrderStatus
    limit_price: Dec | None = None
    # On a trailing stop the broker reports the live trigger in stop_price; trail_price
    # is the dollar trail offset (None when the order is placed with trail_percent).
    stop_price: Dec | None = None
    trail_percent: Dec | None = None
    trail_price: Dec | None = None
    hwm: Dec | None = None  # high water mark since submit
    filled_avg_price: Dec | None = None
    submitted_at: UtcDatetimeOpt = None
    filled_at: UtcDatetimeOpt = None
    expires_at: UtcDatetimeOpt = None
    client_order_id: str | None = None
    extended_hours: bool = False
    order_class: OrderClass = OrderClass.SIMPLE
    legs: list[Order] | None = None
    replaced_by: str | None = None
    replaces: str | None = None
    position_intent: PositionIntent | None = None
    # null on flat GET /v2/orders/{leg_id}; refetch via parent.
    ratio_qty: int | None = None


# Resolve self-referential Order.legs type
Order.model_rebuild()


def spread_order_max_loss(order: Order) -> Decimal | None:
    """Max loss of a broker's multi-leg *order* as its request would have been
    checked; None for one Printer would not have placed (a closing leg, a leg
    without its ratio, no limit, anything ``MultilegOrderRequest`` refuses)."""
    try:
        legs = [
            MultilegLeg.model_validate(
                {
                    "symbol": leg.symbol,
                    "side": leg.side,
                    "position_intent": leg.position_intent,
                    "ratio_qty": leg.ratio_qty,
                }
            )
            for leg in order.legs or []
        ]
        request = MultilegOrderRequest.model_validate(
            {"legs": legs, "qty": order.qty, "limit_price": order.limit_price}
        )
    except ValueError:
        return None
    return compute_spread_max_loss(request)


def _quote_mid(bid: Decimal, ask: Decimal) -> Decimal:
    # A one-sided book (thin extended hours, IEX after the close) would
    # otherwise average against 0 and halve the price — which flows into
    # risk-check order-value estimates and watcher price triggers.
    if bid <= 0 or ask <= 0:
        return max(bid, ask, Decimal(0)).quantize(Decimal("0.0001"))
    return ((bid + ask) / 2).quantize(Decimal("0.0001"))


class Quote(BaseModel):
    """Latest quote for a symbol."""

    symbol: str
    bid_price: Dec
    ask_price: Dec
    bid_size: Dec
    ask_size: Dec
    timestamp: UtcDatetimeOpt = None

    @property
    def mid_price(self) -> Decimal:
        return _quote_mid(self.bid_price, self.ask_price)


class Bar(BaseModel):
    """OHLCV bar."""

    symbol: str
    timestamp: UtcDatetime
    open: Dec
    high: Dec
    low: Dec
    close: Dec
    volume: Dec
    vwap: Dec | None = None

    def is_forming(self, period: timedelta, now: datetime) -> bool:
        """Whether this bar's window (its start stamp plus *period*) is still open at *now*."""
        return now < self.timestamp + period


class MarketSession(StrEnum):
    REGULAR = "regular"
    PRE_MARKET = "pre_market"
    AFTER_HOURS = "after_hours"
    OVERNIGHT = "overnight"
    CLOSED = "closed"


class MarketClock(BaseModel):
    """Current market clock state.

    ``is_open`` is the regular session only (9:30am-4:00pm ET). ``session`` names
    the live US-equity session so an extended/overnight window isn't masked by a
    regular-hours close; None when the calendar can't be reached.
    """

    timestamp: UtcDatetime
    is_open: bool
    next_open: UtcDatetime
    next_close: UtcDatetime
    session: MarketSession | None = None


class NewsArticle(BaseModel):
    """A financial news article from Alpaca's news feed."""

    id: int
    headline: str
    source: str
    url: str | None = None
    summary: str
    created_at: UtcDatetime
    updated_at: UtcDatetime
    symbols: list[str] = []
    author: str = ""
    content: str | None = None


class MarketSnapshot(BaseModel):
    """Real-time snapshot: latest trade, quote, minute bar, daily bar, prev daily bar."""

    symbol: str
    latest_trade_price: Dec | None = None
    latest_trade_size: Dec | None = None
    latest_trade_timestamp: UtcDatetimeOpt = None
    bid_price: Dec | None = None
    ask_price: Dec | None = None
    bid_size: Dec | None = None
    ask_size: Dec | None = None
    latest_quote_timestamp: UtcDatetimeOpt = None
    minute_bar: Bar | None = None
    daily_bar: Bar | None = None
    previous_daily_bar: Bar | None = None

    @property
    def mid_price(self) -> Decimal | None:
        if self.bid_price is None or self.ask_price is None:
            return None
        return _quote_mid(self.bid_price, self.ask_price)


class OptionSnapshot(MarketSnapshot):
    """MarketSnapshot extended with parsed contract metadata and Greeks/IV.

    Returned by options market-data and tools.  The contract fields are
    parsed from the OCC symbol at construction time so agents get typed
    underlying/expiry/strike/option_type without having to parse strings.
    Greeks and IV come from Alpaca's options snapshot/chain endpoints.
    """

    underlying: str
    expiry: date
    option_type: OptionType
    strike: Dec
    delta: Dec | None = None
    gamma: Dec | None = None
    theta: Dec | None = None
    vega: Dec | None = None
    implied_volatility: Dec | None = None


class MarketMover(BaseModel):
    """A stock that is a top mover by percent change."""

    symbol: str
    percent_change: Dec
    change: Dec
    price: Dec


class ActiveStock(BaseModel):
    """A stock that is among the most active by volume."""

    symbol: str
    volume: Dec
    trade_count: int


# ── Position Models ─────────────────────────────────────────────────────────


class Position(BaseModel):
    """An open position in a symbol."""

    symbol: str
    qty: Dec  # positive = long, negative = short
    side: OrderSide  # derived from sign of qty
    avg_entry_price: Dec
    cost_basis: Dec  # abs(qty) * avg_entry_price
    realized_pnl: Dec
    opened_at: datetime | None = None  # when position was first opened
    # Enriched at query time with current market price:
    current_price: Dec | None = None
    market_value: Dec | None = None
    unrealized_pnl: Dec | None = None
    unrealized_pnl_pct: Dec | None = None
    # Prediction-market timing, enriched at query time. ``close_time`` is when
    # trading halts; ``expected_expiration_time`` is when the outcome resolves —
    # the two can differ (e.g. a weekly market closes hours after its measurement
    # window ends). None for stocks/crypto.
    close_time: datetime | None = None
    expected_expiration_time: datetime | None = None
    can_close_early: bool = False

    # Serialized only when true, so a priced position reads unchanged.
    @computed_field(exclude_if=lambda no_quote: not no_quote)  # type: ignore[prop-decorator]
    @property
    def no_quote(self) -> bool:
        return self.current_price is None

    @property
    def exposure(self) -> Decimal:
        """Notional exposure: live market value when priced, else cost basis."""
        return abs(self.market_value) if self.market_value is not None else self.cost_basis

    @property
    def direction(self) -> str:
        """``"long"`` when qty ≥ 0, ``"short"`` when qty < 0 — the sign of qty."""
        return "long" if self.qty >= ZERO else "short"

    @model_validator(mode="after")
    def _validate_side_matches_qty(self) -> Self:
        expected = OrderSide.BUY if self.qty >= 0 else OrderSide.SELL
        if self.side != expected:
            msg = (
                f"side={self.side.value} inconsistent with qty={self.qty}"
                f" (expected {expected.value})"
            )
            raise ValueError(msg)
        return self


def position_values(positions: Iterable[Position]) -> list[Decimal]:
    """What each holding counts toward the value limits: its cost basis, except
    that all option legs on one underlying count as one holding, each expiry's
    legs together at their max loss (the figure a spread order reserves).

    A long-only expiry's max loss is the premium paid. Legs left with an
    uncovered short call have none and count leg by leg at cost basis; no agent
    order leaves them that way.
    """
    values: list[Decimal] = []
    expiries: dict[tuple[str, date], list[Position]] = defaultdict(list)
    for p in positions:
        if is_options_symbol(p.symbol):
            expiries[parse_occ(p.symbol)[:2]].append(p)
        else:
            values.append(p.cost_basis)
    underlyings: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for (underlying, _), legs in expiries.items():
        floor = worst_intrinsic(option_leg(p.symbol, p.qty) for p in legs)
        if floor is None:
            underlyings[underlying] += sum((p.cost_basis for p in legs), ZERO)
        else:
            paid = sum((p.qty * p.avg_entry_price for p in legs), ZERO)
            underlyings[underlying] += max(ZERO, paid - floor * _CONTRACT_SHARES)
    return [*values, *underlyings.values()]


def option_side_legs(symbol: str, held: Mapping[str, Decimal]) -> dict[str, Decimal]:
    """The legs of *held* (signed contracts by symbol) that option *symbol* is held
    with: the calls (or puts) on its underlying and expiry."""
    side = parse_occ(symbol)[:3]
    return {s: q for s, q in held.items() if is_options_symbol(s) and parse_occ(s)[:3] == side}


def sale_uncovers_short(symbol: str, qty: Decimal, held: Mapping[str, Decimal]) -> bool:
    """Whether selling *qty* of option *symbol* lowers the worst case of its
    ``option_side_legs`` in *held*."""
    legs = option_side_legs(symbol, held)
    before = worst_intrinsic(option_leg(s, q) for s, q in legs.items())
    legs[symbol] = legs.get(symbol, ZERO) - qty
    after = worst_intrinsic(option_leg(s, q) for s, q in legs.items())
    return after is None or (before is not None and after < before)


def enrich_position(position: Position, price: Decimal) -> Position:
    """Enrich a position with current market price for accurate unrealized P&L."""
    market_value = position.qty * price
    unrealized = position.qty * (price - position.avg_entry_price)
    unrealized_pct = percent(unrealized / position.cost_basis) if position.cost_basis else ZERO
    return position.model_copy(
        update={
            "current_price": price,
            "market_value": market_value,
            "unrealized_pnl": unrealized,
            "unrealized_pnl_pct": unrealized_pct,
        }
    )


def no_quote_note(positions: Iterable[Position]) -> str | None:
    """The account caveat while positions lack a quote, else None."""
    count = sum(p.no_quote for p in positions)
    if not count:
        return None
    return f"Equity and P&L value {pluralize(count, 'position')} with no quote at cost"


class StrategyAccount(BaseModel):
    """Account overview for a strategy."""

    strategy_name: str
    capital_allocation: Dec | None = None
    equity: Dec | None = None
    buying_power: Dec | None = None
    invested: Dec
    realized_pnl: Dec
    unrealized_pnl: Dec
    total_pnl: Dec
    position_count: int


def build_strategy_account(
    strategy_name: str,
    positions: list[Position],
    realized_pnl: Decimal,
    allocation: Decimal | None,
    max_exposure: Decimal | None = None,
) -> StrategyAccount:
    """Build a StrategyAccount from open positions, realized P&L, and allocation.

    ``allocation`` is the initial capital assigned to the strategy (grows with
    profits).  ``max_exposure`` is an optional hard risk ceiling on total invested
    capital.  When both are set, buying_power is the more constraining of the two.
    """
    invested = sum(position_values(positions), ZERO)
    unrealized = sum((p.unrealized_pnl or ZERO for p in positions), ZERO)

    # Buying power: respect both allocation budget and risk ceiling
    alloc_bp = (allocation + realized_pnl - invested) if allocation is not None else None
    exposure_bp = (max_exposure - invested) if max_exposure is not None else None
    if alloc_bp is not None and exposure_bp is not None:
        buying_power: Decimal | None = min(alloc_bp, exposure_bp)
    elif alloc_bp is not None:
        buying_power = alloc_bp
    elif exposure_bp is not None:
        buying_power = exposure_bp
    else:
        buying_power = None

    if buying_power is not None:
        buying_power = max(buying_power, ZERO)

    return StrategyAccount(
        strategy_name=strategy_name,
        capital_allocation=allocation,
        equity=(allocation + realized_pnl + unrealized) if allocation is not None else None,
        buying_power=buying_power,
        invested=invested,
        realized_pnl=realized_pnl,
        unrealized_pnl=unrealized,
        total_pnl=realized_pnl + unrealized,
        position_count=len(positions),
    )


class TradingDay(BaseModel):
    """A single trading day with regular + extended session times (Eastern Time)."""

    date: str  # "2026-03-10"
    open_time: str  # "09:30" ET regular open
    close_time: str  # "16:00" ET regular close (or "13:00" for early close)
    # Extended-hours (pre + post) bounds, "HHMM" ET. None when the broker omits them.
    # The overnight session (20:00-04:00 ET) is not represented here.
    session_open: str | None = None  # "0400" ET pre-market open
    session_close: str | None = None  # "2000" ET post-market close (or "1700" on half-days)


class AssetInfo(BaseModel):
    """Information about a tradeable equity-broker asset (stocks or crypto pairs)."""

    # marginable intentionally omitted — margin buying isn't supported.
    symbol: str
    name: str
    asset_class: str  # "us_equity", "crypto"
    exchange: str  # "NYSE", "NASDAQ", "AMEX", "ARCA", etc.
    status: str  # "active", "inactive"
    tradable: bool
    fractionable: bool
    # True only when easy to borrow (already located by the broker); hard-to-borrow reads False.
    shortable: bool = False
    # Eligible for the overnight session (8pm-4am ET). NMS-listed names; OTC and
    # overnight-halted names are excluded.
    overnight_tradable: bool = False


class IncomeActivity(BaseModel):
    """One broker cash-income payment (dividend or fund distribution) to the account."""

    activity_id: str
    activity_type: str
    symbol: str | None
    pay_date: date
    net_amount: Decimal
    per_share_amount: Decimal | None
    account_qty: Decimal | None  # shares the broker paid on; None when not reported
    record_date: date | None
    description: str


class ReconciliationDrift(BaseModel):
    """A detected mismatch between virtual and actual positions."""

    symbol: str
    broker_qty: Dec
    virtual_sum_qty: Dec
    drift: Dec
    session_breakdown: dict[str, Dec]
    # Session id → strategy name for the sessions in session_breakdown.
    session_strategies: dict[str, str]
