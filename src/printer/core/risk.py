"""Risk manager — gates every order with safety checks."""

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

import structlog

from printer.config import PortfolioRiskLimits, RiskLimits
from printer.support.utils import (
    ONE,
    ZERO,
    dec_str,
    is_options_symbol,
    opt_decimal,
    parse_occ,
    position_unit_price,
    symbol_list_key,
    symbol_list_keys,
    underlying_symbol,
)
from printer.tracking.metrics import is_equity_symbol
from printer.trading.models import (
    EXIT_GROUP_ENTRY_CLASSES,
    MultilegLeg,
    MultilegOrderRequest,
    OrderRequest,
    OrderSide,
    Position,
    compute_spread_max_loss,
    option_side_legs,
    position_values,
    sale_uncovers_short,
)
from printer.trading.orders import PendingSells, check_price
from printer.trading.prediction import ContractAction, ContractSide, vbook_symbol
from printer.trading.sessions import ET

logger = structlog.get_logger()

# Shared trailing note for account-wide backstop rejections, so the wording the
# agent sees stays identical across the drawdown and concentration checks.
_BACKSTOP_NOTE = "This is a shared account backstop, not specific to this session."


def _unfilled_buys_note(amount: Decimal, orders: str = "buy orders") -> str:
    """Rejection-reason suffix naming the unfilled-buy contribution, so the
    agent knows cancelling stale orders frees the room."""
    if amount <= ZERO:
        return ""
    return (
        f" (includes ${amount:.2f} reserved by your unfilled {orders} — "
        "cancel any you no longer want, to free room)"
    )


def _reserved_note(pending: _Reservations) -> str:
    """Rejection-reason suffix naming what unfilled orders reserve, spreads at their
    max loss, so the agent knows cancelling stale orders frees the room."""
    buys, spreads = pending.total - pending.spreads, pending.spreads
    orders = "buy and short-sale orders" if pending.short_sales else "buy orders"
    if spreads <= ZERO:
        return _unfilled_buys_note(buys, orders)
    spread_part = "for the max loss of your working spread orders"
    reserved = (
        f"${buys:.2f} reserved by your unfilled {orders} and ${spreads:.2f} {spread_part}"
        if buys > ZERO
        else f"${spreads:.2f} reserved {spread_part}"
    )
    return f" (includes {reserved} — cancel any you no longer want, to free room)"


def _new_symbols_note(pending: _Reservations) -> str:
    """max_positions suffix counting the unheld symbols unfilled orders will occupy."""
    parts = []
    if pending.buy_symbols:
        orders = "buy or short-sale orders" if pending.short_slots else "buy orders"
        parts.append(f"{pending.buy_symbols} new symbol(s) with unfilled {orders}")
    if pending.spread_legs:
        parts.append(f"{pending.spread_legs} leg(s) of your working spread orders")
    return f" (counting {' and '.join(parts)})" if parts else ""


def _short_disabled_note(short_disabled: bool) -> str:
    """Rejection-reason suffix naming the shorting policy, so a sell-to-open
    rejection reads as policy rather than a data or state problem."""
    if not short_disabled:
        return ""
    return " — short selling is not enabled for this strategy"


def _opens_exits_note(is_sell: bool) -> str:
    """Rejection-reason suffix for a bracket or OTO against a held position: what
    reduces the position instead."""
    action = "sell" if is_sell else "buy to cover"
    return (
        " (a bracket or OTO counts as a new entry: to reduce this position, "
        f"place a plain {action}, or an OCO to set its exits)"
    )


class RejectionKind(StrEnum):
    """Categorical reason a risk check rejected an order."""

    SYMBOL_RESTRICTED = "symbol_restricted"
    SYMBOL_BLOCKED = "symbol_blocked"
    SYMBOL_NOT_ALLOWED = "symbol_not_allowed"
    SERIES_BLOCKED = "series_blocked"
    SERIES_NOT_ALLOWED = "series_not_allowed"
    SERIES_UNRESOLVED = "series_unresolved"
    MAX_LOSS = "max_loss"
    MAX_DRAWDOWN = "max_drawdown"
    ACCOUNT_DRAWDOWN = "account_drawdown"
    SYMBOL_CONCENTRATION = "symbol_concentration"
    TOTAL_EXPOSURE = "total_exposure"
    MAX_ORDER_VALUE = "max_order_value"
    MAX_POSITION_VALUE = "max_position_value"
    MAX_EXPOSURE = "max_exposure"
    MAX_POSITIONS = "max_positions"
    EVENT_EXPOSURE = "event_exposure"
    SELL_QTY = "sell_qty"
    COVERS_SHORT = "covers_short"
    OPPOSITE_CONTRACT = "opposite_contract"
    NO_PRICE_AVAILABLE = "no_price_available"
    DTE_OUT_OF_RANGE = "dte_out_of_range"


# Refusals a plain order closing the same position would get too.
_REFUSED_PLAIN_TOO = frozenset({RejectionKind.SYMBOL_RESTRICTED, RejectionKind.SELL_QTY})


@dataclass(frozen=True)
class RiskCheckResult:
    """Result of a risk check."""

    passed: bool
    reason: str
    circuit_breaker: bool = False
    rejection_kind: RejectionKind | None = None


@dataclass(frozen=True, slots=True)
class ReservationChange:
    """A buy replace's account-wide reservation: what the original holds, and what
    the replacement would (None when it has no price to reserve at)."""

    before: Decimal
    after: Decimal | None


@dataclass(frozen=True, slots=True)
class _Reservations:
    """What the session's unfilled orders hold, relative to one new order."""

    total: Decimal  # against max_exposure
    spreads: Decimal  # the part working spreads hold: their max loss
    own: Decimal  # unfilled buys on the order's own symbols, spreads' max loss left out
    buy_symbols: int  # unheld symbols, not the order's own, unfilled buys or short sales open
    spread_legs: int  # the same for the legs of working spreads
    short_sales: bool = False  # working short sales are part of total
    short_slots: bool = False  # and of buy_symbols

    @property
    def new_symbols(self) -> int:
        return self.buy_symbols + self.spread_legs


@dataclass(frozen=True, slots=True)
class _OptionLegs:
    """A session's option legs on one underlying, which count as one position."""

    underlying: str
    held: Decimal  # as position_values counts them
    working: _Reservations  # what working orders on them reserve


@dataclass(frozen=True)
class ContractEventContext:
    """Pre-aggregated event-grouping inputs for the event-exposure risk check.

    Built by the order-placement caller (which has broker + vbook access)
    and pre-summed there so the risk check stays pure arithmetic.
    """

    event_ticker: str
    same_event_filled_cost: Decimal = ZERO
    same_event_pending_buy_notional: Decimal = ZERO


@dataclass(frozen=True, slots=True)
class RiskUtilization:
    """Current consumption of one risk limit; ``limit`` is None when unset."""

    field: str
    kind: Literal["money", "count", "pct"]
    current: Decimal
    limit: Decimal | None

    @property
    def pct(self) -> float:
        if self.limit is None or self.limit <= 0:
            return 0.0
        return float(self.current / self.limit * 100)


def compute_risk_utilization(
    limits: RiskLimits,
    positions: list[Position],
    realized_pnl: Decimal,
    current_drawdown: Decimal,
) -> list[RiskUtilization]:
    """Aggregate position/loss state against each opt-in risk limit.

    Single source for the prompt and dashboard renderers so their numbers
    can't drift.
    """
    values = position_values(positions)
    total_exposure = sum(values, ZERO)
    largest_position = max(values, default=ZERO)
    abs_loss = abs(realized_pnl) if realized_pnl < ZERO else ZERO

    return [
        RiskUtilization("max_loss", "money", abs_loss, opt_decimal(limits.max_loss)),
        RiskUtilization("max_exposure", "money", total_exposure, opt_decimal(limits.max_exposure)),
        RiskUtilization(
            "max_positions", "count", Decimal(len(positions)), opt_decimal(limits.max_positions)
        ),
        RiskUtilization(
            "max_position_value",
            "money",
            largest_position,
            opt_decimal(limits.max_position_value),
        ),
        RiskUtilization("max_drawdown", "pct", current_drawdown, opt_decimal(limits.max_drawdown)),
    ]


class RiskManager:
    """Risk checks — symbol gating, circuit breakers, DTE bounds, the account
    backstop, and the session's position and exposure limits."""

    def __init__(self, limits: RiskLimits, portfolio: PortfolioRiskLimits) -> None:
        self.limits = limits
        # Account-wide backstop — global, never merged per-strategy.
        self.portfolio = portfolio
        self._allowed = symbol_list_keys(limits.allowed_symbols)
        self._blocked = symbol_list_keys(limits.blocked_symbols)
        self._allowed_series = frozenset(s.upper() for s in limits.allowed_series)
        self._blocked_series = frozenset(s.upper() for s in limits.blocked_series)
        self._log = logger.bind(component="risk_manager")

    @staticmethod
    def _find_position(symbol: str, positions: list[Position]) -> Position | None:
        """Find a virtual position by symbol."""
        return next((p for p in positions if p.symbol == symbol), None)

    @staticmethod
    def _check_opposite_contract(
        ticker: str,
        side: ContractSide,
        is_sell: bool,
        positions: list[Position],
        opposite_open_buy_qty: Decimal,
    ) -> RiskCheckResult:
        """No buy of a contract while holding, or bidding for, the market's other one.

        Kalshi keeps one net position per market, so the two would net out at the
        exchange instead of both being held — a state the per-contract book can't record.
        """
        other = vbook_symbol(ticker, side.opposite)
        held = RiskManager._position_qty(other, positions)
        if is_sell or (held <= ZERO and opposite_open_buy_qty <= ZERO):
            return RiskCheckResult(passed=True, reason="No opposite contract held or bid")
        this = vbook_symbol(ticker, side)
        if held > ZERO:
            reason = (
                f"Cannot buy {this} while holding {held} {other} — the exchange nets a "
                f"market's two contracts, so this would close that holding. "
                f"Sell {other} to reduce it."
            )
        else:
            reason = (
                f"Cannot buy {this} while a buy of {other} is open — the exchange nets a "
                f"market's two contracts. Cancel that order first."
            )
        return RiskCheckResult(
            passed=False, reason=reason, rejection_kind=RejectionKind.OPPOSITE_CONTRACT
        )

    @staticmethod
    def _position_qty(symbol: str, positions: list[Position]) -> Decimal:
        """Signed qty held in *symbol* — ZERO when flat."""
        return next((p.qty for p in positions if p.symbol == symbol), ZERO)

    def _evaluate_checks(self, checks: list[RiskCheckResult], identifier: str) -> RiskCheckResult:
        """Return first failing check result, if any. Logs result.

        The restricted-symbol check is prepended here rather than hand-wired
        into each entry point: *identifier* is always the list-matchable symbol
        (equity/crypto symbol, a spread's underlying ticker, contract ticker), and a
        future entry point must not be able to omit the compliance block.
        """
        checks = [self._check_symbol_restricted(identifier), *checks]
        for result in checks:
            if not result.passed:
                self._log.warning(
                    "risk_check_failed",
                    symbol=identifier,
                    reason=result.reason,
                )
                return result
        self._log.info("risk_check_passed", symbol=identifier)
        return RiskCheckResult(passed=True, reason="All checks passed")

    def _run_position_checks(
        self,
        *,
        symbol: str,
        qty: Decimal,
        risk_reducing: bool,
        price: Decimal | None,
        new_pos_value: Decimal,
        positions: list[Position],
        max_positions_check: RiskCheckResult,
        pending: _Reservations,
        pending_buy_value: Decimal = ZERO,
        option_legs: _OptionLegs | None = None,
        limit_would_price: bool = True,
    ) -> list[RiskCheckResult]:
        """Shared position-aware checks used by single-leg, contract, and spread orders.

        Callers pre-build ``max_positions_check`` (single-symbol vs spread variant).
        ``new_pos_value`` is also pre-computed because the formula differs by asset class
        (mark-to-market for equities, cumulative cost for contracts; for an option
        order, what ``option_legs`` holds plus the order). ``risk_reducing``
        orders are exempt from entry gates — callers
        with allow_short pass the direction-adjusted flag, and ``qty`` is the
        entry portion only. ``limit_would_price``: whether a limit order would give
        an unpriced order a price.
        """
        checks: list[RiskCheckResult] = [max_positions_check]
        if price is not None:
            checks.extend(
                [
                    self._check_max_order_value(qty, price, risk_reducing),
                    self._check_max_position_value(
                        symbol, new_pos_value, risk_reducing, pending_buy_value, option_legs
                    ),
                    self._check_max_exposure(qty, price, risk_reducing, positions, pending),
                ]
            )
        else:
            self._append_no_price_check(checks, risk_reducing, limit_would_price)
        return checks

    def can_short(self, symbol: str) -> bool:
        """Whether a sell of *symbol* past the held long opens a short here."""
        return (
            self.limits.allow_short
            and self.portfolio.max_total_exposure is None
            and is_equity_symbol(symbol)
        )

    def check_price(self, order: OrderRequest, quote: Decimal | None) -> Decimal | None:
        """Per-share price ``check_order`` values *order* at, given the market's *quote*."""
        return check_price(order, quote, may_short=self.can_short(order.symbol))

    def needs_quote(
        self,
        order: OrderRequest,
        virtual_positions: list[Position],
        pending_sell_qty: Decimal,
        parent_reserved_qty: Decimal = ZERO,
    ) -> bool:
        """Whether pricing *order* takes the market's quote. A plain sell of no more
        than is held less pending sells can't open a short, so it needs no more than
        any sell that can't."""
        held = self._position_qty(order.symbol, virtual_positions) + parent_reserved_qty
        exit_sell = (
            order.side is OrderSide.SELL
            and order.order_class not in EXIT_GROUP_ENTRY_CLASSES
            and order.qty is not None
            and order.qty <= held - pending_sell_qty
        )
        may_short = self.can_short(order.symbol) and not exit_sell
        return check_price(order, None, may_short=may_short) is None

    def _pending_reservations(
        self,
        pending_buy_notional: Mapping[str, Decimal] | None,
        pending_spread_notional: Mapping[str, Decimal] | None,
        own_symbols: AbstractSet[str],
        positions: list[Position],
        pending_sell_notional: Mapping[str, PendingSells] | None = None,
    ) -> _Reservations:
        """Reservations from the session's unfilled orders, relative to an order
        on ``own_symbols``. Each unheld symbol outside ``own_symbols`` that they
        will open occupies a position slot.

        Buys on a shorted symbol are covers up to the short's entry notional
        and only the excess reserves — mirrors ``check_order``'s cover
        netting, so a protective buy-to-cover doesn't read as new committed
        capital. ``pending_spread_notional`` is the part of
        ``pending_buy_notional`` working spreads hold, listing every leg; a
        spread's max loss is new risk, never a cover, so it is netted against
        nothing and stays out of ``own``. What working
        sells would sell past the held long, on a symbol the session may short,
        is a short on order: it reserves like a buy (pro rata across several
        sells), and buys on the symbol cover it as they would a held short. On
        the order's own symbol it stays out of ``own``: ``check_order`` already
        stacks pending sells into the projected short.
        """
        pending_map = pending_buy_notional or {}
        spread_map = pending_spread_notional or {}
        held_symbols = {p.symbol for p in positions}
        short_cover = {p.symbol: p.cost_basis for p in positions if p.qty < ZERO}
        held_long = {p.symbol: p.qty for p in positions if p.qty > ZERO}
        short_sales: dict[str, Decimal] = {}
        for sym, sells in (pending_sell_notional or {}).items():
            opening = sells.qty - held_long.get(sym, ZERO)
            if opening > ZERO and self.can_short(sym):
                short_sales[sym] = sells.notional * opening / sells.qty
                short_cover[sym] = short_cover.get(sym, ZERO) + short_sales[sym]
        total = spreads = own = ZERO
        buy_symbols: set[str] = set()
        for sym, notional in pending_map.items():
            spread = spread_map.get(sym, ZERO)
            buys = max(notional - spread - short_cover.get(sym, ZERO), ZERO)
            total += buys + spread
            spreads += spread
            if sym in own_symbols:
                own += buys
            elif sym not in spread_map:
                buy_symbols.add(sym)
        short_total = sum(short_sales.values(), ZERO)
        slotted = held_symbols | own_symbols
        short_symbols = set(short_sales) - slotted
        spread_legs = sum(1 for sym in spread_map if sym not in slotted)
        return _Reservations(
            total + short_total,
            spreads,
            own,
            len((buy_symbols - slotted) | short_symbols),
            spread_legs,
            short_total > ZERO,
            bool(short_symbols),
        )

    def _option_legs(
        self,
        underlying: str,
        positions: list[Position],
        pending_buy_notional: Mapping[str, Decimal] | None,
        pending_spread_notional: Mapping[str, Decimal] | None,
    ) -> _OptionLegs:
        """The session's option legs on *underlying*, held and working."""

        def on_underlying(symbol: str) -> bool:
            return is_options_symbol(symbol) and underlying_symbol(symbol) == underlying

        held = [p for p in positions if on_underlying(p.symbol)]
        working = self._pending_reservations(
            {s: n for s, n in (pending_buy_notional or {}).items() if on_underlying(s)},
            {s: n for s, n in (pending_spread_notional or {}).items() if on_underlying(s)},
            frozenset(),
            held,
        )
        return _OptionLegs(underlying, sum(position_values(held), ZERO), working)

    def check_order(
        self,
        order: OrderRequest,
        *,
        virtual_positions: list[Position],
        quote: Decimal | None = None,
        pending_sell_qty: Decimal = ZERO,
        pending_buy_qty: Decimal = ZERO,
        pending_buy_notional: Mapping[str, Decimal] | None = None,
        pending_spread_notional: Mapping[str, Decimal] | None = None,
        pending_sell_notional: Mapping[str, PendingSells] | None = None,
        pending_sells: Mapping[str, Decimal] | None = None,
        parent_reserved_qty: Decimal = ZERO,
        realized_pnl: Decimal = ZERO,
        current_drawdown: Decimal = ZERO,
        account_drawdown: Decimal = ZERO,
        account_symbol_notional: Decimal = ZERO,
        account_symbol_cap: Decimal | None = None,
        account_exposure: Decimal = ZERO,
        replacing: ReservationChange | None = None,
    ) -> RiskCheckResult:
        """Evaluate every check and report the first failure.

        All checks run — they are pure and cheap — and ``_evaluate_checks``
        picks the first failure to report.

        The entry-gating checks exempt risk-reducing orders: a sell within the
        held long, and a buy within a held short (the recovery path under circuit
        breakers, whatever ``allow_short`` says now). A bracket or OTO reducing a
        held position is judged whole as an entry: its exits would reopen what it
        closes. The split is by direction-adjusted portion: with ``allow_short`` a
        sell beyond the held long opens a short, and a buy beyond a held short
        opens a long, each portion gated like a buy.

        Args:
            order: The order to validate.
            virtual_positions: Strategy's current virtual positions.
            quote: The per-share side of the market's quote the order crosses
                (the ask for a buy, the bid for a sell), None when there is none.
                The order is valued at ``check_price`` of it; an order that
                needs a quote and has none fails the value-based checks closed.
            pending_sell_qty: Total unfilled sell qty already pending for this
                symbol. Deducted from available position to prevent duplicate
                sells (and, with allow_short, stacked into the projected short).
            pending_buy_qty: Total unfilled buy qty pending for this symbol.
                Consumes the cover capacity of a held short, so stacked buys
                can't all claim the same short as cover.
            pending_buy_notional: Session-scoped unfilled-buy dollars per
                symbol. Reserved against max_exposure (all symbols),
                max_position_value (this symbol; for an option, every contract
                on its underlying), and max_positions (each unheld symbol
                occupies a slot) — committed capital counts before it fills.
            pending_spread_notional: The part of ``pending_buy_notional``
                the session's working spreads hold (their max loss), by leg,
                listing every working leg: each also occupies a slot.
            pending_sell_notional: Session-scoped working sells by symbol,
                leaving out exit legs and spread legs. Where the session may
                short, what they would sell past the held long reserves like
                an unfilled buy.
            pending_sells: The session's unfilled sell qty by symbol, for a sell
                of an option: the legs it is held with may be on their way out.
            parent_reserved_qty: Signed qty an unfilled bracket/OTO parent entry
                reserves for this exit leg — positive for an unfilled buy parent.
                The parent was gated at placement, so this counts as held.
            realized_pnl: Cumulative realized P&L for the session. Used by
                the max_loss circuit breaker.
            current_drawdown: Current drawdown ratio from the session's P&L
                peak. Used by the max_drawdown circuit breaker.
            account_drawdown: Account-wide drawdown ratio across every session
                sharing the broker account. Used by the account backstop.
            account_symbol_notional: Notional already held in this symbol across
                every session, for the account-level concentration check.
            account_symbol_cap: Per-symbol account notional ceiling, or None
                when no account concentration cap is configured.
            account_exposure: Dollars held or on order across every session,
                for ``max_total_exposure``.
            replacing: Set on a replace, whose original's reservation already
                counts in ``account_symbol_notional``. The concentration check
                gates what the replacement reserves beyond it in place of the
                order's notional, and passes one that reserves no more.
        """
        if order.qty is None:
            # Notional sizing is resolved to a synthetic qty at the tool layer;
            # risk math is quantity-based and must never run without one.
            raise ValueError("risk checks require qty — resolve notional sizing first")
        order_qty = order.qty
        is_sell = order.side == OrderSide.SELL
        # Centralized multiplier — callers pass per-share, options get x100.
        price = position_unit_price(order.symbol, self.check_price(order, quote))
        held_qty = self._position_qty(order.symbol, virtual_positions) + parent_reserved_qty

        # entry_qty: the portion of this order that adds exposure.
        entry_qty = ZERO if is_sell else order_qty
        shortable = self.can_short(order.symbol)
        # A bracket or OTO whose exits, unchecked, would reopen what its parent closes.
        reduces_held = held_qty > ZERO if is_sell else held_qty < ZERO
        reopens = order.order_class in EXIT_GROUP_ENTRY_CLASSES and reduces_held
        # A buy that covers a held short is risk-reducing — net it against the
        # short, in any market and whatever the limits allow now: a stock short can
        # outlive allow_short (turned off while held, or a position adjustment), and
        # an options short is a spread's leg. Keyed off position state (held_qty < 0),
        # not order.position_intent: the close intent is an optional agent hint
        # (None on a legitimate buy_to_close), so the actual held short is the
        # authoritative signal for what to net against.
        covers_short_buy = not is_sell and held_qty < ZERO
        if reopens:
            entry_qty = order_qty
        elif shortable and is_sell:
            available = max(held_qty - pending_sell_qty, ZERO)
            entry_qty = max(order_qty - available, ZERO)
        elif covers_short_buy:
            cover_capacity = max(-(held_qty + pending_buy_qty), ZERO)
            entry_qty = max(order_qty - cover_capacity, ZERO)
        risk_reducing = entry_qty == ZERO

        concentration_notional = entry_qty * price if price is not None else ZERO
        commits_no_more = False
        if replacing is not None:
            # Unpriced, or growth with no price to value the aggregate at: fails closed.
            concentration_notional = ZERO
            if replacing.after is not None:
                increase = replacing.after - replacing.before
                commits_no_more = increase <= ZERO
                if price is not None:
                    concentration_notional = increase
        # None when the order can't be valued, which the total cap refuses.
        unvalued = price is None or (replacing is not None and replacing.after is None)
        added_exposure = None if unvalued else concentration_notional

        if shortable and is_sell:
            sell_check = RiskCheckResult(
                passed=True, reason="allow_short permits selling beyond held qty"
            )
        else:
            # Stocks only: options and crypto can't short regardless, so
            # naming allow_short there would be wrong advice.
            short_disabled = not self.limits.allow_short and is_equity_symbol(order.symbol)
            sell_check = self._check_sell_qty(
                order.symbol,
                order_qty,
                is_sell,
                held_qty,
                pending_sell_qty,
                short_disabled=short_disabled,
            )

        # Selling more than is held is refused whatever else passes, so it is named first.
        checks = [
            sell_check,
            self._check_covers_short(
                order.symbol,
                order_qty,
                is_sell,
                virtual_positions,
                {**(pending_sells or {}), order.symbol: pending_sell_qty},
            ),
            self._check_symbol_allowed(order.symbol, risk_reducing),
            self._check_symbol_not_blocked(order.symbol, risk_reducing),
            self._check_max_loss(realized_pnl, risk_reducing),
            self._check_max_drawdown(current_drawdown, risk_reducing),
            self._check_account_drawdown(account_drawdown, risk_reducing),
            self._check_total_exposure(
                account_exposure, added_exposure, risk_reducing or commits_no_more
            ),
            self._check_symbol_concentration(
                order.symbol,
                account_symbol_notional,
                concentration_notional,
                account_symbol_cap,
                risk_reducing or commits_no_more,
                replaced=replacing.before if replacing is not None else None,
            ),
            self._check_dte_bounds(order.symbol, risk_reducing),
        ]

        pending = self._pending_reservations(
            pending_buy_notional,
            pending_spread_notional,
            {order.symbol},
            virtual_positions,
            pending_sell_notional,
        )
        pending_buy_value = pending.own
        option_legs: _OptionLegs | None = None
        # new_pos_value: mark-to-market (equity/crypto)
        if risk_reducing or price is None:
            new_pos_value = ZERO
        elif is_sell:
            # Short-opening sell: projected short magnitude, with pending
            # sells stacked in so concurrent sells can't each look small.
            new_pos_value = abs(held_qty - pending_sell_qty - order_qty) * price
        elif is_options_symbol(order.symbol):
            option_legs = self._option_legs(
                underlying_symbol(order.symbol),
                virtual_positions,
                pending_buy_notional,
                pending_spread_notional,
            )
            new_pos_value = option_legs.held + entry_qty * price
            pending_buy_value = option_legs.working.total
        else:
            new_pos_value = abs(held_qty + order_qty) * price

        checks.extend(
            self._run_position_checks(
                symbol=order.symbol,
                qty=entry_qty,
                risk_reducing=risk_reducing,
                price=price,
                new_pos_value=new_pos_value,
                positions=virtual_positions,
                max_positions_check=self._check_max_positions(
                    order.symbol, risk_reducing, virtual_positions, pending
                ),
                pending=pending,
                pending_buy_value=pending_buy_value,
                option_legs=option_legs,
                limit_would_price=not (shortable and is_sell),
            )
        )

        result = self._evaluate_checks(checks, order.symbol)
        if not result.passed and reopens and result.rejection_kind not in _REFUSED_PLAIN_TOO:
            return replace(result, reason=result.reason + _opens_exits_note(is_sell))
        return result

    def check_multileg_order(
        self,
        order: MultilegOrderRequest,
        *,
        virtual_positions: list[Position],
        pending_buy_notional: Mapping[str, Decimal] | None = None,
        pending_spread_notional: Mapping[str, Decimal] | None = None,
        pending_sell_notional: Mapping[str, PendingSells] | None = None,
        realized_pnl: Decimal = ZERO,
        current_drawdown: Decimal = ZERO,
        account_drawdown: Decimal = ZERO,
        account_exposure: Decimal = ZERO,
    ) -> RiskCheckResult:
        """Run risk checks for a multi-leg options spread.

        The spread is valued at its payoff-graph max loss across all legs
        (collateral at risk, not premium paid — for credit spreads these
        differ): what it reserves while it works and, filled at its limit,
        what its legs count once held (``position_values``). ``max_exposure``
        adds that max loss whole to what is held and reserved, without netting
        it against legs already held, so a fill can only lower the total.
        ``max_position_value`` reads it together with the option legs held on
        its underlying and what working orders on them reserve.
        ``max_positions`` is checked against the OCC slots that would be NEW
        after fill (since vbook stores one position per leg).

        ``pending_sell_qty`` is intentionally omitted — multi-leg is
        open-only (validator rejects close intents).

        The account-wide ``max_symbol_exposure`` concentration cap is not applied
        to spreads (only ``account_drawdown`` is): a spread's per-underlying
        notional is ambiguous (net debit vs. collateral at risk), and spreads are
        defined-risk. Concentration covers single-leg spot orders only.
        """
        underlying = order.underlying
        cost_basis = compute_spread_max_loss(order)
        # The lists match a leg as a single-leg order: an adjusted root (AAPL7) by its ticker.
        list_symbol = symbol_list_key(order.legs[0].symbol)

        # All legs share expiry (validator), so check leg[0].
        # Multi-leg is open-only (validator rejects close intents), so never risk-reducing.
        checks: list[RiskCheckResult] = [
            self._check_symbol_allowed(list_symbol, risk_reducing=False),
            self._check_symbol_not_blocked(list_symbol, risk_reducing=False),
            self._check_max_loss(realized_pnl, risk_reducing=False),
            self._check_max_drawdown(current_drawdown, risk_reducing=False),
            self._check_account_drawdown(account_drawdown, risk_reducing=False),
            self._check_total_exposure(account_exposure, cost_basis, risk_reducing=False),
            self._check_dte_bounds(order.legs[0].symbol, risk_reducing=False),
        ]

        # Unfilled buys on the spread's own legs share their slots with the
        # spread, so legs are "own" symbols.
        pending = self._pending_reservations(
            pending_buy_notional,
            pending_spread_notional,
            {leg.symbol for leg in order.legs},
            virtual_positions,
            pending_sell_notional,
        )
        option_legs = self._option_legs(
            underlying, virtual_positions, pending_buy_notional, pending_spread_notional
        )
        checks.extend(
            self._run_position_checks(
                symbol=underlying,
                qty=Decimal(1),
                risk_reducing=False,
                price=cost_basis,
                new_pos_value=option_legs.held + cost_basis,
                positions=virtual_positions,
                max_positions_check=self._check_max_positions_for_spread(
                    order.legs, virtual_positions, pending
                ),
                pending=pending,
                pending_buy_value=option_legs.working.total,
                option_legs=option_legs,
            )
        )

        return self._evaluate_checks(checks, list_symbol)

    def _check_max_positions_for_spread(
        self,
        legs: list[MultilegLeg],
        positions: list[Position],
        pending: _Reservations,
    ) -> RiskCheckResult:
        """Multi-leg variant: count OCC slots that would be NEW after fill.

        Each leg becomes one vbook position by OCC symbol. The single-symbol
        variant uses the underlying ticker, which never matches an OCC leg.
        ``pending`` counts the symbols unfilled orders will open that aren't
        held yet — each occupies a slot the moment it fills.
        """
        if self.limits.max_positions is None:
            return RiskCheckResult(passed=True, reason="No max_positions limit")
        existing = {p.symbol for p in positions}
        new_symbols = {leg.symbol for leg in legs if leg.symbol not in existing}
        new_count = len(positions) + len(new_symbols) + pending.new_symbols
        if new_count > self.limits.max_positions:
            pending_note = _new_symbols_note(pending)
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Spread would create {len(new_symbols)} new position(s); "
                    f"total would be {new_count}, "
                    f"max_positions is {self.limits.max_positions}{pending_note}"
                ),
                rejection_kind=RejectionKind.MAX_POSITIONS,
            )
        return RiskCheckResult(passed=True, reason="Spread positions within limit")

    def check_contract_order(
        self,
        *,
        ticker: str,
        action: ContractAction,
        side: ContractSide,
        count: Decimal,
        price_dollars: Decimal | None = None,
        virtual_positions: list[Position],
        pending_sell_qty: Decimal = ZERO,
        pending_buy_notional: Mapping[str, Decimal] | None = None,
        pending_spread_notional: Mapping[str, Decimal] | None = None,
        opposite_open_buy_qty: Decimal = ZERO,
        realized_pnl: Decimal = ZERO,
        current_drawdown: Decimal = ZERO,
        account_drawdown: Decimal = ZERO,
        account_exposure: Decimal = ZERO,
        event_ctx: ContractEventContext | None = None,
        series_ticker: str | None = None,
    ) -> RiskCheckResult:
        """Run risk checks for a prediction market contract order.

        Args:
            ticker: Market ticker.
            action: Buy or sell.
            side: Contract side (yes or no).
            count: Number of contracts.
            price_dollars: Price per contract in dollars, between 0 and 1.
            virtual_positions: Strategy's current virtual positions
                (use composite symbols like "TICKER:yes").
            opposite_open_buy_qty: Unfilled qty of the session's open buys of
                the market's other contract.
            realized_pnl: Cumulative realized P&L for the session. Used by
                the max_loss circuit breaker.
            current_drawdown: Current drawdown ratio from the session's P&L
                peak. Used by the max_drawdown circuit breaker.
            event_ctx: Event-grouping inputs for the max_event_exposure check.
                When None, the cap is skipped. Built by the caller via
                ``collect_contract_event_context``.
            series_ticker: Resolved series_ticker for ``ticker``. Required (for
                non-sells) when ``allowed_series`` or ``blocked_series`` is
                configured; the caller resolves it via the broker. Sells exempt.
        """
        is_sell = action == ContractAction.SELL
        checks: list[RiskCheckResult] = [
            self._check_symbol_allowed(ticker, is_sell),
            self._check_symbol_not_blocked(ticker, is_sell),
            self._check_series_allowed(series_ticker, is_sell),
            self._check_series_not_blocked(series_ticker, is_sell),
            self._check_max_loss(realized_pnl, is_sell),
            self._check_max_drawdown(current_drawdown, is_sell),
            self._check_account_drawdown(account_drawdown, is_sell),
        ]

        vbook_sym = vbook_symbol(ticker, side)

        # For NO buys, actual cost per contract is the complement of yes_price
        if side == ContractSide.NO and price_dollars is not None and not is_sell:
            cost_per_contract: Decimal | None = ONE - price_dollars
        else:
            cost_per_contract = price_dollars

        checks.append(
            self._check_total_exposure(
                account_exposure,
                None if cost_per_contract is None else count * cost_per_contract,
                is_sell,
            )
        )
        checks.append(
            self._check_opposite_contract(
                ticker, side, is_sell, virtual_positions, opposite_open_buy_qty
            )
        )
        pending = self._pending_reservations(
            pending_buy_notional, pending_spread_notional, {vbook_sym}, virtual_positions
        )
        pos = self._find_position(vbook_sym, virtual_positions)
        checks.append(
            self._check_sell_qty(
                vbook_sym, count, is_sell, pos.qty if pos else ZERO, pending_sell_qty
            )
        )
        # new_pos_value: cumulative cost basis (contracts)
        if is_sell or cost_per_contract is None:
            new_pos_value = ZERO
        else:
            existing_cost = pos.cost_basis if pos else ZERO
            new_pos_value = existing_cost + count * cost_per_contract

        checks.extend(
            self._run_position_checks(
                symbol=vbook_sym,
                qty=count,
                risk_reducing=is_sell,
                price=cost_per_contract,
                new_pos_value=new_pos_value,
                positions=virtual_positions,
                max_positions_check=self._check_max_positions(
                    vbook_sym, is_sell, virtual_positions, pending
                ),
                pending=pending,
                pending_buy_value=pending.own,
            )
        )

        new_cost = count * cost_per_contract if cost_per_contract is not None else ZERO
        checks.append(
            self._check_max_event_exposure(
                event_ctx=event_ctx,
                new_cost=new_cost,
                risk_reducing=is_sell,
            )
        )

        return self._evaluate_checks(checks, ticker)

    def check_close(
        self,
        symbol: str,
        qty: Decimal,
        is_sell: bool,
        positions: list[Position],
        pending_sells: Mapping[str, Decimal],
    ) -> RiskCheckResult:
        """The checks a close of a whole position runs: no limit, so nothing
        blocks an exit. *pending_sells* leaves out the orders the close cancels."""
        return self._evaluate_checks(
            [self._check_covers_short(symbol, qty, is_sell, positions, pending_sells)], symbol
        )

    @staticmethod
    def _check_covers_short(
        symbol: str,
        qty: Decimal,
        is_sell: bool,
        positions: list[Position],
        pending_sells: Mapping[str, Decimal],
    ) -> RiskCheckResult:
        """A long option can't be sold out from under a short it covers.

        The session's legs count as held less every unfilled sell but a working
        spread's that covers itself, and nothing else unfilled counts as cover: a
        spread's short leg counts as short once its long leg's fill is booked
        first. Buying the short back is never refused.
        """
        if not (is_sell and is_options_symbol(symbol)):
            return RiskCheckResult(passed=True, reason="Not a sale of an option")
        held = {p.symbol: p.qty for p in positions}
        legs = {
            s: held.get(s, ZERO) - pending_sells.get(s, ZERO)
            for s in held.keys() | pending_sells.keys()
        }
        if not sale_uncovers_short(symbol, qty, legs):
            return RiskCheckResult(passed=True, reason="Sale leaves no short less covered")
        shorts = sorted(s for s, q in option_side_legs(symbol, legs).items() if q < ZERO)
        return RiskCheckResult(
            passed=False,
            reason=(
                f"Cannot sell {dec_str(qty)} {symbol} — it covers your short {', '.join(shorts)}. "
                "Buy the short back first (buy_to_close); once that fill shows in your "
                "positions, sell this leg."
            ),
            rejection_kind=RejectionKind.COVERS_SHORT,
        )

    def _check_symbol_restricted(self, symbol: str) -> RiskCheckResult:
        """Account-wide compliance block — the one check with NO risk-reducing
        exemption: sells are rejected too, so a held restricted position is
        only clearable via operator liquidation (which bypasses risk checks).
        """
        if self.portfolio.is_restricted(symbol):
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Symbol {symbol} is restricted account-wide — never tradable, "
                    f"buys and sells alike, including its options. Do not retry or "
                    f"restructure the order. {_BACKSTOP_NOTE}"
                ),
                rejection_kind=RejectionKind.SYMBOL_RESTRICTED,
            )
        return RiskCheckResult(passed=True, reason="Symbol is not restricted")

    def _check_symbol_allowed(self, symbol: str, risk_reducing: bool) -> RiskCheckResult:
        """If an allowlist is set, the symbol (or its underlying) must be on it.

        Risk-reducing orders are exempt — allow/block gates entry, not exit.
        Trapping an exit only prevents risk reduction (e.g. if a user later
        removes a symbol from the allowlist while a position is open).
        """
        if risk_reducing:
            return RiskCheckResult(passed=True, reason="Risk-reducing orders exempt from allowlist")
        if not self._allowed:
            return RiskCheckResult(passed=True, reason="No allowlist configured")
        if symbol_list_key(symbol) in self._allowed:
            return RiskCheckResult(passed=True, reason="Symbol is on allowlist")
        return RiskCheckResult(
            passed=False,
            reason=f"Symbol {symbol} not in allowed list: {self.limits.allowed_symbols}",
            rejection_kind=RejectionKind.SYMBOL_NOT_ALLOWED,
        )

    def _check_symbol_not_blocked(self, symbol: str, risk_reducing: bool) -> RiskCheckResult:
        """Symbol (or its underlying for options) must not be on the blocklist.

        Risk-reducing orders are exempt — see ``_check_symbol_allowed``.
        """
        if risk_reducing:
            return RiskCheckResult(passed=True, reason="Risk-reducing orders exempt from blocklist")
        if symbol_list_key(symbol) in self._blocked:
            return RiskCheckResult(
                passed=False,
                reason=f"Symbol {symbol} is blocked",
                rejection_kind=RejectionKind.SYMBOL_BLOCKED,
            )
        return RiskCheckResult(passed=True, reason="Symbol is not blocked")

    def _check_series_allowed(
        self, series_ticker: str | None, risk_reducing: bool
    ) -> RiskCheckResult:
        """If a series allowlist is set, the market's series must be on it.

        Sells are exempt — prediction positions can only be closed by selling,
        so locking sells would trap positions until settlement.

        When ``series_ticker is None`` for a non-sell with an allowlist set,
        fails closed: we can't safely place the order without resolving the
        series. Callers resolve via ``PredictionBroker.resolve_series_ticker``.
        """
        if risk_reducing or not self._allowed_series:
            return RiskCheckResult(passed=True, reason="Series allowlist not enforced")
        if series_ticker is None:
            return RiskCheckResult(
                passed=False,
                reason="Could not resolve series_ticker for allowlist check",
                rejection_kind=RejectionKind.SERIES_UNRESOLVED,
            )
        if series_ticker.upper() in self._allowed_series:
            return RiskCheckResult(passed=True, reason="Series is on allowlist")
        return RiskCheckResult(
            passed=False,
            reason=(f"Series {series_ticker} not in allowed list: {self.limits.allowed_series}"),
            rejection_kind=RejectionKind.SERIES_NOT_ALLOWED,
        )

    def _check_series_not_blocked(
        self, series_ticker: str | None, risk_reducing: bool
    ) -> RiskCheckResult:
        """Market's series must not be on the blocklist. Sells exempt.

        Fails closed when ``series_ticker is None`` with a blocklist configured.
        """
        if risk_reducing or not self._blocked_series:
            return RiskCheckResult(passed=True, reason="Series blocklist not enforced")
        if series_ticker is None:
            return RiskCheckResult(
                passed=False,
                reason="Could not resolve series_ticker for blocklist check",
                rejection_kind=RejectionKind.SERIES_UNRESOLVED,
            )
        if series_ticker.upper() in self._blocked_series:
            return RiskCheckResult(
                passed=False,
                reason=f"Series {series_ticker} is blocked",
                rejection_kind=RejectionKind.SERIES_BLOCKED,
            )
        return RiskCheckResult(passed=True, reason="Series is not blocked")

    def _check_dte_bounds(self, symbol: str, risk_reducing: bool) -> RiskCheckResult:
        """Reject option orders whose DTE is outside the configured band.

        Risk-reducing orders are exempt — closing an existing position should
        always be allowed regardless of DTE. Non-options symbols are passed through silently.
        """
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders exempt from DTE bounds"
            )
        min_dte = self.limits.min_dte_days
        max_dte = self.limits.max_dte_days
        if min_dte is None and max_dte is None:
            return RiskCheckResult(passed=True, reason="No DTE bounds configured")
        if not is_options_symbol(symbol):
            return RiskCheckResult(passed=True, reason="Non-option symbol")
        _, expiry, _, _ = parse_occ(symbol)
        # OCC expirations are US-market (ET) days — the evening UTC overlap
        # (7pm-midnight ET) would otherwise misstate DTE by one.
        dte = (expiry - datetime.now(ET).date()).days
        if min_dte is not None and dte < min_dte:
            return RiskCheckResult(
                passed=False,
                reason=f"DTE {dte} for {symbol} is below min_dte_days {min_dte}",
                rejection_kind=RejectionKind.DTE_OUT_OF_RANGE,
            )
        if max_dte is not None and dte > max_dte:
            return RiskCheckResult(
                passed=False,
                reason=f"DTE {dte} for {symbol} exceeds max_dte_days {max_dte}",
                rejection_kind=RejectionKind.DTE_OUT_OF_RANGE,
            )
        return RiskCheckResult(passed=True, reason="DTE within bounds")

    def _check_max_drawdown(
        self, current_drawdown: Decimal, risk_reducing: bool
    ) -> RiskCheckResult:
        """Block new entries when current drawdown from peak exceeds max_drawdown."""
        if self.limits.max_drawdown is None:
            return RiskCheckResult(passed=True, reason="No max_drawdown limit")
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders allowed during drawdown limit"
            )
        if self.limits.max_drawdown_breached(current_drawdown):
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Current drawdown {current_drawdown:.2%} has reached "
                    f"max_drawdown {self.limits.max_drawdown:.2%} — "
                    f"new entries blocked"
                ),
                circuit_breaker=True,
                rejection_kind=RejectionKind.MAX_DRAWDOWN,
            )
        return RiskCheckResult(passed=True, reason="Drawdown within limit")

    def _check_max_loss(self, realized_pnl: Decimal, risk_reducing: bool) -> RiskCheckResult:
        """Block new entries when cumulative realized losses exceed max_loss."""
        if self.limits.max_loss is None:
            return RiskCheckResult(passed=True, reason="No max_loss limit")
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders allowed during loss limit"
            )
        if self.limits.max_loss_breached(realized_pnl):
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Session realized loss ${abs(realized_pnl):.2f} "
                    f"has reached max_loss ${self.limits.max_loss:.2f} — "
                    f"new entries blocked"
                ),
                circuit_breaker=True,
                rejection_kind=RejectionKind.MAX_LOSS,
            )
        return RiskCheckResult(passed=True, reason="Realized loss within limit")

    def _check_account_drawdown(
        self, account_drawdown: Decimal, risk_reducing: bool
    ) -> RiskCheckResult:
        """Block new entries when account-wide drawdown reaches the portfolio backstop.

        Account-level — spans every session sharing the broker account.
        Risk-reducing orders are always allowed (recovery path), same as the
        per-session breaker.
        """
        if self.portfolio.max_account_drawdown is None:
            return RiskCheckResult(passed=True, reason="No max_account_drawdown limit")
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders allowed during account drawdown limit"
            )
        if self.portfolio.account_drawdown_breached(account_drawdown):
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Account-wide safety limit: total book drawdown {account_drawdown:.2%} "
                    f"across all strategies has reached the portfolio limit "
                    f"{self.portfolio.max_account_drawdown:.2%}. New entries are paused "
                    f"account-wide; closing positions is allowed. {_BACKSTOP_NOTE}"
                ),
                circuit_breaker=True,
                rejection_kind=RejectionKind.ACCOUNT_DRAWDOWN,
            )
        return RiskCheckResult(passed=True, reason="Account drawdown within limit")

    def _check_total_exposure(
        self, account_exposure: Decimal, added: Decimal | None, risk_reducing: bool
    ) -> RiskCheckResult:
        """Block entries that take what every session holds or has on order past
        ``max_total_exposure``. *added* is None when the order can't be valued."""
        cap = self.portfolio.max_total_exposure
        if cap is None:
            return RiskCheckResult(passed=True, reason="No max_total_exposure limit")
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders allowed during total exposure limit"
            )
        if added is None:
            return RiskCheckResult(
                passed=False,
                reason=(
                    "Cannot evaluate the account-wide capital limit — no price available. "
                    "Use a limit order or retry when market data is available."
                ),
                rejection_kind=RejectionKind.NO_PRICE_AVAILABLE,
            )
        if account_exposure + added > cap:
            room = max(cap - account_exposure, ZERO)
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Account-wide safety limit: ${account_exposure:.2f} is held or on order "
                    f"across all strategies (limit ${cap:.2f}). This order adds "
                    f"${added:.2f}; ${room:.2f} of room is left under the limit. "
                    f"Closing positions is allowed. {_BACKSTOP_NOTE}"
                ),
                rejection_kind=RejectionKind.TOTAL_EXPOSURE,
            )
        return RiskCheckResult(passed=True, reason="Total exposure within limit")

    def _check_symbol_concentration(
        self,
        symbol: str,
        existing_account_notional: Decimal,
        new_notional: Decimal,
        cap: Decimal | None,
        risk_reducing: bool,
        *,
        replaced: Decimal | None = None,
    ) -> RiskCheckResult:
        """Block entries that push account-wide exposure to one underlying past *cap*.

        *existing_account_notional* is the aggregate notional already held in this
        underlying summed across all sessions; *cap* is the pre-resolved dollar
        limit (pct already resolved against account equity by the caller).
        *replaced*: on a replace, the original's reservation within
        *existing_account_notional*; *new_notional* is then the increase.
        Risk-reducing orders are always allowed.
        """
        if cap is None:
            return RiskCheckResult(passed=True, reason="No max_symbol_exposure limit")
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders allowed during concentration limit"
            )
        if new_notional <= ZERO:
            # Buy with no usable price — fail closed (same as the value-based
            # no-price check) rather than letting it slip past the account cap.
            return RiskCheckResult(
                passed=False,
                reason=(
                    "Cannot evaluate the account-wide concentration limit — "
                    "no price available. "
                    "Use a limit order or retry when market data is available."
                ),
                rejection_kind=RejectionKind.NO_PRICE_AVAILABLE,
            )
        if existing_account_notional + new_notional > cap:
            underlying = underlying_symbol(symbol).upper()
            room = max(cap - existing_account_notional, ZERO)
            held, change = f"the account has ${existing_account_notional:.2f}", "This order"
            if replaced is not None:
                held = (
                    f"besides the ${replaced:.2f} this order reserves, the account has "
                    f"${existing_account_notional - replaced:.2f}"
                )
                change = "This change"
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Account-wide safety limit: {held} of {underlying} held or on order "
                    f"across all strategies (limit ${cap:.2f}). {change} adds "
                    f"${new_notional:.2f}; ${room:.2f} of room is left under the limit. "
                    f"Closing positions is allowed. {_BACKSTOP_NOTE}"
                ),
                circuit_breaker=True,
                rejection_kind=RejectionKind.SYMBOL_CONCENTRATION,
            )
        return RiskCheckResult(passed=True, reason="Symbol concentration within limit")

    def _append_no_price_check(
        self, checks: list[RiskCheckResult], risk_reducing: bool, limit_would_price: bool
    ) -> None:
        """Append a failing check when value-based limits exist but no price is available."""
        if risk_reducing:
            return
        has_value_limits = (
            self.limits.max_order_value is not None
            or self.limits.max_position_value is not None
            or self.limits.max_exposure is not None
        )
        if has_value_limits:
            remedy = "Use a limit order or retry" if limit_would_price else "Retry"
            checks.append(
                RiskCheckResult(
                    passed=False,
                    reason=(
                        "Cannot evaluate value-based risk limits — "
                        "no price available. "
                        f"{remedy} when market data is available."
                    ),
                    rejection_kind=RejectionKind.NO_PRICE_AVAILABLE,
                )
            )

    @staticmethod
    def _check_sell_qty(
        symbol: str,
        qty: Decimal,
        is_sell: bool,
        owned_qty: Decimal,
        pending_sell_qty: Decimal = ZERO,
        short_disabled: bool = False,
    ) -> RiskCheckResult:
        """Cannot sell more than *owned_qty* minus pending sells.

        ``short_disabled`` names the policy in the rejection when the order
        would have opened a short that ``allow_short`` could permit.
        """
        if not is_sell:
            return RiskCheckResult(passed=True, reason="Not a sell order")

        available_qty = owned_qty - pending_sell_qty

        if available_qty <= ZERO:
            reason = f"Cannot sell {qty} {symbol} — 0 available"
            if pending_sell_qty > ZERO:
                reason += f" ({owned_qty} held, {pending_sell_qty} pending sell)"
            else:
                reason += f" (no position held){_short_disabled_note(short_disabled)}"
            return RiskCheckResult(
                passed=False, reason=reason, rejection_kind=RejectionKind.SELL_QTY
            )
        if qty > available_qty:
            reason = f"Cannot sell {qty} {symbol} — only {available_qty} available"
            if pending_sell_qty > ZERO:
                reason += f" ({owned_qty} held, {pending_sell_qty} pending sell)"
            return RiskCheckResult(
                passed=False, reason=reason, rejection_kind=RejectionKind.SELL_QTY
            )
        return RiskCheckResult(passed=True, reason="Sell qty within virtual position")

    def _check_max_order_value(
        self, qty: Decimal, price: Decimal, risk_reducing: bool
    ) -> RiskCheckResult:
        """Single order must not exceed max_order_value (entries only)."""
        if risk_reducing:
            return RiskCheckResult(
                passed=True, reason="Risk-reducing orders not subject to order value limit"
            )
        if self.limits.max_order_value is None:
            return RiskCheckResult(passed=True, reason="No max_order_value limit")

        order_value = qty * price
        if order_value > self.limits.max_order_value:
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Order value ${order_value:.2f} exceeds "
                    f"max_order_value ${self.limits.max_order_value:.2f}"
                ),
                rejection_kind=RejectionKind.MAX_ORDER_VALUE,
            )
        return RiskCheckResult(passed=True, reason="Order value within limit")

    def _check_max_position_value(
        self,
        symbol: str,
        new_position_value: Decimal,
        risk_reducing: bool,
        pending_buy_value: Decimal = ZERO,
        option_legs: _OptionLegs | None = None,
    ) -> RiskCheckResult:
        """Resulting position value must not exceed max_position_value.

        Callers pre-compute *new_position_value* because the formula differs
        by asset class (mark-to-market for equities, cumulative cost for contracts).
        ``pending_buy_value`` adds the symbol's unfilled buys — committed capital
        that becomes position value on fill. For an option order, the position is
        ``option_legs``: *new_position_value* is what they hold plus the order, and
        ``pending_buy_value`` what their working orders reserve.
        """
        if self.limits.max_position_value is None:
            return RiskCheckResult(passed=True, reason="No max_position_value limit")
        if risk_reducing:
            return RiskCheckResult(passed=True, reason="Risk-reducing orders reduce position")

        projected = new_position_value + pending_buy_value
        if projected > self.limits.max_position_value:
            position, note = symbol, _unfilled_buys_note(pending_buy_value)
            if option_legs is not None:
                order_value = new_position_value - option_legs.held
                position = (
                    f"{option_legs.underlying} options, ${option_legs.held:.2f} held and "
                    f"${order_value:.2f} for this order,"
                )
                note = _reserved_note(option_legs.working)
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Position value ${projected:.2f} for {position} would exceed "
                    f"max_position_value ${self.limits.max_position_value:.2f}{note}"
                ),
                rejection_kind=RejectionKind.MAX_POSITION_VALUE,
            )
        return RiskCheckResult(passed=True, reason="Position value within limit")

    def _check_max_exposure(
        self,
        qty: Decimal,
        price: Decimal,
        risk_reducing: bool,
        positions: list[Position],
        pending: _Reservations,
    ) -> RiskCheckResult:
        """Total invested capital must not exceed max_exposure.

        Positions count at entry cost basis (shorts at entry notional), not
        mark-to-market — this bounds committed capital, not current risk. Option
        legs count as ``position_values`` groups them, at their max loss.
        ``pending`` adds what the session's unfilled orders reserve: capital
        already committed that becomes exposure on fill.
        """
        if self.limits.max_exposure is None:
            return RiskCheckResult(passed=True, reason="No max_exposure limit")
        if risk_reducing:
            return RiskCheckResult(passed=True, reason="Risk-reducing orders reduce exposure")

        total_invested = sum(position_values(positions), ZERO)
        order_cost = qty * price
        new_exposure = total_invested + pending.total + order_cost

        if new_exposure > self.limits.max_exposure:
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Total exposure ${new_exposure:.2f} would exceed "
                    f"max_exposure ${self.limits.max_exposure:.2f}{_reserved_note(pending)}"
                ),
                rejection_kind=RejectionKind.MAX_EXPOSURE,
            )
        return RiskCheckResult(passed=True, reason="Exposure within limit")

    def _check_max_event_exposure(
        self,
        *,
        event_ctx: ContractEventContext | None,
        new_cost: Decimal,
        risk_reducing: bool,
    ) -> RiskCheckResult:
        """Cap committed capital across positions sharing a prediction-market event_ticker.

        ``event_ctx`` carries pre-aggregated filled-cost and pending-buy-notional
        for the new order's event. Sells exempt.
        """
        if self.limits.max_event_exposure is None or event_ctx is None or risk_reducing:
            return RiskCheckResult(passed=True, reason="No event-exposure limit")

        filled = event_ctx.same_event_filled_cost
        pending = event_ctx.same_event_pending_buy_notional
        new_exposure = filled + pending + new_cost
        if new_exposure > self.limits.max_event_exposure:
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Event {event_ctx.event_ticker} exposure ${new_exposure:.2f} would exceed "
                    f"max_event_exposure ${self.limits.max_event_exposure:.2f} "
                    f"(filled ${filled:.2f} "
                    f"+ pending buys ${pending:.2f} "
                    f"+ this order ${new_cost:.2f})"
                ),
                rejection_kind=RejectionKind.EVENT_EXPOSURE,
            )
        return RiskCheckResult(passed=True, reason="Event exposure within limit")

    def _check_max_positions(
        self,
        symbol: str,
        risk_reducing: bool,
        positions: list[Position],
        pending: _Reservations,
    ) -> RiskCheckResult:
        """Cannot exceed max number of open positions.

        ``pending`` counts the symbols unfilled orders will open that aren't
        held yet — each occupies a slot the moment it fills.
        """
        if self.limits.max_positions is None:
            return RiskCheckResult(passed=True, reason="No max_positions limit")
        if risk_reducing:
            return RiskCheckResult(passed=True, reason="Risk-reducing orders reduce positions")

        # Only count if this would be a NEW position
        already_has = any(p.symbol == symbol for p in positions)
        if already_has:
            return RiskCheckResult(passed=True, reason="Adding to existing position")

        occupied = len(positions) + pending.new_symbols
        if occupied >= self.limits.max_positions:
            pending_note = _new_symbols_note(pending)
            return RiskCheckResult(
                passed=False,
                reason=(
                    f"Already at {occupied} positions{pending_note} — "
                    f"max_positions is {self.limits.max_positions}"
                ),
                rejection_kind=RejectionKind.MAX_POSITIONS,
            )
        return RiskCheckResult(passed=True, reason="Position count within limit")
