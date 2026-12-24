"""The cycle prompt: the user prompt each cycle renders from live state, the
previous report, and the agent's memory. The system prompt is in ``system_rules``.

``build_cycle_prompt`` is the entry point. It renders ``## header`` sections in
this order, leaving out any with nothing to say:
  1. where the session stands: resume, session context, messages, early wake,
     unfinished attempts, the previous report, fills, the sleep window
  2. the outside market: clock, broad market, macro, catalysts, the universe
  3. the cycle-start hook's output
  4. the book: account and risk, performance, portfolio, holdings' technicals,
     the order journal
  5. memory: the latest review, running memory, notes
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from zoneinfo import ZoneInfo

import structlog

from printer.agents.sleep.watcher_spec import (
    FAST_PATH_CHECK_SECONDS,
    ScriptSkip,
    WatcherSleepSummary,
    WatcherTriggerContext,
    WatchScriptSummary,
)
from printer.config import RiskLimits
from printer.core.risk import compute_risk_utilization
from printer.harnesses.models import CycleReport
from printer.prompts.macro_backdrop import format_macro_snapshot, month_abbr
from printer.prompts.order_lines import (
    fill_progress,
    format_order_line,
    is_prediction_symbol,
    order_journal_line,
    price_text,
)
from printer.support.text import truncate
from printer.support.types import AgentErrorType, MarketType, OptionType
from printer.support.utils import (
    DATETIME_FORMAT_FULL,
    ZERO,
    floor_dollars,
    format_age,
    format_duration,
    is_crypto_symbol,
    is_options_symbol,
    parse_occ,
    pluralize,
    share_price,
    symbol_list_key,
)
from printer.tracking.models import (
    AgentNote,
    FillEvent,
    MessageSource,
    OperatorMessage,
    OrderLog,
)
from printer.trading.fundamentals import (
    EarningsEvent,
    EconomicEvent,
    calendar_released,
    parse_calendar_date,
)
from printer.trading.macro import (
    MacroSnapshot,
)
from printer.trading.market_structure import (
    MAX_POSITION_TECH,
    SymbolTechSnapshot,
    tech_eligible_underlyings,
)
from printer.trading.models import (
    FILLED_ORDER_STATUSES,
    FINAL_ORDER_STATUSES,
    ActiveStock,
    Bar,
    MarketClock,
    MarketMover,
    MarketSession,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    Position,
    StrategyAccount,
    no_quote_note,
)
from printer.trading.technicals import TechnicalSnapshot
from printer.trading.world_news import WorldHeadline

logger = structlog.get_logger()

_NOTE_SEPARATOR = "\n\n---\n\n"
_MAX_SLEEP_WINDOW_CHARS = 2000
# Earnings lines shown in Upcoming Catalysts — a large allowed_symbols list
# would otherwise flood the section.
_MAX_EARNINGS_LINES = 20


@dataclass(frozen=True)
class PositionSleepSummary:
    """Price movement for a single position during the sleep window."""

    symbol: str
    sleep_open: Decimal
    sleep_close: Decimal
    sleep_high: Decimal
    sleep_low: Decimal
    change: Decimal  # fraction, sleep open to close
    volume: Decimal
    covered_from: datetime | None = None
    """Where the data starts when it covers only the window's tail; None for all of it."""


@dataclass(frozen=True)
class SleepWindowContext:
    """Aggregated context about what happened while the agent slept."""

    sleep_started_at: datetime
    sleep_ended_at: datetime
    sleep_duration_seconds: int
    capped: bool
    position_summaries: list[PositionSleepSummary]
    index_summary: PositionSleepSummary | None
    news_headlines: list[str]
    # A failed fetch left that part with nothing to show: it renders a marker,
    # not a quiet window.
    prices_unavailable: bool = False
    news_unavailable: bool = False


@dataclass(frozen=True)
class MarketOverview:
    """Broad market conditions snapshot injected at cycle start."""

    index_snapshots: list[MarketSnapshot]
    cross_asset_snapshots: list[MarketSnapshot]
    gainers: list[MarketMover]
    losers: list[MarketMover]
    most_active: list[ActiveStock]


@dataclass(frozen=True)
class UniverseEnrichment:
    """Snapshots and news for a strategy's allowed-symbol universe."""

    snapshots: list[MarketSnapshot]
    news: list[NewsArticle]


# How far ahead the catalyst scan looks. Named in the rendered section, so an
# empty result reads as "nothing within the window" rather than "not fetched".
CATALYST_WINDOW_DAYS = 2


@dataclass(frozen=True)
class UpcomingCatalysts:
    """Upcoming earnings and economic events for prompt injection."""

    earnings: list[EarningsEvent]
    economic: list[EconomicEvent]
    # That calendar's fetch failed: it renders a marker, not "nothing scheduled".
    earnings_unavailable: bool = False
    economic_unavailable: bool = False


def _freshness(dt: datetime | None, template: str) -> str:
    """Render *template* (with an ``{age}`` field) as a freshness note.

    Fresh snapshots (the common case — the cycle fetches at its start)
    read "now" rather than "0s ago"; only a meaningfully stale snapshot (a
    cached snapshot served on an early wake within the cache TTL) shows an
    elapsed age like "4m ago".
    """
    if dt is None:
        return ""
    now = datetime.now(UTC)
    age = "now" if (now - dt).total_seconds() < 60 else format_age(dt, now)
    return template.format(age=age)


_MAX_ENRICHMENT_CHARS = 2000


def format_universe_enrichment(
    enrichment: UniverseEnrichment, *, regular_open: bool | None = None
) -> str:
    """Format pre-fetched universe data into a compact prompt section.

    ``regular_open``: the equity clock's regular-session state, None when unknown.
    """
    now = datetime.now(UTC)
    news = enrichment.news
    lines: list[str] = []

    for snap in enrichment.snapshots:
        parts: list[str] = []
        price = snap.latest_trade_price
        if price is not None:
            spread = ""
            if snap.bid_price is not None and snap.ask_price is not None:
                spread = f" (bid ${snap.bid_price:,.2f} / ask ${snap.ask_price:,.2f})"
            parts.append(f"${price:,.2f}{spread}")
        db = snap.daily_bar
        frame: _DailyFrame | None = None
        if db is not None:
            frame = _daily_frame(snap.symbol, db, price, now, regular_open)
            if frame.vs_close is not None:
                parts.append(f"{float(frame.vs_close):+.2%} vs {frame.close_ref} ${db.close:,.2f}")
            pct = _calc_change(snap)
            change = f" {float(pct):+.2%}" if pct is not None else ""
            ohl = f"O ${db.open:,.2f} H ${db.high:,.2f} L ${db.low:,.2f}"
            parts.append(f"{frame.day or 'Day'}: {ohl}{change}")
        # The day-before close is the reference for the current bar's change; once
        # the bar is a prior session's, its own close (shown above) is the one that matters.
        prev = snap.previous_daily_bar
        if prev is not None and prev.close and (frame is None or frame.day is None):
            parts.append(f"Prev close: ${prev.close:,.2f}")

        if parts:
            lines.append(f"{snap.symbol}: {' | '.join(parts)}")

    # News headlines
    if news:
        lines.append("")
        lines.append("Per-symbol news (sample — search for more):")
        for article in news:
            age = format_age(article.created_at, now)
            lines.append(f"- {article.headline} ({age})")

    result = "\n".join(lines)

    # Trim to budget — drop news first, then trailing snapshots
    if len(result) > _MAX_ENRICHMENT_CHARS and news:
        # Rebuild without news (also drop the empty separator line before headlines)
        result = "\n".join(
            line
            for line in lines
            if line and not line.startswith("- ") and not line.startswith("Per-symbol news")
        )
    if len(result) > _MAX_ENRICHMENT_CHARS:
        result = result[:_MAX_ENRICHMENT_CHARS].rsplit("\n", 1)[0]

    return result


def _format_previous_report(
    report: CycleReport,
    previous_orders: list[OrderLog] | None = None,
) -> str:
    """Format a CycleReport into compact context for the next cycle."""
    sections: list[str] = []

    if report.summary:
        sections.append(f"Summary: {report.summary}")
    if report.next_cycle_plan:
        sections.append(f"Plan you set last cycle (a starting point): {report.next_cycle_plan}")
    if previous_orders:
        order_lines = [f"  {format_order_line(t)}" for t in previous_orders]
        sections.append("Orders placed:\n" + "\n".join(order_lines))

    return "\n".join(sections)


# Session note shown when the current session isn't regular hours — clarifies that
# a "CLOSED" regular status can still be a tradeable extended/overnight session, and
# flags when prices are last-session marks rather than live.
_SESSION_NOTES: dict[MarketSession, str] = {
    MarketSession.PRE_MARKET: (
        "Pre-market (4:00-9:30am ET) — extended-hours pricing, thin with wide spreads"
    ),
    MarketSession.AFTER_HOURS: (
        "After-hours (4:00-8:00pm ET) — extended-hours pricing, thin with wide spreads"
    ),
    MarketSession.OVERNIGHT: (
        "Overnight (8:00pm-4:00am ET) — thin liquidity, wide spreads. Marks/snapshots "
        "shown are the prior session's close; quotes are live"
    ),
    MarketSession.CLOSED: "Closed — prices shown are last-session marks, not live",
}


def _format_clock_time(at: datetime, now: datetime) -> str:
    """*at* as a time of day when it falls on *now*'s date, else with its date."""
    return at.strftime("%H:%M %Z" if at.date() == now.date() else DATETIME_FORMAT_FULL)


def _format_market_clock(clock: MarketClock) -> str:
    """Format market clock into a compact prompt section.

    ``status`` is the regular session (the broker clock only knows regular hours).
    ``clock.session`` (when set) names the live US-equity session, so an extended or
    overnight session isn't masked by a regular-hours "CLOSED".
    """
    now = clock.timestamp.strftime(DATETIME_FORMAT_FULL)
    status = "OPEN" if clock.is_open else "CLOSED"
    target = clock.next_close if clock.is_open else clock.next_open
    label = "Closes" if clock.is_open else "Opens"
    # Weekend/holiday gaps (next open days out) aren't masked by a bare time-of-day.
    detail = _format_clock_time(target, clock.timestamp)
    line = f"Now: {now} | Regular session: {status} | {label}: {detail}"
    if clock.session is not None and clock.session is not MarketSession.REGULAR:
        line += f"\nSession: {_SESSION_NOTES[clock.session]}"
    return line


def _format_account(account: StrategyAccount, positions: list[Position]) -> str:
    """Format account summary into a compact prompt section."""
    parts: list[str] = []
    if account.equity is not None:
        parts.append(f"Equity: ${account.equity:,.2f}")
    if account.buying_power is not None:
        parts.append(f"Buying Power: ${account.buying_power:,.2f}")
    basis = (
        "cost basis, spreads at max loss"
        if any(is_options_symbol(p.symbol) for p in positions)
        else "cost basis"
    )
    parts.append(f"Invested ({basis}): ${account.invested:,.2f}")
    parts.append(f"P&L: ${account.total_pnl:+,.2f} (realized ${account.realized_pnl:+,.2f})")
    if account.capital_allocation is not None:
        parts.append(f"Capital Allocation: ${account.capital_allocation:,.2f}")
    if note := no_quote_note(positions):
        parts.append(note)
    return " | ".join(parts)


def _format_risk_utilization(
    limits: RiskLimits,
    positions: list[Position],
    realized_pnl: Decimal,
    current_drawdown: Decimal,
) -> str:
    """Format risk utilization as compact text."""
    labels = {
        "max_loss": "Realized Loss",
        "max_exposure": "Total Exposure",
        "max_positions": "Positions",
        "max_position_value": "Largest Position",
        "max_drawdown": "Drawdown",
    }
    rows: list[str] = []
    for u in compute_risk_utilization(limits, positions, realized_pnl, current_drawdown):
        if u.limit is None:
            continue
        label = labels.get(u.field, u.field.replace("_", " ").title())
        match u.kind:
            case "money":
                current, limit = floor_dollars(u.current), floor_dollars(u.limit)
                rows.append(f"- {label}: {current} / {limit} ({u.pct:.0f}%)")
            case "pct":
                rows.append(f"- {label}: {u.current:.1%} / {u.limit:.1%} ({u.pct:.0f}%)")
            case "count":
                rows.append(f"- {label}: {int(u.current)} / {int(u.limit)} ({u.pct:.0f}%)")
            case _:
                raise ValueError(f"Unhandled utilization kind: {u.kind}")
    return "\n".join(rows)


def _format_account_and_risk(
    account: StrategyAccount, positions: list[Position], risk_util: str
) -> str:
    """Account summary with risk utilization appended under one header.

    Equity/PnL and the limits they're measured against read together so the
    agent doesn't cross-reference two sections. *risk_util* is empty when no
    limits are configured, in which case only the account line renders.
    """
    text = _format_account(account, positions)
    if risk_util:
        text += f"\n\nRisk utilization:\n{risk_util}"
    return text


def _note_block(key: str, age: str, content: str) -> str:
    return f"### {key} ({age})\n<note>\n{content}\n</note>"


def format_notes(notes: list[AgentNote], *, now: datetime, budget_chars: int | None = None) -> str:
    """Format agent notes into a prompt section. Every note renders in full.

    With *budget_chars*, a leading header states the corpus size against the
    budget so the owner can plan writes. Over budget (possible only for a
    store written before a budget was lowered — saves that grow the total are
    refused), the header says so and an operator warning is logged; nothing
    is trimmed. Read-only renders pass no budget and get no header.
    """
    if not notes:
        return "No notes yet."

    body = _NOTE_SEPARATOR.join(
        _note_block(note.key, format_age(note.updated_at, now), note.content) for note in notes
    )
    if budget_chars is None:
        return body

    total = sum(len(note.content) for note in notes)
    header = f"_({pluralize(len(notes), 'note')} · {total:,} of {budget_chars:,} chars"
    if total > budget_chars:
        header += (
            " — over budget: only saves that shrink the total are accepted until you're under it"
        )
        logger.warning(
            "notes_over_budget", notes=len(notes), total_chars=total, budget=budget_chars
        )
    return f"{header}.)_\n\n{body}"


def format_operator_messages(messages: list[OperatorMessage], *, now: datetime) -> str:
    """Format unacknowledged messages for prompt injection.

    Human operator messages and system notices render under separate headers so
    platform-generated text is never attributed to the human operator.
    """
    if not messages:
        return ""
    groups: list[tuple[list[OperatorMessage], list[str]]] = [
        (
            [m for m in messages if m.source != MessageSource.SYSTEM],
            [
                "You have unread messages from your operator (the human overseeing this session).",
                "Read carefully and adjust your behavior accordingly.\n",
            ],
        ),
        (
            [m for m in messages if m.source == MessageSource.SYSTEM],
            [
                (
                    "System notices — automatic platform updates about your account "
                    "(not from your operator):\n"
                )
            ],
        ),
    ]
    lines: list[str] = []
    for msgs, header in groups:
        if not msgs:
            continue
        if lines:
            lines.append("")
        lines += header
        for msg in msgs:
            lines += [f"### {format_age(msg.created_at, now)}", msg.message, ""]
    return "\n".join(lines).rstrip()


def _position_unit(symbol: str) -> str:
    """Infer the unit label from a position's symbol format."""
    from printer.brokers import classify_symbol

    market = classify_symbol(symbol)
    if market == MarketType.PREDICTION:  # TICKER:yes, TICKER:no
        return "contracts"
    if market == MarketType.OPTIONS:  # OCC: SPY250127C00608000
        return "contracts"
    if is_crypto_symbol(symbol):  # Crypto pairs: BTC/USD
        return "coins"
    return "shares"


def _format_prediction_timing(p: Position, now: datetime) -> str:
    """Render a prediction position's trading-close / resolution countdown.

    Empty for stocks/crypto/options (no ``close_time``). Shows the absolute
    timestamp plus a relative countdown, and surfaces ``expected_expiration_time``
    only when it differs from ``close_time`` (trading often halts before the
    outcome resolves).
    """
    if p.close_time is None and p.expected_expiration_time is None:
        return ""

    def _rel(when: datetime, past: str) -> str:
        secs = int((when - now).total_seconds())
        return past if secs <= 0 else f"in {_precise_countdown(secs)}"

    parts: list[str] = []
    if p.close_time is not None:
        parts.append(f"closes {_fmt_utc_minute(p.close_time)} ({_rel(p.close_time, 'closed')})")
    exp = p.expected_expiration_time
    if exp is not None and exp != p.close_time:
        parts.append(f"resolves {_fmt_utc_minute(exp)} ({_rel(exp, 'resolved')})")
    if p.can_close_early:
        parts.append("can settle early on trigger")
    return " | " + ", ".join(parts)


def _fmt_utc_minute(when: datetime) -> str:
    return when.astimezone(UTC).strftime("%Y-%m-%d %H:%MZ")


def _precise_countdown(seconds: int) -> str:
    """Hour-precise countdown for resolution timing — keeps days *and* hours so
    a ~36h window doesn't collapse to a bare '1d' the agent could misread.
    """
    if seconds < 3600:
        return f"{max(seconds, 0) // 60}m"
    hours = seconds // 3600
    if hours < 24:
        return f"{hours}h {(seconds % 3600) // 60}m"
    return f"{hours // 24}d {hours % 24}h"


def _one_line(text: str) -> str:
    """Collapse whitespace so agent-supplied free text can't forge prompt lines."""
    return " ".join(text.split())


# Vetoed watcher proposals rendered on natural wake: bound each reason and show
# only the most recent few — the count stays honest to the full total.
_VETOED_FIRES_SHOWN = 3
_VETO_REASON_CLIP = 160
_FAST_PATH_WATCHES_CLIP = 450
_SCRIPT_NAME_CLIP = 100
_SCRIPT_ERROR_CLIP = 300

# Why a named watch script didn't run, as the agent reads it.
_SCRIPT_SKIPPED: Mapping[ScriptSkip, str] = {
    "no_scripts": "this deployment runs no scripts",
    "outside_workspace": "name a file inside your workspace",
}


# Orders that died without executing — their stated claims never took effect.
_DEAD_UNFILLED_STATUSES = FINAL_ORDER_STATUSES - FILLED_ORDER_STATUSES


def _invalidation_by_symbol(orders: list[OrderLog]) -> dict[str, OrderLog]:
    """Per symbol, the newest order carrying invalidation text that executed or
    is still working."""
    result: dict[str, OrderLog] = {}
    for o in sorted(orders, key=lambda o: o.created_at):
        if not o.invalidation:
            continue
        if o.filled_qty <= ZERO and o.status in _DEAD_UNFILLED_STATUSES:
            continue
        result[o.symbol] = o
    return result


def _invalidation_line(order: OrderLog) -> str:
    """The order's invalidation text, labelled with the order's side, quantity,
    placement date and status."""
    if order.invalidation is None:
        raise ValueError(f"Order {order.order_id} carries no invalidation text")
    # A filled notional order can sit a hair under its derived quantity.
    partial = "" if order.status in FILLED_ORDER_STATUSES else fill_progress(order, with_avg=False)
    return (
        f"  invalidation ({order.side.value.upper()} {order.qty}, "
        f"placed {order.created_at.astimezone(UTC):%Y-%m-%d}, {order.status}{partial}): "
        f'"{_one_line(order.invalidation)}"'
    )


def _format_positions(
    positions: list[Position],
    pending_sells_by_symbol: Mapping[str, Decimal] | None = None,
    option_greeks: Mapping[str, OptionSnapshot] | None = None,
    invalidations: Mapping[str, OrderLog] | None = None,
) -> str:
    """Format positions into a compact prompt section.

    When ``pending_sells_by_symbol`` carries a nonzero entry for a long
    position's symbol, the line gets a ``sellable: …`` annotation that
    exposes the remaining sell capacity (held minus pending sells).  The
    same aggregate is what the risk check enforces, so surfacing it here
    lets the agent see available capacity without mentally summing the
    order list.

    When ``option_greeks`` carries an entry for an option position's OCC
    symbol, a per-contract IV/Greeks/quote sub-line is appended (these are
    per-contract, so they render inline rather than in a deduped section).

    Underlying technical structure is rendered separately by
    :func:`_format_holdings_tech` so it isn't duplicated across legs.
    """
    if not positions:
        return "No open positions."
    greeks = option_greeks or {}
    pending_sells = pending_sells_by_symbol or {}
    now = datetime.now(UTC)
    # OCC expirations are ET — compute DTE in ET so an expiring-today contract
    # doesn't read "DTE -1" during the evening UTC overlap window.
    today = now.astimezone(ZoneInfo("America/New_York")).date()

    lines: list[str] = []
    for p in positions:
        unit = _position_unit(p.symbol)
        pnl_str = ""
        if p.unrealized_pnl is not None and p.unrealized_pnl_pct is not None:
            pnl_str = f" | P&L: ${p.unrealized_pnl:+,.2f} ({p.unrealized_pnl_pct:+.2f}%)"
        price_str = (
            " (no quote)"
            if p.current_price is None
            else f" (now {price_text(p.symbol, p.current_price)})"
        )
        held_str = ""
        if p.opened_at is not None:
            held_secs = int((now - p.opened_at).total_seconds())
            held_str = f" | held {format_duration(held_secs, suffix='')}"
        capacity_str = ""
        pending = pending_sells.get(p.symbol, ZERO)
        if pending > ZERO and p.qty > ZERO:
            sellable = p.qty - pending
            if sellable < ZERO:
                sellable = ZERO
            capacity_str = f" | sellable: {sellable} (held {p.qty}, pending sell {pending})"
        # Surface parsed OCC metadata so the agent doesn't need a separate tool call.
        occ_str = ""
        if is_options_symbol(p.symbol):
            underlying, expiry, opt_type, strike = parse_occ(p.symbol)
            dte = (expiry - today).days
            short_type = "C" if opt_type is OptionType.CALL else "P"
            occ_str = (
                f" | {underlying} ${strike:g}{short_type} exp {expiry.isoformat()} (DTE {dte})"
            )
        # Prediction-market timing: trading close, and (if it differs) when the
        # outcome resolves — so the agent reads a countdown instead of inferring
        # the date from a calendar.
        timing_str = _format_prediction_timing(p, now)
        short_str = " (short)" if p.qty < ZERO else ""
        lines.append(
            f"- {p.symbol}: {p.qty} {unit}{short_str} @ {price_text(p.symbol, p.avg_entry_price)}"
            f"{price_str}{pnl_str}{held_str}{capacity_str}{occ_str}{timing_str}"
        )
        # Labelled with its order: the newest text may be an exit's or a closed leg's.
        invalidation_order = (invalidations or {}).get(p.symbol)
        if invalidation_order is not None:
            lines.append(_invalidation_line(invalidation_order))
        osnap = greeks.get(p.symbol)
        if osnap is not None:
            gline = _format_option_greeks(osnap)
            if gline is not None:
                lines.append(gline)
    return "\n".join(lines)


def _open_order_price_info(o: OrderLog) -> str:
    """Price params for an open order. OrderLog stores per-position-unit prices
    (x100 for options) — convert back to the broker-quoted per-share value the
    agent placed the order in. For trailing stops the live trigger is in
    stop_price; trail_percent is the trailing band."""
    info = ""
    limit_disp = share_price(o.symbol, o.limit_price)
    stop_disp = share_price(o.symbol, o.stop_price)
    if limit_disp is not None:
        label = "yes" if is_prediction_symbol(o.symbol) else "limit"
        info += f" {label}={price_text(o.symbol, limit_disp)}"
    if stop_disp is not None:
        info += f" stop=${stop_disp:,.2f}"
    if o.trail_percent is not None:
        info += f" trail={o.trail_percent}%"
    return info


def _format_open_orders(orders: list[OrderLog]) -> str:
    """Format the session's open orders into a compact prompt section.

    Sourced from the reconciled local book, not the broker's ``status="open"``
    filter — that filter drops bracket/OCO legs at Alpaca status ``held``,
    which are armed broker-side, so every armed protective stop was invisible
    here while the get_orders tool (same non-terminal filter) returned it.
    """
    if not orders:
        return "No open orders."
    now = datetime.now(UTC)
    ids = {o.order_id for o in orders}
    legs_by_parent: dict[str, list[OrderLog]] = {}
    roots: list[OrderLog] = []
    for o in orders:
        # Nest a leg only when its parent is in this listing; legs of a filled
        # (terminal) parent stand alone.
        if o.parent_order_id and o.parent_order_id in ids:
            legs_by_parent.setdefault(o.parent_order_id, []).append(o)
        else:
            roots.append(o)

    lines: list[str] = []
    for o in roots:
        price_info = _open_order_price_info(o)
        # TIF is unknown on rows recorded before it was tracked — omit, never guess.
        tif = f", {o.time_in_force.upper()}" if o.time_in_force else ""
        if o.extended_hours:
            tif += ", ext-hours"
        class_info = f" [{o.order_class}]" if o.order_class != "simple" else ""
        partial = fill_progress(o, with_avg=True)
        age = f" · {format_age(o.created_at, now)}"
        lines.append(
            f"- {o.side.value.upper()} {o.qty} {o.symbol} "
            f"({o.order_type}{price_info}{tif}){class_info} — {o.status}{partial}"
            f"{age} · id {o.order_id}"
        )
        for leg in legs_by_parent.get(o.order_id, []):
            leg_partial = fill_progress(leg, with_avg=True)
            lines.append(
                f"  └ {leg.side.value.upper()} {leg.qty} "
                f"({leg.order_type}{_open_order_price_info(leg)}) — {leg.status}{leg_partial}"
            )
    return "\n".join(lines)


_MAX_ORDER_JOURNAL_CHARS = 1500


def format_order_journal(orders: list[OrderLog], limit: int = 15) -> str:
    """Format session order history into a compact prompt section.

    Most recent orders first, capped at *limit* entries and
    *_MAX_ORDER_JOURNAL_CHARS* total characters.
    """
    if not orders:
        return "No orders this session."

    now = datetime.now(UTC)
    recent = sorted(orders, key=lambda t: t.created_at, reverse=True)[:limit]
    lines: list[str] = []
    total = 0
    shown = 0
    for t in recent:
        line = order_journal_line(t, now)
        total += len(line) + 1  # +1 for newline
        if total > _MAX_ORDER_JOURNAL_CHARS:
            break
        lines.append(line)
        shown += 1

    if shown < len(orders):
        lines.append(f"_(showing {shown} most recent of {len(orders)} total orders)_")

    return "\n".join(lines)


_MAX_RECENT_FILLS = 15


def _format_recent_fills(fills: list[FillEvent]) -> str:
    """Format fill events that occurred since the last cycle."""
    if not fills:
        return ""

    lines: list[str] = []
    for f in fills[:_MAX_RECENT_FILLS]:
        # Stored per-position-unit; render per-share for prompt parity.
        fill_disp = share_price(f.symbol, f.fill_price)
        limit_disp = share_price(f.symbol, f.limit_price)
        price_str = f" @ {price_text(f.symbol, fill_disp)}"
        yes = "yes=" if is_prediction_symbol(f.symbol) else "@ "
        limit_str = (
            f" (limit {yes}{price_text(f.symbol, limit_disp)})" if limit_disp is not None else ""
        )
        if f.total_filled_qty >= f.total_qty:
            lines.append(
                f"- {f.symbol}: {f.side.upper()} {f.total_qty} filled{price_str}{limit_str}"
            )
        else:
            lines.append(
                f"- {f.symbol}: {f.side.upper()} {f.total_filled_qty}/{f.total_qty} "
                f"partially filled{price_str}{limit_str}"
            )

    remaining = len(fills) - _MAX_RECENT_FILLS
    if remaining > 0:
        lines.append(f"_({remaining} more fills — use get_fill_history for full details)_")

    return "\n".join(lines)


def _format_vol(v: Decimal) -> str:
    """Compact volume: 2.1M, 523K, 42, or 0.01054 for fractional crypto."""
    f = float(v)
    if f >= 1_000_000:
        return f"{f / 1_000_000:.1f}M"
    if f >= 1_000:
        return f"{f / 1_000:.0f}K"
    if f >= 1:
        return str(int(f))
    if f > 0:
        return f"{f:.4g}"
    return "0"


def _format_sleep_window(ctx: SleepWindowContext) -> str:
    """Format the 'While You Were Away' sleep summary."""
    dur = format_duration(ctx.sleep_duration_seconds, suffix="")
    start_str = ctx.sleep_started_at.strftime("%H:%M")
    end_str = ctx.sleep_ended_at.strftime("%H:%M UTC")
    if ctx.capped:
        header = f"Slept {dur} (last 24h shown, {start_str}-{end_str})"
    else:
        header = f"Slept {dur} ({start_str}-{end_str})"

    footer = "\nQuick overview only - research further for full picture."

    # Index line
    index_line = ""
    if ctx.prices_unavailable:
        index_line = f"\nPrices: {_UNAVAILABLE_NOTE}"
    elif ctx.index_summary is not None:
        ix = ctx.index_summary
        index_line = (
            f"\nMarket ({ix.symbol}): {float(ix.change):+.1%}"
            f" (H ${ix.sleep_high:,.2f} / L ${ix.sleep_low:,.2f})"
        )

    # Position lines — sorted by biggest movers first
    sorted_positions = sorted(ctx.position_summaries, key=lambda p: abs(p.change), reverse=True)
    pos_lines = [
        f"  {p.symbol}: {float(p.change):+.1%}"
        f"{f' since {p.covered_from:%H:%M}' if p.covered_from else ''}"
        f" (H ${p.sleep_high:,.2f} / L ${p.sleep_low:,.2f})"
        f" vol {_format_vol(p.volume)}"
        for p in sorted_positions
    ]

    # News lines
    news_lines = [f"  {h}" for h in ctx.news_headlines]

    # Assemble with budget enforcement
    budget = _MAX_SLEEP_WINDOW_CHARS
    reserved = len(header) + len(footer) + len(index_line) + 30  # padding for section headers

    # Trim news first, then positions
    available = budget - reserved

    def _block(lines: list[str], section_header: str) -> str:
        return (f"\n{section_header}:\n" + "\n".join(lines)) if lines else ""

    pos_block = _block(pos_lines, "Positions")
    if ctx.news_unavailable:
        news_block = f"\nNews: {_UNAVAILABLE_NOTE}"
    else:
        news_block = _block(news_lines, "News")

    while len(pos_block) + len(news_block) > available and news_lines:
        news_lines.pop()
        news_block = _block(news_lines, "News")

    while len(pos_block) + len(news_block) > available and pos_lines:
        pos_lines.pop()
        pos_block = _block(pos_lines, "Positions")

    # If nothing to show after truncation, return empty (section will be skipped)
    if not index_line and not pos_block and not news_block:
        return ""

    return header + index_line + pos_block + news_block + footer


# What the proxy ETFs/ETPs on the cross-asset line track.
_CROSS_ASSET_LABELS: dict[str, str] = {
    "VIXY": " (VIX)",
    "VXX": " (VIX)",
    "UUP": " (USD)",
}


def _calc_change(snap: MarketSnapshot) -> Decimal | None:
    """Daily bar's close-to-close change vs the previous daily bar, or None if data is missing."""
    if (
        snap.daily_bar is not None
        and snap.previous_daily_bar is not None
        and snap.previous_daily_bar.close > ZERO
    ):
        prev = snap.previous_daily_bar.close
        return (snap.daily_bar.close - prev) / prev
    return None


_DAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _day_abbr(d: date) -> str:
    """Locale-proof three-letter English weekday abbreviation."""
    return _DAY_ABBR[d.weekday()]


@dataclass(frozen=True)
class _DailyFrame:
    """How a snapshot's daily bar relates to its live price.

    ``day`` is None while the bar is the current day's, else the weekday of the
    prior session it describes. ``vs_close`` is the live price's move from the
    bar's close, set only when the price trades outside the bar's regular
    session (pre-market, after-hours, overnight, weekend).
    """

    day: str | None
    vs_close: Decimal | None

    @property
    def close_ref(self) -> str:
        return "close" if self.day is None else f"{self.day} close"


def _daily_frame(
    symbol: str, bar: Bar, price: Decimal | None, now: datetime, regular_open: bool | None
) -> _DailyFrame:
    """Frame *bar* against *price* (see :class:`_DailyFrame`).

    Daily bars are stamped at the session's start — ET midnight for stocks, UTC
    midnight for crypto — so the 24h window from the stamp is the bar's day in
    either alignment, and the stamp's UTC date is the session date in both.
    ``regular_open`` (the equity clock's regular-session state, None when
    unknown) marks a current stock bar as closed for the day; crypto isn't on
    that clock and its bars track the live price around the clock, so only a
    rolled-over bar sets ``vs_close``.
    """
    current = bar.is_forming(timedelta(days=1), now)
    day = None if current else _day_abbr(bar.timestamp.date())
    outside = not current or (regular_open is False and not is_crypto_symbol(symbol))
    vs_close = None
    if outside and price is not None and bar.close > ZERO:
        vs_close = (price - bar.close) / bar.close
    return _DailyFrame(day=day, vs_close=vs_close)


def _fmt_signed_pct(v: float) -> str:
    """``+0.3%`` / ``-2.1%``."""
    return f"{v:+.1%}"


def _fmt_rsi(v: float | None) -> str | None:
    """``RSI 42`` — raw value; the model judges extremes itself (no baked-in tag)."""
    if v is None:
        return None
    return f"RSI {v:.0f}"


def _ma_distance_parts(price: float, pairs: list[tuple[str, float | None]]) -> list[str]:
    """Signed % distance of price from each moving average, e.g. ``EMA9 +0.3%``.

    Sign encodes above/below; magnitude the distance; the model infers MA
    ordering (crosses) from the set. Raw arithmetic, not an interpretation.
    """
    parts: list[str] = []
    for label, val in pairs:
        if not val:  # skip None and the degenerate zero
            continue
        parts.append(f"{label} {(price - val) / val:+.1%}")
    return parts


def _fmt_atr(atr: float | None, price: float) -> str | None:
    """``ATR $6.20 (1.3%)`` — absolute and as a percent of price."""
    if atr is None:
        return None
    pct = f" ({atr / price:.1%})" if price > 0 else ""
    return f"ATR ${atr:,.2f}{pct}"


def _fmt_rvol(v: float | None) -> str | None:
    """``vol 1.4x`` — prior full session's volume vs its 20-session average."""
    if v is None:
        return None
    return f"vol {v:.1f}x"


def _format_option_greeks(snap: OptionSnapshot) -> str | None:
    """Per-contract IV/Greeks/quote sub-line for a held option. None if all absent."""
    parts: list[str] = []
    if snap.implied_volatility is not None:
        parts.append(f"IV {snap.implied_volatility:.1%}")
    if snap.delta is not None:
        parts.append(f"delta {snap.delta:+.2f}")
    if snap.theta is not None:
        parts.append(f"theta {snap.theta:+.2f}/day")
    if snap.gamma is not None:
        parts.append(f"gamma {snap.gamma:.3f}")
    if snap.vega is not None:
        parts.append(f"vega {snap.vega:.2f}")
    if snap.bid_price is not None and snap.ask_price is not None:
        parts.append(f"bid/ask ${snap.bid_price:,.2f}/${snap.ask_price:,.2f}")
    if not parts:
        return None
    return "  greeks: " + " · ".join(parts)


def _fmt_52w(snap: SymbolTechSnapshot) -> str | None:
    """``52w range: 24% below high, 31% above low`` from the snapshot's range."""
    parts: list[str] = []
    if snap.high_52w is not None and snap.high_52w > 0:
        parts.append(f"{(snap.high_52w - snap.price) / snap.high_52w:.0%} below high")
    if snap.low_52w is not None and snap.low_52w > 0:
        parts.append(f"{(snap.price - snap.low_52w) / snap.low_52w:.0%} above low")
    if not parts:
        return None
    return "52w range: " + ", ".join(parts)


def _join(parts: Sequence[str | None]) -> str:
    """Mid-dot join of the non-empty parts."""
    return " · ".join(p for p in parts if p)


def _tf_tech_parts(
    tech: TechnicalSnapshot | None, mas: list[tuple[str, float | None]]
) -> list[str]:
    """RSI + per-MA distance parts shared across timeframe lines (price from *tech*)."""
    if tech is None:
        return []
    out: list[str] = []
    rsi = _fmt_rsi(tech.rsi_14)
    if rsi:
        out.append(rsi)
    out.extend(_ma_distance_parts(float(tech.price), mas))
    return out


def _tech_1h_parts(snap: SymbolTechSnapshot) -> list[str]:
    """RSI + EMA21 distance on hourly bars; empty when hourly tech is unavailable.

    The 1h view's indicator set lives here so the index and holdings lines that
    both render it stay in sync (they differ only in their surrounding prefix).
    """
    h = snap.tech_1h
    if h is None:
        return []
    return _tf_tech_parts(h, [("EMA21", h.ema_21)])


def _index_tech_lines(snap: SymbolTechSnapshot) -> list[str]:
    """Indented multi-timeframe tech lines for a broad-market index.

    The daily % move is already shown on the index header, so the returns line
    carries 1w/1m/3m only.
    """
    lines: list[str] = []

    returns = _join(
        [
            f"1w {_fmt_signed_pct(snap.change_1w)}" if snap.change_1w is not None else None,
            f"1m {_fmt_signed_pct(snap.change_1m)}" if snap.change_1m is not None else None,
            f"3m {_fmt_signed_pct(snap.change_3m)}" if snap.change_3m is not None else None,
        ]
    )
    if returns:
        lines.append(f"  returns: {returns}")

    d = snap.tech_1d
    if d is not None:
        bits = _tf_tech_parts(
            d, [("EMA9", d.ema_9), ("EMA21", d.ema_21), ("SMA50", d.sma_50), ("SMA200", d.sma_200)]
        )
        atr = _fmt_atr(d.atr_14, float(d.price))
        if atr:
            bits.append(atr)
        rvol = _fmt_rvol(snap.rvol)
        if rvol:
            bits.append(rvol)
        if bits:
            lines.append(f"  1d tech: {_join(bits)}")

    w = snap.tech_1w
    if w is not None:
        bits = _tf_tech_parts(w, [("20w SMA", w.sma_20)])
        rng = _fmt_52w(snap)
        if rng:
            bits.append(rng)
        if bits:
            lines.append(f"  1w tech: {_join(bits)}")

    h_bits = _tech_1h_parts(snap)
    if h_bits:
        lines.append(f"  1h tech: {_join(h_bits)}")

    return lines


def _holding_tech_body(snap: SymbolTechSnapshot) -> str | None:
    """One-line technical structure for a held underlying: 1d/1w/1m moves + daily tech + 1h tech.

    Returns the body without the ``SYMBOL:`` prefix. Daily indicators carry no
    per-token timeframe label (the section header says daily); the hourly add-on
    is explicitly prefixed ``1h:`` so the two timeframes don't blur together.
    """
    moves = _join(
        [
            f"1d {_fmt_signed_pct(snap.change_1d)}" if snap.change_1d is not None else None,
            f"1w {_fmt_signed_pct(snap.change_1w)}" if snap.change_1w is not None else None,
            f"1m {_fmt_signed_pct(snap.change_1m)}" if snap.change_1m is not None else None,
        ]
    )
    d = snap.tech_1d
    tech = ""
    if d is not None:
        bits = _tf_tech_parts(d, [("EMA21", d.ema_21), ("SMA50", d.sma_50), ("SMA200", d.sma_200)])
        atr = _fmt_atr(d.atr_14, float(d.price))
        if atr:
            bits.append(atr)
        rvol = _fmt_rvol(snap.rvol)
        if rvol:
            bits.append(rvol)
        tech = _join(bits)
    hbits = _tech_1h_parts(snap)
    hourly = "1h: " + _join(hbits) if hbits else ""
    body = _join([moves or None, tech or None, hourly or None])
    return body or None


def _format_holdings_tech(
    positions: list[Position],
    tech_snapshots: Mapping[str, SymbolTechSnapshot] | None,
    exclude: set[str] | None = None,
) -> str:
    """Technical structure for held underlyings — one deduped line per underlying.

    Largest ``MAX_POSITION_TECH`` by |market value| (options keyed by
    underlying). Separated from the position rows so each underlying renders
    once regardless of how many legs/positions reference it. Underlyings in
    *exclude* (the broad-market indices, which already render full tech above)
    are skipped so their identical tech isn't duplicated. Empty string when no
    tech is available (section is skipped).
    """
    tech = tech_snapshots or {}
    if not tech or not positions:
        return ""

    skip = exclude or set()
    # limit=len(positions) keeps the full non-index ranking so the omitted-count
    # footer below stays accurate; the render cap is applied at the loop.
    ranked = tech_eligible_underlyings(positions, limit=len(positions), exclude=skip)
    lines: list[str] = []
    oldest: datetime | None = None
    for under in ranked[:MAX_POSITION_TECH]:
        snap = tech.get(under)
        if snap is None:
            continue
        body = _holding_tech_body(snap)
        if body is None:
            continue
        lines.append(f"{under}: {body}")
        if oldest is None or snap.fetched_at < oldest:
            oldest = snap.fetched_at

    if not lines:
        return ""

    # Count every eligible underlying without a rendered line — both those
    # beyond the cap AND any top-N skipped for a missing/empty snapshot — so the
    # footer never under-reports holdings the agent can't see tech for.
    omitted = len(ranked) - len(lines)
    if omitted > 0:
        lines.append(
            f"_(tech omitted for {omitted} other holding(s) — fetch technicals on demand)_"
        )

    age = _freshness(oldest, ", as of {age}")
    preface = (
        f"Returns + daily indicators (RSI/MA distances/ATR/vol on daily bars{age}; "
        "vol = prior session vs 20d avg); 1h: RSI/EMA21 on hourly bars. "
        "Directional context; confirm with live tools."
    )
    return preface + "\n" + "\n".join(lines)


def _format_market_overview(
    overview: MarketOverview,
    tech_snapshots: Mapping[str, SymbolTechSnapshot] | None = None,
    *,
    regular_open: bool | None = None,
) -> str:
    """Format broad market conditions into a compact prompt section.

    When *tech_snapshots* carries an entry for an index symbol, its
    multi-timeframe technical structure is inlined beneath that index.
    ``regular_open``: the equity clock's regular-session state, None when unknown.
    """
    if not overview.index_snapshots:
        return ""

    now = datetime.now(UTC)
    tech = tech_snapshots or {}
    lines: list[str] = []
    oldest_tech: datetime | None = None
    # The stock screener's % change is the same close-vs-prior-close as the
    # stock index bars, so its lists describe the session of that bar.
    stock_frame: _DailyFrame | None = None

    # Index snapshots (SPY/QQQ for stocks, BTC/USD/ETH/USD for crypto)
    for snap in overview.index_snapshots:
        price = snap.latest_trade_price
        if price is None:
            continue

        detail: list[str] = []
        bar = snap.daily_bar
        if bar is not None:
            frame = _daily_frame(snap.symbol, bar, price, now, regular_open)
            if stock_frame is None and not is_crypto_symbol(snap.symbol):
                stock_frame = frame
            if frame.vs_close is not None:
                move = _fmt_signed_pct(float(frame.vs_close))
                detail.append(f"{move} vs {frame.close_ref} ${bar.close:,.2f}")
            session = f"H ${bar.high:,.2f} / L ${bar.low:,.2f}"
            pct = _calc_change(snap)
            if pct is not None:
                session = f"{frame.day or 'today'} {_fmt_signed_pct(float(pct))}, {session}"
            elif frame.day is not None:
                session = f"{frame.day} {session}"
            detail.append(session)

        line = f"{snap.symbol}: ${price:,.2f}"
        if detail:
            line += f" ({'; '.join(detail)})"
        lines.append(line)

        index_tech = tech.get(snap.symbol)
        if index_tech is not None:
            tf_lines = _index_tech_lines(index_tech)
            if tf_lines:
                lines.extend(tf_lines)
                if oldest_tech is None or index_tech.fetched_at < oldest_tech:
                    oldest_tech = index_tech.fetched_at

    # Cross-asset context — compact single line
    if overview.cross_asset_snapshots:
        parts: list[str] = []
        for snap in overview.cross_asset_snapshots:
            price = snap.latest_trade_price
            if price is None:
                continue
            detail = []
            bar = snap.daily_bar
            if bar is not None:
                frame = _daily_frame(snap.symbol, bar, price, now, regular_open)
                if frame.vs_close is not None:
                    detail.append(f"{_fmt_signed_pct(float(frame.vs_close))} vs {frame.close_ref}")
                pct = _calc_change(snap)
                if pct is not None:
                    change = _fmt_signed_pct(float(pct))
                    # Bare in-session; labeled once a vs-close figure sits beside it.
                    detail.append(f"{frame.day or 'today'} {change}" if detail else change)
            change_str = f" ({'; '.join(detail)})" if detail else ""
            label = _CROSS_ASSET_LABELS.get(snap.symbol, "")
            parts.append(f"{snap.symbol}{label} ${price:,.2f}{change_str}")
        if parts:
            lines.append("Cross-asset: " + ", ".join(parts))

    # Market movers (stocks only — empty for crypto). No up/down ratio: the
    # gainer/loser lists are fetched at fixed sizes, so a count derived from
    # them is a constant, not breadth.
    screener_tag = f" ({stock_frame.day})" if stock_frame is not None and stock_frame.day else ""
    if overview.gainers or overview.losers:
        top = [f"{m.symbol} {float(m.percent_change):+.1f}%" for m in overview.gainers[:2]]
        bottom = [f"{m.symbol} {float(m.percent_change):+.1f}%" for m in overview.losers[:2]]
        parts = []
        if top:
            parts.append(f"Top: {', '.join(top)}")
        if bottom:
            parts.append(f"Bottom: {', '.join(bottom)}")
        lines.append(f"Movers{screener_tag}: " + " | ".join(parts))

    # Most active by volume
    if overview.most_active:
        active = [f"{a.symbol} ({_format_vol(a.volume)})" for a in overview.most_active[:3]]
        lines.append(f"Most active{screener_tag}: " + ", ".join(active))

    # Hint discipline: when technical structure is shown, lead with a freshness
    # note ("now" when fresh, "Xm ago" only when a cached snapshot is served on
    # an early wake) and a confirm-with-live-tools cue.
    if oldest_tech is not None:
        freshness = _freshness(oldest_tech, " ({age})")
        lines.insert(
            0,
            f"Structural snapshot{freshness} — directional context;"
            " confirm with live tools. vol = prior session vs 20d avg.",
        )

    return "\n".join(lines)


def _format_world_headlines(headlines: list[WorldHeadline]) -> str:
    """Format world headlines into a compact list with age tags."""
    now = datetime.now(UTC)
    lines = ["Recent headlines (a sample — use tools to dig in):"]
    for h in headlines:
        elapsed = int((now - h.published_at).total_seconds())
        lines.append(f"- {format_duration(elapsed)}: {h.title}")
    return "\n".join(lines)


def _format_cal_date(date_str: str) -> str:
    """Compact calendar date: 'Apr 3', or 'Apr 3 12:30 UTC' (FMP times are UTC)."""
    parsed = parse_calendar_date(date_str)
    if parsed is None:
        return date_str
    dt, has_time = parsed
    base = f"{month_abbr(dt)} {dt.day}"
    return f"{base} {dt.strftime('%H:%M')} UTC" if has_time else base


def _format_catalysts(
    catalysts: UpcomingCatalysts,
    held_underlyings: frozenset[str] = frozenset(),
    now: datetime | None = None,
) -> str:
    """Format upcoming catalysts into a compact prompt section.

    Earnings for held underlyings are tagged so the agent can time its next
    wake (via ``wake_at`` or a watcher) around events on its own book.
    Already-released economic events move to a "Recent releases" list with
    their actuals; the wake-scheduling footer only renders when something is
    genuinely still ahead.
    """
    now = now or datetime.now(UTC)
    lines: list[str] = []
    # Economic rows still ahead — with earnings, gates the wake footer.
    upcoming: list[str] = []

    if catalysts.earnings_unavailable:
        lines.append(f"Earnings: {_UNAVAILABLE_NOTE}")
    elif catalysts.earnings:
        # FMP returns these in feed order — sort so the nearest report leads.
        earnings = sorted(catalysts.earnings, key=lambda e: e.date)
        lines.append("Earnings:")
        for e in earnings[:_MAX_EARNINGS_LINES]:
            est = f" (EPS est. {e.eps_estimated})" if e.eps_estimated is not None else ""
            held = " — you hold this" if symbol_list_key(e.symbol) in held_underlyings else ""
            lines.append(f"- {e.symbol} {_format_cal_date(e.date)}{est}{held}")
        if len(earnings) > _MAX_EARNINGS_LINES:
            lines.append(f"- (+{len(earnings) - _MAX_EARNINGS_LINES} more)")

    if catalysts.economic_unavailable:
        lines.append(f"Economic: {_UNAVAILABLE_NOTE}")
    elif catalysts.economic:
        # Collapse sub-metric rows of the same release (e.g. "CPI MoM (Jul)"
        # under "CPI (Jul)") without merging distinct same-time releases:
        # within a timestamp, shortest names first, drop an event when an
        # already-kept event's tokens are a subset of its own.
        by_time: dict[str, list[EconomicEvent]] = {}
        for ev in catalysts.economic:
            by_time.setdefault(ev.date, []).append(ev)

        released: list[str] = []
        for ts, group in sorted(by_time.items()):
            kept: list[tuple[frozenset[str], EconomicEvent]] = []
            for ev in sorted(group, key=lambda e: len(e.event)):
                toks = frozenset(re.findall(r"[a-z0-9]+", ev.event.lower()))
                if any(kt and kt <= toks for kt, _ in kept):
                    continue
                kept.append((toks, ev))
            is_released = calendar_released(ts, now)
            date_label = _format_cal_date(ts)
            for _, ev in kept:
                if is_released:
                    actual = f" — actual {ev.actual}" if ev.actual is not None else ""
                    est = f" (est {ev.estimate})" if ev.estimate is not None else ""
                    released.append(f"- {ev.event} {date_label}{actual}{est}")
                else:
                    upcoming.append(f"- {ev.event} {date_label} ({ev.impact} impact)")

        if upcoming:
            lines.append("Economic:")
            lines.extend(upcoming)
        if released:
            lines.append("Recent releases:")
            lines.extend(released)

    if not lines:
        return f"Nothing scheduled in the next {CATALYST_WINDOW_DAYS} days."
    if catalysts.earnings or upcoming:
        lines.append(
            "\nTime your next wake around any of these with wake_at, "
            "or set a watcher to react sooner."
        )
    return "\n".join(lines)


def _format_session_context(cycle_number: int, session_started_at: datetime) -> str:
    """Format session context into a compact prompt section."""
    now = datetime.now(UTC)
    parts = ["Cycle started: " + now.strftime(DATETIME_FORMAT_FULL), f"Cycle: {cycle_number}"]
    if cycle_number == 1:
        parts.append("First cycle — assess conditions before sizing up")
    elapsed = int((now - session_started_at).total_seconds())
    parts.append(f"Session duration: {format_duration(elapsed, suffix='')}")
    return " | ".join(parts)


def _format_watcher_summary(summary: WatcherSleepSummary) -> str:
    """Format a no-trigger watcher window as a line appended to session context.

    A check that failed observed no market state, so a window of those reads as
    unwatched rather than quiet — as does a window that ended before the first
    check came due. The agent can't tell the difference otherwise. A watch
    script's line follows; a script-only watch has only that line. Each line
    speaks for its own source: a script that ran watched the window even when
    the prompt went unchecked.
    """
    script = (
        _format_watch_script(summary.script, summary.duration_seconds, summary.prompt_watched)
        if summary.script
        else ""
    )
    if not summary.prompt_watched:
        return script
    dur = format_duration(summary.duration_seconds, suffix="")
    syms = ", ".join(summary.symbols)
    checks = pluralize(summary.check_count, "check")
    watched = _join_clipped(summary.fast_path_watches, _FAST_PATH_WATCHES_CLIP)
    checked = f"checked about every {FAST_PATH_CHECK_SECONDS}s ({watched})"
    unwatched = (
        "Your watch prompt went unchecked"
        if summary.script and summary.script.completed
        else "No market monitoring occurred; treat this window as unwatched"
    )

    if summary.never_checked and summary.tier1_covers_prompt:
        line = (
            f"\nWatcher: no trigger over {dur} — every watch condition was on the fast path,"
            f" {checked}; no judgment checks came due"
        )
    elif summary.never_checked:
        poll = format_duration(summary.poll_seconds, suffix="")
        coverage = (
            f"The fast path ran throughout, {checked}. The rest of your watch prompt went unchecked"
            if summary.fast_path_watches
            else unwatched
        )
        cause = (
            f"the window ({dur}) ended before the first judgment check came due"
            if summary.duration_seconds < summary.poll_seconds
            else f"the first judgment check came due only as the window ({dur}) ran out"
        )
        line = (
            f"\nWatcher: armed, but {cause} (poll interval {poll}). {coverage}"
            f" (intended: {syms}). Size poll_seconds comfortably within your sleep if you"
            " want judgment checks"
        )
    elif summary.no_checks_completed:
        coverage = (
            f"The fast path ran, {checked}, but judgment checks observed nothing;"
            " treat the rest of your watch prompt as unwatched"
            if summary.fast_path_watches
            else unwatched
        )
        line = (
            f"\nWatcher: {checks} attempted over {dur} — none completed."
            f" {coverage} (intended: {syms})"
        )
    else:
        failures = ""
        if summary.error_count:
            last_ok = _freshness(summary.last_success_at, ", last completed check: {age}")
            failures = f"; {pluralize(summary.error_count, 'check')} did not complete{last_ok}"
        unarmed = (
            "; fast-path price/fill triggers could not be set up this window —"
            " judgment checks were the only coverage"
            if summary.fast_path_failed
            else ""
        )
        fast = f"; fast path: {watched}" if summary.fast_path_watches else ""
        line = (
            f"\nWatcher: ran {checks} over {dur}, no trigger{failures}{unarmed}"
            f" (watched: {syms}{fast})"
        )

    vetoes = [v for v in summary.vetoed_fires if not v.unchecked]
    if vetoes:
        shown, note = _newest_shown(vetoes)
        line += f"; advisor overrode {len(vetoes)} proposed fire(s){note}:"
        for veto in shown:
            proposed = truncate(_one_line(veto.proposed), _VETO_REASON_CLIP)
            override = truncate(_one_line(veto.override), _VETO_REASON_CLIP)
            line += f"\n  - watcher proposed: {proposed} — advisor: {override}"
    if summary.consults:
        consults, note = _newest_shown(summary.consults)
        line += (
            f"\nAdvisor reviewed {pluralize(len(summary.consults), 'borderline call')}"
            f" that didn't wake you{note}:"
        )
        for consult in consults:
            question = truncate(_one_line(consult.question), _VETO_REASON_CLIP)
            advice = truncate(_one_line(consult.advice), _VETO_REASON_CLIP)
            line += (
                f"\n  - watcher asked: {question} — advisor: {advice} ({format_age(consult.at)})"
            )
    unchecked = [v for v in summary.vetoed_fires if v.unchecked]
    if unchecked:
        shown, note = _newest_shown(unchecked)
        they = "it" if len(unchecked) == 1 else "they"
        line += (
            f"\n{pluralize(len(unchecked), 'new item')} matched your watch but couldn't be"
            f" verified, so {they} didn't wake you — review if relevant{note}:"
        )
        for item in shown:
            line += f"\n  - {truncate(_one_line(item.proposed), _VETO_REASON_CLIP)}"
    return line + script


def _format_watch_script(
    script: WatchScriptSummary, duration_seconds: int, prompt_watched: bool
) -> str:
    """The watch script's line in a no-wake summary. With no run completed the
    script observed nothing: alone, the window reads as unwatched; beside a
    watched prompt, only the script's conditions do."""
    name = f"Watch script `{truncate(_one_line(script.name), _SCRIPT_NAME_CLIP)}`"
    if script.skipped is not None:
        return f"\n{name} didn't run: {_SCRIPT_SKIPPED[script.skipped]}"
    dur = format_duration(duration_seconds, suffix="")
    runs = pluralize(script.completed + script.failed, "run")
    last = ""
    if script.last_error:
        error = ", ".join(_one_line(ln) for ln in script.last_error.splitlines() if ln.strip())
        last = f" (last: {truncate(error, _SCRIPT_ERROR_CLIP)})"
    if not script.completed:
        tally = (
            f"{runs} over {dur}, all failed{last}"
            if script.failed
            else f"no run finished over {dur}"
        )
        unwatched = "its conditions" if prompt_watched else "the window"
        return f"\n{name}: {tally}; treat {unwatched} as unwatched"
    failed = f"; {script.failed} failed{last}" if script.failed else ""
    line = f"\n{name}: {runs} over {dur}, no wake{failed}"
    if script.last_output_at is None:
        return line
    age = format_age(script.last_output_at)
    if not script.last_output:
        return f"{line}. Last completed run printed nothing ({age})"
    # Indented, so a line of the script's output can't pass for a prompt heading.
    output = "".join(f"\n  {ln}".rstrip() for ln in script.last_output.splitlines())
    return f"{line}. Last output ({age}):{output}"


def _join_clipped(phrases: list[str], limit: int) -> str:
    """Join *phrases* with "; ", dropping whole phrases past *limit* for a "+N more"."""
    shown: list[str] = []
    for phrase in phrases:
        if len("; ".join([*shown, phrase])) > limit:
            return "; ".join([*shown, f"+{len(phrases) - len(shown)} more"])
        shown.append(phrase)
    return "; ".join(shown)


def _newest_shown[T](items: list[T]) -> tuple[list[T], str]:
    """The newest few of *items*, and a note when that's not all of them."""
    shown = items[-_VETOED_FIRES_SHOWN:]
    return shown, f" (showing last {len(shown)})" if len(items) > len(shown) else ""


_MIN_RESUME_PAUSE_SECONDS = 60
# Clears a run of quick retries after a cap (about 3 min) with margin;
# lateness under it changes no minute-level plan.
_LATE_START_AFTER = timedelta(seconds=300)

# By OWN_ERROR_TYPES member: (how one attempt ended, how the latest of several ended).
_OWN_CAUSES: Mapping[str, tuple[str, str]] = {
    AgentErrorType.TIMEOUT: ("ran out of time before it produced a report", "ran out of time"),
    AgentErrorType.MISSING_OUTPUT: (
        "ended without submitting its report",
        "ended without submitting its report",
    ),
}


@dataclass(frozen=True)
class UnfinishedAttempts:
    """Attempts since the last report that produced none."""

    acted: int  # attempts that used tools, ended on an own cause, or can't tell
    own_cause: str | None  # the latest acted attempt's OWN_ERROR_TYPES member
    latest_acted_at: datetime | None  # when the latest acted attempt started; None if none
    due_at: datetime  # when the first unfinished attempt started: when this cycle was due


@dataclass(frozen=True)
class CycleArrival:
    """How a cycle came about: the report it continues from, where it falls in
    the session, what woke it, and what happened since it last reported."""

    cycle_number: int
    session_started_at: datetime
    previous_report: CycleReport | None = None
    trigger_context: WatcherTriggerContext | None = None
    watcher_summary: WatcherSleepSummary | None = None
    resume_pause_seconds: int | None = None
    # Set when attempts since the last report produced none — previous_report
    # is older than it looks.
    unfinished: UnfinishedAttempts | None = None


@dataclass(frozen=True)
class BookRisk:
    """What the book renders against: the limits and drawdown utilization is
    measured on, held restricted symbols, and the sells pending per symbol."""

    risk_limits: RiskLimits
    current_drawdown: Decimal = ZERO
    held_restricted: list[str] | None = None
    pending_sells_by_symbol: Mapping[str, Decimal] | None = None


@dataclass(frozen=True)
class MemoryContext:
    """The memory layers beside the notes: the standing deep-dream review, the
    running memory, and the notes budget the notes header states."""

    notes_budget_chars: int
    dream_journal: str | None = None
    running_memory: str | None = None


def _format_unfinished(
    unfinished: UnfinishedAttempts, *, has_report: bool, now: datetime
) -> tuple[str, str] | None:
    """``(header, body)`` for attempts since the last report, None when they need none.

    Attempts that acted get a note naming no provider error — their orders, notes
    and files are real. With none, only a start well past due is worth saying.
    """
    pointer = (
        " The Previous Cycle Output below is from your last report — re-verify"
        " anything time-sensitive before acting on it."
        if has_report
        else ""
    )
    if unfinished.latest_acted_at is not None:
        at = _format_clock_time(unfinished.latest_acted_at, now)
        cause = _OWN_CAUSES[unfinished.own_cause] if unfinished.own_cause is not None else None
        if unfinished.acted == 1:
            ending = cause[0] if cause else "stopped before it produced a report"
            body = (
                f"Your last attempt, started {at}, {ending}. Its orders and notes are in"
                " the state below; files it wrote are in your workspace."
            )
        else:
            latest = f" and {cause[1]}" if cause else ""
            body = (
                f"Your last {unfinished.acted} attempts stopped before they produced a"
                f" report; the latest started {at}{latest}. Their orders and notes are"
                " in the state below; files they wrote are in your workspace."
            )
        return "Previous Cycle Attempt", body + pointer
    gap = now - unfinished.due_at
    if gap < _LATE_START_AFTER:
        return None
    return "Late Start", (
        f"This cycle was due at {_format_clock_time(unfinished.due_at, now)} and starts"
        f" {format_duration(int(gap.total_seconds()))} later. You didn't run in that"
        " window and no watcher was watching; fills from it and your current orders"
        " are in the state below." + pointer
    )


def held_restricted_symbols(
    positions: list[Position], restricted_symbols: list[str] | None
) -> list[str]:
    """Restricted underlyings the session currently holds."""
    if not restricted_symbols:
        return []
    held = {symbol_list_key(p.symbol) for p in positions}
    return sorted(s for s in restricted_symbols if symbol_list_key(s) in held)


class PromptSection(StrEnum):
    """A cycle-prompt section whose fetch can fail."""

    SLEEP_WINDOW = "sleep_window"
    MARKET_OVERVIEW = "market_overview"
    MACRO = "macro"
    HEADLINES = "headlines"
    CATALYSTS = "catalysts"
    SYMBOL_TECH = "symbol_tech"
    OPTION_GREEKS = "option_greeks"
    UNIVERSE = "universe"


@dataclass(frozen=True)
class LiveCycleState:
    """Snapshot of live market/account/session state fetched at cycle start.

    The single bundle ``build_cycle_prompt`` renders from — one producer
    (``core/cycle_inputs.py``'s live-state fetch) and one consumer. ``None`` on the
    optional list fields means the fetch didn't run or failed (the prompt may
    render the section differently from a legitimately empty list).
    """

    account: StrategyAccount
    market_clock: MarketClock | None = None
    positions: list[Position] = dataclass_field(default_factory=list)
    open_orders: list[OrderLog] | None = None
    notes: list[AgentNote] = dataclass_field(default_factory=list)
    previous_orders: list[OrderLog] | None = None
    previous_report_at: datetime | None = None
    session_orders: list[OrderLog] | None = None
    recent_fills: list[FillEvent] = dataclass_field(default_factory=list)
    sleep_context: SleepWindowContext | None = None
    market_overview: MarketOverview | None = None
    catalysts: UpcomingCatalysts | None = None
    macro_snapshot: MacroSnapshot | None = None
    world_headlines: list[WorldHeadline] | None = None
    symbol_tech: Mapping[str, SymbolTechSnapshot] = dataclass_field(default_factory=dict)
    option_greeks: Mapping[str, OptionSnapshot] = dataclass_field(default_factory=dict)
    universe_enrichment: UniverseEnrichment | None = None
    operator_messages: list[OperatorMessage] = dataclass_field(default_factory=list)
    # Sections whose fetch RAISED (vs. legitimately empty) — the prompt marks
    # them so the agent can tell "no data" from "fetch failed".
    unavailable_sections: frozenset[PromptSection] = frozenset()


# A section whose fetch failed renders this instead of vanishing — the agent
# can't otherwise tell "calm" from "fetch failed".
_UNAVAILABLE_NOTE = "(unavailable this cycle — fetch with tools if needed)"


def _unavailable(live: LiveCycleState, *keys: PromptSection) -> str | None:
    """The unavailable note when any of *keys* failed to fetch, else None."""
    if any(k in live.unavailable_sections for k in keys):
        return _UNAVAILABLE_NOTE
    return None


def _resume_note(resume_pause_seconds: int | None) -> str | None:
    """Session Resumed: shown only after a pause long enough to matter."""
    if resume_pause_seconds is None or resume_pause_seconds < _MIN_RESUME_PAUSE_SECONDS:
        return None
    elapsed = format_duration(resume_pause_seconds)
    return (
        f"This session was paused and is now resuming after {elapsed}.\n"
        "Re-assess positions and market conditions"
        " — things may have changed during the pause."
    )


def _wake_alert(trigger_context: WatcherTriggerContext | None) -> str | None:
    """Early Wake: what the watcher reported, framed as a lead to verify."""
    if trigger_context is None:
        return None
    summary_line = ""
    if trigger_context.market_summary:
        summary_line = f"\n**Watcher snapshot**: {trigger_context.market_summary}"
    reported_at = (
        f"{trigger_context.triggered_at.strftime('%Y-%m-%d %H:%M:%S UTC')}"
        f" ({format_age(trigger_context.triggered_at)})"
    )
    return (
        "You were woken early. A watcher reported a potential condition match — "
        "verify with your own tools before acting.\n\n"
        f"**Watcher reported**: {trigger_context.trigger_reason}{summary_line}\n"
        f"Reported at: {reported_at}\n\n"
        "Set a new watcher if you want to continue monitoring conditions."
    )


def _macro_backdrop(live: LiveCycleState) -> str | None:
    """The FRED snapshot and world headlines; None when neither was fetched."""
    macro_parts: list[str] = []
    if live.macro_snapshot:
        macro_parts.append(format_macro_snapshot(live.macro_snapshot))
    if live.world_headlines:
        macro_parts.append(_format_world_headlines(live.world_headlines))
    return "\n\n".join(macro_parts) if macro_parts else None


def _portfolio_state(live: LiveCycleState, risk: BookRisk) -> str:
    """Positions and open orders, led by a warning for held restricted symbols,
    with a note when option greeks failed to fetch.

    Positions stay tactical; underlying technicals render separately, but
    per-contract option greeks render inline on the position.
    """
    positions_text = _format_positions(
        live.positions or [],
        risk.pending_sells_by_symbol,
        live.option_greeks,
        _invalidation_by_symbol(live.session_orders or []),
    )
    open_orders_text = _format_open_orders(live.open_orders or [])
    portfolio_lines = [
        f"**Positions:**\n{positions_text}",
        f"**Open Orders:**\n{open_orders_text}",
    ]
    if risk.held_restricted:
        portfolio_lines.insert(
            0,
            "**WARNING:** You hold restricted symbol(s) "
            f"{', '.join(risk.held_restricted)} — these can never be traded, so you "
            "cannot exit these positions. Leave them for the operator to "
            "resolve; do not attempt to sell or hedge them.",
        )
    portfolio_body = "\n".join(portfolio_lines)
    if greeks_note := _unavailable(live, PromptSection.OPTION_GREEKS):
        portfolio_body = f"{portfolio_body}\n\nOption Greeks/IV: {greeks_note}"
    return portfolio_body


def _background_reflection(dream_journal: str | None) -> str | None:
    """The latest deep-dream review, framed as input to weigh."""
    if not dream_journal:
        return None
    return (
        "An automated review of your trading, current as of its completion "
        "date. It stays in view until the next review replaces it or its "
        "standing window ends. Consider these observations but use your own "
        "judgment, and weigh them against how much has happened since.\n\n" + dream_journal
    )


def _running_memory_section(running_memory: str | None) -> str | None:
    """The light dream's running memory, marked read-only."""
    if not running_memory:
        return None
    return (
        "A running memory of discoveries, market mechanics, and accumulated "
        "knowledge maintained across your cycles. You cannot edit or delete "
        "this — it persists independently of your notes.\n\n"
        "<running-memory>\n" + running_memory + "\n</running-memory>"
    )


def build_cycle_prompt(
    performance_context: str = "",
    *,
    live: LiveCycleState,
    arrival: CycleArrival,
    risk: BookRisk,
    memory: MemoryContext,
    hook_output: str | None = None,
) -> str:
    """Build the cycle prompt: the user prompt, rendered fresh every cycle.

    ``## header`` sections in the order below — where
    the session stands and what changed while it slept, the outside market,
    the cycle-start hook's output, the book, then memory. A section with no
    content is left out.
    """
    now = datetime.now(UTC)
    positions = live.positions or []
    market_clock = live.market_clock
    market_overview = live.market_overview
    regular_open = market_clock.is_open if market_clock is not None else None
    previous_output = (
        _format_previous_report(arrival.previous_report, live.previous_orders)
        if arrival.previous_report is not None
        else None
    )

    sections: list[tuple[str, str]] = []

    def _add(header: str, content: str | None) -> None:
        if content:
            sections.append((header, content))

    # Where I am / what changed since I slept
    _add("Session Resumed", _resume_note(arrival.resume_pause_seconds))
    session_ctx = _format_session_context(arrival.cycle_number, arrival.session_started_at)
    if arrival.watcher_summary is not None:
        session_ctx += _format_watcher_summary(arrival.watcher_summary)
    sections.append(("Session Context", session_ctx))
    # Title covers both carriers — the body labels operator vs system per block.
    _add(
        "Messages & Notices",
        format_operator_messages(live.operator_messages, now=now)
        if live.operator_messages
        else None,
    )
    _add("Early Wake — Watcher Alert", _wake_alert(arrival.trigger_context))
    if arrival.unfinished is not None:
        unfinished_section = _format_unfinished(
            arrival.unfinished, has_report=previous_output is not None, now=now
        )
        if unfinished_section is not None:
            _add(*unfinished_section)
    elapsed_note = (
        f" ({format_age(live.previous_report_at)})" if live.previous_report_at is not None else ""
    )
    _add(f"Previous Cycle Output{elapsed_note}", previous_output)
    _add("Fills Since Last Cycle", _format_recent_fills(live.recent_fills))
    _add(
        "While You Were Away",
        _format_sleep_window(live.sleep_context)
        if live.sleep_context is not None
        else _unavailable(live, PromptSection.SLEEP_WINDOW),
    )

    # External market context
    if market_clock is not None:
        sections.append(("Market Clock", _format_market_clock(market_clock)))
    _add(
        "Broad Market (snapshot — use tools for live data)",
        _format_market_overview(market_overview, live.symbol_tech, regular_open=regular_open)
        if market_overview
        else _unavailable(live, PromptSection.MARKET_OVERVIEW),
    )
    macro = _macro_backdrop(live)
    _add(
        "Macro Backdrop (hints — not the full picture)",
        macro
        if macro is not None
        else _unavailable(live, PromptSection.MACRO, PromptSection.HEADLINES),
    )
    held_underlyings = frozenset(symbol_list_key(p.symbol) for p in positions)
    _add(
        "Some Upcoming Catalysts",
        _format_catalysts(live.catalysts, held_underlyings)
        if live.catalysts
        else _unavailable(live, PromptSection.CATALYSTS),
    )
    _add(
        "Your Universe (snapshot — use tools for live data)",
        format_universe_enrichment(live.universe_enrichment, regular_open=regular_open)
        if live.universe_enrichment
        else _unavailable(live, PromptSection.UNIVERSE),
    )

    _add("Cycle-Start Hook (your on_cycle_start.py)", hook_output)

    # Your book — summary state and performance first (primes decisions), then
    # holdings, their technical structure, and order history.
    risk_util = _format_risk_utilization(
        risk.risk_limits, positions, live.account.realized_pnl, risk.current_drawdown
    )
    account_header = "Account & Risk" if risk_util else "Account"
    sections.append((account_header, _format_account_and_risk(live.account, positions, risk_util)))
    # Snapshot-derived (written at the previous cycle's end), so labeled like
    # the other snapshot sections — its P&L can lag Account & Risk's live one.
    _add("Performance So Far (snapshot — use tools for live data)", performance_context)
    sections.append(
        (
            "Portfolio State (snapshot — use tools for live data)",
            _portfolio_state(live, risk),
        )
    )
    # Exclude broad-market indices — their full tech already renders above, so a
    # held index (e.g. SPY, or SPY options) shouldn't repeat it here.
    index_symbols = (
        {s.symbol for s in market_overview.index_snapshots} if market_overview else set()
    )
    _add(
        "Held Underlyings — Technical Structure",
        _format_holdings_tech(positions, live.symbol_tech, exclude=index_symbols)
        or _unavailable(live, PromptSection.SYMBOL_TECH),
    )
    sections.append(("Session Order Journal", format_order_journal(live.session_orders or [])))

    # Memory
    _add("Background Reflection", _background_reflection(memory.dream_journal))
    _add("Running Memory", _running_memory_section(memory.running_memory))
    sections.append(
        (
            "Your Notes",
            format_notes(live.notes or [], now=now, budget_chars=memory.notes_budget_chars),
        )
    )

    # Render: sections separated by blank lines, no leading newline, trailing newline
    return "\n\n".join(f"## {header}\n{content}" for header, content in sections) + "\n"
