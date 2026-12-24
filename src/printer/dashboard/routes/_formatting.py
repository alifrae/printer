"""Row formatting functions for display — pure data-to-display conversions."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, NamedTuple

from pydantic import ValidationError

from printer.config import RiskLimits
from printer.core.risk import RiskUtilization, compute_risk_utilization
from printer.dashboard.formatters import (
    agent_type_label,
    fmt_decimal,
    fmt_duration,
    fmt_pct,
    fmt_pnl,
    fmt_pnl_pct,
)
from printer.harnesses.models import CycleReport
from printer.support.types import AgentRole
from printer.support.utils import ZERO, dec_str, format_age, pnl_fraction, share_price
from printer.tracking.metrics import (
    RoundTrip,
    capital_base,
    compute_alpha,
    fee_summary,
    is_shortable_symbol,
    max_drawdown,
    profit_factor,
    symbol_attribution,
    win_loss_profile,
    win_rate,
)
from printer.tracking.models import (
    Cycle,
    FillEvent,
    LifecycleEvent,
    OrderFee,
    OrderLog,
    PortfolioSnapshot,
    PositionRow,
    Session,
    SessionLifecycleEvent,
    SessionStatus,
    SettlementRecord,
    StopReason,
    SubagentStrategyBreakdown,
    SubagentUsageStats,
    ToolCallRecord,
    ToolUsageStats,
    WatcherCheckRow,
    WatcherCheckStatus,
)
from printer.trading.models import Position

_FmtFunc = Callable[[Decimal], str]

DATETIME_FMT = "%Y-%m-%d %H:%M:%S UTC"

# Order/fill action → CSS class. buy/sell keep the green=in/red=out color; short and
# cover add an amber "act-short" underline so short business stands out at a glance.
_SIDE_CLASSES = {
    "buy": "positive",
    "sell": "negative",
    "short": "negative act-short",
    "cover": "positive act-short",
}
# Long/short state badge (positions, round-trip trades).
_DIRECTION_CLASSES = {"long": "dir-long", "short": "dir-short"}


def _action_label(side: str, order_id: str, actions: Mapping[str, str] | None) -> tuple[str, str]:
    """Resolve an order/fill's displayed (label, css_class).

    When *actions* carries a position effect for this order_id (equities only), the
    label becomes buy/sell/short/cover; otherwise it falls back to the plain side.
    """
    label = actions.get(order_id, side) if actions else side
    return label, _SIDE_CLASSES.get(label, "")


def _fmt_qty(d: Decimal) -> str:
    """Format a Decimal quantity: strip trailing zeros, avoid scientific notation."""
    return dec_str(d)


def _fmt_share_price(symbol: str, price: Decimal | None) -> str:
    """A stored order/fill price as quoted (per share for options), or a dash."""
    return fmt_decimal(share_price(symbol, price)) if price is not None else "—"


def _fmt_count(d: Decimal) -> str:
    """Format a Decimal as an integer string."""
    return str(int(d))


def _fmt_order_count(total: int, pending: int) -> str:
    """Format order count for sessions table, e.g. '12 (2 active)' or '12'."""
    if pending:
        return f"{total} ({pending} active)"
    return str(total)


# ── Position formatting ──────────────────────────────────────────────────────


def position_to_row(p: Position) -> dict[str, Any]:
    """Convert a Position to a template-friendly dict."""
    return {
        "symbol": p.symbol,
        "qty": _fmt_qty(p.qty),
        "direction": p.direction,
        "direction_class": _DIRECTION_CLASSES.get(p.direction, ""),
        "current_price": fmt_decimal(p.current_price) if p.current_price is not None else "—",
        "avg_entry": fmt_decimal(p.avg_entry_price),
        "cost_basis": fmt_decimal(p.cost_basis),
        "market_value": fmt_decimal(p.market_value) if p.market_value is not None else "—",
        "pnl": fmt_pnl(p.unrealized_pnl),
        "pnl_pct": fmt_pnl_pct(
            p.unrealized_pnl_pct / 100 if p.unrealized_pnl_pct is not None else None
        ),
        "held": fmt_duration(p.opened_at, None) if p.opened_at is not None else "—",
    }


def session_labels(sessions: Sequence[Session]) -> dict[str, str]:
    """Session ID → display name: the strategy name, plus a short session ID
    wherever several of the given sessions share it."""
    counts = Counter(s.strategy_name for s in sessions)
    return {
        s.id: (
            f"{s.strategy_name} · {s.id[:8]}"
            if counts[s.strategy_name] > 1
            else s.strategy_name or "—"
        )
        for s in sessions
    }


#: A stop the system made on its own, explained on the stopped session while
#: recent: a short label for the status, and the reason in full.
_AUTO_STOP_LABELS: dict[str, tuple[str, str]] = {
    StopReason.AUTO_STOP_FAILURES: ("auto-stopped", "auto-stopped after failures"),
    StopReason.AUTO_STOP_RATE_LIMITS: ("auto-stopped", "auto-stopped while rate-limited"),
    StopReason.CRASH: ("crashed", "crashed"),
}
#: How long an automatic stop stays flagged before the session reads as retired.
RECENT_STOP_WINDOW = timedelta(days=7)
#: A failure streak this old needs the operator; a shorter one may clear itself.
_FAILING_ALERT_AFTER = timedelta(minutes=30)


class LinkedText(NamedTuple):
    """A short display fact: its text, a link when it has one, exact detail on hover."""

    text: str
    href: str = ""
    title: str = ""


class StatusNote(NamedTuple):
    """A short health note beside a session's status, its reason and exact time on
    hover. ``alert``: only the operator can clear it. ``detail``: a fuller text for
    where there's room, when it says more. ``reason``: the failure streak's latest
    failure, for a failing session or one stopped after failures."""

    text: str
    title: str
    alert: bool
    detail: str = ""
    reason: str = ""

    @property
    def css_class(self) -> str:
        """Red when something broke; amber while it may still clear itself."""
        return "negative" if self.alert else "warning"


def session_status_note(
    session: Session, last_event: SessionLifecycleEvent | None, now: datetime
) -> StatusNote | None:
    """What the bare status hides: a live session's failure streak, its rate-limit
    streak while no cycle runs, or why a stopped one recently stopped on its own. None
    when there's nothing to add."""
    if session.status is SessionStatus.STOPPED:
        if (
            last_event is None
            or last_event.event is not LifecycleEvent.STOPPED
            or last_event.reason not in _AUTO_STOP_LABELS
            or now - last_event.created_at > RECENT_STOP_WINDOW
        ):
            return None
        label, reason = _AUTO_STOP_LABELS[last_event.reason]
        ago = format_age(last_event.created_at, now, compact=True)
        failures = last_event.reason == StopReason.AUTO_STOP_FAILURES
        return StatusNote(
            f"{label} {ago}",
            f"{reason.capitalize()}, {last_event.created_at.strftime(DATETIME_FMT)}",
            alert=True,
            detail=f"{reason} {ago}",
            reason=(session.failing_reason or "") if failures else "",
        )
    if (failing := session.failing_since) is not None:
        alert = now - failing >= _FAILING_ALERT_AFTER
        return StatusNote(
            f"failing {fmt_duration(failing, now, compact=True)}",
            f"Failing since {failing.strftime(DATETIME_FMT)}",
            alert=alert,
            reason=session.failing_reason or "",
        )
    # A running cycle is the next try: it reads as running.
    limited = session.rate_limited_since
    if limited is not None and session.status is not SessionStatus.RUNNING:
        return StatusNote(
            f"rate-limited {fmt_duration(limited, now, compact=True)}",
            f"Rate-limited since {limited.strftime(DATETIME_FMT)}",
            alert=False,
        )
    return None


def _fmt_qty_brief(d: Decimal) -> str:
    """A quantity to at most 4 decimals, or to 4 significant digits when that
    would leave fewer (0.00012346 reads 0.0001235, not 0.0001)."""
    places = max(4, 3 - d.adjusted())
    return dec_str(d.quantize(Decimal(1).scaleb(-places)))


def portfolio_position_to_row(p: Position, strategy: str, session_id: str) -> dict[str, Any]:
    """Convert a Position to a portfolio row dict with strategy attribution; the
    quantity is shortened for the shared table, with the exact one as ``qty_full``."""
    row = position_to_row(p)
    row["qty_full"] = row["qty"]
    row["qty"] = _fmt_qty_brief(p.qty)
    row["strategy"] = strategy
    row["session_id"] = session_id
    return row


def closed_position_to_row(row: PositionRow) -> dict[str, Any]:
    """Convert a closed position DB row to a template-friendly dict."""
    return {
        "symbol": row["symbol"],
        "avg_entry": fmt_decimal(row["avg_entry_price"]),
        "pnl": fmt_pnl(row["realized_pnl"]),
    }


def portfolio_closed_position_to_row(
    row: PositionRow, strategy: str, session_id: str
) -> dict[str, Any]:
    """Convert a closed position DB row to a portfolio row with strategy attribution."""
    base = closed_position_to_row(row)
    base["strategy"] = strategy
    base["session_id"] = session_id
    return base


# ── Metric formatting ────────────────────────────────────────────────────────


def session_pnl_metrics(
    snapshots: list[PortfolioSnapshot],
) -> tuple[Decimal, Decimal]:
    """Total P&L, zero at the session's birth, and its return (a fraction of the
    current capital), from the newest of the session's portfolio snapshots."""
    if not snapshots:
        return ZERO, ZERO
    latest = max(snapshots, key=lambda s: s.timestamp)
    base = capital_base(latest)
    return latest.total_pnl, latest.total_pnl / base if base > ZERO else ZERO


def alpha_summary(snapshots: list[PortfolioSnapshot]) -> dict[str, Any] | None:
    """Strategy-vs-benchmark display dict, or None if alpha can't be computed."""
    metrics = compute_alpha(snapshots)
    if metrics is None:
        return None
    return {
        "benchmark_symbol": metrics.benchmark_symbol,
        "alpha_pct": fmt_pnl_pct(metrics.alpha),
        "benchmark_return_pct": fmt_pnl_pct(metrics.benchmark_return),
        "window_start": metrics.window_start.date().isoformat(),
    }


def order_metrics(
    rts: list[RoundTrip],
    order_fees: list[OrderFee],
    snapshots: list[PortfolioSnapshot],
) -> dict[str, str]:
    """Session-level trade-quality metrics for the summary bar."""
    wr = win_rate(rts)
    pf = profit_factor(rts)
    profile = win_loss_profile(rts)
    fees = fee_summary(order_fees, rts)
    dd = max_drawdown(snapshots)

    avg_win_loss_fmt = "—"
    largest_loss_fmt = "—"
    if profile is not None:
        avg_win_loss_fmt = f"+${profile.avg_win:,.2f} / -${profile.avg_loss:,.2f}"
        if profile.payoff_ratio is not None:
            avg_win_loss_fmt += f" ({profile.payoff_ratio}x)"
        if profile.largest_loss < 0:
            largest_loss_fmt = f"-${-profile.largest_loss:,.2f}"

    fees_fmt = f"${fees.total_fees:,.2f}"
    if fees.drag_pct is not None:
        fees_fmt += f" ({fees.drag_pct}%)"

    max_dd_fmt = "—"
    if dd is not None:
        max_dd_fmt = f"-${dd.drawdown:,.2f}"
        if dd.drawdown_pct is not None:
            max_dd_fmt += f" (-{dd.drawdown_pct}%)"

    return {
        "win_rate_fmt": f"{wr * 100:.1f}%" if wr is not None else "—",
        "profit_factor_fmt": f"{pf:.2f}" if pf is not None else "—",
        "avg_win_loss_fmt": avg_win_loss_fmt,
        "largest_loss_fmt": largest_loss_fmt,
        "fees_fmt": fees_fmt,
        "max_dd_fmt": max_dd_fmt,
    }


def format_symbol_attribution(rts: list[RoundTrip]) -> list[dict[str, object]]:
    """Per-symbol P&L rows for the trades tab; empty unless 2+ symbols traded."""
    rows = symbol_attribution(rts)
    if len(rows) < 2:
        return []
    return [
        {
            "symbol": r.symbol,
            "trips": str(r.trips),
            "pnl": fmt_pnl(r.pnl),
            "win_rate": f"{r.win_rate * 100:.0f}%",
        }
        for r in rows
    ]


def cycle_realized_pnl(rts: list[RoundTrip], start: datetime, end: datetime | None) -> Decimal:
    """P&L of the round trips that closed in ``[start, end)`` — a cycle's window,
    from its start to the next cycle's (open-ended for the latest)."""
    return sum(
        (rt.pnl for rt in rts if rt.closed_at >= start and (end is None or rt.closed_at < end)),
        ZERO,
    )


# ── Cycle row formatting ─────────────────────────────────────────────────────


def cycle_summary(structured_output: str | None) -> str:
    """Pull ``summary`` from a cycle's persisted CycleReport JSON; '' on failure."""
    if not structured_output:
        return ""
    try:
        return CycleReport.model_validate_json(structured_output).summary
    except ValidationError:
        return ""


def _fmt_when(ts: datetime, now: datetime) -> str:
    """Short UTC time for a list row: 'Tue 21:05' within the week, else 'Oct 28 21:05',
    with the year ('Oct 28 2025 21:05') outside the current one."""
    if (now.date() - ts.date()).days < 7:
        return ts.strftime("%a %H:%M")
    year = f" {ts.year}" if ts.year != now.year else ""
    return f"{ts:%b} {ts.day}{year} {ts:%H:%M}"


def build_cycle_rows(
    cycles: list[Cycle],
    orders_by_cycle: dict[str, list[OrderLog]],
    snapshots_by_cycle: dict[str, list[PortfolioSnapshot]],
    tool_call_counts: dict[str, int],
    num_offset: int = 0,
    prev_total_pnl: Decimal | None = None,
) -> list[dict[str, Any]]:
    """Build template-friendly cycle row dicts (newest first).

    *num_offset* shifts cycle numbering for pagination — cycle #1 is the
    first ever, not the first on the current page.  *prev_total_pnl* seeds
    the per-cycle P&L delta from the preceding cycle's snapshot.
    """
    # total_pnl (realized + unrealized) avoids reporting capital adds as gains.
    cycle_total_pnls: list[Decimal | None] = []
    for cycle in cycles:
        snaps = snapshots_by_cycle.get(cycle.id, [])
        cycle_total_pnls.append(snaps[0].total_pnl if snaps else None)

    rows = []
    now = datetime.now(UTC)
    for i, (cycle, total_pnl) in enumerate(
        zip(cycles, cycle_total_pnls, strict=True), num_offset + 1
    ):
        ct = orders_by_cycle.get(cycle.id, [])
        if total_pnl is not None and prev_total_pnl is not None:
            cycle_pnl = total_pnl - prev_total_pnl
        else:
            cycle_pnl = ZERO
        rows.append(
            {
                "num": i,
                "id": cycle.id,
                "status": cycle.status,
                "orders": len(ct),
                "tool_calls": tool_call_counts.get(cycle.id, 0),
                "pnl": fmt_pnl(cycle_pnl),
                "duration": fmt_duration(cycle.started_at, cycle.ended_at),
                "started": cycle.started_at.strftime(DATETIME_FMT),
                "when": _fmt_when(cycle.started_at, now),
                "summary": cycle_summary(cycle.structured_output),
                "error": cycle.error,
                "wake_reason": cycle.wake_reason,
            }
        )
        if total_pnl is not None:
            prev_total_pnl = total_pnl
    rows.reverse()
    return rows


# ── Order formatting ─────────────────────────────────────────────────────────


def format_order_rows(
    orders: list[OrderLog],
    *,
    include_limit: bool = False,
    include_strategy: bool = False,
    time_fmt: str = DATETIME_FMT,
    actions: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Format orders for templates.

    Args:
        include_limit: Include limit_price column (for cycle-level detail).
        include_strategy: Include strategy/session_id columns (for cross-session views).
        time_fmt: strftime format for the time column.
        actions: order_id → position effect (buy/sell/short/cover) for equity orders;
            when absent the row shows the plain order side.
    """
    rows: list[dict[str, str]] = []
    now = datetime.now(UTC)
    for t in orders:
        # "filled/total" until fully filled, then just the total
        qty_str = _fmt_qty(t.qty)
        if t.filled_qty != t.qty:
            qty_str = f"{_fmt_qty(t.filled_qty)}/{_fmt_qty(t.qty)}"
        side, side_class = _action_label(t.side.value, t.order_id, actions)
        row = {
            "time": t.created_at.strftime(time_fmt),
            "when": _fmt_when(t.created_at, now),
            "symbol": t.symbol,
            "side": side,
            "side_class": side_class,
            "qty": qty_str,
            "type": t.order_type,
            "fill": _fmt_share_price(t.symbol, t.filled_avg_price),
            "fee": fmt_decimal(t.total_fees),
            "status": t.status,
            "cycle_id": t.cycle_id,
            "order_id": t.order_id,
            "thesis": t.thesis or "",
            "invalidation": t.invalidation or "",
        }
        if include_limit:
            row["limit"] = _fmt_share_price(t.symbol, t.limit_price)
            row["stop"] = _fmt_share_price(t.symbol, t.stop_price)
            row["trail"] = f"{t.trail_percent}%" if t.trail_percent is not None else "—"
        if include_strategy:
            row["strategy"] = t.strategy_name or "—"
            row["session_id"] = t.session_id
        rows.append(row)
    return rows


def format_open_order_rows(
    orders: list[OrderLog],
    *,
    actions: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Format order records for the open-orders template.

    *actions* maps order_id → position effect (buy/sell/short/cover) for equity orders;
    when absent the row shows the plain order side.
    """
    out: list[dict[str, str]] = []
    now = datetime.now(UTC)
    for o in orders:
        side, side_class = _action_label(o.side.value, o.order_id, actions)
        tif = o.time_in_force or "—"
        if o.extended_hours:
            tif += " ext"
        out.append(
            {
                "time": o.created_at.strftime(DATETIME_FMT),
                "when": _fmt_when(o.created_at, now),
                "symbol": o.symbol,
                "side": side,
                "side_class": side_class,
                "filled": f"{_fmt_qty(o.filled_qty)}/{_fmt_qty(o.qty)}",
                "type": o.order_type or "—",
                "tif": tif,
                "limit": _fmt_share_price(o.symbol, o.limit_price),
                "stop": _fmt_share_price(o.symbol, o.stop_price),
                "trail": f"{o.trail_percent}%" if o.trail_percent is not None else "—",
                "fill_price": _fmt_share_price(o.symbol, o.filled_avg_price),
                "status": o.status,
            }
        )
    return out


# ── Fill event formatting ────────────────────────────────────────────────────


def format_fill_rows(
    fills: list[FillEvent],
    *,
    strategy_map: dict[str, str] | None = None,
    actions: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Format fill events for templates.

    Args:
        strategy_map: session_id → strategy_name mapping for cross-session views.
        actions: order_id → position effect (buy/sell/short/cover) for equity orders;
            a fill inherits its parent order's effect. When absent the row shows the
            plain side.
    """
    rows: list[dict[str, str]] = []
    for f in fills:
        side, side_class = _action_label(f.side.value, f.order_id, actions)
        row: dict[str, str] = {
            "time": f.timestamp.strftime(DATETIME_FMT),
            "symbol": f.symbol,
            "side": side,
            "side_class": side_class,
            "fill_qty": _fmt_qty(f.fill_qty),
            "fill_price": _fmt_share_price(f.symbol, f.fill_price),
            "progress": f"{_fmt_qty(f.total_filled_qty)}/{_fmt_qty(f.total_qty)}",
            "type": f.order_type,
            "limit": _fmt_share_price(f.symbol, f.limit_price),
            "order_id": f.order_id[:12],
        }
        if strategy_map is not None:
            row["strategy"] = strategy_map.get(f.session_id, "—")
            row["session_id"] = f.session_id
        rows.append(row)
    return rows


# ── Settlement formatting ────────────────────────────────────────────────────


def format_settlement_rows(settlements: list[SettlementRecord]) -> list[dict[str, str]]:
    """Format settlement records for templates."""
    rows: list[dict[str, str]] = []
    for s in settlements:
        pnl = fmt_pnl(s.pnl)
        rows.append(
            {
                "time": s.settled_at.strftime(DATETIME_FMT),
                "symbol": s.symbol,
                "qty": _fmt_qty(s.qty),
                "avg_entry": fmt_decimal(s.avg_entry_price),
                "settlement_price": fmt_decimal(s.settlement_price),
                "pnl": pnl["value"],
                "pnl_class": pnl["css_class"],
                "result": (
                    f"Closed outside Printer, by {s.source.value}"
                    if s.source is not None
                    else s.market_result.value
                    if s.market_result
                    else "—"
                ),
                "note": s.note or "",
            }
        )
    return rows


# ── Round trip formatting ────────────────────────────────────────────────────


def format_round_trip_rows(rts: list[RoundTrip]) -> list[dict[str, Any]]:
    """Format matched entry/exit pairs for templates (newest first)."""
    sorted_rts = sorted(rts, key=lambda r: r.closed_at, reverse=True)
    rows: list[dict[str, Any]] = []
    for rt in sorted_rts:
        pnl = fmt_pnl(rt.pnl)
        pnl_pct = fmt_pnl_pct(pnl_fraction(rt.pnl, rt.qty, rt.entry_price))
        # Long/short only reads as meaningful where a position can be held short
        # (stocks, options); crypto/prediction round trips show no direction badge.
        direction = rt.direction if is_shortable_symbol(rt.symbol) else ""
        rows.append(
            {
                "time": rt.closed_at.strftime(DATETIME_FMT),
                "symbol": rt.symbol,
                "direction": direction,
                "direction_class": _DIRECTION_CLASSES.get(direction, ""),
                "qty": _fmt_qty(rt.qty),
                "entry": fmt_decimal(rt.entry_price),
                "exit": fmt_decimal(rt.exit_price),
                "pnl": pnl,
                "pnl_pct": pnl_pct,
            }
        )
    return rows


# ── Tool call formatting ─────────────────────────────────────────────────────


def format_tool_call_rows(
    tool_calls: list[ToolCallRecord],
    *,
    cycle_map: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Format tool calls for templates.

    Args:
        cycle_map: cycle_id → (strategy_name, session_id) mapping for cross-session views.
    """
    use_full_time = cycle_map is not None
    rows = []
    for tc in tool_calls:
        if tc.refused:
            status = "refused"
        elif tc.benign:
            status = "benign"
        elif tc.is_failure:
            status = "error"
        else:
            status = "ok"
        preview = ""
        if tc.result_text:
            preview = tc.result_text[:80]
        elif tc.error:
            preview = tc.error[:80]
        row: dict[str, str] = {
            "id": tc.id,
            "time": tc.timestamp.strftime(DATETIME_FMT if use_full_time else "%H:%M:%S"),
            "tool": tc.tool_name,
            "duration": f"{tc.duration_ms}ms",
            "status": status,
            "preview": preview,
            "args_json": ""
            if (not tc.args_json or tc.args_json.strip() in ("", "{}"))
            else tc.args_json,
            "result_text": tc.result_text.strip()
            if tc.result_text and tc.result_text.strip()
            else "",
            "error": tc.error or "",
            "subagent_name": tc.subagent_name,
        }
        if cycle_map is not None:
            ctx = cycle_map.get(tc.cycle_id) if tc.cycle_id else None
            row["strategy"] = ctx[0] if ctx else "—"
            row["session_id"] = ctx[1] if ctx else ""
        rows.append(row)
    return rows


# Result phrase per outcome. A check abandoned mid-shutdown carries an
# AgentRunStatus ("cancelled") instead — neither an outcome nor a failure.
_WATCHER_CHECK_RESULTS: dict[str, str] = {
    WatcherCheckStatus.OK: "No trigger",
    WatcherCheckStatus.TRIGGERED: "Triggered",
    WatcherCheckStatus.ERROR: "Did not complete",
}


def watcher_check_result(status: str) -> str:
    """Result phrase for a persisted check status ("No trigger", "Did not complete"...)."""
    return _WATCHER_CHECK_RESULTS.get(status, status.capitalize())


def format_watcher_checks(checks: list[WatcherCheckRow]) -> list[dict[str, Any]]:
    """Format watcher checks for the checks table.

    Outcome comes from the persisted ``WatcherCheckStatus`` rather than
    re-deriving it from ``error``. A failed check has no summary, so the detail
    column falls back to the error — the status says it failed, this says why.
    """
    return [
        {
            "id": c["id"],
            "check_number": c["check_number"],
            "timestamp": c["timestamp"],
            "duration_ms": c["duration_ms"],
            "detail": c["summary"] or c["error"] or "",
            "status": c["status"],
        }
        for c in checks
    ]


class StatusFilter(NamedTuple):
    """Parsed tool-calls status filter — ``value`` is "" when unrecognized."""

    errors_only: bool
    refused_only: bool
    value: str


def parse_status_filter(status: str) -> StatusFilter:
    return StatusFilter(
        errors_only=status == "errors",
        refused_only=status == "refused",
        value=status if status in ("errors", "refused") else "",
    )


def format_tool_catalog_rows(
    tools: list[dict[str, Any]],
    usage_stats: dict[str, ToolUsageStats],
) -> list[dict[str, Any]]:
    """Enrich catalog tools with usage metrics and sort by call count."""
    enriched = []
    for t in tools:
        stats = usage_stats.get(t["name"])
        call_count = stats["call_count"] if stats else 0
        error_count = stats["error_count"] if stats else 0
        refused_count = stats["refused_count"] if stats else 0
        avg_ms = stats["avg_duration_ms"] if stats else None
        last_used = stats["last_used"] if stats else None
        enriched.append(
            {
                **t,
                "call_count": call_count,
                "error_count": error_count,
                "refused_count": refused_count,
                "error_class": "negative" if error_count > 0 else "",
                "avg_duration": f"{avg_ms}ms" if avg_ms is not None else "—",
                "last_used": datetime.fromisoformat(last_used).strftime(DATETIME_FMT)
                if last_used
                else "—",
            }
        )
    enriched.sort(key=lambda r: r["call_count"], reverse=True)
    return enriched


def format_subagent_usage_rows(
    registered: list[tuple[str, str, frozenset[AgentRole]]],
    usage_stats: list[SubagentUsageStats],
    strategy_breakdown: list[SubagentStrategyBreakdown],
) -> list[dict[str, Any]]:
    """Build per-(subagent, role) rows for the usage dashboard.

    A subagent can be invoked by several agent roles — the main trading agent,
    the dreamer, the ops monitor — so rows are keyed by ``(subagent_name, role)``
    rather than collapsing every role under the strategy's main agent. A
    subagent shared across roles splits into one row per role, each with its own
    strategy attribution. ``registered`` is ``[(name, description, roles), ...]``
    from the subagent registry; an unused subagent appears once, labelled with
    the roles it's wired for and a "Never" indicator.
    """
    usage_by_key = {(s["subagent_name"], s["role"]): s for s in usage_stats}
    strat_by_key: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for entry in strategy_breakdown:
        key = (entry["subagent_name"], entry["role"])
        strat = entry["strategy_name"] or "—"
        strat_by_key.setdefault(key, []).append((strat, entry["cycles_active"]))

    rows: list[dict[str, Any]] = []
    for name, description, declared_roles in registered:
        observed_roles = sorted(role for (sub, role) in usage_by_key if sub == name)
        if not observed_roles:
            rows.append(
                {
                    "name": name,
                    "description": description,
                    "role": ", ".join(agent_type_label(r) for r in sorted(declared_roles)) or "—",
                    "call_count": 0,
                    "cycles_active": 0,
                    "error_count": 0,
                    "error_class": "",
                    "strategies": "—",
                    "is_active": False,
                    "last_used": "—",
                }
            )
            continue
        for role in observed_roles:
            stats = usage_by_key[(name, role)]
            strategies = sorted(
                strat_by_key.get((name, role), []), key=lambda s: s[1], reverse=True
            )
            strategies_display = (
                ", ".join(f"{strat} ({count})" for strat, count in strategies)
                if strategies
                else "—"
            )
            error_count = stats["error_count"]
            last_used_raw = stats["last_used"]
            rows.append(
                {
                    "name": name,
                    "description": description,
                    "role": agent_type_label(role),
                    "call_count": stats["call_count"],
                    "cycles_active": stats["cycles_active"],
                    "error_count": error_count,
                    "error_class": "negative" if error_count > 0 else "",
                    "strategies": strategies_display,
                    "is_active": stats["cycles_active"] > 0,
                    "last_used": datetime.fromisoformat(last_used_raw).strftime(DATETIME_FMT)
                    if last_used_raw
                    else "—",
                }
            )
    rows.sort(key=lambda r: (not r["is_active"], -r["cycles_active"], r["name"], r["role"]))
    return rows


# ── Risk formatting ──────────────────────────────────────────────────────────


def _utilization_row(
    label: str,
    formatter: _FmtFunc,
    *,
    utilization: RiskUtilization,
) -> dict[str, Any]:
    """Build a single utilization bar row."""
    if utilization.limit is not None:
        pct = utilization.pct
        if pct >= 90:
            color_class = "negative"
        elif pct >= 70:
            color_class = "warning"
        else:
            color_class = "positive"
        return {
            "label": label,
            "current": formatter(utilization.current),
            "limit": formatter(utilization.limit),
            "pct": min(pct, 100.0),
            "color_class": color_class,
            "has_limit": True,
        }
    return {
        "label": label,
        "current": formatter(utilization.current),
        "limit": "No limit",
        "pct": 0.0,
        "color_class": "dim",
        "has_limit": False,
    }


def build_risk_utilization(
    limits: RiskLimits,
    positions: list[Position],
    realized_pnl_val: Decimal,
    current_drawdown: Decimal = ZERO,
) -> list[dict[str, Any]]:
    """Build risk utilization rows for progress bars."""
    labels = {
        "max_loss": "Realized Loss",
        # Checked at cost, where exposure elsewhere on the dashboard is market value.
        "max_exposure": "Exposure at Cost",
        "max_positions": "Position Count",
        "max_position_value": "Largest Position",
        "max_drawdown": "Current Drawdown",
    }
    formatters: dict[str, _FmtFunc] = {"money": fmt_decimal, "count": _fmt_count, "pct": fmt_pct}
    return [
        _utilization_row(
            labels.get(u.field, u.field.replace("_", " ").title()),
            formatters[u.kind],
            utilization=u,
        )
        for u in compute_risk_utilization(limits, positions, realized_pnl_val, current_drawdown)
    ]


def build_risk_limits_table(
    limits: RiskLimits,
    pct_sources: dict[str, Decimal] | None = None,
    restricted_symbols: list[str] | None = None,
) -> list[dict[str, str]]:
    """Format effective risk limits for display.

    When *pct_sources* maps an abs-field name (e.g. ``max_exposure``) to the
    percent value that produced it, the row value gets a ``(N% equity)``
    suffix so users can tell a resolved limit apart from a literal one.
    ``restricted_symbols`` is the account-wide compliance hard block the
    cycle ran under (from the same config snapshot as *limits*).
    """
    pct_sources = pct_sources or {}
    rows: list[dict[str, str]] = []

    def _value(field: str, val: Decimal | int | None, *, is_int: bool) -> str:
        if val is None:
            return "No limit"
        formatted = str(int(val)) if is_int else fmt_decimal(Decimal(str(val)))
        pct = pct_sources.get(field)
        if pct is not None:
            formatted = f"{formatted} ({_fmt_pct_int(pct)}% equity)"
        return formatted

    fields: list[tuple[str, str, Decimal | int | None, bool]] = [
        ("Max Position Value", "max_position_value", limits.max_position_value, False),
        ("Max Order Value", "max_order_value", limits.max_order_value, False),
        ("Max Exposure", "max_exposure", limits.max_exposure, False),
        ("Max Positions", "max_positions", limits.max_positions, True),
        ("Max Loss", "max_loss", limits.max_loss, False),
    ]
    for label, field, val, is_int in fields:
        rows.append({"label": label, "value": _value(field, val, is_int=is_int)})

    rows.append(
        {
            "label": "Max Drawdown",
            "value": fmt_pct(limits.max_drawdown)
            if limits.max_drawdown is not None
            else "No limit",
        }
    )

    # Prediction-market only — show only when configured
    if limits.max_event_exposure is not None:
        rows.append(
            {
                "label": "Max Event Exposure",
                "value": _value("max_event_exposure", limits.max_event_exposure, is_int=False),
            }
        )

    # Options only — show both bounds if either is set
    if limits.min_dte_days is not None or limits.max_dte_days is not None:
        rows.append(
            {
                "label": "DTE Range",
                "value": (
                    f"{limits.min_dte_days if limits.min_dte_days is not None else 'Any'} to "
                    f"{limits.max_dte_days if limits.max_dte_days is not None else 'Any'} days"
                ),
            }
        )

    if restricted_symbols:
        rows.append(
            {
                "label": "Restricted Symbols",
                "value": ", ".join(restricted_symbols) + " (never tradable — account-wide)",
            }
        )
    rows.append(
        {
            "label": "Blocked Symbols",
            "value": ", ".join(limits.blocked_symbols) if limits.blocked_symbols else "None",
        }
    )
    rows.append(
        {
            "label": "Allowed Symbols",
            "value": (
                ", ".join(limits.allowed_symbols)
                if limits.allowed_symbols
                else "All (no restriction)"
            ),
        }
    )

    # Prediction-market series gating — show only when configured (rather than
    # always-on like symbols) because it doesn't apply to equity strategies.
    if limits.blocked_series:
        rows.append({"label": "Blocked Series", "value": ", ".join(limits.blocked_series)})
    if limits.allowed_series:
        rows.append({"label": "Allowed Series", "value": ", ".join(limits.allowed_series)})

    return rows


def _fmt_pct_int(value: Decimal) -> str:
    """Format a percentage as an integer when whole, else 2 decimals."""
    if value == value.to_integral_value():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


# ── MCP tool catalog formatting ──────────────────────────────────────────────


def enrich_for_catalog(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich raw tool list with parsed parameter details for the HTML catalog."""
    tools = []
    for t in raw:
        schema = t.get("inputSchema", {})
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        params = []
        for pname, pschema in props.items():
            if pname == "ctx":
                continue
            ptype: str = pschema.get("type", "")
            if not ptype and "anyOf" in pschema:
                ptype = " | ".join(s.get("type", "null") for s in pschema["anyOf"])
            params.append(
                {
                    "name": pname,
                    "type": ptype,
                    "required": pname in required,
                    "default": pschema.get("default"),
                    "description": pschema.get("description", ""),
                }
            )
        tools.append(
            {
                **t,
                "description": t.get("description", ""),
                "tags": t.get("tags", []),
                "params": params,
                "schema": schema,
            }
        )
    return tools
