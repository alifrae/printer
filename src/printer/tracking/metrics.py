"""Compute performance metrics from round trips, order logs and portfolio snapshots."""

from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal
from typing import NamedTuple

from printer.support.utils import ZERO, is_crypto_symbol, is_options_symbol, pluralize
from printer.tracking.models import OrderFee, PortfolioSnapshot
from printer.trading.prediction import is_prediction_vbook_symbol
from printer.trading.sessions import trading_date


class RoundTrip(NamedTuple):
    """One entry order's fills matched FIFO against one exit order's fills, or a settlement."""

    symbol: str
    qty: Decimal  # split-adjusted
    entry_price: Decimal  # qty-weighted book basis of the matched entry lots, split-adjusted
    exit_price: Decimal  # qty-weighted over the matched exit fills; the settlement price if settled
    pnl: Decimal  # net of both orders' fees, per matched unit
    closed_at: datetime  # last matched exit fill, or the settlement
    entry_order_id: str
    exit_order_id: str | None  # None: the position settled
    direction: str = "long"  # long | short | spread

    @property
    def settled(self) -> bool:
        return self.exit_order_id is None


def is_equity_symbol(symbol: str) -> bool:
    """True only for stocks — the one market where short selling is possible."""
    return not (
        is_crypto_symbol(symbol) or is_options_symbol(symbol) or is_prediction_vbook_symbol(symbol)
    )


def is_shortable_symbol(symbol: str) -> bool:
    """True for markets where a position can be held short — stocks and options.

    Crypto and prediction-market positions are always long, so a "short" round-trip
    label there is never meaningful (and a stray one signals a position opened outside
    the order history).
    """
    return is_equity_symbol(symbol) or is_options_symbol(symbol)


def win_rate(rts: list[RoundTrip]) -> Decimal | None:
    """Fraction of round trips with positive P&L. None if empty."""
    if not rts:
        return None
    winners = sum(1 for rt in rts if rt.pnl > 0)
    return (Decimal(winners) / Decimal(len(rts))).quantize(Decimal("0.0001"))


def profit_factor(rts: list[RoundTrip]) -> Decimal | None:
    """Gross profit / gross loss. None if no losses or empty."""
    if not rts:
        return None
    gross_profit = sum((rt.pnl for rt in rts if rt.pnl > 0), ZERO)
    gross_loss = sum((abs(rt.pnl) for rt in rts if rt.pnl < 0), ZERO)
    if gross_loss == 0:
        return None
    return (gross_profit / gross_loss).quantize(Decimal("0.01"))


def expectancy(rts: list[RoundTrip]) -> Decimal | None:
    """Average P&L per round trip. None if empty."""
    if not rts:
        return None
    total = sum((rt.pnl for rt in rts), ZERO)
    return (total / Decimal(len(rts))).quantize(Decimal("0.01"))


class WinLossProfile(NamedTuple):
    """Shape of wins vs losses — exposes outlier-carried expectancy."""

    avg_win: Decimal  # ZERO when no winners
    avg_loss: Decimal  # positive magnitude; ZERO when no losers
    payoff_ratio: Decimal | None  # avg_win / avg_loss; None without both sides
    largest_loss: Decimal  # most negative single trip; ZERO when no losers


def win_loss_profile(rts: list[RoundTrip]) -> WinLossProfile | None:
    """Average win vs average loss and the worst single trip. None if empty."""
    if not rts:
        return None
    wins = [rt.pnl for rt in rts if rt.pnl > 0]
    losses = [rt.pnl for rt in rts if rt.pnl < 0]
    cents = Decimal("0.01")
    avg_win = (sum(wins, ZERO) / len(wins)).quantize(cents) if wins else ZERO
    avg_loss = (sum((-p for p in losses), ZERO) / len(losses)).quantize(cents) if losses else ZERO
    payoff = (avg_win / avg_loss).quantize(cents) if wins and losses else None
    largest_loss = min(losses).quantize(cents) if losses else ZERO
    return WinLossProfile(avg_win, avg_loss, payoff, largest_loss)


class FeeSummary(NamedTuple):
    """Total fees paid and their share of gross realized P&L."""

    total_fees: Decimal
    drag_pct: Decimal | None  # fees / (net realized + fees); None when gross <= 0


def fee_summary(fees: list[OrderFee], rts: list[RoundTrip]) -> FeeSummary:
    """Fee dollars every order took plus drag vs gross realized P&L.

    A replacement's fees count past those it opened with, which the order it
    replaced took. Fees cover open positions too; the drag denominator is
    realized-only, so treat it as a gauge, not accounting.
    """
    total = sum((f.fees - f.opening_fees for f in fees), ZERO).quantize(Decimal("0.01"))
    gross = sum((rt.pnl for rt in rts), ZERO) + total
    drag = (total / gross * 100).quantize(Decimal("0.1")) if total > 0 and gross > 0 else None
    return FeeSummary(total, drag)


class SymbolAttribution(NamedTuple):
    """Realized round-trip performance for one symbol."""

    symbol: str
    trips: int
    pnl: Decimal
    win_rate: Decimal


def symbol_attribution(rts: list[RoundTrip]) -> list[SymbolAttribution]:
    """Per-symbol realized P&L, largest movers first."""
    by_symbol: dict[str, list[RoundTrip]] = defaultdict(list)
    for rt in rts:
        by_symbol[rt.symbol].append(rt)
    rows = [
        SymbolAttribution(
            symbol=symbol,
            trips=len(trips),
            pnl=sum((rt.pnl for rt in trips), ZERO).quantize(Decimal("0.01")),
            win_rate=(Decimal(sum(1 for rt in trips if rt.pnl > 0)) / len(trips)).quantize(
                Decimal("0.0001")
            ),
        )
        for symbol, trips in by_symbol.items()
    ]
    rows.sort(key=lambda a: abs(a.pnl), reverse=True)
    return rows


class DrawdownStats(NamedTuple):
    """Largest historical peak-to-trough decline of cumulative P&L."""

    drawdown: Decimal  # dollars
    # vs peak equity restated at the trough's capital; None when unresolvable
    drawdown_pct: Decimal | None
    peak_at: datetime
    trough_at: datetime


def drawdown_ratio(peak_pnl: Decimal, pnl: Decimal, capital: Decimal) -> Decimal | None:
    """Dollars below the P&L peak over that peak restated at *capital*.

    The peak is P&L-based, so capital moves never create or erase one. The base
    ``capital + peak_pnl`` is the equity the book would have at its peak with
    today's capital, so an add widens it and a withdrawal narrows it. ZERO at or
    above the peak; None when the base is non-positive (the ratio is undefined).
    """
    drawdown = peak_pnl - pnl
    if drawdown <= 0:
        return ZERO
    base = capital + peak_pnl
    return drawdown / base if base > 0 else None


def max_drawdown(snapshots: list[PortfolioSnapshot]) -> DrawdownStats | None:
    """Deepest total_pnl decline across the snapshot history.

    Same basis as the live drawdown breaker (peak total_pnl, the peak restated
    at the trough's capital) so the two never disagree. None with fewer than
    two snapshots or no decline.
    """
    ordered = sorted(snapshots, key=lambda s: s.timestamp)
    if len(ordered) < 2:
        return None
    peak = ordered[0]
    best: DrawdownStats | None = None
    for snap in ordered[1:]:
        if snap.total_pnl > peak.total_pnl:
            peak = snap
            continue
        decline = peak.total_pnl - snap.total_pnl
        if decline > 0 and (best is None or decline > best.drawdown):
            ratio = drawdown_ratio(peak.total_pnl, snap.total_pnl, snap.equity - snap.total_pnl)
            pct = (ratio * 100).quantize(Decimal("0.1")) if ratio is not None else None
            best = DrawdownStats(
                drawdown=decline.quantize(Decimal("0.01")),
                drawdown_pct=pct,
                peak_at=peak.timestamp,
                trough_at=snap.timestamp,
            )
    return best


class AlphaMetrics(NamedTuple):
    """Strategy performance vs. a buy-and-hold benchmark over a snapshot window."""

    benchmark_symbol: str
    # Fractions of the capital base (0.05 = 5%).
    strategy_return: Decimal
    benchmark_return: Decimal
    alpha: Decimal
    window_start: datetime  # first snapshot in the window — label it, don't imply inception


class BenchmarkSnapshot(NamedTuple):
    """A snapshot with non-null benchmark fields — narrows out the Optionals."""

    snap: PortfolioSnapshot
    symbol: str
    price: Decimal


def capital_base(snap: PortfolioSnapshot) -> Decimal:
    """Capital denominator for return calcs: explicit allocation, else equity ex-P&L."""
    if snap.capital_allocation is not None:
        return snap.capital_allocation
    return snap.equity - snap.total_pnl


def cash_fraction(snap: PortfolioSnapshot) -> Decimal | None:
    """Cash as a fraction of equity; None when equity is non-positive."""
    if snap.equity <= 0:
        return None
    return snap.cash / snap.equity


def latest_benchmark_run(snapshots: list[PortfolioSnapshot]) -> list[BenchmarkSnapshot]:
    """Snapshots with a benchmark price, time-sorted, restricted to the latest contiguous symbol.

    Mid-session symbol changes (rare: a strategy's ``benchmark`` or markets
    changed) are handled by dropping older snapshots that used a different
    benchmark. A capital allocation set or removed ends a run the same way, since
    the capital base switches between the allocation and equity ex-P&L there.
    Caller decides what minimum length is meaningful.
    """
    annotated = [
        BenchmarkSnapshot(s, s.benchmark_symbol, s.benchmark_price)
        for s in snapshots
        if s.benchmark_symbol and s.benchmark_price is not None
    ]
    if not annotated:
        return []
    annotated.sort(key=lambda b: b.snap.timestamp)
    latest = annotated[-1]
    allocated = latest.snap.capital_allocation is not None
    contiguous: list[BenchmarkSnapshot] = []
    for b in reversed(annotated):
        if b.symbol != latest.symbol or (b.snap.capital_allocation is not None) != allocated:
            break
        contiguous.append(b)
    contiguous.reverse()
    return contiguous


def benchmark_pnl_curve(run: list[BenchmarkSnapshot]) -> dict[str, Decimal]:
    """Dollar P&L per snapshot id of the session's capital held in the benchmark.

    Each segment's price return applies to the holding at the snapshot opening it:
    the capital base plus this P&L so far, or nothing while that sum is negative.
    Until the sum first goes negative, the holding is a stake bought with the first
    capital base, which each later change in the base adds to or sells from at that
    snapshot's price. With a constant base and no skipped segment, the result is the
    base times the benchmark's price return over the run, however often the run is
    sampled. Values are cumulative from zero at the first snapshot; callers rebase
    as needed. Empty if the run is too short or has no capital.
    """
    if len(run) < 2 or run[0].price <= ZERO:
        return {}
    holding = capital_base(run[0].snap)
    if holding <= ZERO:
        return {}

    pnl = ZERO
    prev_price = run[0].price
    out: dict[str, Decimal] = {run[0].snap.id: ZERO}
    for b in run[1:]:
        if prev_price > ZERO and _sane_benchmark_segment(prev_price, b.price):
            pnl += holding * (b.price - prev_price) / prev_price
        out[b.snap.id] = pnl
        holding = max(capital_base(b.snap) + pnl, ZERO)
        prev_price = b.price
    return out


# An index benchmark doesn't halve or double between snapshots; a segment that
# says so is a data defect (historically: one-sided quotes halving the stored
# price), not a return. A skipped segment adds no P&L, so the holding keeps its
# value across it: its units are restated at the new price, as a split does.
_SEGMENT_RATIO_MIN = Decimal("0.7")
_SEGMENT_RATIO_MAX = Decimal("1.4")


def _sane_benchmark_segment(prev_price: Decimal, price: Decimal) -> bool:
    """Whether a snapshot-to-snapshot benchmark move is plausible."""
    if price <= ZERO:
        return False
    ratio = price / prev_price
    return _SEGMENT_RATIO_MIN <= ratio <= _SEGMENT_RATIO_MAX


def compute_alpha(snapshots: list[PortfolioSnapshot]) -> AlphaMetrics | None:
    """Strategy return minus benchmark return over the snapshot window.

    The benchmark leg holds the benchmark with the session's capital, buying each
    capital add and selling each withdrawal at the snapshot that records it (see
    ``benchmark_pnl_curve``). Both legs are dollar P&L expressed against the current
    capital base, which keeps this consistent with the headline P&L and the equity
    chart's benchmark line.
    """
    run = latest_benchmark_run(snapshots)
    curve = benchmark_pnl_curve(run)
    if not curve:
        return None
    base = capital_base(run[-1].snap)
    if base <= ZERO:
        return None

    strategy_pnl = run[-1].snap.total_pnl - run[0].snap.total_pnl
    benchmark_pnl = curve[run[-1].snap.id]
    strategy_return = strategy_pnl / base
    benchmark_return = benchmark_pnl / base
    return AlphaMetrics(
        benchmark_symbol=run[-1].symbol,
        strategy_return=strategy_return,
        benchmark_return=benchmark_return,
        alpha=strategy_return - benchmark_return,
        window_start=run[0].snap.timestamp,
    )


def format_alpha(a: AlphaMetrics) -> str:
    """One-line alpha summary for agent-facing contexts, window labeled."""
    return (
        f"Alpha vs {a.benchmark_symbol}: {a.alpha:+.1%} "
        f"(you {a.strategy_return:+.1%}, {a.benchmark_symbol} "
        f"{a.benchmark_return:+.1%}, since {a.window_start.date().isoformat()})"
    )


def format_round_trip_stats(rts: list[RoundTrip]) -> list[str]:
    """Win-rate and per-trade lines for agent-facing performance summaries."""
    parts: list[str] = []
    wr = win_rate(rts)
    if wr is not None:
        parts.append(f"Win Rate: {wr:.0%} ({pluralize(len(rts), 'round trip')})")
    exp = expectancy(rts)
    if exp is not None:
        parts.append(f"Avg P&L/Trade: ${exp:+,.2f}")
    return parts


def format_recent_performance(days: int, pnl: Decimal, rts: list[RoundTrip]) -> str:
    """One-line trailing-window summary, labeled like the lifetime lines beside it."""
    head = f"Last {days} days — P&L: ${pnl:+,.2f}"
    if not rts:
        return f"{head} | no closed trades"
    return " | ".join([head, *format_round_trip_stats(rts)])


class PortfolioReturn(NamedTuple):
    """P&L delta and percentage return across a snapshot window."""

    total_pnl: Decimal
    total_return: Decimal  # fraction of the current capital base


def compute_portfolio_metrics(
    snapshots: list[PortfolioSnapshot],
    baseline: PortfolioSnapshot | None = None,
) -> PortfolioReturn:
    """Compute P&L change across the input window from portfolio snapshots.

    Uses each snapshot's ``total_pnl`` (realized + unrealized, capital-independent)
    so capital additions or withdrawals don't masquerade as gains/losses.
    Windowed fetches cap at the newest N rows, so for a long session the
    window's first snapshot is NOT the session start — pass ``baseline`` (the
    session's true first snapshot) for session-cumulative P&L; without it the
    result is a delta across the input window only.
    """
    if not snapshots:
        return PortfolioReturn(ZERO, ZERO)

    # Caller may pass newest-first from DB.
    sorted_snaps = sorted(snapshots, key=lambda s: s.timestamp)

    anchor = baseline if baseline is not None else sorted_snaps[0]
    total_pnl = sorted_snaps[-1].total_pnl - anchor.total_pnl
    # Return base = current capital, so a mid-window capital change doesn't distort the
    # percentage (keeps this consistent with the headline P&L and alpha).
    base = capital_base(sorted_snaps[-1])
    total_return = total_pnl / base if base > ZERO else ZERO

    return PortfolioReturn(total_pnl=total_pnl, total_return=total_return)


def session_total_pnl(latest: PortfolioSnapshot | None, live_pnl: Decimal | None) -> Decimal:
    """A session's lifetime P&L, zero at its birth: the live realized+unrealized
    cumulative when priced, else its latest snapshot's; zero without either."""
    if live_pnl is not None:
        return live_pnl
    return latest.total_pnl if latest is not None else ZERO


def session_equity(latest: PortfolioSnapshot | None, live_pnl: Decimal | None) -> Decimal | None:
    """A session's equity: its latest snapshot's, moved by the live P&L since it, so it
    shares the live P&L's timestamp. None before its first snapshot."""
    if latest is None:
        return None
    return latest.equity + (live_pnl - latest.total_pnl if live_pnl is not None else ZERO)


def daily_pnl(
    baseline: Decimal | None,
    series: list[tuple[datetime, Decimal]],
    days: list[date],
) -> dict[date, Decimal | None]:
    """Per-ET-day mark-to-market P&L deltas from a cumulative ``total_pnl`` series.

    ``series`` is ascending ``(utc_ts, cumulative_pnl)``; ``days`` are ascending
    ET dates. A day's value is its last cumulative minus the carried-forward
    previous cumulative — so a day after a gap absorbs the drift across the gap.
    Days with no points map to ``None`` and leave the carry unchanged.
    ``baseline`` seeds the carry (newest snapshot at/before the window); ``None``
    (a session born in the window) seeds it with zero, its P&L at birth, so its
    days add up to its total.
    """
    by_day: dict[date, list[Decimal]] = defaultdict(list)
    for ts, pnl in series:
        by_day[trading_date(ts)].append(pnl)

    result: dict[date, Decimal | None] = {}
    carry = baseline if baseline is not None else ZERO
    for day in days:
        points = by_day.get(day)
        if not points:
            result[day] = None
            continue
        result[day] = points[-1] - carry
        carry = points[-1]
    return result
