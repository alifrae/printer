"""PnL chart data API routes."""

from collections.abc import Collection, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from printer.dashboard.deps import get_store
from printer.tracking.metrics import (
    BenchmarkSnapshot,
    benchmark_pnl_curve,
    latest_benchmark_run,
)
from printer.tracking.models import PortfolioSnapshot
from printer.tracking.store import MAX_SNAPSHOTS_PER_SESSION, TrackingStore
from printer.trading.sessions import et_midnight

router = APIRouter()

# Rolling-window lookbacks for the equity charts. ``None`` = full history.
_RANGE_DELTAS: dict[str, timedelta | None] = {
    "1D": timedelta(days=1),
    "1W": timedelta(weeks=1),
    "1M": timedelta(days=30),
    "all": None,
}
# Max points returned per equity curve; wide windows are downsampled to this.
_CHART_POINT_TARGET = 1000


def _downsample(
    snaps: list[PortfolioSnapshot], target: int, keep: Collection[str] = ()
) -> list[PortfolioSnapshot]:
    """Evenly stride ``snaps`` down to about ``target`` points, keeping the first, the
    last and any whose id is in ``keep``."""
    if len(snaps) <= target:
        return snaps
    stride = len(snaps) / target
    picked = {int(i * stride) for i in range(target)} | {len(snaps) - 1}
    return [s for i, s in enumerate(snaps) if i in picked or s.id in keep]


def _rebased_benchmark_pnls(bench_run: list[BenchmarkSnapshot]) -> dict[str, Decimal]:
    """Benchmark P&L per snapshot, rebased so the first point equals the strategy's P&L there.

    The underlying curve is the session's capital held in the benchmark
    (``benchmark_pnl_curve``); rebasing by the strategy's ``total_pnl`` at the first
    benchmark snap keeps the chart's visual gap equal to dollar alpha.
    """
    if not bench_run:
        return {}
    curve = benchmark_pnl_curve(bench_run)
    if not curve:
        return {}
    baseline_pnl = bench_run[0].snap.total_pnl
    return {snap_id: baseline_pnl + value for snap_id, value in curve.items()}


def _parse_et_date(value: str, field: str) -> date:
    """Parse a ``YYYY-MM-DD`` chart bound; 400 on anything else."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid {field} date: {value}") from None


def _et_day_after(day: date) -> datetime | None:
    """Exclusive upper bound covering all of ``day`` in ET — the next ET midnight.

    ``date.max`` has no representable next day, and no snapshot can fall past it,
    so an open bound is exactly equivalent there.
    """
    return None if day == date.max else et_midnight(day + timedelta(days=1))


def _resolve_window(range_: str, start: str, end: str) -> tuple[datetime | None, datetime | None]:
    """``(since, until)`` for a range key — lower bound inclusive, upper exclusive.

    ``custom`` reads ET calendar dates from ``start``/``end``; either side may be
    blank for an open-ended window, and ``end``'s whole day is included. Every other
    key is a rolling lookback with no upper bound. 400 on anything unparseable.
    """
    if range_ == "custom":
        if not start and not end:
            raise HTTPException(status_code=400, detail="Custom range needs a start or end date")
        start_date = _parse_et_date(start, "start") if start else None
        end_date = _parse_et_date(end, "end") if end else None
        if start_date is not None and end_date is not None and start_date > end_date:
            raise HTTPException(status_code=400, detail="Custom range starts after it ends")
        return (
            et_midnight(start_date) if start_date is not None else None,
            _et_day_after(end_date) if end_date is not None else None,
        )
    if range_ not in _RANGE_DELTAS:
        raise HTTPException(status_code=400, detail=f"Invalid range: {range_}")
    delta = _RANGE_DELTAS[range_]
    return (datetime.now(UTC) - delta if delta is not None else None), None


def _to_chart_points(
    snapshots: Sequence[PortfolioSnapshot], *, since: datetime | None
) -> list[dict[str, float]]:
    """Downsample + convert snapshots to chart points. A window with a start (*since*)
    is rebased to $0 there, to show the change over it; one without is the history as
    recorded, whose P&L starts at $0 by definition and ends on the lifetime figure.

    Rebasing shifts both the strategy and benchmark lines by the first point's P&L, so
    each series starts at 0 and the gap (dollar alpha) is preserved. The benchmark
    line comes from every snapshot, before downsampling, and keeps its run's ends, so
    it ends where ``compute_alpha`` does on the same snapshots.
    """
    snaps = sorted(snapshots, key=lambda s: s.timestamp)
    run = latest_benchmark_run(snaps)
    bench_pnls = _rebased_benchmark_pnls(run)
    ends = (run[0].snap.id, run[-1].snap.id) if bench_pnls else ()
    points: list[dict[str, float]] = []
    for s in _downsample(snaps, _CHART_POINT_TARGET, keep=ends):
        point: dict[str, float] = {"timestamp": s.timestamp.timestamp(), "pnl": float(s.total_pnl)}
        bench_pnl = bench_pnls.get(s.id)
        if bench_pnl is not None:
            point["benchmark_pnl"] = float(bench_pnl)
        points.append(point)
    if points and since is not None:
        shift = points[0]["pnl"]
        for p in points:
            p["pnl"] -= shift
            if "benchmark_pnl" in p:
                p["benchmark_pnl"] -= shift
    return points


@router.get("/api/equity/compare")
async def equity_compare(
    session_ids: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    range_: Annotated[str, Query(alias="range")] = "all",
    start: str = "",
    end: str = "",
) -> dict[str, Any]:
    """Equity curves for multiple sessions (comparison chart), windowed by ``range``.

    A window with a start rebases each session to $0 there, so the lines compare
    change over it; All compares lifetime P&L.
    """
    since, until = _resolve_window(range_, start, end)
    ids = [s.strip() for s in session_ids.split(",") if s.strip()]
    if not ids or len(ids) > 10:
        return {"series": {}, "labels": {}}
    snapshots = await store.get_portfolio_snapshots_bulk(
        ids, limit_per_session=MAX_SNAPSHOTS_PER_SESSION, since=since, until=until
    )
    sessions = {s.id: s for s in await store.get_sessions_bulk(ids)}
    series: dict[str, list[dict[str, float]]] = {}
    labels: dict[str, str] = {}
    for sid in ids:
        series[sid] = _to_chart_points(snapshots.get(sid, []), since=since)
        s = sessions.get(sid)
        labels[sid] = f"{s.strategy_name} ({sid[:8]})" if s else sid[:8]
    return {"series": series, "labels": labels}


@router.get("/api/equity/aggregate")
async def equity_aggregate(
    store: Annotated[TrackingStore, Depends(get_store)],
    range_: Annotated[str, Query(alias="range")] = "all",
    start: str = "",
    end: str = "",
) -> list[dict[str, float]]:
    """Aggregate PnL curve across all non-deleted sessions, windowed by ``range``."""
    from printer.support.utils import AGGREGATE_SESSION_ID

    since, until = _resolve_window(range_, start, end)
    snapshots = await store.get_portfolio_snapshots(
        session_id=AGGREGATE_SESSION_ID, limit=None, since=since, until=until
    )
    return _to_chart_points(snapshots, since=since)


@router.get("/api/equity/{session_id}")
async def equity_data(
    session_id: str,
    store: Annotated[TrackingStore, Depends(get_store)],
    range_: Annotated[str, Query(alias="range")] = "all",
    start: str = "",
    end: str = "",
) -> list[dict[str, float]]:
    """PnL curve for a session over a window (JSON for the equity chart).

    ``range`` is one of ``1D``, ``1W``, ``1M``, ``all``, or ``custom`` — which reads
    ``start``/``end`` as ``YYYY-MM-DD`` ET dates (either may be omitted, and ``end``'s
    day is included). A window with a start is rebased to $0 at its first snapshot;
    All ends on the session's lifetime P&L. Wide windows are downsampled.
    """
    since, until = _resolve_window(range_, start, end)
    snapshots = await store.get_portfolio_snapshots(
        session_id=session_id, limit=None, since=since, until=until
    )
    return _to_chart_points(snapshots, since=since)
