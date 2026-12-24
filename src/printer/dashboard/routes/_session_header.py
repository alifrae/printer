"""The session page's header, built once for the full page and its live refresh:
a field only one of them supplied would be missing from the other."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from printer.config import Settings
from printer.core.trade_replay import TradeJournal, load_trade_journal, replay_trades
from printer.dashboard.deps import DashboardServices
from printer.dashboard.formatters import fmt_pnl, fmt_pnl_pct
from printer.dashboard.routes._data import (
    fetch_live_metrics_batch,
    format_account_data,
    session_header_meta,
)
from printer.dashboard.routes._formatting import alpha_summary, order_metrics, session_pnl_metrics
from printer.dashboard.routes._runs import format_session_cost_summary
from printer.dashboard.routes._setup import resume_confirms
from printer.tracking.metrics import RoundTrip, capital_base
from printer.tracking.models import Session
from printer.tracking.store import TrackingStore
from printer.trading.models import TERMINAL_ORDER_STATUSES


@dataclass(frozen=True)
class SessionHeader:
    """The header's template context, plus the loads the full page reuses."""

    context: dict[str, Any]
    journal: TradeJournal
    round_trips: list[RoundTrip]


async def load_session_header(
    store: TrackingStore, session: Session, settings: Settings, clients: DashboardServices
) -> SessionHeader:
    """Every template variable the session header renders."""
    (
        (journal, order_fees),
        snapshots,
        cost_totals,
        position_counts,
        header_meta,
        account_data,
    ) = await asyncio.gather(
        asyncio.gather(
            load_trade_journal(store, session.id), store.get_order_fees_for_replay(session.id)
        ),
        store.get_portfolio_snapshots(session_id=session.id, limit=None),
        store.session_cost_totals(session.id),
        store.get_position_counts_by_session([session.id]),
        session_header_meta(store, session, datetime.now(UTC)),
        format_account_data(store, session, settings, clients=clients),
    )
    confirms = await resume_confirms(settings, [session])

    total_pnl, total_return = session_pnl_metrics(snapshots)
    # When the live account view is unavailable, keep the hero P&L live (matching
    # the always-live overview rows) instead of falling back to a snapshot delta.
    if not account_data and snapshots:
        live = (await fetch_live_metrics_batch(store, [session], clients)).pnl
        base = capital_base(snapshots[0])  # newest first
        # Override the hero pair together only when the capital base is known,
        # so a live P&L is never shown next to a stale snapshot return %.
        if session.id in live and base > 0:
            total_pnl = live[session.id]
            total_return = total_pnl / base

    round_trips = replay_trades(journal).round_trips
    context = {
        "session": session,
        **header_meta,
        "total_pnl": fmt_pnl(total_pnl),
        "return_pct": fmt_pnl_pct(total_return),
        "alpha_data": alpha_summary(snapshots),
        "cost_summary": format_session_cost_summary(cost_totals),
        "order_total": len(journal.orders),
        **order_metrics(round_trips, order_fees, snapshots),
        "account_data": account_data,
        "resume_confirm": confirms.get(session.id),
        # From the tracking store: what delete and liquidate actually close.
        "positions": position_counts.get(session.id, 0),
        "open_order_total": sum(o.status not in TERMINAL_ORDER_STATUSES for o in journal.orders),
    }
    return SessionHeader(context=context, journal=journal, round_trips=round_trips)
