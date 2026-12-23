"""What a cycle's prompt is built from, fetched concurrently at cycle start.

gather_cycle_inputs runs these at once; a failure in one cancels the rest:

  build_performance_context   P&L, alpha, drawdown and round trips from snapshots
  _fetch_live_state           the session's rows (_fetch_session_records), the
                              virtual account (_build_virtual_account), open orders,
                              the market clock, positions priced at current marks,
                              the sleep window, market overview, macro, headlines,
                              catalysts, the strategy's universe (snapshots and
                              news for its symbols), technicals and option greeks
  run_cycle_start_hook        the agent's cycle-start hook

The cycle's market-data clients are built once and shared by all of it.
"""

import asyncio
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import structlog

from printer.brokers import (
    SessionBrokers,
    classify_symbol,
    required_market_data_types,
)
from printer.config import RiskLimits, Settings
from printer.core.cycle_hook import CycleHookResult, run_cycle_start_hook
from printer.core.snapshot import enrich_and_fetch_balance
from printer.core.strategy import Strategy
from printer.core.trade_replay import load_trade_journal, replay_trades
from printer.mcp.run_context import RunContextRegistry
from printer.prompts.builder import (
    LiveCycleState,
    MarketOverview,
    PromptSection,
    SleepWindowContext,
    UpcomingCatalysts,
)
from printer.prompts.prefetch import (
    fetch_market_overview,
    fetch_option_greeks,
    fetch_sleep_window,
    fetch_universe_enrichment,
    fetch_upcoming_catalysts,
)
from printer.support.types import MarketType
from printer.support.utils import (
    ZERO,
    cancel_and_gather,
    error_text,
    is_options_symbol,
)
from printer.tracking.metrics import (
    compute_alpha,
    compute_portfolio_metrics,
    format_alpha,
    format_recent_performance,
    format_round_trip_stats,
)
from printer.tracking.models import (
    AgentNote,
    FillEvent,
    OperatorMessage,
    OrderLog,
)
from printer.tracking.store import MAX_SNAPSHOTS_PER_SESSION, TrackingStore
from printer.trading.macro import fetch_macro_snapshot
from printer.trading.market_data import MarketDataProtocol
from printer.trading.market_structure import (
    MAX_POSITION_TECH,
    SymbolTechSnapshot,
    fetch_symbol_tech,
    tech_eligible_underlyings,
)
from printer.trading.models import (
    MarketClock,
    OptionSnapshot,
    Position,
    StrategyAccount,
    build_strategy_account,
)
from printer.trading.sessions import resolve_market_session
from printer.trading.world_news import fetch_world_headlines

logger = structlog.get_logger()


# Trailing window for the "Last N days" performance line.
_RECENT_WINDOW = timedelta(days=30)


@dataclass(frozen=True)
class CycleInputs:
    """What the cycle prompt renders from, fetched concurrently at cycle start."""

    performance: str
    live: LiveCycleState
    hook: CycleHookResult | None


async def gather_cycle_inputs(
    strategy: Strategy,
    settings: Settings,
    store: TrackingStore,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    *,
    session_id: str,
    effective_risk: RiskLimits,
    session_brokers: SessionBrokers,
    workspace: Path,
    market_data: dict[MarketType, MarketDataProtocol],
) -> CycleInputs:
    """Fetch the prompt's inputs concurrently; a failure in one cancels the rest."""
    perf_task = asyncio.create_task(build_performance_context(store, session_id))
    live_task = asyncio.create_task(
        _fetch_live_state(
            settings,
            store,
            session_id,
            strategy,
            effective_risk=effective_risk,
            session_brokers=session_brokers,
            market_data=market_data,
        )
    )
    hook_task = asyncio.create_task(
        run_cycle_start_hook(
            workspace,
            strategy,
            session_id,
            run_context_registry,
            mcp_http_url,
            settings,
            store,
        )
    )
    setup_tasks = (perf_task, live_task, hook_task)
    try:
        performance, live, hook = await asyncio.gather(*setup_tasks)
    except BaseException:
        # The rest would outlive the cycle: the hook's subprocess, and
        # live-state fetches on market-data clients the cycle closes on exit.
        await cancel_and_gather(*setup_tasks)
        raise
    return CycleInputs(performance=performance, live=live, hook=hook)


async def build_performance_context(store: TrackingStore, session_id: str) -> str:
    """Build a performance summary from portfolio snapshots in the current session.

    Session-to-date lines, then a trailing ``_RECENT_WINDOW`` line once the
    session is older than the window, so recent form reads apart from old damage.
    """
    snapshots = await store.get_portfolio_snapshots(
        session_id=session_id,
        limit=MAX_SNAPSHOTS_PER_SESSION,
    )

    if not snapshots:
        # Check if we have any cycles at all
        cycles = await store.list_cycles(limit=1, session_id=session_id)
        if cycles:
            return "Cycles run but no portfolio snapshots yet"
        return ""

    # Anchor P&L to the session's true first snapshot — the windowed fetch
    # above drops the session start once it exceeds the row cap. Alpha stays
    # windowed and labels its window start.
    baseline = await store.get_first_portfolio_snapshot(session_id)
    metrics = compute_portfolio_metrics(snapshots, baseline=baseline)

    recent_start = datetime.now(UTC) - _RECENT_WINDOW
    journal, recent_baselines = await asyncio.gather(
        load_trade_journal(store, session_id),
        store.get_baseline_pnl([session_id], recent_start),
    )
    order_count = len(journal.orders)

    dd = await store.get_current_drawdown(session_id)

    lines = [
        f"Orders: {order_count} | P&L: ${metrics.total_pnl:+,.2f}",
    ]
    alpha = compute_alpha(snapshots)
    if alpha is not None:
        lines.append(format_alpha(alpha))
    if dd > 0:
        lines.append(f"Drawdown: {dd:.1%}")

    rts = replay_trades(journal).round_trips
    lines.extend(format_round_trip_stats(rts))

    recent_baseline = recent_baselines.get(session_id)
    if recent_baseline is not None:
        lines.append(
            format_recent_performance(
                _RECENT_WINDOW.days,
                snapshots[0].total_pnl - recent_baseline,
                [rt for rt in rts if rt.closed_at >= recent_start],
            )
        )

    return "\n".join(lines)


async def _fetch_live_state(
    settings: Settings,
    store: TrackingStore,
    session_id: str,
    strategy: Strategy,
    *,
    effective_risk: RiskLimits,
    session_brokers: SessionBrokers,
    market_data: Mapping[MarketType, MarketDataProtocol] | None = None,
) -> LiveCycleState:
    """Fetch live market data, virtual account state, and the session's records.

    ``market_data`` is owned by the caller (``run_cycle`` builds it once) so
    universe enrichment, market overview, sleep-window context, and position
    enrichment all share the same per-market HTTP clients within this cycle.
    Keys are markets the strategy enables; missing keys mean a fresh client
    will be built on demand and torn down by the inner helper.
    """
    market_types = strategy.market_types
    sb = session_brokers
    prediction_broker = sb.prediction
    md = dict(market_data or {})

    # Launch market overview fetch early — no dependencies on other state
    overview_task = asyncio.create_task(
        fetch_market_overview(
            settings,
            market_types,
            market_data=md,
        )
    )
    macro_task = asyncio.create_task(fetch_macro_snapshot(settings))
    headlines_task = asyncio.create_task(fetch_world_headlines())
    universe_task = asyncio.create_task(
        fetch_universe_enrichment(settings, strategy, effective_risk, market_data=md)
    )
    catalyst_task: asyncio.Task[UpcomingCatalysts | None] | None = None

    try:
        records, (virtual_positions, virtual_account) = await asyncio.gather(
            _fetch_session_records(store, session_id),
            build_virtual_account(
                store,
                session_id,
                strategy,
                session_brokers=sb,
                max_exposure=effective_risk.max_exposure,
            ),
        )

        # Launch catalyst fetch — needs held symbols but not enriched prices
        held_symbols = [p.symbol for p in virtual_positions if p.qty != 0]
        catalyst_task = asyncio.create_task(
            fetch_upcoming_catalysts(settings, held_symbols, effective_risk.allowed_symbols or None)
        )

        # Fetch the market clock, and open orders from the local book. The
        # broker's status="open" filter drops bracket/OCO legs at Alpaca
        # status "held" (armed broker-side), so the prompt hid every armed
        # protective stop while the get_orders tool (non-terminal DB filter)
        # returned it — the book is the one source both now share.
        vbook = store.virtual_book
        open_orders = await vbook.get_session_orders(session_id, open_only=True)
        market_clock = await _fetch_market_clock(sb, market_types)

        # Sections that failed to fetch — recorded so the prompt can mark them
        # missing instead of silently omitting them.
        failed_sections: set[PromptSection] = set()

        async def _best_effort[T](fetch: Awaitable[T], section: PromptSection) -> T | None:
            try:
                return await fetch
            except Exception:
                logger.warning("cycle_section_fetch_failed", section=section, exc_info=True)
                failed_sections.add(section)
                return None

        if virtual_positions:
            virtual_positions = await _enrich_positions(
                settings, virtual_positions, market_types, sb, md
            )

        sleep_context: SleepWindowContext | None = None
        if records.sleep_started_at is not None:
            sleep_context = await _best_effort(
                fetch_sleep_window(
                    settings,
                    virtual_positions,
                    market_types,
                    records.sleep_started_at,
                    datetime.now(UTC),
                    prediction_broker=prediction_broker,
                    market_data=md,
                ),
                PromptSection.SLEEP_WINDOW,
            )

        market_overview = await _best_effort(overview_task, PromptSection.MARKET_OVERVIEW)
        catalysts = await _best_effort(catalyst_task, PromptSection.CATALYSTS)
        macro_snapshot = await _best_effort(macro_task, PromptSection.MACRO)
        world_headlines = await _best_effort(headlines_task, PromptSection.HEADLINES)

        symbol_tech, tech_failed = await _fetch_index_and_holding_tech(
            settings, market_overview, virtual_positions, md
        )
        if tech_failed:
            failed_sections.add(PromptSection.SYMBOL_TECH)
        option_greeks, greeks_failed = await _fetch_held_option_greeks(
            settings, virtual_positions, md
        )
        if greeks_failed:
            failed_sections.add(PromptSection.OPTION_GREEKS)
        # Last: nothing above needs it, so a slow universe fetch overlaps the rest.
        universe_enrichment = await _best_effort(universe_task, PromptSection.UNIVERSE)
    except BaseException:
        await cancel_and_gather(
            overview_task, macro_task, headlines_task, universe_task, catalyst_task
        )
        raise

    return LiveCycleState(
        market_clock=market_clock,
        account=virtual_account,
        positions=virtual_positions,
        open_orders=open_orders,
        notes=records.notes,
        previous_orders=records.previous_orders,
        session_orders=records.session_orders,
        recent_fills=records.recent_fills,
        previous_report_at=records.previous_report_at,
        sleep_context=sleep_context,
        market_overview=market_overview,
        catalysts=catalysts,
        macro_snapshot=macro_snapshot,
        world_headlines=world_headlines,
        symbol_tech=symbol_tech,
        option_greeks=option_greeks,
        universe_enrichment=universe_enrichment,
        operator_messages=records.operator_messages,
        unavailable_sections=frozenset(failed_sections),
    )


async def _fetch_market_clock(
    sb: SessionBrokers, market_types: frozenset[MarketType]
) -> MarketClock | None:
    """The equity clock, with the live session resolved; None for crypto-only
    and prediction-only strategies.

    Strategy._validate_markets requires stocks alongside options, so sb.stocks
    is always populated when sb.options is.
    """
    if (
        MarketType.STOCKS in market_types or MarketType.OPTIONS in market_types
    ) and sb.stocks is not None:
        stock_clock = await sb.stocks.get_clock()
        stock_clock.session = await resolve_market_session(sb.stocks, stock_clock)
        return stock_clock
    return None


async def _enrich_positions(
    settings: Settings,
    positions: list[Position],
    market_types: frozenset[MarketType],
    sb: SessionBrokers,
    md: Mapping[MarketType, MarketDataProtocol],
) -> list[Position]:
    """*positions* with current prices; a market whose enrichment fails leaves
    its positions unpriced.

    Enriches in parallel per market — each call only touches its own-market
    positions; we merge by symbol so other-market entries pass through unchanged.
    """
    markets = list(required_market_data_types(market_types))

    async def _enrich(mt: MarketType) -> list[Position]:
        try:
            enriched, _b, _e, _u = await enrich_and_fetch_balance(
                settings,
                positions,
                mt,
                logger,
                needs_balance=False,
                broker=sb.by_market.get(mt),
                market_data=md.get(mt),
            )
            return enriched
        except Exception as e:
            logger.warning("position_enrichment_failed", market=mt.value, error=error_text(e))
            return positions

    results = await asyncio.gather(*(_enrich(mt) for mt in markets))
    enriched_by_symbol: dict[str, Position] = {}
    for r, mt in zip(results, markets, strict=True):
        for ep in r:
            if classify_symbol(ep.symbol) == mt:
                enriched_by_symbol[ep.symbol] = ep
    return [enriched_by_symbol.get(p.symbol, p) for p in positions]


async def _fetch_index_and_holding_tech(
    settings: Settings,
    market_overview: MarketOverview | None,
    positions: list[Position],
    md: Mapping[MarketType, MarketDataProtocol],
) -> tuple[dict[str, SymbolTechSnapshot], bool]:
    """Multi-timeframe technicals for broad indices + held positions (best-effort,
    cached), and whether symbols were requested but none came back.

    Indices mirror what the overview pulled; positions are the largest by
    |market value|, options by underlying.
    """
    tech_symbols: list[str] = []
    index_syms: set[str] = set()
    if market_overview is not None:
        index_syms = {s.symbol for s in market_overview.index_snapshots}
        tech_symbols.extend(s.symbol for s in market_overview.index_snapshots)
    # Exclude held indices from the position fetch — they're fetched above and
    # the builder excludes them from Held Underlyings, so spending a position
    # slot on one would drop a real holding from the fetch set (fetch/render skew).
    tech_symbols.extend(
        tech_eligible_underlyings(positions, limit=MAX_POSITION_TECH, exclude=index_syms)
    )
    if not tech_symbols:
        return {}, False
    symbol_tech = await fetch_symbol_tech(settings, tech_symbols, market_data=md)
    # Empty with symbols requested = fetch failed or no data — either way
    # the agent needs a marker to tell it apart from "nothing held".
    return symbol_tech, not symbol_tech


async def _fetch_held_option_greeks(
    settings: Settings,
    positions: list[Position],
    md: Mapping[MarketType, MarketDataProtocol],
) -> tuple[dict[str, OptionSnapshot], bool]:
    """Per-contract IV/Greeks for held option positions (fetched fresh), and
    whether contracts were requested but none came back."""
    option_symbols = [p.symbol for p in positions if is_options_symbol(p.symbol)]
    if not option_symbols:
        return {}, False
    option_greeks = await fetch_option_greeks(settings, option_symbols, market_data=md)
    return option_greeks, not option_greeks


@dataclass(frozen=True)
class _SessionRecords:
    """What the session's own rows give the cycle prompt: notes, operator
    messages, orders and fills since the last report, and when it last ran."""

    notes: list[AgentNote]
    previous_orders: list[OrderLog] | None
    previous_report_at: datetime | None
    session_orders: list[OrderLog] | None
    recent_fills: list[FillEvent]
    sleep_started_at: datetime | None
    operator_messages: list[OperatorMessage] = dataclass_field(default_factory=list)


async def _fetch_session_records(
    store: TrackingStore,
    session_id: str,
) -> _SessionRecords:
    """Read the session's rows the cycle prompt carries."""
    notes, operator_messages, all_session_orders, report_cycle, last_ran_at = await asyncio.gather(
        store.get_notes(session_id),
        store.get_unacknowledged_messages(session_id),
        store.get_session_orders(session_id),
        store.get_last_report_cycle(session_id),
        store.last_ran_at(session_id),
    )
    session_orders = all_session_orders or None

    # Two anchors: orders/fills/report-age are one-shot deliveries, so they hang off
    # the last report — anchoring on an attempt that produced none drops that
    # window's data for good. The sleep window is recomputed every cycle, so it
    # starts where the agent last ran: attempts rejected before any tool call
    # (a cap met at the first request) don't cut it short.
    previous_orders: list[OrderLog] | None = None
    recent_fills: list[FillEvent] = []
    report_at: datetime | None = None
    if report_cycle is not None:
        report_at = report_cycle.ended_at or report_cycle.started_at
        prev_orders, fills = await asyncio.gather(
            store.get_orders(report_cycle.id),
            store.get_fill_events_since(session_id, report_at),
        )
        previous_orders = prev_orders or None
        recent_fills = fills
    return _SessionRecords(
        notes=notes,
        previous_orders=previous_orders,
        session_orders=session_orders,
        recent_fills=recent_fills,
        sleep_started_at=last_ran_at,
        previous_report_at=report_at,
        operator_messages=operator_messages,
    )


async def build_virtual_account(
    store: TrackingStore,
    session_id: str,
    strategy: Strategy,
    *,
    session_brokers: SessionBrokers,
    max_exposure: Decimal | None,
) -> tuple[list[Position], StrategyAccount]:
    """Build virtual positions and strategy account, with broker balance fallback.

    When no capital_allocation is configured the account has no virtual equity.
    In that case we populate it from the real broker balance so the agent
    prompt always has buying-power context.

    Returns (positions, account).
    """
    sb = session_brokers

    vbook = store.virtual_book
    virtual_positions = await vbook.get_positions(session_id)
    realized_pnl = await vbook.get_total_realized_pnl(session_id)

    account = build_strategy_account(
        strategy.name,
        virtual_positions,
        realized_pnl,
        strategy.capital_allocation,
        max_exposure=max_exposure,
    )

    # When virtual allocation is set, no need to consult the broker.
    if account.equity is not None:
        return virtual_positions, account

    # One ``get_account_summary`` call per unique broker instance —
    # ``SessionBrokers`` dedups (Alpaca under stocks+crypto yields once).
    brokers = list(sb)
    results = await asyncio.gather(
        *(broker.get_account_summary() for broker in brokers),
        return_exceptions=True,
    )

    total_equity = ZERO
    total_buying_power = ZERO
    has_any = False
    for broker, result in zip(brokers, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning(
                "broker_balance_for_prompt_failed",
                broker=broker.name.value,
                error=error_text(result),
            )
            continue
        equity, buying_power, _cash = result
        total_equity += equity
        total_buying_power += buying_power
        has_any = True

    if has_any:
        account = account.model_copy(
            update={
                "capital_allocation": total_equity,
                "equity": total_equity,
                "buying_power": total_buying_power,
            }
        )

    return virtual_positions, account
