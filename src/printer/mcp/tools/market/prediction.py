"""MCP server exposing prediction market tools with risk guardrails."""

import asyncio
import contextlib
import functools
import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.brokers.base import PredictionBroker
from printer.core.risk import ContractEventContext
from printer.mcp.auth import CORE_TAG, MARKET_READ, TRADE, tool_spec
from printer.mcp.errors import BenignToolError
from printer.mcp.responses import (
    ActiveMarketSummary,
    CandlestickList,
    CategoryMap,
    EventsPage,
    MarketQuoteList,
    MarketSearchResults,
    MarketsPage,
    PositionList,
    PredictionOrderResult,
    SettlementsPage,
    SettlementSummary,
    TradesPage,
)
from printer.mcp.state import PredictionServerState, check_writable, get_state, require_session
from printer.mcp.tools.market.execution import (
    INVALIDATION_DESCRIPTION,
    THESIS_DESCRIPTION,
    execute_broker_call,
    no_position_error,
    order_locks,
    raise_on_risk_failure,
    record_vbook_order_and_fill,
)
from printer.mcp.tools.market.risk_context import (
    account_drawdown_value,
    account_exposure_value,
    collect_contract_event_context,
    collect_risk_context,
)
from printer.support.types import MarketType
from printer.support.utils import ZERO, error_text, format_validation_error, symbols_list

# get_positions, get_portfolio — shared implementations in mcp/tools/orders.py
from printer.trading.models import (
    OrderSide,
    Position,
)
from printer.trading.prediction import (
    ContractAction,
    ContractOrderRequest,
    ContractSide,
    ContractTimeInForce,
    Event,
    Market,
    MarketDetail,
    MarketMatch,
    MarketQuote,
    MarketStatus,
    Orderbook,
    Series,
    is_prediction_vbook_symbol,
    market_ticker,
    parse_vbook_symbol,
    vbook_symbol,
)

logger = structlog.get_logger()


def _market_tickers(tickers: str) -> list[str]:
    """Distinct market tickers from a comma list; a contract book ('X:yes') names its market."""
    return list(dict.fromkeys(map(market_ticker, symbols_list(tickers))))


# ── Market Data ──────────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_events(
    series_ticker: Annotated[
        str, Field(description="Series ticker to filter by (e.g. 'KXBTC', 'KXELECTION')")
    ] = "",
    limit: Annotated[int, Field(description="Number of events to return", ge=1, le=100)] = 20,
    cursor: Annotated[str, Field(description="Pagination cursor from a previous response")] = "",
    ctx: Context | None = None,
) -> EventsPage:
    """Browse prediction market events via the broker, optionally filtered by series.

    Each event includes ticker, title, category, and series ticker.
    Returns paginated results — pass next_cursor back as cursor for the next page.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    events, next_cursor = await state.broker.get_events(
        series_ticker=series_ticker or None, limit=limit, cursor=cursor or None
    )
    return EventsPage(events=events, next_cursor=next_cursor)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_event(
    event_ticker: Annotated[str, Field(description="Event ticker (e.g. 'PRES-2024')")],
    ctx: Context | None = None,
) -> Event:
    """Get details of a specific event via the broker.

    Returns event ticker, series ticker, title, category, and whether
    markets within the event are mutually exclusive.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    return await state.broker.get_event(event_ticker)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_markets(
    event_ticker: Annotated[str, Field(description="Filter by event (e.g. 'PRES-2024')")] = "",
    series_ticker: Annotated[str, Field(description="Filter by series (e.g. 'KXBTC')")] = "",
    tickers: Annotated[str, Field(description="Comma-separated market tickers")] = "",
    status: Annotated[
        Literal["unopened", "open", "closed", "settled"] | None,
        Field(description="Filter by market status"),
    ] = None,
    limit: Annotated[int, Field(description="Number of markets to return", ge=1, le=200)] = 50,
    cursor: Annotated[str, Field(description="Pagination cursor from a previous response")] = "",
    ctx: Context | None = None,
) -> MarketsPage:
    """Browse prediction markets via the broker, optionally filtered by event, series, or status.

    Each market includes ticker, title, yes/no bid and ask prices, volume,
    open interest, implied probability, and close time. Returns paginated
    results — pass next_cursor back as cursor for the next page.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    markets, next_cursor = await state.broker.get_markets(
        event_ticker=event_ticker or None,
        series_ticker=series_ticker or None,
        tickers=",".join(_market_tickers(tickers)) or None,
        status=status,
        limit=limit,
        cursor=cursor or None,
    )
    return MarketsPage(markets=markets, next_cursor=next_cursor)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_market(
    ticker: Annotated[
        str,
        Field(
            description=(
                "Prediction-market ticker, e.g. 'PRES-2024-DEM'. Must be a market "
                "ticker (look it up with get_markets) — not a stock, crypto, or "
                "futures symbol."
            )
        ),
    ],
    ctx: Context | None = None,
) -> MarketDetail:
    """Get details of a specific prediction market via the broker.

    Returns ticker, title, yes/no bid and ask prices, last trade price,
    volume, open interest, implied probability, and settlement result (if
    resolved). Also returns the timing and rules you need to judge resolution:
    ``close_time`` (when trading halts), ``expected_expiration_time`` (when the
    outcome is decided — can be earlier than close_time), ``can_close_early``,
    and the settlement terms, ``rules_primary`` plus ``rules_secondary``
    (counting rules and clarifications often sit only in the secondary). This
    is your primary tool for current market state. Discover valid tickers
    first with get_markets.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    market = await state.broker.get_market(market_ticker(ticker))
    if market.event_ticker:
        # Enrichment from a second request — never let it sink the market read.
        try:
            market.category = await state.broker.resolve_category(market.event_ticker)
        except state.broker_errors as e:
            logger.warning(
                "market_category_lookup_failed",
                ticker=ticker,
                error=state.format_broker_error(e),
            )
    return market


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_prediction_quotes(
    tickers: Annotated[str, Field(description="Comma-separated market tickers")],
    ctx: Context | None = None,
) -> MarketQuoteList:
    """Get current prices for prediction markets via the broker.

    Returns per ticker: yes_bid, yes_ask, no_bid, no_ask, last_price,
    previous_price, volume, volume_24h, and open_interest. Requested tickers
    the broker has no market for come back in not_found — verify those tickers
    before retrying.
    Use for quick price checks. Use get_market for full details (rules, settlement, close time).
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    ticker_list = _market_tickers(tickers)
    if not ticker_list:
        raise ToolError("At least one ticker must be provided")
    markets, _ = await state.broker.get_markets(tickers=",".join(ticker_list))
    returned = {m.ticker for m in markets}
    quotes = [
        MarketQuote(
            ticker=m.ticker,
            yes_bid=m.yes_bid,
            yes_ask=m.yes_ask,
            no_bid=m.no_bid,
            no_ask=m.no_ask,
            last_price=m.last_price,
            previous_price=m.previous_price,
            volume=m.volume,
            volume_24h=m.volume_24h,
            open_interest=m.open_interest,
        )
        for m in markets
    ]
    return MarketQuoteList(
        quotes=quotes,
        not_found=[t for t in ticker_list if t not in returned],
    )


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_orderbook(
    ticker: Annotated[str, Field(description="Market ticker")],
    ctx: Context | None = None,
) -> Orderbook:
    """Get buy-side depth via the broker for a prediction market.

    Returns resting buy orders for both sides, sorted best-first (descending):
    - yes_bids: orders to buy YES contracts — (price, quantity) levels
    - no_bids: orders to buy NO contracts — (price, quantity) levels
    Quantities are contracts and can be fractional (0.01 minimum).

    Prices are complementary: a NO bid at $0.66 means you can buy YES at $0.34
    (YES + NO = $1). Only buy orders are shown — use get_market for
    canonical bid/ask including sell-side liquidity.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    return await state.broker.get_orderbook(market_ticker(ticker))


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_market_history(
    series_ticker: Annotated[str, Field(description="Series ticker (e.g. 'KXBTC')")],
    ticker: Annotated[str, Field(description="Market ticker")],
    period: Annotated[
        Literal["1m", "1h", "1d"],
        Field(description="Candle period"),
    ] = "1d",
    limit: Annotated[int, Field(description="Number of candles to return", ge=1, le=500)] = 50,
    ctx: Context | None = None,
) -> CandlestickList:
    """Get candlestick price history via the broker for a market.

    Both series_ticker and ticker are required by the prediction market API. If you only
    have a market ticker, call get_market first to find the event_ticker, then
    get_event to find the series_ticker.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    if is_prediction_vbook_symbol(ticker) and parse_vbook_symbol(ticker)[1] == ContractSide.NO:
        raise ToolError(
            f"Candles are YES prices: pass {market_ticker(ticker)} and read NO as 1 - price"
        )
    period_map = {"1m": 1, "1h": 60, "1d": 1440}
    period_minutes = period_map[period]
    candles = await state.broker.get_candlesticks(
        series_ticker, market_ticker(ticker), period_minutes=period_minutes, limit=limit
    )
    return CandlestickList(candlesticks=candles)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_series(
    series_ticker: Annotated[str, Field(description="Series ticker (e.g. 'KXBTC', 'KXELECTION')")],
    ctx: Context | None = None,
) -> Series:
    """Get details of a specific market series via the broker.

    Series are templates for recurring events (e.g. daily crypto, weekly econ).
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    return await state.broker.get_series(series_ticker)


_EVENT_DATE_WINDOW_HOURS = 48
# A complete scan of open non-parlay markets is ~140 pages; this bounds include_parlays scans.
_BROWSE_MAX_PAGES = 200


class SortBy(StrEnum):
    RELEVANCE = "relevance"
    VOLUME = "volume"
    CLOSE_TIME = "close_time"
    PROBABILITY = "probability"


def _to_summary(m: Market) -> ActiveMarketSummary:
    return ActiveMarketSummary(
        ticker=m.ticker,
        event_ticker=m.event_ticker,
        title=m.title,
        volume=m.volume,
        open_interest=m.open_interest,
        yes_bid=m.yes_bid,
        yes_ask=m.yes_ask,
        implied_probability=m.implied_probability,
        close_time=m.close_time,
    )


def _match_summaries(
    matches: list[MarketMatch], series_category: dict[str, str] | None
) -> list[ActiveMarketSummary]:
    """Text-search matches as summaries; with ``series_category``, only the matches of
    the series it maps, labelled with that category."""
    summaries: list[ActiveMarketSummary] = []
    for m in matches:
        category = m.category if series_category is None else series_category.get(m.series_ticker)
        if category is None:
            continue
        # open_interest stays unset: text-search matches carry none.
        summaries.append(
            ActiveMarketSummary(
                ticker=m.ticker,
                event_ticker=m.event_ticker,
                title=m.title,
                category=category,
                volume=m.volume,
                yes_bid=m.yes_bid,
                yes_ask=m.yes_ask,
                implied_probability=m.implied_probability,
                close_time=m.close_time,
            )
        )
    return summaries


def _filter_summaries(
    summaries: list[ActiveMarketSummary],
    *,
    closing_after_hours: float | None,
    closing_before_hours: float | None,
    min_volume: int | None,
    min_probability: int | None,
    max_probability: int | None,
) -> list[ActiveMarketSummary]:
    """Apply client-side filters to market summaries."""
    now_ts = time.time()
    if closing_before_hours is not None or closing_after_hours is not None:
        min_ct = now_ts + (closing_after_hours or 0) * 3600
        max_ct = now_ts + closing_before_hours * 3600 if closing_before_hours is not None else None
        summaries = [
            s
            for s in summaries
            if s.close_time is not None
            and s.close_time.timestamp() >= min_ct
            and (max_ct is None or s.close_time.timestamp() <= max_ct)
        ]
    if min_volume is not None:
        summaries = [s for s in summaries if s.volume >= min_volume]
    if min_probability is not None:
        threshold = Decimal(min_probability) / Decimal(100)
        summaries = [s for s in summaries if s.implied_probability >= threshold]
    if max_probability is not None:
        threshold = Decimal(max_probability) / Decimal(100)
        summaries = [s for s in summaries if s.implied_probability <= threshold]
    return summaries


def _sort_summaries(
    summaries: list[ActiveMarketSummary], sort_by: SortBy
) -> list[ActiveMarketSummary]:
    """Sort market summaries in place (stable) and return them."""
    match sort_by:
        case SortBy.RELEVANCE:
            pass  # Preserve original order (API's querymatch ranking)
        case SortBy.VOLUME:
            summaries.sort(key=lambda s: s.volume, reverse=True)
        case SortBy.CLOSE_TIME:
            summaries.sort(key=lambda s: (s.close_time is None, s.close_time))
        case SortBy.PROBABILITY:
            summaries.sort(key=lambda s: s.implied_probability, reverse=True)
        case _:
            raise ValueError(f"Unknown sort_by: {sort_by}")
    return summaries


async def _resolve_categories(broker: PredictionBroker, raw: str) -> list[str]:
    """Kalshi's names for a comma list of categories in any case; ToolError on an unknown one."""
    names = await broker.get_tags_by_categories()
    lookup = {n.lower(): n for n in names}
    resolved: list[str] = []
    for c in symbols_list(raw):
        name = lookup.get(c.lower())
        if name is None:
            # Some categories hold series but are missing from the tag map (e.g. World, Health).
            for candidate in dict.fromkeys((c, c.title())):
                if await broker.series_in_category(candidate):
                    name = candidate
                    break
            else:
                raise ToolError(
                    f"Unknown category '{c}'. Categories include: {', '.join(sorted(names))}"
                )
        resolved.append(name)
    return list(dict.fromkeys(resolved))


async def _series_categories(broker: PredictionBroker, categories: list[str]) -> dict[str, str]:
    """series_ticker -> the first of ``categories`` that lists it."""
    listed = await asyncio.gather(*(broker.series_in_category(c) for c in categories))
    series_category: dict[str, str] = {}
    for category, series_tickers in zip(categories, listed, strict=True):
        for series in series_tickers:
            series_category.setdefault(series, category)
    return series_category


def _kx_series_candidates(event_ticker: str) -> list[str]:
    """The event ticker, then each dash-boundary prefix of it, longest first."""
    cuts = [i for i, ch in enumerate(event_ticker) if ch == "-"]
    return [event_ticker, *(event_ticker[:i] for i in reversed(cuts))]


async def _label_by_category(
    broker: PredictionBroker,
    summaries: list[ActiveMarketSummary],
    series_category: dict[str, str],
) -> list[ActiveMarketSummary]:
    """The summaries whose series ``series_category`` maps, labelled with its category.

    A KX event's series is the event ticker or a dash-boundary prefix of it. Older
    events dropped the KX prefix, so their series is read from the event.
    """
    legacy = [s.event_ticker for s in summaries if not s.event_ticker.startswith("KX")]
    legacy_series = await broker.series_of_events(list(dict.fromkeys(legacy))) if legacy else {}
    labelled: list[ActiveMarketSummary] = []
    for s in summaries:
        if s.event_ticker in legacy_series:
            candidates = [legacy_series[s.event_ticker]]
        else:
            candidates = _kx_series_candidates(s.event_ticker)
        category = next((series_category[c] for c in candidates if c in series_category), None)
        if category is not None:
            labelled.append(s.model_copy(update={"category": category}))
    return labelled


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def search_markets(
    query: Annotated[
        str,
        Field(
            description=(
                "Search query — fuzzy-matched against market and series titles"
                " (with series_ticker: a verbatim title filter)"
            )
        ),
    ] = "",
    series_ticker: Annotated[str, Field(description="Filter by series ticker (e.g. 'KXBTC')")] = "",
    category: Annotated[
        str,
        Field(
            description=(
                "Only markets in these categories, comma-separated"
                " (e.g. 'Economics,Climate and Weather'); names from get_market_categories"
                " or shown on results"
            )
        ),
    ] = "",
    closing_before_hours: Annotated[
        float | None,
        Field(description="Only markets closing within this many hours from now"),
    ] = None,
    closing_after_hours: Annotated[
        float | None,
        Field(
            description=(
                "Only markets closing after this many hours from now"
                " (use with closing_before_hours for a window)"
            )
        ),
    ] = None,
    event_date: Annotated[
        str | None,
        Field(description="ISO date (e.g. '2026-03-23') to find markets for a specific date"),
    ] = None,
    min_volume: Annotated[int | None, Field(description="Minimum trading volume")] = None,
    min_probability: Annotated[
        int | None,
        Field(
            description="Minimum implied probability as whole percentage (1-99, e.g. 70 for 70%)"
        ),
    ] = None,
    max_probability: Annotated[
        int | None,
        Field(
            description="Maximum implied probability as whole percentage (1-99, e.g. 30 for 30%)"
        ),
    ] = None,
    include_parlays: Annotated[
        bool, Field(description="Also browse multi-leg parlay markets")
    ] = False,
    sort_by: Annotated[
        SortBy | None,
        Field(
            description=(
                "Sort order: relevance, volume, close_time, or probability."
                " Default: relevance for text queries, volume for browsing"
            )
        ),
    ] = None,
    limit: Annotated[int, Field(description="Max results to return", ge=1, le=100)] = 25,
    ctx: Context | None = None,
) -> MarketSearchResults:
    """Search prediction markets via the broker by keyword and/or filters.

    With a text query and no series_ticker, performs fuzzy server-side search
    across series and market titles; it usually lists only each series'
    next-closing event. Otherwise, browses every open market in the close-time
    window (or series); there, query keeps only titles that contain it
    verbatim. Browsing leaves out multi-leg parlay markets unless
    include_parlays or series_ticker is set.

    For a specific date, set event_date instead of putting the date in the
    query. For later events of a recurring series, leave the query empty and
    narrow by category or series_ticker.

    Use close time filters to find markets resolving soon (e.g.
    closing_before_hours=24 for the next day, or closing_after_hours=24 +
    closing_before_hours=72 for the 24-72h window).

    Each result includes ticker, title, yes bid/ask, implied probability,
    volume, and close time. Text-search rows add the series category and
    leave open_interest null; browse rows carry open_interest, plus the
    category when you filter by one. `matched` counts the markets that passed
    the filters, of `total_fetched` examined; `markets` holds the top `limit`.
    A `note` flags incomplete results.

    To list an event's markets or a series' events, use get_markets or get_events.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)

    if event_date:
        if closing_before_hours is not None or closing_after_hours is not None:
            raise ToolError(
                "Cannot combine event_date with closing_before_hours/closing_after_hours — "
                "event_date sets the close-time window automatically"
            )
        try:
            d = datetime.fromisoformat(event_date).replace(tzinfo=UTC)
        except ValueError as e:
            raise ToolError(f"Invalid event_date, use ISO 8601 (e.g. '2026-03-23'): {e}") from e
        d_ts = d.timestamp()
        now_ts = time.time()
        closing_after_hours = max((d_ts - now_ts) / 3600, 0)
        closing_before_hours = closing_after_hours + _EVENT_DATE_WINDOW_HOURS

    categories = await _resolve_categories(state.broker, category) if category else []
    series_category = await _series_categories(state.broker, categories) if categories else None

    # ── Path 1: text query → the venue's fuzzy search ─────────────────
    if query and not series_ticker:
        matches = await state.broker.search_markets(query)
        summaries = _filter_summaries(
            _match_summaries(matches, series_category),
            closing_after_hours=closing_after_hours,
            closing_before_hours=closing_before_hours,
            min_volume=min_volume,
            min_probability=min_probability,
            max_probability=max_probability,
        )
        summaries = _sort_summaries(summaries, sort_by or SortBy.RELEVANCE)
        return MarketSearchResults(
            markets=summaries[:limit],
            total_fetched=len(matches),
            matched=len(summaries),
            query=query,
        )

    # ── Path 2: no text query (or series_ticker set) → scan every open market ─────
    use_close_ts = closing_before_hours is not None or closing_after_hours is not None
    now = int(time.time())

    min_close_ts: int | None = None
    max_close_ts: int | None = None
    if use_close_ts:
        min_close_ts = now + int((closing_after_hours or 0) * 3600)
        if closing_before_hours is not None:
            max_close_ts = now + int(closing_before_hours * 3600)

    q = query.lower() if query else None
    effective_sort = sort_by or SortBy.VOLUME
    top: list[ActiveMarketSummary] = []
    scanned = matched = 0
    truncated = False
    async with contextlib.aclosing(
        state.broker.scan_open_markets(
            series_ticker=series_ticker or None,
            min_close_ts=min_close_ts,
            max_close_ts=max_close_ts,
            exclude_parlays=not include_parlays and not series_ticker,
            max_pages=_BROWSE_MAX_PAGES,
        )
    ) as pages:
        async for page, more in pages:
            truncated = more
            scanned += len(page)
            kept = [
                _to_summary(m)
                for m in page
                if m.status == MarketStatus.ACTIVE and (q is None or q in m.title.lower())
            ]
            page_matches = _filter_summaries(
                kept,
                closing_after_hours=None,
                closing_before_hours=None,
                min_volume=min_volume,
                min_probability=min_probability,
                max_probability=max_probability,
            )
            if series_category is not None:
                page_matches = await _label_by_category(state.broker, page_matches, series_category)
            matched += len(page_matches)
            # Stable: earlier pages stay ahead on ties, so this is a full sort's top `limit`.
            top = _sort_summaries(top + page_matches, effective_sort)[:limit]
    return MarketSearchResults(
        markets=top,
        total_fetched=scanned,
        matched=matched,
        query=query or None,
        note=(
            f"Scanned {scanned:,} open markets, not all of them. Narrow the close-time"
            " window or set series_ticker to scan completely."
            if truncated
            else None
        ),
    )


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_market_categories(
    ctx: Context | None = None,
) -> CategoryMap:
    """Get all prediction market categories and their tags via the broker.

    Returns a mapping of category names to lists of tags. Use this to discover
    what types of markets are available, then filter with search_markets.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    categories = await state.broker.get_tags_by_categories()
    return CategoryMap(categories=categories)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_market_trades(
    ticker: Annotated[str, Field(description="Market ticker")],
    limit: Annotated[int, Field(description="Number of trades to return", ge=1, le=200)] = 50,
    cursor: Annotated[str, Field(description="Pagination cursor from a previous response")] = "",
    ctx: Context | None = None,
) -> TradesPage:
    """Get public trades via the broker for a market, newest first.

    Each trade shows taker side, contract count, yes price, and timestamp.
    Returns paginated results — pass next_cursor back as cursor for the next page.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    trades, next_cursor = await state.broker.get_trades(
        market_ticker(ticker), limit=limit, cursor=cursor or None
    )
    return TradesPage(trades=trades, next_cursor=next_cursor)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags=frozenset({"prediction", CORE_TAG}))
async def get_prediction_position(
    ticker: Annotated[str, Field(description="Market ticker (e.g. 'KXBTCD-26FEB28-B100500')")],
    ctx: Context,
) -> PositionList:
    """Get your position (YES or NO contracts) in a specific prediction market."""
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    _, session_id = require_session(state)
    ticker = market_ticker(ticker)

    # Look up both sides via composite keys
    positions: list[Position] = []
    for side in (ContractSide.YES, ContractSide.NO):
        pos = await state.virtual_book.get_position(session_id, vbook_symbol(ticker, side))
        if pos is not None:
            positions.append(pos)

    if not positions:
        # Flat is an expected outcome, not a failure (see get_position_impl).
        raise BenignToolError(no_position_error(ticker))
    positions = await state.enrich_positions(positions)
    return PositionList(positions=positions)


@tool_spec(MARKET_READ, market=MarketType.PREDICTION, tags="prediction")
async def get_settlements(
    symbol: Annotated[
        str | None,
        Field(
            description="Filter to this symbol ('TICKER:yes'), or several comma-separated; "
            "a bare market ticker covers both books, a series or event ticker its markets"
        ),
    ] = None,
    limit: Annotated[int, Field(description="Max settlements to return", ge=1, le=100)] = 50,
    offset: Annotated[int, Field(description="Number of settlements to skip", ge=0)] = 0,
    ctx: Context | None = None,
) -> SettlementsPage:
    """Get your settlement history — resolved prediction markets and their P&L.

    Shows which positions settled, at what price, the market result
    (yes/no/void), and realized P&L. Only includes settlements from this
    session. Use this alongside get_trade_history for a full performance picture.
    """
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    if not state.session_id:
        raise ToolError("No session context — cannot get settlements")
    symbols = symbols_list(symbol)
    total, records = await asyncio.gather(
        state.tracker.count_session_settlements(state.session_id, symbols=symbols),
        state.tracker.get_session_settlements(
            state.session_id, symbols=symbols, limit=limit, offset=offset
        ),
    )
    return SettlementsPage(
        settlements=[SettlementSummary.from_settlement(r) for r in records],
        total=total,
        offset=offset,
        has_more=offset + limit < total,
    )


# ── Trading ──────────────────────────────────────────────────────────────


def _metadata_unavailable_error(
    broker: PredictionBroker, ticker: str, what: str, e: BaseException
) -> ToolError:
    """Agent-facing error for a failed pre-order metadata resolve.

    A 404 means the ticker doesn't exist (no retry will help); anything else is
    treated as transient.
    """
    if broker.error_status_code(e) == 404:
        return ToolError(
            f"Market {ticker} not found at the broker. Market tickers can differ "
            f"from series/event prefixes — verify the exact ticker via get_markets "
            f"or search_markets before retrying."
        )
    return ToolError(
        f"Cannot verify {what} for {ticker} (broker metadata unavailable). Retry shortly."
    )


@tool_spec(TRADE, market=MarketType.PREDICTION, tags="prediction")
async def place_prediction_order(
    ticker: Annotated[str, Field(description="Market ticker (e.g. 'PRES-2024-DEM')")],
    action: Annotated[Literal["buy", "sell"], Field(description="Trade action")],
    side: Annotated[Literal["yes", "no"], Field(description="Contract side")],
    count: Annotated[float, Field(description="Number of contracts, in 0.01 steps", gt=0)],
    yes_price: Annotated[
        float,
        Field(
            description="YES-equivalent price in dollars, on the market's price grid: most "
            "markets use $0.01 steps, some finer, down to $0.0001. For NO orders, your cost "
            "is (1 - yes_price)",
            gt=0,
            lt=1,
        ),
    ],
    tif: Annotated[Literal["gtc", "ioc", "fok"], Field(description="Time in force")] = "gtc",
    thesis: Annotated[
        str | None,
        Field(description=THESIS_DESCRIPTION),
    ] = None,
    invalidation: Annotated[
        str | None,
        Field(description=INVALIDATION_DESCRIPTION),
    ] = None,
    ctx: Context | None = None,
) -> PredictionOrderResult:
    """Place a prediction market order.

    yes_price is always in YES-equivalent dollars, even for NO orders.
    For NO orders, your cost per contract is (1 - yes_price).
    Example: yes_price=0.30 with side="no" means you pay $0.70 per NO contract.

    action/side combinations:
    - buy yes: open a YES position (bet on event happening)
    - buy no: open a NO position (bet against event happening)
    - sell yes: close a YES position
    - sell no: close a NO position

    Limit order — fills at all available prices up to your limit. Large orders on
    thin books sweep multiple price levels, and the price typically reverts afterward.

    Result status: 'executed' = fully filled; 'resting' = on the book awaiting a
    match; 'canceled' = ioc/fok finished — the unfilled remainder was dropped, not
    an error. An ioc can partially fill before cancelling, so check filled_count /
    remaining_count before repricing a retry. avg_fill_price is per contract of
    your side; a sell's taker/maker_fill_cost are in the opposite side's dollars.
    """
    check_writable(ctx)
    state: PredictionServerState = get_state(ctx, market=MarketType.PREDICTION)
    strategy, session_id = require_session(state)
    vbook = state.virtual_book
    log = logger.bind(component="prediction_order", ticker=ticker, strategy=strategy)

    client_order_id = vbook.generate_client_order_id(session_id)

    price_decimal = Decimal(str(yes_price))
    count_decimal = Decimal(str(count))

    try:
        order_req = ContractOrderRequest(
            ticker=ticker,
            action=ContractAction(action),
            side=ContractSide(side),
            count=count_decimal,
            yes_price=price_decimal,
            tif=ContractTimeInForce(tif),
            client_order_id=client_order_id,
        )
    except (ValueError, KeyError) as e:
        clean = format_validation_error(e)
        log.warning("order_invalid", error=clean, action=action, count=count)
        raise ToolError(f"Invalid order: {clean}") from None

    vbook_sym = vbook_symbol(ticker, order_req.side)

    # Lock spans risk-check → submit → record so concurrent placements can't bypass cumulative caps.
    trade_side = OrderSide.BUY if order_req.action == ContractAction.BUY else OrderSide.SELL
    async with order_locks(state, session_id, trade_side):
        rctx = await collect_risk_context(
            vbook,
            state.tracker,
            state.risk,
            session_id,
            vbook_sym,
            order_req.action == ContractAction.SELL,
        )
        opposite_open_buy_qty = (
            await vbook.get_pending_buy_qty(
                session_id, vbook_symbol(ticker, order_req.side.opposite)
            )
            if order_req.action == ContractAction.BUY
            else ZERO
        )

        broker_or_missing: tuple[type[BaseException], ...] = (
            *state.broker.error_types,
            RuntimeError,
        )

        event_ctx: ContractEventContext | None = None
        if (
            state.risk.limits.max_event_exposure is not None
            and order_req.action != ContractAction.SELL
        ):
            try:
                event_ctx = await collect_contract_event_context(
                    state.broker,
                    ticker,
                    rctx.virtual_positions,
                    rctx.pending_buy_notional,
                )
            except broker_or_missing as e:
                log.warning(
                    "event_exposure_metadata_unavailable",
                    ticker=ticker,
                    error=error_text(e),
                )
                raise _metadata_unavailable_error(state.broker, ticker, "event exposure", e) from e

        series_ticker: str | None = None
        if order_req.action != ContractAction.SELL and (
            state.risk.limits.allowed_series or state.risk.limits.blocked_series
        ):
            try:
                series_ticker = await state.broker.resolve_series_ticker(ticker)
            except broker_or_missing as e:
                log.warning(
                    "series_metadata_unavailable",
                    ticker=ticker,
                    error=error_text(e),
                )
                raise _metadata_unavailable_error(state.broker, ticker, "series", e) from e

        risk_result = state.risk.check_contract_order(
            ticker=ticker,
            action=order_req.action,
            side=order_req.side,
            count=count_decimal,
            price_dollars=price_decimal,
            virtual_positions=rctx.virtual_positions,
            pending_sell_qty=rctx.pending_sell_qty,
            pending_buy_notional=rctx.pending_buy_notional,
            pending_spread_notional=rctx.pending_spread_notional,
            opposite_open_buy_qty=opposite_open_buy_qty,
            realized_pnl=rctx.realized_pnl,
            current_drawdown=rctx.current_drawdown,
            account_drawdown=await account_drawdown_value(state),
            account_exposure=await account_exposure_value(state),
            event_ctx=event_ctx,
            series_ticker=series_ticker,
        )
        await raise_on_risk_failure(state, log, risk_result, order_req, count=count, action=action)

        order = await execute_broker_call(
            state,
            log,
            broker_fn=functools.partial(state.broker.submit_order, order_req),
            error_msg="Order submission failed",
        )

        await record_vbook_order_and_fill(
            state,
            log,
            order_id=order.order_id,
            client_order_id=client_order_id,
            session_id=session_id,
            strategy_name=strategy,
            symbol=vbook_sym,
            side=trade_side,
            qty=count_decimal,
            filled_qty=order.filled_count,
            filled_avg_price=order.fill_price_for(order_req.side),
            fee=order.total_fees,
            order_type="limit",
            limit_price=price_decimal,
            risk_price=price_decimal,
            time_in_force=order_req.tif.value,
            expires_at=order.expiration_time,
            status=order.status.value,
            thesis=thesis,
            invalidation=invalidation,
        )

    log.info(
        "order_placed",
        order_id=order.order_id,
        action=action,
        side=side,
        count=count,
        status=order.status.value,
    )
    return PredictionOrderResult.model_validate(
        order.model_dump() | {"avg_fill_price": order.fill_price_for(order_req.side)}
    )


# get_orders, get_order, cancel_order, cancel_all_orders — shared in mcp/tools/orders.py


PREDICTION_TOOLS: tuple[Callable[..., Any], ...] = (
    get_events,
    get_event,
    get_markets,
    get_market,
    get_prediction_quotes,
    search_markets,
    get_market_categories,
    get_series,
    get_orderbook,
    get_market_history,
    get_market_trades,
    get_prediction_position,
    get_settlements,
    place_prediction_order,
)
