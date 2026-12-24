"""Stock trading and market-data tools."""

import asyncio
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

from fastmcp.server.context import Context
from pydantic import Field

from printer.mcp.auth import CORE_TAG, MARKET_READ, TRADE, tool_spec
from printer.mcp.responses import (
    BarList,
    CalendarList,
    ClosePositionResult,
    MarketMovers,
    MultiBarList,
    MultiSnapshots,
    MultiTechnicals,
    NewsList,
    QuoteList,
)
from printer.mcp.state import StockServerState, get_state
from printer.mcp.tools.market.data import (
    MULTI_BARS_MAX,
    MULTI_TECHNICALS_LIMIT_MAX,
    BarTimeframe,
    get_asset_impl,
    get_bars_impl,
    get_multi_bars_impl,
    get_multi_technicals_impl,
    get_news_impl,
    get_quote_impl,
    get_quotes_impl,
    get_snapshot_impl,
    get_snapshots_impl,
    get_technicals_impl,
)
from printer.mcp.tools.market.execution import (
    INVALIDATION_DESCRIPTION,
    THESIS_DESCRIPTION,
    close_position_impl,
    get_position_impl,
    place_order_impl,
    replace_order_impl,
)
from printer.support.types import MarketType
from printer.trading.models import (
    AssetInfo,
    MarketClock,
    MarketSnapshot,
    Order,
    Position,
    Quote,
)
from printer.trading.sessions import resolve_market_session, trading_date
from printer.trading.technicals import TechnicalSnapshot

# ── Positions ────────────────────────────────────────────────────────────────

# get_positions, get_portfolio — shared implementations in mcp/tools/orders.py


@tool_spec(MARKET_READ, market=MarketType.STOCKS, tags=CORE_TAG)
async def get_stock_position(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    ctx: Context,
) -> Position:
    """Get your position in a specific stock.

    Returns quantity, average entry price, current price, cost basis,
    and unrealized P&L.
    """
    return await get_position_impl(ctx, symbol=symbol, market=MarketType.STOCKS)


# get_orders, get_order — shared implementations in mcp/tools/orders.py


@tool_spec(TRADE, market=MarketType.STOCKS)
async def place_stock_order(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    qty: Annotated[
        float | None, Field(description="Number of shares (this or notional)", gt=0)
    ] = None,
    notional: Annotated[
        float | None,
        Field(
            description="Dollar amount to buy instead of qty — fills fractional shares "
            "for the exact amount. Market buys only",
            gt=0,
        ),
    ] = None,
    *,
    side: Annotated[Literal["buy", "sell"], Field(description="Trade direction")],
    order_type: Annotated[
        Literal["market", "limit", "stop", "stop_limit", "trailing_stop"],
        Field(description="Order type"),
    ] = "market",
    time_in_force: Annotated[
        Literal["day", "gtc", "ioc", "fok"],
        Field(description="Time in force. Fractional-share orders must use 'day'"),
    ] = "day",
    limit_price: Annotated[
        float | None, Field(description="Required for limit and stop_limit orders", gt=0)
    ] = None,
    stop_price: Annotated[
        float | None, Field(description="Required for stop and stop_limit orders", gt=0)
    ] = None,
    trail_percent: Annotated[
        float | None, Field(description="Required for trailing_stop orders", gt=0)
    ] = None,
    order_class: Annotated[
        Literal["simple", "bracket", "oco", "oto"],
        Field(
            description="Bracket creates linked take-profit + stop-loss legs managed by the "
            "broker. OCO orders must be limit orders. Fractional quantities support 'simple' only"
        ),
    ] = "simple",
    take_profit_limit_price: Annotated[
        float | None,
        Field(
            description="Take-profit leg limit price (bracket/oco/oto). "
            "For OCO, defaults to limit_price when omitted",
            gt=0,
        ),
    ] = None,
    stop_loss_stop_price: Annotated[
        float | None, Field(description="Stop-loss leg stop price (bracket/oco/oto)", gt=0)
    ] = None,
    stop_loss_limit_price: Annotated[
        float | None, Field(description="Stop-loss leg limit price (stop-limit vs stop)", gt=0)
    ] = None,
    extended_hours: Annotated[
        bool,
        Field(
            description="Allow execution in the overnight (8:00pm-4:00am ET), pre-market "
            "(4:00-9:30am ET), and after-hours (4:00-8:00pm ET) sessions. Requires a simple "
            "limit order with time_in_force 'day' or 'gtc'. These sessions trade thin with "
            "wide spreads — set a limit price you'd be happy filled at. Overnight covers "
            "NMS-listed stocks/ETFs (not OTC names)"
        ),
    ] = False,
    thesis: Annotated[
        str | None,
        Field(description=THESIS_DESCRIPTION),
    ] = None,
    invalidation: Annotated[
        str | None,
        Field(description=INVALIDATION_DESCRIPTION),
    ] = None,
    ctx: Context | None = None,
) -> Order:
    """Place a stock order.

    Sells reduce or close an existing long position. When your strategy's risk
    limits enable short selling, a sell with no shares held opens a short;
    otherwise a sell beyond your holding is rejected. One order can't cross zero:
    to flip long to short or short to long, close first, then open the other
    side with a second order.

    For bracket orders (automatic take-profit + stop-loss), set order_class
    to "bracket" and provide both take_profit_limit_price and stop_loss_stop_price.
    Bracket legs are managed by the broker as linked child orders. Legs inherit the
    parent's time_in_force and it cannot be changed after placement — a 'day'
    bracket's exit legs expire at market close with it, leaving the position
    unprotected. After the parent fills, the SL leg sits at status="held" (armed,
    broker monitors price server-side) while the TP leg shows status="new" — both
    are active. Adjust a leg's price with replace_stock_order; canceling any one
    order in the group cancels the rest.

    OCO attaches a take-profit + stop-loss exit pair to a position you already hold
    (no entry leg). Use order_type="limit" with limit_price as the take-profit and
    stop_loss_stop_price as the stop; take_profit_limit_price defaults to limit_price.
    """
    return await place_order_impl(
        ctx,
        symbol=symbol,
        qty=qty,
        notional=notional,
        side=side,
        order_type=order_type,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        trail_percent=trail_percent,
        order_class=order_class,
        take_profit_limit_price=take_profit_limit_price,
        stop_loss_stop_price=stop_loss_stop_price,
        stop_loss_limit_price=stop_loss_limit_price,
        extended_hours=extended_hours,
        thesis=thesis,
        invalidation=invalidation,
        log_component="order",
        market=MarketType.STOCKS,
    )


@tool_spec(TRADE, market=MarketType.STOCKS)
async def replace_stock_order(
    order_id: Annotated[str, Field(description="The order ID to replace")],
    qty: Annotated[float | None, Field(description="New quantity", gt=0)] = None,
    limit_price: Annotated[float | None, Field(description="New limit price", gt=0)] = None,
    stop_price: Annotated[float | None, Field(description="New stop price", gt=0)] = None,
    trail_percent: Annotated[float | None, Field(description="New trail percent", gt=0)] = None,
    time_in_force: Annotated[
        Literal["day", "gtc", "ioc", "fok"] | None,
        Field(description="New time in force"),
    ] = None,
    ctx: Context | None = None,
) -> Order:
    """Replace (modify) an existing open stock order.

    Each parameter overrides the corresponding attribute on the existing
    order. Parameters not specified remain unchanged. The broker creates a new
    order with a new ID — the original transitions to 'replaced' status.
    Bracket/OCO orders and their legs take price changes only — qty and
    time_in_force are fixed. To resize, cancel the group and place a new one
    (e.g. an OCO for a held position).
    """
    return await replace_order_impl(
        ctx,
        order_id=order_id,
        qty=qty,
        limit_price=limit_price,
        stop_price=stop_price,
        trail_percent=trail_percent,
        time_in_force=time_in_force,
        market=MarketType.STOCKS,
    )


# cancel_order, cancel_all_orders — shared implementations in mcp/tools/orders.py


# ── Position Management ─────────────────────────────────────────────────────


@tool_spec(TRADE, market=MarketType.STOCKS)
async def close_stock_position(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    ctx: Context,
) -> ClosePositionResult:
    """Close your entire stock position at market (sell a long, buy back a short), after
    cancelling your open orders in it. Outside regular hours the close queues for the next open.
    """
    return await close_position_impl(ctx, symbol=symbol, market=MarketType.STOCKS)


# ── Market Data ──────────────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_quote(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    ctx: Context,
) -> Quote:
    """Get the latest quote via the broker (bid/ask) for a stock.

    Indices (VIX, WTI, etc.) are not quotable — use tradeable proxies like
    VIXY/VXX or USO instead.
    """
    return await get_quote_impl(ctx, symbol=symbol, market=MarketType.STOCKS)


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_quotes(
    symbols: Annotated[str, Field(description="Comma-separated tickers, e.g. 'AAPL,MSFT,GOOG'")],
    ctx: Context,
) -> QuoteList:
    """Get latest quotes via the broker for multiple stocks."""
    return await get_quotes_impl(ctx, symbols=symbols, market=MarketType.STOCKS)


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_bars(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[int, Field(description="Newest bars to return", ge=1, le=1000)] = 30,
    ctx: Context | None = None,
) -> BarList:
    """Get historical OHLCV bars via the broker for a stock.

    Periods without a trade have no bar, so thin names can return fewer than
    limit. forming_last_bar=true means the newest bar's window is still open; once
    it closes, the bar can still change for about 30s. For 1Day the window is the
    New York calendar day: after 4pm ET extended-hours prints keep adding volume,
    but the close stays the regular session's last print.
    """
    return await get_bars_impl(
        ctx, symbol=symbol, timeframe=timeframe, limit=limit, market=MarketType.STOCKS
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_multi_stock_bars(
    symbols: Annotated[str, Field(description="Comma-separated tickers, e.g. 'AAPL,MSFT,GOOG'")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[
        int, Field(description="Newest bars per symbol", ge=1, le=MULTI_BARS_MAX)
    ] = 30,
    ctx: Context | None = None,
) -> MultiBarList:
    """Get historical OHLCV bars via the broker for several stocks in one call.

    Returns bars keyed by ticker, each entry shaped like get_stock_bars, and
    no_bars for tickers with none recently (unknown or not trading). Symbols
    times limit must stay within 200 bars per call — chunk larger sets.
    """
    return await get_multi_bars_impl(
        ctx, symbols=symbols, timeframe=timeframe, limit=limit, market=MarketType.STOCKS
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_snapshot(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    ctx: Context,
) -> MarketSnapshot:
    """Get snapshot for a stock: latest trade price, quote, minute/daily bars.

    Outside regular hours the trade and quote can be the prior session's last
    values — check latest_trade_timestamp / latest_quote_timestamp before
    treating them as live. daily_bar is today's session once regular hours
    open; before 9:30am ET it is the last completed session and
    previous_daily_bar the one before that.
    """
    return await get_snapshot_impl(ctx, symbol=symbol, market=MarketType.STOCKS)


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_snapshots(
    symbols: Annotated[str, Field(description="Comma-separated tickers, e.g. 'AAPL,MSFT,GOOG'")],
    ctx: Context,
) -> MultiSnapshots:
    """Get snapshots via the broker for several stocks in one call.

    Returns snapshots keyed by ticker, each shaped like get_stock_snapshot
    (same after-hours and pre-open caveats), and not_found for tickers with no
    data. At most 40 tickers per call — chunk larger sets.
    """
    return await get_snapshots_impl(ctx, symbols=symbols, market=MarketType.STOCKS)


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_news(
    symbols: Annotated[
        str,
        Field(
            description="Comma-separated tickers to filter by (e.g. 'AAPL,MSFT'). "
            "Empty for every ticker"
        ),
    ] = "",
    limit: Annotated[
        int, Field(description="Number of articles to return (max 50)", ge=1, le=50)
    ] = 10,
    include_content: Annotated[
        bool,
        Field(
            description="Include each article's body as markdown text. "
            "Default false for compact scanning"
        ),
    ] = False,
    start: Annotated[
        str, Field(description="ISO 8601 start time filter (e.g. '2026-03-17T10:00:00Z')")
    ] = "",
    end: Annotated[
        str, Field(description="ISO 8601 end time filter (e.g. '2026-03-17T16:00:00Z')")
    ] = "",
    ctx: Context | None = None,
) -> NewsList:
    """Get recent financial news via the broker (not comprehensive).

    Mostly single-ticker company items (press releases, filings, analyst
    actions); macro, policy and index news may be missing, and an item can
    trail its event by hours. Optionally filtered by symbol and/or time range.
    """
    return await get_news_impl(
        ctx,
        symbols=symbols,
        limit=limit,
        include_content=include_content,
        start=start,
        end=end,
        market=MarketType.STOCKS,
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_movers(
    top: Annotated[int, Field(description="Number of results per category", ge=1, le=50)] = 10,
    ctx: Context | None = None,
) -> MarketMovers:
    """Get top market movers — gainers, losers, and most active stocks.

    Returns the top N gainers, losers (by % change), and most active (by
    volume). Percent change is the regular-session close vs the prior close;
    the lists reset at the 9:30am ET open, so before it they describe the
    previous trading day, and after the close they hold at closing values.
    """
    state: StockServerState = get_state(ctx, market=MarketType.STOCKS)
    md = state.market_data
    movers, actives = await asyncio.gather(
        md.get_market_movers(top=top),
        md.get_most_actives(top=top),
    )
    return MarketMovers(
        gainers=movers["gainers"],
        losers=movers["losers"],
        most_active=actives,
    )


# ── Technical Analysis ────────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_technicals(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL')")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[
        int,
        Field(
            description="Bars to fetch for computation (more = better long-period accuracy)",
            ge=1,
            le=1000,
        ),
    ] = 200,
    ctx: Context | None = None,
) -> TechnicalSnapshot:
    """Get technical indicators via the broker: moving averages, RSI, MACD, Bollinger Bands, ATR.

    Returns the latest value of each indicator (SMA 20/50/200, EMA 9/21, RSI 14,
    MACD line/signal/histogram, Bollinger Bands, ATR 14, average volume of the 20
    bars before the latest) computed from bars at the requested timeframe, plus
    the latest close, so you don't need to compute them from raw bars. An
    indicator is null when the bars don't cover its period. last_bar_date appears
    only when the newest bar predates the latest completed session: no trades
    since (e.g. delisted, renamed, halted). Interpret the values yourself against
    price.
    """
    return await get_technicals_impl(
        ctx, symbol=symbol, timeframe=timeframe, limit=limit, market=MarketType.STOCKS
    )


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_multi_stock_technicals(
    symbols: Annotated[str, Field(description="Comma-separated tickers, e.g. 'AAPL,MSFT,GOOG'")],
    timeframe: Annotated[BarTimeframe, Field(description="Bar size")] = "1Day",
    limit: Annotated[
        int,
        Field(
            description="Bars per ticker to compute from (more = better long-period accuracy)",
            ge=1,
            le=MULTI_TECHNICALS_LIMIT_MAX,
        ),
    ] = 200,
    ctx: Context | None = None,
) -> MultiTechnicals:
    """Get technical indicators via the broker for several stocks in one call.

    Returns indicators keyed by ticker, each shaped like get_stock_technicals,
    and no_bars for tickers with none in the lookback. At most 50 tickers per
    call — chunk larger sets.
    """
    return await get_multi_technicals_impl(
        ctx, symbols=symbols, timeframe=timeframe, limit=limit, market=MarketType.STOCKS
    )


# ── Market Clock ─────────────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_trading_clock(ctx: Context) -> MarketClock:
    """Get the market clock: timestamp, is_open, next_open, next_close, session.

    is_open is the regular session (9:30am-4:00pm ET). session names the live
    US-equity session — regular, pre_market (4:00-9:30am ET), after_hours
    (4:00-8:00pm ET), overnight (8:00pm-4:00am ET), or closed (no live session,
    e.g. weekend/holiday) — so an extended or overnight window is visible even when
    is_open is false; it is absent only when the session can't be determined.
    Extended/overnight execution needs extended_hours=true (a simple limit order,
    time_in_force 'day' or 'gtc').
    """
    state: StockServerState = get_state(ctx, market=MarketType.STOCKS)
    clock = await state.broker.get_clock()
    clock.session = await resolve_market_session(state.broker, clock)
    return clock


# ── Market Calendar ──────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_trading_calendar(
    start_date: Annotated[
        str,
        Field(
            description="Start date YYYY-MM-DD (default: today)",
        ),
    ] = "",
    end_date: Annotated[
        str,
        Field(
            description="End date YYYY-MM-DD (default: 14 days from start)",
        ),
    ] = "",
    ctx: Context | None = None,
) -> CalendarList:
    """Get the trading calendar showing which days the market is open.

    Returns trading days with open/close times in Eastern Time.
    Use this to plan around holidays, early closes, and weekends.
    Early close days (e.g. day before Thanksgiving) show close_time
    earlier than the normal "16:00".
    """
    state: StockServerState = get_state(ctx, market=MarketType.STOCKS)
    start = start_date or trading_date(datetime.now(UTC)).isoformat()
    end = end_date or (date.fromisoformat(start) + timedelta(days=14)).isoformat()
    days = await state.broker.get_calendar(start=start, end=end)
    return CalendarList(trading_days=days)


# ── Asset Info ───────────────────────────────────────────────────────────


@tool_spec(MARKET_READ, market=MarketType.STOCKS)
async def get_stock_asset(
    symbol: Annotated[str, Field(description="Stock ticker (e.g. 'AAPL', 'SPY')")],
    ctx: Context | None = None,
) -> AssetInfo:
    """Look up asset information via the broker: name, exchange, type, and tradability.

    Returns whether the asset is tradable, fractionable, shortable, and
    overnight_tradable (eligible for the 8:00pm-4:00am ET overnight session). Use
    this to verify a symbol before trading or to learn what a ticker represents.
    shortable is current borrow status: true means easy to borrow and already
    located, so a short needs no locate request; false means no short can be
    opened now (typically hard to borrow). Opening a short also needs short
    selling enabled in your risk limits.
    """
    return await get_asset_impl(ctx, symbol=symbol, market=MarketType.STOCKS)


STOCK_TOOLS: tuple[Callable[..., Any], ...] = (
    place_stock_order,
    replace_stock_order,
    get_stock_position,
    close_stock_position,
    get_stock_quote,
    get_stock_quotes,
    get_stock_bars,
    get_multi_stock_bars,
    get_stock_snapshot,
    get_stock_snapshots,
    get_stock_news,
    get_stock_technicals,
    get_multi_stock_technicals,
    get_stock_asset,
    get_stock_movers,
    get_trading_clock,
    get_trading_calendar,
)
