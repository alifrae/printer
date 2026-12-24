"""Broker protocols — the stable contract between callers and concrete brokers.

External code (MCP tools, reconciliation, dashboard, prompt builders) depends
on these protocols, never on a concrete broker class.  Adapters own their
HTTP client as an internal detail and surface protocol-level behavior:
trade operations, policy (fees, error types, capabilities), and the text
they contribute to agent-visible prompts.

One adapter may satisfy multiple protocols (Alpaca serves both
``StockBroker`` and ``CryptoBroker``).  Dispatch sites key off
``MarketType`` rather than ``isinstance`` — ``runtime_checkable`` only
checks attribute presence and could be hijacked by accidental overlap.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from printer.brokers.names import BrokerName
from printer.support.types import MarketType

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from printer.trading.models import (
        AccountSummary,
        AssetInfo,
        BrokerPosition,
        MarketClock,
        MultilegOrderRequest,
        Order,
        OrderRequest,
        OrderSide,
        Position,
        TimeInForce,
        TradingDay,
    )
    from printer.trading.prediction import (
        Balance,
        Candlestick,
        ContractOrder,
        ContractOrderRequest,
        ContractPosition,
        Event,
        Fill,
        Market,
        MarketDetail,
        MarketMatch,
        Orderbook,
        Series,
        Settlement,
        Trade,
    )


@runtime_checkable
class Broker(Protocol):
    """Minimum contract every broker satisfies — used by generic code."""

    name: BrokerName
    markets: frozenset[MarketType]

    @property
    def error_types(self) -> tuple[type[BaseException], ...]:
        """Exception types that represent transient broker/transport errors."""
        ...

    def format_error(self, e: BaseException) -> str:
        """Extract a human-readable reason from a broker error."""
        ...

    def error_status_code(self, e: BaseException) -> int | None:
        """HTTP status code on a broker API error, or ``None`` for transport errors."""
        ...

    def refuses_credentials(self, e: BaseException) -> bool:
        """Whether *e*, from an account call, is the broker refusing the API keys
        themselves, rather than an outage, a block or this host's clock."""
        ...

    @staticmethod
    def classify_market(symbol: str) -> MarketType | None:
        """Return the specific market type this broker uses for the symbol, or ``None``.

        A broker that serves multiple market types (e.g. Alpaca — stocks and crypto)
        distinguishes by symbol convention here; the top-level ``classify_symbol``
        helper aggregates across brokers without instantiating any of them.
        """
        ...

    @staticmethod
    def agent_notes(market: MarketType) -> str | None:
        """Short broker/market-specific prompt annex (fees, quirks), or ``None``.

        Pure metadata lookup — doesn't require a broker instance.  The
        top-level ``_market_rules`` helper calls this via the registry spec
        without building an HTTP client.
        """
        ...

    @staticmethod
    def default_index_symbol(market: MarketType) -> str | None:
        """Representative symbol to chart as the market index, or ``None``.

        Used by snapshot helpers to pick an index alongside position symbols.
        Format is broker-specific (``BTC/USD`` for Alpaca, could be
        ``BTCUSDT`` on another venue).  Prediction brokers return ``None``.
        """
        ...

    async def get_account_summary(self) -> tuple[Decimal, Decimal, Decimal]:
        """Return ``(equity, buying_power, cash)`` for the broker account.

        Uniform shape across every broker.  ``buying_power`` is the spendable
        capital available for new orders — for spot brokers this includes
        margin; for prediction brokers it's the same as cash (no margin).
        ``cash`` is the settled cash balance.  The gap ``buying_power - cash``
        reveals how much margin is currently in use.
        """
        ...

    async def cancel_order(self, order_id: str, *, symbol: str) -> Decimal | None:
        """Cancel an open order by id; ``symbol`` is the order's symbol, which some venues route by.

        Returns the quantity the venue confirms it canceled (the unfilled
        remainder it took off its book), or None when it only accepted the
        request or had nothing to cancel — read the order back for its status.
        A refusal raises the venue's error; a 422 may only mean the order
        already ended.
        """
        ...

    async def close_position(
        self,
        symbol: str,
        qty: Decimal,
        *,
        is_long: bool,
        client_order_id: str,
    ) -> None:
        """Submit a close order that unwinds ``qty`` of ``symbol``.

        Admin-initiated teardown path (used by the dashboard session-delete
        and liquidate flows).  Spot brokers sell-to-close longs / buy-to-close
        shorts at market and use ``is_long`` to pick the side; prediction
        brokers submit an aggressive opposite-side IOC and ignore ``is_long``
        (the composite symbol already encodes which side to unwind).
        Risk checks are intentionally bypassed — this is operator action,
        not an agent trade.

        ``client_order_id`` is session-prefixed, so reconciliation attributes
        the close (and its fill) to the session and the book flattens cleanly.

        Raises when the close can't be placed, or when an immediate-or-cancel
        close fills none of the position.
        """
        ...

    async def close(self) -> None:
        """Release HTTP connections / resources."""
        ...

    def estimate_fee_in_base(
        self,
        *,
        symbol: str,
        filled_qty: Decimal,
        filled_avg_price: Decimal,
        side: OrderSide,
    ) -> Decimal:
        """Fee deducted from the **base asset** on a fill.

        The broker classifies ``symbol`` to decide whether a base-asset fee
        applies.  Relevant only for crypto spot brokers that charge the
        taker fee in the base currency (e.g. Alpaca deducts BTC on a
        BTC/USD buy).  Every other broker — stocks, prediction, and any
        crypto broker whose fees are charged in USD — returns ``ZERO`` so
        callers can treat this uniformly.
        """
        ...


@runtime_checkable
class StockBroker(Broker, Protocol):
    """Brokers that trade publicly-listed stocks.

    Stocks have market hours and a trading calendar, support complex order
    classes (bracket / OCO / OTO), and settle T+1.
    """

    async def submit_order(self, request: OrderRequest) -> Order: ...

    async def submit_multileg_order(self, request: MultilegOrderRequest) -> Order: ...

    async def get_order(self, order_id: str) -> Order: ...

    async def replace_order(
        self,
        order_id: str,
        *,
        qty: Decimal | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        time_in_force: TimeInForce | None = None,
        client_order_id: str | None = None,
    ) -> Order: ...

    async def get_account(self) -> AccountSummary: ...

    async def get_positions(self) -> list[BrokerPosition]: ...

    async def get_clock(self) -> MarketClock: ...

    async def get_calendar(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> list[TradingDay]: ...

    async def get_asset(self, symbol: str) -> AssetInfo: ...

    async def get_assets(
        self,
        *,
        asset_class: str = "",
        status: str = "active",
    ) -> list[AssetInfo]: ...

    def estimate_fee(
        self,
        *,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        side: OrderSide,
        market: MarketType,
    ) -> Decimal:
        """Estimate broker fees for a fill (static math, no HTTP).

        ``filled_avg_price`` is ``None`` while the order is unfilled — in
        that case implementations must return ``ZERO`` so callers can
        compute a provisional fee before the fill price is known.
        """
        ...


@runtime_checkable
class CryptoBroker(Broker, Protocol):
    """Brokers that trade crypto spot markets.

    Crypto trades 24/7, has no trading calendar, supports fractional units
    natively, and typically offers a simpler order surface than equities
    (no bracket / OCO / OTO on most venues).  Crypto-specific features
    (staking, perps, margin) land here as this protocol grows.
    """

    async def submit_order(self, request: OrderRequest) -> Order: ...

    async def get_order(self, order_id: str) -> Order: ...

    async def replace_order(
        self,
        order_id: str,
        *,
        qty: Decimal | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        time_in_force: TimeInForce | None = None,
        client_order_id: str | None = None,
    ) -> Order: ...

    async def get_account(self) -> AccountSummary: ...

    async def get_positions(self) -> list[BrokerPosition]: ...

    async def get_asset(self, symbol: str) -> AssetInfo: ...

    async def get_assets(
        self,
        *,
        asset_class: str = "",
        status: str = "active",
    ) -> list[AssetInfo]: ...

    def estimate_fee(
        self,
        *,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        side: OrderSide,
        market: MarketType,
    ) -> Decimal:
        """Estimate broker fees deducted from USD cash on the fill.

        Returns ``ZERO`` when ``filled_avg_price`` is ``None`` or when the
        fee isn't taken from USD — crypto brokers that charge buy fees in
        the base asset must return ``ZERO`` here and report the fee via
        ``estimate_fee_in_base`` so the virtual book doesn't double-count.
        """
        ...


@runtime_checkable
class PredictionBroker(Broker, Protocol):
    """Brokers for binary/scalar prediction contracts."""

    async def submit_order(self, request: ContractOrderRequest) -> ContractOrder: ...

    async def get_order(self, order_id: str) -> ContractOrder: ...

    async def get_orders(
        self,
        *,
        ticker: str | None = None,
        status: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
    ) -> list[ContractOrder]: ...

    async def get_balance(self) -> Balance: ...

    async def get_positions(self) -> list[ContractPosition]: ...

    async def get_fills(
        self,
        *,
        ticker: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[Fill], str | None]: ...

    async def get_settlements(
        self,
        *,
        ticker: str | None = None,
        event_ticker: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
        limit: int = 100,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Settlement], str | None]: ...

    async def enrich_positions(self, positions: list[Position]) -> list[Position]:
        """Attach current contract prices to virtual positions.

        The implementation is free to choose its own data source (order book,
        last-trade price, or market API) — callers just get prices back on the
        returned ``Position`` objects.
        """
        ...

    # Prediction discovery surface (Kalshi-shaped today).  If a second
    # prediction broker is added, consider splitting into a separate
    # PredictionMarketData protocol.
    async def get_events(
        self,
        *,
        series_ticker: str | None = None,
        limit: int = 20,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Event], str | None]: ...

    async def get_event(self, event_ticker: str) -> Event: ...

    async def get_markets(
        self,
        *,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
        tickers: str | None = None,
        status: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Market], str | None]: ...

    def scan_open_markets(
        self,
        *,
        series_ticker: str | None,
        min_close_ts: int | None,
        max_close_ts: int | None,
        exclude_parlays: bool,
        max_pages: int,
    ) -> AsyncGenerator[tuple[list[Market], bool]]:
        """Open markets page by page; yields (markets, more pages remain), up to ``max_pages``."""
        ...

    async def get_market(self, ticker: str) -> MarketDetail: ...

    async def get_markets_by_tickers(self, tickers: list[str]) -> dict[str, Market]:
        """Batched market lookup; tickers the venue omits are absent from the map."""
        ...

    async def get_orderbook(self, ticker: str) -> Orderbook: ...

    async def get_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        *,
        period_minutes: int = 1440,
        limit: int = 50,
    ) -> list[Candlestick]: ...

    async def get_trades(
        self,
        ticker: str,
        *,
        limit: int = 50,
        cursor: str | None = None,
        min_ts: int | None = None,
        max_pages: int = 1,
    ) -> tuple[list[Trade], str | None]:
        """Public trades newest first, ``limit`` a page for up to ``max_pages`` pages;
        ``min_ts`` (Unix seconds) bounds them. The cursor is None once none remain."""
        ...

    async def get_series(self, series_ticker: str) -> Series: ...

    async def search_markets(self, query: str) -> list[MarketMatch]:
        """Open markets a fuzzy text query matches, most relevant first, each ticker once."""
        ...

    async def get_tags_by_categories(self) -> dict[str, list[str]]: ...

    async def series_in_category(self, category: str) -> frozenset[str]:
        """Series tickers the venue lists under ``category``; empty for an unknown name."""
        ...

    async def series_of_events(self, event_tickers: Sequence[str]) -> dict[str, str]:
        """event_ticker -> series_ticker. Fail-closed: raises on an event with no series."""
        ...

    async def resolve_event_ticker(self, ticker: str) -> str:
        """Return the event_ticker for a market ticker.

        Implementations should cache aggressively — event_ticker is immutable
        once a market is created. Used by the event-exposure risk check.
        """
        ...

    async def resolve_event_tickers(self, tickers: list[str]) -> dict[str, str]:
        """Resolve many tickers in parallel. Fail-closed: raises if any fails."""
        ...

    async def resolve_series_ticker(self, ticker: str) -> str:
        """Return the series_ticker for a market ticker.

        Two-hop resolve: market → event_ticker → series_ticker. Implementations
        should cache aggressively. Used by the series allow/block risk check.
        Fail-closed: raises on broker error or empty series_ticker.
        """
        ...

    async def resolve_category(self, event_ticker: str) -> str:
        """Return an event's category (Kalshi carries it on the event, not the market)."""
        ...
