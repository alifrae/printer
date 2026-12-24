"""Response models for MCP tool structured output.

These wrappers give list, paginated, and composite tool responses descriptive
field names in the serialized result. Tool registration passes
``output_schema=None`` (server.py), so agents never see a JSON schema for
returns — docstrings must describe what a tool returns.
"""

from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from printer.support.utils import ZERO, Dec, share_price

if TYPE_CHECKING:
    from printer.tracking.models import FillEvent, OrderLog, SettlementRecord

from pydantic import BaseModel, ConfigDict, Field, computed_field

from printer.trading.models import (
    ActiveStock,
    AssetInfo,
    Bar,
    MarketMover,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    Order,
    Position,
    Quote,
    StrategyAccount,
    TradingDay,
    no_quote_note,
)
from printer.trading.prediction import (
    Candlestick,
    ContractOrder,
    Event,
    Market,
    MarketQuote,
    Trade,
)
from printer.trading.technicals import TechnicalSnapshot

# ── List wrappers ─────────────────────────────────────────────────────────


class AssetList(BaseModel):
    """Tradeable assets matching the query."""

    assets: list[AssetInfo]


class QuoteList(BaseModel):
    """List of latest quotes."""

    quotes: list[Quote]


class MarketQuoteList(BaseModel):
    """Prediction market price snapshots."""

    quotes: list[MarketQuote]
    not_found: list[str] = Field(
        default_factory=list,
        description=(
            "Requested tickers with no matching market at the broker — "
            "verify the exact ticker before retrying"
        ),
    )


class BarList(BaseModel):
    """Historical OHLCV bars."""

    bars: list[Bar]
    # True when the newest bar's period hasn't closed yet (partial close/volume).
    forming_last_bar: bool = False


class MultiBarList(BaseModel):
    """Historical OHLCV bars for several symbols, keyed by symbol."""

    bars: dict[str, BarList]
    # Requested symbols with no bars in the lookback window — unknown, or no trades in it.
    no_bars: list[str] = Field(default_factory=list)


class MultiTechnicals(BaseModel):
    """Technical indicator snapshots for several symbols, keyed by symbol."""

    technicals: dict[str, TechnicalSnapshot]
    # Requested symbols with no bars in the lookback window — unknown, or no trades in it.
    no_bars: list[str] = Field(default_factory=list)


class MultiSnapshots(BaseModel):
    """Market snapshots for several symbols, keyed by symbol."""

    snapshots: dict[str, MarketSnapshot]
    # Requested symbols the broker returned no snapshot for.
    not_found: list[str] = Field(default_factory=list)


class OptionChainList(BaseModel):
    """Options chain for an underlying with embedded spot price.

    The agent always needs the underlying spot price to evaluate moneyness,
    pick strikes, and reason about delta — Alpaca's chain endpoint doesn't
    include it, so the chain tool fetches it separately and embeds it here.
    """

    underlying: str
    underlying_price: Dec
    underlying_quote_timestamp: datetime | None = None
    contracts: list[OptionSnapshot]


class NewsList(BaseModel):
    """News articles matching the query."""

    articles: list[NewsArticle]


class PositionList(BaseModel):
    """Open positions for the strategy."""

    positions: list[Position]


class SnapshotEntry(BaseModel):
    """Point-in-time portfolio state."""

    timestamp: datetime
    equity: Dec
    buying_power: Dec
    cash: Dec
    total_pnl: Dec


class SnapshotList(BaseModel):
    """Portfolio equity snapshots over time."""

    snapshots: list[SnapshotEntry]
    offset: int
    has_more: bool


class SessionMetrics(BaseModel):
    """Performance metrics for the session."""

    total_pnl: Dec
    return_pct: Dec
    order_count: int
    win_rate_pct: Dec | None = None
    profit_factor: Dec | None = None
    expectancy: Dec | None = None
    benchmark_symbol: str | None = None
    benchmark_return_pct: Dec | None = None
    alpha_pct: Dec | None = None
    alpha_window_start: str | None = None


class NoteKey(BaseModel):
    """Note summary for listing (key, size, last updated — no content)."""

    key: str
    chars: int
    updated_at: datetime


class NoteContent(BaseModel):
    """A saved note."""

    key: str
    content: str
    updated_at: datetime


class RunningMemoryContent(BaseModel):
    """Persistent running memory maintained by the light dream."""

    content: str
    available: bool = True


class NoteList(BaseModel):
    """Agent note keys in this session, plus the store's size against its budget."""

    notes: list[NoteKey]
    total_chars: int
    budget_chars: int


class CurrentTime(BaseModel):
    """The current wall-clock time in UTC and US Eastern."""

    utc: str
    eastern: str
    weekday: str


class CandlestickList(BaseModel):
    """Prediction market price candles."""

    candlesticks: list[Candlestick]


# ── Cursor-paginated ──────────────────────────────────────────────────────


class EventsPage(BaseModel):
    """Paginated prediction market events."""

    events: list[Event]
    next_cursor: str | None = None


class MarketsPage(BaseModel):
    """Paginated prediction markets."""

    markets: list[Market]
    next_cursor: str | None = None


class TradesPage(BaseModel):
    """Paginated public trades for a market."""

    trades: list[Trade]
    next_cursor: str | None = None


class SettlementSummary(BaseModel):
    """A settled prediction market position."""

    symbol: str
    qty: Dec
    avg_entry_price: Dec
    settlement_price: Dec
    pnl: Dec
    market_result: str | None = None  # yes, no, void, scalar
    settled_at: str

    @classmethod
    def from_settlement(cls, r: SettlementRecord) -> SettlementSummary:
        return cls(
            symbol=r.symbol,
            qty=r.qty,
            avg_entry_price=r.avg_entry_price,
            settlement_price=r.settlement_price,
            pnl=r.pnl,
            market_result=r.market_result.value if r.market_result else None,
            settled_at=r.settled_at.isoformat(),
        )


class SettlementsPage(BaseModel):
    """Session-scoped settlement history (offset-paginated)."""

    settlements: list[SettlementSummary]
    total: int
    offset: int = 0
    has_more: bool = False


# ── Offset-paginated ─────────────────────────────────────────────────────


class OrderSummary(BaseModel):
    """Order record."""

    order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str = "market"
    qty: Dec
    limit_price: Dec | None = None
    stop_price: Dec | None = None
    trail_percent: Dec | None = None
    time_in_force: str | None = None
    expires_at: str | None = None
    extended_hours: bool | None = None
    filled_qty: Dec = ZERO
    filled_avg_price: Dec | None = None
    status: str
    created_at: str
    updated_at: str
    total_fees: Dec = ZERO
    parent_order_id: str | None = None
    order_class: str = "simple"
    thesis: str | None = None
    invalidation: str | None = None

    @classmethod
    def from_order(cls, order: OrderLog) -> OrderSummary:
        """Construct from an OrderLog model."""
        return cls(
            order_id=order.order_id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            qty=order.qty,
            limit_price=share_price(order.symbol, order.limit_price),
            stop_price=share_price(order.symbol, order.stop_price),
            trail_percent=order.trail_percent,
            time_in_force=order.time_in_force,
            expires_at=order.expires_at.isoformat() if order.expires_at is not None else None,
            extended_hours=order.extended_hours,
            filled_qty=order.filled_qty,
            filled_avg_price=share_price(order.symbol, order.filled_avg_price),
            status=order.status,
            created_at=order.created_at.isoformat(),
            updated_at=(order.updated_at or order.created_at).isoformat(),
            total_fees=order.total_fees,
            parent_order_id=order.parent_order_id,
            order_class=order.order_class,
            thesis=order.thesis,
            invalidation=order.invalidation,
        )


class PredictionOrderResult(ContractOrder):
    """A placed prediction order."""

    avg_fill_price: Dec | None = None


class OrdersPage(BaseModel):
    """Paginated orders."""

    orders: list[OrderSummary]
    total: int
    offset: int
    has_more: bool


class FillEventSummary(BaseModel):
    """A single fill event — incremental fill delta for an order."""

    order_id: str
    symbol: str
    side: str
    fill_qty: Dec
    fill_price: Dec
    total_filled_qty: Dec
    total_qty: Dec
    order_type: str
    limit_price: Dec | None
    timestamp: str

    @classmethod
    def from_fill(cls, f: FillEvent) -> FillEventSummary:
        return cls(
            order_id=f.order_id,
            symbol=f.symbol,
            side=f.side,
            fill_qty=f.fill_qty,
            fill_price=share_price(f.symbol, f.fill_price),
            total_filled_qty=f.total_filled_qty,
            total_qty=f.total_qty,
            order_type=f.order_type,
            limit_price=share_price(f.symbol, f.limit_price),
            timestamp=f.timestamp.isoformat(),
        )


class FillsPage(BaseModel):
    """Paginated fill events."""

    fills: list[FillEventSummary]
    offset: int
    has_more: bool


# ── Calendar / Asset ──────────────────────────────────────────────────────


class CalendarList(BaseModel):
    """Trading calendar for a date range (times in Eastern Time)."""

    trading_days: list[TradingDay]


# ── Composite ─────────────────────────────────────────────────────────────


class MarketMovers(BaseModel):
    """Top gainers, losers, and most active stocks."""

    gainers: list[MarketMover]
    losers: list[MarketMover]
    most_active: list[ActiveStock]


class ActiveMarketSummary(BaseModel):
    """Lightweight prediction market info for active markets list."""

    ticker: str
    event_ticker: str
    title: str
    category: str = ""  # text-search rows; browse rows when filtering by category
    volume: Dec
    open_interest: Dec | None = None
    yes_bid: Dec
    yes_ask: Dec
    implied_probability: Dec
    close_time: datetime | None = None


class MarketSearchResults(BaseModel):
    """Prediction markets matching search criteria."""

    markets: list[ActiveMarketSummary]
    total_fetched: int
    matched: int
    query: str | None = None
    note: str | None = None


class CategoryMap(BaseModel):
    """Prediction market categories and their tags."""

    categories: dict[str, list[str]]


class PortfolioSummary(BaseModel):
    """Combined account and positions overview."""

    account: StrategyAccount
    positions: list[Position]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def position_count(self) -> int:
        return len(self.positions)

    @computed_field(exclude_if=lambda note: note is None)  # type: ignore[prop-decorator]
    @property
    def note(self) -> str | None:
        return no_quote_note(self.positions)


class ClosePositionResult(BaseModel):
    """Result of closing an equity/crypto position."""

    order: Order
    warning: str | None = None


class CycleOrderSummary(BaseModel):
    """Order summary within a cycle history entry."""

    order_id: str
    side: str
    symbol: str
    qty: Dec
    filled_qty: Dec
    order_type: str
    limit_price: Dec | None = None
    filled_avg_price: Dec | None = None
    status: str

    @classmethod
    def from_order(cls, order: OrderLog) -> CycleOrderSummary:
        return cls(
            order_id=order.order_id,
            side=order.side,
            symbol=order.symbol,
            qty=order.qty,
            filled_qty=order.filled_qty,
            order_type=order.order_type,
            limit_price=share_price(order.symbol, order.limit_price),
            filled_avg_price=share_price(order.symbol, order.filled_avg_price),
            status=order.status,
        )


class CycleEntry(BaseModel):
    """Single cycle in the cycle history."""

    cycle_number: int
    started_at: str
    ended_at: str | None = None
    status: str
    summary: str
    next_cycle_plan: str
    orders: list[CycleOrderSummary]


class OmittedCycle(BaseModel):
    """A cycle that never finished, so it has no history entry."""

    cycle_number: int
    status: str


class CycleHistory(BaseModel):
    """Historical cycle entries for the current session."""

    cycles: list[CycleEntry]
    omitted: list[OmittedCycle] = []
    # True when the page was size-cut below the requested limit.
    truncated: bool = False


# ── Status responses ──────────────────────────────────────────────────────


class SaveStatus(BaseModel):
    """Result of saving a note, with the store's size against its budget."""

    status: str
    key: str
    total_chars: int
    budget_chars: int


class DeleteStatus(BaseModel):
    """Result of deleting a note."""

    status: str
    key: str


class LinkedOrderStatus(BaseModel):
    order_id: str
    status: str


class CancelStatus(BaseModel):
    """Result of canceling an order."""

    status: str
    order_id: str
    warning: str | None = None
    linked_orders: list[LinkedOrderStatus] = Field(default_factory=list)


class FeedbackStatus(BaseModel):
    """Result of sending agent feedback."""

    status: Literal["logged"]
    category: Literal["issue", "suggestion", "missing_capability", "observation"]


class CancelAllStatus(BaseModel):
    """Result of canceling all open orders."""

    status: str
    count: int
    failed_order_ids: list[str] = []
    not_final_order_ids: list[str] = []
    filled_order_ids: list[str] = []


class ExitType(StrEnum):
    """How a round trip was closed."""

    TRADE = "trade"
    SETTLEMENT = "settlement"


class RoundTripSummary(BaseModel):
    """A matched entry/exit trade pair with P&L."""

    symbol: str
    qty: Dec
    entry_price: Dec
    exit_price: Dec
    pnl: Dec
    pnl_pct: Dec
    exit_type: ExitType = ExitType.TRADE


class RoundTripPage(BaseModel):
    """Paginated round-trip trade history."""

    round_trips: list[RoundTripSummary]
    total: int
    offset: int
    has_more: bool
    total_pnl: Dec


# ── Introspection (dreamer) ──────────────────────────────────────────────


class CycleOutput(BaseModel):
    """Raw streaming output for a cycle (thinking, tool calls, text)."""

    cycle_number: int
    total_chars: int
    offset: int
    content: str
    truncated: bool


class ToolCallEntry(BaseModel):
    """Single MCP tool call in a cycle (args/result truncated)."""

    id: str
    tool_name: str
    args: str
    result_preview: str
    duration_ms: int
    error: str | None = None
    subagent_name: str = ""
    from_script: bool = False


class ToolCallList(BaseModel):
    """Tool calls for a specific cycle."""

    cycle_number: int
    tool_calls: list[ToolCallEntry]
    total: int
    offset: int
    has_more: bool


class ToolCallDetail(BaseModel):
    """Full detail of a single MCP tool call (untruncated)."""

    id: str
    tool_name: str
    args: str
    result: str
    duration_ms: int
    error: str | None = None
    timestamp: str
    subagent_name: str = ""
    from_script: bool = False
    refused: bool = False
    benign: bool = False


class RoundTripDetail(RoundTripSummary):
    """Round trip with cycle numbers for entry/exit (for dreamer correlation)."""

    entry_cycle: int | None = None
    exit_cycle: int | None = None
    entry_thesis: str | None = None
    entry_invalidation: str | None = None


class RoundTripDetailPage(BaseModel):
    """Paginated round trips with cycle-number correlation."""

    round_trips: list[RoundTripDetail]
    total: int
    offset: int = 0
    has_more: bool = False
    total_pnl: Dec


class DreamLearning(BaseModel):
    """One finding."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    insight: str = Field(
        description="Self-contained finding for the agent to weigh: the pattern, the "
        "cases behind it, and what it cost or earned. What to change is the agent's call. "
        "2-4 sentences max.",
    )
    evidence: str = Field(
        description="Cycle numbers, prices, tool calls, or quotes that support "
        "this finding. Not shown to the agent — stored for audit only.",
    )
    recurrence_count: int | None = Field(
        default=None,
        description="When this finding continues a pattern flagged by prior "
        "reviews: the number of consecutive reviews that have flagged it, "
        "including this one. Omit for first-time findings.",
    )


class ReviewEntry(BaseModel):
    """Summary of a previous review session."""

    assessment: str
    learnings: list[DreamLearning]
    after_cycle: int | None = None
    started_at: str


class ReviewHistoryList(BaseModel):
    """Previous review sessions for the dreamer."""

    reviews: list[ReviewEntry]
    total: int
    has_more: bool


class HistoryMatch(BaseModel):
    """One dated match from the session's past."""

    source: str  # note | note_history | cycle_report | running_memory | review
    date: str
    snippet: str
    note_key: str | None = None
    cycle_number: int | None = None
    match_count: int = 1  # >1 = near-duplicate versions collapsed into this match
    earliest_match: str | None = None  # start of the collapsed date range


class HistorySearchResults(BaseModel):
    """Result of searching the session's history."""

    matches: list[HistoryMatch]
    total_matches: int
    has_more: bool = False
    match_mode: Literal["all_terms", "any_term"] = "all_terms"


class CycleEventEntry(BaseModel):
    """A complete typed event from the cycle event stream."""

    seq: int
    event_type: str
    timestamp: str
    content: str
    total_chars: int
    tool_name: str | None = None
    tool_call_id: str | None = None


class CycleEventList(BaseModel):
    """Paginated list of typed event blocks."""

    events: list[CycleEventEntry]
    total: int
    has_more: bool


# Default page ceiling for take_within_budget callers — comfortably under the
# 50k spill threshold. Tools with a measured reason to differ keep a local
# constant carrying that rationale.
PAGE_BUDGET_CHARS = 35_000


def take_within_budget[T: BaseModel](items: Iterable[T], budget_chars: int) -> tuple[list[T], bool]:
    """Accumulate items until the serialized page would exceed *budget_chars*.

    Keeps tool responses under harness tool-result caps while always returning
    at least one item. Returns ``(page, truncated)``.
    """
    page: list[T] = []
    size = 0
    for item in items:
        size += len(item.model_dump_json())
        if page and size > budget_chars:
            return page, True
        page.append(item)
    return page, False
