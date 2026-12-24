"""Tracking domain models for cycles and orders."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import ClassVar, NamedTuple, TypedDict

from pydantic import BaseModel, Field

from printer.support.types import MarketType, TradingMode
from printer.support.utils import ZERO
from printer.trading.models import EXIT_GROUP_ENTRY_CLASSES, OrderSide, Position
from printer.trading.prediction import MarketResult

# ── SQLite row TypedDicts ────────────────────────────────────────────────────


class PositionRow(TypedDict):
    """Row from session_positions table."""

    session_id: str
    symbol: str
    qty: Decimal
    avg_entry_price: Decimal
    realized_pnl: Decimal
    # Left as stored: nothing reads it, and old rows carry naive timestamps.
    updated_at: str
    opened_at: datetime | None


def row_to_position(row: PositionRow) -> Position:
    """A ledger row as a Position, before live price enrichment."""
    qty, avg_entry = row["qty"], row["avg_entry_price"]
    return Position(
        symbol=row["symbol"],
        qty=qty,
        side=OrderSide.BUY if qty >= ZERO else OrderSide.SELL,
        avg_entry_price=avg_entry,
        cost_basis=abs(qty) * avg_entry,
        realized_pnl=row["realized_pnl"],
        opened_at=row["opened_at"],
    )


class WatcherRow(TypedDict):
    """Row from watchers table (without trigger fields)."""

    id: str
    session_id: str
    cycle_id: str
    prompt: str
    symbols: list[str]
    poll_seconds: int
    status: str
    created_at: str
    baseline: str


class WatcherRowFull(WatcherRow):
    """WatcherRow with trigger/expiry fields."""

    triggered_at: str | None
    trigger_details: str | None
    expired_at: str | None
    triggers_json: str
    optimizer_run_id: str | None


class WatcherCheckRow(TypedDict):
    """Row from watcher_checks table."""

    id: str
    watcher_id: str
    check_number: int
    triggered: bool
    summary: str
    duration_ms: int
    timestamp: str
    reason: str
    error: str | None
    status: str
    prompt: str


class WatcherCheckStats(TypedDict):
    """Aggregate check stats for a watcher."""

    check_count: int
    trigger_count: int
    error_count: int
    avg_duration_ms: int


@dataclass(frozen=True, kw_only=True, slots=True)
class WatchWindowCheck:
    """One LLM check of a sleep window, as stored."""

    id: str
    triggered: bool
    error: str | None
    ended_at: datetime | None


@dataclass(frozen=True, kw_only=True, slots=True)
class WatchWindow:
    """The stored record of one cycle's sleep, across every watcher armed for it."""

    first_armed_at: datetime | None
    checks: list[WatchWindowCheck]  # oldest first


class ToolUsageStats(TypedDict):
    """Aggregate tool-call stats for one tool.

    ``error_count`` excludes designed refusals and benign errors.
    ``refused_count`` reports refusals (refusal thrash is a pathology worth
    surfacing); benign errors get no count — they're normal behavior, already
    inside ``call_count``.
    """

    tool_name: str
    call_count: int
    error_count: int
    refused_count: int
    avg_duration_ms: int
    last_used: str


class SubagentUsageStats(TypedDict):
    """Aggregate tool-call stats for one (subagent, role) pair."""

    subagent_name: str
    role: str
    call_count: int
    cycles_active: int
    error_count: int
    last_used: str


class SubagentStrategyBreakdown(TypedDict):
    """Per-strategy activity for one (subagent, role) pair."""

    subagent_name: str
    role: str
    strategy_name: str
    cycles_active: int


class CycleHistoryEntry(TypedDict):
    """Row from get_cycle_history() — cycle metadata with orders."""

    cycle_number: int
    started_at: str
    ended_at: str | None
    status: str
    summary: str
    next_cycle_plan: str
    orders: list[OrderLog]


class PendingMemoryCycle(TypedDict):
    """A report-producing cycle not yet folded into running memory."""

    cycle_id: str
    cycle_number: int
    summary: str
    next_cycle_plan: str


class OmittedCycleEntry(TypedDict):
    """A cycle that started but produced no report — numbered, not returned."""

    cycle_number: int
    status: str


class OpsRunRow(TypedDict):
    """Row from ops_runs table."""

    id: str
    status: str
    started_at: str
    ended_at: str | None
    duration_ms: int | None
    assessment: str | None
    error: str | None
    prompt: str | None
    created_at: str


class OutcomeCounts(NamedTuple):
    """Items on record and how many still wait for an operator outcome."""

    total: int
    open: int


class OperatorOutcome(StrEnum):
    """Operator verdict on an ops finding or an agent's feedback. Absent (NULL) means open."""

    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class OpsFindingRow(TypedDict):
    """Row from ops_findings table."""

    id: str
    ops_run_id: str
    severity: str
    category: str
    session_id: str | None
    strategy_name: str | None
    finding: str
    recommendation: str | None
    evidence: str | None
    created_at: str
    outcome: str | None
    outcome_note: str | None
    outcome_at: str | None


class DreamRow(TypedDict):
    """Row from dreams table."""

    id: str
    session_id: str
    cycle_id: str
    status: str
    started_at: str
    ended_at: str | None
    duration_ms: int | None
    assessment: str | None
    learnings_json: str | None  # JSON array
    error: str | None
    delivered_at: str | None
    delivered_cycle_id: str | None
    prompt: str
    reason: str
    budget_refusals: int | None
    budget_exhausted: bool | None


class EventBlock(TypedDict):
    """Row from cycle_events — one atomic event per row."""

    seq: int
    event_type: str
    timestamp: str
    content: str
    tool_name: str | None
    tool_call_id: str | None
    parent_tool_use_id: str | None


class EventChunk(NamedTuple):
    """Single event chunk for live streaming (from get_live_output_incremental)."""

    event_type: str
    content: str
    tool_name: str
    timestamp: str
    tool_call_id: str
    parent_tool_use_id: str


class RunningMemoryEntry(TypedDict):
    """Row from running_memory_history table."""

    id: str
    session_id: str
    cycle_id: str
    cycle_number: int
    content: str
    duration_ms: int
    created_at: str
    prompt: str


class DreamScreenRow(TypedDict):
    """Row from dream_screens table."""

    id: str
    session_id: str
    cycle_id: str
    approved: int  # SQLite boolean: 0 or 1
    reason: str
    duration_ms: int
    created_at: str
    prompt: str


class RunModel(NamedTuple):
    """The harness, model and reasoning effort an LLM run was started with."""

    harness: str
    model: str
    effort: str | None


class AgentRunRow(TypedDict):
    """Row from agent_runs — unified header for all agent runs."""

    id: str
    agent_type: str  # AgentRole value — see printer.support.types.AgentRole for the full set
    session_id: str | None
    cycle_id: str | None
    started_at: str | None
    ended_at: str | None
    duration_ms: int | None
    status: str
    prompt: str | None
    result_json: str | None
    created_at: str
    input_tokens: int | None
    output_tokens: int | None
    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None
    peak_context_tokens: int | None
    cost_usd: str | None  # Decimal-as-string
    exposed_tools: str | None  # JSON array of tool names visible to this run
    parent_run_id: str | None  # FK to another agent_runs.id (e.g. watcher_check → advisor)
    error: str | None  # failure cause for roles without a domain table
    # Final tool-budget ledger of the run tree (NULL = no budget enforced,
    # or the row predates the columns). Recorded only on the owning run.
    budget_calls: int | None
    budget_chars: int | None
    budget_call_limit: int | None
    budget_char_limit: int | None
    budget_delegate_call_limit: int | None
    budget_delegate_char_limit: int | None
    budget_refusals: int | None
    budget_exhausted: bool | None
    build_sha: str | None  # deployed build that ran it; NULL before m0087 and in dev
    # What the run was started with; NULL before m0090 and for runs no single
    # harness drives (hooks).
    harness: str | None
    model: str | None
    effort: str | None
    # cost_usd is billed API-key spend, not a list-price estimate.
    billed: bool


class HistorySource(StrEnum):
    """Document kinds in the history_search index."""

    NOTE = "note"
    NOTE_HISTORY = "note_history"
    CYCLE_REPORT = "cycle_report"
    RUNNING_MEMORY = "running_memory"
    REVIEW = "review"


class NoteHistoryEntry(TypedDict):
    """Row from notes_history — an archived note version."""

    id: str
    session_id: str
    key: str
    content: str
    updated_at: str
    superseded_at: str
    reason: str  # 'overwrite' | 'delete'


class HistorySearchHit(TypedDict):
    """One match from search_history() — a dated snippet with provenance."""

    source: str  # HistorySource value
    ref: str  # note key, cycle id, or run id depending on source
    snippet: str
    created_at: str
    match_count: int  # >1 = near-duplicate versions collapsed into this hit
    earliest_match: str | None  # start of the collapsed date range
    cycle_number: int | None


class HistorySearch(TypedDict):
    """Result of search_history() — collapsed hits plus raw per-source counts."""

    hits: list[HistorySearchHit]
    total_by_source: dict[str, int]


class AgentRunStatus(StrEnum):
    """Lifecycle status of an ``agent_runs`` row, for every agent_type.

    ``agent_runs.status`` (``status`` on the ``*_full`` views) holds one of
    these or a role's own outcome vocabulary: :class:`CycleStatus` for main
    cycles, :class:`WatcherCheckStatus` for watcher checks and
    :class:`DreamScreenStatus` for dream screens. :data:`RunStatus` is the union.
    """

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventType(StrEnum):
    """Types of structured events in the cycle_events table."""

    THINKING = "thinking"
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"
    SUMMARY = "summary"
    ERROR = "error"
    COMPACTION = "compaction"
    NOTICE = "notice"


# ── Cycle event payloads (sink API) ──────────────────────────────────────────
# One frozen dataclass per EventType. Harnesses build these and hand them to
# EventSink.emit; the sink persists event_type + content plus any metadata
# the variant carries.


@dataclass(frozen=True, kw_only=True, slots=True)
class ThinkingEvent:
    event_type: ClassVar[EventType] = EventType.THINKING
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TextEvent:
    event_type: ClassVar[EventType] = EventType.TEXT
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolCallEvent:
    event_type: ClassVar[EventType] = EventType.TOOL_CALL
    tool_name: str
    tool_call_id: str
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolResultEvent:
    event_type: ClassVar[EventType] = EventType.TOOL_RESULT
    tool_name: str
    tool_call_id: str
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolErrorEvent:
    event_type: ClassVar[EventType] = EventType.TOOL_ERROR
    tool_name: str
    tool_call_id: str
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class SummaryEvent:
    event_type: ClassVar[EventType] = EventType.SUMMARY
    content: str


@dataclass(frozen=True, kw_only=True, slots=True)
class ErrorEvent:
    event_type: ClassVar[EventType] = EventType.ERROR
    content: str
    parent_tool_use_id: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class CompactionEvent:
    event_type: ClassVar[EventType] = EventType.COMPACTION
    content: str


# Run notice injected into the conversation by a native carrier (see
# printer.mcp.notices) — persisted so the dashboard and review agents see
# what the agent was told and when.
@dataclass(frozen=True, kw_only=True, slots=True)
class NoticeEvent:
    event_type: ClassVar[EventType] = EventType.NOTICE
    content: str
    parent_tool_use_id: str | None = None


CycleEvent = (
    ThinkingEvent
    | TextEvent
    | ToolCallEvent
    | ToolResultEvent
    | ToolErrorEvent
    | SummaryEvent
    | ErrorEvent
    | CompactionEvent
    | NoticeEvent
)


def split_metadata(
    event: CycleEvent,
) -> tuple[str | None, str | None, str | None]:
    """Extract ``(tool_name, tool_call_id, parent_tool_use_id)`` for persistence."""
    match event:
        case ToolCallEvent() | ToolResultEvent() | ToolErrorEvent():
            return event.tool_name, event.tool_call_id, event.parent_tool_use_id
        case TextEvent() | ThinkingEvent() | ErrorEvent() | NoticeEvent():
            return None, None, event.parent_tool_use_id
        case SummaryEvent() | CompactionEvent():
            return None, None, None
        case _:
            raise ValueError(f"unknown event: {event!r}")


class WatcherStatus(StrEnum):
    ACTIVE = "active"
    TRIGGERED = "triggered"
    EXPIRED = "expired"


class WatcherCheckStatus(StrEnum):
    """Outcome of one watcher check, written over its ``agent_runs.status``.

    Distinct from :class:`AgentRunStatus` so the dashboard can render outcome
    chips for a check whose run completed.
    """

    OK = "ok"
    TRIGGERED = "triggered"
    ERROR = "error"


class DreamScreenStatus(StrEnum):
    """Outcome of a dream screen, written over its ``agent_runs.status``."""

    APPROVED = "approved"
    SKIPPED = "skipped"


class CycleStatus(StrEnum):
    """Status of a main cycle, held on its ``agent_runs.status``."""

    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    """Agent submitted its report, then the harness died before exiting cleanly
    (timeout/stall). The work landed; only the teardown failed."""
    FAILED = "failed"
    RATE_LIMITED = "rate_limited"


type RunStatus = AgentRunStatus | CycleStatus | WatcherCheckStatus | DreamScreenStatus


# Terminal-cycle markers written into ``cycles.error``. Both land as FAILED, so
# a reader deciding whether a cycle was the session's own fault needs these to
# tell a deliberate stop or a hard process death from a genuine failure.
CANCELLED_CYCLE_ERROR = "Cycle cancelled"
INTERRUPTED_CYCLE_ERROR = "Interrupted by system restart"

NOT_OUR_FAULT_CYCLE_ERRORS: frozenset[str] = frozenset(
    {CANCELLED_CYCLE_ERROR, INTERRUPTED_CYCLE_ERROR}
)
"""Both markers — what readers exclude when deciding whether a FAILED cycle
counts against the session (failure streaks, auto-stop)."""

FINISHED_CYCLE_STATUSES: frozenset[str] = frozenset(
    {CycleStatus.COMPLETED, CycleStatus.DEGRADED, CycleStatus.FAILED}
)
"""Statuses that count as a finished agent turn — RATE_LIMITED aborts (infra
throttling) are excluded from history listings and the finished-turn count, and
outcome breakdowns count them separately. A cancelled cycle lands as FAILED, so
it counts; ``NOT_OUR_FAULT_CYCLE_ERRORS`` tells it apart."""

REPORTING_CYCLE_STATUSES: frozenset[str] = frozenset({CycleStatus.COMPLETED, CycleStatus.DEGRADED})
"""The subset of finished cycles that produced a report. FAILED attempts
finished without one — infrastructure outcomes, not agent behavior."""

OUTCOME_CYCLE_STATUSES: frozenset[str] = FINISHED_CYCLE_STATUSES | {CycleStatus.RATE_LIMITED}
"""Attempts with a knowable outcome — the statuses ``CycleBreakdown`` counts."""


@dataclass(frozen=True, kw_only=True, slots=True)
class CycleBreakdown:
    """Cycle attempts in a window, split by outcome. In-flight cycles are not
    counted."""

    reported: int = 0
    failed: int = 0
    rate_limited: int = 0

    @property
    def attempts(self) -> int:
        """Every counted attempt, the space cycle numbers advance in."""
        return self.reported + self.failed + self.rate_limited

    @classmethod
    def from_counts(cls, counts: Mapping[str, int]) -> CycleBreakdown:
        """Fold ``{status: count}`` rows from a GROUP BY status query."""
        return cls(
            reported=sum(counts.get(s, 0) for s in REPORTING_CYCLE_STATUSES),
            failed=counts.get(CycleStatus.FAILED, 0),
            rate_limited=counts.get(CycleStatus.RATE_LIMITED, 0),
        )


class SessionStatus(StrEnum):
    RUNNING = "running"
    SLEEPING = "sleeping"
    STOPPING = "stopping"
    STOPPED = "stopped"


LIVE_SESSION_STATUSES = frozenset(
    {SessionStatus.RUNNING, SessionStatus.SLEEPING, SessionStatus.STOPPING}
)


class LifecycleEvent(StrEnum):
    """The two session transitions that overwrite their own record."""

    STOPPED = "stopped"
    RESUMED = "resumed"


class StopReason(StrEnum):
    """Why a session stopped. The restart reasons dominate by volume."""

    GRACEFUL = "graceful"
    SHUTDOWN = "shutdown"
    FORCE_STOP = "force_stop"
    MAX_CYCLES = "max_cycles"
    AUTO_STOP_FAILURES = "auto_stop_failures"
    AUTO_STOP_RATE_LIMITS = "auto_stop_rate_limits"
    CRASH = "crash"
    REAPED_ON_BOOT = "reaped_on_boot"
    ORPHANED = "orphaned"


class ResumeReason(StrEnum):
    """Why a session resumed."""

    OPERATOR = "operator"
    AUTO_RESUME_BOOT = "auto_resume_boot"


#: Written by an ordinary restart — filtered out of pause views, where they
#: would outnumber real operator pauses by roughly an order of magnitude.
DEPLOY_CHURN_REASONS: frozenset[str] = frozenset(
    {
        StopReason.SHUTDOWN.value,
        StopReason.REAPED_ON_BOOT.value,
        ResumeReason.AUTO_RESUME_BOOT.value,
    }
)


class LifecycleDetails(BaseModel):
    """Per-transition facts that outlive the columns that carried them.

    Fields are optional because each applies to one kind of transition, and
    rows written before a field existed simply lack it.  Serialized to the
    ``details`` JSON column with nulls dropped.
    """

    #: Stops only: was a restart intended? Separates a deploy from a crash or
    #: a deliberate stop. The ``sessions`` flag it comes from is cleared on boot.
    restart_requested: bool | None = None
    #: Resumes only: how long the session sat stopped. ``reopen_session`` is the
    #: sole measurer — it reads ``ended_at`` in the same breath as erasing it.
    pause_seconds: int | None = None

    def to_json(self) -> str | None:
        """Serialize for storage, or None when nothing was recorded."""
        dumped = self.model_dump_json(exclude_none=True)
        return dumped if dumped != "{}" else None


class SessionLifecycleEvent(BaseModel):
    """One append-only session stop/resume record."""

    id: str
    session_id: str
    event: LifecycleEvent
    reason: str
    cycle_count: int = 0
    details: LifecycleDetails = Field(default_factory=LifecycleDetails)
    created_at: datetime


class Session(BaseModel):
    """A continuous trading session (one printer start invocation)."""

    id: str
    strategy_name: str
    harness: str
    model: str
    market: str = "stocks"  # comma-separated for multi-market
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    status: SessionStatus = SessionStatus.RUNNING
    cycle_count: int = 0
    next_wake_at: datetime | None = None
    # When the current rate-limit streak began; None while not rate-limited.
    rate_limited_since: datetime | None = None
    # When the current failure streak began; None while not failing.
    failing_since: datetime | None = None
    # The streak's latest failure, one bounded line; kept through an automatic stop.
    failing_reason: str | None = None

    @property
    def market_types(self) -> frozenset[MarketType]:
        """All enabled market types for this session."""
        return frozenset(MarketType(m.strip()) for m in self.market.split(","))


# The config_snapshot key recording the trading mode the cycle ran in.
TRADING_MODE_SNAPSHOT_KEY = "trading_mode"


class TradingModeMismatchError(Exception):
    """The database's state belongs to another trading mode than the one starting."""

    def __init__(self, *, recorded: TradingMode, requested: TradingMode) -> None:
        super().__init__(f"the database belongs to {recorded} trading, not {requested}")
        self.recorded = recorded
        self.requested = requested


class DemoDatabaseError(Exception):
    """The database holds the demo's synthetic sessions, which no trading mode can claim."""


class Cycle(BaseModel):
    """A single agent cycle within a session."""

    id: str
    session_id: str = ""
    harness: str
    model: str
    agent_role: str
    strategy_name: str = ""
    config_snapshot: dict[str, object] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    status: CycleStatus = CycleStatus.RUNNING
    prompt: str = ""
    next_wake_at: datetime | None = None
    structured_output: str | None = None
    error: str = ""
    wake_reason: str = ""


class OrderLog(BaseModel):
    """Record of a single order from the orders table.

    Prices are per position unit (x100 for options); render with share_price().
    """

    order_id: str
    client_order_id: str = ""
    session_id: str = ""
    strategy_name: str = ""
    cycle_id: str = ""
    symbol: str
    side: OrderSide
    qty: Decimal
    filled_qty: Decimal = ZERO
    filled_avg_price: Decimal | None = None
    status: str = "submitted"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime | None = None
    # Broker fees (prediction-broker taker + maker, equity regulatory fees).
    total_fees: Decimal = ZERO
    order_type: str = "market"
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    trail_percent: Decimal | None = None
    # None on rows recorded before these were tracked (m0075) — rendered as
    # unknown, never guessed.
    time_in_force: str | None = None
    expires_at: datetime | None = None
    extended_hours: bool | None = None
    parent_order_id: str | None = None
    order_class: str = "simple"
    replacement_fill_checked: int = 1
    spread_group_id: str | None = None
    thesis: str | None = None
    invalidation: str | None = None
    # When Printer recorded the last fill; None when unfilled or filled before
    # the fill journal existed.
    filled_at: datetime | None = None
    # When the order first reached a terminal status; None while working.
    terminal_at: datetime | None = None
    # The order this one replaced (re-priced); None for a new placement.
    replaces_order_id: str | None = None
    # The price the risk check valued the order at; a working buy reserves at it
    # (see reserve_price). A spread's first buy leg holds the spread's max loss
    # per contract of it (spread_leg_risk_prices).
    risk_price: Decimal | None = None

    @property
    def unfilled_qty(self) -> Decimal:
        """Qty still working — never negative."""
        return max(self.qty - self.filled_qty, ZERO)

    @property
    def is_exit_group_entry(self) -> bool:
        """The entry of a bracket/OTO group — canceling it cancels its exit legs,
        even after it filled."""
        return self.order_class in EXIT_GROUP_ENTRY_CLASSES


class PortfolioSnapshot(BaseModel):
    """Point-in-time portfolio state."""

    id: str
    cycle_id: str | None = None
    session_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    equity: Decimal
    buying_power: Decimal
    cash: Decimal
    total_pnl: Decimal
    capital_allocation: Decimal | None = None
    benchmark_symbol: str | None = None
    benchmark_price: Decimal | None = None


class LastReport(NamedTuple):
    """A session's newest report: its cycle, the report JSON and the cycle's end."""

    cycle_id: str
    structured_output: str
    ended_at: datetime | None


class UnfinishedRows(NamedTuple):
    """A session's cycles after its last report: how many, when the first started,
    how many the agent made a tool call in, and when the latest of those started."""

    attempts: int
    first_started_at: datetime | None
    acted: int
    latest_acted_at: datetime | None


class AggregateEquity(NamedTuple):
    """Account-wide sums over the latest snapshot of every non-deleted session."""

    total_pnl: Decimal
    # Capital of sessions still carrying risk (see get_aggregate_equity); the
    # account breaker's base.
    live_capital: Decimal

    @property
    def equity(self) -> Decimal:
        """Capital still at work plus the lifetime P&L of every session.

        A retired session keeps its P&L here but no longer its allocation.
        """
        return self.live_capital + self.total_pnl


class ToolCallRecord(BaseModel):
    """Record of an MCP tool call within a cycle."""

    id: str
    cycle_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tool_name: str
    args_json: str = "{}"
    duration_ms: int = 0
    error: str | None = None
    result_text: str | None = None
    role: str = "agent"
    run_id: str = ""
    subagent_name: str = ""
    # Designed budget/deadline refusal — audited but not a failure.
    refused: bool = False
    # Designed domain outcome delivered as an error (BenignToolError) —
    # audited but not a failure.
    benign: bool = False
    # Made by a workspace script under the bearer, not the agent's own turn.
    from_script: bool = False

    @property
    def is_failure(self) -> bool:
        """Python twin of the SQL ``_REAL_ERROR_PREDICATE`` — a genuine error,
        excluding designed refusals and benign domain outcomes."""
        return self.error is not None and not self.refused and not self.benign


# Scripted-strategy state notes — machine JSON rewritten every cycle; excluded
# from note archiving and the history_search index.
SCRIPT_STATE_KEY_PREFIX = "__script:"


class AgentNote(BaseModel):
    """A note stored by the agent within a session."""

    session_id: str
    key: str
    content: str
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class NotesBudgetError(Exception):
    """A save was refused because it would grow the session's notes past
    ``budget`` chars. ``sizes`` is every note's content size as the store
    would look with the refused write applied, largest first."""

    def __init__(self, *, total: int, budget: int, sizes: list[tuple[str, int]]) -> None:
        super().__init__(f"notes would total {total:,} of {budget:,} chars")
        self.total = total
        self.budget = budget
        self.sizes = sizes


class FillEvent(BaseModel):
    """A single fill event — logged when VirtualBook processes a new fill delta.

    Prices are per position unit (x100 for options); render with share_price().
    """

    id: str
    session_id: str
    order_id: str
    symbol: str
    side: OrderSide
    fill_qty: Decimal  # incremental delta for this fill
    fill_price: Decimal  # incremental fill price
    total_filled_qty: Decimal  # cumulative filled qty after this fill
    total_qty: Decimal  # original order qty
    order_type: str = "market"
    limit_price: Decimal | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # The fill's fees: USD taken from realized P&L, and the base-asset fee
    # charged. None on fills recorded before these were journaled — their
    # fees live only in the order's total_fees.
    fee: Decimal | None = None
    fee_in_base: Decimal | None = None

    @property
    def fees_journaled(self) -> bool:
        return self.fee is not None and self.fee_in_base is not None


class SettlementSource(StrEnum):
    """Who recorded a settlement that wasn't automatic (a market resolving, an
    option expiring)."""

    OPERATOR = "operator"  # ctl record-close: a position closed outside Printer


class SettlementRecord(BaseModel):
    """A recorded settlement: a prediction market resolved, an option expired, or
    (``source`` set) a close made outside Printer that an operator recorded."""

    id: str
    session_id: str
    symbol: str
    qty: Decimal
    avg_entry_price: Decimal
    settlement_price: Decimal
    pnl: Decimal
    market_result: MarketResult | None = None
    settled_at: datetime
    source: SettlementSource | None = None
    note: str | None = None


class MessageSource(StrEnum):
    """Who authored a message to the agent — the prompt renders the two under
    different headers so system text is never attributed to the human."""

    OPERATOR = "operator"
    SYSTEM = "system"


class OperatorMessage(BaseModel):
    """A message delivered to the agent within a session."""

    id: str
    session_id: str
    message: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    acknowledged_cycle_id: str | None = None
    source: MessageSource = MessageSource.OPERATOR


class OrderFee(NamedTuple):
    """One order's recorded fees, for the ledger replay."""

    order_id: str
    symbol: str
    fees: Decimal
    # When the order last filled; None for orders filled before the fill journal.
    filled_at: datetime | None
    # Fees the order opened with: a replacement's for the fills it carried over,
    # which the order it replaced booked.
    opening_fees: Decimal = ZERO


class FeeCorrection(BaseModel):
    """A journaled true-up of an order's fees to the broker-reported actual.

    Realized P&L moved by ``fees_before - fees_after`` at ``corrected_at``.
    """

    id: str
    session_id: str
    order_id: str
    symbol: str
    fees_before: Decimal
    fees_after: Decimal
    corrected_at: datetime


class IncomeCredit(BaseModel):
    """A journaled share of one broker income payment, credited to a session.

    Realized P&L moved by ``amount`` at ``credited_at``; ``qty`` is the signed
    share count the session held at the payment's record-date cutoff.
    """

    id: str
    activity_id: str
    session_id: str
    symbol: str
    qty: Decimal
    amount: Decimal
    credited_at: datetime


class AdjustmentKind(StrEnum):
    FORWARD_SPLIT = "forward_split"
    REVERSE_SPLIT = "reverse_split"
    OPERATOR_RESCALE = "operator_rescale"


class AdjustmentSource(StrEnum):
    ALPACA_ANNOUNCEMENT = "alpaca_announcement"
    OPERATOR = "operator"


class PositionAdjustment(BaseModel):
    """A journaled out-of-band position mutation (corporate action or operator).

    qty scales by new_rate/old_rate and avg entry by old_rate/new_rate — the
    rate pair is stored unreduced so replay reruns the exact same Decimal ops.
    """

    id: str
    session_id: str
    symbol: str
    kind: AdjustmentKind
    old_rate: Decimal
    new_rate: Decimal
    qty_before: Decimal
    qty_after: Decimal
    avg_entry_before: Decimal
    avg_entry_after: Decimal
    source: AdjustmentSource
    corporate_action_id: str
    note: str | None = None
    adjusted_at: datetime


#: Feedback categories that wait for an operator outcome; observations are informational.
FEEDBACK_QUEUE_CATEGORIES = ("issue", "missing_capability", "suggestion")


class AgentFeedback(BaseModel):
    """Feedback submitted by an agent via send_feedback(), with the operator's outcome."""

    id: str
    session_id: str
    cycle_id: str | None
    strategy_name: str
    category: str
    message: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    outcome: OperatorOutcome | None = None
    outcome_note: str | None = None
    outcome_at: datetime | None = None

    @property
    def is_open(self) -> bool:
        """Waiting in the queue: a queued category with no outcome yet."""
        return self.outcome is None and self.category in FEEDBACK_QUEUE_CATEGORIES
