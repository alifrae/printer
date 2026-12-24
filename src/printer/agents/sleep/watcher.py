"""Watcher — conditional early wake during agent sleep.

When an agent finishes a cycle it can attach a WatcherSpec describing market
conditions to monitor.  During sleep the sleep phase polls those conditions
via a lightweight agent with read-only tools and wakes the main agent early
if any condition is met. A spec can also name a watch script in the session
workspace, run on a timer with the cycle-start hook's read-only tools, whose
``WAKE:`` line wakes the agent.

Public API (used by the sleep phase / prompts / models):
    sleep_with_watcher()    — sleep under the agent's watcher
    sleep_without_watcher()  — plain sleep, when the agent asked for no watcher
"""

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import TypedDict, Unpack

from pydantic import BaseModel, Field
from structlog.stdlib import BoundLogger

from printer.agents.role_run import RoleRunSpec, RoleTools, run_role_agent
from printer.agents.sleep.feed_pollers import FEED_BASELINES, FEED_POLLERS
from printer.agents.sleep.numeric_triggers import (
    AlpacaNewsFeedTrigger,
    FeedPollTrigger,
    OptimizedWatcher,
    OrderFillTrigger,
    OrderTerminalTrigger,
    PriceTrigger,
)
from printer.agents.sleep.optimizer import optimize_watcher
from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate
from printer.agents.sleep.trigger_eval import (
    TierOneClients,
    TriggerOutcome,
    describe_as_evaluated,
    evaluate_order_fills,
    evaluate_order_terminal,
    evaluate_triggers,
    price_trigger_interval,
    prune_implausible_price_triggers,
    prune_unavailable_feed_triggers,
    tier_one_clients,
)
from printer.agents.sleep.watcher_spec import (
    FAST_PATH_CHECK_SECONDS,
    WATCH_SCRIPT_CALL_LIMIT,
    AdvisorConsult,
    ScriptSkip,
    VetoedFire,
    WatcherCheckResult,
    WatcherSleepSummary,
    WatcherSpec,
    WatcherTriggerContext,
    WatchScriptSummary,
)
from printer.config import Settings
from printer.core.cycle_hook import RunRecord, ScriptRun, run_workspace_script
from printer.core.services import SessionServices
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentHarness
from printer.mcp.run_context import (
    AgentRunContext,
    RunContextRegistry,
    ToolBudget,
    build_hook_context,
)
from printer.mcp.tools.meta.advisor import (
    AdvisorOverride,
    PriorVerdict,
    consult_advisor,
    verify_proposed_fire,
)
from printer.prompts.template import render
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.backoff import exponential_backoff
from printer.support.paths import SCRIPT_FAILURE_PREFIX, ensure_session_workspace
from printer.support.text import truncate
from printer.support.types import AgentHarnessType, AgentRole, FeedSource
from printer.support.utils import (
    DATETIME_FORMAT_FULL,
    cancel_and_gather,
    error_text,
    format_duration,
    generate_id,
    pluralize,
)
from printer.tracking.models import AgentRunStatus, ToolCallRecord, WatcherCheckStatus
from printer.tracking.store import TrackingStore
from printer.trading.models import Quote

# ── Constants ────────────────────────────────────────────────────────────────

# Maximum time for a single watcher check (multi-turn agent with tools).
# Prevents a hung agent from blocking past the sleep deadline.
_CHECK_TIMEOUT = 300.0

# Failed-check retry pacing: base one check-duration, doubling, capped at
# this many accelerated retries before returning to full cadence. Capacity
# failures never shorten — the sign-in's cooldown is the recovery path,
# and faster polling only deepens it.
_FAILURE_RETRY_BASE = _CHECK_TIMEOUT
_MAX_ACCEL_RETRIES = 3


def _next_check_interval(
    poll_seconds: int, consecutive_failures: int, *, capacity_failure: bool
) -> float:
    """Seconds until the next LLM check: the agent's poll_seconds, shortened to
    300/600/1200s for the first three consecutive non-capacity failures, then
    back to full cadence. Capacity caps never shorten, and the retry can only
    tighten the cadence — a short base interval stays as-is.
    """
    if capacity_failure or not 0 < consecutive_failures <= _MAX_ACCEL_RETRIES:
        return float(poll_seconds)
    return exponential_backoff(
        consecutive_failures, base_seconds=_FAILURE_RETRY_BASE, max_seconds=float(poll_seconds)
    )


# Don't start a check if less than this many seconds remain — avoids
# starting work we know can't complete before the deadline. The sleep itself
# still runs to the deadline.
_MIN_REMAINING_FOR_CHECK = 30.0

# The longest single wait in a sleep, watched or not, so the session wakes
# within this many seconds of a VM resume.
_WALL_CLOCK_POLL = 60.0

# Tier-1 price fires are time-sensitive — the advisor gets a tighter budget than
# the default (a fresh quote pull + verdict fits comfortably; a slow advisor must
# not sit on a fast wake).
_TIER1_ADVISOR_TIMEOUT = 120.0

_VERIFY_TIER1_QUESTION = (
    "A numeric price trigger crossed its level on a fresh broker quote. The "
    "crossing itself is clean, fresh evidence — verify it is also actionable, "
    "and reject only on a concrete defect: the quote behind it is stale, "
    "one-sided, or an illiquidity artifact (always weigh the spread and quoted "
    "size against the symbol's regular-hours norm — a spread many times normal "
    "on minimal size is quote noise, not a price move), the symbol's session "
    "leaves the move untradeable for hours with the crossing already resolved, "
    "or the watcher's stated condition is a compound this single leg doesn't "
    "satisfy. A clean crossing that matches what the agent asked for should fire."
)

# Prior vetoes kept per price trigger and shown to the advisor on re-consult. A
# properly binding cooldown yields ~2/hour/trigger, so this only trims long sleeps.
_TIER1_VETO_HISTORY_SHOWN = 8

# A watch script's stdout line that asks for a wake.
_WAKE_PREFIX = "WAKE:"
# Bounds on what a watch-script run hands on: its wake line and stderr's last
# line, the wake's output snapshot, and the output a quiet window's summary keeps.
_SCRIPT_LINE_CHARS = 300
_SCRIPT_WAKE_OUTPUT_CHARS = 4_000
_SCRIPT_LAST_OUTPUT_CHARS = 2_000


def _quote_book(quote: Quote) -> str:
    return f"bid {quote.bid_price} x {quote.bid_size} / ask {quote.ask_price} x {quote.ask_size}"


_WATCHER_SYSTEM_PROMPT = render("watcher_system.jinja", advisor_tool=consult_advisor.__name__)


# ── Private helpers ──────────────────────────────────────────────────────────


def _build_watcher_user_prompt(
    watcher: WatcherSpec,
    *,
    check_number: int,
    watching_seconds: int,
    previous_summary: str,
    previous_summary_timestamp: datetime | None,
) -> str:
    """Build the user prompt for a single watcher check."""
    baseline = (
        f"\n\n## Baseline (what the agent already knew)\n{watcher.baseline}"
        if watcher.baseline
        else ""
    )
    if previous_summary:
        if previous_summary_timestamp is not None:
            ts = previous_summary_timestamp.strftime(DATETIME_FORMAT_FULL)
            previous = f"\n\n## Previous Check (recorded {ts})\n{previous_summary[:1000]}"
        else:
            previous = f"\n\n## Previous Check\n{previous_summary[:1000]}"
    else:
        previous = ""
    now = datetime.now(UTC).strftime(DATETIME_FORMAT_FULL)
    watch_duration = format_duration(watching_seconds)
    timing = f"Current time: {now} | Check #{check_number}, watching for {watch_duration}"
    symbols_line = f"\nSymbols to monitor: {', '.join(watcher.symbols)}" if watcher.symbols else ""
    return f"{timing}\n\n## Conditions to Check\n{watcher.prompt}{symbols_line}{baseline}{previous}"


# Lenient read models for audited consults: stored rows outlive edits to the
# tool's arguments and AdvisorVerdict, so unknown keys are ignored.
class _AuditedConsultArgs(BaseModel):
    question: str = Field(min_length=1)


class _AuditedVerdict(BaseModel):
    reason: str = Field(min_length=1)


def _advisor_consult(call: ToolCallRecord) -> AdvisorConsult | None:
    """The audited consult, or None for a row that doesn't parse (an older
    shape, or a result cut by the audit's length cap)."""
    try:
        question = _AuditedConsultArgs.model_validate_json(call.args_json).question
        advice = _AuditedVerdict.model_validate_json(call.result_text or "").reason
    except ValueError:
        return None
    return AdvisorConsult(question=question, advice=advice, at=call.timestamp)


def _script_skip(script: str, settings: Settings) -> ScriptSkip | None:
    """Why the watch script *script* can't run here, or None when it can. The
    name must stay inside the workspace: relative, with no ``..``."""
    if not settings.unrestricted:
        return "no_scripts"
    path = PurePosixPath(script)
    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        return "outside_workspace"
    return None


def _wake_line(run: ScriptRun) -> str | None:
    """The run's first stdout line starting ``WAKE:``, clipped; None when it
    printed none or failed."""
    if run.failed:
        return None
    line = next((ln for ln in run.stdout.splitlines() if ln.startswith(_WAKE_PREFIX)), None)
    return None if line is None else truncate(line, _SCRIPT_LINE_CHARS)


def _watch_run_record(run: ScriptRun) -> RunRecord:
    """A watch run's row: whether it asked for a wake, and a failure's error with
    any output cap it passed and stderr's last line (a traceback's exception)
    added."""
    result_json = run.result_json(wake=_wake_line(run) is not None)
    if run.error is None:
        return result_json, None
    lines = [*run.error.splitlines(), *run.overflows]
    last = truncate(run.stderr.splitlines()[-1], _SCRIPT_LINE_CHARS) if run.stderr else ""
    return result_json, "\n".join([*lines, last] if last and last not in lines else lines)


def _last_lines(text: str, limit: int) -> str:
    """The whole lines that end *text*, as many as fit in *limit* chars; a last
    line longer than that alone, clipped."""
    lines = text.splitlines()
    kept, size = 0, -1
    for line in reversed(lines):
        size += len(line) + 1
        if size > limit:
            break
        kept += 1
    if kept == 0 and lines:
        return truncate(lines[-1], limit)
    return "\n".join(lines[len(lines) - kept :])


def _manual_wake_context() -> WatcherTriggerContext:
    """Build a trigger context for a manual wake request."""
    return WatcherTriggerContext(
        watcher_label="manual",
        trigger_reason="Manual wake requested",
        market_summary="",
        triggered_at=datetime.now(UTC),
    )


def _check_manual_wake(
    wake: asyncio.Event | None,
    log: BoundLogger,
) -> WatcherTriggerContext | None:
    """Check and clear manual wake event. Returns trigger context if set."""
    if wake is not None and wake.is_set():
        wake.clear()
        log.info("manual_wake")
        return _manual_wake_context()
    return None


def _wall_remaining(wall_deadline: datetime) -> float:
    """Seconds until *wall_deadline* using the real-time clock.

    Docker Desktop's Linux VM can be paused by macOS power management.
    During a pause ``time.monotonic()`` (and therefore ``loop.time()``)
    stops while the wall clock advances.  Using the wall clock for
    deadline checks keeps the watcher loop accurate across VM pauses.
    """
    return max(0.0, (wall_deadline - datetime.now(UTC)).total_seconds())


async def _wait_any_event(*events: asyncio.Event, timeout: float) -> None:
    """Wait until any event is set or *timeout* expires."""
    tasks = [asyncio.create_task(e.wait()) for e in events]
    try:
        await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
    finally:
        await cancel_and_gather(*tasks)


# Cadence used by non-price watchers (fill-only, feed-poll-only, or a mix).
_NON_PRICE_TIER1_INTERVAL = timedelta(seconds=FAST_PATH_CHECK_SECONDS)


async def sleep_without_watcher(
    sleep_seconds: float,
    *,
    stop_requested: asyncio.Event,
    wake: asyncio.Event | None,
    log: BoundLogger,
) -> WatcherTriggerContext | None:
    """Sleep until *sleep_seconds* pass, a stop is requested or a manual wake.

    Chunked against the wall clock rather than one long wait, so a VM
    suspend/resume shows up as elapsed time instead of overshooting the window.
    Returns a trigger only if the operator asked for an early wake.
    """
    wait_events = [stop_requested] + ([wake] if wake is not None else [])
    wall_deadline = datetime.now(UTC) + timedelta(seconds=sleep_seconds)
    while not stop_requested.is_set():
        remaining = _wall_remaining(wall_deadline)
        if remaining < 1:
            break
        await _wait_any_event(*wait_events, timeout=min(remaining, _WALL_CLOCK_POLL))
        trigger = _check_manual_wake(wake, log)
        if trigger is not None:
            return trigger
    return None


@dataclass(frozen=True)
class WatcherConfig:
    """The watcher one sleep window runs: the agent's spec, the run context its
    checks derive from, the agents they run on, the strategy its watch script
    runs for, and where the previous watcher left off."""

    spec: WatcherSpec
    run_context: AgentRunContext
    harness: AgentHarness
    advisor_harness: AgentHarness
    optimizer_harness: AgentHarness
    strategy: Strategy
    # The previous watcher's last check, seeding the first check's "Previous Check".
    initial_summary: str = ""
    initial_summary_timestamp: datetime | None = None
    # When the current LLM poll interval started (see ``sleep_with_watcher``).
    poll_anchor: datetime | None = None

    @property
    def session_id(self) -> str:
        """The session whose sleep this watcher watches: its run context's."""
        return self.run_context.session_id

    @property
    def cycle_id(self) -> str:
        """The cycle whose sleep this watcher watches: its run context's."""
        cycle_id = self.run_context.cycle_id
        if cycle_id is None:
            raise ValueError("A watcher's run context must name the cycle it watches")
        return cycle_id


class _FireCheckOptions(TypedDict, total=False):
    """verify_proposed_fire's per-path options; a path passes only those it sets."""

    prior_vetoes: Sequence[PriorVerdict]
    question: str
    timeout: float
    fail_open: bool


@dataclass
class _WatcherSession:
    """One watcher's sleep window: what its check paths share, and what they
    accumulate across checks — summary continuity, failure streaks, and
    advisor vetoes.

    It runs the window's poll loop (``watch``), its LLM checks, the Tier-1
    fast path, the feed loops and the watch script's loop. ``sleep_with_watcher``
    owns setup and teardown: the optimizer pass, the watcher row, the Tier-1
    clients and the loop tasks' lifetime.
    """

    config: WatcherConfig
    watcher_id: str
    run_context_registry: RunContextRegistry
    mcp_http_url: str
    settings: Settings
    store: TrackingStore
    log: BoundLogger
    stop_requested: asyncio.Event
    # The session's manual-wake signal, when it has one.
    wake: asyncio.Event | None
    alert_manager: AlertManager
    wall_start: datetime
    wall_deadline: datetime
    embedding_gate: EmbeddingGate
    last_summary: str = ""
    last_summary_timestamp: datetime | None = None
    check_number: int = 0
    consecutive_check_failures: int = 0
    # Whether the latest failure was a provider capacity cap (never fast-retried).
    last_failure_capacity: bool = False
    # Optimizer run failed — Tier-1 is unarmed for this whole window.
    fast_path_failed: bool = False
    vetoed_fires: list[VetoedFire] = dataclass_field(default_factory=list)
    # Pruned trigger lists + coverage flag, set by setup_triggers. streak_state
    # and tier1_vetoed_state below are keyed by index into price_triggers, so
    # the lists and their state live together on the session.
    price_triggers: list[PriceTrigger] = dataclass_field(default_factory=list)
    order_fill_triggers: list[OrderFillTrigger] = dataclass_field(default_factory=list)
    order_terminal_triggers: list[OrderTerminalTrigger] = dataclass_field(default_factory=list)
    feed_triggers: list[FeedPollTrigger] = dataclass_field(default_factory=list)
    tier1_covers_prompt: bool = False
    # Per-trigger consecutive-cross counter; resets on a non-cross. In-memory; resets on restart.
    streak_state: dict[int, int] = dataclass_field(default_factory=dict)
    # relaxed_quote_rules of each tradeable Tier 1 pass, so the summary names the side compared.
    quote_rules_seen: set[bool] = dataclass_field(default_factory=set)
    # Advisor-vetoed price triggers (index → veto time) — suppressed until un-cross/cooldown.
    tier1_vetoed_state: dict[int, datetime] = dataclass_field(default_factory=dict)
    # Advisor vetoes per price trigger this window, shown back on re-consult. Outlives
    # the suppression entry above: an un-cross re-arms the trigger but doesn't make
    # the earlier verdicts wrong.
    tier1_veto_history: dict[int, deque[PriorVerdict]] = dataclass_field(default_factory=dict)
    # First fire from a feed loop or the script loop wins. Its ctx is written
    # before the event is set and neither is cleared: the event only wakes the
    # poll loop, which reads the ctx.
    fire_event: asyncio.Event = dataclass_field(default_factory=asyncio.Event)
    fire_ctx: WatcherTriggerContext | None = None
    # Candidate ids any feed loop has claimed (see feed_loop).
    feed_seen_candidates: set[str] = dataclass_field(default_factory=set)
    # False for a script-only watch: no judgment checks run.
    prompt_watched: bool = True
    # The last completed watch-script run's closing output, and when it ended.
    script_output: str | None = None
    script_output_at: datetime | None = None

    async def run_llm_check(self, remaining: float) -> WatcherTriggerContext | None:
        """Run one LLM watcher check; persist it; return a trigger iff it fired.

        Folds the outcome into the session state either way: summary
        continuity and the failure streak.
        """
        loop = asyncio.get_running_loop()
        self.check_number += 1
        capacity_failure = False
        check_timeout = min(_CHECK_TIMEOUT, remaining)
        check_start = loop.time()
        check_user_prompt = _build_watcher_user_prompt(
            self.config.spec,
            check_number=self.check_number,
            watching_seconds=max(0, int((datetime.now(UTC) - self.wall_start).total_seconds())),
            previous_summary=self.last_summary,
            previous_summary_timestamp=self.last_summary_timestamp,
        )
        # Shared id so save_watcher_check_extras lands on the helper's
        # agent_runs row — including the TimeoutError path where the
        # helper has already marked it "cancelled".
        check_id = generate_id()

        # Tier 1 is dormant for the duration of this LLM check (up to
        # _CHECK_TIMEOUT=300s). The LLM check itself examines the same
        # market state on the full prompt, so a numeric cross during
        # this window is still caught — just not via the fast path.
        try:
            role_result = await asyncio.wait_for(
                run_role_agent(
                    spec=RoleRunSpec(
                        role=AgentRole.WATCHER,
                        harness=self.config.harness,
                        user_prompt=check_user_prompt,
                        system_prompt=_WATCHER_SYSTEM_PROMPT,
                        output_model=WatcherCheckResult,
                        timeout=check_timeout,
                    ),
                    session_id=self.config.session_id,
                    cycle_id=self.config.cycle_id,
                    settings=self.settings,
                    store=self.store,
                    log=self.log,
                    # Each check is its own run: a fresh same-URL failure budget. The
                    # fetch cache stays shared so checks revalidate across the sleep.
                    tools=RoleTools(
                        run_context=replace(
                            self.config.run_context, url_failures={}, watch=self.config.spec
                        ),
                        registry=self.run_context_registry,
                        mcp_http_url=self.mcp_http_url,
                    ),
                    subagents=(),
                    run_id=check_id,
                    stop_requested=self.stop_requested,
                ),
                timeout=check_timeout,
            )
        except TimeoutError:
            # Helper already wrote agent_runs with status "cancelled";
            # attach the watcher_checks row to that same check_id.
            duration_ms = int((loop.time() - check_start) * 1000)
            self.log.warning(
                "watcher_check_timeout",
                watcher_id=self.watcher_id,
                check_number=self.check_number,
                timeout=check_timeout,
                duration_ms=duration_ms,
            )
            timeout_result = WatcherCheckResult(triggered=False, summary="timeout", error="timeout")
            await self._persist_check(
                check_id,
                timeout_result,
                status=WatcherCheckStatus.ERROR,
                result_json=timeout_result.model_dump_json(),
            )
            # Carries error="timeout", so the tally below sees the failure
            # and the top of the loop handles a window this check burned.
            result = timeout_result
        except Exception as e:
            # run_role_agent only catches EXPECTED_AGENT_ERRORS; anything else
            # (TypeError, ValidationError, DB error, etc.) would otherwise
            # kill the sleep block.  Record the failure and keep polling.
            duration_ms = int((loop.time() - check_start) * 1000)
            self.log.error(
                "watcher_check_unexpected_error",
                watcher_id=self.watcher_id,
                check_number=self.check_number,
                error=error_text(e),
                exc_info=True,
            )
            exc_result = WatcherCheckResult(triggered=False, error=str(e))
            await self._persist_check(
                check_id,
                exc_result,
                status=WatcherCheckStatus.ERROR,
                result_json=exc_result.model_dump_json(),
            )
            result = exc_result
        else:
            duration_ms = int((loop.time() - check_start) * 1000)
            result = role_result.parsed or WatcherCheckResult(
                triggered=False, error=role_result.error
            )
            if role_result.parsed is None:
                capacity_failure = role_result.rate_limited
            if result.triggered:
                result = await self._advisor_verified(result, check_id)
            log_fn = self.log.warning if result.error else self.log.info
            log_fn(
                "watcher_check",
                watcher_id=self.watcher_id,
                check_number=self.check_number,
                triggered=result.triggered,
                duration_ms=duration_ms,
                **({"error": result.error} if result.error else {}),
            )
            # Restore the per-outcome status on agent_runs so the /runs
            # list page chips render — the helper context manager only
            # knows completed/failed/cancelled.  Re-emit result_json
            # only when ``result`` was synthesized or replaced
            # post-helper (advisor override or no parsed output);
            # otherwise the helper already wrote it.
            # A failure that landed after a stop request keeps the helper's
            # "cancelled" — the session was stopping, which is an
            # interruption, not a fault (see role_run._failure_status).
            semantic_status: WatcherCheckStatus | None = (
                WatcherCheckStatus.ERROR
                if result.error
                else WatcherCheckStatus.TRIGGERED
                if result.triggered
                else WatcherCheckStatus.OK
            )
            if result.error and self.stop_requested.is_set():
                semantic_status = None
            result_json_arg = result.model_dump_json() if result is not role_result.parsed else None
            await self._persist_check(
                check_id, result, status=semantic_status, result_json=result_json_arg
            )
            # Propagate summary to next check for cross-check continuity.
            if result.summary:
                self.last_summary = result.summary
                self.last_summary_timestamp = datetime.now(UTC)

        self._tally_check(result, capacity_failure=capacity_failure)

        if result.triggered:
            await self.store.trigger_watcher(self.watcher_id, result.reason)
            self.log.info("watcher_triggered", reason=result.reason)
            return WatcherTriggerContext(
                watcher_label=self.config.spec.prompt[:100],
                trigger_reason=result.reason,
                market_summary=result.summary,
                triggered_at=datetime.now(UTC),
            )
        return None

    async def _advisor_verified(
        self, result: WatcherCheckResult, check_id: str
    ) -> WatcherCheckResult:
        """*result* (a proposed fire) as the advisor leaves it: unchanged when it
        agrees, else rewritten as a no-fire carrying the override."""
        override = await self._verify_fire(
            proposed_reason=result.reason,
            proposed_summary=result.summary,
            check_id=check_id,
            parent_run_id=check_id,
            log=self.log,
        )
        if override is None:
            return result
        self.vetoed_fires.append(VetoedFire(proposed=result.reason, override=override.reason))
        note = f"[Advisor override] {override.reason}"
        return WatcherCheckResult(
            triggered=False,
            reason=f"{note} (watcher proposed: {result.reason})",
            summary=f"{result.summary}\n\n{note}" if result.summary else note,
            error=result.error,
        )

    async def _verify_fire(
        self,
        *,
        proposed_reason: str,
        proposed_summary: str,
        check_id: str,
        parent_run_id: str | None,
        log: BoundLogger,
        **options: Unpack[_FireCheckOptions],
    ) -> AdvisorOverride | None:
        """verify_proposed_fire for a fire this window's watcher proposes."""
        return await verify_proposed_fire(
            proposed_reason=proposed_reason,
            proposed_summary=proposed_summary,
            check_id=check_id,
            parent_run_id=parent_run_id,
            cycle_id=self.config.cycle_id,
            session_id=self.config.session_id,
            store=self.store,
            settings=self.settings,
            advisor_harness=self.config.advisor_harness,
            log=log,
            run_context_registry=self.run_context_registry,
            mcp_http_url=self.mcp_http_url,
            market_types=self.config.run_context.market_types,
            watch=self.config.spec,
            **options,
        )

    def _tally_check(self, result: WatcherCheckResult, *, capacity_failure: bool) -> None:
        """Fold a check into the failure streak, alerting from the third failure in a row on."""
        if result.error:
            self.consecutive_check_failures += 1
            self.last_failure_capacity = capacity_failure
            if self.consecutive_check_failures >= 3:
                self.alert_manager.send_nowait(
                    AlertEvent.WATCHER_CHECKS_FAILING,
                    "Consecutive Watcher Check Failures",
                    (
                        f"Strategy: {self.config.run_context.strategy_name}\n"
                        f"{self.consecutive_check_failures} watcher checks failed in a row\n"
                        f"Latest: {result.error} (check #{self.check_number})"
                    ),
                    severity="warning",
                    session_id=self.config.session_id,
                    strategy=self.config.run_context.strategy_name,
                )
        else:
            self.consecutive_check_failures = 0
            self.last_failure_capacity = False

    async def watch(self, t1_clients: TierOneClients) -> WatcherTriggerContext | None:
        """Watch the window: a Tier-1 pass at once and on its interval, an LLM
        check whenever one comes due, and wake and loop fires in between. Each
        turn reads the exits first, so a wake or fire that lands during a pass
        or a check ends the window as soon as it returns. Returns the first fire
        or manual wake; None once the window ends or a stop is requested.

        The config's poll anchor times only the first LLM check (see
        ``sleep_with_watcher``); each check restarts Tier 1's interval. Waits
        are capped at _WALL_CLOCK_POLL so a VM suspend/resume shows up as
        elapsed wall time.
        """
        wait_events = [
            self.stop_requested,
            *([self.wake] if self.wake is not None else []),
            self.fire_event,
        ]
        check_due = self._next_poll_deadline(self.config.poll_anchor)
        tier1_due = datetime.now(UTC)
        while not self.stop_requested.is_set():
            trigger = _check_manual_wake(self.wake, self.log)
            if trigger is not None:
                return trigger
            if (ctx := self.fire_ctx) is not None:
                return ctx
            remaining = _wall_remaining(self.wall_deadline)
            if remaining <= 0:
                break
            now = datetime.now(UTC)
            # Tier 1 first, so a due LLM check can't delay it by a check's duration.
            if self.has_numeric_tier1_triggers and now >= tier1_due:
                fire, interval = await self.run_tier1_pass(t1_clients)
                if fire is not None:
                    return fire
                tier1_due = datetime.now(UTC) + interval
                continue
            # Too late to start a check: watch the rest of the window without one.
            can_check = self.prompt_watched and remaining > _MIN_REMAINING_FOR_CHECK
            if can_check and now >= check_due:
                trigger = await self.run_llm_check(remaining)
                if trigger is not None:
                    return trigger
                # A loop's fire during the check wins over a wake that also landed then.
                if (ctx := self.fire_ctx) is not None:
                    return ctx
                check_due = self._next_poll_deadline(None)
                tier1_due = datetime.now(UTC)
                continue
            await _wait_any_event(
                *wait_events,
                timeout=min(
                    remaining,
                    _WALL_CLOCK_POLL,
                    _wall_remaining(tier1_due) if self.has_numeric_tier1_triggers else float("inf"),
                    _wall_remaining(check_due) if can_check else float("inf"),
                ),
            )
        return None

    def _next_poll_deadline(self, poll_anchor: datetime | None) -> datetime:
        """When the next LLM check comes due, timed from *poll_anchor* when given;
        logs a cadence shortened to retry a failed check."""
        # The agent's cadence, shortened only to retry a failed check soon.
        check_interval = _next_check_interval(
            self.config.spec.poll_seconds,
            self.consecutive_check_failures,
            capacity_failure=self.last_failure_capacity,
        )
        if check_interval < self.config.spec.poll_seconds:
            self.log.info(
                "watcher_poll_shortened",
                watcher_id=self.watcher_id,
                poll_seconds=self.config.spec.poll_seconds,
                retry_seconds=int(check_interval),
                consecutive_check_failures=self.consecutive_check_failures,
            )
        # An interval that already elapsed before this watcher spawned is
        # due immediately. One-shot: later intervals run from their check.
        return (poll_anchor or datetime.now(UTC)) + timedelta(seconds=check_interval)

    @property
    def has_numeric_tier1_triggers(self) -> bool:
        return bool(self.price_triggers or self.order_fill_triggers or self.order_terminal_triggers)

    async def _commit_fire(self, *, label: str, reason: str, summary: str) -> bool:
        """Wake on a loop's fire unless a stop or an earlier fire came first;
        returns whether this fire's watcher row was written.

        Another loop's earlier fire stands, as trigger_watcher only updates an
        active row. A Tier-1 or judgment fire can still race this one: if this
        write lands first, the dashboard's trigger reason names this fire while
        the agent wakes on theirs.
        """
        if self.stop_requested.is_set() or self.fire_event.is_set():
            return False
        # Commit the DB row BEFORE setting the fire event. Otherwise the
        # coordinator can return + run expire_session_watchers while our
        # trigger_watcher is still in flight, racing on WHERE status='active'
        # and leaving the row EXPIRED despite the agent waking on this fire.
        await self.store.trigger_watcher(self.watcher_id, reason)
        if not self.fire_event.is_set():
            self.fire_ctx = WatcherTriggerContext(
                watcher_label=label,
                trigger_reason=reason,
                market_summary=summary,
                triggered_at=datetime.now(UTC),
            )
            self.fire_event.set()
        return True

    async def setup_triggers(
        self,
        t1_clients: TierOneClients,
        plan: OptimizedWatcher,
        feed_tasks: list[asyncio.Task[None]],
    ) -> None:
        """Prune the optimizer's triggers against live clients and spawn feed loops.

        Stores the pruned lists and ``tier1_covers_prompt`` on the session.
        Feed tasks are appended to *feed_tasks*, whose lifetime the caller owns.
        """
        price_triggers = list(plan.price_triggers)
        order_fill_triggers = list(plan.order_fill_triggers)
        order_terminal_triggers = list(plan.order_terminal_triggers)
        feed_poll_triggers = list(plan.feed_poll_triggers)

        # Any extracted trigger dropped at setup leaves part of the prompt
        # unwatched by Tier 1, so the watch can't count as covered.
        tier1_watch_degraded = False
        # Setup-time drops and observations are per-watcher facts; bind the id so
        # they join to the fire/no-fire record instead of only to the session.
        setup_log = self.log.bind(watcher_id=self.watcher_id)
        if price_triggers:
            pre_prune_count = len(price_triggers)
            price_triggers = await prune_implausible_price_triggers(
                price_triggers,
                t1_clients,
                stock_state=await t1_clients.stock_tradeable_state(),
                log=setup_log,
            )
            tier1_watch_degraded = len(price_triggers) < pre_prune_count
        if feed_poll_triggers:
            pre_feed_count = len(feed_poll_triggers)
            feed_poll_triggers = await prune_unavailable_feed_triggers(
                feed_poll_triggers, t1_clients, log=setup_log
            )
            tier1_watch_degraded |= len(feed_poll_triggers) < pre_feed_count
        # Gated triggers need the model. With it dead they drop here, so coverage
        # reports the gap instead of claiming a watch that can't run.
        gated_count = sum(1 for ft in feed_poll_triggers if ft.relevance_query)
        if gated_count and not await self.embedding_gate.warmup():
            feed_poll_triggers = [ft for ft in feed_poll_triggers if not ft.relevance_query]
            tier1_watch_degraded = True
            setup_log.warning("feed_triggers_skipped_gate_unavailable", count=gated_count)

        spawned_feed_triggers: list[FeedPollTrigger] = []
        for ft in feed_poll_triggers:
            # Skip alpaca_news triggers when the stock market-data client
            # isn't configured — otherwise the task polls indefinitely with
            # no chance of firing (e.g. prediction-only strategies without
            # Alpaca creds).
            if (
                ft.feed == FeedSource.ALPACA_NEWS
                and await t1_clients.get_alpaca_news_stream() is None
            ):
                setup_log.warning("feed_loop_skipped_client_unavailable", feed=ft.feed.value)
                tier1_watch_degraded = True
                continue
            baseline = await FEED_BASELINES[ft.feed](
                ft, t1_clients, self.wall_start.isoformat(), setup_log
            )
            feed_tasks.append(
                asyncio.create_task(
                    self.feed_loop(ft, initial_cursor=baseline, t1_clients=t1_clients),
                    name=f"feed_loop[{ft.feed.value}]",
                )
            )
            spawned_feed_triggers.append(ft)

        # Tier 1 carries the watch when the optimizer extracted a trigger for
        # every wake condition and none were dropped at setup — the summary
        # then reports the whole watch as covered by the fast path.
        tier1_covers_prompt = (
            bool(
                price_triggers
                or order_fill_triggers
                or order_terminal_triggers
                or feed_poll_triggers
            )
            and not plan.residual_conditions
            and not tier1_watch_degraded
        )
        if tier1_covers_prompt:
            self.log.info("watcher_fast_path_covers_prompt", watcher_id=self.watcher_id)
        self.price_triggers = price_triggers
        self.order_fill_triggers = order_fill_triggers
        self.order_terminal_triggers = order_terminal_triggers
        self.feed_triggers = spawned_feed_triggers
        self.tier1_covers_prompt = tier1_covers_prompt

    async def run_tier1_pass(
        self,
        t1_clients: TierOneClients,
    ) -> tuple[WatcherTriggerContext | None, timedelta]:
        """One numeric fast-path evaluation: tick, advisor verify, fire.

        Returns ``(trigger, next_interval)`` — trigger is None when nothing
        fired (or the advisor vetoed the fire).

        Feed-poll triggers run in their own ``feed_loop`` tasks, spawned by
        ``setup_triggers``. This keeps numeric checks (~30ms total) snappy
        even when a feed's advisor verification stalls for 30s.

        Refreshes the stock session on every pass — a window can run across the
        open or close; the clock and calendar caches make this nearly free.
        """
        outcome: TriggerOutcome | None = None
        if self.price_triggers:
            stock_state = await t1_clients.stock_tradeable_state()
            if stock_state.tradeable:
                self.quote_rules_seen.add(stock_state.relaxed_quote_rules)
            outcome = await evaluate_triggers(
                self.price_triggers,
                t1_clients,
                stock_state=stock_state,
                log=self.log,
                streak_state=self.streak_state,
                vetoed_state=self.tier1_vetoed_state,
            )
            interval = price_trigger_interval(
                self.price_triggers, stock_tradeable=stock_state.tradeable
            )
        else:
            interval = _NON_PRICE_TIER1_INTERVAL
        if outcome is None and self.order_fill_triggers:
            outcome = await evaluate_order_fills(
                self.order_fill_triggers,
                store=self.store,
                session_id=self.config.session_id,
                watcher_start=self.wall_start,
                log=self.log,
            )
        if outcome is None and self.order_terminal_triggers:
            outcome = await evaluate_order_terminal(
                self.order_terminal_triggers,
                store=self.store,
                session_id=self.config.session_id,
                watcher_start=self.wall_start,
                log=self.log,
            )
        if outcome is None:
            return None, interval
        # The book (spread and size) rides on the evidence so a thin print is
        # visible — to the advisor and to the agent — without a second quote pull.
        evidence = outcome.reason
        if outcome.quote is not None:
            evidence += f" ({_quote_book(outcome.quote)})"
        # Price fires get advisor pre-wake verification like every
        # other fire path; order fills and terminal-status transitions
        # are hard facts and skip it.
        # Plain await: a force-wake/shutdown arriving mid-verdict is
        # serviced only after it returns (≤120s) — the same bounded
        # stall the inline LLM-check path already has.
        if outcome.trigger_index is not None:
            # The advisor gets the check-time quote age —
            # its job is vetoing stale-quote false fires.
            advisor_reason = outcome.reason
            if outcome.quote_age_seconds is not None:
                advisor_reason += f" (quote age {outcome.quote_age_seconds:.1f}s at check)"
            veto_history = self.tier1_veto_history.setdefault(
                outcome.trigger_index, deque(maxlen=_TIER1_VETO_HISTORY_SHOWN)
            )
            override = await self._verify_fire(
                proposed_reason=advisor_reason,
                proposed_summary=evidence,
                # Numeric fires aren't agent runs — synthetic
                # id for the audit trail, no dedup to hit.
                check_id=f"tier1-{self.watcher_id}-{generate_id()}",
                parent_run_id=None,
                log=self.log,
                prior_vetoes=veto_history,
                question=_VERIFY_TIER1_QUESTION,
                timeout=_TIER1_ADVISOR_TIMEOUT,
            )
            if override is not None:
                now = datetime.now(UTC)
                self.vetoed_fires.append(VetoedFire(proposed=evidence, override=override.reason))
                self.tier1_vetoed_state[outcome.trigger_index] = now
                veto_history.append(PriorVerdict(now, evidence, override.reason))
                self.log.info(
                    "tier1_advisor_overrode",
                    watcher_id=self.watcher_id,
                    original_reason=outcome.reason,
                    advisor_reason=override.reason,
                )
                return None, interval
        self.log.info("tier1_fire", watcher_id=self.watcher_id, reason=outcome.reason)
        await self.store.trigger_watcher(self.watcher_id, outcome.reason)
        return WatcherTriggerContext(
            watcher_label=self.config.spec.prompt[:100],
            trigger_reason=outcome.reason,
            market_summary=evidence,
            triggered_at=datetime.now(UTC),
        ), interval

    async def feed_loop(
        self,
        trigger: FeedPollTrigger,
        *,
        initial_cursor: str | None,
        t1_clients: TierOneClients,
    ) -> None:
        """Drive one feed trigger end-to-end: poll → gate → advisor → fire.

        Runs as an independent task spawned per ``FeedPollTrigger``. Pulling each
        feed into its own task keeps the slow path (a 30s advisor call on a
        gate-passing candidate) from blocking numeric price checks or other feeds.

        Exits on first fire, a stop request, the deadline, or an unrecoverable error. Cancelled
        by the coordinator when another tier fires first.
        """
        cursor = initial_cursor
        poller = FEED_POLLERS[trigger.feed]
        feed_log = self.log.bind(feed=trigger.feed.value, watcher_id=self.watcher_id)

        # Wake within the stream's poll interval rather than the 30s watchdog;
        # watchdog stays as the safety floor if the stream's poll task wedges.
        wake_event: asyncio.Event | None = None
        if isinstance(trigger, AlpacaNewsFeedTrigger):
            stream = await t1_clients.get_alpaca_news_stream()
            if stream is not None:
                wake_event = stream.new_item_event
        wait_events: tuple[asyncio.Event, ...] = (
            (self.stop_requested, wake_event) if wake_event is not None else (self.stop_requested,)
        )

        while not self.stop_requested.is_set():
            if _wall_remaining(self.wall_deadline) <= 0:
                return
            # Clear the wake-event before polling so any items arriving during
            # this tick's processing re-trigger the next wait immediately.
            if wake_event is not None:
                wake_event.clear()
            try:
                result = await poller(trigger, cursor, t1_clients, feed_log)
            except Exception:
                # Pollers handle their own transient errors; anything reaching here
                # is unexpected. Skip this tick and let the next one retry.
                feed_log.error("feed_poll_unexpected_error", exc_info=True)
                await _wait_any_event(
                    *wait_events, timeout=_NON_PRICE_TIER1_INTERVAL.total_seconds()
                )
                continue

            # One call per poll; the gate embeds each text once per process.
            classifications: list[ClassifyResult | None]
            if trigger.relevance_query is not None:
                try:
                    scored = await self.embedding_gate.classify_batch(
                        [c.relevance_text for c in result.candidates],
                        query=trigger.relevance_query,
                    )
                except Exception:
                    feed_log.error("feed_gate_unexpected_error", exc_info=True)
                    await _wait_any_event(
                        *wait_events, timeout=_NON_PRICE_TIER1_INTERVAL.total_seconds()
                    )
                    continue
                classifications = list(scored)
            else:
                classifications = [None] * len(result.candidates)
            # Advance only after gate classification succeeds — a gate failure
            # retries the same items next tick instead of silently dropping them.
            cursor = result.new_cursor

            for candidate, classification in zip(result.candidates, classifications, strict=True):
                if self.stop_requested.is_set():
                    return
                if classification is not None:
                    if not classification.passed:
                        feed_log.info(
                            "feed_gate_skipped",
                            candidate_id=candidate.id,
                            score=round(classification.score, 3),
                        )
                        continue
                    feed_log.info(
                        "feed_gate_passed",
                        candidate_id=candidate.id,
                        score=round(classification.score, 3),
                        fail_safe=classification.fail_safe,
                    )

                # The same article can surface as a candidate for multiple feed
                # triggers (same feed source, different relevance queries). The loop
                # that claims the id first owns the advisor->fire decision; siblings
                # skip it to avoid a duplicate advisor run. Single-threaded event
                # loop + no await between the check and the add makes this atomic.
                if candidate.id in self.feed_seen_candidates:
                    feed_log.info("feed_candidate_already_claimed", candidate_id=candidate.id)
                    continue
                self.feed_seen_candidates.add(candidate.id)

                override = await self._verify_fire(
                    proposed_reason=candidate.reason,
                    proposed_summary=candidate.summary,
                    check_id=candidate.id,
                    # Feed candidates aren't agent runs — no parent to join.
                    parent_run_id=None,
                    log=feed_log,
                    question=(
                        "A feed-poll watcher detected a new item that matched its "
                        "relevance filter. Verify against the watcher's stated criteria "
                        "(honoring any exclusions) and the baseline (reject if already "
                        "covered). Only fire if the item actually meets what was asked for."
                    ),
                    fail_open=trigger.advisor_fail_open,
                )
                if override is not None:
                    self.vetoed_fires.append(
                        VetoedFire(
                            proposed=candidate.reason,
                            override=override.reason,
                            unchecked=not override.checked,
                        )
                    )
                    if override.checked:
                        feed_log.info(
                            "feed_advisor_overrode",
                            candidate_id=candidate.id,
                            advisor_reason=override.reason,
                        )
                    else:
                        feed_log.info("feed_item_dropped_unchecked", candidate_id=candidate.id)
                    continue
                label = (trigger.relevance_query or candidate.reason)[:100]
                if await self._commit_fire(
                    label=label, reason=candidate.reason, summary=candidate.summary
                ):
                    feed_log.info("feed_fire", candidate_id=candidate.id, reason=candidate.reason)
                return

            await _wait_any_event(*wait_events, timeout=_NON_PRICE_TIER1_INTERVAL.total_seconds())

    async def script_loop(self, *, first: bool) -> None:
        """Run the watch script at once, then ``script_seconds`` after each run
        ends, until a run asks for a wake, the window ends or a stop is
        requested. Runs never overlap, and a failed run waits the same interval.
        Cancelled by the coordinator when anything else ends the window, which
        kills a run in flight and records it as cancelled. *first*: the first
        run here is the sleep's first, not one resumed after a restart.
        """
        spec = self.config.spec
        while not self.stop_requested.is_set() and _wall_remaining(self.wall_deadline) > 0:
            try:
                wake = await self._run_script(first=first)
            except Exception:
                # As the hook's: a spawn that raised is recorded on the run's row,
                # and the next run retries on schedule.
                self.log.warning("watch_script_failed_to_run", exc_info=True)
                wake = None
            first = False
            if wake is not None:
                reason, output = wake
                if await self._commit_fire(label=spec.script[:100], reason=reason, summary=output):
                    self.log.info("watch_script_fire", watcher_id=self.watcher_id, reason=reason)
                return
            next_run = datetime.now(UTC) + timedelta(seconds=spec.script_seconds)
            while not self.stop_requested.is_set():
                left = min(_wall_remaining(next_run), _wall_remaining(self.wall_deadline))
                if left <= 0:
                    break
                await _wait_any_event(self.stop_requested, timeout=min(left, _WALL_CLOCK_POLL))

    async def _run_script(self, *, first: bool) -> tuple[str, str] | None:
        """One watch-script run, recorded as its own run under the sleeping
        cycle; the wake it asks for, if any, as its reason and the run's output.
        *first*: the sleep's first run."""
        spec, run_id = self.config.spec, generate_id()
        run = await run_workspace_script(
            ensure_session_workspace(self.config.session_id),
            # "./" keeps a name starting with "-" from reading as a python3 option.
            f"./{spec.script}",
            build_hook_context(
                self.config.strategy,
                session_id=self.config.session_id,
                settings=self.settings,
                run_id=run_id,
                role=AgentRole.WATCH_SCRIPT,
                tool_budget=ToolBudget(call_limit=WATCH_SCRIPT_CALL_LIMIT),
            ),
            run_cycle_id=self.config.cycle_id,
            run_context_registry=self.run_context_registry,
            mcp_http_url=self.mcp_http_url,
            settings=self.settings,
            store=self.store,
            record=_watch_run_record,
        )
        if run.failed:
            return None
        self.script_output = _last_lines(run.stdout, _SCRIPT_LAST_OUTPUT_CHARS)
        self.script_output_at = datetime.now(UTC)
        if (wake := _wake_line(run)) is None:
            return None
        printed = "printed on its first run, as you fell asleep" if first else "printed"
        failures = [ln for ln in run.stderr.splitlines() if ln.startswith(SCRIPT_FAILURE_PREFIX)]
        output = "\n".join([truncate(run.stdout, _SCRIPT_WAKE_OUTPUT_CHARS), *failures])
        return f"`{spec.script}` {printed}: {wake}", output

    async def build_summary(self) -> WatcherSleepSummary:
        """No-fire summary for the whole sleep window, alerting if no check completed.

        Read from the stored checks and watch-script runs of every watcher armed
        for this cycle's sleep. A check that fired is left out: a fire ends the
        window, so one stored here lost its wake to a restart before the next
        cycle began, and the resumed watcher kept watching.
        """
        window = await self.store.get_watch_window(self.config.session_id, self.config.cycle_id)
        # Checks run under the sleeping cycle's id, so its audit holds their consults.
        consult_calls = await self.store.get_tool_calls(
            self.config.cycle_id, role=AgentRole.WATCHER, tool_names=[consult_advisor.__name__]
        )
        checks = [c for c in window.checks if not c.triggered]
        failed = [c for c in checks if c.error]
        completed = [c for c in checks if not c.error]
        completed_ids = {c.id for c in completed}
        opened = min(self.wall_start, window.first_armed_at or self.wall_start)
        summary = WatcherSleepSummary(
            check_count=len(checks),
            duration_seconds=int((datetime.now(UTC) - opened).total_seconds()),
            symbols=self.config.spec.symbols,
            error_count=len(failed),
            poll_seconds=self.config.spec.poll_seconds,
            fast_path_watches=[
                *(describe_as_evaluated(t, self.quote_rules_seen) for t in self.price_triggers),
                *(t.describe() for t in self.order_fill_triggers),
                *(t.describe() for t in self.order_terminal_triggers),
                *(t.describe() for t in self.feed_triggers),
            ],
            tier1_covers_prompt=self.tier1_covers_prompt,
            fast_path_failed=self.fast_path_failed,
            last_success_at=max(
                (c.ended_at for c in completed if c.ended_at is not None), default=None
            ),
            vetoed_fires=self.vetoed_fires,
            consults=[
                consult
                for call in consult_calls
                if call.error is None
                and call.run_id in completed_ids
                and (consult := _advisor_consult(call)) is not None
            ],
            prompt_watched=self.prompt_watched,
            script=await self._script_summary(opened) if self.config.spec.script else None,
        )
        if summary.no_checks_completed:
            # The consecutive-failure alert needs three in a row; most blind watchers
            # die after one or two checks and would otherwise expire silently.  Its own
            # event, so the in-loop alert's cooldown can't swallow the fuller message.
            self.alert_manager.send_nowait(
                AlertEvent.WATCHER_RAN_BLIND,
                "Watcher Expired Without a Completed Check",
                (
                    f"Strategy: {self.config.run_context.strategy_name}\n"
                    f"{pluralize(summary.check_count, 'check')} attempted, none completed\n"
                    f"Latest: {failed[-1].error}"
                ),
                severity="warning",
                session_id=self.config.session_id,
                strategy=self.config.run_context.strategy_name,
            )
        return summary

    async def _script_summary(self, opened: datetime) -> WatchScriptSummary:
        """The watch script's runs since *opened*, the window's first arming."""
        name = self.config.spec.script
        if (skip := _script_skip(name, self.settings)) is not None:
            return WatchScriptSummary(name=name, skipped=skip)
        runs = [
            r
            for r in await self.store.list_agent_runs_started(
                AgentRole.WATCH_SCRIPT, opened, datetime.now(UTC)
            )
            if r["session_id"] == self.config.session_id and r["cycle_id"] == self.config.cycle_id
        ]
        failed = [r for r in runs if r["status"] == AgentRunStatus.FAILED]
        return WatchScriptSummary(
            name=name,
            completed=sum(r["status"] == AgentRunStatus.COMPLETED for r in runs),
            failed=len(failed),
            last_error=failed[-1]["error"] if failed else None,
            last_output=self.script_output,
            last_output_at=self.script_output_at,
        )

    async def _persist_check(
        self,
        check_id: str,
        result: WatcherCheckResult,
        *,
        status: WatcherCheckStatus | None,
        result_json: str | None,
    ) -> None:
        """Write the ``watcher_checks`` row and the semantic ``agent_runs`` status.

        One path for all three check outcomes (success, timeout, unexpected
        error) so they can't drift on which columns they fill in.
        """
        await self.store.save_watcher_check_extras(
            check_id,
            watcher_id=self.watcher_id,
            check_number=self.check_number,
            triggered=result.triggered,
            summary=result.summary,
            reason=result.reason,
            error=result.error,
        )
        await self.store.update_agent_run(check_id, status=status, result_json=result_json)


async def _plan_fast_path(
    watcher: WatcherConfig, services: SessionServices, log: BoundLogger
) -> tuple[OptimizedWatcher, bool, str | None]:
    """The optimizer's Tier-1 triggers for *watcher*: ``(plan, failed, optimizer_run_id)``.

    Empty plan on any optimizer failure — LLM tier sees the full prompt regardless.
    """
    try:
        plan, optimizer_run_id = await optimize_watcher(
            watcher=watcher.spec,
            optimizer_harness=watcher.optimizer_harness,
            store=services.store,
            settings=services.settings,
            session_id=watcher.session_id,
            cycle_id=watcher.cycle_id,
            run_context_registry=services.run_context_registry,
            mcp_http_url=services.mcp_http_url,
        )
    except Exception:
        log.warning("optimizer_unexpected_error", exc_info=True)
        return OptimizedWatcher(), True, None
    if plan is None:
        return OptimizedWatcher(), True, optimizer_run_id
    return plan, False, optimizer_run_id


async def sleep_with_watcher(
    watcher: WatcherConfig,
    sleep_seconds: float,
    services: SessionServices,
    *,
    log: BoundLogger,
    stop_requested: asyncio.Event,
    wake: asyncio.Event | None,
) -> WatcherTriggerContext | WatcherSleepSummary | None:
    """Sleep for *sleep_seconds* under *watcher*, checking its conditions, until
    a fire, the session's *stop_requested* or a manual *wake*. The session and
    cycle are the watcher's run context's.

    Each watcher check gets its own AgentRunContext (with ``run_id`` set)
    registered in the services' run-context registry, so tool calls are
    directly attributed to the check rather than requiring timestamp correlation.

    The watcher's *poll_anchor* is when the current LLM poll interval started — the sleep
    window's opening, or the last check within it. Measuring the first interval
    from there rather than from now keeps a restart mid-sleep from resetting the
    countdown. Only the countdown carries: the interval length is recomputed
    here, and feed cursors re-baseline at spawn (their history is process-local).

    A spec naming a watch script runs it beside the other loops; with a blank
    prompt it runs alone, with no optimizer pass and no judgment checks.

    Returns:
        WatcherTriggerContext — watcher triggered or manual wake requested
        WatcherSleepSummary — watcher window completed without a trigger
            (including windows that ended before the first check came due)
        None — the window ran out under a no-op harness, or a stop interrupted
    """
    session_id, cycle_id = watcher.session_id, watcher.cycle_id
    store, settings = services.store, services.settings
    if watcher.harness.harness_type == AgentHarnessType.NOOP:
        # SCRIPTED strategies get NOOP here via _substitute_scripted
        # (support/model_config.py). A NoOp harness produces no parsed result,
        # which the per-check loop would otherwise treat as a failure and
        # eventually escalate via WATCHER_CHECKS_FAILING alerts. Sleep plainly.
        return await sleep_without_watcher(
            sleep_seconds, stop_requested=stop_requested, wake=wake, log=log
        )

    # Captured pre-optimizer so order-fill triggers see fills during the optimizer window.
    wall_start = datetime.now(UTC)
    wall_deadline = wall_start + timedelta(seconds=sleep_seconds)

    spec = watcher.spec
    prompt_watched = bool(spec.prompt.strip()) or not spec.script
    if prompt_watched:
        plan, fast_path_failed, optimizer_run_id = await _plan_fast_path(watcher, services, log)
    else:
        plan, fast_path_failed, optimizer_run_id = OptimizedWatcher(), False, None
    script_skip = _script_skip(spec.script, settings) if spec.script else None
    # This cycle's sleep already armed a watcher: a restart cut it short.
    sleep_resumed = bool(spec.script) and await store.get_cycle_watcher(cycle_id) is not None
    await store.expire_session_watchers(session_id)
    watcher_id = await store.create_watcher(
        session_id,
        cycle_id,
        watcher.spec,
        triggers_json=plan.model_dump_json(),
        optimizer_run_id=optimizer_run_id,
    )
    anchor_age = (
        int((wall_start - watcher.poll_anchor).total_seconds())
        if watcher.poll_anchor is not None
        else None
    )
    log.info(
        "watcher_active",
        symbols=watcher.spec.symbols,
        poll_seconds=watcher.spec.poll_seconds,
        price_trigger_count=len(plan.price_triggers),
        order_fill_trigger_count=len(plan.order_fill_triggers),
        order_terminal_trigger_count=len(plan.order_terminal_triggers),
        feed_poll_trigger_count=len(plan.feed_poll_triggers),
        poll_anchor_age_seconds=anchor_age,
        # Only a watch that names a script adds these, so other lines read as before.
        **(
            {
                "script": spec.script,
                "script_seconds": spec.script_seconds,
                "prompt_watched": prompt_watched,
                "script_skipped": script_skip,
                "sleep_resumed": sleep_resumed,
            }
            if spec.script
            else {}
        ),
    )

    tier1_cm = tier_one_clients(settings, services.feed_streams)
    sess = _WatcherSession(
        config=watcher,
        watcher_id=watcher_id,
        run_context_registry=services.run_context_registry,
        mcp_http_url=services.mcp_http_url,
        settings=settings,
        store=store,
        log=log,
        stop_requested=stop_requested,
        alert_manager=services.alert_manager,
        wake=wake,
        wall_start=wall_start,
        wall_deadline=wall_deadline,
        embedding_gate=services.embedding_gate,
        last_summary=watcher.initial_summary,
        last_summary_timestamp=watcher.initial_summary_timestamp,
        fast_path_failed=fast_path_failed,
        prompt_watched=prompt_watched,
    )

    # Feed-poll triggers and the watch script run as independent tasks so a
    # slow advisor call on one feed doesn't block numeric checks, other feeds
    # or the script. First fire wins.
    feed_tasks: list[asyncio.Task[None]] = []
    script_task: asyncio.Task[None] | None = None
    try:
        async with tier1_cm as t1_clients:
            try:
                if spec.script and script_skip is None:
                    script_task = asyncio.create_task(
                        sess.script_loop(first=not sleep_resumed), name="watch_script"
                    )
                await sess.setup_triggers(t1_clients, plan, feed_tasks)
                trigger = await sess.watch(t1_clients)
            finally:
                # Before the clients close, so no feed task polls a closed one.
                await cancel_and_gather(*feed_tasks, script_task)
            if trigger is not None:
                return trigger
    finally:
        await store.expire_session_watchers(session_id)

    if stop_requested.is_set():
        return None
    # Zero-check windows still return a summary: a window that ended before
    # the first check came due must not read as watched-and-quiet.
    return await sess.build_summary()
