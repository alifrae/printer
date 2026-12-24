"""The session loop: one long-lived task per running strategy session.

run_strategy_loop starts a new session; resume_strategy_loop picks one up from
its rows (_Carryover, _ResumePoint). Both run _strategy_loop, which first
finishes any sleep a restart cut short (_resume_interrupted_sleep), then repeats
until a stop is requested or max_cycles is reached:

  1. reconcile_before_cycle       book the fills the broker reported
  2. run_cycle (cycle.py)         one agent cycle, arriving with what _Carryover
                                  holds, returning a CycleOutcome
  3. _Carryover.after_attempt     carry the outcome to the next cycle
     _CycleOutcomeTracker.record  fold it into the failure and rate-limit streaks,
                                  which can auto-stop the session
  4. _next_sleep_seconds          the agent's own schedule, or a backoff
  5. sleep_between_cycles         sleep under the agent's watcher, the dreamers
     (sleep_phase.py)             running alongside; _Carryover.after_sleep
                                  takes what the session woke with

Every exit ends in _stop_session: the session is marked STOPPED with its reason
and its harnesses are released.

Stopping and restarts:
  - A stop (StrategyManager._signal_stop, manager.py) sets stop_requested. A
    sleep ends early, a running cycle finishes, and the loop exits GRACEFUL.
  - A force-stop cancels the task instead. _CycleRecorder (cycle.py) stamps
    the cycle INTERRUPTED if a stop was requested first, else CANCELLED, and
    the loop exits FORCE_STOP. StrategyManager._on_task_done marks a task
    that raised or was cancelled STOPPED, as a backstop.
  - A deploy's shutdown (_lifespan, dashboard/web.py) first flags every live
    session restart_requested, so a SIGKILL mid-shutdown keeps the flag. It
    then gives cycles stop_all's grace period before force_stop_all.
  - On boot, _sweep_on_boot runs reap_stale_sessions (tracking/_sessions.py),
    which stops what the last process left live and flags the sessions it
    finds mid-run. _auto_resume then calls StrategyManager.resume_session,
    which reads next_wake_at before reopen_session clears it.
  - resume_strategy_loop rebuilds a _Carryover and a _ResumePoint from the
    session's rows, and _resume_interrupted_sleep sleeps out the rest of the
    interrupted window.
"""

import asyncio
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal

import structlog
from structlog.contextvars import bind_contextvars, unbind_contextvars

from printer.agents.sleep.health import SleepAgentHealth
from printer.agents.sleep.watcher_spec import (
    WatcherSleepSummary,
    WatcherTriggerContext,
)
from printer.brokers import (
    BrokerName,
    SessionBrokers,
)
from printer.brokers.base import Broker
from printer.config import Settings
from printer.core.cycle import CycleOutcome, run_cycle
from printer.core.services import SessionServices
from printer.core.sleep_phase import (
    LightDreamSlot,
    RoleHarnesses,
    SleepDeps,
    sleep_between_cycles,
)
from printer.core.snapshot import snapshot_portfolio
from printer.core.strategy import Strategy
from printer.harnesses.base import OWN_ERROR_TYPES, AgentHarness, AgentResult, create_harness
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.harnesses.models import CycleReport, load_last_report
from printer.prompts.builder import (
    CycleArrival,
    UnfinishedAttempts,
)
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.backoff import exponential_backoff, jitter
from printer.support.credentials import Credentials, HarnessCredentials
from printer.support.model_config import (
    HIGH_CONTEXT_ALERT_FRACTION,
    context_window_for,
    resolved_agent_effort,
    resolved_agent_model,
)
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.text import strip_html, truncate
from printer.support.types import AgentErrorType, AgentRole
from printer.support.utils import (
    cancel_and_gather,
    error_text,
    format_duration,
    pluralize,
)
from printer.tracking.models import (
    NOT_OUR_FAULT_CYCLE_ERRORS,
    CycleStatus,
    ResumeReason,
    Session,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()


_MAX_WAKE_AT_SLEEP = 604_800  # 7 days

_ERROR_RETRY_BASE = 60  # seconds — base for exponential backoff on consecutive failures

# A lapsed wake_at on a salvaged report would otherwise clamp to 1s.
_DEGRADED_MIN_SLEEP = 60

_RATE_LIMIT_RETRY_BASE = 300  # 5 min — base for exponential backoff on rate limits

_RATE_LIMIT_RETRY_CAP = 60 * 60  # 1 hour — ceiling once rate limits persist

# Consecutive rate-limited cycles before a one-shot warning — an early heads-up,
# long before the max_rate_limited_hours stop.
_RATE_LIMIT_ALERT_STREAK = 6
_FALLBACK_SLEEP = 1  # seconds — the fallback's provider isn't the one that hit its limit
#: The longest a failing session's stored reason runs: one line beside its status.
_FAILING_REASON_CHARS = 200


def _failing_reason(error: str) -> str:
    """*error* as a failing session's reason: one bounded line, an HTML error page in
    it (closing tags give one away) reduced to its text."""
    if "</" in error:
        error = strip_html(error, len(error))
    return truncate(" ".join(error.split()), _FAILING_REASON_CHARS)


# Newest cycles scanned on resume to rebuild the failure streak.
_RESUME_FAILURE_SCAN = 50

# How far back a resumed session's failure streak is rebuilt. A crash loop
# produces its failures in minutes; anything older is history, not a loop.
_RESUME_FAILURE_WINDOW = timedelta(hours=1)


async def run_strategy_loop(
    strategy: Strategy,
    services: SessionServices,
    stop_requested: asyncio.Event,
    *,
    session_id: str,
    session_brokers: SessionBrokers,
    max_cycles: int | None = None,
    wake: asyncio.Event | None = None,
) -> None:
    """Run the strategy loop for a new session, whose row the caller created."""
    logger.bind(strategy=strategy.name).info("session_started", session_id=session_id)
    await _strategy_loop(
        strategy,
        services,
        stop_requested,
        session_id=session_id,
        session_brokers=session_brokers,
        carryover=_Carryover(session_started_at=datetime.now(UTC)),
        resume=_ResumePoint(),
        max_cycles=max_cycles,
        wake=wake,
    )


async def resume_strategy_loop(
    strategy: Strategy,
    services: SessionServices,
    stop_requested: asyncio.Event,
    session: Session,
    *,
    session_brokers: SessionBrokers,
    max_cycles: int | None = None,
    wake: asyncio.Event | None = None,
    initial_sleep_wake_at: datetime | None = None,
    resume_reason: ResumeReason = ResumeReason.OPERATOR,
) -> None:
    """Resume an existing stopped session."""
    store = services.store
    log = logger.bind(strategy=strategy.name, session_id=session.id)

    resumed = await store.reopen_session(
        session.id,
        harness=strategy.harness,
        model=resolved_agent_model(strategy.model, strategy.harness, services.settings.models),
        reason=resume_reason,
    )

    # The store owns the measurement — it reads ``ended_at`` before erasing it.
    # Suppressed when honoring remaining sleep: the agent is continuing its
    # sleep, not returning from a pause, so the prompt shouldn't announce one.
    pause_seconds: int | None = None
    if initial_sleep_wake_at is None and resumed is not None:
        pause_seconds = resumed.details.pause_seconds
    log.info(
        "session_resumed",
        prior_cycles=session.cycle_count,
        pause_seconds=pause_seconds,
        initial_sleep_wake_at=initial_sleep_wake_at.isoformat() if initial_sleep_wake_at else None,
    )

    previous_report = await load_last_report(store, session.id)

    # Attempts since the last report survive restarts too, rebuilt from every row
    # after it, so a long stall keeps its true due time. Rows don't record the
    # error class: only an agent tool call marks an attempt that acted, and no
    # own cause comes back.
    since_report = await store.unfinished_since_report(session.id)
    unfinished = (
        UnfinishedAttempts(
            acted=since_report.acted,
            own_cause=None,
            latest_acted_at=since_report.latest_acted_at,
            due_at=since_report.first_started_at,
        )
        if since_report.first_started_at is not None
        else None
    )
    recent_cycles = await store.list_cycles(limit=_RESUME_FAILURE_SCAN, session_id=session.id)

    # Rebuilt from recent rows, so a session that fails every cycle still
    # reaches max_consecutive_failures across restarts. Windowed because a
    # failing streak is recent by definition.
    #
    # A cancel or a hard process death is not the session's fault. The latter
    # matters most: it stamps only whichever sessions were mid-cycle, so
    # counting it would auto-stop a load-order-dependent subset of the fleet
    # and leave the rest running into the same wall. A crash-loop brake belongs
    # at boot, next to auto-resume, where the cause actually lives.
    cutoff = datetime.now(UTC) - _RESUME_FAILURE_WINDOW
    consecutive_failures = 0
    for prior in recent_cycles:
        if prior.structured_output is not None or prior.started_at < cutoff:
            break
        if prior.status is CycleStatus.FAILED and prior.error not in NOT_OUR_FAULT_CYCLE_ERRORS:
            consecutive_failures += 1

    # The rate-limit and failure streak starts carry across a restart; reopening
    # (above) cleared them if an operator resumed.
    reopened = await store.get_session(session.id)
    if reopened is None:
        raise ValueError(f"Session {session.id} vanished while resuming")

    await _strategy_loop(
        strategy,
        services,
        stop_requested,
        session_id=session.id,
        session_brokers=session_brokers,
        carryover=_Carryover(
            session_started_at=session.started_at,
            previous_report=previous_report,
            pause_seconds=pause_seconds,
            attempts_since_report=since_report.attempts,
            unfinished=unfinished,
        ),
        resume=_ResumePoint(
            consecutive_failures=consecutive_failures,
            rate_limited_since=reopened.rate_limited_since,
            failing_since=reopened.failing_since,
            failing_reason=reopened.failing_reason,
            sleep_wake_at=initial_sleep_wake_at,
        ),
        max_cycles=max_cycles,
        wake=wake,
    )


@dataclass(frozen=True)
class _ResumePoint:
    """Where a session's failure streaks pick up, rebuilt from its rows, and a
    sleep a restart cut short. A new session starts from the defaults."""

    consecutive_failures: int = 0
    rate_limited_since: datetime | None = None
    failing_since: datetime | None = None
    failing_reason: str | None = None
    # The wake time of a sleep the restart interrupted; the loop sleeps out the rest.
    sleep_wake_at: datetime | None = None


@dataclass
class _Carryover:
    """What the next cycle arrives with, carried from the attempts and sleeps
    before it: the last report, why the session woke, the pause a resume
    announces, and the attempts since the last report.

    A failed attempt keeps the last good report, so the agent keeps its summary
    and plan continuity.
    """

    session_started_at: datetime
    previous_report: CycleReport | None = None
    trigger_context: WatcherTriggerContext | None = None
    watcher_summary: WatcherSleepSummary | None = None
    # Announced in the first cycle's prompt only.
    pause_seconds: int | None = None
    attempts_since_report: int = 0
    unfinished: UnfinishedAttempts | None = None

    def arrival(self, cycle_number: int) -> CycleArrival:
        """How cycle *cycle_number* comes about."""
        return CycleArrival(
            previous_report=self.previous_report,
            cycle_number=cycle_number,
            session_started_at=self.session_started_at,
            trigger_context=self.trigger_context,
            watcher_summary=self.watcher_summary,
            resume_pause_seconds=self.pause_seconds,
            unfinished=self.unfinished,
        )

    @property
    def last_attempt_reported(self) -> bool:
        """The latest attempt, in this process or before a restart, delivered a report."""
        return self.attempts_since_report == 0

    def after_attempt(
        self, result: AgentResult, fresh_report: CycleReport | None, *, started_at: datetime
    ) -> int:
        """Carry one attempt, started at *started_at*, forward. Returns the
        attempts since the last report, this one included.

        An attempt without a report that may have acted (used a tool, can't
        tell, or ended on its own cause) reaches the next prompt as a note; one
        that never started only dates a late start.
        """
        self.pause_seconds = None
        if fresh_report is not None:
            self.previous_report = fresh_report
            self.attempts_since_report = 0
            self.unfinished = None
            return 0
        self.attempts_since_report += 1
        unfinished = self.unfinished or UnfinishedAttempts(
            acted=0, own_cause=None, latest_acted_at=None, due_at=started_at
        )
        own_cause = result.error_type if result.error_type in OWN_ERROR_TYPES else None
        if result.tool_uses != 0 or own_cause is not None:
            unfinished = replace(
                unfinished,
                acted=unfinished.acted + 1,
                own_cause=own_cause,
                latest_acted_at=started_at,
            )
        self.unfinished = unfinished
        return self.attempts_since_report

    def after_sleep(
        self, trigger: WatcherTriggerContext | None, summary: WatcherSleepSummary | None
    ) -> None:
        """Take what the sleep woke the session with.

        An attempt without a report never consumed the wake context it arrived
        with (rate-limit retries skip the watcher entirely), so that context
        stands for the retry unless the sleep brought a newer one.
        """
        if self.last_attempt_reported:
            self.trigger_context, self.watcher_summary = trigger, summary
        else:
            self.trigger_context = trigger or self.trigger_context
            self.watcher_summary = summary or self.watcher_summary


async def _strategy_loop(
    strategy: Strategy,
    services: SessionServices,
    stop_requested: asyncio.Event,
    *,
    session_id: str,
    session_brokers: SessionBrokers,
    carryover: _Carryover,
    resume: _ResumePoint,
    max_cycles: int | None,
    wake: asyncio.Event | None,
) -> None:
    """Shared inner loop for both new and resumed sessions; the module docstring
    lists its steps. ``session_brokers`` is a view over the MCP host's pool — the
    host owns broker lifetimes. *carryover* is what the first cycle arrives with,
    and *resume* where the streaks pick up.
    """
    settings, store, alert_manager = services.settings, services.store, services.alert_manager
    log = logger.bind(strategy=strategy.name, session_id=session_id)
    bind_contextvars(strategy=strategy.name, session_id=session_id)
    attempts = 0
    last_attempt_start: float | None = None
    own = runner = _Runner.build(strategy, services)
    fallback_strategy = strategy.on_fallback()
    fallback = _Runner.build(fallback_strategy, services) if fallback_strategy else None
    streaks = _CycleOutcomeTracker(
        settings=settings,
        store=store,
        strategy_name=strategy.name,
        session_id=session_id,
        alert_manager=alert_manager,
        log=log,
        consecutive_failures=resume.consecutive_failures,
        # Rows don't record the error class, so rebuilt failures count toward the stop.
        nontransient_failures=resume.consecutive_failures,
        failing_since=resume.failing_since,
        failing_reason=resume.failing_reason,
        rate_limited_since=resume.rate_limited_since,
    )

    # What every sleep_between_cycles call of this session runs on.
    sleep_deps = SleepDeps(
        services=services,
        session_id=session_id,
        strategy=strategy,
        harnesses=own.roles,
        stop_requested=stop_requested,
        wake=wake,
        log=log,
        health=SleepAgentHealth(alert_manager, session_id=session_id, strategy=strategy.name),
    )

    # Overwritten at each deliberate exit; an escaping exception leaves CRASH.
    stop_reason = StopReason.CRASH

    try:
        # Capture baseline portfolio snapshot at session start
        await snapshot_portfolio(
            settings,
            store,
            strategy,
            strategy.market_types,
            log,
            session_id=session_id,
            brokers=session_brokers.by_name,
        )

        if resume.sleep_wake_at is not None and not stop_requested.is_set():
            trigger, summary = await _resume_interrupted_sleep(
                sleep_deps,
                resume.sleep_wake_at,
                carryover.previous_report,
                # As after a failed attempt in-process: the last good report's
                # watcher would watch against a stale baseline.
                skip_sleep_agents=not carryover.last_attempt_reported,
            )
            carryover.after_sleep(trigger, summary)
            bind_contextvars(role=AgentRole.AGENT)

        while not stop_requested.is_set():
            attempts += 1
            if max_cycles is not None and attempts > max_cycles:
                stop_reason = StopReason.MAX_CYCLES
                break
            since_last_attempt: int | None = None
            if last_attempt_start is not None:
                since_last_attempt = int(time.monotonic() - last_attempt_start)
            last_attempt_start = time.monotonic()
            attempt_started_at = datetime.now(UTC)
            # The last cycle's, bound by run_cycle; this one has no row yet.
            unbind_contextvars("cycle_id", "cycle_number")

            await store.mark_session_running(session_id)

            await reconcile_before_cycle(
                store,
                session_brokers.by_name,
                session_id,
                log,
                settings=settings,
                alert_manager=alert_manager,
            )

            # The agent-facing number is the DB ordinal the new row will take,
            # so it stays aligned with get_cycle_events & co. A setup failure
            # spends an attempt without writing a row.
            cycle_number = await store.next_cycle_number(session_id)
            bind_contextvars(cycle_number=cycle_number)
            log.info(
                "cycle_starting",
                cycle=cycle_number,
                attempt=attempts,
                elapsed_seconds=since_last_attempt,
            )
            try:
                outcome = await run_cycle(
                    runner.strategy,
                    settings,
                    store,
                    services.run_context_registry,
                    services.mcp_http_url,
                    session_id=session_id,
                    arrival=carryover.arrival(cycle_number),
                    session_brokers=session_brokers,
                    harness=runner.agent,
                    stop_requested=stop_requested,
                )
            except Exception as e:
                outcome = _setup_failure_outcome(e, cycle_number, log)
            result, fresh_report, cycle_id = outcome.result, outcome.report, outcome.cycle_id
            log.info(
                "cycle_ended",
                cycle=cycle_number,
                success=fresh_report is not None,
                exited_clean=result.exited_clean,
            )

            attempts_since_report = carryover.after_attempt(
                result, fresh_report, started_at=attempt_started_at
            )
            is_throttled = result.is_rate_limited
            auto_stop = await streaks.record(
                result,
                fresh_report,
                is_throttled=is_throttled,
                attempts_since_report=attempts_since_report,
            )
            if auto_stop is not None:
                stop_reason = auto_stop
                break

            _alert_high_context(
                result, alert_manager, strategy_name=strategy.name, session_id=session_id
            )

            next_runner = own
            sleep_seconds: float
            if fallback and runner is own and is_throttled and fresh_report is None:
                next_runner = fallback
                log.warning("falling_back", harness=fallback.strategy.harness)
                sleep_seconds = _FALLBACK_SLEEP
            else:
                sleep_seconds = _next_sleep_seconds(
                    result,
                    fresh_report,
                    is_throttled=is_throttled,
                    streaks=streaks,
                    # The sign-in this cycle's harness runs on — None for harnesses that
                    # take none. Gates the rate-limit path on the harness capability,
                    # not a backend.
                    credentials=runner.agent.credentials,
                    strategy=strategy,
                    settings=settings,
                    log=log,
                )

            # Persist next wake time on both session and cycle. A setup failure wrote
            # no row: it sleeps with no wake time, so a restart retries it at once.
            wake_at = datetime.now(UTC) + timedelta(seconds=sleep_seconds)
            if cycle_id:
                await store.set_next_wake_at(session_id, cycle_id, wake_at)
            else:
                await store.mark_session_sleeping(session_id)

            # Skip sleep if we've reached our cycle limit
            if max_cycles is not None and attempts >= max_cycles:
                stop_reason = StopReason.MAX_CYCLES
                break

            log.info("sleeping", seconds=sleep_seconds, cycle=cycle_number)

            # Fresh report only: a failed cycle must not relaunch the last good
            # watcher against a stale baseline. The report is also what the sleep
            # agents need — the watcher spec lives on it — so a cycle that
            # delivered one gets them even if the harness died on teardown. That
            # watcher is the agent's only cover while it sleeps on open positions.
            trigger, summary = await sleep_between_cycles(
                report=fresh_report,
                sleep_seconds=sleep_seconds,
                cycle_id=cycle_id or "",
                deps=replace(sleep_deps, strategy=runner.strategy, harnesses=runner.roles),
                # A cap suppresses them too: the optimizer that extracts a
                # watcher's Tier-1 triggers is itself an LLM call, so on a capped
                # account the watcher polls blind all window and alerts about it.
                skip_sleep_agents=fresh_report is None or is_throttled,
            )
            carryover.after_sleep(trigger, summary)
            runner = next_runner
            # Reset role after watcher sleep — next cycle's early work
            # (reconciliation, "cycle_starting" log) should be attributed to AGENT.
            bind_contextvars(role=AgentRole.AGENT)
        else:
            # Loop condition went false: the stop was signalled, not a cap.
            stop_reason = StopReason.GRACEFUL
    except asyncio.CancelledError:
        stop_reason = StopReason.FORCE_STOP
        raise
    finally:
        await _stop_session(
            store,
            session_id,
            stop_reason,
            light_dream=sleep_deps.light_dream,
            runners=[r for r in (own, fallback) if r is not None],
            log=log,
        )


def _get_harness(
    strategy: Strategy,
    settings: Settings,
    *,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    openai_auth: OpenAIAuth | None = None,
) -> AgentHarness:
    """Create the main agent harness from config."""
    return create_harness(
        strategy.harness,
        resolved_agent_model(strategy.model, strategy.harness, settings.models),
        resolved_agent_effort(strategy.effort, strategy.harness, settings.models),
        background_tasks=background_tasks,
        credentials=credentials,
        script_class=strategy.resolved_script_class,
        script_config=strategy.config,
        native_web_search=settings.native_web_search,
        claude_api_key=settings.anthropic_api_key,
        openai_auth=openai_auth,
    )


@dataclass(frozen=True)
class _Runner:
    """What a cycle and the sleep after it run on: the strategy (as written, or as its
    fallback runs it) and the harnesses of its agent and roles. Built once per session
    loop: the custom provider holds a pooled HTTP connection, which a rebuild per cycle
    would throw away (a fresh TLS handshake every cycle)."""

    strategy: Strategy
    agent: AgentHarness
    roles: RoleHarnesses

    @classmethod
    def build(cls, strategy: Strategy, services: SessionServices) -> _Runner:
        return cls(
            strategy,
            _get_harness(
                strategy,
                services.settings,
                background_tasks=services.background_tasks,
                credentials=services.credentials,
                openai_auth=services.openai_auth,
            ),
            RoleHarnesses.build(
                strategy,
                services.settings,
                background_tasks=services.background_tasks,
                credentials=services.credentials,
                openai_auth=services.openai_auth,
            ),
        )


async def _resume_interrupted_sleep(
    deps: SleepDeps,
    wake_at: datetime,
    previous_report: CycleReport | None,
    *,
    skip_sleep_agents: bool,
) -> tuple[WatcherTriggerContext | None, WatcherSleepSummary | None]:
    """Sleep out what remains of a window a restart interrupted, before the
    resumed session's first cycle."""
    remaining = compute_sleep_from_wake_at(wake_at, deps.log)
    deps.log.info(
        "resume_sleep_remaining",
        wake_at=wake_at.isoformat(),
        remaining_seconds=remaining,
    )
    store = deps.services.store
    last_cycles = await store.list_cycles(limit=1, session_id=deps.session_id)
    last_cycle_id = last_cycles[0].id if last_cycles else ""
    if last_cycle_id:
        await store.set_next_wake_at(deps.session_id, last_cycle_id, wake_at)
    return await sleep_between_cycles(
        report=previous_report,
        sleep_seconds=remaining,
        cycle_id=last_cycle_id,
        deps=deps,
        skip_sleep_agents=skip_sleep_agents,
    )


async def reconcile_before_cycle(
    store: TrackingStore,
    brokers: Mapping[BrokerName, Broker],
    session_id: str,
    log: structlog.stdlib.BoundLogger,
    *,
    settings: Settings,
    alert_manager: AlertManager = NOOP_ALERTS,
) -> None:
    """Run a full reconciliation pass for the session, so its cycle sees fresh fills.

    Waits for a pass already running, then runs its own. A failure is logged and
    never blocks the cycle; the background loop owns alerting on sustained outages.

    ``brokers`` is expected to already be scoped to the session's markets
    (e.g. ``session_brokers.by_name``); no extra filtering is performed here.
    """
    from printer.core.reconciliation import run_reconciliation

    try:
        await run_reconciliation(
            store,
            settings,
            log,
            brokers=brokers,
            session_ids={session_id},
            # A full pass journals one-shot events (dividend payments, splits)
            # whose alert no later pass resends.
            alert_manager=alert_manager,
        )
    except Exception:
        log.warning("pre_cycle_reconciliation_failed", exc_info=True)


def _setup_failure_outcome(
    error: Exception, cycle_number: int, log: structlog.stdlib.BoundLogger
) -> CycleOutcome:
    """A run_cycle that raised, as a failed outcome with no cycle id — usually in
    setup (broker clock, DB reads), before any row was written.

    It counts toward the consecutive-failures backoff instead of crashing the
    session. Call it inside the ``except`` that caught *error*: the log's
    ``exc_info=True`` renders the exception being handled.
    """
    log.error("cycle_setup_failed", cycle=cycle_number, error=error_text(error), exc_info=True)
    return CycleOutcome(
        cycle_id=None,
        result=AgentResult(
            output="",
            exit_code=1,
            error=f"cycle setup failed: {error}",
            error_type=AgentErrorType.SETUP,
            tool_uses=0,
        ),
    )


def _alert_high_context(
    result: AgentResult, alert_manager: AlertManager, *, strategy_name: str, session_id: str
) -> None:
    """Alert when peak context nears the run's window: the one the harness reports,
    else the model table's."""
    peak_ctx = int(result.metadata.get("peak_context_tokens", 0))
    reported = result.metadata.get("context_window")
    window = int(reported) if reported else context_window_for(result.metadata.get("model", ""))
    if peak_ctx > window * HIGH_CONTEXT_ALERT_FRACTION:
        pct = round(100 * peak_ctx / window)
        alert_manager.send_nowait(
            AlertEvent.HIGH_CONTEXT_USAGE,
            "High Context Usage",
            f"Strategy: {strategy_name}\nPeak context: {peak_ctx:,} of {window:,} tokens ({pct}%)",
            severity="warning",
            session_id=session_id,
            strategy=strategy_name,
        )


def _next_sleep_seconds(
    result: AgentResult,
    fresh_report: CycleReport | None,
    *,
    is_throttled: bool,
    streaks: _CycleOutcomeTracker,
    credentials: Credentials | None,
    strategy: Strategy,
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
) -> float:
    """How long to sleep after an attempt.

    The agent's schedule from THIS cycle's report — a preserved one from an
    earlier cycle carries a stale wake_at — unless the account couldn't serve
    (the retry delay after a cap) or the attempt genuinely failed (error
    backoff).
    """
    sleep_seconds = compute_sleep_seconds(fresh_report, strategy, settings, log)
    if fresh_report is not None and not result.exited_clean:
        sleep_seconds = max(sleep_seconds, _DEGRADED_MIN_SLEEP)
    # Applies even when the report landed first: the cap outlives the
    # cycle, and the provider's retry_after is the best estimate of when
    # it lifts. Sleeping the agent's schedule instead would spend a whole
    # cycle setup rediscovering a cap we were already told about.
    if is_throttled:
        return _rate_limit_sleep_seconds(result, streaks, credentials, log)
    if fresh_report is None and streaks.consecutive_failures > 0:
        return _error_backoff_seconds(result, streaks, sleep_seconds, log)
    return sleep_seconds


def _rate_limit_sleep_seconds(
    result: AgentResult,
    streaks: _CycleOutcomeTracker,
    credentials: Credentials | None,
    log: structlog.stdlib.BoundLogger,
) -> int:
    """The retry delay when the account couldn't serve the attempt.

    Keys on whether this run's harness tracks its sign-in — a capability, not a
    harness name. Without one the delay backs off from 5 min toward 1h as the
    cap persists across cycles; with one, its credentials say how long, at most
    the same hour (the live response, not our timer, is the arbiter).
    """
    if credentials is None:
        if result.retry_after_s is not None:
            # Provider said when the cap lifts — sleep to that (plus
            # margin) instead of the blind ladder, clamped both ways
            # against bogus hints.
            sleep_seconds = min(max(int(result.retry_after_s), 0) + 30, _RATE_LIMIT_RETRY_CAP)
        else:
            sleep_seconds = int(
                exponential_backoff(
                    streaks.consecutive_rate_limits,
                    base_seconds=_RATE_LIMIT_RETRY_BASE,
                    max_seconds=_RATE_LIMIT_RETRY_CAP,
                )
            )
        log.warning(
            "rate_limit_backoff",
            consecutive_rate_limits=streaks.consecutive_rate_limits,
            sleep_seconds=sleep_seconds,
            retry_after_s=result.retry_after_s,
        )
    else:
        sleep_seconds = credentials.retry_delay(log, ceiling=_RATE_LIMIT_RETRY_CAP)
    return int(jitter(sleep_seconds))


def _error_backoff_seconds(
    result: AgentResult,
    streaks: _CycleOutcomeTracker,
    scheduled_seconds: float,
    log: structlog.stdlib.BoundLogger,
) -> int:
    """Exponential backoff on genuine errors: a fast initial retry that doubles
    each consecutive failure, capped at the normal schedule. Jitter (up to 25%)
    desynchronizes sessions that fail together."""
    backoff_seconds = exponential_backoff(
        streaks.consecutive_failures,
        base_seconds=_ERROR_RETRY_BASE,
        max_seconds=scheduled_seconds,
    )
    sleep_seconds = int(jitter(backoff_seconds))
    failing_since = streaks.failing_since
    log.warning(
        "error_backoff",
        consecutive_failures=streaks.consecutive_failures,
        nontransient_failures=streaks.nontransient_failures,
        failing_for_s=(
            int((datetime.now(UTC) - failing_since).total_seconds())
            if failing_since is not None
            else None
        ),
        sleep_seconds=sleep_seconds,
        error_type=result.error_type or "generic",
    )
    return sleep_seconds


def compute_sleep_seconds(
    report: CycleReport | None,
    strategy: Strategy,
    settings: Settings,
    log: structlog.stdlib.BoundLogger,
) -> float:
    """Compute sleep seconds.

    Priority: wake_at > wait_seconds > strategy default > global default.
    """
    wake_at_dt = report.wake_at_dt() if report is not None else None
    if wake_at_dt is not None:
        seconds = compute_sleep_from_wake_at(wake_at_dt, log)
        log.info("scheduled_wake_at", wake_at=wake_at_dt.isoformat(), seconds=seconds)
        return seconds
    if report is not None and report.wait_seconds is not None and report.wait_seconds > 0:
        log.info("structured_scheduled", seconds=report.wait_seconds)
        return report.wait_seconds
    # Omitting a schedule is documented agent behavior (and guaranteed on
    # failed cycles) — the fallback is routine, not warning-worthy.
    if strategy.default_interval_seconds is not None:
        log.info("strategy_default_fallback", seconds=strategy.default_interval_seconds)
        return strategy.default_interval_seconds
    log.info("global_default_fallback", seconds=settings.schedule.default_interval_seconds)
    return settings.schedule.default_interval_seconds


def compute_sleep_from_wake_at(
    wake_at: datetime,
    log: structlog.stdlib.BoundLogger,
    *,
    _now: datetime | None = None,
) -> int:
    """Compute sleep seconds from an absolute wake_at timestamp, rounded up so the
    session never wakes before it.

    Clamps to minimum 1 second if wake_at is in the past, and to
    _MAX_WAKE_AT_SLEEP (7 days) if too far in the future.
    """
    now = _now or datetime.now(UTC)
    delta = math.ceil((wake_at - now).total_seconds())
    if delta <= 0:
        log.warning("wake_at_in_past", wake_at=wake_at.isoformat(), delta=delta)
        return 1
    if delta > _MAX_WAKE_AT_SLEEP:
        log.warning(
            "wake_at_clamped",
            wake_at=wake_at.isoformat(),
            requested=delta,
            clamped=_MAX_WAKE_AT_SLEEP,
        )
        return _MAX_WAKE_AT_SLEEP
    return delta


async def _stop_session(
    store: TrackingStore,
    session_id: str,
    stop_reason: StopReason,
    *,
    light_dream: LightDreamSlot,
    runners: Sequence[_Runner],
    log: structlog.stdlib.BoundLogger,
) -> None:
    """Mark the session STOPPED and release its harnesses.

    Shielded from CancelledError so cleanup completes even on force-stop.
    Open orders are intentionally preserved — only cancelled when the
    session is deleted via the dashboard.
    """

    async def _cleanup_and_complete() -> None:
        # Before STOPPED: a resume must not start a second writer beside it.
        await cancel_and_gather(light_dream.task)
        await store.complete_session(session_id, SessionStatus.STOPPED, reason=stop_reason)
        log.info("session_stopped", session_id=session_id)
        # Release pooled HTTP clients (the custom provider's) — after the status
        # write so a close failure can't leave the session non-STOPPED.
        for runner in runners:
            try:
                await runner.agent.aclose()
            except Exception:
                log.warning("agent_harness_close_failed", exc_info=True)
            await runner.roles.aclose()

    try:
        await asyncio.shield(_cleanup_and_complete())
    except asyncio.CancelledError:
        log.warning("session_cleanup_interrupted")
    except Exception:
        log.exception("session_cleanup_failed")


@dataclass
class _CycleOutcomeTracker:
    """Failure and rate-limit streaks across a session, and the policy they drive.

    Terms: an attempt is a *throttle* when its account couldn't serve it
    (``is_throttled``: a rate limit, or "cap"). One that is not a throttle,
    delivered no report and wasn't a platform kill is a *genuine failure*. A
    *provider error* (``AgentResult.is_transient``) is a genuine failure the provider
    says will lift; ``nontransient_failures`` counts the rest.

    Two independent streaks. Throttles drive the retry delay for any
    harness — warn once at the streak mark, and auto-stop only once the session
    has gone without a report for longer than any usage window lasts, so a cap
    that lifts never stops it. A genuine failure warns once at 3 in a row and
    auto-stops sooner.

    A failure streak has two bounds. Provider errors lift when the provider
    recovers, so they don't count toward ``max_consecutive_failures``; every
    other failure does, whatever provider errors fall between them. Any streak
    that has gone ``max_failing_hours`` without a report stops too — an outage
    that long, or a failure the provider mislabels as retryable, needs an
    operator. A streak that reaches ``max_consecutive_failures`` with provider
    errors among them sends a critical alert instead of stopping.

    A refused credential is a genuine failure: no backoff lifts a revoked token, the
    operator has to act.

    A delivered report is never a session failure, whatever happened on teardown
    — but it says nothing about a cap, so the throttle streak follows the cap
    signal alone.

    The streak starts are persisted on the session, so a restart resumes the
    same clocks.
    """

    settings: Settings
    store: TrackingStore
    strategy_name: str
    session_id: str
    alert_manager: AlertManager
    log: structlog.stdlib.BoundLogger
    # Every genuine failure since the last report — backoff, warning, critical alert.
    consecutive_failures: int = 0
    # The subset max_consecutive_failures counts: all but provider errors.
    nontransient_failures: int = 0
    # First genuine failure since the last report — the time stop's clock.
    failing_since: datetime | None = None
    # The latest genuine failure since the last report, as one bounded line.
    failing_reason: str | None = None
    consecutive_rate_limits: int = 0
    # When the current rate-limit streak began; a report or a genuine failure ends it.
    rate_limited_since: datetime | None = None

    def _alert(
        self,
        event: AlertEvent,
        title: str,
        body: str,
        severity: Literal["critical", "warning", "info"],
    ) -> None:
        self.alert_manager.send_nowait(
            event,
            title,
            f"Strategy: {self.strategy_name}\n{body}",
            severity=severity,
            session_id=self.session_id,
            strategy=self.strategy_name,
        )

    async def record(
        self,
        result: AgentResult,
        fresh_report: CycleReport | None,
        *,
        is_throttled: bool,
        attempts_since_report: int,
    ) -> StopReason | None:
        """Fold in one attempt's outcome, persisting any streak start it moved.
        *is_throttled* says it was a throttle, which waiting gets a retry past.
        *attempts_since_report* counts the attempts since the last report, this one
        included.

        Returns why the session auto-stops — the account couldn't serve for too
        long, or it failed too often — or None to go on.
        """
        streaks = (self.rate_limited_since, self.failing_since, self.failing_reason)
        stop = self._fold(result, fresh_report, is_throttled, attempts_since_report)
        if (self.rate_limited_since, self.failing_since, self.failing_reason) != streaks:
            await self.store.set_streak_starts(
                self.session_id,
                rate_limited_since=self.rate_limited_since,
                failing_since=self.failing_since,
                failing_reason=self.failing_reason,
            )
        return stop

    def _fold(
        self,
        result: AgentResult,
        fresh_report: CycleReport | None,
        is_throttled: bool,
        attempts_since_report: int,
    ) -> StopReason | None:
        if fresh_report is not None:
            self.consecutive_failures = 0
            self.nontransient_failures = 0
            self.failing_since = None
            self.failing_reason = None
            # Progress, even when a cap followed it: the stop clock restarts.
            self.rate_limited_since = None

        if is_throttled:
            return self._record_rate_limit(result)
        if fresh_report is not None:
            self.consecutive_rate_limits = 0  # delivered without a cap — streak clear
            return None
        if result.error in NOT_OUR_FAULT_CYCLE_ERRORS:
            # A platform kill (deploy teardown, operator stop) says nothing
            # about the session's own health — advance neither streak.
            return None
        return self._record_failure(result, attempts_since_report)

    @staticmethod
    def _held_past(since: datetime, limit_hours: float, now: datetime) -> timedelta | None:
        """How long a streak started at *since* has held, once that reaches
        *limit_hours*; None before then, or when the limit is 0 (disabled)."""
        held = now - since
        return held if limit_hours and held >= timedelta(hours=limit_hours) else None

    def _record_rate_limit(self, result: AgentResult) -> StopReason | None:
        self.consecutive_rate_limits += 1
        now = datetime.now(UTC)
        if self.rate_limited_since is None:
            self.rate_limited_since = now
        # consecutive_failures stays intact — an interleaved throttle must
        # not reset a genuinely-failing session's streak toward auto-stop.
        if self.consecutive_rate_limits == _RATE_LIMIT_ALERT_STREAK:
            self._alert(
                AlertEvent.SESSION_RATE_LIMITED,
                "Session Rate-Limited",
                f"{self.consecutive_rate_limits} cycles rate-limited in a row "
                f"— continuing to retry with backoff\n"
                f"Latest: {result.error or 'usage limit'}",
                "warning",
            )

        limit_hours = self.settings.max_rate_limited_hours
        held = self._held_past(self.rate_limited_since, limit_hours, now)
        if held is None:
            return None
        self._auto_stop(
            f"Rate-limited without a report for "
            f"{format_duration(int(held.total_seconds()))} (limit: {limit_hours:g}h)",
            latest_error=result.error or "usage limit",
            rate_limited_hours=round(held.total_seconds() / 3600, 1),
            max_rate_limited_hours=limit_hours,
            consecutive_rate_limits=self.consecutive_rate_limits,
        )
        return StopReason.AUTO_STOP_RATE_LIMITS

    def _record_failure(self, result: AgentResult, attempts_since_report: int) -> StopReason | None:
        now = datetime.now(UTC)
        self.consecutive_failures += 1
        if not result.is_transient:
            self.nontransient_failures += 1
        if self.failing_since is None:
            self.failing_since = now
        # A genuine failure breaks the throttle streak.
        self.consecutive_rate_limits = 0
        self.rate_limited_since = None
        provider_errors = self.consecutive_failures - self.nontransient_failures
        latest = result.error or "unknown error"
        self.failing_reason = _failing_reason(latest)
        limit = self.settings.max_consecutive_failures  # 0 disables the count stop
        hours = self.settings.max_failing_hours  # 0 disables the time stop
        bound = f"{hours:g}h without a report" if hours else ""

        if self.consecutive_failures == 3:
            if self.nontransient_failures:
                headline = "3 cycles failed in a row — retrying with backoff"
            else:
                headline = "3 cycles failed in a row on provider errors — retrying with backoff"
                headline += f"; stops after {bound}" if bound else ""
            self._alert(
                AlertEvent.CONSECUTIVE_FAILURES,
                "Consecutive Cycle Failures",
                f"{headline}\nLatest: {latest}",
                "warning",
            )

        # Both stops before the critical alert, so one failure never sends both.
        if limit > 0 and self.nontransient_failures >= limit:
            plus = (
                f", plus {pluralize(provider_errors, 'provider error')}" if provider_errors else ""
            )
            self._auto_stop(
                f"{self.nontransient_failures} consecutive failures (limit: {limit}){plus}",
                latest_error=latest,
                consecutive_failures=self.consecutive_failures,
                nontransient_failures=self.nontransient_failures,
                transient_failures=provider_errors,
                max_consecutive_failures=limit,
            )
            return StopReason.AUTO_STOP_FAILURES

        held = self._held_past(self.failing_since, hours, now)
        if held is not None:
            # Neutral counts: the clock may have spanned cap periods too.
            self._auto_stop(
                f"Failing without a report for {format_duration(int(held.total_seconds()))} "
                f"(limit: {hours:g}h): "
                f"{pluralize(attempts_since_report, 'attempt')} since the last report, "
                f"{provider_errors} of the latest "
                f"{pluralize(self.consecutive_failures, 'failure')} on provider errors",
                latest_error=latest,
                consecutive_failures=self.consecutive_failures,
                nontransient_failures=self.nontransient_failures,
                transient_failures=provider_errors,
                failing_hours=round(held.total_seconds() / 3600, 1),
                max_failing_hours=hours,
            )
            return StopReason.AUTO_STOP_FAILURES

        if limit > 0 and self.consecutive_failures == limit:
            # The count stop didn't fire, so provider errors are among these.
            remaining = limit - self.nontransient_failures
            verb = "doesn't" if provider_errors == 1 else "don't"
            or_bound = f" or {bound}" if bound else ""
            self._alert(
                AlertEvent.CONSECUTIVE_FAILURES,
                "Session Still Failing",
                f"{self.consecutive_failures} cycles failed in a row "
                f"({pluralize(provider_errors, 'provider error')}, which {verb} count "
                f"toward the stop) — still retrying with backoff; stops after "
                f"{pluralize(remaining, 'more other failure')}{or_bound}\nLatest: {latest}",
                "critical",
            )
        return None

    def _auto_stop(self, reason: str, *, latest_error: str, **log_fields: object) -> None:
        """Log and alert a session auto-stop."""
        self.log.error("session_auto_stopped", latest_error=latest_error, **log_fields)
        self._alert(
            AlertEvent.SESSION_AUTO_STOPPED,
            "Session Auto-Stopped",
            f"{reason}\nLatest: {latest_error}",
            "critical",
        )
