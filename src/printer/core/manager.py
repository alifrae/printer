"""StrategyManager: one asyncio task per running session, and the process's
background upkeep.

The operator's entry points:

  start_strategy, resume_session   register a task running run_strategy_loop or
                                   resume_strategy_loop (orchestrator.py)
  stop_session                     set stop_requested and mark it STOPPING; the
                                   loop finishes its cycle and exits
  force_stop_session               cancel the task and wait briefly for its cleanup
  wake_session                     set its wake event, ending the sleep early
  liquidate_session                flatten a stopped session's book
  delete_session                   flatten it, then delete the session
  signal_stop_all, force_stop_all  the same stop or force-stop, for every
                                   running session
  trigger_ops_run                  one ops review now, outside the ops loop

A process shutdown runs stop_all (signal_stop_all, then a grace period), then
force_stop_all on what is left; the "Stopping and restarts" section of
orchestrator.py's docstring follows a stop and a restart through both modules.

start() launches the background loops (BackgroundLoop): shared reconciliation,
snapshots with the API-spend check, the ops monitor when enabled, DB backups,
memory sampling and, under the agent sandbox, the denial scan. shutdown() stops them.
"""

import asyncio
import contextlib
import functools
import shutil
import time
import traceback
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal, Protocol

import structlog

from printer.agents.background.ops_monitor import has_reviewable_sessions, ops_harness
from printer.agents.sleep.feed_streams import FeedStreamManager
from printer.agents.sleep.relevance import EmbeddingGate
from printer.brokers import BrokerName, SessionBrokers, uses_broker
from printer.brokers.base import Broker
from printer.config import Settings, effective_risk_limits
from printer.core.external_close import (
    CloseNotRecordedError,
    RecordedClose,
    RefusalKind,
    book_symbol,
    record_external_close,
)
from printer.core.fill_alerts import FillAlerts
from printer.core.ops_schedule import ops_schedule
from printer.core.orchestrator import resume_strategy_loop, run_strategy_loop
from printer.core.readiness import (
    SIGN_IN_COMMAND,
    SignIn,
    keys_refusal,
    model_sign_ins,
    sign_in_refusal,
    start_refusal,
)
from printer.core.services import SessionServices
from printer.core.snapshot import snapshot_portfolio, with_recorded_basis
from printer.core.strategy import (
    InvalidStrategyNameError,
    Strategy,
    StrategyFileError,
    StrategyNotFoundError,
    load_strategy,
)
from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
from printer.harnesses.custom.openai_auth import OpenAIAuth, load_openai_auth
from printer.mcp.run_context import RunContextRegistry
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.credentials import HarnessCredentials
from printer.support.documents import DocumentConverter
from printer.support.model_config import resolved_agent_model
from printer.support.ocr import OcrEngine
from printer.support.proc_memory import MemorySample, reset_peak_rss, sample_memory, to_mb
from printer.support.sandbox_denials import DenialWatch
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentHarnessType, MarketType
from printer.support.utils import (
    AGGREGATE_SESSION_ID,
    ZERO,
    dec_str,
    error_text,
    format_duration,
    generate_id,
    symbol_list_keys,
)
from printer.tracking.models import (
    LIVE_SESSION_STATUSES,
    ResumeReason,
    Session,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()

_RECONCILIATION_INTERVAL = 5.0
_RECONCILIATION_INTERVAL_IDLE = 60.0
_FULL_RECONCILIATION_INTERVAL = 300.0  # 5 minutes

_SNAPSHOT_INTERVAL = 900.0  # 15 minutes
# A broker's failure streak pages once it has both this many passes and this span.
# Fast failures run five passes in under a minute: a connectivity blip, not an outage.
_RECONCILIATION_FAILURE_THRESHOLD = 5
_RECONCILIATION_FAILURE_MIN_SPAN = 300.0

# Warn-then-critical like the disk check. At 15% headroom a small host has room for
# about two concurrent agent spawns, so it is the last actionable point.
_MEMORY_SAMPLE_SECONDS = 300.0
_DENIAL_SCAN_SECONDS = 300.0
_MEMORY_WARN_FRACTION = 0.15
_MEMORY_CRITICAL_FRACTION = 0.08

# How long a cancelled strategy task gets to unwind — harness teardown plus the
# orchestrator's finally.
_FORCE_STOP_SECONDS = 5.0


def _gb(value: int) -> str:
    return f"{value / 1e9:.1f} GB"


def _memory_pressure_body(sample: MemorySample, fraction: float, peak_rss_bytes: int | None) -> str:
    """Memory-pressure alert text: the headroom, swap in use, and Printer's own share."""
    available, ceiling = to_mb(sample.available_bytes), to_mb(sample.ceiling_bytes)
    match sample.ceiling_source:
        case "host":
            headroom = (
                f"Only {fraction:.0%} of host RAM is available ({available} of {ceiling} MB)."
            )
        case "cgroup":
            headroom = (
                f"Only {fraction:.0%} of the container's {ceiling} MB limit is available "
                f"({available} MB)."
            )
        case _:
            msg = f"No memory ceiling to report against: {sample.ceiling_source!r}"
            raise ValueError(msg)
    parts = [headroom]
    used, total = sample.swap_used_bytes, sample.swap_total_bytes
    # A cgroup with unbounded swap has no total, but swap in use still matters.
    if used is not None and (used or total):
        of_total = "" if total is None else f" of {total / 1e9:.1f}"
        parts.append(f"Swap: {used / 1e9:.1f}{of_total} GB in use.")
    if sample.rss_bytes is not None:
        printer = f"Printer: {_gb(sample.rss_bytes)} resident"
        if sample.swap_bytes:
            printer += f" + {_gb(sample.swap_bytes)} swapped"
        if peak_rss_bytes is not None:
            printer += f" (peak {_gb(peak_rss_bytes)} since the last reading)"
        parts.append(printer + ".")
    return " ".join(parts)


class McpHostProtocol(Protocol):
    """The slice of ``McpHost`` the manager reads.

    Declared structurally rather than importing ``printer.mcp.host``, which
    would pull the MCP server into the manager's import graph.
    """

    @property
    def brokers_by_name(self) -> Mapping[BrokerName, Broker]: ...

    @property
    def background_tasks(self) -> BackgroundTaskRegistry: ...

    def session_brokers(self, markets: frozenset[MarketType] | None = None) -> SessionBrokers: ...


@dataclass(frozen=True)
class LiquidationResult:
    """Outcome of liquidating a stopped session's book.

    ``cancel_failed`` is populated only when open-order cancellation fails — in
    that case positions are left untouched (closing could oversell against a
    resting order), so ``closed`` is 0.  Otherwise ``close_failed`` lists the
    symbols whose close failed and are still held, and ``closed`` counts the rest.
    From a delete it can instead list every position still held after the closes,
    an accepted close that hasn't filled included, and ``still_working`` the
    symbols of orders still open after them.
    """

    closed: int
    cancel_failed: list[str]
    close_failed: list[str]
    still_working: list[str] = field(default_factory=list)


class LiquidationInProgressError(Exception):
    """A liquidation or record-close of this session is already running."""


class StartRefusedError(ValueError):
    """A start, resume or ops run the manager refuses; the message says why."""


class BackgroundLoop:
    """Manages a single background asyncio task with graceful shutdown.

    When constructed with an *alert_manager*, unexpected task crashes also
    fire a ``BACKGROUND_TASK_CRASHED`` webhook so silent failures of
    long-lived loops (reconciliation, snapshots, ops monitor, db backup, etc.)
    become visible.
    """

    def __init__(self, alert_manager: AlertManager | None = None) -> None:
        self._task: asyncio.Task[None] | None = None
        self.shutdown: asyncio.Event = asyncio.Event()
        self._alert_manager = alert_manager

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, coro: Coroutine[None, None, None], *, name: str) -> None:
        """Start the loop if not already running."""
        if self.running:
            return
        self.shutdown.clear()
        self._task = asyncio.create_task(coro, name=name)
        self._task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        """Log and alert on unexpected task failures (ignore cancellation)."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is None:
            return
        structlog.get_logger().error(
            "background_task_died",
            task_name=task.get_name(),
            error=error_text(exc),
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        if self._alert_manager is not None:
            tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
            tb_excerpt = "".join(tb_lines).strip().splitlines()[-5:]
            # A loop dies at most once per process, so no cooldown: a second loop
            # dying within the window still reports.
            self._alert_manager.send_nowait(
                AlertEvent.BACKGROUND_TASK_CRASHED,
                f"Background task crashed: {task.get_name()}",
                f"Task: {task.get_name()}\nError: {exc}\n\n" + "\n".join(tb_excerpt),
                severity="critical",
                skip_cooldown=True,
            )

    async def ticks(self, interval: float) -> AsyncIterator[None]:
        """Yield once per *interval* until shutdown is signalled.

        Fixed-interval loops only — the ops and reconcile loops recompute their
        wait per iteration and stay inline.
        """
        while not self.shutdown.is_set():
            try:
                await asyncio.wait_for(self.shutdown.wait(), timeout=interval)
                return
            except TimeoutError:
                yield

    async def stop(self) -> None:
        """Signal shutdown, cancel, and wait for the task to finish."""
        if self._task is not None and not self._task.done():
            self.shutdown.set()
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None


@dataclass
class _FailureStreak:
    """Reconcile passes failing in a row at one broker, or (keyed None) failing
    outside any broker."""

    since: float
    passes: int = 0
    paged: bool = False


@dataclass
class StrategyEntry:
    """Tracks a running strategy and its control handles."""

    strategy_name: str
    session_id: str
    markets: frozenset[MarketType]
    task: asyncio.Task[None]
    stop_requested: asyncio.Event
    wake: asyncio.Event
    strategy: Strategy


class StrategyManager:
    """Manages strategy lifecycle — start, stop, resume.

    Designed to run inside a FastAPI event loop. Each strategy gets its own
    asyncio task and stop event, allowing individual control.
    """

    def __init__(
        self,
        settings: Settings,
        store: TrackingStore | None = None,
        run_context_registry: RunContextRegistry | None = None,
        mcp_url: str | None = None,
        *,
        credentials: HarnessCredentials,
        clear_refs_fd: int | None,
        refused_keys: Mapping[BrokerName, str],
        openai_auth: OpenAIAuth | None = None,
        claude_code: ClaudeCodeLogin | None = None,
    ) -> None:
        self._settings = settings
        self.credentials = credentials
        # Brokers that refused their keys at startup, with the check's answer. The keys
        # change only with .env and a restart, which checks again.
        self.refused_keys = dict(refused_keys)
        self._clear_refs_fd = clear_refs_fd
        self._store_ref: TrackingStore | None = store
        self._run_context_registry = run_context_registry
        self._mcp_url = mcp_url
        self._mcp_host: McpHostProtocol | None = None
        self.alert_manager = AlertManager(
            settings.alert_webhook_url.get_secret_value() if settings.alert_webhook_url else None,
            dashboard_url=settings.alert_dashboard_url,
        )
        self._fill_alerts: FillAlerts | None = None
        if settings.alert_on_fills:
            if not settings.alert_webhook_url:
                logger.warning("alert_on_fills_without_webhook", hint="set ALERT_WEBHOOK_URL")
            else:
                self._fill_alerts = FillAlerts(self.alert_manager)
        # The one OpenAI auth every custom_openai run in this process signs with.
        self.openai_auth = openai_auth or load_openai_auth(settings, self.alert_manager)
        # Asked from source, where a Claude run with no token or key uses Claude Code's.
        self.claude_code = claude_code or ClaudeCodeLogin()
        # One converter, so fetched documents and OCR'd images share its worker slots,
        # and one OCR engine, so the feed streams and the MCP host's Truth Social
        # client share its cache.
        self.documents = DocumentConverter(settings)
        self.ocr_engine = OcrEngine(self.documents)
        self.feed_streams = FeedStreamManager(
            settings, ocr=self.ocr_engine, alerts=self.alert_manager
        )
        self.embedding_gate = EmbeddingGate()
        self._entries: dict[str, StrategyEntry] = {}  # strategy_name -> entry
        self._starting: set[str] = set()  # guards against concurrent start_strategy calls
        # The liquidation or record-close writing each session's book. A second
        # liquidation would re-read the unbooked book and send duplicate closes.
        self._book_writes: dict[str, str] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._reconcile_loop = BackgroundLoop(self.alert_manager)
        self._last_full_recon: float = 0.0
        self._snapshot_loop = BackgroundLoop(self.alert_manager)
        self._ops_loop = BackgroundLoop(self.alert_manager)
        self._backup_loop = BackgroundLoop(self.alert_manager)
        self._memory_loop = BackgroundLoop(self.alert_manager)
        self._denial_loop = BackgroundLoop(self.alert_manager)
        # Process start counts as a peak reset, and the container's OOM-kill
        # counter starts at 0 with it, so the first sample is judged like any other.
        self._peak_reset_ok = True
        self._peak_reset_warned = False
        self._oom_kills_seen = 0
        # The UTC midnight whose spend crossing was last logged.
        self._api_spend_logged_for: datetime | None = None
        self._manual_ops_task: asyncio.Task[None] | None = None
        self._ops_lock: asyncio.Lock = asyncio.Lock()
        self._log = logger.bind(component="manager")

    @property
    def _store(self) -> TrackingStore:
        if self._store_ref is None:
            raise RuntimeError("TrackingStore not initialized — call set_store() first")
        return self._store_ref

    def set_store(self, store: TrackingStore) -> None:
        """Set the tracking store (called once during app lifespan)."""
        self._store_ref = store
        if self._fill_alerts is not None:
            store.virtual_book.on_fill(self._fill_alerts.add)

    def configure_mcp(
        self,
        registry: RunContextRegistry,
        url: str,
        *,
        host: McpHostProtocol | None = None,
    ) -> None:
        """Wire run-context registry, URL, and host (called once during app lifespan)."""
        self._run_context_registry = registry
        self._mcp_url = url
        self._mcp_host = host

    def start(self) -> None:
        """Start the background loops the module docstring lists.

        Called once during app lifespan after store and MCP are wired.
        """
        self._start_reconciliation()
        self._start_snapshot_loop()
        self._start_ops_loop()
        self._start_backup_loop()
        self._start_memory_loop()
        # Off the boot path: a sign-in's proof refresh never holds /healthz.
        self.openai_auth.start()
        if self._settings.agent_sandbox:
            self._denial_loop.start(self._shared_denial_loop(), name="sandbox-denials")

    async def shutdown(self) -> None:
        """Stop background loops and close cached clients.

        Called once during app shutdown, after all strategies have been stopped.
        """
        await self._stop_reconciliation()
        await self._stop_snapshot_loop()
        await self._stop_ops_loop()
        await self._backup_loop.stop()
        await self._memory_loop.stop()
        await self._denial_loop.stop()
        await self.feed_streams.shutdown()
        self.embedding_gate.close()
        await self.openai_auth.aclose()
        if self._fill_alerts is not None:
            self._fill_alerts.flush()
        await self.alert_manager.close()

    async def model_sign_ins(self, *, fresh: bool = False) -> dict[AgentHarnessType, SignIn]:
        """Each model harness that signs in, or may, with how (``model_sign_ins``)."""
        return await model_sign_ins(
            self._settings, self.credentials, self.openai_auth, self.claude_code, fresh=fresh
        )

    def _load_runnable(self, name: str) -> Strategy:
        """Load strategy *name* for the trading mode, refusing (StartRefusedError) one
        this instance can't run (``start_refusal``)."""
        strategy = load_strategy(name, trading_mode=self._settings.trading_mode)
        if refusal := start_refusal(self._settings, strategy):
            raise StartRefusedError(f"Strategy '{strategy.name}' can't run. {refusal}")
        return strategy

    async def start_strategy(self, name: str, *, max_cycles: int | None = None) -> str:
        """Load a strategy by name and start a new session.

        Returns the session_id. Raises StartRefusedError when refused (the message says
        why), StrategyNotFoundError when its YAML isn't found, and ValueError when it
        doesn't load (a missing base included).
        """
        self._reap_done_tasks()

        if name in self._entries or name in self._starting:
            msg = f"Strategy '{name}' is already running"
            raise StartRefusedError(msg)

        # Claimed before the first await, so a second call can't pass the check above.
        self._starting.add(name)
        try:
            strategy = self._load_runnable(name)
            # A fresh start only: a resume (at boot too) runs as before, and fails as before.
            signed_in = await self.model_sign_ins(fresh=True)
            if refusal := keys_refusal(strategy, self.refused_keys) or sign_in_refusal(
                self._settings, strategy, signed_in
            ):
                raise StartRefusedError(f"Strategy '{strategy.name}' can't start. {refusal}")

            session_id = generate_id()
            # Create session in store before spawning task so it's immediately
            # visible (e.g. for dashboard redirect after start).
            await self._store.create_session(
                session_id,
                strategy.name,
                strategy.harness,
                resolved_agent_model(strategy.model, strategy.harness, self._settings.models),
                market=strategy.market_types,
            )

            conflict = symbol_list_keys(
                effective_risk_limits(self._settings, strategy).allowed_symbols
            ) & symbol_list_keys(self._settings.portfolio_risk.restricted_symbols)
            if conflict:
                self._log.warning(
                    "allowed_symbols_overlap_restricted",
                    strategy=strategy.name,
                    session_id=session_id,
                    symbols=sorted(conflict),
                    hint=(
                        "the strategy allowlist names account-restricted symbol(s) — "
                        "every order in them will be rejected; prune the allowlist"
                    ),
                )

            self._register_task(
                name,
                session_id,
                strategy.market_types,
                strategy,
                lambda stop_requested, wake: run_strategy_loop(
                    strategy,
                    self._session_services(),
                    stop_requested,
                    session_id=session_id,
                    session_brokers=self._session_brokers_for(strategy.market_types),
                    max_cycles=max_cycles,
                    wake=wake,
                ),
            )
        finally:
            self._starting.discard(name)
        self._log.info("strategy_started", strategy=name, session_id=session_id)
        return session_id

    async def _signal_stop(self, entry: StrategyEntry) -> None:
        """Signal a strategy entry to stop and mark session as STOPPING."""
        entry.stop_requested.set()
        await self._store.mark_session_stopping(entry.session_id)
        self._log.info("stop_requested", strategy=entry.strategy_name, session_id=entry.session_id)

    async def _try_stop_orphaned_session(self, session_id: str, event: str) -> bool:
        """Mark a non-terminal session STOPPED if it's not managed by this process."""
        session = await self._store.get_session(session_id)
        if session is not None and session.status in LIVE_SESSION_STATUSES:
            await self._store.complete_session(
                session_id, SessionStatus.STOPPED, reason=StopReason.ORPHANED
            )
            self._log.info(event, strategy=session.strategy_name, session_id=session_id)
            return True
        return False

    async def stop_session(self, session_id: str) -> bool:
        """Signal stop by session_id. Returns True if found."""
        self._reap_done_tasks()

        entry = self._find_entry_by_session(session_id)
        if entry is not None:
            await self._signal_stop(entry)
            return True

        return await self._try_stop_orphaned_session(session_id, "session_stopped_from_db")

    async def force_stop_session(self, session_id: str) -> bool:
        """Force-stop a session by cancelling its task immediately.

        Waits ``_FORCE_STOP_SECONDS`` for the orchestrator's finally block to run
        and mark the session STOPPED, so the dashboard reflects the correct state
        immediately.

        If the session is not managed by this process (e.g. after a restart),
        falls back to marking it STOPPED directly in the database.
        """
        self._reap_done_tasks()

        entry = self._find_entry_by_session(session_id)
        if entry is not None:
            entry.task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(entry.task), timeout=_FORCE_STOP_SECONDS)
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                # We cancelled entry.task above, so the shield re-raising its
                # CancelledError is the expected path. If entry.task is still
                # running, this cancellation is our own caller's — propagate it
                # rather than reporting a force-stop we didn't finish.
                if not entry.task.cancelled():
                    raise
            except Exception:
                self._log.warning(
                    "force_stop_cleanup_error",
                    session_id=session_id,
                    exc_info=True,
                )
            self._drop_entry(entry)
            self._log.info(
                "session_force_stopped",
                strategy=entry.strategy_name,
                session_id=session_id,
            )
            return True

        return await self._try_stop_orphaned_session(session_id, "session_force_stopped_from_db")

    async def resume_session(self, session_id: str, *, auto_resume: bool = False) -> str:
        """Resume a stopped session.

        Returns the session_id. Raises StartRefusedError when refused (the message says
        why), its stored name invalid or its strategy file missing or failing to load
        included: its YAML, shape or name, a base it extends, or a field or value the
        strategy schema refuses.

        When *auto_resume* is True (app restart), honors remaining sleep time
        from the session's ``next_wake_at``. Manual resumes always start immediately.
        """
        self._reap_done_tasks()

        session = await self._store.get_session(session_id)
        if session is None:
            msg = f"Session '{session_id}' not found"
            raise StartRefusedError(msg)
        if session.status != SessionStatus.STOPPED:
            msg = f"Session '{session_id}' is not stopped (status: {session.status})"
            raise StartRefusedError(msg)
        if running := self._book_writes.get(session_id):
            msg = f"Session '{session_id}' has a {running} in progress"
            raise StartRefusedError(msg)

        strategy_name = session.strategy_name
        if strategy_name in self._entries or strategy_name in self._starting:
            msg = f"Strategy '{strategy_name}' is already running"
            raise StartRefusedError(msg)

        # On auto-resume, honor remaining sleep if wake time is still in the future.
        # session.next_wake_at survives reap_stale_sessions and is read here before
        # reopen_session clears it.
        initial_sleep_wake_at: datetime | None = None
        if (
            auto_resume
            and session.next_wake_at is not None
            and session.next_wake_at > datetime.now(UTC)
        ):
            initial_sleep_wake_at = session.next_wake_at

        # Guard against concurrent resume calls — the awaits below yield to
        # the event loop, so without this a second call could pass the check above.
        self._starting.add(strategy_name)
        try:
            try:
                strategy = self._load_runnable(strategy_name)
            except StrategyNotFoundError:
                msg = f"Strategy '{strategy_name}' can't run. Its strategy file wasn't found."
                raise StartRefusedError(msg) from None
            # A name stored before names were limited to what a lookup takes literally, or
            # a file, or a base, that doesn't load: a field the strategy no longer takes
            # is likeliest, after an upgrade.
            except (InvalidStrategyNameError, StrategyFileError) as unloadable:
                raise StartRefusedError(str(unloadable)) from None

            self._register_task(
                strategy_name,
                session_id,
                strategy.market_types,
                strategy,
                lambda stop_requested, wake: resume_strategy_loop(
                    strategy,
                    self._session_services(),
                    stop_requested,
                    session,
                    session_brokers=self._session_brokers_for(strategy.market_types),
                    wake=wake,
                    initial_sleep_wake_at=initial_sleep_wake_at,
                    resume_reason=(
                        ResumeReason.AUTO_RESUME_BOOT if auto_resume else ResumeReason.OPERATOR
                    ),
                ),
            )
        finally:
            self._starting.discard(strategy_name)
        self._log.info("strategy_resumed", strategy=strategy_name, session_id=session_id)
        return session_id

    async def liquidate_session(self, session_id: str) -> LiquidationResult | None:
        """Flatten a stopped session's book without deleting it.

        Cancels the session's open orders, then closes every open position via
        the symbol-routed broker (operator teardown — risk checks bypassed),
        tagging each close so the follow-up reconciliation records it (and any
        fill) back into the virtual book, and snapshots the result.  The session
        stays STOPPED and resumable with intact history.

        Returns the outcome, or None if the session isn't found or isn't stopped.
        Raises :class:`LiquidationInProgressError` while another liquidation of
        the session is running.
        """
        with self._claim_book(session_id, "liquidation"):
            return await self._liquidate(session_id, final_snapshot=True)

    async def record_external_close(
        self,
        session_id: str,
        symbol: str,
        price: Decimal,
        *,
        qty: Decimal | None = None,
        fee: Decimal = ZERO,
        note: str | None = None,
    ) -> RecordedClose:
        """Record that a stopped session's *symbol* position, or *qty* of it, was
        closed outside Printer at *price*, charged *fee* (see
        :mod:`printer.core.external_close`).

        Writes the book and its settlement journal only; nothing goes to a broker.
        Holds the liquidation claim, so it can't run beside a liquidation of the
        session. Raises :class:`CloseNotRecordedError` for a missing or trading session
        (and the cases ``record_external_close`` refuses), and
        :class:`LiquidationInProgressError` while a liquidation runs.
        """
        with self._claim_book(session_id, "record-close"):
            session = await self._store.get_session(session_id)
            if session is None:
                raise CloseNotRecordedError("Session not found", RefusalKind.NOT_FOUND)
            self._reap_done_tasks()
            # A registered entry is a resume whose loop hasn't reopened the session yet.
            if (
                session.status != SessionStatus.STOPPED
                or self._find_entry_by_session(session_id) is not None
            ):
                msg = (
                    f"Session {session_id} isn't stopped: stop it first, so its agent "
                    "can't trade the position meanwhile"
                )
                raise CloseNotRecordedError(msg, RefusalKind.CONFLICT)
            return await record_external_close(
                self._store, session_id, book_symbol(symbol), price, qty=qty, fee=fee, note=note
            )

    @contextlib.contextmanager
    def _claim_book(self, session_id: str, action: str) -> Iterator[None]:
        if running := self._book_writes.get(session_id):
            msg = f"A {running} of session {session_id} is already in progress"
            raise LiquidationInProgressError(msg)
        self._book_writes[session_id] = action
        try:
            yield
        finally:
            del self._book_writes[session_id]

    async def _liquidate(
        self, session_id: str, *, final_snapshot: bool
    ) -> LiquidationResult | None:
        from printer.core.reconciliation import run_reconciliation
        from printer.core.teardown import cancel_session_orders, close_session_positions

        session = await self._store.get_session(session_id)
        self._reap_done_tasks()
        # A registered entry is a resume whose loop hasn't reopened the session yet.
        if (
            session is None
            or session.status != SessionStatus.STOPPED
            or self._find_entry_by_session(session_id) is not None
        ):
            return None

        log = self._log.bind(component="liquidate", session_id=session_id)
        vbook = self._store.virtual_book
        brokers = self._get_reconcile_brokers()

        async def reconcile(*, full: bool, failed_event: str) -> None:
            # Best-effort bookkeeping: an outage is logged and left to the
            # background loop rather than failing the whole operation.
            try:
                await run_reconciliation(
                    self._store,
                    self._settings,
                    log,
                    brokers=brokers,
                    session_ids={session_id},
                    full=full,
                    alert_manager=self.alert_manager,
                )
            except Exception:
                log.warning(failed_event, exc_info=True)

        # Pull resting orders before closing so they can't oversell. If cancels
        # fail, leave positions untouched — closing would race the open order.
        open_orders = await vbook.get_session_orders(session_id, open_only=True)
        if open_orders:
            cancel_failed = await cancel_session_orders(open_orders, brokers, vbook)
            if cancel_failed:
                log.warning("liquidate_cancel_orders_failed", symbols=cancel_failed)
                return LiquidationResult(closed=0, cancel_failed=cancel_failed, close_failed=[])

            # Book any fill that raced a cancel before sizing the closes from the book.
            await reconcile(full=False, failed_event="liquidate_pre_close_reconcile_failed")

        positions = await vbook.get_positions(session_id)
        close_failed: list[str] = []
        if positions:
            close_failed = await close_session_positions(session, positions, brokers, vbook)

            # Record the tagged closes' fills so the session reads flat immediately.
            # Runs even if every close failed: one may have failed because its market
            # settled, which this books.
            await reconcile(full=True, failed_event="liquidate_reconcile_failed")
            if close_failed:
                still_held = {p.symbol for p in await vbook.get_positions(session_id)}
                close_failed = [s for s in close_failed if s in still_held]
        if final_snapshot:
            await self._snapshot_stopped(session, log, final_exit=bool(positions))

        closed = len(positions) - len(close_failed)
        log.info(
            "session_liquidated",
            strategy=session.strategy_name,
            closed=closed,
            close_failed=close_failed,
        )
        return LiquidationResult(closed=closed, cancel_failed=[], close_failed=close_failed)

    async def delete_session(self, session_id: str) -> LiquidationResult | None:
        """Flatten a stopped session, then delete it and all its data.

        Deleting wipes the session's orders, fills, and positions, so the book
        has to be flat first — otherwise a live broker position is left with no
        ledger row anywhere. Runs the same teardown as :meth:`liquidate_session`,
        then re-reads the book and deletes only if it holds no position and no
        open order.

        Returns None if the session isn't found, isn't stopped, or stopped being
        stopped while the teardown ran. Otherwise the teardown outcome: a
        non-empty ``cancel_failed``, ``close_failed`` or ``still_working`` means
        nothing was deleted.
        Raises :class:`LiquidationInProgressError` like :meth:`liquidate_session`.
        """
        # Held through the delete so a resume can't slip in after the teardown.
        with self._claim_book(session_id, "liquidation"):
            # The rows are deleted below, so a final snapshot would be thrown away.
            result = await self._liquidate(session_id, final_snapshot=False)
            if result is None or result.cancel_failed or result.close_failed:
                return result

            # liquidate_session reports whether close_position *raised*, not whether
            # it filled. An accepted-but-unfilled market order — outside RTH, or an
            # illiquid option — looks identical to success. Since deleting wipes the
            # rows that record the position, confirm it's really gone first.
            remaining = await self._store.virtual_book.get_positions(session_id)
            if remaining:
                symbols = sorted(p.symbol for p in remaining)
                self._log.warning(
                    "delete_blocked_position_still_open", session_id=session_id, symbols=symbols
                )
                return replace(result, close_failed=symbols)
            # A cancel that hasn't shown as ended could still fill: keep its session.
            working = await self._store.virtual_book.get_session_orders(session_id, open_only=True)
            if working:
                symbols = sorted({o.symbol for o in working})
                self._log.warning(
                    "delete_blocked_order_still_open", session_id=session_id, symbols=symbols
                )
                return replace(result, still_working=symbols)

            # The store re-checks that the session is still stopped.
            if not await self._store.delete_session(session_id):
                return None
        self._log.info("session_deleted", session_id=session_id, closed=result.closed)
        return result

    async def wake_session(self, session_id: str) -> bool:
        """Wake a sleeping session early, triggering the next cycle.

        Returns True if the session was found and signaled.
        """
        self._reap_done_tasks()

        entry = self._find_entry_by_session(session_id)
        if entry is None:
            return False
        entry.wake.set()
        self._log.info(
            "wake_requested",
            strategy=entry.strategy_name,
            session_id=session_id,
        )
        return True

    async def signal_stop_all(self) -> None:
        """Signal all running strategies to stop (returns immediately)."""
        self._log.info("signalling_stop_all", count=len(self._entries))
        for entry in list(self._entries.values()):
            if entry.task.done():
                continue
            await self._signal_stop(entry)

    async def stop_all(self, *, timeout: float) -> bool:
        """Signal all strategies to stop and wait up to *timeout* for their tasks.

        Returns False if any task is still running, leaving its entry in place
        for :meth:`force_stop_all` to cancel.
        """
        entries = list(self._entries.values())
        await self.signal_stop_all()

        tasks = [entry.task for entry in entries if not entry.task.done()]
        if tasks:
            # wait, not wait_for — cancelling here would put the teardown on top
            # of the timeout, spending the caller's remaining shutdown budget.
            _done, pending = await asyncio.wait(tasks, timeout=timeout)
            if pending:
                self._log.warning(
                    "graceful_stop_timed_out", still_pending=len(pending), timeout=timeout
                )
                return False

        for entry in entries:
            self._drop_entry(entry)
        self._log.info("all_stopped")
        return True

    async def force_stop_all(self) -> None:
        """Force-cancel all running strategy tasks.

        Cancels each task (propagating CancelledError to harnesses which
        terminate subprocesses) and waits up to ``_FORCE_STOP_SECONDS`` for cleanup.
        """
        entries = list(self._entries.values())
        self._log.info("force_stopping_all", count=len(entries))
        tasks = [e.task for e in entries]
        for task in tasks:
            task.cancel()
        if tasks:
            _done, pending = await asyncio.wait(tasks, timeout=_FORCE_STOP_SECONDS)
            if pending:
                self._log.warning("force_stop_incomplete", still_pending=len(pending))
        # Only the entries cancelled here: a start during the wait registered its own.
        for entry in entries:
            self._drop_entry(entry)
        self._log.info("all_force_stopped")

    def list_active(self) -> list[StrategyEntry]:
        """Return currently active strategy entries."""
        self._reap_done_tasks()
        return list(self._entries.values())

    def _find_entry_by_session(self, session_id: str) -> StrategyEntry | None:
        """Find a strategy entry by its session_id."""
        return next((e for e in self._entries.values() if e.session_id == session_id), None)

    def _drop_entry(self, entry: StrategyEntry) -> None:
        """Forget *entry*, unless a newer same-name entry has replaced it."""
        if self._entries.get(entry.strategy_name) is entry:
            del self._entries[entry.strategy_name]

    def _register_task(
        self,
        strategy_name: str,
        session_id: str,
        markets: frozenset[MarketType],
        strategy: Strategy,
        coro_factory: Callable[[asyncio.Event, asyncio.Event], Coroutine[None, None, None]],
    ) -> None:
        """Create an asyncio task, wire up the done callback, and store the entry."""
        stop_requested = asyncio.Event()
        wake = asyncio.Event()
        task = asyncio.create_task(
            coro_factory(stop_requested, wake),
            name=f"strategy-{strategy_name}",
        )
        entry = StrategyEntry(
            strategy_name=strategy_name,
            session_id=session_id,
            markets=markets,
            task=task,
            stop_requested=stop_requested,
            wake=wake,
            strategy=strategy,
        )
        # Bound to its own entry: a force-stopped task can finish after a newer
        # session of the same strategy has registered.
        task.add_done_callback(functools.partial(self._on_task_done, entry))
        self._entries[strategy_name] = entry

    def _schedule_session_cleanup(self, entry: StrategyEntry, reason: StopReason) -> None:
        """Schedule async cleanup for a finished strategy task."""
        current = self._find_entry_by_session(entry.session_id)
        if current is not None and current is not entry:
            return  # the same session was resumed under a new task
        loop = asyncio.get_running_loop()
        t = loop.create_task(self._mark_session_stopped(entry.session_id, reason))
        self._cleanup_tasks.add(t)
        t.add_done_callback(self._cleanup_tasks.discard)

    def _on_task_done(self, entry: StrategyEntry, task: asyncio.Task[None]) -> None:
        """Callback fired immediately when a strategy task finishes.

        Marks the session STOPPED when its task was cancelled or raised. A task
        that returned ran its own cleanup and is left alone, even if that cleanup
        failed.
        """
        if task.cancelled():
            self._schedule_session_cleanup(entry, StopReason.FORCE_STOP)
            return
        exc = task.exception()
        if exc is not None:
            self._log.error(
                "strategy_task_failed",
                strategy=entry.strategy_name,
                session_id=entry.session_id,
                error=error_text(exc),
                exc_info=exc,
            )
            self.alert_manager.send_nowait(
                AlertEvent.SESSION_CRASHED,
                "Session Crashed",
                f"Strategy: {entry.strategy_name}\nError: {exc}",
                severity="critical",
                session_id=entry.session_id,
                strategy=entry.strategy_name,
            )
            self._schedule_session_cleanup(entry, StopReason.CRASH)

    async def _mark_session_stopped(self, session_id: str, reason: StopReason) -> None:
        """Mark a session as stopped — used by _on_task_done callback."""
        try:
            await self._store.complete_session(session_id, SessionStatus.STOPPED, reason=reason)
        except Exception:
            self._log.exception(
                "failed_to_mark_session_stopped",
                session_id=session_id,
            )

    def _start_reconciliation(self) -> None:
        """Start the shared background reconciliation loop if not already running."""
        self._reconcile_loop.start(self._shared_reconciliation_loop(), name="shared-reconcile")

    async def _stop_reconciliation(self) -> None:
        """Stop the shared background reconciliation loop."""
        await self._reconcile_loop.stop()

    # ------------------------------------------------------------------
    # Background portfolio snapshots
    # ------------------------------------------------------------------

    def _start_snapshot_loop(self) -> None:
        """Start the shared background snapshot loop if not already running."""
        self._snapshot_loop.start(self._shared_snapshot_loop(), name="shared-snapshot")

    async def _stop_snapshot_loop(self) -> None:
        """Stop the shared background snapshot loop."""
        await self._snapshot_loop.stop()

    async def _shared_snapshot_loop(self) -> None:
        """Background loop that takes portfolio snapshots for all sessions, then
        checks the day's billed API spend."""
        log = self._log.bind(component="shared_snapshot")
        interval = _SNAPSHOT_INTERVAL

        async for _ in self._snapshot_loop.ticks(interval):
            # 1. Snapshot active (running/sleeping) entries
            active = [e for e in self._entries.values() if not e.task.done()]
            active_session_ids = {e.session_id for e in active}

            if active:
                results = await asyncio.gather(
                    *(
                        self._snapshot_session(e.session_id, e.strategy, e.markets, log)
                        for e in active
                    ),
                    return_exceptions=True,
                )
                for entry, result in zip(active, results, strict=True):
                    if isinstance(result, Exception):
                        log.warning(
                            "background_snapshot_error",
                            strategy=entry.strategy_name,
                            session_id=entry.session_id,
                            error=error_text(result),
                        )

            # 2. Snapshot stopped sessions that still have open positions
            await self._snapshot_stopped_sessions(active_session_ids, log)

            # 3. Generate aggregate equity snapshot
            await self._snapshot_aggregate(log)

            await self._check_api_spend()

    async def _snapshot_session(
        self,
        session_id: str,
        strategy: Strategy,
        markets: frozenset[MarketType],
        log: structlog.stdlib.BoundLogger,
        *,
        price_flat_book: bool = True,
    ) -> None:
        """Take a portfolio snapshot for a single session."""
        vbook = self._store.virtual_book
        positions = await vbook.get_positions(session_id)
        realized_pnl = await vbook.get_total_realized_pnl(session_id)

        if not positions and realized_pnl == ZERO:
            return

        cached_brokers = self._get_reconcile_brokers()
        # Filter the cached broker map to those the strategy's markets use.
        brokers_for_snapshot = {
            name: broker for name, broker in cached_brokers.items() if uses_broker(name, markets)
        }

        await snapshot_portfolio(
            self._settings,
            self._store,
            strategy,
            markets,
            log.bind(strategy=strategy.name, session_id=session_id),
            session_id=session_id,
            brokers=brokers_for_snapshot,
            positions=positions,
            realized_pnl=realized_pnl,
            # A stopped book holding nothing has no benchmark exposure: an
            # unpriced row keeps its benchmark leg from stretching across the stop.
            price_benchmark=price_flat_book or bool(positions),
        )

    async def _snapshot_stopped_sessions(
        self,
        active_session_ids: set[str],
        log: structlog.stdlib.BoundLogger,
    ) -> None:
        """Snapshot stopped sessions still holding positions or whose book moved."""
        candidates = await self._store.get_sessions_needing_snapshot() - active_session_ids
        for session in await self._store.get_sessions_bulk(list(candidates)):
            await self._snapshot_stopped(session, log)

    async def _snapshot_stopped(
        self, session: Session, log: structlog.stdlib.BoundLogger, *, final_exit: bool = False
    ) -> None:
        """Snapshot a stopped session on the capital and benchmark it last recorded.

        Its strategy's YAML may since have been edited for a newer session of
        the same name. A flat book's snapshot carries no benchmark price unless
        it is the *final_exit* of a liquidation, which closes an exposed
        stretch. Best-effort: failures are logged, never raised.
        """
        try:
            strategy = await with_recorded_basis(
                self._store,
                load_strategy(session.strategy_name, trading_mode=self._settings.trading_mode),
                session.id,
            )
            await self._snapshot_session(
                session.id, strategy, session.market_types, log, price_flat_book=final_exit
            )
        except Exception:
            log.warning("stopped_session_snapshot_error", session_id=session.id, exc_info=True)

    async def _snapshot_aggregate(
        self,
        log: structlog.stdlib.BoundLogger,
    ) -> None:
        """Store aggregate equity snapshot across all non-deleted sessions."""
        try:
            aggregate = await self._store.get_aggregate_equity()
            if aggregate is None:
                return
            await self._store.log_portfolio_snapshot(
                cycle_id=None,
                equity=aggregate.equity,
                buying_power=ZERO,
                cash=ZERO,
                total_pnl=aggregate.total_pnl,
                session_id=AGGREGATE_SESSION_ID,
            )
        except Exception:
            log.warning("aggregate_snapshot_failed", exc_info=True)

    async def _check_api_spend(self) -> None:
        """Alert, at most once per UTC day, when the spend of runs billed to an API key
        since midnight reaches the threshold."""
        threshold = self._settings.daily_api_spend_alert_usd
        if threshold is None:
            return
        log = self._log.bind(component="api_spend")
        now = datetime.now(UTC)
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            spent = await self._store.billed_cost_since(midnight)
        except Exception:
            log.warning("api_spend_check_failed", exc_info=True)
            return
        if spent < threshold:
            return
        if self._api_spend_logged_for != midnight:
            self._api_spend_logged_for = midnight
            log.warning("api_spend_high", spent_usd=str(spent), threshold_usd=str(threshold))
        # Every tick, so an undelivered alert retries; the cooldown keeps it to one a day.
        self.alert_manager.send_nowait(
            AlertEvent.API_SPEND_HIGH,
            "API spend high",
            f"Billed API spend since 00:00 UTC is ${spent:.2f}, at or past the "
            f"${dec_str(threshold)} daily alert threshold.",
            cooldown_until=midnight + timedelta(days=1),
        )

    # ------------------------------------------------------------------
    # Background ops monitor
    # ------------------------------------------------------------------

    def _start_ops_loop(self) -> None:
        """Start the ops monitor background loop if enabled and not already running."""
        if not self._settings.ops_monitor_enabled:
            return
        self._ops_loop.start(self._shared_ops_loop(), name="shared-ops-monitor")

    async def _stop_ops_loop(self) -> None:
        """Stop the ops monitor background loop."""
        await self._ops_loop.stop()
        if self._manual_ops_task is not None and not self._manual_ops_task.done():
            self._manual_ops_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._manual_ops_task
            self._manual_ops_task = None
        await self._store.cancel_running_ops_runs()

    async def _next_ops_wait(
        self, interval: float, log: structlog.stdlib.BoundLogger, event: str
    ) -> float:
        """Seconds to wait before the next ops review attempt."""
        schedule = ops_schedule(await self._store.get_recent_ops_run_attempts(), interval)
        log.info(
            event,
            interval_seconds=round(interval),
            wait_seconds=round(schedule.wait_seconds),
            last_attempt=schedule.last_attempt,
            last_status=schedule.last_status,
            consecutive_failures=schedule.consecutive_failures,
        )
        return schedule.wait_seconds

    async def _ops_harness(self, *, scheduled: bool) -> AgentHarnessType | None:
        """The harness the ops monitor runs on now (``ops_harness``)."""
        return ops_harness(self._settings, await self.model_sign_ins(), scheduled=scheduled)

    async def _ops_review(
        self,
        harness: AgentHarnessType,
        registry: RunContextRegistry,
        mcp_url: str,
        log: structlog.stdlib.BoundLogger,
    ) -> None:
        """Run one ops review on *harness*, serialized against any other in flight."""
        from printer.agents.background.ops_monitor import maybe_ops_review

        async with self._ops_lock:
            await maybe_ops_review(
                store=self._store,
                settings=self._settings,
                alert_manager=self.alert_manager,
                run_context_registry=registry,
                mcp_http_url=mcp_url,
                log=log,
                harness=harness,
                background_tasks=self._background_tasks(),
                credentials=self.credentials,
                openai_auth=self.openai_auth,
            )

    async def _shared_ops_loop(self) -> None:
        """Background loop that periodically runs ops analysis, skipping a run while no
        session was live in the window it would review, or with no sign-in a scheduled
        review may run on (``ops_harness``). Manual runs aren't gated on sessions."""
        log = self._log.bind(component="ops_monitor")
        interval = self._settings.ops_monitor_interval_hours * 3600.0

        # On restart, resume from where we left off instead of waiting a full interval.
        wait = await self._next_ops_wait(interval, log, "ops_loop_started")

        while not self._ops_loop.shutdown.is_set():
            try:
                await asyncio.wait_for(self._ops_loop.shutdown.wait(), timeout=wait)
                break  # shutdown was set
            except TimeoutError:
                pass

            log.info("ops_loop_woke")

            if self._run_context_registry is None or self._mcp_url is None:
                log.warning("ops_skipped", reason="MCP not configured")
                wait = interval
                continue
            try:
                if not await has_reviewable_sessions(self._store):
                    log.info("ops_skipped", reason="no_live_sessions")
                    wait = interval
                    continue
                harness = await self._ops_harness(scheduled=True)
                if harness is None:
                    log.info("ops_skipped", reason="no_model_sign_in")
                    wait = interval
                    continue
                await self._ops_review(harness, self._run_context_registry, self._mcp_url, log)
            except Exception:
                log.warning("ops_review_error", exc_info=True)
            wait = await self._next_ops_wait(interval, log, "ops_loop_scheduled")

    async def trigger_ops_run(self) -> bool:
        """Manually trigger an ops review in the background.

        Returns True if a run was started. Returns False if one is already in progress.
        Raises StartRefusedError when no model is signed in to run it on.
        """
        harness = await self._ops_harness(scheduled=False)
        if harness is None:
            raise StartRefusedError(
                f"No model is signed in for the ops monitor to run on: run {SIGN_IN_COMMAND}."
            )
        if self._manual_ops_task is not None and not self._manual_ops_task.done():
            return False
        if self._ops_lock.locked():
            return False
        self._manual_ops_task = asyncio.create_task(
            self._run_ops_once(harness), name="manual-ops-review"
        )
        return True

    async def _run_ops_once(self, harness: AgentHarnessType) -> None:
        """Run a single ops review on *harness* (used by manual trigger)."""
        log = self._log.bind(component="ops_monitor", triggered="manual")
        if self._run_context_registry is None or self._mcp_url is None:
            log.warning("ops_skipped", reason="MCP not configured")
            return
        try:
            await self._ops_review(harness, self._run_context_registry, self._mcp_url, log)
        except Exception:
            log.warning("manual_ops_review_error", exc_info=True)

    # ------------------------------------------------------------------
    # Background DB backup
    # ------------------------------------------------------------------

    def _start_backup_loop(self) -> None:
        self._backup_loop.start(self._shared_backup_loop(), name="db-backup")

    async def _shared_backup_loop(self) -> None:
        """Periodic compressed online-backup of the SQLite DB; N most recent retained."""
        from printer.support.backup import default_backup_dir, run_backup, sweep_partial_backups
        from printer.support.paths import DB_PATH

        log = self._log.bind(component="db_backup")
        interval = self._settings.db_backup_interval_hours * 3600
        keep_last = self._settings.db_backup_keep_last
        # A kill mid-backup is followed by a boot, so this reclaims its temp file at
        # the earliest point rather than after the next good backup.
        swept = await asyncio.to_thread(sweep_partial_backups, default_backup_dir(DB_PATH))
        log.info(
            "backup_loop_started",
            interval_seconds=round(interval),
            keep_last=keep_last,
            partials_swept=swept,
        )

        async for _ in self._backup_loop.ticks(interval):
            # Caught here so a single bad backup doesn't stop tomorrow's;
            # _task_done only fires on true task death, not in-loop errors.
            try:
                await asyncio.to_thread(run_backup, DB_PATH, keep_last=keep_last)
            except Exception as e:
                log.error("db_backup_failed", exc_info=True)
                self.alert_manager.send_nowait(
                    AlertEvent.DB_BACKUP_FAILED,
                    "Database backup failed",
                    f"Backup task encountered an error: {e}",
                    severity="critical",
                )
            # Unconditional — a full disk is the most likely reason the backup
            # itself failed, and that's exactly when this alert matters.
            self._check_disk_usage(log)

    def _check_disk_usage(self, log: structlog.stdlib.BoundLogger) -> None:
        """Alert when the disk holding the DB fills up; cooldowns bound the noise."""
        from printer.support.paths import DB_PATH

        usage = shutil.disk_usage(DB_PATH.parent)
        pct = usage.used / usage.total
        if pct < 0.85:
            return
        severity: Literal["critical", "warning"] = "critical" if pct >= 0.93 else "warning"
        free_gb = usage.free / 1e9
        log.warning("disk_space_low", used_pct=round(pct * 100, 1), free_gb=round(free_gb, 1))
        self.alert_manager.send_nowait(
            AlertEvent.DISK_SPACE_LOW,
            "Disk space low",
            f"Disk holding the Printer DB is {pct:.0%} full ({free_gb:.1f} GB free).",
            severity=severity,
        )

    # ------------------------------------------------------------------
    # Memory sampling
    # ------------------------------------------------------------------

    def _start_memory_loop(self) -> None:
        self._memory_loop.start(self._shared_memory_loop(), name="memory-sample")

    async def _shared_memory_loop(self) -> None:
        """Sample memory on a fixed interval and alert before the kernel has to."""
        log = self._log.bind(component="memory")
        async for _ in self._memory_loop.ticks(_MEMORY_SAMPLE_SECONDS):
            self._check_memory(log)

    async def _shared_denial_loop(self) -> None:
        """Scan new agent output for Landlock denials and refusals, from the start."""
        watch = DenialWatch(self.alert_manager)
        cursor = await self._store.denial_cursor()
        async for _ in self._denial_loop.ticks(_DENIAL_SCAN_SECONDS):
            cursor, sources = await self._store.denial_sources(cursor)
            await watch.observe(sources)

    def _check_memory(self, log: structlog.stdlib.BoundLogger) -> None:
        """Log a memory reading; alert on new OOM kills and once headroom gets thin."""
        sample = sample_memory()
        # VmHWM is the lifetime peak until a reset lands, so it bounds this
        # interval only when the previous reset worked.
        peak_rss_bytes = sample.peak_rss_bytes if self._peak_reset_ok else None
        self._peak_reset_ok = reset_peak_rss(self._clear_refs_fd)
        if (
            not self._peak_reset_ok
            and sample.peak_rss_bytes is not None
            and not self._peak_reset_warned
        ):
            log.warning("peak_rss_reset_unavailable")
            self._peak_reset_warned = True
        fraction = sample.available_fraction
        fields = {
            "rss_mb": to_mb(sample.rss_bytes),
            "swap_mb": to_mb(sample.swap_bytes),
            "peak_rss_mb": to_mb(peak_rss_bytes),
            "ceiling": sample.ceiling_source,
            "ceiling_mb": to_mb(sample.ceiling_bytes),
            "available_mb": to_mb(sample.available_bytes),
            "available_pct": None if fraction is None else round(fraction * 100, 1),
            "swap_used_mb": to_mb(sample.swap_used_bytes),
            "swap_total_mb": to_mb(sample.swap_total_bytes),
            "container_anon_mb": to_mb(sample.container_anon_bytes),
            "oom_kills": sample.oom_kills,
        }
        self._check_oom_kills(sample.oom_kills, log)
        if fraction is None or fraction >= _MEMORY_WARN_FRACTION:
            log.info("memory_sample", **fields)
            return
        severity: Literal["critical", "warning"] = (
            "critical" if fraction < _MEMORY_CRITICAL_FRACTION else "warning"
        )
        log.warning("memory_pressure", **fields)
        self.alert_manager.send_nowait(
            AlertEvent.MEMORY_PRESSURE,
            "Memory pressure",
            _memory_pressure_body(sample, fraction, peak_rss_bytes),
            severity=severity,
        )

    def _check_oom_kills(self, oom_kills: int | None, log: structlog.stdlib.BoundLogger) -> None:
        """Alert on kills since the last reading; within a container's life the count only rises."""
        if oom_kills is None or oom_kills <= self._oom_kills_seen:
            return
        new_kills = oom_kills - self._oom_kills_seen
        self._oom_kills_seen = oom_kills
        log.warning("oom_kill_detected", new_kills=new_kills, oom_kills=oom_kills)
        # The counter delta already dedups, and the headroom alert must not
        # suppress this one (or be suppressed by it).
        self.alert_manager.send_nowait(
            AlertEvent.OOM_KILL,
            "Process killed for memory",
            f"The kernel killed {new_kills} process(es) in Printer's container for memory "
            "since the last reading. Printer itself is still running; the killed process "
            "was most likely an agent CLI, script or browser.",
            severity="critical",
            skip_cooldown=True,
        )

    # ------------------------------------------------------------------
    # Background reconciliation
    # ------------------------------------------------------------------

    async def _shared_reconciliation_loop(self) -> None:
        """Background loop that reconciles all sessions via run_reconciliation.

        Every tick (5s active / 60s idle): order status and fills.
        Every 5 minutes: Full suite (orphans, settlements, drift detection).
        """
        from printer.core.reconciliation import ReconciliationError, run_reconciliation

        log = self._log.bind(component="shared_reconcile")
        streaks: dict[BrokerName | None, _FailureStreak] = {}

        while not self._reconcile_loop.shutdown.is_set():
            has_active = any(not e.task.done() for e in self._entries.values())
            interval = _RECONCILIATION_INTERVAL if has_active else _RECONCILIATION_INTERVAL_IDLE
            try:
                await asyncio.wait_for(self._reconcile_loop.shutdown.wait(), timeout=interval)
                break  # shutdown was set
            except TimeoutError:
                pass

            try:
                now = time.monotonic()
                is_full = (now - self._last_full_recon) >= _FULL_RECONCILIATION_INTERVAL
                if is_full:
                    self._last_full_recon = now

                reconciled = await run_reconciliation(
                    self._store,
                    self._settings,
                    log,
                    brokers=self._get_reconcile_brokers(),
                    full=is_full,
                    alert_manager=self.alert_manager,
                )
                failures: dict[BrokerName | None, Exception] = {}
            except ReconciliationError as e:
                # run_reconciliation already logged each failed broker's traceback.
                log.warning("shared_reconciliation_error", error=error_text(e))
                reconciled, failures = e.reconciled, dict(e.failures.items())
            except Exception as e:
                log.warning("shared_reconciliation_error", error=error_text(e), exc_info=True)
                reconciled, failures = frozenset(), {None: e}
            self._tally_reconcile_pass(streaks, reconciled, failures, log)

    def _tally_reconcile_pass(
        self,
        streaks: dict[BrokerName | None, _FailureStreak],
        reconciled: frozenset[BrokerName],
        failures: Mapping[BrokerName | None, Exception],
        log: structlog.stdlib.BoundLogger,
    ) -> None:
        """Fold one pass into the per-broker failure streaks: end those of the brokers
        it reconciled, extend those of the ones that failed, and page once for each
        streak that is sustained."""
        # A broker's streak ends only on a pass that reconciled it: one with no work
        # for it says nothing of whether it recovered.
        for broker in reconciled:
            streaks.pop(broker, None)
        if None not in failures:
            streaks.pop(None, None)
        failed_at = time.monotonic()
        for key, error in failures.items():
            streak = streaks.setdefault(key, _FailureStreak(since=failed_at))
            streak.passes += 1
            lasted = int(failed_at - streak.since)
            if (
                streak.paged
                or streak.passes < _RECONCILIATION_FAILURE_THRESHOLD
                or lasted < _RECONCILIATION_FAILURE_MIN_SPAN
            ):
                continue
            streak.paged = True
            log.error("reconciliation_failing", broker=key, passes=streak.passes, seconds=lasted)
            label = key.value.capitalize() if key else "Reconcile pass"
            self.alert_manager.send_nowait(
                AlertEvent.CONSECUTIVE_FAILURES,
                "Reconciliation Failing",
                f"{label}: {streak.passes} failing passes in a row over "
                f"{format_duration(lasted)}\nLatest: {error_text(error)}",
                severity="critical",
                cooldown_scope=key,
            )

    def _get_reconcile_brokers(self) -> dict[BrokerName, Broker]:
        """Return the broker map for reconciliation — the MCP host's canonical pool."""
        if self._mcp_host is None:
            msg = "MCP host not wired — call configure_mcp(host=...) before reconciling"
            raise RuntimeError(msg)
        return dict(self._mcp_host.brokers_by_name)

    def _session_brokers_for(self, markets: frozenset[MarketType]) -> SessionBrokers:
        """Return a typed broker view over the host's canonical pool — the host owns lifetime."""
        if self._mcp_host is None:
            msg = "MCP host not wired — call configure_mcp(host=...) before starting sessions"
            raise RuntimeError(msg)
        return self._mcp_host.session_brokers(markets)

    def _background_tasks(self) -> BackgroundTaskRegistry:
        if self._mcp_host is None:
            msg = "MCP host not wired — call configure_mcp(host=...) before starting sessions"
            raise RuntimeError(msg)
        return self._mcp_host.background_tasks

    def _session_services(self) -> SessionServices:
        """The services every session runs on, over the wired store and MCP host."""
        background_tasks = self._background_tasks()
        if self._run_context_registry is None:
            msg = "Run-context registry not wired — call configure_mcp() before starting sessions"
            raise RuntimeError(msg)
        return SessionServices(
            settings=self._settings,
            store=self._store,
            run_context_registry=self._run_context_registry,
            mcp_http_url=self._mcp_url or "",
            alert_manager=self.alert_manager,
            feed_streams=self.feed_streams,
            embedding_gate=self.embedding_gate,
            background_tasks=background_tasks,
            credentials=self.credentials,
            openai_auth=self.openai_auth,
        )

    def _reap_done_tasks(self) -> None:
        """Remove entries whose tasks have completed."""
        done = [name for name, entry in self._entries.items() if entry.task.done()]
        for name in done:
            self._entries.pop(name)
