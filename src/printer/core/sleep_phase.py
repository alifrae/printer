"""The sleep between a session's cycles.

sleep_between_cycles runs these in order:

  _start_dreamer        the deep-dream review, cancelled when the sleep ends
  _start_light_dream    the running-memory update, which outlives the sleep;
                        one runs at a time
  the sleep itself      plain (sleep_without_watcher), or under the agent's
                        watcher (_sleep_watched, then sleep_with_watcher),
                        until the agent's wake time, a watcher fire, a manual
                        wake or a stop request

SleepDeps is what every sleep of one session runs on, including the role
harnesses built once per session (RoleHarnesses). The sleep agents run through
agents/role_run.run_role_agent, not run_cycle.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime

import structlog
from structlog.contextvars import bind_contextvars

from printer.agents.sleep.dream_deps import DreamDeps
from printer.agents.sleep.dreamer import maybe_dream
from printer.agents.sleep.health import SleepAgentHealth
from printer.agents.sleep.light_dream import maybe_light_dream
from printer.agents.sleep.watcher import (
    WatcherConfig,
    sleep_with_watcher,
    sleep_without_watcher,
)
from printer.agents.sleep.watcher_spec import (
    WatcherSleepSummary,
    WatcherSpec,
    WatcherTriggerContext,
)
from printer.config import (
    RiskLimits,
    Settings,
    effective_risk_limits,
)
from printer.core.services import SessionServices
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentHarness, create_harness
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.harnesses.models import CycleReport
from printer.mcp.run_context import build_watcher_context
from printer.support.credentials import HarnessCredentials
from printer.support.model_config import resolve_session_role
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import (
    AgentRole,
)
from printer.support.utils import cancel_and_gather
from printer.tracking.store import TrackingStore

logger = structlog.get_logger()


@dataclass
class LightDreamSlot:
    """The session's light dream in flight, if any: one at a time, so its
    running memory has one writer."""

    task: asyncio.Task[None] | None = None


@dataclass(frozen=True)
class SleepDeps:
    """What one session's sleep phase runs on, stable across its sleeps: the
    services every session shares, then the session's own — its strategy, role
    harnesses, stop and wake signals, logger, sleep-agent health and light-dream
    slot."""

    services: SessionServices
    session_id: str
    strategy: Strategy
    harnesses: RoleHarnesses
    stop_requested: asyncio.Event
    wake: asyncio.Event | None
    log: structlog.stdlib.BoundLogger
    health: SleepAgentHealth
    light_dream: LightDreamSlot = dataclass_field(default_factory=LightDreamSlot)

    def dream_deps(self, risk_overrides: RiskLimits, *, component: str) -> DreamDeps:
        """What this session's dreams run on under *risk_overrides*, logging as
        *component*."""
        return DreamDeps(
            session_id=self.session_id,
            strategy=self.strategy,
            risk_overrides=risk_overrides,
            settings=self.services.settings,
            store=self.services.store,
            run_context_registry=self.services.run_context_registry,
            mcp_http_url=self.services.mcp_http_url,
            log=self.log.bind(component=component),
            stop_requested=self.stop_requested,
        )


async def sleep_between_cycles(
    *,
    report: CycleReport | None,
    sleep_seconds: float,
    cycle_id: str,
    deps: SleepDeps,
    skip_sleep_agents: bool = False,
) -> tuple[WatcherTriggerContext | None, WatcherSleepSummary | None]:
    """Sleep until the next cycle is due, under the watcher *report* asked for,
    with the dreamers alongside (the module docstring lists the order).

    When *skip_sleep_agents* is True, dreamer/light_dream/watcher are all
    suppressed — no report to watch or consolidate, or a live rate limit they'd
    only fail against.

    Returns (trigger_context, watcher_summary) — at most one is non-None.
    """
    # A requested stop dooms any sleep agent we'd launch: the session ends with
    # the sleep, and in a process shutdown its MCP connection races the closing
    # HTTP listener. Skip them outright.
    if deps.stop_requested.is_set():
        skip_sleep_agents = True

    watcher_spec = report.watcher if report is not None else None
    if skip_sleep_agents:
        watcher_spec = None

    settings = deps.services.settings
    effective_risk = effective_risk_limits(settings, deps.strategy)

    dreamer_task: asyncio.Task[None] | None = None
    if settings.dreamer_enabled and not skip_sleep_agents:
        dreamer_task = _start_dreamer(deps, cycle_id, sleep_seconds, effective_risk)
    if settings.light_dream_enabled and not skip_sleep_agents:
        _start_light_dream(deps, effective_risk)

    try:
        if watcher_spec is None:
            trigger = await sleep_without_watcher(
                sleep_seconds=sleep_seconds,
                stop_requested=deps.stop_requested,
                wake=deps.wake,
                log=deps.log,
            )
            return trigger, None
        return await _sleep_watched(
            deps,
            watcher_spec,
            cycle_id=cycle_id,
            sleep_seconds=sleep_seconds,
            effective_risk=effective_risk,
        )
    finally:
        await cancel_and_gather(dreamer_task)


def _start_dreamer(
    deps: SleepDeps, cycle_id: str, sleep_seconds: float, effective_risk: RiskLimits
) -> asyncio.Task[None]:
    """Launch the deep dreamer beside the sleep; the sleep's end cancels it."""
    return asyncio.create_task(
        _run_sleep_agent(
            "dreamer",
            AgentRole.DREAMER,
            lambda: maybe_dream(
                deps.dream_deps(effective_risk, component="dreamer"),
                cycle_id=cycle_id,
                harness=deps.harnesses.dreamer,
                screen_harness=deps.harnesses.screen,
                sleep_seconds=sleep_seconds,
                health=deps.health,
                alerts=deps.services.alert_manager,
            ),
            deps.log,
            health=deps.health,
        )
    )


def _start_light_dream(deps: SleepDeps, effective_risk: RiskLimits) -> None:
    """Launch the light dream into the session's slot unless one is still running.

    It outlives the sleep. A cycle whose sleep finds one still running is taken
    by the next sleep's run.
    """
    light_dream = deps.light_dream
    if light_dream.task is not None and not light_dream.task.done():
        return
    light_dream.task = asyncio.create_task(
        _run_sleep_agent(
            "light_dream",
            AgentRole.LIGHT_DREAMER,
            lambda: maybe_light_dream(
                deps.dream_deps(effective_risk, component="light_dream"),
                harness=deps.harnesses.light,
                health=deps.health,
            ),
            deps.log,
            health=deps.health,
        )
    )


async def _run_sleep_agent(
    name: str,
    role: AgentRole,
    coro_factory: Callable[[], Awaitable[object]],
    log: structlog.stdlib.BoundLogger,
    health: SleepAgentHealth,
) -> None:
    """Run a sleep-phase agent with standard error handling.

    Takes a factory so the coroutine is created only when the task actually
    runs — avoids leaking an unawaited coroutine if the task is cancelled
    before its first step. Exceptions count toward the role's degraded-health
    counter; cancellation doesn't (a wake ends the dreamer, a session stop the
    light dream).
    """
    try:
        bind_contextvars(role=role)
        await coro_factory()
    except asyncio.CancelledError:
        log.info(f"{name}_cancelled")
    except Exception as e:
        health.record(name, ok=False, error=str(e))
        log.warning(f"{name}_error", exc_info=True)


async def _sleep_watched(
    deps: SleepDeps,
    watcher_spec: WatcherSpec,
    *,
    cycle_id: str,
    sleep_seconds: float,
    effective_risk: RiskLimits,
) -> tuple[WatcherTriggerContext | None, WatcherSleepSummary | None]:
    """Sleep under the agent's watcher; returns its trigger or its no-fire summary."""
    # Seed the new watcher with the previous watcher's last check summary
    # and timestamp so the "Previous Check" section can show when that
    # observation was recorded — otherwise the LLM has no way to tell a
    # carried-forward summary apart from same-session context.
    store = deps.services.store
    initial_summary, initial_summary_timestamp = await store.get_last_watcher_check_seed(
        deps.session_id
    )
    poll_anchor = await _watch_poll_anchor(store, deps.session_id, cycle_id)
    watcher = WatcherConfig(
        spec=watcher_spec,
        run_context=build_watcher_context(
            cycle_id=cycle_id,
            session_id=deps.session_id,
            strategy=deps.strategy,
            risk_overrides=effective_risk,
            harness_inst=deps.harnesses.watcher,
        ),
        harness=deps.harnesses.watcher,
        advisor_harness=deps.harnesses.advisor,
        optimizer_harness=deps.harnesses.optimizer,
        strategy=deps.strategy,
        initial_summary=initial_summary,
        initial_summary_timestamp=initial_summary_timestamp,
        poll_anchor=poll_anchor,
    )

    try:
        bind_contextvars(role=AgentRole.WATCHER)
        watcher_result = await sleep_with_watcher(
            watcher,
            sleep_seconds,
            deps.services,
            log=deps.log,
            stop_requested=deps.stop_requested,
            wake=deps.wake,
        )
        if isinstance(watcher_result, WatcherTriggerContext):
            return watcher_result, None
        if isinstance(watcher_result, WatcherSleepSummary):
            return None, watcher_result
        return None, None
    finally:
        bind_contextvars(role=AgentRole.AGENT)


async def _watch_poll_anchor(
    store: TrackingStore, session_id: str, cycle_id: str
) -> datetime | None:
    """When this sleep's LLM poll interval started, for the watcher's first check.

    The window opens when the cycle ends; a watcher check already taken inside
    it is the later anchor. None when the cycle has no end (killed mid-run) —
    a check from an earlier window would make the watcher check immediately.
    """
    cycle = await store.get_cycle(cycle_id) if cycle_id else None
    if cycle is None or cycle.ended_at is None:
        return None
    last_check_at = await store.get_last_watcher_check_time(session_id)
    return max(cycle.ended_at, last_check_at) if last_check_at is not None else cycle.ended_at


@dataclass(frozen=True)
class RoleHarnesses:
    """The harnesses of the session's role agents, built once per session loop
    rather than every cycle."""

    watcher: AgentHarness
    dreamer: AgentHarness
    screen: AgentHarness
    light: AgentHarness
    advisor: AgentHarness
    optimizer: AgentHarness

    @classmethod
    def build(
        cls,
        strategy: Strategy,
        settings: Settings,
        *,
        background_tasks: BackgroundTaskRegistry | None = None,
        credentials: HarnessCredentials | None = None,
        openai_auth: OpenAIAuth | None = None,
    ) -> RoleHarnesses:
        def build_role(role: AgentRole) -> AgentHarness:
            return _get_role_harness(
                strategy,
                role,
                settings,
                background_tasks=background_tasks,
                credentials=credentials,
                openai_auth=openai_auth,
            )

        return cls(
            watcher=build_role(AgentRole.WATCHER),
            dreamer=build_role(AgentRole.DREAMER),
            screen=build_role(AgentRole.DREAMER_SCREEN),
            light=build_role(AgentRole.LIGHT_DREAMER),
            advisor=build_role(AgentRole.ADVISOR),
            optimizer=build_role(AgentRole.OPTIMIZER),
        )

    async def aclose(self) -> None:
        """Release every role harness's pooled resources.

        Per-harness isolation — one failing close must not skip the rest.
        """
        for harness in (
            self.watcher,
            self.dreamer,
            self.screen,
            self.light,
            self.advisor,
            self.optimizer,
        ):
            try:
                await harness.aclose()
            except Exception:
                logger.warning("role_harness_close_failed", exc_info=True)


def _get_role_harness(
    strategy: Strategy,
    role: AgentRole,
    settings: Settings,
    *,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    openai_auth: OpenAIAuth | None = None,
) -> AgentHarness:
    """Create a harness for a support role using the resolution chain
    (``resolve_session_role``)."""
    harness_type, model, effort = resolve_session_role(
        role, strategy.harness, defaults=settings.models, strategy_roles=strategy.roles
    )
    return create_harness(
        harness_type,
        model,
        effort,
        background_tasks=background_tasks,
        credentials=credentials,
        native_web_search=settings.native_web_search,
        claude_api_key=settings.anthropic_api_key,
        openai_auth=openai_auth,
    )
