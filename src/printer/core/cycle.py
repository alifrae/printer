"""One agent cycle, from live state to a completed cycle row.

run_cycle runs these steps in order:

  1. gather_cycle_inputs      live state, performance, enrichment and the hook's
     (cycle_inputs.py)        output, fetched concurrently
  2. _prepare_cycle           resolve the cycle's limits and budgets; render the
                              system rules and the cycle prompt (writes nothing)
  3. _open_cycle_row          the cycles row and its agent_runs row (same id),
                              which stores the full prompt
  4. _build_run_context       the agent's MCP identity, registered as the run's bearer
  5. harness.run              the agent itself; its transcript streams into cycle_events
  6. _CycleRecorder           completes the row on whichever path the cycle ends,
                              and settles the prompt's one-shot deliveries
  7. snapshot_portfolio       after a completed run

It returns a CycleOutcome: the row's id, the cycle's report and the recorded result.

cycle_budgets and resolve_cycle_risk are shared with the system rules, so the
agent is told the ceilings it actually runs under.

Every other agent run goes through agents/role_run.run_role_agent; its
docstring says how it differs.
"""

import asyncio
import contextlib
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import NamedTuple

import structlog
from structlog.contextvars import bind_contextvars

from printer.agents.sleep.dreamer import get_dream_journal
from printer.agents.subagents.effective import get_effective_subagents
from printer.agents.subagents.spec import SubagentSpec
from printer.brokers import SessionBrokers, required_market_data_types
from printer.config import (
    RiskLimits,
    Settings,
    effective_notes_budget,
    effective_risk_limits,
)
from printer.core.cycle_inputs import CycleInputs, gather_cycle_inputs
from printer.core.snapshot import market_data_clients, snapshot_portfolio
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentHarness, AgentResult, run_model
from printer.harnesses.models import CycleReport
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    OutputCapture,
    RunContextRegistry,
    ToolBudget,
    prepared_subagents,
    registered_token,
    strategy_run_fields,
    warn_deadline,
    working_window,
)
from printer.mcp.tools.meta.background_tasks import ensure_run_tools_allowed
from printer.prompts.builder import (
    BookRisk,
    CycleArrival,
    LiveCycleState,
    MemoryContext,
    build_cycle_prompt,
    held_restricted_symbols,
)
from printer.prompts.system_rules import SystemRulesParams, build_system_rules
from printer.support.paths import ensure_session_workspace, seed_mcp_tools
from printer.support.sandbox import agent_spawn
from printer.support.types import (
    AgentHarnessType,
    AgentRole,
    ToolAccess,
)
from printer.support.utils import (
    ZERO,
    error_text,
    format_stored_prompt,
)
from printer.tracking._runs import TokenMetrics
from printer.tracking.events import EventWriter
from printer.tracking.models import (
    CANCELLED_CYCLE_ERROR,
    INTERRUPTED_CYCLE_ERROR,
    TRADING_MODE_SNAPSHOT_KEY,
    CycleStatus,
    ErrorEvent,
    OperatorMessage,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    StrategyAccount,
    build_strategy_account,
)

logger = structlog.get_logger()


async def run_cycle(
    strategy: Strategy,
    settings: Settings,
    store: TrackingStore,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    *,
    session_id: str,
    arrival: CycleArrival,
    session_brokers: SessionBrokers,
    harness: AgentHarness,
    stop_requested: asyncio.Event,
) -> CycleOutcome:
    """Run one agent cycle on *harness*, through the steps the module docstring
    lists, and return what it amounted to.

    ``stop_requested`` is set once the session's stop is requested (by an
    operator or by process shutdown); a failure after that is recorded as a
    platform kill rather than the agent's own fault.
    """
    if not session_id:
        raise ValueError("run_cycle requires a non-empty session_id")
    log = logger.bind(strategy=strategy.name)
    effective_risk = effective_risk_limits(settings, strategy)
    workspace = ensure_session_workspace(session_id)
    if settings.unrestricted:
        # Canonical rewrite must precede any pre-cycle consumer (the cycle-start
        # hook) — an agent-edited copy must never run, even under a narrow token.
        seed_mcp_tools(workspace)

    # Shared by every prompt input, and by the snapshot after the run.
    async with market_data_clients(
        settings, required_market_data_types(strategy.market_types)
    ) as market_data:
        inputs = await gather_cycle_inputs(
            strategy,
            settings,
            store,
            run_context_registry,
            mcp_http_url,
            session_id=session_id,
            effective_risk=effective_risk,
            session_brokers=session_brokers,
            workspace=workspace,
            market_data=market_data,
        )
        prepared = await _prepare_cycle(
            strategy,
            settings,
            store,
            inputs,
            session_id=session_id,
            arrival=arrival,
            effective_risk=effective_risk,
            workspace=workspace,
            log=log,
        )
        cycle_id = await _open_cycle_row(
            store, harness, strategy, prepared, session_id=session_id, arrival=arrival
        )
        bind_contextvars(cycle_id=cycle_id, cycle_number=arrival.cycle_number)

        output_capture = OutputCapture()
        run_context = _build_run_context(
            cycle_id,
            session_id,
            strategy,
            settings,
            harness,
            prepared.risk_limits,
            prepared.budgets,
            output_capture=output_capture,
            has_subagents=bool(prepared.subagents),
        )
        # Every exit from here releases the bearer, and every exit from the
        # recorder's block completes the row; otherwise retries strand RUNNING
        # rows and leak tokens. Only lookups and constructors run in between.
        async with registered_token(run_context_registry, run_context, settings=settings) as token:
            notices = run_context_registry.notices(token)
            if notices is not None:
                # Long cycle budgets can afford the soft-deadline stream interrupt;
                # short role runs deliberately stay boundary-delivery-only.
                notices.arm_stream_interrupt = True
            events = EventWriter(store, cycle_id)
            async with _CycleRecorder(
                store=store,
                events=events,
                cycle_id=cycle_id,
                session_id=session_id,
                dream_id=prepared.dream_id,
                operator_messages=inputs.live.operator_messages,
                output_capture=output_capture,
                tool_budget=run_context.tool_budget,
                stop_requested=stop_requested,
                log=log,
            ) as recorder:
                mcp_config = McpConfig.for_trading(mcp_http_url, token)
                # The registry precomputed the visible-tool allowlist; persist it
                # for the /runs audit.
                await store.update_agent_run(
                    cycle_id, exposed_tools=sorted(run_context_registry.allowed_tools(token))
                )
                if inputs.hook is not None:
                    # Header-row linkage only: the hook's tool_calls stay
                    # run-scoped (cycle_id NULL) so cycle-scoped views and
                    # counts don't shift — reach them via the run.
                    await store.update_agent_run(inputs.hook.run_id, cycle_id=cycle_id)

                log.info("agent_run_starting", cycle_id=cycle_id)

                async with prepared_subagents(
                    run_context_registry,
                    run_context,
                    prepared.subagents,
                    settings=settings,
                    confined_shell=settings.agent_sandbox and settings.unrestricted,
                ) as subagents:
                    try:
                        result = await harness.run(
                            prepared.prompt,
                            mcp_config,
                            session_id,
                            spawn=agent_spawn(settings, AgentRole.AGENT, session_id=session_id),
                            tool_access=ToolAccess.UNRESTRICTED
                            if settings.unrestricted
                            else ToolAccess.RESTRICTED,
                            output=events,
                            timeout=prepared.budgets.timeout_seconds,
                            system_prompt=prepared.system_rules,
                            subagents=subagents,
                            output_model=run_context.output_model,
                            output_capture=run_context.output_capture,
                            notices=notices,
                        )
                        outcome = await recorder.record_outcome(result)

                    except asyncio.CancelledError:
                        await recorder.record_cancel()
                        raise

                    except Exception as e:
                        return await recorder.record_error(e)

                    else:
                        # Outside the run's failure handling: the cycle row is final.
                        await snapshot_portfolio(
                            settings,
                            store,
                            strategy,
                            strategy.market_types,
                            log,
                            cycle_id=cycle_id,
                            session_id=session_id,
                            brokers=session_brokers.by_name,
                            market_data=market_data,
                        )
                        return outcome


@dataclass(frozen=True)
class CycleOutcome:
    """What one cycle amounted to, as the session loop reads it.

    *result* is the harness's result as recorded: a report the agent submitted
    before the run died has been salvaged into it, and a run the platform killed
    carries the platform marker as its ``error``. *cycle_id* is None when
    run_cycle raised, whether or not its row was written; the loop counts that
    attempt as a setup failure.
    """

    cycle_id: str | None
    result: AgentResult

    @property
    def report(self) -> CycleReport | None:
        """The report the cycle produced, if any."""
        return cycle_status(self.result)[1]


async def _prepare_cycle(
    strategy: Strategy,
    settings: Settings,
    store: TrackingStore,
    inputs: CycleInputs,
    *,
    session_id: str,
    arrival: CycleArrival,
    effective_risk: RiskLimits,
    workspace: Path,
    log: structlog.stdlib.BoundLogger,
) -> _PreparedCycle:
    """Resolve the cycle's limits and render its system rules and prompt. Writes nothing."""
    live = inputs.live
    risk_limits, pct_sources = resolve_cycle_risk(effective_risk, strategy, live.account, log)

    # Risk utilization state
    current_drawdown = await store.get_current_drawdown(session_id)
    display_account = _display_account(strategy, live, risk_limits)

    subagents = get_effective_subagents(settings, strategy)
    budgets = cycle_budgets(strategy, settings)
    held_restricted = held_restricted_symbols(
        live.positions, settings.portfolio_risk.restricted_symbols
    )
    if held_restricted:
        log.warning("restricted_symbol_position_held", symbols=held_restricted)
    system_rules_params = cycle_system_rules_params(
        strategy, settings, risk_limits, pct_sources, budgets, workspace_path=str(workspace)
    )
    system_rules = build_system_rules(system_rules_params)
    dream_result = await get_dream_journal(store, session_id, settings, now=datetime.now(UTC))
    running_memory = (
        await store.get_running_memory(session_id) if settings.light_dream_enabled else None
    )
    dream_id, dream_journal = dream_result or (None, None)
    pending_sells_by_symbol = await store.get_pending_sells_by_symbol(session_id)
    prompt = build_cycle_prompt(
        inputs.performance,
        live=replace(live, account=display_account),
        arrival=arrival,
        risk=BookRisk(
            risk_limits=risk_limits,
            current_drawdown=current_drawdown,
            held_restricted=held_restricted,
            pending_sells_by_symbol=pending_sells_by_symbol,
        ),
        memory=MemoryContext(
            dream_journal=dream_journal,
            running_memory=running_memory,
            notes_budget_chars=budgets.notes_chars,
        ),
        hook_output=inputs.hook.text if inputs.hook else None,
    )
    return _PreparedCycle(
        system_rules=system_rules,
        prompt=prompt,
        risk_limits=risk_limits,
        budgets=budgets,
        subagents=subagents,
        config_snapshot=_cycle_config_snapshot(settings, risk_limits, pct_sources),
        dream_id=dream_id,
    )


@dataclass(frozen=True)
class _PreparedCycle:
    """A cycle ready to launch: its prompts, the limits it runs under, what its
    row records, and the standing review its prompt delivers (settled on the
    row's completion)."""

    system_rules: str
    prompt: str
    risk_limits: RiskLimits
    budgets: CycleBudgets
    subagents: list[SubagentSpec]
    config_snapshot: dict[str, object]
    dream_id: str | None


class CycleBudgets(NamedTuple):
    """The ceilings one cycle runs under, strategy-over-global. ``calls`` is
    None when the tool budget is disabled."""

    timeout_seconds: int
    working_seconds: float
    calls: int | None
    notes_chars: int


def cycle_budgets(strategy: Strategy, settings: Settings) -> CycleBudgets:
    """Resolve a cycle's budgets — shared by the run context that enforces them
    and the system rules that state them, so the agent is never told a ceiling
    it isn't actually running under."""
    timeout = strategy.agent_timeout_seconds or settings.agent_timeout_seconds
    calls = strategy.max_mcp_calls_per_cycle or settings.max_mcp_calls_per_cycle
    return CycleBudgets(
        timeout_seconds=timeout,
        working_seconds=working_window(timeout),
        calls=calls or None,
        notes_chars=effective_notes_budget(settings, strategy.max_notes_chars),
    )


def resolve_cycle_risk(
    limits: RiskLimits,
    strategy: Strategy,
    account: StrategyAccount,
    log: structlog.stdlib.BoundLogger,
) -> tuple[RiskLimits, dict[str, Decimal]]:
    """``cycle_risk_limits``, logging the percentage limits it resolved."""
    resolved, pct_sources = cycle_risk_limits(limits, strategy, account)
    if limits.has_percentage_limits():
        log.info(
            "pct_risk_resolved",
            portfolio_value=str(account.equity),
            resolved=resolved.model_dump(mode="json", exclude_unset=True),
        )
    return resolved, pct_sources


def cycle_risk_limits(
    limits: RiskLimits, strategy: Strategy, account: StrategyAccount
) -> tuple[RiskLimits, dict[str, Decimal]]:
    """The limits a cycle runs under: *limits* (strategy over global) capped at the
    capital allocation, percentage limits resolved against *account*'s equity.

    Returns ``(limits, pct_sources)``: the percentage behind each limit a percentage
    set. Raises ValueError when percentage limits have no equity to resolve against.
    """
    capped = limits.with_capital_backstop(strategy.capital_allocation, account.realized_pnl)
    if not capped.has_percentage_limits():
        return capped, {}
    pct_portfolio_value = account.equity
    if pct_portfolio_value is None or pct_portfolio_value <= ZERO:
        msg = (
            "Cannot resolve percentage risk limits — "
            "no portfolio equity available (set capital_allocation or configure broker)"
        )
        raise ValueError(msg)
    return capped.resolve_percentages(pct_portfolio_value)


def cycle_system_rules_params(
    strategy: Strategy,
    settings: Settings,
    risk_limits: RiskLimits,
    pct_sources: dict[str, Decimal],
    budgets: CycleBudgets,
    *,
    workspace_path: str,
) -> SystemRulesParams:
    """Everything a cycle's system rules render from."""
    return SystemRulesParams(
        strategy_text=strategy.strategy,
        risk_limits=risk_limits,
        markets=strategy.market_types,
        pct_sources=pct_sources,
        restricted_symbols=settings.portfolio_risk.restricted_symbols,
        unrestricted=settings.unrestricted,
        confined=settings.agent_sandbox,
        workspace_path=workspace_path,
        working_minutes=round(budgets.working_seconds / 60),
        call_budget=budgets.calls,
        notes_budget=budgets.notes_chars,
        running_memory=settings.light_dream_enabled,
        web_search=settings.web_search_for(strategy.harness),
        save_notes=not strategy.test,
    )


def _display_account(
    strategy: Strategy, live: LiveCycleState, risk_limits: RiskLimits
) -> StrategyAccount:
    """The account the prompt header shows.

    Rebuilt from enriched positions so equity carries unrealized P&L and matches
    the positions section beside it. Pct risk limits stay resolved on the stable
    alloc+realized base — sizing must not tighten mark-to-market when a position
    is underwater. Gated on the strategy's allocation (what the rebuild uses):
    on the broker-balance fallback path live.account carries broker equity the
    rebuild would drop.
    """
    if strategy.capital_allocation is None:
        return live.account
    return build_strategy_account(
        strategy.name,
        live.positions,
        live.account.realized_pnl,
        strategy.capital_allocation,
        max_exposure=risk_limits.max_exposure,
    )


def _cycle_config_snapshot(
    settings: Settings, risk_limits: RiskLimits, pct_sources: dict[str, Decimal]
) -> dict[str, object]:
    """The limits and trading mode a cycle ran under, stored on its row."""
    config_snapshot: dict[str, object] = {
        "risk_limits": risk_limits.model_dump(mode="json"),
        TRADING_MODE_SNAPSHOT_KEY: settings.trading_mode.value,
    }
    restricted_symbols = settings.portfolio_risk.restricted_symbols
    if restricted_symbols:
        # Account-wide, but snapshotted per cycle like the merged limits so
        # the dashboard's risk panel reflects what this cycle enforced.
        config_snapshot["restricted_symbols"] = list(restricted_symbols)
    if pct_sources:
        # Preserve provenance so the dashboard can annotate resolved
        # limits with their originating "(N% equity)" source.
        config_snapshot["risk_limits_pct_sources"] = {k: str(v) for k, v in pct_sources.items()}
    return config_snapshot


async def _open_cycle_row(
    store: TrackingStore,
    harness: AgentHarness,
    strategy: Strategy,
    prepared: _PreparedCycle,
    *,
    session_id: str,
    arrival: CycleArrival,
) -> str:
    """Create the cycle's tracked row, with the full prompt stored for debugging."""
    recorded = run_model(harness)
    return await store.create_cycle(
        harness=recorded.harness,
        model=recorded.model,
        agent_role=AgentRole.AGENT,
        strategy_name=strategy.name,
        config_snapshot=prepared.config_snapshot,
        prompt=format_stored_prompt(prepared.system_rules, prepared.prompt),
        session_id=session_id,
        wake_reason=arrival.trigger_context.trigger_reason if arrival.trigger_context else None,
        effort=recorded.effort,
    )


def _build_run_context(
    cycle_id: str,
    session_id: str,
    strategy: Strategy,
    settings: Settings,
    harness: AgentHarness,
    risk_limits: RiskLimits,
    budgets: CycleBudgets,
    *,
    output_capture: OutputCapture,
    has_subagents: bool,
) -> AgentRunContext:
    """Build the per-run context for MCP auth + tool resolution, as *harness* runs it."""
    # Warn-mode wrap-up point from the cycle budget: the notice board delivers
    # a finalize-now notice as the hard timeout nears (tool results or native
    # injection, per carrier), and research subagents inherit it — a runaway
    # subagent marathon otherwise burns the whole cycle and loses the
    # structured output.
    run_context = AgentRunContext(
        **strategy_run_fields(strategy),
        cycle_id=cycle_id,
        session_id=session_id,
        read_only=strategy.test,
        risk_overrides=risk_limits,
        unrestricted=settings.unrestricted,
        role=AgentRole.AGENT,
        harness=harness.harness_type,
        model=harness.model,
        effort=harness.effort,
        # Top-level cycle's agent_run.id == cycle_id (see
        # ``tracking._cycles.create_cycle``) — anchors tool_calls.run_id
        # to agent_runs.id for audit-log joins.
        run_id=cycle_id,
        output_model=CycleReport,
        output_capture=output_capture,
        soft_deadline=warn_deadline(budgets.timeout_seconds),
        # Shared with every delegate context via replace — one budget for
        # the whole run tree, with the tail reserved for this bearer.
        # Scripted runs get an inert ledger, which the middleware neither counts
        # nor refuses: their call volume is by construction.
        tool_budget=ToolBudget()
        if harness.harness_type is AgentHarnessType.SCRIPTED
        else ToolBudget.for_run(
            call_limit=budgets.calls,
            delegate_share=settings.subagent_call_share,
        ),
    )
    return ensure_run_tools_allowed(run_context, has_subagents=has_subagents)


@dataclass
class _CycleRecorder:
    """Completes one cycle's row on whichever path it ends — the agent run
    finished, raised, was cancelled or killed by the platform, or the setup
    around it failed — and writes its tool-budget ledger.

    The run's paths each call one ``record_*`` method. As a context manager it
    covers the setup and teardown around the run too: an exit no ``record_*``
    call finalized completes the row as FAILED, and every exit writes the
    ledger before the bearer is released.

    A run that consumed the prompt also settles the prompt's one-shot
    deliveries — the dream marked delivered, the operator messages
    acknowledged — so resume doesn't re-deliver a directive the agent already
    acted on.
    """

    store: TrackingStore
    events: EventWriter
    cycle_id: str
    session_id: str
    dream_id: str | None
    operator_messages: list[OperatorMessage] | None
    # The run's submit_output slot: a report the agent already submitted.
    output_capture: OutputCapture
    tool_budget: ToolBudget
    # Set once the session's stop is requested; a failure from then on is the stop's.
    stop_requested: asyncio.Event
    log: structlog.stdlib.BoundLogger
    _finalized: bool = dataclass_field(default=False, init=False)

    async def __aenter__(self) -> _CycleRecorder:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if exc is not None and not self._finalized:
                await self._record_unfinished(exc)
        finally:
            await self._record_tool_budget()

    async def record_outcome(self, result: AgentResult) -> CycleOutcome:
        """Record a run that returned; the cycle row is final once this returns.

        First settles what *result* says, in place: a report the agent submitted
        before the run died is salvaged into it, and a FAILED run the platform
        killed has its ``error`` replaced with the platform marker — the session
        loop's failure streaks read both off *result* afterwards.

        When the agent got far enough to have consumed them, marks the consumed
        dream delivered and acknowledges the operator messages — before the final
        write, so a cancel can't land between the two and leave them for re-delivery.
        """
        # Salvage an already-submitted (validated) report from a failed run
        # (timeout/stall/provider error) — preserves plan continuity across
        # every harness.
        if result.structured_output is None:
            result.structured_output = self.output_capture.value
        status, report = cycle_status(result)
        # Harnesses convert exceptions into failed results, so a cycle the
        # platform killed (deploy teardown severing MCP, or an absorbed
        # force-stop cancel) comes back looking like the agent's own error.
        # Record the platform marker instead so it stays out of the failure
        # streak and the next prompt doesn't blame the agent's work.
        if status is CycleStatus.FAILED:
            marker = _platform_kill_marker(self.stop_requested)
            if marker is not None:
                self.log.warning(
                    "cycle_killed_by_platform",
                    cycle_id=self.cycle_id,
                    marker=marker,
                    error=result.error,
                )
                result.error = marker

        if not result.exited_clean and result.error:
            await self._emit_error(result.error)

        # A clean exit that parsed no report still consumed the prompt.
        consumed_prompt = result.exited_clean or report is not None
        if consumed_prompt:
            await self._mark_prompt_consumed()

        structured_json = report.model_dump_json() if report is not None else None
        await self.store.complete_cycle(
            self.cycle_id,
            status,
            structured_output=structured_json,
            token_metrics=TokenMetrics.from_metadata(result.metadata),
            error=result.error if not result.exited_clean else None,
        )

        if result.exited_clean and structured_json is None:
            self.log.warning("missing_structured_output", cycle_id=self.cycle_id)

        self.log.info(
            "agent_run_finished",
            cycle_id=self.cycle_id,
            status=status,
            exited_clean=result.exited_clean,
            structured_output_length=len(structured_json) if structured_json else 0,
        )
        self._finalized = True
        return CycleOutcome(cycle_id=self.cycle_id, result=result)

    async def record_error(self, error: Exception) -> CycleOutcome:
        """Complete the row of a run that raised; returns the failed outcome the
        session loop sees, carrying the platform marker when the platform killed it."""
        marker = _platform_kill_marker(self.stop_requested)
        if marker is not None:
            self.log.warning(
                "cycle_killed_by_platform",
                cycle_id=self.cycle_id,
                marker=marker,
                error=error_text(error),
            )
            await self._complete_killed(marker)
        else:
            await self._emit_error(str(error))
            self.log.error("cycle_error", cycle_id=self.cycle_id, error=error_text(error))
            await self.store.complete_cycle(self.cycle_id, CycleStatus.FAILED, error=str(error))
        result = AgentResult(output="", exit_code=1, error=marker or str(error))
        self._finalized = True
        return CycleOutcome(cycle_id=self.cycle_id, result=result)

    async def record_cancel(self) -> None:
        """Complete the row of a run whose task was cancelled, best-effort: the
        cancel must re-raise even if the store is failing (asyncio delivers it
        only once)."""
        with contextlib.suppress(Exception):
            # INTERRUPTED when the cancel follows a stop request (a process
            # shutdown's force-stop phase); CANCELLED for an operator's force-stop.
            marker = _platform_kill_marker(self.stop_requested) or CANCELLED_CYCLE_ERROR
            self.log.warning("cycle_cancelled", cycle_id=self.cycle_id, marker=marker)
            await self._complete_killed(marker)
        self._finalized = True

    async def _record_unfinished(self, error: BaseException) -> None:
        """Complete the row of a cycle that failed outside its run — in the setup
        or teardown around it — as FAILED, best-effort.

        A cancel here must not stamp str(CancelledError()) == "", which would
        count toward the resume failure streak.
        """
        marker = _platform_kill_marker(self.stop_requested) or (
            CANCELLED_CYCLE_ERROR if isinstance(error, asyncio.CancelledError) else str(error)
        )
        with contextlib.suppress(Exception):
            await self.store.complete_cycle(self.cycle_id, CycleStatus.FAILED, error=marker)

    async def _record_tool_budget(self) -> None:
        """Write the run's tool-budget ledger, best-effort; COALESCE keeps it
        additive to whichever completion already ran."""
        budget = self.tool_budget.to_metrics()
        if budget is not None:
            with contextlib.suppress(Exception):
                await self.store.update_agent_run(self.cycle_id, budget=budget)

    async def _complete_killed(self, marker: str) -> None:
        """Close out a platform-killed cycle: a force-stop cancel, or a failure
        after a stop request.

        Records the marker as the cycle error and salvages a report the agent
        already submitted so resume keeps plan continuity. A salvaged report means
        the prompt was consumed, so its deliveries are settled as for a finished
        cycle — after the row is written.
        """
        await self._emit_error(marker)
        salvaged = self.output_capture.value
        report = salvaged if isinstance(salvaged, CycleReport) else None
        await self.store.complete_cycle(
            self.cycle_id,
            CycleStatus.FAILED,
            error=marker,
            structured_output=report.model_dump_json() if report is not None else None,
        )
        if report is None:
            return
        await self._mark_prompt_consumed()

    async def _mark_prompt_consumed(self) -> None:
        """Mark the consumed prompt's one-shot deliveries handled: the dream
        delivered, the operator messages acknowledged.

        Failures only log — a raise here would let the caller's error handling
        complete the cycle as FAILED with no output.
        """
        try:
            if self.dream_id:
                await self.store.mark_dream_delivered(self.dream_id, cycle_id=self.cycle_id)
            if self.operator_messages:
                msg_ids = [m.id for m in self.operator_messages]
                ack_count = await self.store.acknowledge_messages(
                    self.session_id, self.cycle_id, msg_ids
                )
                if ack_count:
                    self.log.info(
                        "operator_messages_acknowledged", count=ack_count, cycle_id=self.cycle_id
                    )
        except Exception:
            self.log.warning("cycle_bookkeeping_failed", cycle_id=self.cycle_id, exc_info=True)

    async def _emit_error(self, msg: str) -> None:
        """Write an ERROR event so the failure reason appears in the dashboard.

        Guarded so a DB failure here never masks the original error.
        """
        try:
            await self.events.emit(ErrorEvent(content=msg))
        except Exception:
            self.log.debug("error_event_write_failed", exc_info=True)


def cycle_status(result: AgentResult) -> tuple[CycleStatus, CycleReport | None]:
    """Classify a finished cycle, with the report it produced (if any).

    Order matters: a run that submitted a report and then died is DEGRADED, not
    FAILED or RATE_LIMITED — a cap that arrived after the report is not what the
    cycle amounted to.
    """
    report = result.structured_output if isinstance(result.structured_output, CycleReport) else None
    if result.exited_clean:
        return CycleStatus.COMPLETED, report
    if report is not None:
        return CycleStatus.DEGRADED, report
    if result.is_rate_limited:
        return CycleStatus.RATE_LIMITED, report
    return CycleStatus.FAILED, report


def _platform_kill_marker(stop_requested: asyncio.Event) -> str | None:
    """Marker to record in place of the raw error when the platform, not the
    agent, killed the cycle — or ``None`` when the failure is the cycle's own.

    INTERRUPTED once the session's stop is requested — by an operator, or by
    process shutdown, when the MCP listener is going away: from that point any
    failure is the stop's, whatever its proximate error. CANCELLED when a
    force-stop cancel was delivered but absorbed downstream — harnesses convert
    exceptions into failed results, and a cancel that surfaces as one would
    otherwise read as an agent fault (``cancelling()`` stays raised because
    nothing uncancels the task).
    """
    if stop_requested.is_set():
        return INTERRUPTED_CYCLE_ERROR
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        return CANCELLED_CYCLE_ERROR
    return None
