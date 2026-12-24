"""Tests for the orchestrator — agent lifecycle, harness selection, pure helpers."""

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog
import structlog.testing
from structlog.contextvars import merge_contextvars

from printer.agents.sleep.dreamer import _MIN_SLEEP_SECONDS, DreamReport, DreamScreen, maybe_dream
from printer.agents.sleep.watcher_spec import WatcherSpec, WatcherTriggerContext
from printer.brokers import BrokerName
from printer.brokers.base import Broker
from printer.config import RiskLimits, Settings, effective_risk_limits
from printer.core.cycle import CycleOutcome, run_cycle
from printer.core.cycle_inputs import (
    _fetch_live_state,
    _fetch_session_records,
    build_performance_context,
)
from printer.core.orchestrator import (
    _RATE_LIMIT_ALERT_STREAK,
    _RESUME_FAILURE_SCAN,
    _ResumePoint,
    compute_sleep_from_wake_at,
    compute_sleep_seconds,
    reconcile_before_cycle,
    resume_strategy_loop,
    run_strategy_loop,
)
from printer.core.sleep_phase import (
    RoleHarnesses,
    SleepDeps,
    _watch_poll_anchor,
    sleep_between_cycles,
)
from printer.core.strategy import Strategy
from printer.harnesses.base import AgentResult
from printer.harnesses.models import CycleReport
from printer.mcp.run_context import McpConfig, RunContextRegistry, ToolMeta
from printer.prompts.builder import (
    CycleArrival,
    LiveCycleState,
    PromptSection,
    UnfinishedAttempts,
    UniverseEnrichment,
    _format_sleep_window,
)
from printer.prompts.prefetch import _MAX_SLEEP_WINDOW_SECONDS, fetch_sleep_window
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.credentials import Credential, Credentials
from printer.support.model_config import (
    DEFAULTS,
    RoleConfig,
    RoleDefaults,
    resolve_model,
    resolve_role,
    resolved_agent_model,
)
from printer.support.types import AgentHarnessType, AgentRole, MarketType, ToolAccess
from printer.support.utils import generate_id
from printer.tracking.models import (
    CANCELLED_CYCLE_ERROR,
    INTERRUPTED_CYCLE_ERROR,
    CycleStatus,
    LifecycleEvent,
    ResumeReason,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    BrokerPosition,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)
from tests.helpers import (
    EMPTY_TRIGGERS_JSON,
    KalshiRoutes,
    create_test_cycle,
    harness_mock,
    kalshi_broker_over,
    kalshi_trade_row,
    make_arrival,
    make_bar,
    make_dream_deps,
    make_health,
    make_kalshi_settings,
    make_services,
    make_settings,
    make_sleep_deps,
    make_strategy,
    mock_alpaca_client,
    mock_kalshi_client,
    mock_response,
    mock_session_brokers,
    registered_contexts,
    seed_light_dream_entry,
    seed_report_cycle,
    seed_review,
    seed_snapshot_at,
    seed_watcher_check,
    store_clock,
)
from tests.helpers import (
    TEST_MCP_URL as _TEST_MCP_URL,
)


def _brokers(
    alpaca: object | None = None, kalshi: object | None = None
) -> dict[BrokerName, Broker]:
    """Build a brokers map for reconcile_before_cycle / run_cycle tests."""
    out: dict[BrokerName, Broker] = {}
    if alpaca is not None:
        out[BrokerName.ALPACA] = alpaca  # type: ignore[assignment]
    if kalshi is not None:
        out[BrokerName.KALSHI] = kalshi  # type: ignore[assignment]
    return out


# ── build_performance_context ──────────────────────────────────────────────


class TestBuildPerformanceContext:
    async def test_no_cycles_returns_empty(self, tracking_store: TrackingStore) -> None:
        result = await build_performance_context(tracking_store, "nonexistent-session")
        assert result == ""

    async def test_cycles_with_no_snapshots(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "my-strat", "test", "test")
        await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="my-strat",
            session_id="sess1",
        )
        result = await build_performance_context(tracking_store, "sess1")
        assert "no portfolio snapshots yet" in result

    async def test_cycles_with_snapshots_formats_metrics(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "my-strat", "test", "test")
        cycle_id = await tracking_store.create_cycle(
            harness="test",
            model="test",
            agent_role=AgentRole.AGENT,
            strategy_name="my-strat",
            session_id="sess1",
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cycle_id,
            equity=Decimal("100000"),
            buying_power=Decimal("50000"),
            total_pnl=Decimal("0"),
            session_id="sess1",
        )

        result = await build_performance_context(tracking_store, "sess1")
        assert "P&L:" in result

    async def test_with_round_trips_includes_win_rate_and_expectancy(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess-rt", "my-strat", "test", "test")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("100000"),
            buying_power=Decimal("50000"),
            total_pnl=Decimal("500"),
            session_id="sess-rt",
        )
        await self._round_trip(tracking_store, "sess-rt", 1, datetime.now(UTC))

        result = await build_performance_context(tracking_store, "sess-rt")
        assert "Win Rate:" in result
        assert "Avg P&L/Trade:" in result
        assert "(1 round trip)" in result

    async def _round_trip(self, store: TrackingStore, sid: str, n: int, sold_at: datetime) -> None:
        """A +$10 AAPL round trip whose sell filled at *sold_at*."""
        for side, price, filled_at in (
            ("buy", "100", sold_at - timedelta(minutes=1)),
            ("sell", "110", sold_at),
        ):
            oid = f"{sid}-{n}-{side}"
            await store.record_session_order(
                order_id=oid,
                client_order_id=f"cli-{oid}",
                session_id=sid,
                strategy_name="my-strat",
                symbol="AAPL",
                side=side,
                qty=Decimal("1"),
            )
            with store_clock(filled_at):
                await store.virtual_book.record_fill(oid, Decimal("1"), Decimal(price))

    async def test_recent_line_windows_pnl_and_round_trips(
        self, tracking_store: TrackingStore
    ) -> None:
        """Recent stats window on the exit's fill time, not order placement."""
        now = datetime.now(UTC)
        await tracking_store.create_session("sess-w", "my-strat", "test", "test")
        await seed_snapshot_at(tracking_store, "sess-w", now - timedelta(days=40), Decimal("100"))
        await seed_snapshot_at(tracking_store, "sess-w", now - timedelta(days=1), Decimal("250"))
        await self._round_trip(tracking_store, "sess-w", 1, now - timedelta(days=35))
        await self._round_trip(tracking_store, "sess-w", 2, now - timedelta(days=2))

        result = await build_performance_context(tracking_store, "sess-w")
        assert "Win Rate: 100% (2 round trips)" in result
        assert (
            "Last 30 days — P&L: $+150.00 | Win Rate: 100% (1 round trip) "
            "| Avg P&L/Trade: $+10.00" in result
        )

    async def test_recent_line_omitted_for_young_session(
        self, tracking_store: TrackingStore
    ) -> None:
        now = datetime.now(UTC)
        await tracking_store.create_session("sess-y", "my-strat", "test", "test")
        await seed_snapshot_at(tracking_store, "sess-y", now - timedelta(days=5), Decimal("0"))
        await seed_snapshot_at(tracking_store, "sess-y", now - timedelta(days=1), Decimal("50"))
        result = await build_performance_context(tracking_store, "sess-y")
        assert "Last 30 days" not in result

    async def test_recent_line_no_closed_trades(self, tracking_store: TrackingStore) -> None:
        now = datetime.now(UTC)
        await tracking_store.create_session("sess-n", "my-strat", "test", "test")
        await seed_snapshot_at(tracking_store, "sess-n", now - timedelta(days=40), Decimal("100"))
        await seed_snapshot_at(tracking_store, "sess-n", now - timedelta(days=1), Decimal("40"))
        result = await build_performance_context(tracking_store, "sess-n")
        assert "Last 30 days — P&L: $-60.00 | no closed trades" in result


# ── effective_risk_limits ──────────────────────────────────────────────────


class TestEffectiveRiskLimits:
    def test_no_strategy_overrides(self) -> None:
        settings = make_settings()
        strategy = make_strategy(risk=None)
        result = effective_risk_limits(settings, strategy)
        assert isinstance(result, RiskLimits)

    def test_strategy_overrides_merged(self) -> None:
        settings = make_settings()
        overrides = RiskLimits(blocked_symbols=["GME"])
        strategy = make_strategy(risk=overrides)
        result = effective_risk_limits(settings, strategy)
        assert isinstance(result, RiskLimits)
        assert result.blocked_symbols == ["GME"]

    def test_holds_only_the_limits_for_markets_it_trades(self) -> None:
        settings = make_settings(
            risk=RiskLimits(
                allowed_series=["KXFED"],
                max_event_exposure=Decimal("500"),
                min_dte_days=7,
                max_dte_days=60,
                allow_short=True,
                max_exposure=Decimal("9000"),
            )
        )
        stocks = effective_risk_limits(settings, make_strategy(markets=[MarketType.STOCKS]))
        assert stocks.allow_short
        assert stocks.allowed_series == []
        assert stocks.max_event_exposure is None
        assert (stocks.min_dte_days, stocks.max_dte_days) == (None, None)
        assert stocks.max_exposure == Decimal("9000")
        prediction = effective_risk_limits(settings, make_strategy(markets=[MarketType.PREDICTION]))
        assert not prediction.allow_short
        assert prediction.allowed_series == ["KXFED"]
        assert prediction.max_event_exposure == Decimal("500")
        assert (prediction.min_dte_days, prediction.max_dte_days) == (None, None)
        options = effective_risk_limits(
            settings, make_strategy(markets=[MarketType.STOCKS, MarketType.OPTIONS])
        )
        assert (options.min_dte_days, options.max_dte_days) == (7, 60)

    def test_dropping_a_limit_marks_no_new_field_set(self) -> None:
        settings = make_settings(risk=RiskLimits(max_event_exposure=Decimal("500")))
        result = effective_risk_limits(settings, make_strategy(markets=[MarketType.STOCKS]))
        assert result.max_event_exposure is None
        assert result.model_fields_set == settings.risk.model_fields_set


# ── _contextualize_subagents ─────────────────────────────────────────────────


class TestContextualizeSubagents:
    def test_prepends_date(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents
        from printer.agents.subagents.spec import SubagentSpec

        specs = [SubagentSpec(name="test", description="d", prompt="Original prompt.")]
        now = datetime(2026, 3, 20, 14, 30, tzinfo=UTC)
        result = contextualize_subagents(specs, now, confined_shell=False)
        assert len(result) == 1
        assert result[0].prompt.startswith("Current date: Friday, 2026-03-20 14:30 UTC")
        assert "Original prompt." in result[0].prompt

    def test_empty_list_returns_empty(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents

        result = contextualize_subagents([], datetime(2026, 1, 1, tzinfo=UTC), confined_shell=False)
        assert result == []

    def test_preserves_spec_fields(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents
        from printer.agents.subagents.spec import SubagentSpec

        spec = SubagentSpec(
            name="researcher",
            description="desc",
            prompt="prompt",
            only_these_tools=("get_stock_quote",),
        )
        result = contextualize_subagents(
            [spec], datetime(2026, 1, 1, tzinfo=UTC), confined_shell=False
        )
        assert result[0].name == "researcher"
        assert result[0].description == "desc"
        assert result[0].only_these_tools == ("get_stock_quote",)

    def test_extra_context_appended(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents
        from printer.agents.subagents.spec import SubagentSpec

        specs = [SubagentSpec(name="inv", description="d", prompt="Investigate.")]
        now = datetime(2026, 3, 20, 14, 30, tzinfo=UTC)
        result = contextualize_subagents(
            specs, now, confined_shell=False, extra_context="Database schema:\ntables(id)"
        )
        prompt = result[0].prompt
        assert prompt.startswith("Current date:")
        assert "Investigate." in prompt
        assert prompt.endswith("Database schema:\ntables(id)")

    def test_extra_context_none_unchanged(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents
        from printer.agents.subagents.spec import SubagentSpec

        specs = [SubagentSpec(name="t", description="d", prompt="Hello.")]
        now = datetime(2026, 1, 1, tzinfo=UTC)
        result_default = contextualize_subagents(specs, now, confined_shell=False)
        result_none = contextualize_subagents(specs, now, confined_shell=False, extra_context=None)
        assert result_default[0].prompt == result_none[0].prompt

    def test_a_confined_subagent_with_a_shell_is_told_where_temp_files_go(self) -> None:
        from printer.agents.subagents.effective import contextualize_subagents
        from printer.agents.subagents.spec import SubagentSpec
        from printer.support.sandbox import TMP_GUIDANCE

        specs = [SubagentSpec(name="t", description="d", prompt="Hello.")]
        now = datetime(2026, 1, 1, tzinfo=UTC)
        (told,) = contextualize_subagents(specs, now, confined_shell=True, extra_context="Schema.")
        assert told.prompt.endswith(f"Hello.\n\n{TMP_GUIDANCE}\n\nSchema.")
        (untold,) = contextualize_subagents(specs, now, confined_shell=False)
        assert TMP_GUIDANCE not in untold.prompt


# ── get_effective_subagents ─────────────────────────────────────────────────


class TestGetEffectiveSubagentsFiltering:
    """Test that get_effective_subagents filters by strategy market types and role."""

    def test_prediction_only_agent_excluded_for_stocks_strategy(self) -> None:
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec

        events_agent = SubagentSpec(
            name="event-agent",
            description="Prediction only",
            prompt="...",
            markets=frozenset({MarketType.PREDICTION}),
        )
        universal_agent = SubagentSpec(
            name="universal-agent",
            description="All markets",
            prompt="...",
        )

        with _patch(
            "printer.agents.subagents.effective.SUBAGENTS", [events_agent, universal_agent]
        ):
            settings = make_settings()
            stocks_strategy = make_strategy(markets=["stocks"])
            subagents = get_effective_subagents(settings, stocks_strategy)

        agent_names = [s.name for s in subagents]
        assert "universal-agent" in agent_names
        assert "event-agent" not in agent_names

    def test_prediction_strategy_includes_prediction_specs(self) -> None:
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec

        events_agent = SubagentSpec(
            name="event-agent",
            description="Prediction only",
            prompt="...",
            markets=frozenset({MarketType.PREDICTION}),
        )

        with _patch("printer.agents.subagents.effective.SUBAGENTS", [events_agent]):
            settings = make_settings()
            events_strategy = make_strategy(markets=["prediction"])
            subagents = get_effective_subagents(settings, events_strategy)

        assert len(subagents) == 1
        assert subagents[0].name == "event-agent"

    def test_empty_markets_means_all(self) -> None:
        """Spec with empty markets frozenset is available to any strategy."""
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec

        universal = SubagentSpec(name="uni", description="d", prompt="...")

        with _patch("printer.agents.subagents.effective.SUBAGENTS", [universal]):
            settings = make_settings()
            strategy = make_strategy(markets=["prediction"])
            subagents = get_effective_subagents(settings, strategy)

        assert len(subagents) == 1
        assert subagents[0].name == "uni"

    def test_role_filtering_excludes_agent_only_spec(self) -> None:
        """A spec with roles={AGENT} is excluded when called with DREAMER role."""
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec
        from printer.support.types import AgentRole

        agent_only = SubagentSpec(
            name="agent-sub",
            description="d",
            prompt="...",
            roles=frozenset({AgentRole.AGENT}),
        )
        universal = SubagentSpec(name="universal", description="d", prompt="...")

        with _patch("printer.agents.subagents.effective.SUBAGENTS", [agent_only, universal]):
            settings = make_settings()
            strategy = make_strategy()
            subagents = get_effective_subagents(settings, strategy, role=AgentRole.DREAMER)

        names = [s.name for s in subagents]
        assert "universal" in names
        assert "agent-sub" not in names

    def test_role_filtering_includes_matching_role(self) -> None:
        """A spec with roles={DREAMER} is included when called with DREAMER role."""
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec
        from printer.support.types import AgentRole

        dreamer_sub = SubagentSpec(
            name="dreamer-sub",
            description="d",
            prompt="...",
            roles=frozenset({AgentRole.DREAMER}),
        )

        with _patch("printer.agents.subagents.effective.SUBAGENTS", [dreamer_sub]):
            settings = make_settings()
            strategy = make_strategy()
            subagents = get_effective_subagents(settings, strategy, role=AgentRole.DREAMER)

        assert len(subagents) == 1
        assert subagents[0].name == "dreamer-sub"

    def test_strategy_none_excludes_market_specific_specs(self) -> None:
        """When strategy is None, universal specs pass but market-specific ones are excluded."""
        from unittest.mock import patch as _patch

        from printer.agents.subagents.effective import get_effective_subagents
        from printer.agents.subagents.spec import SubagentSpec
        from printer.support.types import MarketType

        universal_sub = SubagentSpec(name="uni-sub", description="d", prompt="...")
        crypto_sub = SubagentSpec(
            name="crypto-sub",
            description="d",
            prompt="...",
            markets=frozenset({MarketType.CRYPTO}),
        )

        with _patch("printer.agents.subagents.effective.SUBAGENTS", [universal_sub, crypto_sub]):
            settings = make_settings()
            subagents = get_effective_subagents(settings, role=AgentRole.OPS_MONITOR)

        assert [s.name for s in subagents] == ["uni-sub"]


async def _new_session(store: TrackingStore, strategy: Strategy, settings: Settings) -> str:
    """Create the row of a new session for run_strategy_loop, as the manager does."""
    session_id = generate_id()
    await store.create_session(
        session_id,
        strategy.name,
        strategy.harness,
        resolved_agent_model(strategy.model, strategy.harness, settings.models),
        market=strategy.market_types,
    )
    return session_id


# ── run_cycle ───────────────────────────────────────────────────────────────


class TestRunCycle:
    def _broker_patch(self) -> Any:
        """The broker patch run_cycle tests share."""
        return patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client())

    async def test_success_path(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="Agent completed successfully",
            exit_code=0,
            metadata={},
        )

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert result.exited_clean
        assert result.output == "Agent completed successfully"
        mock_harness.run.assert_called_once()

        # Verify cycle was tracked
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].status == CycleStatus.COMPLETED

    async def test_a_cycle_row_records_its_limits_mode_and_agent(
        self, tracking_store: TrackingStore
    ) -> None:
        """What the dashboard's risk panel and the trading-mode check read back."""
        from printer.tracking.models import TRADING_MODE_SNAPSHOT_KEY

        settings = make_settings(unrestricted=True)
        strategy = make_strategy()
        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="ok", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        cycle = (await tracking_store.list_cycles())[0]
        assert cycle.config_snapshot == {
            "risk_limits": RiskLimits().model_dump(mode="json"),
            TRADING_MODE_SNAPSHOT_KEY: "paper",
        }
        run = await tracking_store.get_agent_run(cycle.id)
        assert run is not None and run["harness"] and run["model"] and run["effort"]

    @pytest.mark.parametrize("light_dream", [True, False])
    async def test_running_memory_reaches_the_agent_only_with_the_light_dream_on(
        self, tracking_store: TrackingStore, light_dream: bool
    ) -> None:
        """A light dream switched off leaves its last memory out of the prompt, and
        the system rules stop describing one."""
        from printer.support.utils import split_stored_prompt

        strategy = make_strategy()
        session_id = "sess-memory"
        await tracking_store.create_session(session_id, strategy.name, "claude_agent_sdk", "opus")
        await seed_light_dream_entry(
            tracking_store, session_id=session_id, content="MEMORY-MARKER-7"
        )
        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="ok", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                make_settings(light_dream_enabled=light_dream),
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id=session_id,
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        system, prompt = split_stored_prompt((await tracking_store.list_cycles())[0].prompt)
        assert ("MEMORY-MARKER-7" in prompt) is light_dream
        assert ("running memory" in system.lower()) is light_dream

    async def test_clean_exit_without_a_report_still_acks_operator_messages(
        self, tracking_store: TrackingStore
    ) -> None:
        """The agent read the directive and acted on it — the report just didn't
        parse. Leaving it unacknowledged re-injects it next cycle and has the
        agent act twice, which for a directive like "flatten SOL" is a second
        trade."""
        settings = make_settings()
        strategy = make_strategy()

        session_id = "sess-ack"
        await tracking_store.create_session(session_id, strategy.name, "claude_agent_sdk", "opus")
        await tracking_store.add_operator_message(session_id, "flatten the SOL position")

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id=session_id,
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert result.exited_clean
        assert result.structured_output is None
        assert await tracking_store.get_unacknowledged_messages(session_id) == []

    async def test_cycle_hook_output_reaches_stored_prompt(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        monkeypatch.setattr("printer.support.paths.WORKSPACES_DIR", tmp_path)
        settings = make_settings(unrestricted=True)
        strategy = make_strategy()
        session_id = "sess-hook"
        workspace = tmp_path / session_id
        workspace.mkdir()
        (workspace / "on_cycle_start.py").write_text('print("HOOK-MARKER-42")')

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="ok", exit_code=0, metadata={})
        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id=session_id,
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        cycles = await tracking_store.list_cycles()
        assert "## Cycle-Start Hook (your on_cycle_start.py)" in cycles[0].prompt
        assert "HOOK-MARKER-42" in cycles[0].prompt

        # The hook's agent_runs row is linked to the cycle it fed.
        hook_runs = await tracking_store.list_agent_runs(agent_types=[AgentRole.HOOK])
        assert len(hook_runs) == 1
        assert hook_runs[0]["session_id"] == session_id
        assert hook_runs[0]["cycle_id"] == cycles[0].id
        assert hook_runs[0]["status"] == "completed"

    async def test_failed_run_salvages_submitted_output(
        self, tracking_store: TrackingStore
    ) -> None:
        """A report the agent submitted before the run died (timeout, stall,
        provider error — any harness) must ride the result and persist as
        DEGRADED: the work landed, only the teardown failed. The error stays on
        the row so the teardown failure is still visible."""
        settings = make_settings()
        strategy = make_strategy()

        async def run_then_die(*args: Any, **kwargs: Any) -> AgentResult:
            # Simulate: agent called submit_output, then the harness timed out.
            kwargs["output_capture"].value = CycleReport(
                summary="submitted before hang", wait_seconds=60
            )
            return AgentResult(
                output="", exit_code=1, error="Agent timed out after 1s", error_type="timeout"
            )

        mock_harness = harness_mock()
        mock_harness.run.side_effect = run_then_die

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert not result.exited_clean
        assert isinstance(result.structured_output, CycleReport)
        assert result.structured_output.summary == "submitted before hang"
        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.DEGRADED
        assert cycles[0].error == "Agent timed out after 1s"
        assert cycles[0].structured_output is not None
        assert "submitted before hang" in cycles[0].structured_output

    async def test_reuses_supplied_agent_harness(self, tracking_store: TrackingStore) -> None:
        """run_cycle runs the harness the session loop supplies — the loop reuses
        one across cycles, which keeps the provider's prompt-cache key + HTTP
        connection warm."""
        settings = make_settings()
        strategy = make_strategy()

        supplied = harness_mock()
        supplied.run.return_value = AgentResult(output="ok", exit_code=0, metadata={})

        with patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client()):
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=supplied,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert result.exited_clean
        supplied.run.assert_called_once()

    @pytest.mark.parametrize(
        ("harness_type", "budget_enforced"),
        [(AgentHarnessType.CLAUDE_AGENT_SDK, True), (AgentHarnessType.SCRIPTED, False)],
    )
    async def test_run_identity_is_the_harness(
        self,
        tracking_store: TrackingStore,
        harness_type: AgentHarnessType,
        budget_enforced: bool,
    ) -> None:
        """The cycle's bearer names the harness that runs it, as the cycle row does,
        not the strategy's own model and effort; only a scripted run's budget is inert."""
        settings = make_settings()
        strategy = make_strategy(model="strategy-model", effort="low")
        registry = RunContextRegistry()
        harness = harness_mock(harness_type, model="harness-model", effort="high")
        seen: list[Any] = []

        async def run(prompt: str, mcp_config: McpConfig, *args: object, **kwargs: object) -> Any:
            seen.append(registry.lookup(mcp_config.bearer_token))
            return AgentResult(output="ok", exit_code=0, metadata={})

        harness.run.side_effect = run
        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=harness,
                stop_requested=asyncio.Event(),
            )

        [context] = seen
        assert (context.harness, context.model, context.effort) == (
            harness_type,
            "harness-model",
            "high",
        )
        assert context.tool_budget.enforced is budget_enforced
        [cycle] = await tracking_store.list_cycles()
        assert (cycle.harness, cycle.model) == (harness_type.value, "harness-model")

    async def test_exposed_tools_persisted_for_main_cycle(
        self, tracking_store: TrackingStore
    ) -> None:
        """The orchestrator must persist the precomputed visible-tool allowlist
        into ``agent_runs.exposed_tools`` so /runs/{id} can audit what the
        agent could see this cycle. Guards against silent drift in the audit-write
        path on the highest-traffic production loop."""
        import json

        from tests.helpers import make_populated_registry

        settings = make_settings()
        strategy = make_strategy()
        registry = await make_populated_registry(settings=settings, store=tracking_store)

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="ok", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        # The cycle's agent_runs row carries the audit list.
        rows = await tracking_store.list_agent_runs(agent_types=[AgentRole.AGENT], session_id=None)
        assert len(rows) == 1
        exposed = rows[0]["exposed_tools"]
        assert exposed is not None, "agent_runs.exposed_tools must be persisted"
        names = set(json.loads(exposed))
        assert "save_note" in names, f"main cycle should see save_note; got {sorted(names)[:5]}..."

    async def test_failure_path(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="", exit_code=1, error="harness error")

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert not result.exited_clean

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].status == CycleStatus.FAILED

    async def test_rate_limited_abort_persists_distinct_status(
        self, tracking_store: TrackingStore
    ) -> None:
        """A rate-limit abort is a throttle, not a session failure — it must
        persist as RATE_LIMITED so dashboards and ops scans don't conflate it
        with genuine failures. Applies whatever the harness and its sign-in."""
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="",
            exit_code=1,
            error="Agent run aborted: Anthropic API returned an error (rate_limit) mid-stream",
            error_type="rate_limit",
        )

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert not result.exited_clean

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].status == CycleStatus.RATE_LIMITED
        assert cycles[0].error is not None and "rate_limit" in cycles[0].error

    async def test_output_model_post_hook_surfaces_capture(
        self, tracking_store: TrackingStore
    ) -> None:
        """For harnesses that route output via ``submit_output``, the server
        tool writes to the session's ``OutputCapture`` and the harness reads
        the slot to populate ``AgentResult.structured_output``."""
        from printer.harnesses.models import CycleReport

        strategy = make_strategy(harness="claude_agent_sdk")  # needs_output_model=True
        settings = make_settings()
        registry = RunContextRegistry()
        expected = CycleReport(summary="from registry", next_cycle_plan="next", wait_seconds=60)

        mock_harness = harness_mock()

        async def fake_run(*_args: object, **_kwargs: object) -> AgentResult:
            # Simulate the submit_output flow: agent calls submit_output (server writes
            # to the session's OutputCapture); then the harness reads the slot
            # and surfaces it on AgentResult.structured_output.
            sessions = registered_contexts(registry)
            (sess,) = [s for s in sessions if s.output_capture is not None]
            assert sess.output_capture is not None
            sess.output_capture.value = expected
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=sess.output_capture.value,
            )

        mock_harness.run = fake_run  # replace AsyncMock with our coroutine

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert result.exited_clean
        assert isinstance(result.structured_output, CycleReport)
        assert result.structured_output.summary == "from registry"
        # Session deregistered after the cycle — slot+session both released.
        assert len(registry) == 0

    @pytest.mark.parametrize("harness_type", ["codex", "noop"])
    async def test_native_channel_harness_is_asked_for_a_cycle_report(
        self, tracking_store: TrackingStore, harness_type: str
    ) -> None:
        """A harness without submit_output reports through its own schema channel,
        so the cycle names CycleReport to it too: no output model means raw text."""
        from printer.harnesses.models import CycleReport

        mock_harness = harness_mock(AgentHarnessType(harness_type))
        mock_harness.run.return_value = AgentResult(
            output="", structured_output=CycleReport(summary="s", wait_seconds=60)
        )
        with self._broker_patch():
            await run_cycle(
                make_strategy(harness=harness_type),
                make_settings(),
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        assert mock_harness.run.await_args.kwargs["output_model"] is CycleReport

    async def test_os_error_captured(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.side_effect = OSError("connection refused")

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )
            result = outcome.result

        assert not result.exited_clean
        assert "connection refused" in result.error

        cycles = await tracking_store.list_cycles()
        assert cycles[0].status == CycleStatus.FAILED

    async def test_session_id_passed_to_harness(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-sid",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        # session_id is the third positional arg to harness.run()
        call_args = mock_harness.run.call_args[0]
        assert call_args[2] == "test-sid"

    async def test_mcp_config_has_bearer_token(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        # MCP config is the second positional arg
        call_args = mock_harness.run.call_args[0]
        mcp_config = call_args[1]
        assert isinstance(mcp_config, McpConfig)
        assert mcp_config.trading_url == _TEST_MCP_URL
        assert mcp_config.bearer_token

    async def test_unrestricted_flag_passed(self, tracking_store: TrackingStore) -> None:
        settings = make_settings(unrestricted=True)
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        call_kwargs = mock_harness.run.call_args[1]
        assert call_kwargs["tool_access"] == ToolAccess.UNRESTRICTED

    async def test_unrestricted_false_by_default(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        call_kwargs = mock_harness.run.call_args[1]
        assert call_kwargs["tool_access"] == ToolAccess.RESTRICTED

    async def test_session_id_passed_to_store(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-sess",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].session_id == "test-sess"

    async def test_cancelled_cycle_marked_failed(self, tracking_store: TrackingStore) -> None:
        """CancelledError (force stop) should mark the cycle as FAILED, not leave it running."""
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.side_effect = asyncio.CancelledError()

        with self._broker_patch(), pytest.raises(asyncio.CancelledError):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].status == CycleStatus.FAILED
        assert cycles[0].error == CANCELLED_CYCLE_ERROR

    async def test_returned_failure_during_shutdown_stamped_interrupted(
        self, tracking_store: TrackingStore
    ) -> None:
        """The deploy path: the listener closes under a live cycle, the harness
        absorbs the transport error and returns a failed result. The row must
        carry the platform marker, not an error blaming the agent's own work."""
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="", exit_code=1, error="ConnectError: All connection attempts failed"
        )
        shutdown = asyncio.Event()
        shutdown.set()

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                stop_requested=shutdown,
                harness=mock_harness,
            )
            result = outcome.result

        assert result.error == INTERRUPTED_CYCLE_ERROR
        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.FAILED
        assert cycles[0].error == INTERRUPTED_CYCLE_ERROR

    async def test_raised_failure_during_shutdown_salvages_report_and_acks(
        self, tracking_store: TrackingStore
    ) -> None:
        """A harness that dies of the shutdown gets the platform marker, and a
        report submitted before the kill persists — with the consumed prompt's
        operator messages acknowledged so resume doesn't act on them twice."""
        settings = make_settings()
        strategy = make_strategy()

        session_id = "sess-shutdown-ack"
        await tracking_store.create_session(session_id, strategy.name, "claude_agent_sdk", "opus")
        await tracking_store.add_operator_message(session_id, "flatten the SOL position")

        async def submit_then_die(*args: Any, **kwargs: Any) -> AgentResult:
            kwargs["output_capture"].value = CycleReport(
                summary="submitted before kill", wait_seconds=60
            )
            raise OSError("connection refused")

        mock_harness = harness_mock()
        mock_harness.run.side_effect = submit_then_die
        shutdown = asyncio.Event()
        shutdown.set()

        with self._broker_patch():
            outcome = await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id=session_id,
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                stop_requested=shutdown,
                harness=mock_harness,
            )
            result = outcome.result

        assert result.error == INTERRUPTED_CYCLE_ERROR
        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.FAILED
        assert cycles[0].error == INTERRUPTED_CYCLE_ERROR
        assert cycles[0].structured_output is not None
        assert "submitted before kill" in cycles[0].structured_output
        assert await tracking_store.get_unacknowledged_messages(session_id) == []

    async def test_absorbed_force_stop_cancel_stamped_cancelled(
        self, tracking_store: TrackingStore
    ) -> None:
        """A force-stop cancel the harness absorbs into an ordinary failed
        result (no shutdown event — single-session force stop) still gets the
        cancel marker: ``cancelling()`` stays raised on the task."""
        settings = make_settings()
        strategy = make_strategy()

        async def swallow_cancel(*args: Any, **kwargs: Any) -> AgentResult:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            return AgentResult(output="", exit_code=1, error="ReadError: connection lost")

        mock_harness = harness_mock()
        mock_harness.run.side_effect = swallow_cancel

        try:
            with self._broker_patch():
                outcome = await run_cycle(
                    strategy,
                    settings,
                    tracking_store,
                    RunContextRegistry(),
                    _TEST_MCP_URL,
                    session_id="test-session",
                    arrival=make_arrival(),
                    session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                    harness=mock_harness,
                    stop_requested=asyncio.Event(),
                )
                result = outcome.result
        finally:
            task = asyncio.current_task()
            assert task is not None
            while task.cancelling():
                task.uncancel()

        assert result.error == CANCELLED_CYCLE_ERROR
        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.FAILED
        assert cycles[0].error == CANCELLED_CYCLE_ERROR

    async def test_cancel_during_shutdown_stamped_interrupted(
        self, tracking_store: TrackingStore
    ) -> None:
        """A cancel that lands while shutdown is signalled is the deploy's
        force-stop phase — recorded as interrupted, not an operator cancel."""
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        mock_harness.run.side_effect = asyncio.CancelledError()
        shutdown = asyncio.Event()
        shutdown.set()

        with self._broker_patch(), pytest.raises(asyncio.CancelledError):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                stop_requested=shutdown,
                harness=mock_harness,
            )

        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.FAILED
        assert cycles[0].error == INTERRUPTED_CYCLE_ERROR

    async def test_setup_window_cancel_stamps_cancelled(
        self, tracking_store: TrackingStore
    ) -> None:
        """A force-stop during cycle setup (before the harness runs) must not
        leave ``error=str(CancelledError()) == ''``, which would count toward
        the resume failure streak."""
        settings = make_settings()
        strategy = make_strategy()

        mock_harness = harness_mock()
        with (
            self._broker_patch(),
            patch.object(tracking_store, "update_agent_run", side_effect=asyncio.CancelledError()),
            pytest.raises(asyncio.CancelledError),
        ):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        cycles = await tracking_store.list_cycles()
        assert cycles[0].status is CycleStatus.FAILED
        assert cycles[0].error == CANCELLED_CYCLE_ERROR

    async def test_cancel_during_post_cycle_snapshot_keeps_the_completed_cycle(
        self, tracking_store: TrackingStore
    ) -> None:
        """A force-stop landing in the post-cycle snapshot leaves the completed
        cycle, its report and the acknowledged directive as they are — on a
        harness with no submit_output capture to salvage the report from."""
        strategy = make_strategy(harness="codex")
        session_id = "sess-snapshot-cancel"
        await tracking_store.create_session(session_id, strategy.name, "codex", "gpt")
        await tracking_store.add_operator_message(session_id, "trim NVDA")

        mock_harness = harness_mock(AgentHarnessType.CODEX)
        mock_harness.run.return_value = AgentResult(
            output="", structured_output=CycleReport(summary="trimmed NVDA", wait_seconds=600)
        )
        in_snapshot = asyncio.Event()

        async def hung_snapshot(*_: object, **__: object) -> None:
            in_snapshot.set()
            await asyncio.Event().wait()

        with self._broker_patch(), patch("printer.core.cycle.snapshot_portfolio", hung_snapshot):
            cycle = asyncio.create_task(
                run_cycle(
                    strategy,
                    make_settings(),
                    tracking_store,
                    RunContextRegistry(),
                    _TEST_MCP_URL,
                    session_id=session_id,
                    arrival=make_arrival(),
                    session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                    harness=mock_harness,
                    stop_requested=asyncio.Event(),
                )
            )
            await in_snapshot.wait()
            cycle.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cycle

        [row] = await tracking_store.list_cycles()
        assert row.status is CycleStatus.COMPLETED
        assert row.structured_output is not None
        assert "trimmed NVDA" in row.structured_output
        assert await tracking_store.get_unacknowledged_messages(session_id) == []

    async def test_cancel_after_the_final_write_leaves_the_directive_acknowledged(
        self, tracking_store: TrackingStore
    ) -> None:
        """The consumed prompt is acknowledged before the final write, so a cancel
        landing on that write can't leave a directive the agent acted on to be
        delivered again — on a harness with no report to salvage it by."""
        strategy = make_strategy(harness="codex")
        session_id = "sess-final-write-cancel"
        await tracking_store.create_session(session_id, strategy.name, "codex", "gpt")
        await tracking_store.add_operator_message(session_id, "trim NVDA")

        mock_harness = harness_mock(AgentHarnessType.CODEX)
        mock_harness.run.return_value = AgentResult(output="trimmed NVDA")
        real_complete_cycle = tracking_store.complete_cycle

        async def cancelled_after_completed_write(
            cycle_id: str, status: CycleStatus, **kwargs: Any
        ) -> None:
            await real_complete_cycle(cycle_id, status, **kwargs)
            if status is CycleStatus.COMPLETED:
                raise asyncio.CancelledError

        with (
            self._broker_patch(),
            patch.object(tracking_store, "complete_cycle", cancelled_after_completed_write),
            pytest.raises(asyncio.CancelledError),
        ):
            await run_cycle(
                strategy,
                make_settings(),
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id=session_id,
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        assert await tracking_store.get_unacknowledged_messages(session_id) == []

    async def test_setup_failure_cancels_the_rest_of_setup(
        self, tracking_store: TrackingStore
    ) -> None:
        """One setup step failing must not leave the others (the cycle-start hook's
        subprocess, enrichment on the cycle's market-data clients) running on."""
        started = {name: asyncio.Event() for name in ("hook", "enrichment")}
        cancelled: list[str] = []

        def outlives_the_cycle(name: str) -> Callable[..., Awaitable[None]]:
            async def run(*_: object, **__: object) -> None:
                started[name].set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(name)
                    raise

            return run

        async def broker_clock_down(*_: object, **__: object) -> None:
            for event in started.values():
                await event.wait()
            raise ConnectionError("broker clock 503")

        alpaca = mock_alpaca_client()
        alpaca.get_clock.side_effect = broker_clock_down
        mock_harness = harness_mock()
        with (
            self._broker_patch(),
            patch("printer.core.cycle_inputs.run_cycle_start_hook", outlives_the_cycle("hook")),
            patch(
                "printer.core.cycle_inputs.fetch_universe_enrichment",
                outlives_the_cycle("enrichment"),
            ),
            pytest.raises(ConnectionError, match="broker clock 503"),
        ):
            await run_cycle(
                make_strategy(),
                make_settings(),
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=alpaca),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        assert sorted(cancelled) == ["enrichment", "hook"]
        mock_harness.run.assert_not_called()

    async def test_alpaca_failure_propagates(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()

        mock_alpaca = AsyncMock()
        mock_alpaca.name = BrokerName.ALPACA
        mock_alpaca.get_account_summary.return_value = (
            Decimal("100000"),
            Decimal("100000"),
            Decimal("100000"),
        )
        mock_alpaca.get_clock.side_effect = ConnectionError("Alpaca unreachable")

        mock_harness = harness_mock()
        with pytest.raises(ConnectionError, match="Alpaca unreachable"):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                RunContextRegistry(),
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        mock_harness.run.assert_not_called()


# ── Subagent tool resolution ──────────────────────────────────────────────


class TestSubagentToolResolution:
    """Tests for the subagent tool filter resolution in run_cycle."""

    def _broker_patch(self) -> Any:
        """The broker patch run_cycle tests share."""
        return patch("printer.brokers.AlpacaBroker", return_value=mock_alpaca_client())

    def _mock_harness(self) -> AsyncMock:
        mock = harness_mock()
        mock.run.return_value = AgentResult(output="done", exit_code=0, metadata={})
        return mock

    async def test_subagent_with_only_these_tools_gets_token(
        self, tracking_store: TrackingStore
    ) -> None:
        """Subagents with only_these_tools get mcp_token and parent_tool_names."""
        settings = make_settings()
        strategy = make_strategy()

        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {
                "get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True),
                "place_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False),
            }
        )

        mock_harness = self._mock_harness()
        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        # Inspect the subagents kwarg passed to harness.run
        call_kwargs = mock_harness.run.call_args[1]
        subagents = call_kwargs["subagents"]

        # The researcher has only_these_tools=("readonly",)
        researcher = next((s for s in subagents if s.name == "researcher"), None)
        if researcher is not None:
            assert researcher.mcp_token != ""
            assert "get_quote" in researcher.parent_tool_names
            assert "place_order" in researcher.parent_tool_names

    async def test_every_effective_subagent_gets_its_own_token(
        self, tracking_store: TrackingStore
    ) -> None:
        """Every resolved subagent — including inherit-parent general-purpose —
        is registered with its own bearer; no spec passes through tokenless."""
        settings = make_settings()
        strategy = make_strategy()

        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {"get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True)}
        )

        mock_harness = self._mock_harness()
        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        call_kwargs = mock_harness.run.call_args[1]
        subagents = call_kwargs["subagents"]

        assert subagents  # general-purpose is always effective
        for s in subagents:
            assert s.mcp_token != ""

    async def test_empty_resolution_gets_zero_tools(self, tracking_store: TrackingStore) -> None:
        """When only_these_tools resolves to nothing, subagent gets sentinel (zero tools)."""
        from printer.agents.subagents.spec import SubagentSpec

        settings = make_settings()
        strategy = make_strategy()

        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {"place_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False)}
        )

        # Capture the sub-session inside the harness mock (before deregistration).
        captured_sessions: list[tuple[str, object]] = []

        async def _capture_run(*args: object, **kwargs: object) -> AgentResult:
            for s in kwargs.get("subagents", []):
                session = registry.lookup(s.mcp_token) if s.mcp_token else None
                captured_sessions.append((s.mcp_token, session))
            return AgentResult(output="done", exit_code=0, metadata={})

        mock_harness = harness_mock()
        mock_harness.run.side_effect = _capture_run

        no_match_spec = SubagentSpec(
            name="no_match",
            description="No tools",
            prompt="Analyze.",
            only_these_tools=("readonly",),
        )
        with (
            self._broker_patch(),
            patch(
                "printer.core.cycle.get_effective_subagents",
                return_value=[no_match_spec],
            ),
        ):
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        call_kwargs = mock_harness.run.call_args[1]
        subagents = call_kwargs["subagents"]
        no_match = next(s for s in subagents if s.name == "no_match")
        # Should still get a token (for the zero-tools MCP run context)
        assert no_match.mcp_token != ""

        # The sub-session captured during run should have sentinel only_these_tools
        assert len(captured_sessions) == 1
        _token, sub_context = captured_sessions[0]
        assert sub_context is not None
        assert sub_context.only_these_tools == ("^$",)

    async def test_subagent_tokens_deregistered(self, tracking_store: TrackingStore) -> None:
        """Subagent tokens are cleaned up after cycle completes."""
        settings = make_settings()
        strategy = make_strategy()

        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {
                "get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True),
                "place_order": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=False),
            }
        )

        mock_harness = self._mock_harness()
        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        # All tokens (main + subagent) should be deregistered
        assert len(registry) == 0

    async def test_subagent_tokens_deregistered_on_error(
        self, tracking_store: TrackingStore
    ) -> None:
        """Subagent tokens are cleaned up even if the harness errors."""
        settings = make_settings()
        strategy = make_strategy()

        registry = RunContextRegistry()
        registry.set_tool_catalog(
            {"get_quote": ToolMeta(tags=frozenset({"stocks", "readonly"}), read_only_hint=True)}
        )

        mock_harness = harness_mock()
        mock_harness.run.side_effect = OSError("connection refused")

        with self._broker_patch():
            await run_cycle(
                strategy,
                settings,
                tracking_store,
                registry,
                _TEST_MCP_URL,
                session_id="test-session",
                arrival=make_arrival(),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                harness=mock_harness,
                stop_requested=asyncio.Event(),
            )

        assert len(registry) == 0


# ── run_strategy_loop ──────────────────────────────────────────────────────


class TestRunStrategyLoop:
    async def test_the_attempt_that_auto_stops_logs_its_end(
        self, tracking_store: TrackingStore
    ) -> None:
        """An attempt that returns logs its end, the one whose failure stops the
        session included, before the stop."""
        with structlog.testing.capture_logs() as captured:
            await _drive_loop(
                tracking_store, _failed_result(), max_cycles=10, max_consecutive_failures=2
            )
        marks = {"cycle_starting", "cycle_ended", "session_auto_stopped"}
        assert [e["event"] for e in captured if e["event"] in marks] == [
            "cycle_starting",
            "cycle_ended",
            "cycle_starting",
            "cycle_ended",
            "session_auto_stopped",
        ]
        stopped_end = [e for e in captured if e["event"] == "cycle_ended"][-1]
        assert (stopped_end["success"], stopped_end["exited_clean"]) == (False, False)

    async def test_max_cycles_limits_loop(self, tracking_store: TrackingStore) -> None:
        """Loop exits cleanly after max_cycles is reached."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="done",
            exit_code=0,
            metadata={},
            structured_output=CycleReport(summary="ok", wait_seconds=0.01),
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=2,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Should have run exactly 2 cycles then exited
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 2

        # Session should be stopped
        sessions = await tracking_store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].status == SessionStatus.STOPPED

        # Teardown releases the harness's pooled resources
        mock_harness.aclose.assert_awaited_once()

    @pytest.mark.parametrize(
        ("max_cycles", "trip_shutdown", "expected"),
        [
            (2, False, StopReason.MAX_CYCLES),
            (None, True, StopReason.GRACEFUL),
        ],
    )
    async def test_loop_records_why_it_stopped(
        self,
        tracking_store: TrackingStore,
        max_cycles: int | None,
        trip_shutdown: bool,
        expected: StopReason,
    ) -> None:
        """A cap and a signalled stop leave different marks in the audit log.

        The loop distinguishes them through ``while/else`` — the ``else`` runs
        only when the condition goes false, never on a ``break``.
        """
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        async def mock_run(*_args: object, **_kwargs: object) -> AgentResult:
            if trip_shutdown:
                shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with patch("printer.core.orchestrator._get_harness", return_value=mock_harness):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=max_cycles,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        sessions = await tracking_store.list_sessions()
        events = await tracking_store.get_session_lifecycle_events(sessions[0].id)
        assert [(e.event, e.reason) for e in events] == [(LifecycleEvent.STOPPED, expected.value)]

    async def test_respects_shutdown_event(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        # Set shutdown after the first harness.run call
        original_run = mock_harness.run

        async def run_then_shutdown(*args: object, **kwargs: object) -> AgentResult:
            result = await original_run(*args, **kwargs)
            shutdown.set()
            return result

        mock_harness.run = run_then_shutdown

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Should have completed exactly one cycle
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1

    async def test_uses_structured_wait_seconds(self, tracking_store: TrackingStore) -> None:
        """Verify the loop picks up wait_seconds from CycleReport and persists
        a matching next_wake_at (proving it used the structured value)."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(
                    summary="cycle done",
                    wait_seconds=300,
                ),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        # next_wake_at should be ~300s in the future (±5s tolerance)
        assert cycles[0].next_wake_at is not None
        delta = (cycles[0].next_wake_at - datetime.now(UTC)).total_seconds()
        assert 290 < delta < 310

    async def test_structured_output_threads_through_cycles(
        self, tracking_store: TrackingStore
    ) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        captured_prompts: list[str] = []

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            captured_prompts.append(prompt)
            shutdown.set()
            return AgentResult(
                output="raw output text",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(
                    summary="Bought AAPL",
                    next_cycle_plan="Monitor positions",
                    wait_seconds=0.01,
                ),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # First cycle should not have previous report context
        assert len(captured_prompts) == 1

    async def test_uses_structured_wake_at(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        target_wake = datetime.now(UTC) + timedelta(seconds=1800)

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(
                    summary="cycle done",
                    wait_seconds=60,  # should be ignored — wake_at takes priority
                    wake_at=target_wake,
                ),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1

    async def test_session_id_shared_across_cycles(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        cycle_count = 0

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            nonlocal cycle_count
            cycle_count += 1
            if cycle_count >= 2:
                shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 2
        # Both cycles share the same session_id
        assert cycles[0].session_id == cycles[1].session_id
        assert cycles[0].session_id != ""

    async def test_session_created_and_stopped(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Session should exist and be stopped
        sessions = await tracking_store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].status == SessionStatus.STOPPED
        assert sessions[0].cycle_count == 1
        assert sessions[0].ended_at is not None

    async def test_next_wake_at_persisted(self, tracking_store: TrackingStore) -> None:
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=60),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Cycle should have next_wake_at set
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].next_wake_at is not None

    async def test_baseline_snapshot_at_session_start(self, tracking_store: TrackingStore) -> None:
        """A portfolio snapshot with cycle_id=None is created at session start."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="done",
            exit_code=0,
            metadata={},
            structured_output=CycleReport(summary="ok", wait_seconds=0.01),
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        sessions = await tracking_store.list_sessions()
        assert len(sessions) == 1
        session_id = sessions[0].id

        snapshots = await tracking_store.get_portfolio_snapshots(session_id=session_id)
        # Should have 2 snapshots: baseline + end-of-cycle
        assert len(snapshots) == 2

        # One should have cycle_id=None (the baseline)
        baseline = [s for s in snapshots if s.cycle_id is None]
        assert len(baseline) == 1
        assert baseline[0].session_id == session_id

        # One should have a cycle_id (end-of-cycle)
        cycle_snap = [s for s in snapshots if s.cycle_id is not None]
        assert len(cycle_snap) == 1
        assert cycle_snap[0].session_id == session_id

    async def test_auto_stops_after_max_consecutive_failures(
        self, tracking_store: TrackingStore
    ) -> None:
        """Session auto-stops after reaching max_consecutive_failures."""
        settings = make_settings(max_consecutive_failures=3)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="error",
            exit_code=1,
            error="harness error",
            metadata={},
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 3

        sessions = await tracking_store.list_sessions()
        assert sessions[0].status == SessionStatus.STOPPED

    async def test_failed_cycle_preserves_report_and_notes_attempts(
        self, tracking_store: TrackingStore
    ) -> None:
        """Failures keep the last good report in the prompt (with an attempt
        note) instead of replacing it with a failure stub; success clears."""
        settings = make_settings(max_consecutive_failures=0)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        prompts: list[str] = []
        script = iter(
            [
                AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(
                        summary="bought AAPL",
                        next_cycle_plan="watch the 190 level",
                        wait_seconds=0.01,
                    ),
                ),
                AgentResult(output="", exit_code=1, error="api exploded", metadata={}),
                AgentResult(output="", exit_code=1, error="boom two", metadata={}),
                AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(
                        summary="rotated", next_cycle_plan="rotate into bonds", wait_seconds=0.01
                    ),
                ),
                AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(summary="end", wait_seconds=0.01),
                ),
            ]
        )

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            prompts.append(prompt)
            return next(script)

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with patch("printer.core.orchestrator._get_harness", return_value=mock_harness):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=5,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Cycle 2 (after success): plan present, no failure note.
        assert "watch the 190 level" in prompts[1]
        assert "Previous Cycle Attempt" not in prompts[1]
        # The report's age reaches the prompt, and keeps doing so across failures.
        assert "## Previous Cycle Output (" not in prompts[0]
        assert all("## Previous Cycle Output (" in p for p in prompts[1:])
        # Cycle 3 (after 1 failure that may have acted): plan preserved + singular
        # note, with no cause the agent didn't make.
        assert "watch the 190 level" in prompts[2]
        assert "Your last attempt, started " in prompts[2]
        assert "api exploded" not in prompts[2]
        # Cycle 4 (after 2 failures): plan still preserved, count=2, one note.
        assert "watch the 190 level" in prompts[3]
        assert "Your last 2 attempts stopped before they produced a report" in prompts[3]
        assert "boom two" not in prompts[3]
        assert prompts[3].count("Previous Cycle Attempt") == 1
        # Cycle 5 (after recovery): new plan, note cleared.
        assert "rotate into bonds" in prompts[4]
        assert "Previous Cycle Attempt" not in prompts[4]

    async def test_session_context_anchors_on_last_report_not_last_attempt(
        self, tracking_store: TrackingStore
    ) -> None:
        """Orders, fills and report age anchor on the last report, not the last attempt."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        reported = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        await tracking_store.record_session_order(
            order_id="o1",
            client_order_id="c1",
            session_id="s1",
            strategy_name="strat-a",
            symbol="RIVN",
            side="buy",
            qty=Decimal("64"),
            cycle_id=reported,
        )
        await tracking_store.complete_cycle(
            reported, CycleStatus.COMPLETED, structured_output=json.dumps({"summary": "bought"})
        )
        # Fill lands after the report, while the agent is stuck behind attempts.
        await tracking_store.record_fill_atomic(
            order_id="o1",
            filled_qty=Decimal("64"),
            filled_avg_price=Decimal("15.38"),
            qty=Decimal("64"),
            avg_entry_price=Decimal("15.38"),
            realized_pnl=Decimal("0"),
            total_fees=Decimal("0"),
            fill_event_id="f1",
            fill_qty=Decimal("64"),
            fill_price=Decimal("15.38"),
            fill_fee=Decimal("0"),
            fill_fee_in_base=Decimal("0"),
        )
        # Two, so the anchor has to walk back past more than one attempt.
        attempts: list[str] = []
        for _ in range(2):
            attempt = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                session_id="s1",
            )
            await tracking_store.complete_cycle(attempt, CycleStatus.RATE_LIMITED)
            attempts.append(attempt)

        sctx = await _fetch_session_records(tracking_store, "s1")

        # Resolved by id, not by re-running the anchor query the SUT uses.
        report_cycle = await tracking_store.get_cycle(reported)
        last_attempt = await tracking_store.get_cycle(attempts[-1])
        assert report_cycle is not None and last_attempt is not None

        assert sctx.previous_report_at == report_cycle.ended_at
        assert [o.order_id for o in sctx.previous_orders or []] == ["o1"]
        assert [f.id for f in sctx.recent_fills or []] == ["f1"]
        # Attempts rejected before any tool call don't move the sleep window off the report.
        assert sctx.sleep_started_at == report_cycle.ended_at != last_attempt.ended_at

    async def test_sleep_window_starts_where_the_agent_last_ran(
        self, tracking_store: TrackingStore
    ) -> None:
        """An attempt that made tool calls is where the agent last ran, report or not;
        a tool-less attempt after it doesn't move the window."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")

        async def _attempt(
            status: CycleStatus, *, agent_calls: int = 0, report: bool = False
        ) -> str:
            cid = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                session_id="s1",
            )
            for _ in range(agent_calls):
                await tracking_store.log_tool_call(cid, "get_quote", "{}", 5)
            # Another role's call on the cycle doesn't count as the agent running.
            await tracking_store.log_tool_call(cid, "get_quote", "{}", 5, role=AgentRole.WATCHER)
            output = json.dumps({"summary": "ok"}) if report else None
            await tracking_store.complete_cycle(cid, status, structured_output=output)
            return cid

        await _attempt(CycleStatus.COMPLETED, report=True)
        acted = await _attempt(CycleStatus.FAILED, agent_calls=3)
        await _attempt(CycleStatus.RATE_LIMITED)

        sctx = await _fetch_session_records(tracking_store, "s1")

        acted_cycle = await tracking_store.get_cycle(acted)
        assert acted_cycle is not None
        assert sctx.sleep_started_at == acted_cycle.ended_at

    async def test_sleep_window_is_none_before_the_agent_ever_ran(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        await tracking_store.complete_cycle(cid, CycleStatus.RATE_LIMITED)

        sctx = await _fetch_session_records(tracking_store, "s1")

        assert sctx.sleep_started_at is None

    async def test_failed_cycle_sleeps_on_fresh_report_and_skips_sleep_agents(
        self, tracking_store: TrackingStore
    ) -> None:
        """Sleep/watcher launch must see THIS cycle's report (None on failure) —
        a preserved stale wake_at would collapse the error backoff to 1s."""
        settings = make_settings(max_consecutive_failures=0)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        script = iter(
            [
                AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(summary="good", wait_seconds=0.01),
                ),
                AgentResult(output="", exit_code=1, error="down", metadata={}),
                # Third cycle exists so the failed cycle isn't the last (the
                # loop breaks before sleeping on the final cycle).
                AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(summary="end", wait_seconds=0.01),
                ),
            ]
        )

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            return next(script)

        mock_harness = harness_mock()
        mock_harness.run = mock_run
        sleep_mock = AsyncMock(return_value=(None, None))

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", sleep_mock),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=3,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        assert sleep_mock.call_count == 2
        good_kwargs = sleep_mock.call_args_list[0].kwargs
        failed_kwargs = sleep_mock.call_args_list[1].kwargs
        assert good_kwargs["report"] is not None
        assert good_kwargs["report"].summary == "good"
        assert good_kwargs["skip_sleep_agents"] is False
        # Failed cycle: no report for the watcher, sleep agents skipped.
        assert failed_kwargs["report"] is None
        assert failed_kwargs["skip_sleep_agents"] is True

    async def test_consecutive_failures_reset_on_success(
        self, tracking_store: TrackingStore
    ) -> None:
        """Counter resets after a success, so auto-stop doesn't trigger."""
        settings = make_settings(max_consecutive_failures=3)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        call_count = 0

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            nonlocal call_count
            call_count += 1
            # Fail 2, succeed 1, fail 2 — never hits 3 consecutive
            if call_count == 3:
                return AgentResult(
                    output="ok",
                    exit_code=0,
                    metadata={},
                    structured_output=CycleReport(summary="ok", wait_seconds=0.01),
                )
            return AgentResult(output="error", exit_code=1, error="fail", metadata={})

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=5,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 5

    async def test_auto_stop_sends_critical_alert(self, tracking_store: TrackingStore) -> None:
        """Auto-stop fires a critical SESSION_AUTO_STOPPED alert."""
        settings = make_settings(max_consecutive_failures=2)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()
        alert_manager = MagicMock(spec=AlertManager)

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="error",
            exit_code=1,
            error="harness error",
            metadata={},
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(
                    tracking_store,
                    settings,
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Find the SESSION_AUTO_STOPPED call
        auto_stop_calls = [
            c
            for c in alert_manager.send_nowait.call_args_list
            if c.args[0] == AlertEvent.SESSION_AUTO_STOPPED
        ]
        assert len(auto_stop_calls) == 1
        assert auto_stop_calls[0].kwargs["severity"] == "critical"

    async def test_pre_cycle_reconcile_gets_the_alert_manager(
        self, tracking_store: TrackingStore
    ) -> None:
        """A pre-cycle pass can journal a one-shot event (a dividend, a split)
        whose alert no later pass resends."""
        alert_manager = MagicMock(spec=AlertManager)
        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="error", exit_code=1, error="harness error", metadata={}
        )

        strategy = make_strategy(default_interval_seconds=1)
        settings = make_settings()
        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.reconcile_before_cycle") as reconcile,
        ):
            await run_strategy_loop(
                strategy,
                make_services(
                    tracking_store,
                    settings,
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                asyncio.Event(),
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        assert reconcile.await_args_list[0].kwargs["alert_manager"] is alert_manager


async def _drive_loop(
    store: TrackingStore,
    results: AgentResult | list[AgentResult] | Callable[..., Awaitable[AgentResult]],
    *,
    max_cycles: int,
    credentials: Credentials | None = None,
    harness: str = "claude_agent_sdk",
    **settings: Any,
) -> tuple[list[Any], list[Any]]:
    """Run a new session's loop on a harness returning *results* (one result for
    every cycle, one per cycle, or a run function); ``(cycles, send_nowait calls)``."""
    alert_manager = MagicMock(spec=AlertManager)
    mock_harness = harness_mock()
    mock_harness.credentials = credentials  # a harness that tracks its sign-in reports it
    if isinstance(results, AgentResult):
        mock_harness.run.return_value = results
    else:
        mock_harness.run.side_effect = results

    strategy = make_strategy(harness=harness, default_interval_seconds=1)
    loop_settings = make_settings(**settings)
    with (
        patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
    ):
        await run_strategy_loop(
            strategy,
            make_services(
                store, loop_settings, alert_manager=alert_manager, mcp_http_url=_TEST_MCP_URL
            ),
            asyncio.Event(),
            max_cycles=max_cycles,
            session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            session_id=await _new_session(store, strategy, loop_settings),
        )
    return await store.list_cycles(), list(alert_manager.send_nowait.call_args_list)


class TestRateLimits:
    """Orchestrator accounting for a run its account couldn't serve."""

    @staticmethod
    def _rate_limited() -> AgentResult:
        return AgentResult(
            output="", exit_code=1, error="rate limited", error_type="rate_limit", metadata={}
        )

    @staticmethod
    def _refused() -> AgentResult:
        return AgentResult(
            output="", exit_code=1, error="oauth_org_not_allowed", error_type="auth", metadata={}
        )

    @staticmethod
    async def _run_every_cycle_with(
        tracking_store: TrackingStore,
        result: AgentResult,
        *,
        credentials: Credentials | None,
        max_cycles: int,
        harness: str = "claude_agent_sdk",
    ) -> tuple[list[Any], list[AlertEvent]]:
        """Drive the loop with a harness that returns *result* every cycle and a
        3-failure auto-stop; ``(cycles, alert events sent)``."""
        cycles, alerts = await _drive_loop(
            tracking_store,
            result,
            credentials=credentials,
            max_cycles=max_cycles,
            harness=harness,
            max_consecutive_failures=3,
        )
        return cycles, [c.args[0] for c in alerts]

    async def test_a_capped_cycle_runs_again_on_the_fallback(
        self, tracking_store: TrackingStore
    ) -> None:
        """The fallback takes the refused cycle at once, with its own role harnesses for
        the sleep; the next cycle tries the strategy's own provider first. A fallback at
        its limit too waits like any capped cycle."""
        ran: list[str] = []
        capped = self._rate_limited()
        report = AgentResult(
            output="", structured_output=CycleReport(summary="s", wait_seconds=3600)
        )

        def harness(name: str, results: list[AgentResult]) -> MagicMock:
            mock = harness_mock()
            mock.credentials = None

            async def run(*_: Any, **__: Any) -> AgentResult:
                ran.append(name)
                return results.pop(0)

            mock.run.side_effect = run
            return mock

        own = harness("claude_agent_sdk", [capped, capped, capped])
        other = harness("custom_openai", [report, capped])
        strategy = make_strategy(
            harness="claude_agent_sdk",
            default_interval_seconds=7200,
            fallback={"harness": "custom_openai", "model": "gpt-6.2-sol", "effort": "low"},
        )
        settings = make_settings()
        with (
            patch(
                "printer.core.orchestrator._get_harness",
                side_effect=lambda s, *_, **__: own if s.harness == "claude_agent_sdk" else other,
            ),
            patch(
                "printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)
            ) as sleep,
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                max_cycles=5,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        assert ran == ["claude_agent_sdk", "custom_openai"] * 2 + ["claude_agent_sdk"]
        sleeps = [call.kwargs for call in sleep.call_args_list]
        assert [s["sleep_seconds"] <= 1 for s in sleeps] == [True, False, True, False]
        assert [s["deps"].strategy.harness for s in sleeps] == ran[:4]
        assert sleeps[1]["deps"].harnesses.watcher.harness_type == "custom_openai"
        assert sleeps[0]["deps"].light_dream is sleeps[1]["deps"].light_dream
        own.aclose.assert_awaited_once()
        other.aclose.assert_awaited_once()

    async def test_a_refused_sign_in_stops_at_the_failure_limit(
        self, tracking_store: TrackingStore
    ) -> None:
        """No backoff lifts a refused token: the session takes the failure path and
        stops at the failure limit, not after 24 throttled cycles."""
        sign_in = Credentials(Credential(token="sk-ant-a", label="subscription"))
        cycles, sent = await self._run_every_cycle_with(
            tracking_store, self._refused(), credentials=sign_in, max_cycles=10
        )
        assert len(cycles) == 3
        assert AlertEvent.SESSION_AUTO_STOPPED in sent

    async def test_codex_rate_limit_does_not_auto_stop(self, tracking_store: TrackingStore) -> None:
        """A rate limit on a harness with no tracked sign-in (Codex, custom) is a
        throttle too: it never trips the auto-stop counter, so the session keeps
        retrying and recovers when the cap lifts, as on the Claude path."""
        cycles, sent = await self._run_every_cycle_with(
            tracking_store, self._rate_limited(), credentials=None, max_cycles=10, harness="codex"
        )
        assert len(cycles) == 10  # ran all cycles — a rate limit is never a failure
        assert all(c.status is CycleStatus.RATE_LIMITED for c in cycles)
        assert AlertEvent.SESSION_AUTO_STOPPED not in sent

    async def test_retry_after_hint_overrides_backoff_ladder(
        self, tracking_store: TrackingStore
    ) -> None:
        """A provider reset hint sets the sleep directly (hint + margin) instead
        of the blind 5-min ladder step."""
        settings = make_settings(max_consecutive_failures=3)
        strategy = make_strategy(harness="codex", default_interval_seconds=1)
        shutdown = asyncio.Event()
        alert_manager = MagicMock(spec=AlertManager)

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.return_value = AgentResult(
            output="",
            exit_code=1,
            error="usage limit reached",
            error_type="rate_limit",
            retry_after_s=1000.0,
            metadata={},
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(
                    tracking_store,
                    settings,
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        sessions = await tracking_store.list_sessions()
        wake_at = sessions[0].next_wake_at
        assert wake_at is not None
        delta = (wake_at - datetime.now(UTC)).total_seconds()
        # hint (1000) + 30s margin, plus up to 25% jitter — the ladder's first
        # step (300 * 1.25 max) would land far below this window.
        assert 950 <= delta <= 1350

    async def test_prolonged_rate_limit_warns_once(self, tracking_store: TrackingStore) -> None:
        """A sustained cap (no auto-stop) surfaces a single SESSION_RATE_LIMITED
        warning once the streak crosses the threshold."""
        settings = make_settings(max_consecutive_failures=3)
        strategy = make_strategy(harness="codex", default_interval_seconds=1)
        shutdown = asyncio.Event()
        alert_manager = MagicMock(spec=AlertManager)

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.return_value = self._rate_limited()

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(
                    tracking_store,
                    settings,
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                shutdown,
                max_cycles=_RATE_LIMIT_ALERT_STREAK + 3,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        rate_limit_alerts = [
            c
            for c in alert_manager.send_nowait.call_args_list
            if c.args[0] == AlertEvent.SESSION_RATE_LIMITED
        ]
        assert len(rate_limit_alerts) == 1  # one-shot at the threshold, not per cycle
        assert rate_limit_alerts[0].kwargs["severity"] == "warning"

    async def test_sustained_rate_limit_auto_stops(self, tracking_store: TrackingStore) -> None:
        """A cap that outlasts the window auto-stops with a critical alert — the
        backstop for a usage condition that never lifts. The window is shrunk to
        a hair here, so the second capped cycle is already past it."""
        settings = make_settings(max_rate_limited_hours=1e-9)
        strategy = make_strategy(harness="codex", default_interval_seconds=1)
        shutdown = asyncio.Event()
        alert_manager = MagicMock(spec=AlertManager)

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.return_value = self._rate_limited()

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(
                    tracking_store,
                    settings,
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                shutdown,
                max_cycles=20,  # generous bound; the auto-stop must fire well before it
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 2  # stopped past the window, not at the bound
        assert all(c.status is CycleStatus.RATE_LIMITED for c in cycles)
        auto_stop = [
            c
            for c in alert_manager.send_nowait.call_args_list
            if c.args[0] == AlertEvent.SESSION_AUTO_STOPPED
        ]
        assert len(auto_stop) == 1
        assert auto_stop[0].kwargs["severity"] == "critical"
        sessions = await tracking_store.list_sessions()
        assert sessions[0].status == SessionStatus.STOPPED
        assert sessions[0].rate_limited_since is not None

    async def test_a_report_clears_the_persisted_streak(
        self, tracking_store: TrackingStore
    ) -> None:
        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.side_effect = [
            self._rate_limited(),
            AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            ),
        ]
        strategy = make_strategy(harness="codex", default_interval_seconds=1)
        settings = make_settings()
        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                max_cycles=2,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        [session] = await tracking_store.list_sessions()
        assert session.rate_limited_since is None


class TestProviderOutage:
    """A provider-side failure streak, driven through the real loop."""

    @staticmethod
    async def _stop_reasons(store: TrackingStore) -> list[str]:
        [session] = await store.list_sessions()
        events = await store.get_session_lifecycle_events(session.id)
        return [e.reason for e in events if e.event is LifecycleEvent.STOPPED]

    async def test_provider_outage_outlives_the_failure_count(
        self, tracking_store: TrackingStore
    ) -> None:
        _, alerts = await _drive_loop(
            tracking_store,
            _transient_result(),
            max_cycles=6,
            harness="codex",
            max_consecutive_failures=3,
            max_failing_hours=24,
        )
        assert await self._stop_reasons(tracking_store) == [StopReason.MAX_CYCLES.value]
        [session] = await tracking_store.list_sessions()
        assert session.failing_since is not None
        assert [c.args[1] for c in alerts if c.kwargs["severity"] == "critical"] == [
            "Session Still Failing"
        ]

    async def test_provider_outage_stops_past_the_window(
        self, tracking_store: TrackingStore
    ) -> None:
        """The window is shrunk to a hair, so the second failure is already past it."""
        cycles, alerts = await _drive_loop(
            tracking_store,
            _transient_result(),
            max_cycles=6,
            harness="codex",
            max_failing_hours=1e-9,
        )
        assert await self._stop_reasons(tracking_store) == [StopReason.AUTO_STOP_FAILURES.value]
        assert len(cycles) == 2
        [stop] = [c for c in alerts if c.args[0] is AlertEvent.SESSION_AUTO_STOPPED]
        assert "2 attempts since the last report" in stop.args[2]

    async def test_a_report_clears_the_persisted_failing_clock(
        self, tracking_store: TrackingStore
    ) -> None:
        report = AgentResult(
            output="done",
            exit_code=0,
            metadata={},
            structured_output=CycleReport(summary="ok", wait_seconds=0.01),
        )
        await _drive_loop(
            tracking_store, [_transient_result(), report], max_cycles=2, harness="codex"
        )
        [session] = await tracking_store.list_sessions()
        assert session.failing_since is None


async def test_a_cycles_first_lines_carry_its_own_number(tracking_store: TrackingStore) -> None:
    """Lines before a cycle's row exists carry its number and no cycle id, not the
    last cycle's."""
    report = AgentResult(
        output="ok",
        exit_code=0,
        structured_output=CycleReport(summary="ok", wait_seconds=0.01),
    )
    with structlog.testing.capture_logs(processors=[merge_contextvars]) as logs:
        await _drive_loop(tracking_store, report, max_cycles=2)

    first, second = [c.id for c in reversed(await tracking_store.list_cycles())]
    starting = [
        (e["cycle_number"], e.get("cycle_id")) for e in logs if e["event"] == "cycle_starting"
    ]
    created = [(e["cycle_number"], e["cycle_id"]) for e in logs if e["event"] == "cycle_created"]
    assert starting == [(1, None), (2, None)]
    assert created == [(1, first), (2, second)]


class TestSetupFailureHandling:
    async def test_setup_exception_becomes_failed_cycle_not_session_crash(
        self, tracking_store: TrackingStore
    ) -> None:
        """A pre-agent setup error (broker clock, DB read) converts to a failed
        cycle and the loop retries — it must not unwind and stop the session."""
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        real_run_cycle = run_cycle
        calls = {"n": 0}
        numbers: list[int | None] = []

        unfinished: list[UnfinishedAttempts | None] = []

        async def flaky_run_cycle(*args: Any, **kwargs: Any) -> CycleOutcome:
            calls["n"] += 1
            numbers.append(kwargs["arrival"].cycle_number)
            unfinished.append(kwargs["arrival"].unfinished)
            if calls["n"] == 1:
                raise RuntimeError("broker clock fetch exploded")
            return await real_run_cycle(*args, **kwargs)

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.return_value = AgentResult(
            output="ok",
            exit_code=0,
            structured_output=CycleReport(summary="fine", wait_seconds=1),
            metadata={},
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.run_cycle", side_effect=flaky_run_cycle),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=2,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # The setup failure consumed an attempt but wrote no cycles row, so the
        # agent-facing number stays on the DB ordinal: both attempts were "cycle 1".
        assert calls["n"] == 2
        assert numbers == [1, 1]
        cycles = await tracking_store.list_cycles()
        assert [c.status for c in cycles] == [CycleStatus.COMPLETED]
        assert "Cycle: 1" in (cycles[0].prompt or "")
        # It never reached the agent: no note on the retry.
        assert unfinished[1] is not None and unfinished[1].acted == 0
        assert "Previous Cycle Attempt" not in (cycles[0].prompt or "")

    async def test_its_backoff_reads_sleeping_with_no_wake_time(
        self, tracking_store: TrackingStore
    ) -> None:
        """With no row there's no wake time to save, but the session sleeps all the
        same: sleeping during the backoff (with no wake time, so a restart retries at
        once), running again on the retry."""
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(default_interval_seconds=1)
        session_id = await _new_session(tracking_store, strategy, settings)
        seen: list[tuple[str, SessionStatus, datetime | None]] = []

        async def note(at: str) -> None:
            session = await tracking_store.get_session(session_id)
            assert session is not None
            seen.append((at, session.status, session.next_wake_at))

        async def fail_setup(*args: Any, **kwargs: Any) -> CycleOutcome:
            await note("attempt")
            raise RuntimeError("broker clock fetch exploded")

        async def backoff(**kwargs: Any) -> tuple[None, None]:
            await note("backoff")
            return None, None

        with (
            patch("printer.core.orchestrator._get_harness", return_value=harness_mock()),
            patch("printer.core.orchestrator.run_cycle", side_effect=fail_setup),
            patch("printer.core.orchestrator.sleep_between_cycles", side_effect=backoff),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                max_cycles=2,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=session_id,
            )

        assert seen == [
            ("attempt", SessionStatus.RUNNING, None),
            ("backoff", SessionStatus.SLEEPING, None),
            ("attempt", SessionStatus.RUNNING, None),
        ]


class TestErrorBackoff:
    async def test_salvaged_report_with_past_wake_at_floors_sleep(
        self, tracking_store: TrackingStore
    ) -> None:
        """A salvaged report IS this cycle's own plan, so it drives the schedule —
        but the dead time between submit and a timed-out teardown can push its
        wake_at into the past, which would clamp to 1s and hot-loop. The floor is
        what stops that, not discarding the report."""
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(default_interval_seconds=900)
        shutdown = asyncio.Event()

        async def submit_then_time_out(*args: Any, **kwargs: Any) -> AgentResult:
            kwargs["output_capture"].value = CycleReport(
                summary="submitted before hang",
                wake_at=datetime.now(UTC) - timedelta(minutes=5),
            )
            return AgentResult(
                output="", exit_code=1, error="Agent timed out", error_type="timeout"
            )

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.side_effect = submit_then_time_out

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        sessions = await tracking_store.list_sessions()
        wake_at = sessions[0].next_wake_at
        assert wake_at is not None
        delta = (wake_at - datetime.now(UTC)).total_seconds()
        # _DEGRADED_MIN_SLEEP exactly — the report drove the schedule and the
        # floor caught its lapsed wake_at. No error backoff, so no jitter.
        assert 55 <= delta <= 65

    async def test_degraded_cycles_never_spend_the_auto_stop_budget(
        self, tracking_store: TrackingStore
    ) -> None:
        """A run of cycles that each delivered a report and then died on teardown
        is a healthy session with a flaky harness. Counting those toward
        max_consecutive_failures would auto-stop a session that is working."""
        settings = make_settings(max_consecutive_failures=2)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        async def submit_then_time_out(*args: Any, **kwargs: Any) -> AgentResult:
            kwargs["output_capture"].value = CycleReport(
                summary="delivered", next_cycle_plan="n", wait_seconds=1
            )
            return AgentResult(
                output="", exit_code=1, error="Agent timed out", error_type="timeout"
            )

        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.side_effect = submit_then_time_out

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=4,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Ran all 4 rather than auto-stopping at max_consecutive_failures=2, and
        # every row is DEGRADED with its report and its teardown error intact.
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 4
        assert all(c.status is CycleStatus.DEGRADED for c in cycles)
        assert all(c.structured_output and c.error for c in cycles)

    async def test_error_backoff_reduces_sleep(self, tracking_store: TrackingStore) -> None:
        """Failed cycles should use exponential backoff (60s base) instead of default."""
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(default_interval_seconds=900)  # 15 min default
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="error", exit_code=1, error="harness error", metadata={}
        )

        wake_at_values: list[datetime] = []
        original_set_next_wake_at = tracking_store.set_next_wake_at

        async def capture_wake_at(session_id: str, cycle_id: str, wake_at: datetime) -> None:
            wake_at_values.append(wake_at)
            await original_set_next_wake_at(session_id, cycle_id, wake_at)

        tracking_store.set_next_wake_at = capture_wake_at  # type: ignore[assignment]

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # 5 failed cycles, last one auto-stops before sleep → 4 wake_at values
        assert len(wake_at_values) == 4

        # Extract the sleep durations (delta between now and wake_at).
        # With 60s base backoff: 60, 120, 240, 480 — all < 900s default.
        # Up to 25% jitter is added on top (max 600s at the 4th failure),
        # so assert a loose upper bound of 700s.
        now = datetime.now(UTC)
        for wt in wake_at_values:
            sleep_secs = (wt - now).total_seconds()
            # All should be well under the 900s default (max backoff = 480s + up to 25% jitter)
            assert sleep_secs < 700, f"Expected backoff < 700s, got {sleep_secs:.0f}s"

        # Verify exponential progression — each wake_at should be later than the previous
        assert wake_at_values == sorted(wake_at_values), "Backoff should increase monotonically"

    async def test_rate_limit_uses_exponential_backoff(self, tracking_store: TrackingStore) -> None:
        """rate_limit throttles back off from 5 min, doubling per consecutive
        throttle, capped at 1h — without ever auto-stopping (max_cycles bounds
        the run since a throttle is never a failure)."""
        settings = make_settings(max_consecutive_failures=6)
        # Short default cadence — a generic error would pick min(60s base * 2^n, 60s) = 60s,
        # so a sleep starting at 5 min proves the rate_limit branch fired.
        strategy = make_strategy(default_interval_seconds=60)
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.credentials = None  # no tracked sign-in → the exponential-backoff path
        mock_harness.run.return_value = AgentResult(
            output="",
            exit_code=1,
            error="Agent run aborted: Anthropic API returned an error (rate_limit) mid-stream",
            error_type="rate_limit",
            metadata={},
        )

        wake_at_values: list[datetime] = []
        original_set_next_wake_at = tracking_store.set_next_wake_at

        async def capture_wake_at(session_id: str, cycle_id: str, wake_at: datetime) -> None:
            wake_at_values.append(wake_at)
            await original_set_next_wake_at(session_id, cycle_id, wake_at)

        tracking_store.set_next_wake_at = capture_wake_at  # type: ignore[assignment]

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
            patch("printer.core.orchestrator.jitter", side_effect=lambda s, **_kw: s),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=5,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # 5 rate-limited cycles (bounded by max_cycles, never auto-stopped) → one
        # wake_at each for consecutive_rate_limits 1..5. Jitter patched off, so
        # deltas are exact: 300, 600, 1200, 2400, then min(4800, 3600)=3600.
        assert len(wake_at_values) == 5
        now = datetime.now(UTC)
        deltas = [round((wt - now).total_seconds()) for wt in wake_at_values]
        expected = [300, 600, 1200, 2400, 3600]
        for got, want in zip(deltas, expected, strict=True):
            # Buckets are ≥300s apart; a 15s margin absorbs clock skew between
            # each cycle's wake_at computation and this post-run capture.
            assert abs(got - want) <= 15, f"Expected ~{want}s backoff, got {got}s"

    async def test_genuine_failure_resets_rate_limit_backoff(
        self, tracking_store: TrackingStore
    ) -> None:
        """A non-rate-limit failure breaks the throttle streak, so the next
        rate-limit restarts backoff at 5 min rather than continuing to escalate."""
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(harness="codex", default_interval_seconds=60)
        shutdown = asyncio.Event()

        rl = AgentResult(
            output="", exit_code=1, error="rate limited", error_type="rate_limit", metadata={}
        )
        err = AgentResult(output="", exit_code=1, error="boom", error_type="", metadata={})

        mock_harness = harness_mock()
        mock_harness.credentials = None
        # throttle, throttle, genuine error, throttle
        mock_harness.run.side_effect = [rl, rl, err, rl]

        wake_at_values: list[datetime] = []
        original_set_next_wake_at = tracking_store.set_next_wake_at

        async def capture_wake_at(session_id: str, cycle_id: str, wake_at: datetime) -> None:
            wake_at_values.append(wake_at)
            await original_set_next_wake_at(session_id, cycle_id, wake_at)

        tracking_store.set_next_wake_at = capture_wake_at  # type: ignore[assignment]

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
            patch("printer.core.orchestrator.jitter", side_effect=lambda s, **_kw: s),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=4,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        now = datetime.now(UTC)
        deltas = [round((wt - now).total_seconds()) for wt in wake_at_values]
        # throttle→300, throttle→600, error→60, throttle→300 (streak reset, not 1200).
        expected = [300, 600, 60, 300]
        for got, want in zip(deltas, expected, strict=True):
            assert abs(got - want) <= 15, f"Expected ~{want}s, got {got}s"

    @pytest.mark.parametrize(
        ("error_type", "with_report", "expect_skip"),
        [
            ("rate_limit", False, True),
            ("", False, True),
            ("timeout", True, False),
            ("rate_limit", True, True),
        ],
        ids=[
            "rate_limit_no_report_skips",
            "other_error_no_report_skips",
            "timeout_with_report_runs_them",
            "rate_limit_with_report_still_skips",
        ],
    )
    async def test_sleep_agents_gate_on_the_report_not_the_exit_code(
        self,
        tracking_store: TrackingStore,
        error_type: str,
        with_report: bool,
        expect_skip: bool,
    ) -> None:
        """A cycle with no report has nothing to watch and nothing for
        light-dream to consolidate, so sleep agents skip. A cycle that delivered
        one gets them however the harness died — that watcher is the agent's only
        cover while it sleeps on open positions, and suppressing it was the bug.
        A cap is the exception: it outlives the cycle, and the watcher's own
        trigger extraction is an LLM call that would fail against it."""
        settings = make_settings(max_consecutive_failures=2)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        # No tracked sign-in: a generic error auto-stops at the limit; a throttle never does,
        # so max_cycles bounds the rate-limit run.
        mock_harness.credentials = None
        mock_harness.run.return_value = AgentResult(
            output="error",
            exit_code=1,
            error="fail",
            error_type=error_type,
            metadata={},
            structured_output=(
                CycleReport(summary="delivered", next_cycle_plan="n", wait_seconds=1)
                if with_report
                else None
            ),
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch(
                "printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)
            ) as mock_sleep,
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=3,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        assert mock_sleep.call_args_list  # sleep ran at least once
        for call in mock_sleep.call_args_list:
            assert call.kwargs.get("skip_sleep_agents") is expect_skip

    async def test_trigger_context_survives_rate_limited_retry(
        self, tracking_store: TrackingStore
    ) -> None:
        """A watcher trigger isn't lost when the woken cycle is rate-limited.

        Cycle 1 succeeds and a watcher fires during its sleep. Cycle 2 (woken by
        the trigger) is rate-limited, so its backoff sleep skips the watcher and
        returns no context. The retry (cycle 3) must still see the original wake
        reason rather than running blind.
        """
        settings = make_settings(max_consecutive_failures=5)
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        trigger = WatcherTriggerContext(
            watcher_label="oil gate",
            trigger_reason="WTI breached $95 — RED oil gate",
            market_summary="USO spiked to $136.53",
            triggered_at=datetime.now(UTC),
        )

        captured_prompts: list[str] = []
        call_count = 0

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            nonlocal call_count
            call_count += 1
            captured_prompts.append(prompt)
            if call_count == 2:
                return AgentResult(
                    output="",
                    exit_code=1,
                    error="Anthropic API returned an error (rate_limit) mid-stream",
                    error_type="rate_limit",
                    metadata={},
                )
            if call_count >= 3:
                shutdown.set()
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.credentials = None  # no sign-in → rate-limited cycle takes the backoff path
        mock_harness.run = mock_run

        sleep_calls = 0

        def sleep_side_effect(
            **_kwargs: object,
        ) -> tuple[WatcherTriggerContext | None, None]:
            nonlocal sleep_calls
            sleep_calls += 1
            # Watcher fires only during the first sleep (after cycle 1).
            return (trigger, None) if sleep_calls == 1 else (None, None)

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch(
                "printer.core.orchestrator.sleep_between_cycles",
                side_effect=sleep_side_effect,
            ),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        assert len(captured_prompts) == 3
        # Cycle 1 ran before the watcher fired.
        assert trigger.trigger_reason not in captured_prompts[0]
        # Cycle 2 was woken by the trigger but got rate-limited.
        assert trigger.trigger_reason in captured_prompts[1]
        # Cycle 3 is the retry — the wake reason must survive the rate-limit backoff.
        assert trigger.trigger_reason in captured_prompts[2]


class TestComputeSleepFromWakeAt:
    def _log(self) -> MagicMock:
        return MagicMock()

    def test_future_computes_delta(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 23, 14, 0, 0, tzinfo=UTC)
        wake = datetime(2026, 2, 23, 14, 30, 0, tzinfo=UTC)
        assert compute_sleep_from_wake_at(wake, log, _now=now) == 1800
        log.warning.assert_not_called()

    def test_part_second_rounds_up(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 23, 14, 0, 0, 650_000, tzinfo=UTC)
        wake = datetime(2026, 2, 23, 14, 30, 0, tzinfo=UTC)
        assert compute_sleep_from_wake_at(wake, log, _now=now) == 1800
        log.warning.assert_not_called()

    def test_past_clamps_to_one(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 23, 15, 0, 0, tzinfo=UTC)
        wake = datetime(2026, 2, 23, 14, 0, 0, tzinfo=UTC)
        assert compute_sleep_from_wake_at(wake, log, _now=now) == 1
        log.warning.assert_called_once()

    def test_exactly_now_clamps_to_one(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 23, 14, 0, 0, tzinfo=UTC)
        assert compute_sleep_from_wake_at(now, log, _now=now) == 1
        log.warning.assert_called_once()

    def test_multi_day_sleep(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 20, 21, 0, 0, tzinfo=UTC)  # Friday evening
        wake = datetime(2026, 2, 23, 14, 30, 0, tzinfo=UTC)  # Monday market open
        result = compute_sleep_from_wake_at(wake, log, _now=now)
        expected = int((wake - now).total_seconds())
        assert result == expected
        log.warning.assert_not_called()

    def test_far_future_clamped_to_max(self) -> None:
        log = self._log()
        now = datetime(2026, 2, 20, 0, 0, 0, tzinfo=UTC)
        wake = now + timedelta(days=14)  # 14 days — well beyond 7-day max
        result = compute_sleep_from_wake_at(wake, log, _now=now)
        assert result == 604_800  # _MAX_WAKE_AT_SLEEP
        log.warning.assert_called_once()

    def test_normal_two_hour_delta(self) -> None:
        log = self._log()
        now = datetime(2026, 3, 15, 10, 0, 0, tzinfo=UTC)
        wake = now + timedelta(hours=2)
        result = compute_sleep_from_wake_at(wake, log, _now=now)
        assert result == 7200
        log.warning.assert_not_called()


class TestComputeSleepSeconds:
    def _log(self) -> MagicMock:
        return MagicMock()

    def test_wake_at_takes_priority(self) -> None:
        log = self._log()
        wake = datetime.now(UTC) + timedelta(seconds=600)
        report = CycleReport(summary="ok", wait_seconds=300, wake_at=wake)
        strategy = make_strategy(default_interval_seconds=120)
        settings = make_settings()
        result = compute_sleep_seconds(report, strategy, settings, log)
        assert 595 <= result <= 605

    def test_wait_seconds_when_no_wake_at(self) -> None:
        log = self._log()
        report = CycleReport(summary="ok", wait_seconds=300)
        strategy = make_strategy()
        settings = make_settings()
        result = compute_sleep_seconds(report, strategy, settings, log)
        assert result == 300

    def test_strategy_default_when_no_report(self) -> None:
        log = self._log()
        strategy = make_strategy(default_interval_seconds=120)
        settings = make_settings()
        result = compute_sleep_seconds(None, strategy, settings, log)
        assert result == 120.0

    def test_global_default_as_fallback(self) -> None:
        log = self._log()
        strategy = make_strategy()
        settings = make_settings()
        result = compute_sleep_seconds(None, strategy, settings, log)
        assert result == float(settings.schedule.default_interval_seconds)


# ── resume_strategy_loop ─────────────────────────────────────────────────


class TestResumeStrategyLoop:
    async def test_resumes_from_existing_session(self, tracking_store: TrackingStore) -> None:
        """Resume continues cycle numbering and uses previous cycle output."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        # Pre-create a stopped session with 3 completed cycles
        await tracking_store.create_session("s1", "test-strategy", "claude_agent_sdk", "opus")
        for i in range(3):
            cid = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                strategy_name="test-strategy",
                session_id="s1",
            )
            report = CycleReport(summary=f"cycle {i + 1}", wait_seconds=0.01)
            await tracking_store.complete_cycle(
                cid,
                CycleStatus.COMPLETED,
                structured_output=report.model_dump_json(),
            )
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("s1")
        assert session is not None

        captured_prompts: list[str] = []

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            captured_prompts.append(prompt)
            shutdown.set()
            return AgentResult(
                output="resumed output",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="resumed ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # Session should now have 4 cycles (3 prior + 1 resumed)
        updated = await tracking_store.get_session("s1")
        assert updated is not None
        assert updated.cycle_count == 4
        assert updated.status == SessionStatus.STOPPED

        # Previous structured report summary should be in the prompt
        assert len(captured_prompts) == 1
        assert "cycle 3" in captured_prompts[0]

        # Its age comes from the report row, so a restart doesn't erase the label.
        assert "## Previous Cycle Output (" in captured_prompts[0]

        # Short pause (< 60s) — resume context should be omitted
        assert "Session Resumed" not in captured_prompts[0]

        # All cycles share the same session_id
        cycles = await tracking_store.list_cycles(session_id="s1")
        assert len(cycles) == 4

    async def test_resume_counts_only_rows_with_agent_calls(
        self, tracking_store: TrackingStore
    ) -> None:
        """Attempts since the last report survive a restart, derived from cycle rows:
        only rows where the agent made a tool call count as having acted."""
        settings = make_settings()
        strategy = make_strategy(default_interval_seconds=1)
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test-strategy", "claude_agent_sdk", "opus")

        async def _cycle(status: CycleStatus, *, summary: str = "", error: str = "") -> str:
            cid = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                strategy_name="test-strategy",
                session_id="s1",
            )
            report = CycleReport(summary=summary, next_cycle_plan="hold the line")
            await tracking_store.complete_cycle(
                cid,
                status,
                structured_output=report.model_dump_json() if summary else None,
                error=error or None,
            )
            return cid

        await _cycle(CycleStatus.COMPLETED, summary="last good cycle")
        acted = await _cycle(CycleStatus.FAILED, error="first crash")
        await tracking_store.log_tool_call(acted, "get_quote", "{}", 5)
        tool_less = await _cycle(CycleStatus.RATE_LIMITED, error="second crash")
        await tracking_store.log_tool_call(tool_less, "get_quote", "{}", 5, role=AgentRole.WATCHER)
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("s1")
        assert session is not None

        captured_prompts: list[str] = []

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            captured_prompts.append(prompt)
            shutdown.set()
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="resumed", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with patch("printer.core.orchestrator._get_harness", return_value=mock_harness):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # The preserved report AND the derived note both render; rows don't keep
        # the error class, so the note names no cause.
        assert "last good cycle" in captured_prompts[0]
        assert "Your last attempt, started " in captured_prompts[0]
        assert "stopped before it produced a report." in captured_prompts[0]
        assert "crash" not in captured_prompts[0]
        assert "Late Start" not in captured_prompts[0]

    async def test_resume_due_time_survives_more_than_50_rows(
        self, tracking_store: TrackingStore
    ) -> None:
        """A long stall's due time is its first attempt's start, however many rows
        followed it."""
        await tracking_store.create_session("s1", "test-strategy", "claude_agent_sdk", "opus")
        now = datetime.now(UTC)

        async def _row(at: datetime, *, report: bool = False) -> None:
            with store_clock(at):
                cid = await tracking_store.create_cycle(
                    harness="claude_agent_sdk",
                    model="opus",
                    agent_role=AgentRole.AGENT,
                    strategy_name="test-strategy",
                    session_id="s1",
                )
                await tracking_store.complete_cycle(
                    cid,
                    CycleStatus.COMPLETED if report else CycleStatus.RATE_LIMITED,
                    structured_output=CycleReport(summary="held").model_dump_json()
                    if report
                    else None,
                )

        await _row(now - timedelta(hours=10), report=True)
        for i in range(_RESUME_FAILURE_SCAN + 10):
            await _row(now - timedelta(hours=9) + timedelta(minutes=5 * i))
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("s1")
        assert session is not None

        shutdown = asyncio.Event()
        captured_prompts: list[str] = []

        async def mock_run(prompt: str, *_args: object, **_kwargs: object) -> AgentResult:
            captured_prompts.append(prompt)
            shutdown.set()
            return AgentResult(output="", exit_code=1, error="cap", error_type="rate_limit")

        mock_harness = harness_mock()
        mock_harness.run = mock_run
        with patch("printer.core.orchestrator._get_harness", return_value=mock_harness):
            await resume_strategy_loop(
                make_strategy(default_interval_seconds=1),
                make_services(tracking_store, make_settings(), mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        assert "## Late Start" in captured_prompts[0]
        assert "starts 9h 0m later" in captured_prompts[0]

    async def test_resume_with_no_prior_cycles(self, tracking_store: TrackingStore) -> None:
        """Resume a session that has zero completed cycles (e.g. crashed before first cycle)."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test-strategy", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("s1")
        assert session is not None

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="first cycle",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        updated = await tracking_store.get_session("s1")
        assert updated is not None
        assert updated.cycle_count == 1
        assert updated.status == SessionStatus.STOPPED

    async def test_resume_max_cycles(self, tracking_store: TrackingStore) -> None:
        """Resume with max_cycles limits the number of new cycles."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test-strategy", "claude_agent_sdk", "opus")
        for _i in range(2):
            cid = await tracking_store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                session_id="s1",
            )
            await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("s1")
        assert session is not None

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="done",
            exit_code=0,
            metadata={},
            structured_output=CycleReport(summary="ok", wait_seconds=0.01),
        )

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                max_cycles=2,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # Should have 4 total cycles: 2 prior + 2 new
        cycles = await tracking_store.list_cycles(session_id="s1")
        assert len(cycles) == 4


class TestResumeSleepPreservation:
    """Tests for honoring remaining sleep time on auto-resume."""

    async def _setup_sleeping_session(
        self,
        store: TrackingStore,
        wake_at: datetime,
    ) -> tuple[str, str]:
        """Create a stopped session with a completed cycle and next_wake_at set.

        Returns (session_id, cycle_id).
        """
        sid = "sleep-s1"
        await store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        cid = await store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            session_id=sid,
        )
        report = CycleReport(summary="cycle 1", wait_seconds=600)
        await store.complete_cycle(
            cid, CycleStatus.COMPLETED, structured_output=report.model_dump_json()
        )
        await store.set_next_wake_at(sid, cid, wake_at)
        # Simulate reap: mark stopped but preserve next_wake_at
        await store._conn.execute(
            f"UPDATE sessions SET status = '{SessionStatus.STOPPED}', ended_at = ? WHERE id = ?",
            (datetime.now(UTC).isoformat(), sid),
        )
        session = await store.get_session(sid)
        assert session is not None
        assert session.next_wake_at is not None
        return sid, cid

    async def test_resume_honors_future_wake_at(self, tracking_store: TrackingStore) -> None:
        """Auto-resume with future next_wake_at sleeps before first cycle."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()
        wake_at = datetime.now(UTC) + timedelta(seconds=5)
        sid, _cid = await self._setup_sleeping_session(tracking_store, wake_at)
        session = await tracking_store.get_session(sid)
        assert session is not None

        cycle_ran = False

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            nonlocal cycle_ran
            cycle_ran = True
            shutdown.set()
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        sleep_called_with: list[float] = []
        skipped_agents: list[object] = []

        async def mock_sleep_with_watcher(**kwargs: object) -> tuple[None, None]:
            sleep_called_with.append(float(str(kwargs.get("sleep_seconds", 0))))
            skipped_agents.append(kwargs.get("skip_sleep_agents"))
            return None, None

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch(
                "printer.core.orchestrator.sleep_between_cycles",
                side_effect=mock_sleep_with_watcher,
            ),
        ):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                initial_sleep_wake_at=wake_at,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # Sleep should have been called twice: once for resume, once after cycle
        # (but the second sleep is skipped by max_cycles break)
        assert len(sleep_called_with) >= 1
        # First sleep should be approximately the remaining time (within a few seconds)
        assert sleep_called_with[0] > 0
        # Nothing since the report: its watcher and dreams cover the rest of the sleep.
        assert skipped_agents[0] is False

        # The session should NOT have "Session Resumed" in the prompt (no pause_seconds)
        assert cycle_ran

        # Dashboard sleeping status should have been restored (set_next_wake_at called)
        updated_session = await tracking_store.get_session(sid)
        assert updated_session is not None

    async def test_resume_mid_stall_sleeps_without_the_sleep_agents(
        self, tracking_store: TrackingStore
    ) -> None:
        """Resuming into a failed attempt's backoff keeps the sleep agents down, as
        the in-process sleep after a failure does."""
        wake_at = datetime.now(UTC) + timedelta(seconds=5)
        sid, _cid = await self._setup_sleeping_session(tracking_store, wake_at)
        capped = await create_test_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(capped, CycleStatus.RATE_LIMITED, error="cap")
        session = await tracking_store.get_session(sid)
        assert session is not None
        sleep_mock = AsyncMock(return_value=(None, None))

        with (
            patch("printer.core.orchestrator._get_harness", return_value=harness_mock()),
            patch("printer.core.orchestrator.sleep_between_cycles", sleep_mock),
        ):
            await resume_strategy_loop(
                make_strategy(),
                make_services(tracking_store, make_settings(), mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                session,
                initial_sleep_wake_at=wake_at,
                max_cycles=0,  # stop after the honoured sleep, before any attempt
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        [honoured] = sleep_mock.call_args_list
        assert honoured.kwargs["skip_sleep_agents"] is True

    async def test_restart_does_not_review_a_cycle_a_review_already_followed(
        self, tracking_store: TrackingStore
    ) -> None:
        """Regression: a forced review followed a cycle; a restart re-entered that
        cycle's sleep, and the screen, told "No previous reviews have been run." beside
        earlier reviews, approved a second one."""
        sid = "s1"
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        *earlier, cid = [await seed_report_cycle(tracking_store, sid) for _ in range(6)]
        # Its standing window lapsed a day ago: the gate forces the next review.
        await seed_review(tracking_store, sid, earlier[0], started_days_ago=9, delivered_days_ago=8)
        wake_at = datetime.now(UTC) + timedelta(seconds=_MIN_SLEEP_SECONDS + 300)
        await tracking_store.set_next_wake_at(sid, cid, wake_at)
        screen = harness_mock(model="haiku", effort="low")
        screen.run.return_value = AgentResult(
            output="", structured_output=DreamScreen(should_dream=True, reason="No prior reviews")
        )
        reviewer = harness_mock(model="opus", effort="high")
        reviewer.run.return_value = AgentResult(
            output="", structured_output=DreamReport(assessment="Reviewed.")
        )
        harnesses = RoleHarnesses(
            watcher=harness_mock(),
            dreamer=reviewer,
            screen=screen,
            light=harness_mock(),
            advisor=harness_mock(),
            optimizer=harness_mock(),
        )
        settings = make_settings(light_dream_enabled=False)
        # The cycle's own sleep: the gate forces a review, which completes.
        forced = await maybe_dream(
            make_dream_deps(
                tracking_store,
                session_id=sid,
                strategy=make_strategy(),
                settings=settings,
                mcp_http_url=_TEST_MCP_URL,
            ),
            cycle_id=cid,
            harness=reviewer,
            screen_harness=screen,
            sleep_seconds=_MIN_SLEEP_SECONDS + 300,
            health=make_health(),
        )
        assert forced is not None

        # Deploy restart: the boot sweep, then auto-resume honours the rest of the window.
        await tracking_store.reap_stale_sessions()
        session = await tracking_store.get_session(sid)
        assert session is not None
        dreamt = asyncio.Event()

        async def dream_then_signal(*args: Any, **kwargs: Any) -> object:
            try:
                return await maybe_dream(*args, **kwargs)
            finally:
                dreamt.set()

        async def sleep_until_dreamt(**_kwargs: object) -> None:
            # The dreamer runs beside the sleep and dies with it: hold the sleep open.
            await asyncio.wait_for(dreamt.wait(), timeout=10)

        with (
            patch("printer.core.orchestrator._get_harness", return_value=harness_mock()),
            patch("printer.core.orchestrator.RoleHarnesses.build", return_value=harnesses),
            patch("printer.core.sleep_phase.maybe_dream", new=dream_then_signal),
            patch("printer.core.sleep_phase.sleep_without_watcher", new=sleep_until_dreamt),
        ):
            await resume_strategy_loop(
                make_strategy(),
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                session,
                initial_sleep_wake_at=wake_at,
                max_cycles=0,  # stop after the honoured sleep, before any attempt
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        assert dreamt.is_set()
        screen.run.assert_not_called()
        assert reviewer.run.await_count == 1
        assert await tracking_store.count_session_dreams(sid) == 2
        assert await tracking_store.get_session_dream_screens(sid) == []

    async def test_resume_past_wake_at_runs_immediately(
        self, tracking_store: TrackingStore
    ) -> None:
        """Auto-resume with past next_wake_at effectively runs immediately (1s sleep)."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()
        past_wake = datetime.now(UTC) - timedelta(minutes=10)
        sid, _cid = await self._setup_sleeping_session(tracking_store, past_wake)
        session = await tracking_store.get_session(sid)
        assert session is not None

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            shutdown.set()
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        sleep_seconds_list: list[float] = []

        async def mock_sleep_with_watcher(**kwargs: object) -> tuple[None, None]:
            sleep_seconds_list.append(float(str(kwargs.get("sleep_seconds", 0))))
            return None, None

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch(
                "printer.core.orchestrator.sleep_between_cycles",
                side_effect=mock_sleep_with_watcher,
            ),
        ):
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                initial_sleep_wake_at=past_wake,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # First sleep (resume) should be 1s (clamped by compute_sleep_from_wake_at)
        assert len(sleep_seconds_list) >= 1
        assert sleep_seconds_list[0] == 1

    async def test_manual_resume_skips_initial_sleep(self, tracking_store: TrackingStore) -> None:
        """Manual resume (no initial_sleep_wake_at) runs cycle immediately."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()
        wake_at = datetime.now(UTC) + timedelta(hours=1)
        sid, _cid = await self._setup_sleeping_session(tracking_store, wake_at)
        session = await tracking_store.get_session(sid)
        assert session is not None

        captured_prompts: list[str] = []

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            captured_prompts.append(prompt)
            shutdown.set()
            return AgentResult(
                output="ok",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=0.01),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            # No initial_sleep_wake_at — manual resume
            await resume_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

        # Should run immediately — short pause (< 60s) omits resume context
        assert len(captured_prompts) == 1
        assert "Session Resumed" not in captured_prompts[0]


class TestResumedSleepWake:
    async def test_a_wake_during_the_resumed_sleep_reaches_the_first_cycle(
        self, tracking_store: TrackingStore
    ) -> None:
        """An operator wake that ends the sleep a restart resumed is the first
        cycle's wake reason, as it would be in-process."""
        sid = "wake-s1"
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        cid = await create_test_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(
            cid,
            CycleStatus.COMPLETED,
            structured_output=CycleReport(summary="held", wait_seconds=600).model_dump_json(),
        )
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        session = await tracking_store.get_session(sid)
        assert session is not None

        wake = asyncio.Event()
        arrivals: list[CycleArrival] = []

        async def run_cycle(*_args: object, **kwargs: Any) -> CycleOutcome:
            arrivals.append(kwargs["arrival"])
            return CycleOutcome(cycle_id=None, result=AgentResult(output="", exit_code=0))

        async def wake_soon() -> None:
            await asyncio.sleep(0.05)
            wake.set()

        waker = asyncio.create_task(wake_soon())
        with (
            patch("printer.core.orchestrator._get_harness", return_value=harness_mock()),
            patch("printer.core.orchestrator.run_cycle", side_effect=run_cycle),
        ):
            await resume_strategy_loop(
                make_strategy(),
                make_services(
                    tracking_store,
                    make_settings(dreamer_enabled=False, light_dream_enabled=False),
                    mcp_http_url=_TEST_MCP_URL,
                ),
                asyncio.Event(),
                session,
                initial_sleep_wake_at=datetime.now(UTC) + timedelta(minutes=10),
                resume_reason=ResumeReason.AUTO_RESUME_BOOT,
                max_cycles=1,
                wake=wake,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )
        await waker

        [arrival] = arrivals
        assert arrival.trigger_context is not None
        assert arrival.trigger_context.trigger_reason == "Manual wake requested"
        assert arrival.previous_report == CycleReport(summary="held", wait_seconds=600)


class TestWatchPollAnchor:
    """``_watch_poll_anchor`` — which instant the watcher's poll interval runs from."""

    async def _cycle(self, store: TrackingStore, *, ended: bool) -> str:
        await store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cid = await store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        if ended:
            await store.complete_cycle(cid, CycleStatus.COMPLETED)
        return cid

    async def test_anchors_to_the_sleep_window_start(self, tracking_store: TrackingStore) -> None:
        """With no check yet this window, the interval runs from the cycle's end."""
        cid = await self._cycle(tracking_store, ended=True)
        cycle = await tracking_store.get_cycle(cid)
        assert cycle is not None
        assert await _watch_poll_anchor(tracking_store, "s1", cid) == cycle.ended_at

    async def test_a_check_inside_the_window_wins(self, tracking_store: TrackingStore) -> None:
        """A check already taken this window pushes the next one a full interval out."""
        cid = await self._cycle(tracking_store, ended=True)
        spec = WatcherSpec(symbols=["SPY"], prompt="price > 500", baseline="SPY at $499")
        watcher_id = await tracking_store.create_watcher(
            "s1", cid, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )
        check_id = await seed_watcher_check(
            tracking_store,
            watcher_id=watcher_id,
            check_number=1,
            triggered=False,
            duration_ms=100,
            summary="quiet",
        )

        check = await tracking_store.get_watcher_check(check_id)
        assert check is not None
        assert await _watch_poll_anchor(tracking_store, "s1", cid) == datetime.fromisoformat(
            check["timestamp"]
        )

    async def test_no_anchor_when_the_cycle_never_ended(
        self, tracking_store: TrackingStore
    ) -> None:
        """A cycle killed mid-run has no sleep window — a stale check must not
        make the watcher check immediately."""
        cid = await self._cycle(tracking_store, ended=False)
        assert await _watch_poll_anchor(tracking_store, "s1", cid) is None

    async def test_no_anchor_without_a_cycle(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        assert await _watch_poll_anchor(tracking_store, "s1", "") is None


class TestShutdownBehavior:
    async def test_shutdown_during_sleep_exits_immediately(
        self, tracking_store: TrackingStore
    ) -> None:
        """Ctrl+C during sleep should wake immediately and exit."""
        settings = make_settings(light_dream_enabled=False, dreamer_enabled=False)
        strategy = make_strategy()
        shutdown = asyncio.Event()

        call_count = 0

        async def mock_run(
            prompt: str,
            mcp_config: McpConfig,
            session_id: str = "",
            output: object = None,
            **_kwargs: object,
        ) -> AgentResult:
            nonlocal call_count
            call_count += 1
            return AgentResult(
                output="done",
                exit_code=0,
                metadata={},
                structured_output=CycleReport(summary="ok", wait_seconds=3600),
            )

        mock_harness = harness_mock()
        mock_harness.run = mock_run

        async def signal_during_sleep() -> None:
            # Wait for first cycle to complete, then signal during sleep
            while call_count < 1:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)  # Let sleep start
            shutdown.set()

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            async with asyncio.TaskGroup() as tg:
                tg.create_task(
                    run_strategy_loop(
                        strategy,
                        make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                        shutdown,
                        session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                        session_id=await _new_session(tracking_store, strategy, settings),
                    )
                )
                tg.create_task(signal_during_sleep())

        # Only 1 cycle ran — loop exited during sleep, not after another cycle
        assert call_count == 1

    async def test_shutdown_before_first_cycle(self, tracking_store: TrackingStore) -> None:
        """If shutdown is set before the loop starts, no cycles should run."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()
        shutdown.set()  # Already signaled

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        mock_harness.run.assert_not_called()

    async def test_harness_error_still_completes_session(
        self, tracking_store: TrackingStore
    ) -> None:
        """If harness.run() raises, the cycle is marked failed and the session stops cleanly."""
        settings = make_settings()
        strategy = make_strategy()
        shutdown = asyncio.Event()

        mock_harness = harness_mock()
        mock_harness.run.side_effect = RuntimeError("harness crashed")

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
        ):
            await run_strategy_loop(
                strategy,
                make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
                shutdown,
                max_cycles=1,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                session_id=await _new_session(tracking_store, strategy, settings),
            )

        # Session should be stopped cleanly
        sessions = await tracking_store.list_sessions()
        assert len(sessions) == 1
        assert sessions[0].status == SessionStatus.STOPPED

        # Cycle should be marked as failed
        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 1
        assert cycles[0].status == CycleStatus.FAILED


# ── reconcile_before_cycle ──────────────────────────────────────────────


class TestReconcileBeforeCycle:
    def _make_order(
        self,
        order_id: str = "order-1",
        status: OrderStatus = OrderStatus.FILLED,
        filled_avg_price: Decimal | None = Decimal("150.00"),
        symbol: str = "AAPL",
    ) -> Order:
        return Order(
            id=order_id,
            symbol=symbol,
            qty=Decimal("10"),
            filled_qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=status,
            filled_avg_price=filled_avg_price,
        )

    def _make_mock_client(self) -> AsyncMock:
        client = AsyncMock()
        client.get_positions.return_value = []
        client.estimate_fee_in_base = MagicMock(return_value=Decimal("0"))
        return client

    async def test_updates_stale_order(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )
        await tracking_store.record_session_order(
            order_id="order-1",
            client_order_id="ptr-sess1-order-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            cycle_id=cycle_id,
        )

        mock_client = self._make_mock_client()
        mock_client.get_order.return_value = self._make_order(
            order_id="order-1", status=OrderStatus.FILLED, filled_avg_price=Decimal("149.50")
        )
        log = MagicMock()

        await reconcile_before_cycle(
            tracking_store, _brokers(alpaca=mock_client), "sess1", log, settings=make_settings()
        )

        orders = await tracking_store.get_orders(cycle_id)
        assert orders[0].status == "filled"
        assert orders[0].filled_avg_price == Decimal("149.50")

    async def test_pre_cycle_pass_runs_after_one_in_flight(
        self, tracking_store: TrackingStore
    ) -> None:
        """A cycle due while another pass runs waits for it, then books its own fills."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.record_session_order(
            order_id="order-1",
            client_order_id="ptr-sess1-order-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="XYZ",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
        )
        mock_client = self._make_mock_client()
        mock_client.get_order.return_value = self._make_order(order_id="order-1", symbol="XYZ")

        async with tracking_store.virtual_book.reconcile_lock:
            pre_cycle = asyncio.create_task(
                reconcile_before_cycle(
                    tracking_store,
                    _brokers(alpaca=mock_client),
                    "sess1",
                    MagicMock(),
                    settings=make_settings(),
                )
            )
            for _ in range(10):
                await asyncio.sleep(0)
            queued = not pre_cycle.done()
        async with asyncio.timeout(5):
            await pre_cycle

        assert queued
        order = await tracking_store.get_session_order("order-1")
        assert order is not None
        assert (order.status, order.filled_qty) == ("filled", Decimal("10"))

    async def test_skips_unchanged_status(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )
        await tracking_store.record_session_order(
            order_id="order-1",
            client_order_id="ptr-sess1-order-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            cycle_id=cycle_id,
            status="new",
        )

        mock_client = self._make_mock_client()
        mock_client.get_order.return_value = self._make_order(
            order_id="order-1", status=OrderStatus.NEW, filled_avg_price=None
        )
        log = MagicMock()

        await reconcile_before_cycle(
            tracking_store, _brokers(alpaca=mock_client), "sess1", log, settings=make_settings()
        )

        orders = await tracking_store.get_orders(cycle_id)
        assert orders[0].status == "new"

    async def test_handles_api_error_gracefully(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )
        await tracking_store.record_session_order(
            order_id="order-1",
            client_order_id="ptr-sess1-order-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="limit",
            cycle_id=cycle_id,
        )

        mock_client = self._make_mock_client()
        mock_client.get_order.side_effect = ConnectionError("Alpaca down")
        log = MagicMock()

        # Should not raise
        await reconcile_before_cycle(
            tracking_store, _brokers(alpaca=mock_client), "sess1", log, settings=make_settings()
        )

        # Order status unchanged
        orders = await tracking_store.get_orders(cycle_id)
        assert orders[0].status == "submitted"

    async def test_no_pending_orders_is_noop(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")

        mock_client = self._make_mock_client()
        log = MagicMock()

        await reconcile_before_cycle(
            tracking_store, _brokers(alpaca=mock_client), "sess1", log, settings=make_settings()
        )

        mock_client.get_order.assert_not_called()


# ── Order Cleanup on Stop ─────────────────────────────────────────────────


class TestOrdersPreservedOnStop:
    @patch("printer.core.orchestrator.run_cycle")
    async def test_pending_orders_preserved_on_stop(
        self,
        mock_run_cycle: MagicMock,
        tracking_store: TrackingStore,
    ) -> None:
        """Pending orders are NOT cancelled when a strategy stops."""
        strategy = make_strategy(name="test-strat")
        settings = make_settings()
        shutdown = asyncio.Event()

        session_id = "test-session"
        await tracking_store.create_session(session_id, "test-strat", "claude_agent_sdk", "opus")

        from printer.core.virtual_book import VirtualBook

        vbook = VirtualBook(tracking_store)
        await vbook.record_order(
            "ord-pending",
            "ptr-test-strat-abc",
            session_id,
            "test-strat",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )

        async def _stop_after_cycle(*args: object, **kwargs: object) -> CycleOutcome:
            shutdown.set()
            return CycleOutcome(cycle_id="c1", result=AgentResult(output="done"))

        mock_run_cycle.side_effect = _stop_after_cycle

        await run_strategy_loop(
            strategy,
            make_services(tracking_store, settings, mcp_http_url=_TEST_MCP_URL),
            shutdown,
            max_cycles=1,
            session_id=session_id,
            session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
        )

        # Order should still be open — not cancelled
        row = await tracking_store.get_session_order("ord-pending")
        assert row is not None
        assert row.status == "submitted"


# ── Broker-Aware MCP Config ─────────────────────────────────────────────


class TestMcpConfig:
    def test_for_trading_builds_the_trading_server(self) -> None:
        cfg = McpConfig.for_trading("http://127.0.0.1:9090/mcp", "test-token-abc")
        server = cfg.servers_dict()["trading"]
        assert server["type"] == "http"
        assert server["url"] == "http://127.0.0.1:9090/mcp"
        assert server["headers"]["Authorization"] == "Bearer test-token-abc"

    def test_for_trading_rejects_empty_inputs(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="non-empty url and bearer_token"):
            McpConfig.for_trading("", "tok")
        with pytest.raises(ValueError, match="non-empty url and bearer_token"):
            McpConfig.for_trading("http://x", "")

    def test_empty(self) -> None:
        assert McpConfig.empty().is_empty
        assert McpConfig.empty().servers_dict() == {}
        assert McpConfig.empty().env_vars() == {}


# ── Kalshi Strategy Run Cycle ────────────────────────────────────────────


class TestRunCycleKalshi:
    async def test_kalshi_strategy_uses_unified_mcp_url(
        self, tracking_store: TrackingStore
    ) -> None:

        settings = make_kalshi_settings()
        strategy = make_strategy(markets=["prediction"])

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(
            output="Kalshi agent completed", exit_code=0, metadata={}
        )

        outcome = await run_cycle(
            strategy,
            settings,
            tracking_store,
            RunContextRegistry(),
            _TEST_MCP_URL,
            session_id="test-session",
            arrival=make_arrival(),
            session_brokers=mock_session_brokers(kalshi=mock_kalshi_client()),
            harness=mock_harness,
            stop_requested=asyncio.Event(),
        )
        result = outcome.result

        assert result.exited_clean

        # Verify MCP config contains the unified URL
        call_args = mock_harness.run.call_args
        mcp_config = call_args[0][1]  # second positional arg
        assert isinstance(mcp_config, McpConfig)
        assert mcp_config.trading_url == _TEST_MCP_URL

    async def test_kalshi_session_id_passed(self, tracking_store: TrackingStore) -> None:

        settings = make_kalshi_settings()
        strategy = make_strategy(markets=["prediction"])

        mock_harness = harness_mock()
        mock_harness.run.return_value = AgentResult(output="done", exit_code=0, metadata={})

        await run_cycle(
            strategy,
            settings,
            tracking_store,
            RunContextRegistry(),
            _TEST_MCP_URL,
            session_id="kalshi-sid",
            arrival=make_arrival(),
            session_brokers=mock_session_brokers(kalshi=mock_kalshi_client()),
            harness=mock_harness,
            stop_requested=asyncio.Event(),
        )

        # session_id is the third positional arg to harness.run()
        call_args = mock_harness.run.call_args[0]
        assert call_args[2] == "kalshi-sid"


# ── Reconcile with None client (Kalshi) ──────────────────────────────────


class TestReconcileNoneClient:
    async def test_kalshi_market_none_client_is_noop(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "kalshi-strat", "claude_agent_sdk", "opus")
        log = MagicMock()

        await reconcile_before_cycle(
            tracking_store,
            _brokers(),  # empty map — Kalshi sessions are skipped in run_reconciliation
            "sess1",
            log,
            settings=make_settings(),
        )

        # The wrapper swallows reconciliation errors into this warning.
        log.warning.assert_not_called()


class TestKalshiOrderAdapter:
    def test_adapts_filled_order(self) -> None:
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter as _KalshiOrderAdapter
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractOrderStatus,
            ContractOrderType,
            ContractSide,
        )

        order = ContractOrder(
            order_id="ord-1",
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.65"),
            no_price=Decimal("0.35"),
            count=10,
            remaining_count=0,
            filled_count=10,
            taker_fill_cost=Decimal("6.50"),
            outcome_side=ContractSide.YES,
        )

        adapter = _KalshiOrderAdapter(order, ContractSide.YES)
        assert adapter.status == ContractOrderStatus.EXECUTED
        assert adapter.filled_qty == Decimal("10")
        assert adapter.filled_avg_price == Decimal("6.50") / Decimal("10")

    def test_unfilled_order_has_no_fill_price(self) -> None:
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter as _KalshiOrderAdapter
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractOrderStatus,
            ContractOrderType,
            ContractSide,
        )

        order = ContractOrder(
            order_id="ord-2",
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.RESTING,
            yes_price=Decimal("0.65"),
            no_price=Decimal("0.35"),
            count=10,
            remaining_count=10,
            filled_count=0,
        )

        adapter = _KalshiOrderAdapter(order, ContractSide.YES)
        assert adapter.filled_qty == Decimal("0")
        assert adapter.filled_avg_price is None

    def test_market_order_with_zero_yes_price(self) -> None:
        """Market orders have yes_price=0 but still have fill costs."""
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter as _KalshiOrderAdapter
        from printer.trading.prediction import (
            ContractAction,
            ContractOrder,
            ContractOrderStatus,
            ContractOrderType,
            ContractSide,
        )

        order = ContractOrder(
            order_id="ord-3",
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0"),
            no_price=Decimal("0"),
            count=5,
            remaining_count=0,
            filled_count=5,
            taker_fill_cost=Decimal("3.00"),
            outcome_side=ContractSide.YES,
        )

        adapter = _KalshiOrderAdapter(order, ContractSide.YES)
        assert adapter.filled_qty == Decimal("5")
        assert adapter.filled_avg_price == Decimal("3.00") / Decimal("5")

    def test_no_side_price_follows_the_held_contract(self) -> None:
        """A sell NO reads back as a YES-leg buy; the adapter prices it per NO contract."""
        from printer.brokers.kalshi.reconcile import KalshiOrderAdapter as _KalshiOrderAdapter
        from printer.trading.prediction import ContractOrder, ContractSide

        read = ContractOrder.model_validate(
            {
                "order_id": "ord-4",
                "action": "buy",
                "side": "yes",
                "outcome_side": "yes",
                "fill_count_fp": "200.00",
                "taker_fill_cost_dollars": "24.00",
            }
        )
        assert _KalshiOrderAdapter(read, ContractSide.NO).filled_avg_price == Decimal("0.88")


# ── Crypto market dispatch tests ────────────────────────────────────────


class TestCryptoMarketDispatch:
    async def test_reconcile_uses_alpaca_for_crypto(self, tracking_store: TrackingStore) -> None:
        """reconcile_before_cycle should accept AlpacaClient for MarketType.CRYPTO."""
        await tracking_store.create_session("csess", "crypto-strat", "claude_agent_sdk", "opus")
        log = MagicMock()
        mock_client = AsyncMock()
        mock_client.get_order = AsyncMock()

        await reconcile_before_cycle(
            tracking_store,
            _brokers(alpaca=mock_client),
            "csess",
            log,
            settings=make_settings(),
        )

        # The wrapper swallows reconciliation errors into this warning.
        log.warning.assert_not_called()


# ── Drift on a pre-cycle pass ────────────────────────────────────────────


@pytest.mark.usefixtures("drift_clock")
async def test_pre_cycle_pass_never_trades_drift(tracking_store: TrackingStore) -> None:
    """A single-session pass sees persistent unclaimed drift and another session's
    open order: it leaves both to the operator, closing and canceling nothing."""
    await tracking_store.create_session("sess1", "strat1", "claude_agent_sdk", "opus")
    client = AsyncMock()
    client.get_positions.return_value = [
        BrokerPosition(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            market_value=Decimal("1000"),
            cost_basis=Decimal("1000"),
            unrealized_pnl=Decimal("0"),
            current_price=Decimal("100"),
            avg_entry_price=Decimal("100"),
        )
    ]
    client.get_orders_since.return_value = [
        Order(
            id="other-session-order",
            symbol="MSFT",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            client_order_id="ptr-sess2abc-x",
        )
    ]
    for _ in range(2):
        await reconcile_before_cycle(
            tracking_store, _brokers(alpaca=client), "sess1", MagicMock(), settings=make_settings()
        )
    client.get_positions.assert_awaited()
    client.close_position.assert_not_awaited()
    client.cancel_order.assert_not_awaited()


# ── Harness config dicts ─────────────────────────────────────────────


class TestDefaultsCoverAllHarnesses:
    def test_all_roles_cover_all_harnesses(self) -> None:
        from printer.support.model_config import ROLE_KEYS
        from printer.support.types import AgentHarnessType

        # Every configurable role has defaults, and its config key is a RoleDefaults field.
        assert {role.config_key for role in DEFAULTS} == ROLE_KEYS
        for role in DEFAULTS:
            for bt in AgentHarnessType:
                # SCRIPTED only applies to the agent; sleep roles use other harnesses.
                if bt == AgentHarnessType.SCRIPTED and role != AgentRole.AGENT:
                    continue
                assert bt in DEFAULTS[role], f"{role}/{bt} missing from DEFAULTS"

    def test_config_values_are_string_pairs(self) -> None:
        for role_key, harnesses in DEFAULTS.items():
            for bt, (model, effort) in harnesses.items():
                assert isinstance(model, str), f"{role_key}/{bt} model is not str"
                assert isinstance(effort, str), f"{role_key}/{bt} effort is not str"


class TestResolveModel:
    """Tests for resolve_model and resolve_role resolution chain."""

    def test_no_overrides_returns_hardcoded_default(self) -> None:
        from printer.support.types import AgentHarnessType

        model, effort = resolve_model(AgentRole.WATCHER, AgentHarnessType.CLAUDE_AGENT_SDK)
        assert (model, effort) == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.CLAUDE_AGENT_SDK]

    def test_settings_override_model(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(watcher=RoleConfig(model="haiku"))
        model, effort = resolve_model(
            AgentRole.WATCHER, AgentHarnessType.CLAUDE_AGENT_SDK, defaults=defaults
        )
        assert model == "haiku"
        # effort unchanged
        assert effort == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.CLAUDE_AGENT_SDK][1]

    def test_strategy_override_beats_settings(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(watcher=RoleConfig(model="haiku"))
        strat = RoleConfig(model="opus")
        _, model, _ = resolve_role(
            AgentRole.WATCHER,
            AgentHarnessType.CLAUDE_AGENT_SDK,
            defaults=defaults,
            strategy_roles={AgentRole.WATCHER.config_key: strat},
        )
        assert model == "opus"

    def test_resolve_model_substitutes_scripted_for_non_agent_role(self) -> None:
        """SCRIPTED has no DEFAULTS entry for sleep/summarize roles → substitute."""
        from printer.support.types import AgentHarnessType

        # Would KeyError on DEFAULTS[SUMMARIZE][SCRIPTED] without substitution.
        model, effort = resolve_model(AgentRole.SUMMARIZE, AgentHarnessType.SCRIPTED)
        # Substituted to the default Claude harness, returns its summarize defaults.
        assert (model, effort) == DEFAULTS[AgentRole.SUMMARIZE][AgentHarnessType.CLAUDE_AGENT_SDK]

        # AgentRole.AGENT keeps SCRIPTED (the only role where SCRIPTED is a real entry).
        model, effort = resolve_model(AgentRole.AGENT, AgentHarnessType.SCRIPTED)
        assert (model, effort) == DEFAULTS[AgentRole.AGENT][AgentHarnessType.SCRIPTED]

    def test_resolve_role_substitutes_scripted_for_non_agent_role(self) -> None:
        """SCRIPTED has no DEFAULTS entry for sleep/summarize/watcher roles → substitute."""
        from printer.support.types import AgentHarnessType

        harness, model, effort = resolve_role(AgentRole.WATCHER, AgentHarnessType.SCRIPTED)
        assert harness == AgentHarnessType.NOOP
        assert (model, effort) == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.NOOP]

        harness, model, effort = resolve_role(AgentRole.SUMMARIZE, AgentHarnessType.SCRIPTED)
        assert harness == AgentHarnessType.CLAUDE_AGENT_SDK
        assert (model, effort) == DEFAULTS[AgentRole.SUMMARIZE][AgentHarnessType.CLAUDE_AGENT_SDK]

        harness, model, effort = resolve_role(AgentRole.AGENT, AgentHarnessType.SCRIPTED)
        assert harness == AgentHarnessType.SCRIPTED
        assert (model, effort) == DEFAULTS[AgentRole.AGENT][AgentHarnessType.SCRIPTED]

    def test_resolve_role_harness_from_settings(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
        harness, model, effort = resolve_role(
            AgentRole.OPS_MONITOR, AgentHarnessType.CLAUDE_AGENT_SDK, defaults=defaults
        )
        assert harness == AgentHarnessType.NOOP
        # model/effort should use the noop defaults
        assert (model, effort) == DEFAULTS[AgentRole.OPS_MONITOR][AgentHarnessType.NOOP]

    def test_resolve_role_strategy_harness_beats_settings(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(watcher=RoleConfig(harness=AgentHarnessType.CODEX))
        strat = RoleConfig(harness=AgentHarnessType.NOOP)
        harness, model, effort = resolve_role(
            AgentRole.WATCHER,
            AgentHarnessType.CLAUDE_AGENT_SDK,
            defaults=defaults,
            strategy_roles={AgentRole.WATCHER.config_key: strat},
        )
        assert harness == AgentHarnessType.NOOP
        # model/effort should cascade to the new harness's hardcoded defaults
        assert (model, effort) == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.NOOP]

    def test_unknown_role_raises_key_error(self) -> None:
        from printer.support.types import AgentHarnessType

        with pytest.raises(KeyError):
            resolve_model(AgentRole.HOOK, AgentHarnessType.CLAUDE_AGENT_SDK)

        with pytest.raises(KeyError):
            resolve_role(AgentRole.HOOK, AgentHarnessType.CLAUDE_AGENT_SDK)

    def test_settings_override_effort_only(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(watcher=RoleConfig(effort="high"))
        model, effort = resolve_model(
            AgentRole.WATCHER, AgentHarnessType.CLAUDE_AGENT_SDK, defaults=defaults
        )
        assert effort == "high"
        # model unchanged from hardcoded default
        assert model == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.CLAUDE_AGENT_SDK][0]

    def test_settings_harness_plus_strategy_model(self) -> None:
        from printer.support.types import AgentHarnessType

        defaults = RoleDefaults(watcher=RoleConfig(harness=AgentHarnessType.CODEX))
        strat = RoleConfig(model="opus")
        harness, model, effort = resolve_role(
            AgentRole.WATCHER,
            AgentHarnessType.CLAUDE_AGENT_SDK,
            defaults=defaults,
            strategy_roles={AgentRole.WATCHER.config_key: strat},
        )
        assert harness == AgentHarnessType.CODEX
        assert model == "opus"
        # effort from codex hardcoded default (not the passed harness's)
        assert effort == DEFAULTS[AgentRole.WATCHER][AgentHarnessType.CODEX][1]


class TestGetRoleHarness:
    """Tests for _get_role_harness harness-type resolution."""

    def test_no_roles_uses_strategy_harness(self) -> None:
        from printer.core.sleep_phase import _get_role_harness
        from printer.support.types import AgentHarnessType

        strategy = make_strategy(harness="noop")
        settings = make_settings()
        assert strategy.roles is None
        harness = _get_role_harness(strategy, AgentRole.WATCHER, settings)
        assert harness.harness_type == AgentHarnessType.NOOP

    def test_role_override_uses_override_harness(self) -> None:
        from printer.core.sleep_phase import _get_role_harness
        from printer.support.types import AgentHarnessType

        strategy = make_strategy(
            harness="claude_agent_sdk",
            roles={"watcher": {"harness": "noop"}},
        )
        settings = make_settings()
        harness = _get_role_harness(strategy, AgentRole.WATCHER, settings)
        assert harness.harness_type == AgentHarnessType.NOOP
        model, effort = DEFAULTS[AgentRole.WATCHER][AgentHarnessType.NOOP]
        assert harness.model == model
        assert harness.effort == effort

    def test_role_not_in_overrides_falls_back(self) -> None:
        from printer.core.sleep_phase import _get_role_harness
        from printer.support.types import AgentHarnessType

        strategy = make_strategy(
            harness="noop",
            roles={"watcher": {"harness": "claude_agent_sdk"}},
        )
        settings = make_settings()
        # light (light_dreamer) is not overridden — should fall back to strategy.harness (noop)
        harness = _get_role_harness(strategy, AgentRole.LIGHT_DREAMER, settings)
        assert harness.harness_type == AgentHarnessType.NOOP

    def test_screen_follows_dreamer_harness(self) -> None:
        from printer.core.sleep_phase import _get_role_harness

        strategy = make_strategy(harness="noop", roles={"dreamer": {"harness": "claude_agent_sdk"}})
        harness = _get_role_harness(strategy, AgentRole.DREAMER_SCREEN, make_settings())
        assert harness.harness_type == AgentHarnessType.CLAUDE_AGENT_SDK
        model, effort = DEFAULTS[AgentRole.DREAMER_SCREEN][AgentHarnessType.CLAUDE_AGENT_SDK]
        assert (harness.model, harness.effort) == (model, effort)

    def test_screen_override_beats_dreamer(self) -> None:
        from printer.core.sleep_phase import _get_role_harness

        strategy = make_strategy(
            harness="claude_agent_sdk",
            roles={"dreamer": {"harness": "claude_agent_sdk"}, "screen": {"harness": "noop"}},
        )
        harness = _get_role_harness(strategy, AgentRole.DREAMER_SCREEN, make_settings())
        assert harness.harness_type == AgentHarnessType.NOOP

    def test_global_screen_harness_beats_dreamer(self) -> None:
        from printer.core.sleep_phase import _get_role_harness

        strategy = make_strategy(
            harness="claude_agent_sdk", roles={"dreamer": {"harness": "claude_agent_sdk"}}
        )
        settings = make_settings(
            models=RoleDefaults(screen=RoleConfig(harness=AgentHarnessType.NOOP))
        )
        harness = _get_role_harness(strategy, AgentRole.DREAMER_SCREEN, settings)
        assert harness.harness_type == AgentHarnessType.NOOP

    def test_global_dreamer_harness_carries_screen(self) -> None:
        from printer.core.sleep_phase import _get_role_harness

        strategy = make_strategy(harness="noop")
        settings = make_settings(
            models=RoleDefaults(dreamer=RoleConfig(harness=AgentHarnessType.CLAUDE_AGENT_SDK))
        )
        harness = _get_role_harness(strategy, AgentRole.DREAMER_SCREEN, settings)
        assert harness.harness_type == AgentHarnessType.CLAUDE_AGENT_SDK

    def test_screen_model_only_override_keeps_dreamer_harness(self) -> None:
        """A model-only screen override lands on the dreamer's harness."""
        from printer.core.sleep_phase import _get_role_harness

        strategy = make_strategy(harness="noop", roles={"dreamer": {"harness": "claude_agent_sdk"}})
        settings = make_settings(models=RoleDefaults(screen=RoleConfig(model="m")))
        harness = _get_role_harness(strategy, AgentRole.DREAMER_SCREEN, settings)
        _, effort = DEFAULTS[AgentRole.DREAMER_SCREEN][AgentHarnessType.CLAUDE_AGENT_SDK]
        assert (harness.harness_type, harness.model, harness.effort) == (
            AgentHarnessType.CLAUDE_AGENT_SDK,
            "m",
            effort,
        )


class TestFetchSleepWindow:
    """Tests for fetch_sleep_window edge cases and skip conditions."""

    @pytest.fixture(autouse=True)
    def _block_cycle_external_apis(self) -> None:
        # These tests exercise the real market_data_for path with @patch on
        # MarketDataClient — opt out of conftest's global block.
        return

    @staticmethod
    def _make_position(symbol: str = "AAPL", cost_basis: Decimal = Decimal("1500")) -> MagicMock:
        pos = MagicMock()
        pos.symbol = symbol
        pos.cost_basis = cost_basis
        return pos

    async def test_skip_short_sleep(self) -> None:
        settings = make_settings()
        now = datetime.now(UTC)
        result = await fetch_sleep_window(
            settings,
            [self._make_position()],
            frozenset({MarketType.STOCKS}),
            now - timedelta(seconds=60),  # 60s < 120s minimum
            now,
        )
        assert result is None

    async def test_prediction_only_no_kalshi_creds(self) -> None:
        """Events-only with no Kalshi credentials returns None."""
        settings = make_settings()
        settings.kalshi_api_key_id = MagicMock()
        settings.kalshi_api_key_id.get_secret_value.return_value = ""
        settings.kalshi_private_key = MagicMock()
        settings.kalshi_private_key.get_secret_value.return_value = ""
        now = datetime.now(UTC)
        result = await fetch_sleep_window(
            settings,
            [self._make_position("KXSPY:yes")],
            frozenset({MarketType.PREDICTION}),
            now - timedelta(hours=1),
            now,
        )
        assert result is None

    async def test_skip_no_credentials(self) -> None:
        """No Alpaca and no Kalshi credentials returns None."""
        settings = make_settings()
        settings.alpaca_api_key = MagicMock()
        settings.alpaca_api_key.get_secret_value.return_value = ""
        settings.alpaca_secret_key = MagicMock()
        settings.alpaca_secret_key.get_secret_value.return_value = ""
        settings.kalshi_api_key_id = MagicMock()
        settings.kalshi_api_key_id.get_secret_value.return_value = ""
        settings.kalshi_private_key = MagicMock()
        settings.kalshi_private_key.get_secret_value.return_value = ""
        now = datetime.now(UTC)
        result = await fetch_sleep_window(
            settings,
            [self._make_position()],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )
        assert result is None

    @patch("printer.brokers.MarketDataClient")
    async def test_prediction_only_positions_still_fetch_the_index(
        self, mock_md_cls: MagicMock
    ) -> None:
        """Only Kalshi positions, but STOCKS is enabled: the window still covers SPY."""
        mock_md_cls.return_value = AsyncMock(
            **{"get_bars.return_value": [], "get_news.return_value": []}
        )
        settings = make_settings()
        now = datetime.now(UTC)
        result = await fetch_sleep_window(
            settings,
            [self._make_position("KXSPY:yes")],
            frozenset({MarketType.PREDICTION, MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )
        assert result is not None
        assert result.position_summaries == []
        mock_md_cls.return_value.get_bars.assert_awaited_once()
        assert mock_md_cls.return_value.get_bars.await_args.args[0] == "SPY"

    @patch("printer.brokers.MarketDataClient")
    async def test_basic_fetch(self, mock_md_cls: MagicMock) -> None:
        """Verify summaries are built from mocked bar data."""
        from printer.trading.models import Bar, NewsArticle

        settings = make_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=2)

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client

        # Mock bars for AAPL and SPY
        aapl_bars = [
            Bar(
                symbol="AAPL",
                timestamp=start,
                open=Decimal("150"),
                high=Decimal("155"),
                low=Decimal("149"),
                close=Decimal("152"),
                volume=Decimal("1000000"),
            ),
            Bar(
                symbol="AAPL",
                timestamp=now,
                open=Decimal("152"),
                high=Decimal("154"),
                low=Decimal("151"),
                close=Decimal("153"),
                volume=Decimal("500000"),
            ),
        ]
        spy_bars = [
            Bar(
                symbol="SPY",
                timestamp=start,
                open=Decimal("500"),
                high=Decimal("505"),
                low=Decimal("498"),
                close=Decimal("502"),
                volume=Decimal("10000000"),
            ),
        ]
        mock_client.get_bars = AsyncMock(side_effect=[aapl_bars, spy_bars])
        mock_client.get_news = AsyncMock(
            return_value=[
                NewsArticle(
                    id=1,
                    headline="Apple rises",
                    source="Reuters",
                    summary="",
                    created_at=now,
                    updated_at=now,
                    symbols=["AAPL"],
                ),
            ]
        )
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("AAPL")],
            frozenset({MarketType.STOCKS}),
            start,
            now,
        )
        assert result is not None
        assert len(result.position_summaries) == 1
        assert result.position_summaries[0].symbol == "AAPL"
        assert result.position_summaries[0].sleep_open == Decimal("150")
        assert result.position_summaries[0].sleep_close == Decimal("153")
        assert result.position_summaries[0].sleep_high == Decimal("155")
        assert result.position_summaries[0].volume == Decimal("1500000")
        assert result.index_summary is not None
        assert result.index_summary.symbol == "SPY"
        assert len(result.news_headlines) == 1
        assert "Apple rises" in result.news_headlines[0]
        assert (result.prices_unavailable, result.news_unavailable) == (False, False)

    @patch("printer.brokers.MarketDataClient")
    async def test_caps_at_24h(self, mock_md_cls: MagicMock) -> None:
        settings = make_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=48)

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(return_value=[])
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position()],
            frozenset({MarketType.STOCKS}),
            start,
            now,
        )
        assert result is not None
        assert result.capped is True
        assert result.sleep_duration_seconds == 48 * 3600
        # Verify effective start was capped
        expected_start = now - timedelta(seconds=_MAX_SLEEP_WINDOW_SECONDS)
        assert abs((result.sleep_started_at - expected_start).total_seconds()) < 2

    @patch("printer.brokers.MarketDataClient")
    async def test_capped_window_moves_from_first_hourly_bar(self, mock_md_cls: MagicMock) -> None:
        """A daily bar covers only the regular session, so a capped window reads hourly
        bars: its move starts at the window's first bar, overnight gap included."""
        from printer.trading.models import Bar

        settings = make_settings()
        now = datetime.now(UTC)

        def bar(hours_ago: int, open_: str, close: str) -> Bar:
            o, c = Decimal(open_), Decimal(close)
            return Bar(
                symbol="NVDA",
                timestamp=now - timedelta(hours=hours_ago),
                open=o,
                high=max(o, c),
                low=min(o, c),
                close=c,
                volume=Decimal("1000"),
            )

        # Yesterday's after-hours, then today's regular session after a gap down.
        hourly = [bar(22, "140", "139"), bar(6, "132", "133"), bar(1, "133", "134")]
        regular_session_only = [bar(6, "132", "134")]

        async def get_bars(symbol: str, *, timeframe: str, **_: object) -> list[Bar]:
            if symbol != "NVDA":
                return []
            return hourly if timeframe == "1Hour" else regular_session_only

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(side_effect=get_bars)
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("NVDA")],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=60),
            now,
        )

        assert result is not None and result.capped
        (summary,) = result.position_summaries
        assert (summary.sleep_open, summary.sleep_close) == (Decimal("140"), Decimal("134"))
        assert summary.change == (Decimal("134") - Decimal("140")) / Decimal("140")
        for call in mock_client.get_bars.await_args_list:
            assert call.kwargs["timeframe"] == "1Hour"
            assert call.kwargs["start"] == now - timedelta(seconds=_MAX_SLEEP_WINDOW_SECONDS)
            assert call.kwargs["end"] == now
            assert call.kwargs["limit"] >= _MAX_SLEEP_WINDOW_SECONDS // 3600

    @patch("printer.brokers.MarketDataClient")
    async def test_client_failure_raises(self, mock_md_cls: MagicMock) -> None:
        """A failed fetch raises, so the caller can mark the section unavailable."""
        mock_md_cls.side_effect = Exception("connection failed")
        settings = make_settings()
        now = datetime.now(UTC)

        with pytest.raises(Exception, match="connection failed"):
            await fetch_sleep_window(
                settings,
                [self._make_position()],
                frozenset({MarketType.STOCKS}),
                now - timedelta(hours=1),
                now,
            )

    @patch("printer.brokers.MarketDataClient")
    async def test_partial_bar_failure(self, mock_md_cls: MagicMock) -> None:
        """One symbol fails but others succeed."""
        from printer.trading.models import Bar

        settings = make_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client

        good_bars = [
            Bar(
                symbol="MSFT",
                timestamp=start,
                open=Decimal("400"),
                high=Decimal("405"),
                low=Decimal("398"),
                close=Decimal("403"),
                volume=Decimal("2000000"),
            ),
        ]
        mock_client.get_bars = AsyncMock(
            side_effect=[
                Exception("AAPL data unavailable"),
                good_bars,
                [],  # SPY
            ]
        )
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("AAPL"), self._make_position("MSFT")],
            frozenset({MarketType.STOCKS}),
            start,
            now,
        )
        assert result is not None
        symbols = [s.symbol for s in result.position_summaries]
        assert "MSFT" in symbols
        assert "AAPL" not in symbols  # failed, should be excluded
        assert not result.prices_unavailable

    @pytest.mark.parametrize("held", [["AAPL"], []], ids=["prices_and_news", "index_only"])
    @patch("printer.brokers.MarketDataClient")
    async def test_every_fetch_failing_raises(
        self, mock_md_cls: MagicMock, held: list[str]
    ) -> None:
        """No fetch came back at all: a failed fetch, raised so the cycle marks the
        section unavailable instead of dropping it like a quiet sleep. With
        nothing held, only the index is fetched and no news."""
        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(side_effect=RuntimeError("bars down"))
        mock_client.get_news = AsyncMock(side_effect=RuntimeError("news down"))
        now = datetime.now(UTC)

        with pytest.raises(RuntimeError, match="bars down"):
            await fetch_sleep_window(
                make_settings(),
                [self._make_position(s) for s in held],
                frozenset({MarketType.STOCKS}),
                now - timedelta(hours=1),
                now,
            )

    @pytest.mark.parametrize(
        ("bars", "news", "flags"),
        [
            ({"side_effect": RuntimeError("bars down")}, {"return_value": []}, (True, False)),
            ({"return_value": []}, {"side_effect": RuntimeError("news down")}, (False, True)),
        ],
        ids=["prices", "news"],
    )
    @patch("printer.brokers.MarketDataClient")
    async def test_a_failed_part_beside_an_empty_one_is_marked(
        self,
        mock_md_cls: MagicMock,
        bars: dict[str, object],
        news: dict[str, object],
        flags: tuple[bool, bool],
    ) -> None:
        """Only every fetch failing marks the whole section; the part that came
        back empty is a finding, and the failed one is flagged beside it."""
        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(**bars)
        mock_client.get_news = AsyncMock(**news)
        now = datetime.now(UTC)

        result = await fetch_sleep_window(
            make_settings(),
            [self._make_position("AAPL")],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )

        assert result is not None
        assert (result.prices_unavailable, result.news_unavailable) == flags
        assert (result.position_summaries, result.news_headlines) == ([], [])

    @patch("printer.brokers.MarketDataClient")
    async def test_index_failing_beside_a_quiet_holding_is_marked(
        self, mock_md_cls: MagicMock
    ) -> None:
        """One price fetch failing while the rest came back empty leaves nothing to
        show: the prices are flagged rather than the window reading as quiet."""

        async def get_bars(symbol: str, **_: object) -> list[object]:
            if symbol == "SPY":
                raise RuntimeError("bars down")
            return []

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(side_effect=get_bars)
        mock_client.get_news = AsyncMock(return_value=[])
        now = datetime.now(UTC)

        result = await fetch_sleep_window(
            make_settings(),
            [self._make_position("AAPL")],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )

        assert result is not None
        assert (result.prices_unavailable, result.news_unavailable) == (True, False)
        assert "\nPrices: " in _format_sleep_window(result)

    async def test_one_contract_failing_beside_a_quiet_one_is_marked(self) -> None:
        mock_kalshi = AsyncMock()
        mock_kalshi.get_trades = AsyncMock(side_effect=[RuntimeError("429"), ([], None)])
        now = datetime.now(UTC)

        result = await fetch_sleep_window(
            make_kalshi_settings(),
            [self._make_position("KXA-26MAR17:yes"), self._make_position("KXB-26MAR17:no")],
            frozenset({MarketType.PREDICTION}),
            now - timedelta(hours=1),
            now,
            prediction_broker=mock_kalshi,
        )

        assert result is not None
        assert result.prices_unavailable
        assert "\nPrices: " in _format_sleep_window(result)

    @patch("printer.brokers.MarketDataClient")
    async def test_every_price_fetch_failing_keeps_the_news(self, mock_md_cls: MagicMock) -> None:
        from printer.trading.models import NewsArticle

        now = datetime.now(UTC)
        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(side_effect=RuntimeError("bars down"))
        mock_client.get_news = AsyncMock(
            return_value=[
                NewsArticle(
                    id=1,
                    headline="Apple rises",
                    source="Reuters",
                    summary="",
                    created_at=now,
                    updated_at=now,
                    symbols=["AAPL"],
                )
            ]
        )

        result = await fetch_sleep_window(
            make_settings(),
            [self._make_position("AAPL")],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )

        assert result is not None
        assert (result.prices_unavailable, result.news_unavailable) == (True, False)
        assert (result.position_summaries, result.index_summary) == ([], None)
        assert result.news_headlines == ["AAPL: Apple rises (Reuters)"]
        assert "News:\n  AAPL: Apple rises (Reuters)\n" in _format_sleep_window(result)

    @patch("printer.brokers.MarketDataClient")
    async def test_every_news_fetch_failing_keeps_the_prices(self, mock_md_cls: MagicMock) -> None:
        now = datetime.now(UTC)
        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(return_value=[make_bar("AAPL")])
        mock_client.get_news = AsyncMock(side_effect=RuntimeError("news down"))

        result = await fetch_sleep_window(
            make_settings(),
            [self._make_position("AAPL")],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )

        assert result is not None
        assert (result.prices_unavailable, result.news_unavailable) == (False, True)
        assert [s.symbol for s in result.position_summaries] == ["AAPL"]
        assert result.index_summary is not None
        assert result.news_headlines == []

    @patch("printer.brokers.MarketDataClient")
    async def test_no_bars_skips_symbol(self, mock_md_cls: MagicMock) -> None:
        """Symbol with empty bars is excluded from summaries."""
        settings = make_settings()
        now = datetime.now(UTC)

        mock_client = AsyncMock()
        mock_md_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(return_value=[])  # empty for all
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position()],
            frozenset({MarketType.STOCKS}),
            now - timedelta(hours=1),
            now,
        )
        assert result is not None
        assert len(result.position_summaries) == 0

    async def test_kalshi_basic(self) -> None:
        """Kalshi trades are aggregated into PositionSleepSummary."""
        from printer.trading.prediction import Trade

        settings = make_kalshi_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        mock_kalshi = AsyncMock()

        trades = [
            Trade(
                ticker="KXSPY-26MAR17",
                yes_price=Decimal("0.55"),
                no_price=Decimal("0.45"),
                count=100,
                created_time=start + timedelta(minutes=10),
            ),
            Trade(
                ticker="KXSPY-26MAR17",
                yes_price=Decimal("0.60"),
                no_price=Decimal("0.40"),
                count=200,
                created_time=start + timedelta(minutes=30),
            ),
            Trade(
                ticker="KXSPY-26MAR17",
                yes_price=Decimal("0.58"),
                no_price=Decimal("0.42"),
                count=150,
                created_time=start + timedelta(minutes=50),
            ),
        ]
        mock_kalshi.get_trades = AsyncMock(return_value=(trades, None))
        mock_kalshi.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("KXSPY-26MAR17:yes")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=mock_kalshi,
        )
        assert result is not None
        assert len(result.position_summaries) == 1
        summary = result.position_summaries[0]
        assert summary.symbol == "KXSPY-26MAR17:yes"
        assert summary.sleep_open == Decimal("0.55")  # first trade yes_price
        assert summary.sleep_close == Decimal("0.58")  # last trade yes_price
        assert summary.sleep_high == Decimal("0.60")
        assert summary.sleep_low == Decimal("0.55")
        assert summary.volume == Decimal("450")  # 100 + 200 + 150
        assert result.index_summary is None  # no index for events

    async def test_kalshi_window_reads_need_neither_archive_nor_cutoff(self) -> None:
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)
        trade = kalshi_trade_row(
            "t1", (start + timedelta(minutes=5)).isoformat(), ticker="KXSPY-26MAR17"
        )
        kalshi = KalshiRoutes(
            {
                "/historical/cutoff": mock_response(503, {}),
                "/markets/trades": mock_response(json_data={"trades": [trade], "cursor": ""}),
            }
        )

        result = await fetch_sleep_window(
            make_kalshi_settings(),
            [self._make_position("KXSPY-26MAR17:yes")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=kalshi_broker_over(kalshi),
        )

        assert result is not None
        assert result.position_summaries[0].volume == Decimal("1.50")
        assert kalshi.calls == [
            (
                "/markets/trades",
                {"ticker": "KXSPY-26MAR17", "limit": "1000", "min_ts": str(int(start.timestamp()))},
            )
        ]

    async def test_kalshi_window_pages_back_to_its_start(self) -> None:
        """The open and volume come from the window's oldest trade, not the
        newest page — Kalshi pages trades newest first."""
        now = datetime.now(UTC)
        start = now - timedelta(hours=8)

        def row(trade_id: str, minutes: int, yes: str) -> dict[str, object]:
            created = (start + timedelta(minutes=minutes)).isoformat()
            return kalshi_trade_row(trade_id, created, ticker="KXSPY-26MAR17") | {
                "yes_price_dollars": yes
            }

        newest = {"trades": [row("t3", 400, "0.60"), row("t2", 300, "0.50")], "cursor": "c2"}
        oldest = {"trades": [row("t1", 10, "0.30")], "cursor": ""}
        kalshi = KalshiRoutes(
            {"/markets/trades": [mock_response(json_data=newest), mock_response(json_data=oldest)]}
        )

        result = await fetch_sleep_window(
            make_kalshi_settings(),
            [self._make_position("KXSPY-26MAR17:yes")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=kalshi_broker_over(kalshi),
        )

        assert result is not None
        summary = result.position_summaries[0]
        assert (summary.sleep_open, summary.sleep_close) == (Decimal("0.30"), Decimal("0.60"))
        assert summary.change == Decimal("1")
        assert summary.volume == Decimal("4.50")
        assert summary.covered_from is None
        assert [params.get("cursor") for _, params in kalshi.calls] == [None, "c2"]

    async def test_kalshi_window_past_the_page_cap_names_where_it_starts(self) -> None:
        now = datetime.now(UTC)
        start = now - timedelta(hours=8)
        rows = [
            kalshi_trade_row(f"t{i}", (now - timedelta(minutes=i)).isoformat(), "KXSPY-26MAR17")
            for i in range(1, 31)
        ]
        # Every page promises more, so the fetch stops at the cap.
        pages = [
            mock_response(json_data={"trades": rows[i * 3 : i * 3 + 3], "cursor": f"c{i + 1}"})
            for i in range(10)
        ]
        kalshi = KalshiRoutes({"/markets/trades": pages})

        result = await fetch_sleep_window(
            make_kalshi_settings(),
            [self._make_position("KXSPY-26MAR17:yes")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=kalshi_broker_over(kalshi),
        )

        assert result is not None
        assert len(kalshi.calls) == 10
        oldest = now - timedelta(minutes=30)
        assert result.position_summaries[0].covered_from == oldest
        assert f"KXSPY-26MAR17:yes: +0.0% since {oldest:%H:%M} (H" in _format_sleep_window(result)

    async def test_kalshi_no_side(self) -> None:
        """NO-side positions use no_price from trades."""
        from printer.trading.prediction import Trade

        settings = make_kalshi_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        mock_kalshi = AsyncMock()
        trades = [
            Trade(
                ticker="KXSPY-26MAR17",
                yes_price=Decimal("0.55"),
                no_price=Decimal("0.45"),
                count=100,
                created_time=start + timedelta(minutes=10),
            ),
        ]
        mock_kalshi.get_trades = AsyncMock(return_value=(trades, None))
        mock_kalshi.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("KXSPY-26MAR17:no")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=mock_kalshi,
        )
        assert result is not None
        assert result.position_summaries[0].sleep_open == Decimal("0.45")  # no_price

    async def test_kalshi_no_trades_in_window(self) -> None:
        """Trades exist but outside sleep window -> symbol skipped."""
        from printer.trading.prediction import Trade

        settings = make_kalshi_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        mock_kalshi = AsyncMock()
        # Trade is before the sleep window
        old_trade = Trade(
            ticker="KXSPY-26MAR17",
            yes_price=Decimal("0.50"),
            no_price=Decimal("0.50"),
            count=50,
            created_time=start - timedelta(hours=2),
        )
        mock_kalshi.get_trades = AsyncMock(return_value=([old_trade], None))
        mock_kalshi.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("KXSPY-26MAR17:yes")],
            frozenset({MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=mock_kalshi,
        )
        assert result is not None
        assert len(result.position_summaries) == 0

    @patch("printer.brokers.MarketDataClient")
    async def test_mixed_markets(self, mock_md_cls: MagicMock) -> None:
        """Mixed Alpaca + Kalshi positions both appear in summaries."""
        from printer.trading.models import Bar

        settings = make_settings(kalshi_api_key_id="test-key", kalshi_private_key="test-pk")
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        # Alpaca mock
        mock_md = AsyncMock()
        mock_md_cls.return_value = mock_md
        mock_md.get_bars = AsyncMock(
            side_effect=[
                [
                    Bar(
                        symbol="AAPL",
                        timestamp=start,
                        open=Decimal("150"),
                        high=Decimal("155"),
                        low=Decimal("149"),
                        close=Decimal("152"),
                        volume=Decimal("1000000"),
                    )
                ],
                [],  # SPY
            ]
        )
        mock_md.get_news = AsyncMock(return_value=[])
        mock_md.close = AsyncMock()

        # Kalshi mock
        from printer.trading.prediction import Trade

        mock_kalshi = AsyncMock()
        mock_kalshi.get_trades = AsyncMock(
            return_value=(
                [
                    Trade(
                        ticker="KXBTC",
                        yes_price=Decimal("0.70"),
                        no_price=Decimal("0.30"),
                        count=500,
                        created_time=start + timedelta(minutes=20),
                    )
                ],
                None,
            )
        )
        mock_kalshi.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("AAPL"), self._make_position("KXBTC:yes")],
            frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
            start,
            now,
            prediction_broker=mock_kalshi,
        )
        assert result is not None
        symbols = [s.symbol for s in result.position_summaries]
        assert "AAPL" in symbols
        assert "KXBTC:yes" in symbols

    @patch("printer.brokers.CryptoMarketDataClient")
    async def test_crypto_positions(self, mock_crypto_cls: MagicMock) -> None:
        """Crypto positions (symbol with /) use CryptoMarketDataClient."""
        from printer.trading.models import Bar

        settings = make_settings()
        now = datetime.now(UTC)
        start = now - timedelta(hours=1)

        mock_client = AsyncMock()
        mock_crypto_cls.return_value = mock_client
        mock_client.get_bars = AsyncMock(
            return_value=[
                Bar(
                    symbol="BTC/USD",
                    timestamp=start,
                    open=Decimal("65000"),
                    high=Decimal("66000"),
                    low=Decimal("64500"),
                    close=Decimal("65500"),
                    volume=Decimal("100"),
                ),
            ]
        )
        mock_client.get_news = AsyncMock(return_value=[])
        mock_client.close = AsyncMock()

        result = await fetch_sleep_window(
            settings,
            [self._make_position("BTC/USD")],
            frozenset({MarketType.CRYPTO}),
            start,
            now,
        )
        assert result is not None
        assert len(result.position_summaries) == 1
        assert result.position_summaries[0].symbol == "BTC/USD"
        assert result.position_summaries[0].sleep_open == Decimal("65000")
        mock_crypto_cls.assert_called_once_with(settings)


async def _sleep_deps(
    store: TrackingStore, stop_requested: asyncio.Event, settings: Settings | None = None
) -> SleepDeps:
    await store.create_session("s1", "test", "noop", "fake")
    return make_sleep_deps(
        store,
        stop_requested,
        services=make_services(
            store, settings, alert_manager=AlertManager(None), mcp_http_url=_TEST_MCP_URL
        ),
        harnesses=RoleHarnesses(
            watcher=MagicMock(),
            dreamer=MagicMock(),
            screen=MagicMock(),
            light=MagicMock(),
            advisor=MagicMock(),
            optimizer=MagicMock(),
        ),
    )


class TestSleepAgentShutdownSkip:
    """A shutdown in progress should suppress sleep-agent spawning so they don't
    race the closing MCP listener and fail."""

    async def test_shutdown_set_skips_sleep_agents(self, tracking_store: TrackingStore) -> None:
        shutdown = asyncio.Event()
        shutdown.set()
        deps = await _sleep_deps(tracking_store, shutdown)
        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()) as md,
            patch("printer.core.sleep_phase.maybe_light_dream", new=AsyncMock()) as ml,
            patch(
                "printer.core.sleep_phase.sleep_without_watcher",
                new=AsyncMock(return_value=None),
            ) as sw,
        ):
            result = await sleep_between_cycles(
                report=None,
                sleep_seconds=0,
                cycle_id="c1",
                deps=deps,
            )
        assert result == (None, None)
        md.assert_not_awaited()
        ml.assert_not_awaited()
        sw.assert_awaited_once()  # the sleep itself still happens

    async def test_no_shutdown_spawns_sleep_agents(self, tracking_store: TrackingStore) -> None:
        deps = await _sleep_deps(tracking_store, asyncio.Event())  # not set

        async def _sleep(**_kwargs: object) -> None:
            # Yield so the spawned dream tasks get to run before the sleep ends.
            await asyncio.sleep(0.05)

        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()) as md,
            patch("printer.core.sleep_phase.maybe_light_dream", new=AsyncMock()) as ml,
            patch("printer.core.sleep_phase.sleep_without_watcher", new=_sleep),
        ):
            result = await sleep_between_cycles(
                report=None,
                sleep_seconds=0,
                cycle_id="c1",
                deps=deps,
            )
        assert result == (None, None)
        md.assert_awaited_once()
        ml.assert_awaited_once()

    @pytest.mark.parametrize("switch", ["dreamer_enabled", "light_dream_enabled"])
    async def test_a_dream_switched_off_is_not_started(
        self, tracking_store: TrackingStore, switch: str
    ) -> None:
        deps = await _sleep_deps(tracking_store, asyncio.Event(), make_settings(**{switch: False}))

        async def _sleep(**_kwargs: object) -> None:
            await asyncio.sleep(0.05)

        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()) as md,
            patch("printer.core.sleep_phase.maybe_light_dream", new=AsyncMock()) as ml,
            patch("printer.core.sleep_phase.sleep_without_watcher", new=_sleep),
        ):
            await sleep_between_cycles(report=None, sleep_seconds=0, cycle_id="c1", deps=deps)
        assert md.await_count == (switch != "dreamer_enabled")
        assert ml.await_count == (switch != "light_dream_enabled")

    async def test_watcher_gets_the_window_start_as_its_poll_anchor(
        self, tracking_store: TrackingStore
    ) -> None:
        """Every sleep times its first LLM check from when the window opened, so
        a restart mid-sleep resumes the countdown instead of restarting it."""
        deps = await _sleep_deps(tracking_store, asyncio.Event())
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)
        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        report = CycleReport(
            summary="ok",
            watcher=WatcherSpec(symbols=["SPY"], prompt="SPY > 505", baseline="SPY at 502"),
        )
        sleep_mock = AsyncMock(return_value=None)

        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()),
            patch("printer.core.sleep_phase.sleep_with_watcher", new=sleep_mock),
        ):
            await sleep_between_cycles(
                report=report,
                sleep_seconds=0,
                cycle_id=cycle_id,
                deps=deps,
            )
            # The light dream outlives the sleep.
            assert deps.light_dream.task is not None
            await deps.light_dream.task

        assert sleep_mock.await_args is not None
        watcher = sleep_mock.await_args.args[0]
        assert watcher.poll_anchor == cycle.ended_at


class TestLightDreamLifetime:
    """The session holds one light dream at a time; a wake doesn't end it, a
    session stop does."""

    async def test_light_dream_outlives_an_early_wake(self, tracking_store: TrackingStore) -> None:
        """A watcher's wake returns from the sleep; the light dream runs on."""
        deps = await _sleep_deps(tracking_store, asyncio.Event())
        trigger = WatcherTriggerContext(
            watcher_label="SPY gate",
            trigger_reason="SPY crossed 505",
            market_summary="SPY 505.10",
            triggered_at=datetime.now(UTC),
        )
        release, finished = asyncio.Event(), asyncio.Event()

        async def dream(*_args: object, **_kwargs: object) -> None:
            await release.wait()
            finished.set()

        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()),
            patch("printer.core.sleep_phase.maybe_light_dream", new=dream),
            patch(
                "printer.core.sleep_phase.sleep_without_watcher",
                new=AsyncMock(return_value=trigger),
            ),
        ):
            result = await sleep_between_cycles(
                report=None, sleep_seconds=300, cycle_id="c1", deps=deps
            )
            task = deps.light_dream.task
            assert result == (trigger, None)
            assert task is not None and not task.done()

            release.set()
            await task

        assert finished.is_set()

    async def test_a_sleep_while_a_light_dream_runs_starts_none(
        self, tracking_store: TrackingStore
    ) -> None:
        """One run at a time per session, so running memory has one writer."""
        deps = await _sleep_deps(tracking_store, asyncio.Event())
        release = asyncio.Event()

        async def dream(*_args: object, **_kwargs: object) -> None:
            await release.wait()

        async def sleep() -> asyncio.Task[None] | None:
            await sleep_between_cycles(report=None, sleep_seconds=0, cycle_id="c1", deps=deps)
            await asyncio.sleep(0)  # the light dream takes its first step
            return deps.light_dream.task

        ml = AsyncMock(side_effect=dream)
        with (
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()),
            patch("printer.core.sleep_phase.maybe_light_dream", new=ml),
            patch(
                "printer.core.sleep_phase.sleep_without_watcher",
                new=AsyncMock(return_value=None),
            ),
        ):
            first = await sleep()
            assert await sleep() is first
            assert ml.await_count == 1

            release.set()
            assert first is not None
            await first
            later = await sleep()
            assert later is not None and later is not first
            await later

        assert ml.await_count == 2

    @staticmethod
    def _report() -> AgentResult:
        return AgentResult(
            output="done",
            exit_code=0,
            metadata={},
            structured_output=CycleReport(summary="ok", wait_seconds=0.01),
        )

    @staticmethod
    async def _loop(
        store: TrackingStore,
        dream: Callable[..., Awaitable[None]],
        *,
        run: Callable[..., Awaitable[AgentResult]],
    ) -> None:
        """Two cycles of the real loop, with *run* as the main agent and *dream* as
        the light dream."""
        harness = harness_mock()
        harness.run = run
        strategy, settings = make_strategy(), make_settings()
        with (
            patch("printer.core.orchestrator._get_harness", return_value=harness),
            patch("printer.core.sleep_phase.maybe_dream", new=AsyncMock()),
            patch("printer.core.sleep_phase.maybe_light_dream", new=dream),
        ):
            await asyncio.wait_for(
                run_strategy_loop(
                    strategy,
                    make_services(store, settings, mcp_http_url=_TEST_MCP_URL),
                    asyncio.Event(),
                    max_cycles=2,
                    session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                    session_id=await _new_session(store, strategy, settings),
                ),
                timeout=10,
            )

    async def test_teardown_cancels_the_light_dream_before_stopped(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A resume waits for STOPPED, so a run still unwinding past it would be
        a second memory writer beside the resumed session's."""
        order: list[str] = []

        async def dream(*_args: object, **_kwargs: object) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append("light_dream_cancelled")
                raise

        complete_session = tracking_store.complete_session

        async def record_stop(*args: Any, **kwargs: Any) -> None:
            order.append("stopped")
            await complete_session(*args, **kwargs)

        async def run(*_args: object, **_kwargs: object) -> AgentResult:
            return self._report()

        monkeypatch.setattr(tracking_store, "complete_session", record_stop)
        await self._loop(tracking_store, dream, run=run)

        assert order == ["light_dream_cancelled", "stopped"]
        sessions = await tracking_store.list_sessions()
        assert sessions[0].status == SessionStatus.STOPPED

    async def test_light_dream_spans_the_next_cycle(self, tracking_store: TrackingStore) -> None:
        """The next cycle starts while the light dream is still writing, and the
        run finishes alongside it."""
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def dream(*_args: object, **_kwargs: object) -> None:
            started.set()
            await release.wait()
            finished.set()

        async def run(*_args: object, **_kwargs: object) -> AgentResult:
            # Only cycle 2 runs after a sleep started the light dream; it can
            # finish only if still alive, since cycle 2 is what releases it.
            if started.is_set():
                release.set()
                await asyncio.wait_for(finished.wait(), timeout=1)
            return self._report()

        await self._loop(tracking_store, dream, run=run)

        assert finished.is_set()


class TestConsecutiveFailuresSurviveRestart:
    """The auto-stop brake must trip on the one failure mode that restarts us.

    Held only in memory, the streak reset on every boot, so an OOM restart loop
    could never reach ``max_consecutive_failures``: every cycle dies as
    "Interrupted by system restart" and nothing stops the session.
    """

    async def _seed(
        self,
        store: TrackingStore,
        statuses: list[CycleStatus],
        session_id: str,
        error: str = "agent blew up",
    ) -> None:
        await store.create_session(session_id, "test-strategy", "claude_agent_sdk", "opus")
        for status in statuses:
            cid = await store.create_cycle(
                harness="claude_agent_sdk",
                model="opus",
                agent_role=AgentRole.AGENT,
                strategy_name="test-strategy",
                session_id=session_id,
            )
            if status is CycleStatus.COMPLETED:
                report = CycleReport(summary="ok", wait_seconds=0.01)
                await store.complete_cycle(cid, status, structured_output=report.model_dump_json())
            else:
                await store.complete_cycle(cid, status, error=error)
        await store.complete_session(session_id, SessionStatus.STOPPED)

    async def _seeded_streak(
        self,
        store: TrackingStore,
        statuses: list[CycleStatus],
        session_id: str,
        error: str = "agent blew up",
    ) -> int:
        await self._seed(store, statuses, session_id, error)
        session = await store.get_session(session_id)
        assert session is not None

        captured: dict[str, object] = {}

        async def capture_loop(*_args: object, **kwargs: object) -> None:
            captured.update(kwargs)

        with patch("printer.core.orchestrator._strategy_loop", side_effect=capture_loop):
            await resume_strategy_loop(
                make_strategy(),
                make_services(store, make_settings(), mcp_http_url=_TEST_MCP_URL),
                asyncio.Event(),
                session,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )
        return cast(_ResumePoint, captured["resume"]).consecutive_failures

    async def _resume_with(
        self,
        store: TrackingStore,
        session_id: str,
        result: AgentResult,
        *,
        reason: ResumeReason,
        **settings: Any,
    ) -> tuple[int, int]:
        """Resume the seeded session on a harness returning *result* every cycle,
        for up to 5 cycles; ``(cycle rows, auto-stop alerts)``."""
        session = await store.get_session(session_id)
        assert session is not None
        alert_manager = MagicMock(spec=AlertManager)
        mock_harness = harness_mock()
        mock_harness.credentials = None
        mock_harness.run.return_value = result

        with (
            patch("printer.core.orchestrator._get_harness", return_value=mock_harness),
            patch("printer.core.orchestrator.sleep_between_cycles", return_value=(None, None)),
        ):
            await resume_strategy_loop(
                make_strategy(harness="codex", default_interval_seconds=1),
                make_services(
                    store,
                    make_settings(**settings),
                    alert_manager=alert_manager,
                    mcp_http_url=_TEST_MCP_URL,
                ),
                asyncio.Event(),
                session,
                max_cycles=5,
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                resume_reason=reason,
            )

        stops = [
            c
            for c in alert_manager.send_nowait.call_args_list
            if c.args[0] == AlertEvent.SESSION_AUTO_STOPPED
        ]
        return len(await store.list_cycles(session_id=session_id)), len(stops)

    @pytest.mark.parametrize(
        ("reason", "stops"), [(ResumeReason.AUTO_RESUME_BOOT, 1), (ResumeReason.OPERATOR, 0)]
    )
    async def test_a_cap_past_the_window_stops_on_the_first_cap_after_a_restart(
        self, tracking_store: TrackingStore, reason: ResumeReason, stops: int
    ) -> None:
        """The rate-limit streak outlives a deploy: a session capped for longer
        than the window before the restart stops on its first capped cycle. An
        operator resume is a deliberate retry and starts the streak over."""
        await self._seed(tracking_store, [CycleStatus.RATE_LIMITED] * 2, "s-capped", "cap")
        await tracking_store.set_streak_starts(
            "s-capped",
            rate_limited_since=datetime.now(UTC) - timedelta(hours=200),
            failing_since=None,
            failing_reason=None,
        )
        assert await self._resume_with(
            tracking_store, "s-capped", _rate_limited_result(), reason=reason
        ) == (2 + (1 if stops else 5), stops)

    @pytest.mark.parametrize(
        ("reason", "stops"), [(ResumeReason.AUTO_RESUME_BOOT, 1), (ResumeReason.OPERATOR, 0)]
    )
    async def test_failing_clock_survives_a_boot_but_not_an_operator_resume(
        self, tracking_store: TrackingStore, reason: ResumeReason, stops: int
    ) -> None:
        """A provider outage that began more than the window before a restart stops
        on its first failure after the boot. An operator resume starts it over."""
        await self._seed(tracking_store, [CycleStatus.FAILED] * 2, "s-failing", "server_error")
        await tracking_store.set_streak_starts(
            "s-failing",
            rate_limited_since=None,
            failing_since=datetime.now(UTC) - timedelta(hours=30),
            failing_reason=None,
        )
        assert await self._resume_with(
            tracking_store, "s-failing", _transient_result(), reason=reason, max_failing_hours=24
        ) == (2 + (1 if stops else 5), stops)

    async def test_rebuilt_failures_count_toward_the_stop(
        self, tracking_store: TrackingStore
    ) -> None:
        """Rows don't record the error class, so rebuilt failures are counted as
        other failures: 4 rebuilt + the first new failure reach the limit of 5."""
        await self._seed(tracking_store, [CycleStatus.FAILED] * 4, "s-rebuilt", "server_error")
        assert await self._resume_with(
            tracking_store,
            "s-rebuilt",
            _failed_result(),
            reason=ResumeReason.OPERATOR,
            max_consecutive_failures=5,
        ) == (4 + 1, 1)

    async def test_failed_cycles_carry_across_a_restart(
        self, tracking_store: TrackingStore
    ) -> None:
        streak = await self._seeded_streak(tracking_store, [CycleStatus.FAILED] * 4, "s-fail")
        assert streak == 4

    async def test_a_success_resets_the_streak(self, tracking_store: TrackingStore) -> None:
        """Newest-first scan stops at the last good cycle."""
        streak = await self._seeded_streak(
            tracking_store,
            [CycleStatus.FAILED, CycleStatus.COMPLETED, CycleStatus.FAILED, CycleStatus.FAILED],
            "s-mixed",
        )
        assert streak == 2

    async def test_rate_limits_are_not_failures(self, tracking_store: TrackingStore) -> None:
        """A throttle leaves the streak intact rather than inflating it."""
        streak = await self._seeded_streak(
            tracking_store,
            [CycleStatus.FAILED, CycleStatus.RATE_LIMITED, CycleStatus.FAILED],
            "s-throttled",
        )
        assert streak == 2

    async def test_a_hard_process_death_is_not_the_sessions_fault(
        self, tracking_store: TrackingStore
    ) -> None:
        """It stamps only whichever sessions were mid-cycle, so counting it would
        auto-stop a load-order-dependent subset of the fleet and leave the rest
        running into the same wall."""
        streak = await self._seeded_streak(
            tracking_store,
            [CycleStatus.FAILED] * 4,
            "s-interrupted",
            error=INTERRUPTED_CYCLE_ERROR,
        )
        assert streak == 0

    async def test_an_operator_stop_is_not_a_failure(self, tracking_store: TrackingStore) -> None:
        streak = await self._seeded_streak(
            tracking_store, [CycleStatus.FAILED] * 3, "s-cancelled", error=CANCELLED_CYCLE_ERROR
        )
        assert streak == 0

    async def test_clean_history_starts_at_zero(self, tracking_store: TrackingStore) -> None:
        streak = await self._seeded_streak(tracking_store, [CycleStatus.COMPLETED] * 3, "s-clean")
        assert streak == 0


class TestCycleStatus:
    """The status ladder: which of four outcomes a finished run is recorded as.

    Ordering is the point — a run that submitted a report and then died is
    DEGRADED, not FAILED or RATE_LIMITED.
    """

    def test_clean_exit_is_completed(self) -> None:
        status, report = self._cycle(exit_code=0)
        assert status == CycleStatus.COMPLETED and report is None

    @staticmethod
    def _cycle(**kw: Any) -> tuple[CycleStatus, Any]:
        from printer.core.cycle import cycle_status

        return cycle_status(AgentResult(output="", **kw))

    def test_report_after_failure_is_degraded(self) -> None:
        status, report = self._cycle(exit_code=1, structured_output=CycleReport(summary="did work"))
        assert status == CycleStatus.DEGRADED
        assert report is not None and report.summary == "did work"

    def test_report_outranks_rate_limit(self) -> None:
        """A cap that landed after the report is not what the cycle amounted to."""
        status, _ = self._cycle(
            exit_code=1,
            error_type="rate_limit",
            structured_output=CycleReport(summary="did work"),
        )
        assert status == CycleStatus.DEGRADED

    def test_rate_limited_without_report(self) -> None:
        status, report = self._cycle(exit_code=1, error_type="rate_limit")
        assert status == CycleStatus.RATE_LIMITED and report is None

    def test_plain_failure(self) -> None:
        status, report = self._cycle(exit_code=1, error="boom")
        assert status == CycleStatus.FAILED and report is None

    def test_foreign_structured_output_is_not_a_report(self) -> None:
        """A different model in the slot must not read as a CycleReport."""
        from printer.agents.sleep.watcher_spec import WatcherCheckResult

        status, report = self._cycle(
            exit_code=1, structured_output=WatcherCheckResult(triggered=False, reason="n/a")
        )
        assert status == CycleStatus.FAILED and report is None


def _make_outcome_tracker(sent: list[Any] | None = None, **kw: Any) -> Any:
    """A _CycleOutcomeTracker on NOOP alerts, or capturing (args, kwargs) into *sent*,
    over a store that only takes its streak starts."""
    from printer.core.orchestrator import _CycleOutcomeTracker

    mgr: Any = NOOP_ALERTS
    if sent is not None:
        mgr = MagicMock()
        mgr.send_nowait = MagicMock(side_effect=lambda *a, **k: sent.append((a, k)))
    store = MagicMock()
    store.set_streak_starts = AsyncMock()
    return _CycleOutcomeTracker(
        settings=make_settings(**kw),
        store=store,
        strategy_name="strat",
        session_id="sid",
        alert_manager=mgr,
        log=structlog.get_logger(),
    )


# When a carry-over test's attempts started, days after its session did.
_AT = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
_SESSION_START = _AT - timedelta(days=3)


def _failed_result(error: str = "boom") -> AgentResult:
    return AgentResult(output="", exit_code=1, error=error)


def _rate_limited_result(*, tool_uses: int | None = None) -> AgentResult:
    return AgentResult(
        output="", exit_code=1, error="cap", error_type="rate_limit", tool_uses=tool_uses
    )


def _refused_result() -> AgentResult:
    return AgentResult(output="", exit_code=1, error="oauth_org_not_allowed", error_type="auth")


def _transient_result() -> AgentResult:
    return AgentResult(output="", exit_code=1, error="server_error", error_type="transient")


async def _record(
    t: Any,
    result: AgentResult,
    report: CycleReport | None = None,
    *,
    attempts_since_report: int = 1,
) -> StopReason | None:
    """Fold *result* into *t*; a rate limit is what waiting gets past."""
    stop: StopReason | None = await t.record(
        result,
        report,
        is_throttled=result.is_rate_limited,
        attempts_since_report=attempts_since_report,
    )
    return stop


async def _record_all(t: Any, results: list[AgentResult]) -> list[StopReason | None]:
    return [await _record(t, r) for r in results]


def _sent_events(sent: list[Any], event: AlertEvent) -> list[Any]:
    return [c for c in sent if c[0][0] is event]


def _criticals(sent: list[Any]) -> list[Any]:
    return [c for c in sent if c[1]["severity"] == "critical"]


class TestCycleOutcomeTracker:
    """Failure vs rate-limit streaks and the auto-stop policy they drive.

    Previously inline in _strategy_loop and only reachable by driving whole
    cycles; the interleaving rules below are the subtle part.
    """

    async def test_failures_accumulate_to_auto_stop(self) -> None:
        t = _make_outcome_tracker(max_consecutive_failures=3)
        assert await _record(t, _failed_result()) is None
        assert await _record(t, _failed_result()) is None
        assert await _record(t, _failed_result()) is StopReason.AUTO_STOP_FAILURES
        assert t.consecutive_failures == 3

    async def test_report_clears_the_failure_streak(self) -> None:
        t = _make_outcome_tracker(max_consecutive_failures=3)
        await _record(t, _failed_result())
        await _record(t, _failed_result())
        await _record(t, _failed_result(), CycleReport(summary="delivered"))
        assert t.consecutive_failures == 0
        # Streak restarted, so the next failure is nowhere near the limit.
        assert await _record(t, _failed_result()) is None

    async def test_a_refused_sign_in_is_a_failure(self) -> None:
        """No backoff lifts a revoked token, so the failure streak (alert at 3, sooner
        auto-stop) is the honest path."""
        t = _make_outcome_tracker(max_consecutive_failures=3)
        assert await _record(t, _refused_result()) is None
        assert await _record(t, _refused_result()) is None
        assert await _record(t, _refused_result()) is StopReason.AUTO_STOP_FAILURES
        assert t.consecutive_rate_limits == 0

    async def test_rate_limit_does_not_reset_the_failure_streak(self) -> None:
        """An interleaved throttle must not rescue a genuinely-failing session."""
        t = _make_outcome_tracker(max_consecutive_failures=3)
        await _record(t, _failed_result())
        await _record(t, _failed_result())
        await _record(t, _rate_limited_result())
        assert t.consecutive_failures == 2
        assert await _record(t, _failed_result()) is StopReason.AUTO_STOP_FAILURES

    async def test_failure_breaks_the_throttle_streak(self) -> None:
        t = _make_outcome_tracker()
        await _record(t, _rate_limited_result())
        await _record(t, _rate_limited_result())
        await _record(t, _failed_result())
        assert t.consecutive_rate_limits == 0
        assert t.rate_limited_since is None

    async def test_platform_kill_keeps_the_stop_clock(self) -> None:
        t = _make_outcome_tracker()
        await _record(t, _rate_limited_result())
        since = t.rate_limited_since
        await _record(t, _failed_result(INTERRUPTED_CYCLE_ERROR))
        assert (t.consecutive_rate_limits, t.rate_limited_since) == (1, since)

    async def test_rate_limits_stop_only_past_the_window(self) -> None:
        """A cap that lifts within a week never stops the session; one that
        outlasts the window does."""
        t = _make_outcome_tracker(max_rate_limited_hours=192)
        assert await _record(t, _rate_limited_result()) is None
        assert t.rate_limited_since is not None
        t.rate_limited_since = datetime.now(UTC) - timedelta(hours=191)
        assert await _record(t, _rate_limited_result()) is None
        t.rate_limited_since = datetime.now(UTC) - timedelta(hours=193)
        assert await _record(t, _rate_limited_result()) is StopReason.AUTO_STOP_RATE_LIMITS

    async def test_report_restarts_the_stop_clock_even_with_a_cap(self) -> None:
        """A report is progress; the cap after it still advances the backoff."""
        t = _make_outcome_tracker(max_rate_limited_hours=192)
        await _record(t, _rate_limited_result())
        t.rate_limited_since = datetime.now(UTC) - timedelta(hours=193)
        assert await _record(t, _rate_limited_result(), CycleReport(summary="delivered")) is None
        assert t.rate_limited_since is not None
        assert datetime.now(UTC) - t.rate_limited_since < timedelta(minutes=1)
        assert t.consecutive_rate_limits == 2

    async def test_zero_hours_disables_the_rate_limit_stop(self) -> None:
        t = _make_outcome_tracker(max_rate_limited_hours=0)
        t.rate_limited_since = datetime.now(UTC) - timedelta(days=1000)
        assert await _record(t, _rate_limited_result()) is None

    async def test_zero_limit_disables_auto_stop(self) -> None:
        t = _make_outcome_tracker(max_consecutive_failures=0)
        for _ in range(20):
            assert await _record(t, _failed_result()) is None

    async def test_platform_kills_do_not_advance_the_failure_streak(self) -> None:
        """A deploy teardown or operator stop mid-streak must not push a
        session toward auto-stop."""
        t = _make_outcome_tracker(max_consecutive_failures=3)
        await _record(t, _failed_result())
        await _record(t, _failed_result())
        assert await _record(t, _failed_result(INTERRUPTED_CYCLE_ERROR)) is None
        assert await _record(t, _failed_result(CANCELLED_CYCLE_ERROR)) is None
        assert t.consecutive_failures == 2

    async def test_streak_starts_are_persisted_only_when_they_move(self) -> None:
        t = _make_outcome_tracker()
        await _record(t, _failed_result())
        await _record(t, _failed_result())
        await _record(t, _rate_limited_result())
        await _record(t, _failed_result(), CycleReport(summary="ok"))
        writes = [c.kwargs for c in t.store.set_streak_starts.await_args_list]
        assert [(w["rate_limited_since"] is None, w["failing_since"] is None) for w in writes] == [
            (True, False),
            (False, False),
            (True, True),
        ]

    async def test_the_latest_failure_is_kept_as_one_bounded_line(self) -> None:
        """The reason is the latest failure's own text, the one its log line and alerts
        carry, folded onto one line and bounded; a report clears it with the streak."""
        t = _make_outcome_tracker()
        await _record(t, _failed_result("cycle setup failed:\n" + "x " * 200))
        reason = t.store.set_streak_starts.await_args.kwargs["failing_reason"]
        assert reason.startswith("cycle setup failed: x x")
        assert "\n" not in reason and len(reason) <= 200 and reason.endswith("…")
        await _record(t, _failed_result("Agent run aborted: expected <int> here"))
        assert t.failing_reason == "Agent run aborted: expected <int> here"
        await _record(t, _failed_result(), CycleReport(summary="ok"))
        assert t.store.set_streak_starts.await_args.kwargs["failing_reason"] is None

    async def test_a_broker_error_page_reads_as_its_text(self) -> None:
        """Alpaca refusing keys answers with nginx's HTML page: the reason keeps its
        words, not its markup."""
        t = _make_outcome_tracker()
        page = (
            "<html>\r\n<head><title>401 Authorization Required</title></head>\r\n<body>\r\n"
            "<center><h1>401 Authorization Required</h1></center>\r\n"
            "<hr><center>nginx</center>\r\n</body>\r\n</html>\r\n"
        )
        await _record(t, _failed_result(f"cycle setup failed: Alpaca API error 401: {page}"))
        assert t.failing_reason == (
            "cycle setup failed: Alpaca API error 401: 401 Authorization Required "
            "401 Authorization Required nginx"
        )

    async def test_provider_errors_do_not_count_toward_the_failure_stop(self) -> None:
        """An outage lifts when the provider recovers; stopping on its count would
        leave the session stopped long after it did."""
        t = _make_outcome_tracker(max_consecutive_failures=3)
        assert not any(await _record_all(t, [_transient_result()] * 20))
        assert t.consecutive_failures == 20
        assert t.nontransient_failures == 0

    async def test_failures_count_through_interleaved_provider_errors(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=3)
        f, p = _failed_result(), _transient_result()
        stops = await _record_all(t, [f, p, f, p, f])
        assert stops == [None, None, None, None, StopReason.AUTO_STOP_FAILURES]
        [critical] = [
            c
            for c in _sent_events(sent, AlertEvent.CONSECUTIVE_FAILURES)
            if c[0][1] == "Session Still Failing"
        ]
        assert "stops after 1 more other failure" in critical[0][2]
        [stop] = _sent_events(sent, AlertEvent.SESSION_AUTO_STOPPED)
        assert "3 consecutive failures (limit: 3), plus 2 provider errors" in stop[0][2]

    async def test_one_provider_error_pluralises(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=2)
        await _record_all(t, [_failed_result(), _transient_result(), _failed_result()])
        [stop] = _sent_events(sent, AlertEvent.SESSION_AUTO_STOPPED)
        assert "2 consecutive failures (limit: 2), plus 1 provider error\n" in stop[0][2]

    async def test_provider_streak_stops_past_the_failing_window(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_failing_hours=24)
        await _record(t, _transient_result())
        t.failing_since = datetime.now(UTC) - timedelta(hours=23)
        assert await _record(t, _transient_result()) is None
        t.failing_since = datetime.now(UTC) - timedelta(hours=25)
        stop_reason = await _record(t, _transient_result(), attempts_since_report=4)
        assert stop_reason is StopReason.AUTO_STOP_FAILURES
        [stop] = _sent_events(sent, AlertEvent.SESSION_AUTO_STOPPED)
        assert (
            "Failing without a report for 1d 1h (limit: 24h): 4 attempts since the last "
            "report, 3 of the latest 3 failures on provider errors"
        ) in stop[0][2]

    async def test_mixed_streak_is_bounded_by_time_too(self) -> None:
        """Other failures short of the count still stop once the clock runs out."""
        t = _make_outcome_tracker(max_consecutive_failures=10, max_failing_hours=24)
        await _record_all(t, [_failed_result(), _transient_result()])
        t.failing_since = datetime.now(UTC) - timedelta(hours=25)
        assert await _record(t, _failed_result()) is StopReason.AUTO_STOP_FAILURES
        assert t.nontransient_failures == 2

    async def test_report_clears_the_failing_clock_and_counts(self) -> None:
        t = _make_outcome_tracker()
        await _record_all(t, [_failed_result(), _transient_result()])
        assert t.failing_since is not None
        await _record(t, _failed_result(), CycleReport(summary="delivered"))
        assert (t.consecutive_failures, t.nontransient_failures, t.failing_since) == (0, 0, None)

    async def test_platform_kill_keeps_the_failing_clock(self) -> None:
        t = _make_outcome_tracker()
        await _record(t, _transient_result())
        since = t.failing_since
        await _record(t, _failed_result(INTERRUPTED_CYCLE_ERROR))
        assert (t.consecutive_failures, t.failing_since) == (1, since)

    async def test_rate_limit_keeps_the_failing_clock(self) -> None:
        """A provider-side cap label mid-outage must not restart the outage clock."""
        t = _make_outcome_tracker()
        await _record(t, _transient_result())
        since = t.failing_since
        await _record(t, _rate_limited_result())
        assert (t.consecutive_failures, t.failing_since) == (1, since)

    async def test_failure_after_a_cleared_clock_starts_a_fresh_one(self) -> None:
        t = _make_outcome_tracker()
        await _record(t, _transient_result())
        t.failing_since = datetime.now(UTC) - timedelta(hours=5)
        await _record(t, _failed_result(), CycleReport(summary="delivered"))
        await _record(t, _transient_result())
        assert t.failing_since is not None
        assert datetime.now(UTC) - t.failing_since < timedelta(minutes=1)

    async def test_zero_hours_disables_the_failing_stop(self) -> None:
        t = _make_outcome_tracker(max_failing_hours=0)
        await _record(t, _transient_result())
        t.failing_since = datetime.now(UTC) - timedelta(days=1000)
        assert await _record(t, _transient_result()) is None


class TestCarryover:
    """What the next cycle arrives with, across attempts and sleeps."""

    @staticmethod
    def _carryover() -> Any:
        from printer.core.orchestrator import _Carryover

        return _Carryover(session_started_at=_SESSION_START)

    def test_attempts_since_report_tracks_the_gap(self) -> None:
        """Every attempt without a report counts, platform kills included, so the
        next prompt flags the gap honestly."""
        c = self._carryover()
        assert c.after_attempt(_failed_result("first"), None, started_at=_AT) == 1
        killed = _failed_result(INTERRUPTED_CYCLE_ERROR)
        assert c.after_attempt(killed, None, started_at=_AT) == 2
        assert not c.last_attempt_reported
        report = CycleReport(summary="ok")
        assert c.after_attempt(_failed_result(), report, started_at=_AT) == 0
        assert c.last_attempt_reported

    def test_failed_attempt_keeps_the_last_report(self) -> None:
        c = self._carryover()
        c.after_attempt(_failed_result(), CycleReport(summary="plan"), started_at=_AT)
        c.after_attempt(_failed_result(), None, started_at=_AT)
        assert c.arrival(3).previous_report == CycleReport(summary="plan")

    def test_pause_is_announced_to_the_first_cycle_only(self) -> None:
        c = self._carryover()
        c.pause_seconds = 3600
        assert c.arrival(1).resume_pause_seconds == 3600
        c.after_attempt(_failed_result(), None, started_at=_AT)
        assert c.arrival(2).resume_pause_seconds is None

    def test_tool_less_rejection_is_not_acted(self) -> None:
        c = self._carryover()
        c.after_attempt(_rate_limited_result(tool_uses=0), None, started_at=_AT)
        c.after_attempt(
            _rate_limited_result(tool_uses=0), None, started_at=_AT + timedelta(minutes=5)
        )
        assert c.unfinished == UnfinishedAttempts(
            acted=0, own_cause=None, latest_acted_at=None, due_at=_AT
        )

    def test_unknown_tool_use_counts_as_acted(self) -> None:
        c = self._carryover()
        c.after_attempt(_rate_limited_result(tool_uses=0), None, started_at=_AT)
        later = _AT + timedelta(minutes=5)
        c.after_attempt(_failed_result(), None, started_at=later)  # tool_uses None: can't tell
        assert c.unfinished == UnfinishedAttempts(
            acted=1, own_cause=None, latest_acted_at=later, due_at=_AT
        )

    def test_zero_tool_timeout_counts_as_acted(self) -> None:
        c = self._carryover()
        timed_out = AgentResult(
            output="", exit_code=1, error="timed out", error_type="timeout", tool_uses=0
        )
        c.after_attempt(timed_out, None, started_at=_AT)
        unfinished = c.unfinished
        assert unfinished is not None
        assert (unfinished.acted, unfinished.own_cause) == (1, "timeout")

    def test_report_clears_unfinished(self) -> None:
        c = self._carryover()
        c.after_attempt(_failed_result(), None, started_at=_AT)
        c.after_attempt(_failed_result(), CycleReport(summary="ok"), started_at=_AT)
        assert c.unfinished is None

    def test_failed_attempt_keeps_the_wake_it_never_consumed(self) -> None:
        """A newer trigger supersedes it; a quiet sleep leaves it standing."""
        first = WatcherTriggerContext(
            watcher_label="w", trigger_reason="first", market_summary="m", triggered_at=_AT
        )
        newer = first.model_copy(update={"trigger_reason": "newer"})
        c = self._carryover()
        c.after_attempt(_failed_result(), CycleReport(summary="ok"), started_at=_AT)
        c.after_sleep(first, None)
        c.after_attempt(_failed_result(), None, started_at=_AT)
        c.after_sleep(None, None)
        assert c.arrival(3).trigger_context is first
        c.after_attempt(_failed_result(), None, started_at=_AT)
        c.after_sleep(newer, None)
        assert c.arrival(4).trigger_context is newer
        c.after_attempt(_failed_result(), CycleReport(summary="ok"), started_at=_AT)
        c.after_sleep(None, None)
        assert c.arrival(5).trigger_context is None


class TestCycleOutcomeTrackerAlerts:
    """The alert side of the policy: which alert fires, when, and at what severity.

    The counters were covered; these were not — a `>=` typo on the rate-limit
    streak constant would turn a one-shot heads-up into an alert every cycle and
    pass the rest of the suite.
    """

    async def test_rate_limit_heads_up_fires_once_at_the_streak_mark(self) -> None:
        from printer.core.orchestrator import _RATE_LIMIT_ALERT_STREAK

        sent: list[Any] = []
        t = _make_outcome_tracker(sent)
        for _ in range(_RATE_LIMIT_ALERT_STREAK + 3):
            await _record(t, _rate_limited_result())
        rate_alerts = [c for c in sent if c[0][0] is AlertEvent.SESSION_RATE_LIMITED]
        assert len(rate_alerts) == 1, "fires on == the streak mark, not >= it"
        assert rate_alerts[0][1]["severity"] == "warning"

    async def test_rate_limit_auto_stop_names_how_long_it_lasted(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_rate_limited_hours=192)
        t.rate_limited_since = datetime.now(UTC) - timedelta(hours=200)
        assert await _record(t, _rate_limited_result()) is StopReason.AUTO_STOP_RATE_LIMITS
        [stop] = [c for c in sent if c[0][0] is AlertEvent.SESSION_AUTO_STOPPED]
        assert stop[1]["severity"] == "critical"
        assert "Rate-limited without a report for 1w 1d" in stop[0][2]
        assert "(limit: 192h)" in stop[0][2]

    async def test_auto_stop_alert_is_critical_and_names_the_limit(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=2)
        await _record(t, _failed_result())
        assert await _record(t, _failed_result()) is StopReason.AUTO_STOP_FAILURES
        stops = [c for c in sent if c[0][0] is AlertEvent.SESSION_AUTO_STOPPED]
        assert len(stops) == 1
        assert stops[0][1]["severity"] == "critical"
        body = stops[0][0][2]
        assert "Strategy: strat" in body
        assert "2 consecutive failures (limit: 2)" in body

    async def test_every_streak_warns_once_at_three(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=10)
        await _record_all(t, [_failed_result()] * 9)
        [warn] = _sent_events(sent, AlertEvent.CONSECUTIVE_FAILURES)
        assert warn[1]["severity"] == "warning"
        assert "3 cycles failed in a row — retrying with backoff\nLatest: boom" in warn[0][2]

    async def test_provider_streak_warning_names_the_bound(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_failing_hours=24)
        await _record_all(t, [_transient_result()] * 3)
        [warn] = _sent_events(sent, AlertEvent.CONSECUTIVE_FAILURES)
        assert (
            "3 cycles failed in a row on provider errors — retrying with backoff; "
            "stops after 24h without a report\n"
        ) in warn[0][2]

    async def test_warning_at_three_drops_the_bound_when_disabled(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_failing_hours=0)
        await _record_all(t, [_transient_result()] * 3)
        [warn] = _sent_events(sent, AlertEvent.CONSECUTIVE_FAILURES)
        assert "on provider errors — retrying with backoff\n" in warn[0][2]
        assert "stops after" not in warn[0][2]

    async def test_provider_streak_alerts_at_the_count_and_keeps_going(self) -> None:
        """The operator hears about it when today's stop would have fired — and
        the session is still retrying."""
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=10, max_failing_hours=24)
        for i in range(12):
            assert await _record(t, _transient_result()) is None
            criticals = _criticals(sent)
            assert len(criticals) == (1 if i >= 9 else 0)
        [critical] = criticals
        assert critical[0][0] is AlertEvent.CONSECUTIVE_FAILURES
        assert critical[0][1] == "Session Still Failing"
        assert (
            "10 cycles failed in a row (10 provider errors, which don't count toward the "
            "stop) — still retrying with backoff; stops after 10 more other failures or "
            "24h without a report\nLatest: server_error"
        ) in critical[0][2]
        assert _sent_events(sent, AlertEvent.SESSION_AUTO_STOPPED) == []

    async def test_no_still_failing_alert_when_the_count_stop_fires(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=10)
        assert (await _record_all(t, [_failed_result()] * 10))[-1] is StopReason.AUTO_STOP_FAILURES
        criticals = _criticals(sent)
        assert [c[0][0] for c in criticals] == [AlertEvent.SESSION_AUTO_STOPPED]

    async def test_mixed_streak_alert_names_the_remaining_count_bound(self) -> None:
        """One provider error among ten failures: the alert says the stop is one
        failure away, not that the session keeps going indefinitely."""
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=10, max_failing_hours=24)
        f = _failed_result()
        results = await _record_all(t, [f] * 3 + [_transient_result()] + [f] * 6)
        assert not any(results)
        [critical] = _criticals(sent)
        assert "(1 provider error, which doesn't count toward the stop)" in critical[0][2]
        assert "stops after 1 more other failure or 24h without a report" in critical[0][2]
        assert await _record(t, f) is StopReason.AUTO_STOP_FAILURES
        [stop] = _sent_events(sent, AlertEvent.SESSION_AUTO_STOPPED)
        assert "10 consecutive failures (limit: 10), plus 1 provider error" in stop[0][2]

    async def test_a_failure_that_reaches_the_count_past_the_window_only_stops(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent, max_consecutive_failures=10, max_failing_hours=24)
        await _record_all(t, [_transient_result()] * 9)
        t.failing_since = datetime.now(UTC) - timedelta(hours=25)
        assert await _record(t, _transient_result()) is StopReason.AUTO_STOP_FAILURES
        criticals = _criticals(sent)
        assert [c[0][1] for c in criticals] == ["Session Auto-Stopped"]

    async def test_no_alerts_on_a_healthy_cycle(self) -> None:
        sent: list[Any] = []
        t = _make_outcome_tracker(sent)
        await _record(t, AgentResult(output="", exit_code=0), CycleReport(summary="ok"))
        assert sent == []


class TestLiveStateOpenOrders:
    async def test_open_orders_sourced_from_book_include_held_exclude_terminal(
        self, tracking_store: TrackingStore
    ) -> None:
        """The prompt's Open Orders block reads the virtual book, not the broker:
        an armed bracket stop at Alpaca status "held" must appear, and terminal
        orders must not — the broker's status="open" filter drops held legs,
        which is exactly why the source of truth moved to the book."""
        settings = make_settings()
        strategy = make_strategy()  # stocks
        sid = await tracking_store.create_session("stk-sess", "test", "noop", "noop")

        async def _record(
            oid: str, status: str, side: str = "buy", order_type: str = "limit", **kw: Any
        ) -> None:
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"c-{oid}",
                session_id=sid,
                strategy_name="test",
                symbol="AAPL",
                side=side,
                qty=Decimal("10"),
                order_type=order_type,
                status=status,
                **kw,
            )

        await _record("parent-1", "filled")
        await _record(
            "stop-1",
            "held",
            side="sell",
            order_type="stop",
            parent_order_id="parent-1",
            stop_price=Decimal("180.5"),
        )
        await _record("limit-1", "new", limit_price=Decimal("150"))

        live = await _fetch_live_state(
            settings,
            tracking_store,
            sid,
            strategy,
            effective_risk=effective_risk_limits(settings, strategy),
            session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            # Overview/enrichment are best-effort; empty market data keeps them offline.
            market_data={
                MarketType.STOCKS: AsyncMock(
                    **{
                        "get_snapshots.return_value": [],
                        "get_market_movers.return_value": {},
                        "get_most_actives.return_value": [],
                    }
                )
            },
        )

        ids = {o.order_id for o in (live.open_orders or [])}
        assert "stop-1" in ids, "armed held stop must render from the book"
        assert "limit-1" in ids
        assert "parent-1" not in ids, "terminal orders must stay out of Open Orders"


class TestLiveStateSleepWindow:
    async def test_failed_fetch_marks_the_section_unavailable(
        self, tracking_store: TrackingStore
    ) -> None:
        """A sleep-window fetch that raises is recorded like any best-effort section,
        so the prompt can tell the agent it failed instead of dropping it."""
        settings = make_settings()
        strategy = make_strategy()
        sid = await tracking_store.create_session("stk-sess", "test", "noop", "noop")
        cid = await tracking_store.create_cycle(
            harness="noop", model="noop", agent_role=AgentRole.AGENT, session_id=sid
        )
        await tracking_store.complete_cycle(
            cid, CycleStatus.COMPLETED, structured_output=json.dumps({"summary": "ok"})
        )

        window = AsyncMock(side_effect=RuntimeError("bars down"))
        with patch("printer.core.cycle_inputs.fetch_sleep_window", window):
            live = await _fetch_live_state(
                settings,
                tracking_store,
                sid,
                strategy,
                effective_risk=effective_risk_limits(settings, strategy),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
                market_data={
                    MarketType.STOCKS: AsyncMock(
                        **{
                            "get_snapshots.return_value": [],
                            "get_market_movers.return_value": {},
                            "get_most_actives.return_value": [],
                        }
                    )
                },
            )

        window.assert_awaited_once()
        assert live.sleep_context is None
        assert PromptSection.SLEEP_WINDOW in live.unavailable_sections


class TestLiveStateUniverse:
    async def _live_state(self, tracking_store: TrackingStore, fetch: AsyncMock) -> LiveCycleState:
        settings = make_settings()
        strategy = make_strategy()
        sid = await tracking_store.create_session("stk-sess", "test", "noop", "noop")
        with patch("printer.core.cycle_inputs.fetch_universe_enrichment", fetch):
            return await _fetch_live_state(
                settings,
                tracking_store,
                sid,
                strategy,
                effective_risk=effective_risk_limits(settings, strategy),
                session_brokers=mock_session_brokers(alpaca=mock_alpaca_client()),
            )

    async def test_fetched_universe_rides_the_live_state(
        self, tracking_store: TrackingStore
    ) -> None:
        universe = UniverseEnrichment(snapshots=[], news=[])
        live = await self._live_state(tracking_store, AsyncMock(return_value=universe))
        assert live.universe_enrichment is universe
        assert PromptSection.UNIVERSE not in live.unavailable_sections

    async def test_failed_fetch_marks_the_section_unavailable(
        self, tracking_store: TrackingStore
    ) -> None:
        live = await self._live_state(
            tracking_store, AsyncMock(side_effect=RuntimeError("snapshots down"))
        )
        assert live.universe_enrichment is None
        assert PromptSection.UNIVERSE in live.unavailable_sections
