"""Tests for market-aware prompt building."""

import re
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from printer.agents.sleep.numeric_triggers import PriceTrigger
from printer.agents.sleep.trigger_eval import describe_as_evaluated
from printer.agents.sleep.watcher_spec import (
    AdvisorConsult,
    VetoedFire,
    WatcherSleepSummary,
    WatcherTriggerContext,
    WatchScriptSummary,
)
from printer.config import RiskLimits
from printer.harnesses.base import OWN_ERROR_TYPES
from printer.harnesses.models import CycleReport
from printer.prompts.builder import (
    _OWN_CAUSES,
    BookRisk,
    LiveCycleState,
    MarketOverview,
    MemoryContext,
    PositionSleepSummary,
    PromptSection,
    SleepWindowContext,
    UnfinishedAttempts,
    UniverseEnrichment,
    UpcomingCatalysts,
    _format_account_and_risk,
    _format_catalysts,
    _format_holdings_tech,
    _format_market_clock,
    _format_market_overview,
    _format_option_greeks,
    _format_positions,
    _format_sleep_window,
    _format_watcher_summary,
    _position_unit,
    format_universe_enrichment,
)
from printer.prompts.macro_backdrop import format_macro_snapshot
from printer.prompts.system_rules import SystemRulesParams, build_system_rules
from printer.support.types import MarketType, OptionType
from printer.support.utils import symbol_list_key
from printer.tracking.models import FillEvent, OrderLog
from printer.trading.fundamentals import EarningsEvent, EconomicEvent
from printer.trading.macro import (
    DailyIndicator,
    FedFundsLevel,
    MacroSnapshot,
    MonthlyIndicator,
    WeeklyIndicator,
    YoyIndicator,
)
from printer.trading.market_structure import SymbolTechSnapshot
from printer.trading.models import (
    ActiveStock,
    MarketClock,
    MarketMover,
    MarketSession,
    MarketSnapshot,
    OptionSnapshot,
    OrderSide,
    Position,
    StrategyAccount,
)
from printer.trading.sessions import et_midnight
from printer.trading.technicals import BollingerBands, TechnicalSnapshot
from tests.helpers import (
    NOTES_BUDGET,
    cycle_prompt,
    make_arrival,
    make_bar,
    make_news_article,
    make_snapshot,
    prompt_clock,
)


class TestBuildSystemRules:
    def test_alpaca_default_has_market_rules(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "accepted anytime" in rules
        assert "prediction market rules" not in rules.lower()

    def test_kalshi_has_prediction_rules(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Trade elections",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.PREDICTION}),
            )
        )
        assert "prediction market" in rules.lower()
        assert "dollars" in rules
        assert "maker" in rules.lower() and "taker" in rules.lower()
        assert "market is closed" not in rules

    def test_default_market_is_stocks(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "queues for the next open" in rules

    def test_crypto_has_24_7_rules(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Trade BTC",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.CRYPTO}),
            )
        )
        assert "24/7" in rules
        assert "market is closed" not in rules
        assert "GTC" in rules

    def test_run_limits_state_the_resolved_ceilings(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                working_minutes=38,
                call_budget=400,
            )
        )
        # Each number names what actually happens at it: the minutes are the
        # wrap-up point (the hard kill is later), and the calls are where
        # gathering stops — writes and own-state reads pass and keep counting.
        assert "wrap up at 38 minutes" in rules
        assert "Gathering tools stop after 400 tool calls" in rules
        # Names the capability that dies, not the one that survives: past
        # exhaustion the agent can still place an order but can't re-check the
        # price, which is the shape of the trade that motivated this work.
        assert "market-data and research reads refuse" in rules

    def test_budget_pool_names_scripts_only_where_scripts_run(self) -> None:
        # Workspace scripts call tools under the agent's bearer, so their calls
        # draw on the same pool — said only where the agent can run scripts.
        unrestricted = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                unrestricted=True,
                workspace_path="/w",
                call_budget=400,
            )
        )
        restricted = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                call_budget=400,
            )
        )
        assert "shared with your scripts and any subagents you run" in unrestricted
        assert "shared with any subagents you run" in restricted
        assert "your scripts" not in restricted

    def test_run_limits_absent_when_nothing_binds(self) -> None:
        # Scripted strategies and budget-disabled runs must not be told a
        # ceiling they aren't held to.
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "Run limits" not in rules

    def test_run_limits_state_only_the_budget_that_applies(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                working_minutes=38,
            )
        )
        assert "**Run limits.** You'll be asked to wrap up at 38 minutes." in rules
        assert "Gathering tools stop" not in rules

    def test_risk_limits_in_all_markets(self) -> None:
        limits = RiskLimits(blocked_symbols=["GME"])
        for market in [MarketType.STOCKS, MarketType.PREDICTION, MarketType.CRYPTO]:
            rules = build_system_rules(
                SystemRulesParams(
                    notes_budget=NOTES_BUDGET,
                    strategy_text="Trade",
                    risk_limits=limits,
                    markets=frozenset({market}),
                )
            )
            assert "GME" in rules

    def test_strategy_text_in_all_markets(self) -> None:
        for market in [MarketType.STOCKS, MarketType.PREDICTION, MarketType.CRYPTO]:
            rules = build_system_rules(
                SystemRulesParams(
                    notes_budget=NOTES_BUDGET,
                    strategy_text="My custom strategy text",
                    risk_limits=RiskLimits(),
                    markets=frozenset({market}),
                )
            )
            assert "My custom strategy text" in rules

    def test_injected_data_snapshot_principle_present(self) -> None:
        # The hint-framing that injected market/macro/tech data is a snapshot.
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Trade", risk_limits=RiskLimits()
            )
        )
        assert "point-in-time snapshot" in rules
        assert "not a live feed" in rules

    def test_a_run_without_web_search_is_not_told_it_has_it(self) -> None:
        """A custom_openai strategy on another endpoint, rendered as a cycle renders it:
        only the web-search clause goes."""
        from printer.config import CustomOpenAISettings, OpenAIAuthMode
        from printer.core.strategy import load_strategy
        from tests.golden_suite import full_surface_settings, system_prompts

        settings = full_surface_settings()
        strategy = load_strategy("dry-run-custom-openai", trading_mode=settings.trading_mode)
        local = CustomOpenAISettings(
            auth_mode=OpenAIAuthMode.API_KEY,
            api_key="placeholder",
            base_url="http://127.0.0.1:1/v1",
        )
        [with_search] = system_prompts([strategy], settings).values()
        [without] = system_prompts(
            [strategy], settings.model_copy(update={"custom_openai": local})
        ).values()
        assert " and web search for external research." in with_search
        assert without == with_search.replace(" and web search for external research.", ".")

    def test_an_observe_only_run_is_not_asked_to_save_notes(self) -> None:
        """A test strategy's agent has only the note reads, rendered as a cycle renders
        it: the rules name no note tool it lacks and ask for no note write."""
        from printer.core.strategy import load_strategy
        from tests.golden_suite import full_surface_settings, system_prompts

        settings = full_surface_settings()
        strategy = load_strategy("dry-run-claude", trading_mode=settings.trading_mode)
        assert strategy.test
        [observe_only] = system_prompts([strategy], settings).values()
        [trading] = system_prompts([strategy.model_copy(update={"test": False})], settings).values()

        assert "- **Notes** (get_notes / get_note) — read-only in this run" in observe_only
        assert "\n- Close the cycle with your structured output." in observe_only
        for note_write in (
            "save_note",
            "delete_note",
            "Fold what changed into your notes",
            "pointer in notes",
            "fix or delete it",
            "fold what matters into your notes",
        ):
            assert note_write in trading
            assert note_write not in observe_only


class TestBuildCyclePrompt:
    @staticmethod
    def _make_account() -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def _make_clock(self, session: MarketSession | None = None) -> MarketClock:
        now = datetime.now(UTC)
        return MarketClock(
            timestamp=now, is_open=True, next_open=now, next_close=now, session=session
        )

    def test_no_failure_no_note(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account()),
            arrival=make_arrival(previous_report=CycleReport(summary="ok")),
        )
        assert "Previous Cycle Attempt" not in ctx

    def test_report_age_measured_from_report_timestamp(self) -> None:
        """The age label is the report's own age — failed attempts in between
        must not make a 12h-old report look an hour fresh."""
        now = datetime.now(UTC)
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                previous_report_at=now - timedelta(hours=12, minutes=9),
            ),
            arrival=make_arrival(
                previous_report=CycleReport(summary="bought AAPL"),
                unfinished=UnfinishedAttempts(
                    acted=0, own_cause=None, latest_acted_at=None, due_at=now - timedelta(hours=11)
                ),
            ),
        )
        assert "## Previous Cycle Output (12h 9m ago)" in ctx

    def test_report_age_omitted_without_timestamp(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account()),
            arrival=make_arrival(previous_report=CycleReport(summary="bought AAPL")),
        )
        assert "## Previous Cycle Output\n" in ctx

    def test_hook_output_renders_section(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account()),
            hook_output="SPY screen: 3 names flagged",
        )
        assert "## Cycle-Start Hook (your on_cycle_start.py)\nSPY screen: 3 names flagged" in ctx

    def test_no_hook_output_no_section(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account()))
        assert "Cycle-Start Hook" not in ctx

    def test_unavailable_sections_render_marker(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                unavailable_sections=frozenset(
                    {PromptSection.MARKET_OVERVIEW, PromptSection.CATALYSTS}
                ),
            )
        )
        assert ctx.count("(unavailable this cycle — fetch with tools if needed)") == 2
        assert "Broad Market" in ctx
        assert "Some Upcoming Catalysts" in ctx

    def test_failed_sleep_window_renders_marker(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                unavailable_sections=frozenset({PromptSection.SLEEP_WINDOW}),
            )
        )
        assert (
            "## While You Were Away\n(unavailable this cycle — fetch with tools if needed)" in ctx
        )

    def test_absent_sections_stay_silent_without_failure(self) -> None:
        # Legitimately-empty sections (unconfigured/no events) render nothing.
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account()))
        assert "unavailable this cycle" not in ctx
        assert "Broad Market" not in ctx

    def test_symbol_tech_and_greeks_markers_render(self) -> None:
        # These two render via dedicated paths, not the generic _add fallback.
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                unavailable_sections=frozenset(
                    {PromptSection.SYMBOL_TECH, PromptSection.OPTION_GREEKS}
                ),
            )
        )
        assert "Held Underlyings" in ctx
        assert "Option Greeks/IV: (unavailable this cycle — fetch with tools if needed)" in ctx
        assert ctx.count("(unavailable this cycle — fetch with tools if needed)") == 2

    def test_with_market_clock(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=self._make_clock(), account=self._make_account())
        )
        assert "Market Clock" in ctx

    def test_without_market_clock(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(market_clock=None, account=self._make_account()))
        assert "Market Clock" not in ctx

    def test_clock_closed_next_day_shows_date(self) -> None:
        # Juneteenth: closed Friday, next open is Monday — the date must be
        # surfaced so the multi-day gap isn't masked by a bare time-of-day.
        clock = MarketClock(
            timestamp=datetime(2026, 6, 19, 12, 0, tzinfo=UTC),
            is_open=False,
            next_open=datetime(2026, 6, 22, 13, 30, tzinfo=UTC),
            next_close=datetime(2026, 6, 22, 20, 0, tzinfo=UTC),
        )
        rendered = _format_market_clock(clock)
        assert "Opens: Monday, 2026-06-22 13:30 UTC" in rendered

    def test_clock_same_day_stays_compact(self) -> None:
        # Open intraday: next close is today, so no date — just the time.
        clock = MarketClock(
            timestamp=datetime(2026, 6, 22, 15, 0, tzinfo=UTC),
            is_open=True,
            next_open=datetime(2026, 6, 23, 13, 30, tzinfo=UTC),
            next_close=datetime(2026, 6, 22, 20, 0, tzinfo=UTC),
        )
        rendered = _format_market_clock(clock)
        assert "Closes: 20:00 UTC" in rendered
        assert "2026-06-22 20:00" not in rendered
        # The status names the regular session explicitly (the broker clock only knows it).
        assert "Regular session: OPEN" in rendered

    def test_overnight_session_labeled(self) -> None:
        out = _format_market_clock(self._make_clock(MarketSession.OVERNIGHT))
        assert "Session: Overnight (8:00pm-4:00am ET)" in out
        # The label is purely factual — no "you can trade now" affordance.
        assert "extended_hours" not in out

    def test_overnight_note_flags_marks_as_close_quotes_as_live(self) -> None:
        # The pushed marks/snapshots are the prior close (SIP); only quotes are live (boats).
        out = _format_market_clock(self._make_clock(MarketSession.OVERNIGHT))
        assert "prior session's close" in out
        assert "quotes are live" in out

    def test_after_hours_shows_session_note(self) -> None:
        out = _format_market_clock(self._make_clock(MarketSession.AFTER_HOURS))
        assert "After-hours (4:00-8:00pm ET)" in out
        assert "extended_hours" not in out

    def test_closed_session_flags_stale_marks(self) -> None:
        out = _format_market_clock(self._make_clock(MarketSession.CLOSED))
        assert "last-session marks" in out

    def test_regular_session_adds_no_extra_line(self) -> None:
        out = _format_market_clock(self._make_clock(MarketSession.REGULAR))
        assert "Session:" not in out

    def test_no_session_param_is_unchanged(self) -> None:
        out = _format_market_clock(self._make_clock())
        assert "Session:" not in out

    def test_account_always_present(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(market_clock=None, account=self._make_account()))
        assert "Account" in ctx

    def test_watcher_summary_in_session_context(self) -> None:
        summary = WatcherSleepSummary(
            check_count=12,
            duration_seconds=900,
            symbols=["AAPL", "SPY"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "Watcher: ran 12 checks over 15m" in ctx
        assert "no trigger" in ctx
        assert "AAPL, SPY" in ctx
        assert "advisor overrode" not in ctx
        assert "could not be set up" not in ctx
        assert "fast path" not in ctx

    def test_watcher_summary_names_the_fast_path_conditions_it_evaluated(self) -> None:
        summary = WatcherSleepSummary(
            check_count=4,
            duration_seconds=3600,
            symbols=["HD"],
            fast_path_watches=["HD mid below 352.40 (regular hours)", "any order fill"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert (
            "Watcher: ran 4 checks over 1h 0m, no trigger"
            " (watched: HD; fast path: HD mid below 352.40 (regular hours); any order fill)"
        ) in ctx

    @pytest.mark.parametrize(
        ("relaxed_seen", "phrase"),
        [
            pytest.param({False}, "AAPL mid below 210", id="regular"),
            pytest.param({True}, "AAPL ask below 210", id="overnight"),
            pytest.param(
                {False, True}, "AAPL mid below 210 (ask outside regular hours)", id="mixed"
            ),
        ],
    )
    def test_watcher_summary_names_the_side_each_session_compared(
        self, relaxed_seen: set[bool], phrase: str
    ) -> None:
        trigger = PriceTrigger(
            market="stocks",
            symbol="AAPL",
            price_side="mid",
            direction="below",
            threshold=Decimal("210"),
        )
        summary = WatcherSleepSummary(
            check_count=2,
            duration_seconds=21600,
            symbols=["AAPL"],
            fast_path_watches=[describe_as_evaluated(trigger, relaxed_seen), "any order fill"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert (
            f"Watcher: ran 2 checks over 6h 0m, no trigger (watched: AAPL; fast path: {phrase};"
            " any order fill)"
        ) in ctx

    def test_watcher_summary_clips_fast_path_on_a_phrase_boundary(self) -> None:
        phrases = [f"SYM{i} mid below {100 + i}.25 (regular hours)" for i in range(20)]
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(
                watcher_summary=WatcherSleepSummary(
                    check_count=1, duration_seconds=600, symbols=["SPY"], fast_path_watches=phrases
                ),
            ),
        )
        shown = "; ".join(phrases[:11])
        assert f"fast path: {shown}; +9 more)" in ctx

    def test_watcher_summary_names_unarmed_fast_path(self) -> None:
        summary = WatcherSleepSummary(
            check_count=6,
            duration_seconds=900,
            symbols=["AAPL"],
            fast_path_failed=True,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "fast-path price/fill triggers could not be set up this window" in ctx

    def test_watcher_summary_singular_check(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(
                watcher_summary=WatcherSleepSummary(
                    check_count=1, duration_seconds=180, symbols=["SPY"]
                ),
            ),
        )
        assert "ran 1 check over 3m" in ctx

    def test_watcher_summary_all_checks_failed_reads_as_unwatched(self) -> None:
        summary = WatcherSleepSummary(
            check_count=5,
            duration_seconds=18780,
            symbols=["SPY", "QQQ"],
            error_count=5,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "Watcher: 5 checks attempted over 5h 13m — none completed." in ctx
        assert "treat this window as unwatched" in ctx
        assert "(intended: SPY, QQQ)" in ctx
        # The agent must never be told a blind window was quiet.
        assert "no trigger" not in ctx

    def test_watcher_summary_all_failed_with_fast_path_scopes_the_unwatched_claim(self) -> None:
        summary = WatcherSleepSummary(
            check_count=5,
            error_count=5,
            duration_seconds=18780,
            symbols=["SPY", "QQQ"],
            fast_path_watches=["SPY order fills"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "none completed" in ctx
        assert (
            "The fast path ran, checked about every 30s (SPY order fills), but judgment"
            " checks observed nothing"
        ) in ctx
        assert "treat the rest of your watch prompt as unwatched" in ctx

    def test_watcher_summary_zero_checks_reports_never_polled(self) -> None:
        summary = WatcherSleepSummary(
            check_count=0,
            duration_seconds=110,
            symbols=["ONON"],
            poll_seconds=120,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "ended before the first judgment check came due (poll interval 2m)" in ctx
        assert "treat this window as unwatched" in ctx
        assert "(intended: ONON)" in ctx
        assert "Size poll_seconds comfortably within your sleep" in ctx
        # The agent must never be told a never-polled window was quiet.
        assert "no trigger" not in ctx

    def test_watcher_summary_zero_checks_from_window_margin_states_the_near_miss(self) -> None:
        # 140s window, 120s poll: the check came due but the window's tail was
        # too short to run one.
        summary = WatcherSleepSummary(
            check_count=0,
            duration_seconds=140,
            symbols=["SPY"],
            poll_seconds=120,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "came due only as the window (2m) ran out" in ctx
        assert "Size poll_seconds comfortably within your sleep" in ctx

    def test_watcher_summary_zero_checks_with_fast_path_reports_partial_coverage(self) -> None:
        summary = WatcherSleepSummary(
            check_count=0,
            duration_seconds=110,
            symbols=["ONON"],
            poll_seconds=120,
            fast_path_watches=["ONON below 45", "any order fill"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert (
            "The fast path ran throughout, checked about every 30s (ONON below 45; any order fill)."
        ) in ctx
        assert "The rest of your watch prompt went unchecked" in ctx
        assert "treat this window as unwatched" not in ctx

    def test_watcher_summary_zero_checks_fully_covered_by_fast_path_reads_quiet(self) -> None:
        summary = WatcherSleepSummary(
            check_count=0,
            duration_seconds=110,
            symbols=["ONON"],
            poll_seconds=120,
            fast_path_watches=["ONON below 45", "ONON above 52", "any order fill"],
            tier1_covers_prompt=True,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "no trigger" in ctx
        assert (
            "every watch condition was on the fast path, checked about every 30s"
            " (ONON below 45; ONON above 52; any order fill)"
        ) in ctx
        assert "unwatched" not in ctx

    @pytest.mark.parametrize(
        ("age", "expected"),
        [
            (
                timedelta(minutes=48),
                "3 checks did not complete, last completed check: 48m ago (watched: SPY)",
            ),
            # Under a minute reads "now", per the shared freshness convention.
            (
                timedelta(seconds=12),
                "3 checks did not complete, last completed check: now (watched: SPY)",
            ),
            (None, "3 checks did not complete (watched: SPY)"),
        ],
    )
    def test_watcher_summary_partial_failures_report_count_and_staleness(
        self, age: timedelta | None, expected: str
    ) -> None:
        summary = WatcherSleepSummary(
            check_count=12,
            duration_seconds=18000,
            symbols=["SPY"],
            error_count=3,
            last_success_at=None if age is None else datetime.now(UTC) - age,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "Watcher: ran 12 checks over 5h 0m, no trigger;" in ctx
        assert expected in ctx

    def test_watcher_summary_vetoed_fires_survive_the_failure_branches(self) -> None:
        summary = WatcherSleepSummary(
            check_count=4,
            duration_seconds=900,
            symbols=["SPY"],
            error_count=4,
            vetoed_fires=[VetoedFire(proposed="SPY > 505", override="stale quote")],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "none completed" in ctx
        assert "advisor overrode 1 proposed fire(s):" in ctx

    def test_watcher_summary_renders_vetoed_fires(self) -> None:
        summary = WatcherSleepSummary(
            check_count=12,
            duration_seconds=900,
            symbols=["SPY"],
            vetoed_fires=[VetoedFire(proposed="SPY > 505", override="stale quote")],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "advisor overrode 1 proposed fire(s):" in ctx
        assert "watcher proposed: SPY > 505 — advisor: stale quote" in ctx

    def test_unchecked_items_render_apart_from_vetoes(self) -> None:
        """Items the advisor couldn't check aren't vetoes, and vetoes can't crowd them out."""
        summary = WatcherSleepSummary(
            check_count=12,
            duration_seconds=900,
            symbols=["SPY"],
            vetoed_fires=[
                VetoedFire(
                    proposed="Iran halts oil exports", override="unavailable", unchecked=True
                ),
                *(VetoedFire(proposed=f"proposal {i}", override="stale quote") for i in range(4)),
            ],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "advisor overrode 4 proposed fire(s) (showing last 3):" in ctx
        assert (
            "\n1 new item matched your watch but couldn't be verified, so it didn't wake you"
            " — review if relevant:\n  - Iran halts oil exports"
        ) in ctx
        assert "unavailable" not in ctx

    def test_vetoed_fires_count_stays_honest_and_text_stays_one_line(self) -> None:
        summary = WatcherSleepSummary(
            check_count=12,
            duration_seconds=900,
            symbols=["SPY"],
            vetoed_fires=[
                VetoedFire(proposed=f"proposal {i}", override="reason\nwith\nnewlines")
                for i in range(5)
            ],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        # True total with only the most recent shown.
        assert "advisor overrode 5 proposed fire(s) (showing last 3):" in ctx
        assert "proposal 4" in ctx
        assert "proposal 1" not in ctx
        # Multi-line LLM text can't forge extra prompt lines.
        assert "advisor: reason with newlines" in ctx
        assert "\nwith\n" not in ctx

    def test_consults_render_beside_the_vetoes_newest_with_their_age(self) -> None:
        """Advisor verdicts on calls that didn't wake the agent sit with the vetoes,
        right under the no-trigger claim, ahead of the unverified feed items."""
        now = datetime.now(UTC)
        summary = WatcherSleepSummary(
            check_count=40,
            duration_seconds=144000,
            symbols=["SPY"],
            vetoed_fires=[
                VetoedFire(proposed="SPY > 505", override="stale quote"),
                VetoedFire(proposed="Fed cut", override="unavailable", unchecked=True),
            ],
            consults=[
                AdvisorConsult(
                    question=f"question {i}\nspans lines {'x' * 200}",
                    advice=f"advice {i}",
                    at=now - timedelta(hours=5 - i, minutes=10),
                )
                for i in range(4)
            ],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        veto_at = ctx.index("advisor overrode 1 proposed fire(s):")
        consults_at = ctx.index(
            "\nAdvisor reviewed 4 borderline calls that didn't wake you (showing last 3):"
        )
        assert veto_at < consults_at < ctx.index("\n1 new item matched your watch")
        assert "question 0" not in ctx
        [line] = [ln for ln in ctx.splitlines() if "question 3" in ln]
        assert line.startswith("  - watcher asked: question 3 spans lines xxx")
        assert line.endswith("… — advisor: advice 3 (2h 10m ago)")

    def test_one_consult_reads_singular_without_a_cap_note(self) -> None:
        summary = WatcherSleepSummary(
            check_count=9,
            duration_seconds=900,
            symbols=["SPY"],
            consults=[
                AdvisorConsult(
                    question="Is the dip real?",
                    advice="One print; not a break.",
                    at=datetime.now(UTC) - timedelta(minutes=30),
                )
            ],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert (
            "Watcher: ran 9 checks over 15m, no trigger (watched: SPY)\n"
            "Advisor reviewed 1 borderline call that didn't wake you:\n"
            "  - watcher asked: Is the dip real? — advisor: One print; not a break. (30m ago)\n"
        ) in ctx

    def test_no_watcher_summary_no_watcher_line(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(market_clock=None, account=self._make_account()))
        assert "Watcher:" not in ctx

    @pytest.mark.parametrize(
        ("script", "line"),
        [
            pytest.param(
                {
                    "completed": 45,
                    "failed": 2,
                    "last_error": "exited 1\nKeyError: 'bars'",
                    "last_output": "SPY 10:30 599.40\nno close above 600",
                },
                ": 47 runs over 3h 10m, no wake; 2 failed (last: exited 1, KeyError: 'bars')."
                " Last output (2m ago):\n  SPY 10:30 599.40\n  no close above 600",
                id="quiet",
            ),
            pytest.param(
                {"completed": 3, "last_output": ""},
                ": 3 runs over 3h 10m, no wake. Last completed run printed nothing (2m ago)",
                id="printed-nothing",
            ),
            pytest.param(
                {"failed": 12, "last_error": "exited 1\nKeyError: 'bars'"},
                ": 12 runs over 3h 10m, all failed (last: exited 1, KeyError: 'bars');"
                " treat the window as unwatched",
                id="all-failed",
            ),
            pytest.param(
                {},
                ": no run finished over 3h 10m; treat the window as unwatched",
                id="none-finished",
            ),
            pytest.param(
                {"skipped": "no_scripts"},
                " didn't run: this deployment runs no scripts",
                id="no-scripts",
            ),
            pytest.param(
                {"skipped": "outside_workspace"},
                " didn't run: name a file inside your workspace",
                id="outside-workspace",
            ),
        ],
    )
    def test_watch_script_line(self, script: dict[str, Any], line: str) -> None:
        output_at = datetime.now(UTC) - timedelta(minutes=2) if "last_output" in script else None
        summary = WatcherSleepSummary(
            check_count=0,
            duration_seconds=11400,
            symbols=[],
            prompt_watched=False,
            script=WatchScriptSummary(name="watch.py", last_output_at=output_at, **script),
        )
        assert _format_watcher_summary(summary) == f"\nWatch script `watch.py`{line}"

    @pytest.mark.parametrize(
        ("judgment", "script", "lines"),
        [
            pytest.param(
                {"check_count": 0},
                {"completed": 3, "last_output": "SPY 5m close 599.10"},
                "Watcher: armed, but the window (15m) ended before the first judgment check came"
                " due (poll interval 30m). Your watch prompt went unchecked (intended: SPY). Size"
                " poll_seconds comfortably within your sleep if you want judgment checks\n"
                "Watch script `watch.py`: 3 runs over 15m, no wake. Last output (60s ago):\n"
                "  SPY 5m close 599.10",
                id="script-ran-prompt-unchecked",
            ),
            pytest.param(
                {"check_count": 2, "error_count": 2},
                {"completed": 3, "last_output": "SPY 5m close 599.10"},
                "Watcher: 2 checks attempted over 15m — none completed. Your watch prompt went"
                " unchecked (intended: SPY)\n"
                "Watch script `watch.py`: 3 runs over 15m, no wake. Last output (60s ago):\n"
                "  SPY 5m close 599.10",
                id="script-ran-checks-failed",
            ),
            pytest.param(
                {"check_count": 2},
                {"failed": 12, "last_error": "exited 1\nKeyError: 'bars'"},
                "Watcher: ran 2 checks over 15m, no trigger (watched: SPY)\n"
                "Watch script `watch.py`: 12 runs over 15m, all failed (last: exited 1,"
                " KeyError: 'bars'); treat its conditions as unwatched",
                id="checks-ran-script-failed",
            ),
            pytest.param(
                {
                    "check_count": 0,
                    "tier1_covers_prompt": True,
                    "fast_path_watches": ["order abc fills"],
                },
                {"failed": 12, "last_error": "exited 1\nKeyError: 'bars'"},
                "Watcher: no trigger over 15m — every watch condition was on the fast path,"
                " checked about every 30s (order abc fills); no judgment checks came due\n"
                "Watch script `watch.py`: 12 runs over 15m, all failed (last: exited 1,"
                " KeyError: 'bars'); treat its conditions as unwatched",
                id="fast-path-ran-script-failed",
            ),
        ],
    )
    def test_watch_script_and_prompt_lines_each_speak_for_their_own_watch(
        self, judgment: dict[str, Any], script: dict[str, Any], lines: str
    ) -> None:
        output_at = datetime.now(UTC) - timedelta(seconds=60) if "last_output" in script else None
        summary = WatcherSleepSummary(
            duration_seconds=900,
            symbols=["SPY"],
            poll_seconds=1800,
            script=WatchScriptSummary(name="watch.py", last_output_at=output_at, **script),
            **judgment,
        )
        assert _format_watcher_summary(summary) == f"\n{lines}"

    def test_portfolio_state_shown_when_empty(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(
                market_clock=None, account=self._make_account(), positions=[], open_orders=[]
            )
        )
        assert "Portfolio State" in ctx
        assert "No open positions" in ctx
        assert "No open orders" in ctx

    def test_portfolio_state_shown_when_none(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), open_orders=None)
        )
        assert "Portfolio State" in ctx
        assert "No open positions" in ctx
        assert "No open orders" in ctx

    def test_no_leading_newline(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(market_clock=None, account=self._make_account()))
        assert not ctx.startswith("\n")

    def test_short_resume_pause_omitted(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(resume_pause_seconds=30),
        )
        assert "Session Resumed" not in ctx

    def test_long_resume_pause_shown(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account()),
            arrival=make_arrival(resume_pause_seconds=120),
        )
        assert "Session Resumed" in ctx
        assert "2m" in ctx

    def test_alpaca_bracket_order_info(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=RiskLimits()
            )
        )
        assert "Bracket" in rules or "bracket" in rules
        assert "OCO" in rules

    def test_unrestricted_includes_workspace_line(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                unrestricted=True,
                workspace_path="/home/printer/.printer/workspaces/abc123",
            )
        )
        assert "Workspace" in rules
        assert "/home/printer/.printer/workspaces/abc123" in rules
        # Files are the bulk tier, pointed to from notes; search_history covers
        # notes and reports, not files.
        assert "keep a one-line pointer in notes" in rules
        assert "search_history doesn't index them" in rules
        assert (
            "search_history holds every past version of your notes, plus your cycle reports"
            in rules
        )

    def test_restricted_excludes_workspace_line(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=RiskLimits(),
                unrestricted=False,
            )
        )
        assert "Workspace" not in rules

    def test_risk_limits_all_optional_fields(self) -> None:
        """When all optional risk limit fields are set, each appears in output."""
        limits = RiskLimits(
            max_order_value=Decimal("5000"),
            max_position_value=Decimal("10000"),
            max_exposure=Decimal("50000"),
            max_positions=10,
            max_loss=Decimal("2000"),
        )
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET, strategy_text="Buy dips", risk_limits=limits
            )
        )
        assert "$5,000" in rules  # max_order_value
        assert "$10,000" in rules  # max_position_value
        assert "$50,000" in rules  # max_exposure
        assert "Max positions: 10" in rules
        assert "$2,000" in rules  # max_loss

    def test_risk_limits_pct_annotations(self) -> None:
        """Percentage-resolved limits show inline annotation."""
        limits = RiskLimits(
            max_order_value=Decimal("500"),
            max_position_value=Decimal("125"),
            max_exposure=Decimal("1000"),
            max_positions=12,
        )
        pct_sources = {"max_position_value": Decimal("50")}
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Buy dips",
                risk_limits=limits,
                pct_sources=pct_sources,
            )
        )
        assert "$125 (50% of equity)" in rules
        # Non-pct limits should NOT have the annotation
        assert "$500" in rules
        assert "500 (" not in rules
        assert "$1,000" in rules
        assert "1,000 (" not in rules

    def test_positions_with_pnl_in_context(self) -> None:
        """Positions with current price and unrealized P&L are formatted into context."""
        from printer.trading.models import OrderSide, Position

        pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
            current_price=Decimal("160"),
            market_value=Decimal("1600"),
            unrealized_pnl=Decimal("100"),
            unrealized_pnl_pct=Decimal("6.67"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), positions=[pos])
        )
        assert "AAPL" in ctx
        assert "150.00" in ctx  # avg entry
        assert "160.00" in ctx  # current price
        assert "P&L:" in ctx
        assert "$+100.00" in ctx

    def test_prediction_position_shows_resolution_timing(self) -> None:
        """Prediction positions render a close/resolution countdown like options DTE."""
        from printer.trading.models import OrderSide, Position

        now = datetime.now(UTC)
        pos = Position(
            symbol="KXSAMPLESAY-26JUN01-TAB:yes",
            qty=Decimal("50"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.30"),
            cost_basis=Decimal("15.00"),
            realized_pnl=Decimal("0"),
            current_price=Decimal("0.32"),
            market_value=Decimal("16.00"),
            unrealized_pnl=Decimal("1.00"),
            unrealized_pnl_pct=Decimal("6.67"),
            close_time=now + timedelta(hours=45),
            expected_expiration_time=now + timedelta(hours=31),
            can_close_early=True,
        )
        out = _format_positions([pos])
        assert "closes" in out
        assert "resolves" in out  # differs from close_time, so shown separately
        # Countdown is hour-precise (days *and* hours), not a bare "1d" that could
        # be misread as ~24h — this is the fix for the timing-confusion bug.
        assert re.search(r"\dd \d+h", out)
        assert "can settle early" in out

    def test_stock_position_has_no_resolution_timing(self) -> None:
        """Stocks/crypto have no close_time, so no resolution line."""
        pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        out = _format_positions([pos])
        assert "closes" not in out
        assert "resolves" not in out

    def _invalidation_ctx(self, orders: list[OrderLog], symbol: str = "AAPL") -> str:
        pos = Position(
            symbol=symbol,
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        return cycle_prompt(
            live=LiveCycleState(
                market_clock=None,
                account=self._make_account(),
                positions=[pos],
                session_orders=orders,
            )
        )

    def _invalidation_order(
        self,
        qty: str,
        *,
        created_at: datetime,
        status: str = "filled",
        filled: str = "0",
        side: OrderSide = OrderSide.BUY,
        symbol: str = "AAPL",
        text: str = "Breaks 140",
        filled_at: datetime | None = None,
        replaces_order_id: str | None = None,
    ) -> OrderLog:
        return OrderLog(
            order_id=f"o-{created_at.isoformat()}",
            symbol=symbol,
            side=side,
            qty=Decimal(qty),
            filled_qty=Decimal(filled),
            status=status,
            created_at=created_at,
            filled_at=filled_at,
            replaces_order_id=replaces_order_id,
            invalidation=text,
        )

    def test_position_shows_latest_stated_invalidation(self) -> None:
        """The newest order's invalidation text renders under the position, labelled with it."""
        old = self._invalidation_order(
            "5", filled="5", created_at=datetime(2026, 7, 1, tzinfo=UTC), text="Breaks 140"
        )
        new = self._invalidation_order(
            "5", filled="5", created_at=datetime(2026, 7, 5, tzinfo=UTC), text="Breaks 148"
        )
        ctx = self._invalidation_ctx([new, old])
        assert '\n  invalidation (BUY 5, placed 2026-07-05, filled): "Breaks 148"\n' in ctx
        assert "Breaks 140" not in ctx

    def test_invalidation_collapses_newlines_and_skips_dead_orders(self) -> None:
        filled = self._invalidation_order(
            "10",
            filled="10",
            created_at=datetime(2026, 7, 1, tzinfo=UTC),
            text="Exit if:\n1. breaks 140\n2. VIX above 30",
        )
        dead = self._invalidation_order(
            "5",
            filled="0",
            status="canceled",
            created_at=datetime(2026, 7, 5, tzinfo=UTC),
            text="Never executed claim",
        )
        ctx = self._invalidation_ctx([dead, filled])
        # A canceled, never-filled order's claim doesn't display...
        assert "Never executed claim" not in ctx
        # ...and multi-line text can't forge position-shaped lines.
        assert (
            "  invalidation (BUY 10, placed 2026-07-01, filled): "
            '"Exit if: 1. breaks 140 2. VIX above 30"'
        ) in ctx

    @pytest.mark.parametrize("status", ["canceled", "expired", "rejected", "replaced", "failed"])
    def test_an_order_that_died_unfilled_leaves_the_filled_claim(self, status: str) -> None:
        filled = self._invalidation_order(
            "10", filled="10", created_at=datetime(2026, 7, 1, tzinfo=UTC), text="Breaks 140"
        )
        dead = self._invalidation_order(
            "5", status=status, created_at=datetime(2026, 7, 5, tzinfo=UTC), text="Never executed"
        )
        ctx = self._invalidation_ctx([dead, filled])
        assert "Never executed" not in ctx
        assert '  invalidation (BUY 10, placed 2026-07-01, filled): "Breaks 140"' in ctx

    def test_invalidation_from_a_filled_exit_is_labelled_as_the_sell(self) -> None:
        entry = self._invalidation_order(
            "10", filled="10", created_at=datetime(2026, 7, 1, tzinfo=UTC), text="Breaks 140"
        )
        stop = self._invalidation_order(
            "2",
            filled="2",
            side=OrderSide.SELL,
            created_at=datetime(2026, 7, 9, tzinfo=UTC),
            text="138.50 stop",
        )
        ctx = self._invalidation_ctx([entry, stop])
        assert '  invalidation (SELL 2, placed 2026-07-09, filled): "138.50 stop"' in ctx
        assert "Breaks 140" not in ctx

    @pytest.mark.parametrize(
        ("status", "qty", "filled", "label"),
        [
            ("new", "2", "0", "(BUY 2, placed 2026-07-01, new)"),
            (
                "partially_filled",
                "2",
                "1",
                "(BUY 2, placed 2026-07-01, partially_filled, filled 1/2)",
            ),
            ("canceled", "100", "40", "(BUY 100, placed 2026-07-01, canceled, filled 40/100)"),
            # A filled notional order can sit a hair under its derived quantity.
            (
                "filled",
                "0.731440918",
                "0.731402567",
                "(BUY 0.731440918, placed 2026-07-01, filled)",
            ),
        ],
    )
    def test_invalidation_label_states(
        self, status: str, qty: str, filled: str, label: str
    ) -> None:
        order = self._invalidation_order(
            qty, filled=filled, status=status, created_at=datetime(2026, 7, 1, tzinfo=UTC)
        )
        ctx = self._invalidation_ctx([order])
        assert f'  invalidation {label}: "Breaks 140"' in ctx

    def test_invalidation_label_dates_by_placement(self) -> None:
        rested = self._invalidation_order(
            "2",
            filled="2",
            created_at=datetime(2026, 11, 10, 15, tzinfo=UTC),
            filled_at=datetime(2026, 11, 18, 15, tzinfo=UTC),
        )
        ctx = self._invalidation_ctx([rested])
        assert '  invalidation (BUY 2, placed 2026-11-10, filled): "Breaks 140"' in ctx

        original = self._invalidation_order(
            "2", status="replaced", created_at=datetime(2026, 11, 25, 15, tzinfo=UTC)
        )
        replacement = self._invalidation_order(
            "2",
            status="new",
            created_at=datetime(2026, 11, 27, 15, tzinfo=UTC),
            replaces_order_id=original.order_id,
        )
        ctx = self._invalidation_ctx([original, replacement])
        assert '  invalidation (BUY 2, placed 2026-11-27, new): "Breaks 140"' in ctx

    def test_prediction_position_invalidation_label(self) -> None:
        symbol = "KXEXAMPLE-27MAR01-T70:no"
        executed = self._invalidation_order(
            "40",
            filled="40",
            status="executed",
            symbol=symbol,
            created_at=datetime(2026, 3, 2, tzinfo=UTC),
            text="EXIT if the March print is below 4.0%",
        )
        ctx = self._invalidation_ctx([executed], symbol=symbol)
        assert (
            "  invalidation (BUY 40, placed 2026-03-02, executed): "
            '"EXIT if the March print is below 4.0%"'
        ) in ctx

        resting = self._invalidation_order(
            "30",
            filled="7.25",
            status="resting",
            symbol=symbol,
            created_at=datetime(2026, 3, 4, tzinfo=UTC),
            text="CANCEL if the forecast drops under 40",
        )
        ctx = self._invalidation_ctx([executed, resting], symbol=symbol)
        assert (
            "  invalidation (BUY 30, placed 2026-03-04, resting, filled 7.25/30): "
            '"CANCEL if the forecast drops under 40"'
        ) in ctx

    def test_positions_sellable_annotation_when_pending_sells_exist(self) -> None:
        """Long positions with pending sells get a sellable-capacity annotation."""
        pos = Position(
            symbol="KO",
            qty=Decimal("4"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("61.40"),
            cost_basis=Decimal("245.60"),
            realized_pnl=Decimal("0"),
            current_price=Decimal("62.00"),
            market_value=Decimal("248.00"),
            unrealized_pnl=Decimal("2.40"),
            unrealized_pnl_pct=Decimal("0.98"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), positions=[pos]),
            risk=BookRisk(risk_limits=RiskLimits(), pending_sells_by_symbol={"KO": Decimal("4")}),
        )
        assert "sellable: 0 (held 4, pending sell 4)" in ctx

    def test_positions_sellable_annotation_partial_capacity(self) -> None:
        """Partial pending-sell coverage shows remaining sellable qty."""
        pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), positions=[pos]),
            risk=BookRisk(
                risk_limits=RiskLimits(), pending_sells_by_symbol={"AAPL": Decimal("2.5")}
            ),
        )
        assert "sellable: 7.5 (held 10, pending sell 2.5)" in ctx

    def test_positions_no_sellable_annotation_without_pending_sells(self) -> None:
        """Positions without pending sells keep the unchanged line format."""
        pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), positions=[pos]),
            risk=BookRisk(risk_limits=RiskLimits(), pending_sells_by_symbol={}),
        )
        assert "sellable:" not in ctx

    def test_positions_sellable_not_shown_for_shorts(self) -> None:
        """Short positions don't get a sellable annotation (different semantics)."""
        pos = Position(
            symbol="TSLA",
            qty=Decimal("-5"),
            side=OrderSide.SELL,
            avg_entry_price=Decimal("200"),
            cost_basis=Decimal("1000"),
            realized_pnl=Decimal("0"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(market_clock=None, account=self._make_account(), positions=[pos]),
            risk=BookRisk(risk_limits=RiskLimits(), pending_sells_by_symbol={"TSLA": Decimal("3")}),
        )
        assert "sellable:" not in ctx

    def test_open_orders_with_legs_in_context(self) -> None:
        """Bracket legs (including held stops) nest under their parent."""
        parent = self._make_open_order(
            order_id="o1",
            qty=Decimal("10"),
            time_in_force="day",
            status="accepted",
            limit_price=Decimal("150"),
            order_class="bracket",
        )
        tp_leg = self._make_open_order(
            order_id="o2",
            qty=Decimal("10"),
            side=OrderSide.SELL,
            status="held",
            limit_price=Decimal("170"),
            parent_order_id="o1",
        )
        stop_leg = self._make_open_order(
            order_id="o3",
            qty=Decimal("10"),
            side=OrderSide.SELL,
            order_type="stop",
            status="held",
            limit_price=None,
            stop_price=Decimal("140"),
            parent_order_id="o1",
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                market_clock=None,
                account=self._make_account(),
                open_orders=[parent, tp_leg, stop_leg],
            )
        )
        assert "BUY 10 AAPL" in ctx
        assert "limit=$150.00" in ctx
        assert "[bracket]" in ctx
        assert "limit=$170.00" in ctx  # take profit leg
        assert "stop=$140.00" in ctx  # armed stop leg, status held
        assert "held" in ctx
        assert "\u2514" in ctx  # leg indicator

    def test_held_leg_of_filled_parent_stands_alone(self) -> None:
        """A live stop whose bracket parent already filled renders as a root."""
        stop_leg = self._make_open_order(
            order_id="leg-1",
            qty=Decimal("10"),
            side=OrderSide.SELL,
            order_type="stop",
            status="held",
            limit_price=None,
            stop_price=Decimal("94.90"),
            parent_order_id="gone-parent",
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                market_clock=None, account=self._make_account(), open_orders=[stop_leg]
            )
        )
        assert "SELL 10 AAPL" in ctx
        assert "stop=$94.90" in ctx
        assert "held" in ctx

    def _make_open_order(self, **overrides: object) -> OrderLog:
        fields: dict[str, object] = {
            "order_id": "ord-xyz",
            "symbol": "AAPL",
            "qty": Decimal("100"),
            "filled_qty": Decimal("0"),
            "side": OrderSide.BUY,
            "order_type": "limit",
            "time_in_force": "gtc",
            "status": "new",
            "limit_price": Decimal("190.50"),
            "created_at": datetime.now(UTC) - timedelta(minutes=12),
        }
        fields.update(overrides)
        return OrderLog(**fields)  # type: ignore[arg-type]

    def test_open_order_shows_tif_age_and_id(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account(), open_orders=[self._make_open_order()])
        )
        assert "GTC" in ctx
        assert "id ord-xyz" in ctx
        assert "ago" in ctx

    def test_open_order_trailing_stop_shows_trail(self) -> None:
        from printer.trading.models import OrderSide, OrderType

        order = self._make_open_order(
            order_type=OrderType.TRAILING_STOP,
            side=OrderSide.SELL,
            limit_price=None,
            stop_price=Decimal("182.30"),  # broker reports the live trigger here
            trail_percent=Decimal("5"),
        )
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), open_orders=[order]))
        assert "trailing_stop" in ctx
        assert "trail=5%" in ctx
        assert "stop=$182.30" in ctx  # live trigger still visible

    def test_open_order_partial_fill_progress(self) -> None:
        from printer.trading.models import OrderStatus

        order = self._make_open_order(
            filled_qty=Decimal("40"),
            filled_avg_price=Decimal("190.45"),
            status=OrderStatus.PARTIALLY_FILLED,
        )
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), open_orders=[order]))
        assert "filled 40/100 @ $190.45" in ctx

    def test_prediction_open_orders_render_from_the_book(self) -> None:
        """Prediction orders render from their own record, limit labeled as a YES price."""
        order = self._make_open_order(
            order_id="kal-2",
            symbol="KXPRES:no",
            qty=Decimal("20"),
            limit_price=Decimal("0.30"),
            status="resting",
        )
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), open_orders=[order]))
        assert "- BUY 20 KXPRES:no (limit yes=$0.30, GTC) — resting" in ctx
        assert "id kal-2" in ctx
        assert "No open orders." not in ctx

    def test_stock_and_prediction_orders_share_one_list(self) -> None:
        pred = self._make_open_order(
            order_id="kal-3",
            symbol="KXBTCD:yes",
            qty=Decimal("20"),
            filled_qty=Decimal("8"),
            filled_avg_price=Decimal("0.45"),
            limit_price=Decimal("0.45"),
            status="resting",
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(), open_orders=[self._make_open_order(), pred]
            )
        )
        assert "id ord-xyz" in ctx
        assert "limit=$190.50" in ctx
        assert "KXBTCD:yes (limit yes=$0.45" in ctx
        assert "filled 8/20 @ $0.45" in ctx

    def test_prediction_fill_and_journal_lines_label_the_yes_limit(self) -> None:
        """A NO fill is priced per NO contract while its limit is a YES price."""
        fill = FillEvent(
            id="f1",
            session_id="s",
            order_id="kal-4",
            symbol="KXSAMPLE:no",
            side=OrderSide.SELL,
            fill_qty=Decimal("30"),
            fill_price=Decimal("0.25"),
            total_filled_qty=Decimal("80"),
            total_qty=Decimal("80"),
            order_type="limit",
            limit_price=Decimal("0.75"),
        )
        journal = self._make_open_order(
            order_id="kal-4",
            symbol="KXSAMPLE:no",
            side=OrderSide.SELL,
            qty=Decimal("80"),
            filled_qty=Decimal("80"),
            filled_avg_price=Decimal("0.264"),
            limit_price=Decimal("0.75"),
            status="executed",
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(), recent_fills=[fill], session_orders=[journal]
            )
        )
        assert "SELL 80 filled @ $0.25 (limit yes=$0.75)" in ctx
        assert "SELL 80 KXSAMPLE:no limit @yes=$0.75 fill@$0.264" in ctx

    def test_prediction_sub_cent_prices_render_exactly(self) -> None:
        """Finer market grids take sub-cent limits; fill averages run to Kalshi's 4 places."""
        order = self._make_open_order(
            order_id="kal-5",
            symbol="KXSAMPLE-27-B3.2:no",
            qty=Decimal("200"),
            filled_qty=Decimal("150.6"),
            filled_avg_price=Decimal("0.618735"),
            limit_price=Decimal("0.382"),
            status="resting",
        )
        fill = FillEvent(
            id="f2",
            session_id="s",
            order_id="kal-5",
            symbol="KXSAMPLE-27-B3.2:no",
            side=OrderSide.BUY,
            fill_qty=Decimal("150.6"),
            fill_price=Decimal("0.618735"),
            total_filled_qty=Decimal("150.6"),
            total_qty=Decimal("200"),
            order_type="limit",
            limit_price=Decimal("0.382"),
        )
        position = Position(
            symbol="KXSAMPLE-27-B3.2:no",
            qty=Decimal("150.6"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.618735"),
            cost_basis=Decimal("93.18"),
            realized_pnl=Decimal("0"),
            current_price=Decimal("0.712"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                positions=[position],
                open_orders=[order],
                recent_fills=[fill],
                session_orders=[order],
            )
        )
        assert "KXSAMPLE-27-B3.2:no: 150.6 contracts @ $0.6187 (now $0.712)" in ctx
        assert "(limit yes=$0.382, GTC) — resting, filled 150.6/200 @ $0.6187" in ctx
        assert "partially filled @ $0.6187 (limit yes=$0.382)" in ctx
        assert "BUY 200 KXSAMPLE-27-B3.2:no limit @yes=$0.382 fill@$0.6187" in ctx


# A Friday afternoon, for tests that read clock times off the prompt.
_PINNED_NOW = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)


@pytest.fixture
def pinned_prompt_clock() -> Iterator[None]:
    with prompt_clock(_PINNED_NOW):
        yield


@pytest.mark.usefixtures("pinned_prompt_clock")
class TestUnfinishedAttempts:
    """The note on attempts since the last report."""

    @staticmethod
    def _prompt(
        acted: int = 0,
        *,
        own_cause: str | None = None,
        acted_ago: timedelta | None = None,
        due_ago: timedelta = timedelta(minutes=30),
        report: CycleReport | None = None,
    ) -> str:
        return cycle_prompt(
            live=LiveCycleState(account=TestBuildCyclePrompt._make_account()),
            arrival=make_arrival(
                previous_report=report,
                unfinished=UnfinishedAttempts(
                    acted=acted,
                    own_cause=own_cause,
                    latest_acted_at=_PINNED_NOW - acted_ago if acted_ago is not None else None,
                    due_at=_PINNED_NOW - due_ago,
                ),
            ),
        )

    def test_acted_attempt_note_has_no_provider_text(self) -> None:
        ctx = self._prompt(
            1,
            acted_ago=timedelta(minutes=20),
            report=CycleReport(summary="bought AAPL", next_cycle_plan="watch 190"),
        )
        assert "## Previous Cycle Attempt\n" in ctx
        assert (
            "Your last attempt, started 14:40 UTC, stopped before it produced a report. Its"
            " orders and notes are in the state below; files it wrote are in your workspace."
            " The Previous Cycle Output below is from your last report" in ctx
        )
        assert "rate_limit" not in ctx and "Anthropic" not in ctx
        # The preserved report still renders in full.
        assert "watch 190" in ctx

    def test_own_cause_is_named(self) -> None:
        ctx = self._prompt(1, own_cause="timeout", acted_ago=timedelta(minutes=50))
        assert "Your last attempt, started 14:10 UTC, ran out of time before it produced" in ctx
        # No preserved report to point at — the pointer sentence is dropped.
        assert "from your last report" not in ctx

    def test_plural_acted_attempts(self) -> None:
        ctx = self._prompt(3, own_cause="missing_output", acted_ago=timedelta(days=1))
        assert (
            "Your last 3 attempts stopped before they produced a report; the latest started"
            " Thursday, 2026-12-03 15:00 UTC and ended without submitting its report. Their"
            " orders and notes are in the state below; files they wrote are in your workspace."
            in ctx
        )

    def test_late_start_renders_due_time_and_gap(self) -> None:
        ctx = self._prompt(
            due_ago=timedelta(days=2, hours=3), report=CycleReport(summary="bought AAPL")
        )
        assert (
            "## Late Start\nThis cycle was due at Wednesday, 2026-12-02 12:00 UTC and starts"
            " 2d 3h later. You didn't run in that window and no watcher was watching; fills"
            " from it and your current orders are in the state below. The Previous Cycle"
            " Output below is from your last report" in ctx
        )
        assert "Previous Cycle Attempt" not in ctx
        assert "attempt" not in ctx.split("## Late Start")[1].split("##")[0]
        assert "No cycle" not in ctx

    def test_every_own_cause_has_its_text(self) -> None:
        assert set(_OWN_CAUSES) == OWN_ERROR_TYPES

    def test_short_gap_without_acted_attempts_renders_nothing(self) -> None:
        ctx = self._prompt(due_ago=timedelta(seconds=299), report=CycleReport(summary="ok"))
        assert "Previous Cycle Attempt" not in ctx
        assert "Late Start" not in ctx


class TestMultiMarketPrompts:
    def test_stocks_and_prediction_combined_rules(self) -> None:
        """Multi-market rules include both stock and prediction rules."""
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Cross-market strategy",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
            )
        )
        # Stock rules present
        assert "accepted anytime" in rules
        assert "Bracket" in rules or "bracket" in rules
        # Prediction rules present
        assert "prediction market" in rules.lower() or "cents" in rules
        # Multi-market role
        assert "multi-market" in rules

    def test_stocks_and_crypto_combined_rules(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Trade both",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.STOCKS, MarketType.CRYPTO}),
            )
        )
        assert "accepted anytime" in rules
        assert "24/7" in rules
        assert "multi-market" in rules

    def test_all_three_markets_combined(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Trade everything",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.STOCKS, MarketType.CRYPTO, MarketType.PREDICTION}),
            )
        )
        assert "multi-market" in rules
        assert "accepted anytime" in rules  # stocks
        assert "24/7" in rules  # crypto
        assert "dollars" in rules  # events

    def test_multi_market_strategy_text_present(self) -> None:
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="My cross-market mandate",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
            )
        )
        assert "My cross-market mandate" in rules

    def test_multi_market_risk_limits_present(self) -> None:
        limits = RiskLimits(blocked_symbols=["GME"])
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="Trade",
                risk_limits=limits,
                markets=frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
            )
        )
        assert "GME" in rules

    def test_single_market_returns_exact_config(self) -> None:
        """Single-market frozenset returns the same output as the original config."""
        for market in [MarketType.STOCKS, MarketType.PREDICTION, MarketType.CRYPTO]:
            rules = build_system_rules(
                SystemRulesParams(
                    notes_budget=NOTES_BUDGET,
                    strategy_text="Trade",
                    risk_limits=RiskLimits(),
                    markets=frozenset({market}),
                )
            )
            assert "multi-market" not in rules


class TestPositionUnit:
    def test_kalshi_symbol(self) -> None:
        assert _position_unit("PRES-2024:yes") == "contracts"
        assert _position_unit("MKT:no") == "contracts"

    def test_crypto_symbol(self) -> None:
        assert _position_unit("BTC/USD") == "coins"
        assert _position_unit("ETH/USD") == "coins"

    def test_stock_symbol(self) -> None:
        assert _position_unit("AAPL") == "shares"
        assert _position_unit("SPY") == "shares"


class TestMultiMarketPositions:
    def _make_account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def test_mixed_positions_show_correct_units(self) -> None:
        """Positions from different markets use inferred unit labels."""
        stock_pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        crypto_pos = Position(
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("60000"),
            cost_basis=Decimal("30000"),
            realized_pnl=Decimal("0"),
        )
        kalshi_pos = Position(
            symbol="PRES-2024:yes",
            qty=Decimal("20"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.65"),
            cost_basis=Decimal("13"),
            realized_pnl=Decimal("0"),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                market_clock=None,
                account=self._make_account(),
                positions=[stock_pos, crypto_pos, kalshi_pos],
            )
        )
        assert "10 shares" in ctx
        assert "0.5 coins" in ctx
        assert "20 contracts" in ctx


def _make_sleep_summary(
    symbol: str = "AAPL",
    change: Decimal = Decimal("0.012"),
    volume: Decimal = Decimal("2100000"),
) -> PositionSleepSummary:
    return PositionSleepSummary(
        symbol=symbol,
        sleep_open=Decimal("150.00"),
        sleep_close=Decimal("151.80"),
        sleep_high=Decimal("153.00"),
        sleep_low=Decimal("149.50"),
        change=change,
        volume=volume,
    )


def _make_sleep_context(
    *,
    positions: list[PositionSleepSummary] | None = None,
    index: PositionSleepSummary | None = None,
    headlines: list[str] | None = None,
    duration: int = 3600,
    capped: bool = False,
) -> SleepWindowContext:
    now = datetime.now(UTC)
    return SleepWindowContext(
        sleep_started_at=now,
        sleep_ended_at=now,
        sleep_duration_seconds=duration,
        capped=capped,
        position_summaries=positions or [],
        index_summary=index,
        news_headlines=headlines or [],
    )


class TestFormatSleepWindow:
    def test_basic_formatting(self) -> None:
        ctx = _make_sleep_context(
            positions=[
                _make_sleep_summary("AAPL", Decimal("-0.012")),
                _make_sleep_summary("MSFT", Decimal("0.004")),
            ],
            index=_make_sleep_summary("SPY", Decimal("-0.003"), Decimal("50000000")),
            headlines=["AAPL: Apple beats earnings (Benzinga)"],
        )
        result = _format_sleep_window(ctx)
        assert "Slept" in result
        assert "Market (SPY):" in result
        assert "-0.3%" in result  # SPY change
        assert "Positions:" in result
        assert "AAPL:" in result
        assert "-1.2%" in result  # AAPL change
        assert "MSFT:" in result
        assert "News:" in result
        assert "Apple beats earnings" in result
        assert "Quick overview only" in result

    def test_no_index(self) -> None:
        ctx = _make_sleep_context(positions=[_make_sleep_summary()])
        result = _format_sleep_window(ctx)
        assert "Market" not in result
        assert "AAPL:" in result

    def test_no_news(self) -> None:
        ctx = _make_sleep_context(
            positions=[_make_sleep_summary()],
            headlines=[],
        )
        result = _format_sleep_window(ctx)
        assert "News:" not in result
        assert "AAPL:" in result

    def test_truncation_drops_news_first(self) -> None:
        long_headlines = [f"SYM: {'x' * 150} (Source)" for _ in range(20)]
        ctx = _make_sleep_context(
            positions=[_make_sleep_summary("AAPL"), _make_sleep_summary("MSFT")],
            headlines=long_headlines,
        )
        result = _format_sleep_window(ctx)
        assert len(result) <= 2200  # some slack for header/footer
        assert "AAPL:" in result  # positions preserved
        assert "MSFT:" in result

    def test_long_sleep_header(self) -> None:
        ctx = _make_sleep_context(
            positions=[_make_sleep_summary()],
            duration=172800,  # 48h
            capped=True,
        )
        result = _format_sleep_window(ctx)
        assert "last 24h shown" in result

    def test_empty_returns_empty(self) -> None:
        ctx = _make_sleep_context()
        result = _format_sleep_window(ctx)
        assert result == ""

    def test_a_failed_part_renders_its_marker_with_nothing_else_to_show(self) -> None:
        marker = "(unavailable this cycle — fetch with tools if needed)"
        prices = replace(_make_sleep_context(), prices_unavailable=True)
        news = replace(_make_sleep_context(), news_unavailable=True)
        assert f"\nPrices: {marker}\n" in _format_sleep_window(prices)
        assert f"\nNews: {marker}\n" in _format_sleep_window(news)

    def test_volume_formatting(self) -> None:
        ctx = _make_sleep_context(
            positions=[_make_sleep_summary("AAPL", volume=Decimal("2500000"))],
        )
        result = _format_sleep_window(ctx)
        assert "2.5M" in result

    def test_positions_sorted_by_biggest_movers(self) -> None:
        ctx = _make_sleep_context(
            positions=[
                _make_sleep_summary("SMALL", Decimal("0.001")),
                _make_sleep_summary("BIG", Decimal("-0.05")),
                _make_sleep_summary("MED", Decimal("0.02")),
            ],
        )
        result = _format_sleep_window(ctx)
        big_pos = result.index("BIG:")
        med_pos = result.index("MED:")
        small_pos = result.index("SMALL:")
        assert big_pos < med_pos < small_pos


class TestSleepWindowInCyclePrompt:
    @staticmethod
    def _make_account() -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            invested=Decimal("5000"),
            unrealized_pnl=Decimal("100"),
            realized_pnl=Decimal("50"),
            total_pnl=Decimal("150"),
            position_count=1,
        )

    def test_section_appears_between_fills_and_performance(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                sleep_context=_make_sleep_context(
                    positions=[_make_sleep_summary()],
                    index=_make_sleep_summary("SPY", Decimal("0.003")),
                ),
                recent_fills=[
                    FillEvent(
                        id="f1",
                        session_id="s",
                        order_id="o1",
                        symbol="AAPL",
                        side=OrderSide.BUY,
                        fill_qty=Decimal("5"),
                        fill_price=Decimal("190"),
                        total_filled_qty=Decimal("5"),
                        total_qty=Decimal("5"),
                    )
                ],
            )
        )
        fills_pos = ctx.index("Fills Since Last Cycle")
        sleep_pos = ctx.index("While You Were Away")
        perf_pos = ctx.index("Performance So Far") if "Performance So Far" in ctx else len(ctx)
        assert fills_pos < sleep_pos
        # Performance may not appear if empty, but sleep should be after fills
        assert sleep_pos < perf_pos or "Performance So Far" not in ctx

    def test_none_sleep_context_omits_section(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), sleep_context=None))
        assert "While You Were Away" not in ctx

    def test_shown_with_watcher_trigger(self) -> None:
        trigger = WatcherTriggerContext(
            watcher_label="Watch AAPL",
            trigger_reason="AAPL dropped 3%",
            market_summary="SPY -0.5%",
            triggered_at=datetime.now(UTC),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                sleep_context=_make_sleep_context(
                    positions=[_make_sleep_summary()],
                ),
            ),
            arrival=make_arrival(trigger_context=trigger),
        )
        assert "While You Were Away" in ctx
        assert "Watcher Alert" in ctx

    def test_shown_with_watcher_summary(self) -> None:
        summary = WatcherSleepSummary(
            check_count=5,
            duration_seconds=300,
            symbols=["AAPL"],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                sleep_context=_make_sleep_context(
                    positions=[_make_sleep_summary()],
                ),
            ),
            arrival=make_arrival(watcher_summary=summary),
        )
        assert "While You Were Away" in ctx


class TestDreamJournalInContext:
    def _make_account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def test_dream_journal_rendered(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account()),
            memory=MemoryContext(
                notes_budget_chars=NOTES_BUDGET,
                dream_journal="Exit discipline needs work.\n1. Moved stop-loss twice.",
            ),
        )
        assert "Background Reflection" in ctx
        assert "Exit discipline needs work" in ctx

    def test_dream_journal_none_omitted(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account()),
            memory=MemoryContext(notes_budget_chars=NOTES_BUDGET, dream_journal=None),
        )
        assert "Background Reflection" not in ctx


# A stock daily bar stamped on a Friday — always a prior session by now.
_FRIDAY_BAR = et_midnight(date(2026, 9, 11))


def _monday_premarket_spy() -> MarketSnapshot:
    """Friday's bar (close 766.10, +0.9% on the day) beside a Monday pre-market print."""
    return make_snapshot(
        "SPY",
        Decimal("759.23"),
        Decimal("759.30"),
        bar_close=Decimal("766.10"),
        bar_timestamp=_FRIDAY_BAR,
    )


def _after_close_spy() -> MarketSnapshot:
    """Today's finished bar (close 766.10, +0.9%) beside an after-hours print."""
    return make_snapshot("SPY", Decimal("765.10"), Decimal("759.30"), bar_close=Decimal("766.10"))


class TestFormatUniverseEnrichment:
    def test_basic_snapshot(self) -> None:
        result = format_universe_enrichment(UniverseEnrichment([make_snapshot()], []))
        assert "SPY:" in result
        assert "$542.31" in result
        assert "bid" in result
        assert "ask" in result
        assert "Day:" in result

    def test_daily_change_percentage(self) -> None:
        result = format_universe_enrichment(UniverseEnrichment([make_snapshot()], []))
        assert "%" in result  # Shows daily change

    def test_previous_close(self) -> None:
        result = format_universe_enrichment(UniverseEnrichment([make_snapshot()], []))
        assert "Prev close:" in result
        assert "$540.12" in result

    def test_news_headlines(self) -> None:
        news = [make_news_article("Fed cuts rates"), make_news_article("Tech rallies")]
        result = format_universe_enrichment(UniverseEnrichment([], news))
        assert "Per-symbol news" in result
        assert "Fed cuts rates" in result
        assert "Tech rallies" in result

    def test_snapshots_and_news_combined(self) -> None:
        result = format_universe_enrichment(
            UniverseEnrichment([make_snapshot()], [make_news_article()])
        )
        assert "SPY:" in result
        assert "Per-symbol news" in result

    def test_multiple_symbols(self) -> None:
        snapshots = [
            make_snapshot("SPY"),
            make_snapshot("QQQ", Decimal("450"), Decimal("448")),
        ]
        result = format_universe_enrichment(UniverseEnrichment(snapshots, []))
        assert "SPY:" in result
        assert "QQQ:" in result

    def test_empty_returns_empty(self) -> None:
        result = format_universe_enrichment(UniverseEnrichment([], []))
        assert result == ""

    def test_budget_trims_news_first(self) -> None:
        snapshots = [make_snapshot("SPY")]
        news = [make_news_article(f"Headline {'x' * 200} #{i}") for i in range(20)]
        result = format_universe_enrichment(UniverseEnrichment(snapshots, news))
        assert len(result) <= 2200  # some slack
        assert "SPY:" in result  # snapshots preserved

    def test_prior_session_bar_labeled_with_move_vs_its_close(self) -> None:
        result = format_universe_enrichment(
            UniverseEnrichment([_monday_premarket_spy()], []), regular_open=False
        )
        assert "-0.90% vs Fri close $766.10" in result
        assert "Fri: O $538.00 H $543.00 L $537.00 +0.90%" in result
        assert "Day:" not in result
        assert "Prev close" not in result

    def test_current_bar_after_regular_close_shows_move_vs_close(self) -> None:
        result = format_universe_enrichment(
            UniverseEnrichment([_after_close_spy()], []), regular_open=False
        )
        assert "-0.13% vs close $766.10" in result
        assert "Day: O $538.00" in result
        assert "Prev close: $759.30" in result

    def test_current_bar_in_regular_session_has_no_vs_close(self) -> None:
        result = format_universe_enrichment(
            UniverseEnrichment([make_snapshot()], []), regular_open=True
        )
        assert "vs close" not in result

    def test_universe_enrichment_in_cycle_context(self) -> None:
        account = StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=account, universe_enrichment=UniverseEnrichment([make_snapshot()], [])
            )
        )
        assert "Your Universe" in ctx
        assert "SPY: $542.31" in ctx

    def test_universe_enrichment_between_clock_and_account(self) -> None:
        account = StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )
        clock = MarketClock(
            timestamp=datetime.now(UTC),
            is_open=True,
            next_open=datetime.now(UTC),
            next_close=datetime.now(UTC),
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=account,
                market_clock=clock,
                universe_enrichment=UniverseEnrichment([make_snapshot()], []),
            )
        )
        clock_pos = ctx.index("Market Clock")
        universe_pos = ctx.index("Your Universe")
        account_pos = ctx.index("## Account")
        assert clock_pos < universe_pos < account_pos

    def test_no_universe_enrichment_no_extra_section(self) -> None:
        account = StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )
        ctx = cycle_prompt(live=LiveCycleState(account=account))
        assert "Your Universe" not in ctx


# ── Market Overview ──────────────────────────────────────────────────


def _make_mover(symbol: str, pct: float) -> MarketMover:
    return MarketMover(
        symbol=symbol,
        percent_change=Decimal(str(pct)),
        change=Decimal(str(pct / 10)),
        price=Decimal("100"),
    )


def _make_active(symbol: str, volume: int) -> ActiveStock:
    return ActiveStock(symbol=symbol, volume=Decimal(str(volume)), trade_count=volume // 100)


class TestFormatMarketOverview:
    def test_stocks_format(self) -> None:
        overview = MarketOverview(
            index_snapshots=[
                make_snapshot("SPY", Decimal("421.50"), Decimal("418.12")),
                make_snapshot("QQQ", Decimal("365.20"), Decimal("361.00")),
            ],
            cross_asset_snapshots=[],
            gainers=[_make_mover("NVDA", 5.2), _make_mover("AAPL", 2.1), _make_mover("META", 1.8)],
            losers=[_make_mover("TSLA", -3.4), _make_mover("NFLX", -2.1)],
            most_active=[
                _make_active("NVDA", 45_000_000),
                _make_active("TSLA", 38_000_000),
                _make_active("AAPL", 32_000_000),
            ],
        )
        result = _format_market_overview(overview)
        assert "SPY: $421.50" in result
        assert "QQQ: $365.20" in result
        assert "today" in result
        assert "Movers:" in result
        assert "NVDA +5.2%" in result
        assert "TSLA -3.4%" in result
        assert "Most active:" in result
        assert "NVDA" in result

    def test_crypto_format(self) -> None:
        overview = MarketOverview(
            index_snapshots=[
                make_snapshot("BTC/USD", Decimal("67250"), Decimal("65700")),
                make_snapshot("ETH/USD", Decimal("3420"), Decimal("3360")),
            ],
            cross_asset_snapshots=[],
            gainers=[],
            losers=[],
            most_active=[],
        )
        result = _format_market_overview(overview)
        assert "BTC/USD:" in result
        assert "ETH/USD:" in result
        assert "Movers:" not in result
        assert "Most active:" not in result

    def test_empty_snapshots_returns_empty(self) -> None:
        overview = MarketOverview(
            index_snapshots=[], cross_asset_snapshots=[], gainers=[], losers=[], most_active=[]
        )
        assert _format_market_overview(overview) == ""

    def test_missing_daily_bar_graceful(self) -> None:
        snap = MarketSnapshot(
            symbol="SPY",
            latest_trade_price=Decimal("421.50"),
            daily_bar=None,
            previous_daily_bar=None,
        )
        overview = MarketOverview(
            index_snapshots=[snap], cross_asset_snapshots=[], gainers=[], losers=[], most_active=[]
        )
        result = _format_market_overview(overview)
        assert "SPY: $421.50" in result
        assert "today" not in result

    def test_missing_previous_bar_shows_range_only(self) -> None:
        snap = MarketSnapshot(
            symbol="SPY",
            latest_trade_price=Decimal("421.50"),
            daily_bar=make_bar("SPY", close=Decimal("421.50")),
            previous_daily_bar=None,
        )
        overview = MarketOverview(
            index_snapshots=[snap], cross_asset_snapshots=[], gainers=[], losers=[], most_active=[]
        )
        result = _format_market_overview(overview)
        assert "SPY: $421.50" in result
        assert "H $" in result
        assert "L $" in result
        assert "today" not in result


def _index_overview(
    *snaps: MarketSnapshot, cross: list[MarketSnapshot] | None = None
) -> MarketOverview:
    return MarketOverview(
        index_snapshots=list(snaps),
        cross_asset_snapshots=cross or [],
        gainers=[],
        losers=[],
        most_active=[],
    )


class TestBroadMarketDailyFraming:
    """A daily bar from outside the live price's regular session is labeled, never 'today'."""

    def test_prior_session_bar_labels_day_and_move_vs_its_close(self) -> None:
        for regular_open in (False, None):
            out = _format_market_overview(
                _index_overview(_monday_premarket_spy()), regular_open=regular_open
            )
            assert (
                "SPY: $759.23 (-0.9% vs Fri close $766.10; Fri +0.9%, H $543.00 / L $537.00)" in out
            )
            assert "today" not in out

    def test_prior_session_bar_without_previous_bar_still_labeled(self) -> None:
        snap = MarketSnapshot(
            symbol="SPY",
            latest_trade_price=Decimal("759.23"),
            daily_bar=make_bar("SPY", close=Decimal("766.10"), timestamp=_FRIDAY_BAR),
        )
        out = _format_market_overview(_index_overview(snap))
        assert "SPY: $759.23 (-0.9% vs Fri close $766.10; Fri H $543.00 / L $537.00)" in out

    def test_current_bar_after_regular_close_shows_move_vs_close(self) -> None:
        out = _format_market_overview(_index_overview(_after_close_spy()), regular_open=False)
        assert "SPY: $765.10 (-0.1% vs close $766.10; today +0.9%, H $543.00 / L $537.00)" in out

    def test_current_bar_in_regular_session_unchanged(self) -> None:
        snap = make_snapshot("SPY", Decimal("542.31"), Decimal("540.12"))
        for regular_open in (True, None):
            out = _format_market_overview(_index_overview(snap), regular_open=regular_open)
            assert "SPY: $542.31 (today +0.4%, H $543.00 / L $537.00)" in out
            assert "vs close" not in out

    def test_crypto_bar_tracks_live_price_despite_closed_stock_clock(self) -> None:
        snap = make_snapshot("BTC/USD", Decimal("67250"), Decimal("65700"))
        out = _format_market_overview(_index_overview(snap), regular_open=False)
        assert "BTC/USD: $67,250.00 (today +2.4%, H $543.00 / L $537.00)" in out

    def test_cross_asset_prior_session(self) -> None:
        gld = make_snapshot(
            "GLD",
            Decimal("215.00"),
            Decimal("214.50"),
            bar_close=Decimal("216.00"),
            bar_timestamp=_FRIDAY_BAR,
        )
        out = _format_market_overview(_index_overview(make_snapshot("SPY"), cross=[gld]))
        assert "GLD $215.00 (-0.5% vs Fri close; Fri +0.7%)" in out

    def test_cross_asset_after_regular_close(self) -> None:
        gld = make_snapshot(
            "GLD", Decimal("215.00"), Decimal("213.50"), bar_close=Decimal("216.00")
        )
        out = _format_market_overview(
            _index_overview(make_snapshot("SPY"), cross=[gld]), regular_open=False
        )
        assert "GLD $215.00 (-0.5% vs close; today +1.2%)" in out

    def test_cross_asset_in_session_stays_bare(self) -> None:
        gld = make_snapshot("GLD", Decimal("215.00"), Decimal("213.50"))
        out = _format_market_overview(
            _index_overview(make_snapshot("SPY"), cross=[gld]), regular_open=True
        )
        assert "GLD $215.00 (+0.7%)" in out

    @staticmethod
    def _screener_overview(*index: MarketSnapshot) -> MarketOverview:
        return MarketOverview(
            index_snapshots=list(index),
            cross_asset_snapshots=[],
            gainers=[_make_mover("NVDA", 5.2)],
            losers=[_make_mover("TSLA", -3.4)],
            most_active=[_make_active("NVDA", 45_000_000)],
        )

    def test_screener_lists_follow_the_stock_index_bar_session(self) -> None:
        # The screener's % change is close vs prior close — the same session as
        # the stock index bar; a crypto index ahead of it in the list is skipped.
        out = _format_market_overview(
            self._screener_overview(make_snapshot("BTC/USD"), _monday_premarket_spy())
        )
        assert "Movers (Fri): Top: NVDA +5.2% | Bottom: TSLA -3.4%" in out
        assert "Most active (Fri): NVDA" in out

    def test_screener_lists_untagged_in_the_current_session(self) -> None:
        out = _format_market_overview(self._screener_overview(make_snapshot("SPY")))
        assert "Movers: Top: NVDA +5.2%" in out
        assert "Most active: NVDA" in out


class TestMarketConditionsInCyclePrompt:
    def _make_account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def test_section_present_when_overview_provided(self) -> None:
        overview = MarketOverview(
            index_snapshots=[make_snapshot("SPY")],
            cross_asset_snapshots=[],
            gainers=[],
            losers=[],
            most_active=[],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account(), market_overview=overview)
        )
        assert "## Broad Market" in ctx
        assert "SPY:" in ctx

    def test_section_absent_when_none(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), market_overview=None))
        assert "Broad Market" not in ctx

    def test_broad_market_precedes_book_cluster(self) -> None:
        overview = MarketOverview(
            index_snapshots=[make_snapshot("SPY")],
            cross_asset_snapshots=[],
            gainers=[_make_mover("NVDA", 5.0)],
            losers=[],
            most_active=[],
        )
        ctx = cycle_prompt(
            "Equity P&L: +$50",
            live=LiveCycleState(account=self._make_account(), market_overview=overview),
        )
        # External-market context precedes the "your book" cluster, where
        # performance now primes decisions ahead of the order journal.
        market_pos = ctx.index("Broad Market")
        perf_pos = ctx.index("Performance So Far")
        journal_pos = ctx.index("Session Order Journal")
        assert market_pos < perf_pos < journal_pos

    def test_cross_asset_snapshots_rendered(self) -> None:
        overview = MarketOverview(
            index_snapshots=[make_snapshot("SPY")],
            cross_asset_snapshots=[
                make_snapshot("GLD", Decimal("215.00"), Decimal("213.50")),
                make_snapshot("IWM", Decimal("215.40"), Decimal("212.80")),
            ],
            gainers=[],
            losers=[],
            most_active=[],
        )
        result = _format_market_overview(overview)
        assert "Cross-asset:" in result
        assert "GLD $215.00" in result
        assert "IWM $215.40" in result


# ── Macro Backdrop ──────────────────────────────────────────────────


class TestMacroBackdropInCyclePrompt:
    def _make_account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def _make_macro(self) -> MacroSnapshot:
        now = datetime(2026, 5, 5, 14, 0, tzinfo=UTC)
        return MacroSnapshot(
            fetched_at=now,
            fed_funds=FedFundsLevel(
                value=Decimal("4.50"),
                last_change_date=datetime(2024, 12, 18, tzinfo=UTC),
            ),
            yield_10y=DailyIndicator(value=Decimal("4.31"), as_of=now),
        )

    def test_section_present_when_macro_provided(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._make_account(), macro_snapshot=self._make_macro())
        )
        assert "Macro Backdrop" in ctx
        assert "Fed funds 4.50%" in ctx

    def test_section_absent_when_none(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), macro_snapshot=None))
        assert "Macro Backdrop" not in ctx

    def test_section_between_market_conditions_and_catalysts(self) -> None:
        overview = MarketOverview(
            index_snapshots=[make_snapshot("SPY")],
            cross_asset_snapshots=[],
            gainers=[],
            losers=[],
            most_active=[],
        )
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("AAPL", "2026-05-10")],
            economic=[],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                market_overview=overview,
                macro_snapshot=self._make_macro(),
                catalysts=catalysts,
            )
        )
        market_pos = ctx.index("Broad Market")
        macro_pos = ctx.index("Macro Backdrop")
        catalysts_pos = ctx.index("Some Upcoming Catalysts")
        assert market_pos < macro_pos < catalysts_pos

    def test_world_headlines_render_within_macro_section(self) -> None:
        from printer.trading.world_news import WorldHeadline

        now = datetime.now(UTC)
        headlines = [
            WorldHeadline(
                published_at=now - timedelta(minutes=5),
                title="Markets rally on Fed signal - CNBC",
            ),
        ]
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(),
                macro_snapshot=self._make_macro(),
                world_headlines=headlines,
            )
        )
        assert "Macro Backdrop" in ctx
        assert "Fed funds 4.50%" in ctx
        assert "Markets rally on Fed signal - CNBC" in ctx
        assert "Recent headlines" in ctx

    def test_section_present_when_only_headlines(self) -> None:
        from printer.trading.world_news import WorldHeadline

        now = datetime.now(UTC)
        headlines = [
            WorldHeadline(published_at=now, title="Headline only - X"),
        ]
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(), macro_snapshot=None, world_headlines=headlines
            )
        )
        assert "Macro Backdrop" in ctx
        assert "Headline only - X" in ctx


# ── Catalysts ───────────────────────────────────────────────────────


def _make_earnings(symbol: str, date: str, eps_est: Decimal | None = None) -> EarningsEvent:
    return EarningsEvent(symbol=symbol, date=date, eps_estimated=eps_est)


def _make_economic(event: str, date: str, impact: str = "High") -> EconomicEvent:
    return EconomicEvent(event=event, date=date, country="US", impact=impact)


# Fixed clock before every fixture date, so timed rows read as upcoming.
_CAL_NOW = datetime(2026, 4, 1, tzinfo=UTC)


class TestFormatCatalysts:
    def test_earnings_with_eps_estimate(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("AAPL", "2026-04-10", Decimal("1.52"))],
            economic=[],
        )
        result = _format_catalysts(catalysts)
        assert "Earnings:" in result
        assert "AAPL Apr 10" in result
        assert "EPS est. 1.52" in result

    def test_earnings_without_eps_estimate(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("MSFT", "2026-04-11")],
            economic=[],
        )
        result = _format_catalysts(catalysts)
        assert "MSFT Apr 11" in result
        assert "EPS" not in result

    def test_economic_events(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[],
            economic=[_make_economic("CPI Release", "2026-04-10", "High")],
        )
        result = _format_catalysts(catalysts)
        assert "Economic:" in result
        assert "- CPI Release Apr 10 (High impact)" in result

    def test_economic_deduplicates_by_datetime(self) -> None:
        # Real FMP shape: one release fans out into sub-metric rows sharing a
        # timestamp (with period suffixes and a general-form parent that can be
        # Medium impact), while distinct releases can share that timestamp too.
        catalysts = UpcomingCatalysts(
            earnings=[],
            economic=[
                _make_economic("Core Inflation Rate MoM (Mar)", "2026-04-10 12:30:00"),
                _make_economic("Inflation Rate MoM (Mar)", "2026-04-10 12:30:00"),
                _make_economic("Inflation Rate YoY (Mar)", "2026-04-10 12:30:00"),
                _make_economic("CPI (Mar)", "2026-04-10 12:30:00", "Medium"),
                _make_economic("CPI s.a (Mar)", "2026-04-10 12:30:00", "Medium"),
                _make_economic("Initial Jobless Claims (Apr/04)", "2026-04-10 12:30:00"),
                _make_economic("Michigan Consumer Sentiment", "2026-04-10 14:00:00"),
            ],
        )
        result = _format_catalysts(catalysts, now=_CAL_NOW)
        # Sub-metric rows collapse into the shortest form their tokens contain.
        assert "- CPI (Mar) Apr 10 12:30 UTC (Medium impact)" in result
        assert "CPI s.a" not in result
        assert "Core Inflation" not in result
        # Aliased base names don't token-contain each other — both render.
        assert "Inflation Rate MoM (Mar)" in result
        assert "Inflation Rate YoY (Mar)" in result
        # A distinct release at the same timestamp survives.
        assert "Initial Jobless Claims (Apr/04) Apr 10 12:30 UTC" in result
        # A different timestamp is its own group.
        assert "Michigan Consumer Sentiment Apr 10 14:00 UTC" in result

    def test_both_earnings_and_economic(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("AAPL", "2026-04-10")],
            economic=[_make_economic("FOMC Minutes", "2026-04-09")],
        )
        result = _format_catalysts(catalysts)
        assert "Earnings:" in result
        assert "Economic:" in result

    def test_empty_catalysts_say_so_explicitly(self) -> None:
        """An empty scan must render, not vanish — a missing section reads to the
        agent as "not fetched", which is a different fact than "none scheduled"."""
        catalysts = UpcomingCatalysts(earnings=[], economic=[])
        assert _format_catalysts(catalysts) == "Nothing scheduled in the next 2 days."

    def test_failed_calendar_renders_its_marker_not_nothing_scheduled(self) -> None:
        marker = "(unavailable this cycle — fetch with tools if needed)"
        earnings = UpcomingCatalysts(earnings=[], economic=[], earnings_unavailable=True)
        economic = UpcomingCatalysts(earnings=[], economic=[], economic_unavailable=True)
        assert _format_catalysts(earnings) == f"Earnings: {marker}"
        assert _format_catalysts(economic) == f"Economic: {marker}"

    def test_held_underlyings_tagged(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("NVDA", "2026-04-10"), _make_earnings("MSFT", "2026-04-11")],
            economic=[],
        )
        result = _format_catalysts(catalysts, frozenset({"NVDA"}))
        assert "NVDA Apr 10 — you hold this" in result
        assert "MSFT Apr 11 — you hold this" not in result

    @pytest.mark.parametrize("listed", ["BRK.B", "BRK-B"])
    def test_held_share_class_tagged_in_either_spelling(self, listed: str) -> None:
        catalysts = UpcomingCatalysts(earnings=[_make_earnings(listed, "2026-04-10")], economic=[])
        held = frozenset({symbol_list_key("BRK.B")})
        assert f"{listed} Apr 10 — you hold this" in _format_catalysts(catalysts, held)

    def test_wake_timing_footer_present(self) -> None:
        catalysts = UpcomingCatalysts(earnings=[_make_earnings("AAPL", "2026-04-10")], economic=[])
        assert "wake_at" in _format_catalysts(catalysts)

    def test_earnings_capped_with_overflow_note(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings(f"SYM{i}", "2026-04-10") for i in range(25)],
            economic=[],
        )
        result = _format_catalysts(catalysts)
        assert "(+5 more)" in result
        assert "SYM19" in result
        assert "SYM20 " not in result

    def test_economic_sorted_ascending(self) -> None:
        # FMP returns descending; a section called "Upcoming" must lead with
        # the nearest event.
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("ZED", "2026-04-12"), _make_earnings("ABL", "2026-04-10")],
            economic=[
                _make_economic("PPI MoM (Mar)", "2026-04-11 12:30:00"),
                _make_economic("CPI (Mar)", "2026-04-10 12:30:00"),
            ],
        )
        result = _format_catalysts(catalysts, now=_CAL_NOW)
        assert result.index("CPI") < result.index("PPI")
        assert result.index("ABL") < result.index("ZED")

    def test_released_economic_shows_actual_and_gates_footer(self) -> None:
        released = _make_economic("Retail Sales MoM (Jul)", "2026-04-01 12:30:00")
        released.actual = Decimal("-0.6")
        released.estimate = Decimal("0.2")
        catalysts = UpcomingCatalysts(earnings=[], economic=[released])
        result = _format_catalysts(catalysts, now=datetime(2026, 4, 1, 20, 0, tzinfo=UTC))
        assert "Recent releases:" in result
        assert "actual -0.6 (est 0.2)" in result
        # Nothing ahead: no scheduling instruction over an empty set.
        assert "wake_at" not in result

    def test_footer_returns_with_any_upcoming_row(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[],
            economic=[
                _make_economic("Retail Sales MoM (Jul)", "2026-04-01 12:30:00"),
                _make_economic("FOMC Minutes", "2026-04-02 18:00:00"),
            ],
        )
        result = _format_catalysts(catalysts, now=datetime(2026, 4, 1, 20, 0, tzinfo=UTC))
        assert "Recent releases:" in result
        assert "Economic:" in result
        assert "wake_at" in result


class TestCatalystsInCyclePrompt:
    def _make_account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="test",
            invested=Decimal("0"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=0,
        )

    def test_section_present_when_catalysts_provided(self) -> None:
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("AAPL", "2026-04-10")],
            economic=[],
        )
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), catalysts=catalysts))
        assert "## Some Upcoming Catalysts" in ctx
        assert "AAPL" in ctx

    def test_section_absent_when_none(self) -> None:
        ctx = cycle_prompt(live=LiveCycleState(account=self._make_account(), catalysts=None))
        assert "Upcoming Catalysts" not in ctx

    def test_section_between_market_conditions_and_order_journal(self) -> None:
        overview = MarketOverview(
            index_snapshots=[make_snapshot("SPY")],
            cross_asset_snapshots=[],
            gainers=[],
            losers=[],
            most_active=[],
        )
        catalysts = UpcomingCatalysts(
            earnings=[_make_earnings("AAPL", "2026-04-10")],
            economic=[],
        )
        ctx = cycle_prompt(
            live=LiveCycleState(
                account=self._make_account(), market_overview=overview, catalysts=catalysts
            )
        )
        market_pos = ctx.index("Broad Market")
        catalyst_pos = ctx.index("Upcoming Catalysts")
        journal_pos = ctx.index("Session Order Journal")
        assert market_pos < catalyst_pos < journal_pos


# ── Multi-timeframe technicals ──────────────────────────────────────────────


def _make_tech(
    symbol: str = "SPY", price: float = 487.32, fetched_at: datetime | None = None
) -> SymbolTechSnapshot:
    """A populated snapshot. price 487.32 sits above EMA9/SMA200, below EMA21/SMA50."""
    d = TechnicalSnapshot(
        symbol=symbol,
        timeframe="1Day",
        price=price,
        sma_20=480.0,
        sma_50=490.0,
        sma_200=460.0,
        ema_9=486.0,
        ema_21=488.0,
        rsi_14=42.0,
        macd_result=None,
        bbands=None,
        atr_14=6.20,
        avg_volume_20=None,
    )
    w = TechnicalSnapshot(
        symbol=symbol,
        timeframe="1Week",
        price=price,
        sma_20=470.0,
        sma_50=None,
        sma_200=None,
        ema_9=None,
        ema_21=None,
        rsi_14=51.0,
        macd_result=None,
        bbands=None,
        atr_14=None,
        avg_volume_20=None,
    )
    h = TechnicalSnapshot(
        symbol=symbol,
        timeframe="1Hour",
        price=price,
        sma_20=None,
        sma_50=None,
        sma_200=None,
        ema_9=None,
        ema_21=486.5,
        rsi_14=48.0,
        macd_result=None,
        bbands=BollingerBands(upper=490.0, middle=487.0, lower=484.0),
        atr_14=None,
        avg_volume_20=None,
    )
    return SymbolTechSnapshot(
        symbol=symbol,
        price=price,
        fetched_at=fetched_at or datetime.now(UTC),
        change_1d=0.003,
        change_1w=-0.021,
        change_1m=-0.008,
        change_3m=0.042,
        high_52w=520.0,
        low_52w=400.0,
        rvol=1.4,
        tech_1h=h,
        tech_1d=d,
        tech_1w=w,
    )


def _tech_position(symbol: str, market_value: str = "1000") -> Position:
    return Position(
        symbol=symbol,
        qty=Decimal("10"),
        side=OrderSide.BUY,
        avg_entry_price=Decimal("100"),
        cost_basis=Decimal("1000"),
        realized_pnl=Decimal("0"),
        current_price=Decimal("110"),
        market_value=Decimal(market_value),
        unrealized_pnl=Decimal("100"),
        unrealized_pnl_pct=Decimal("10.00"),
    )


class TestBroadMarketTech:
    def _overview(self) -> MarketOverview:
        return _index_overview(make_snapshot("SPY"))

    def test_renders_all_timeframe_lines(self) -> None:
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        assert "1d tech: RSI 42" in out
        assert "1w tech: RSI 51" in out
        assert "1h tech: RSI 48" in out
        assert "ATR $6.20" in out
        assert "52w range:" in out

    def test_ma_rendered_as_signed_distances(self) -> None:
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        # 487.32 vs EMA9 486 / EMA21 488 / SMA50 490 / SMA200 460 → signed %.
        assert "EMA9 +0.3%" in out
        assert "EMA21 -0.1%" in out
        assert "SMA50 -0.5%" in out
        assert "SMA200 +5.9%" in out
        assert "above EMA" not in out and "below EMA" not in out  # no prose MA relations

    def test_rsi_has_no_threshold_tag(self) -> None:
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        assert "RSI 42" in out
        assert "(>70)" not in out and "(<30)" not in out

    def test_timestamped_snapshot_preface(self) -> None:
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        assert "Structural snapshot (now)" in out  # fresh fetch reads "now", not "0s ago"
        assert "confirm with live tools" in out

    def test_stale_snapshot_shows_elapsed_age(self) -> None:
        # A cached snapshot served on an early wake surfaces its age instead of "now".
        stale = _make_tech("SPY", fetched_at=datetime.now(UTC) - timedelta(minutes=4))
        out = _format_market_overview(self._overview(), {"SPY": stale})
        assert "Structural snapshot (4m ago)" in out
        assert "(now)" not in out

    def test_relative_volume_rendered_and_defined(self) -> None:
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        assert "vol 1.4x" in out  # rvol token on the 1d line
        assert "vol = prior session vs 20d avg" in out  # terse definition, no over-explaining

    def test_no_preface_or_tech_without_snapshots(self) -> None:
        out = _format_market_overview(self._overview())
        assert "Structural snapshot" not in out
        assert "tech:" not in out
        assert "SPY:" in out  # base overview still renders

    def test_returns_line_excludes_today(self) -> None:
        # The index header already shows "% today"; the returns line is 1w/1m/3m.
        out = _format_market_overview(self._overview(), {"SPY": _make_tech("SPY")})
        assert "returns: 1w -2.1% · 1m -0.8% · 3m +4.2%" in out


class TestPositionRowsHaveNoTech:
    def test_position_rows_stay_tactical(self) -> None:
        # Technicals live in the Held Underlyings section, not on position rows.
        out = _format_positions([_tech_position("AAPL")], None)
        assert "AAPL" in out
        assert "tech:" not in out


class TestHeldUnderlyingsTech:
    def test_renders_one_line_per_underlying(self) -> None:
        out = _format_holdings_tech([_tech_position("AAPL")], {"AAPL": _make_tech("AAPL")})
        assert "AAPL: 1d +0.3% · 1w -2.1% · 1m -0.8%" in out
        assert "RSI 42" in out
        assert "EMA21 -0.1%" in out
        assert "vol 1.4x" in out  # relative volume
        assert "vol = prior session vs 20d avg" in out  # terse definition
        assert "as of now" in out  # fresh fetch reads "now", not "0s ago"

    def test_renders_hourly_segment(self) -> None:
        out = _format_holdings_tech([_tech_position("AAPL")], {"AAPL": _make_tech("AAPL")})
        assert "1h: RSI 48" in out  # hourly tech labeled distinctly from daily
        assert "EMA21 +0.2%" in out  # hourly EMA21 distance (price above hourly EMA21)
        assert "1h: RSI/EMA21 on hourly bars" in out  # preface documents the segment

    def test_no_hourly_segment_when_missing(self) -> None:
        snap = _make_tech("AAPL").model_copy(update={"tech_1h": None})
        out = _format_holdings_tech([_tech_position("AAPL")], {"AAPL": snap})
        line = next(ln for ln in out.splitlines() if ln.startswith("AAPL:"))
        assert "1d" in line  # daily line still renders
        assert "1h:" not in line  # no hourly segment when tech_1h is absent

    def test_no_hourly_label_when_indicators_empty(self) -> None:
        # Hourly snapshot present but with no computable indicators (e.g. a
        # freshly-listed symbol with too few hourly bars) → no dangling "1h:".
        base = _make_tech("AAPL")
        assert base.tech_1h is not None
        empty_h = base.tech_1h.model_copy(update={"rsi_14": None, "ema_21": None})
        snap = base.model_copy(update={"tech_1h": empty_h})
        out = _format_holdings_tech([_tech_position("AAPL")], {"AAPL": snap})
        line = next(ln for ln in out.splitlines() if ln.startswith("AAPL:"))
        assert "1h:" not in line

    def test_stale_underlying_shows_elapsed_age(self) -> None:
        stale = _make_tech("AAPL", fetched_at=datetime.now(UTC) - timedelta(minutes=4))
        out = _format_holdings_tech([_tech_position("AAPL")], {"AAPL": stale})
        assert "as of 4m ago" in out

    def test_options_keyed_by_underlying_symbol(self) -> None:
        out = _format_holdings_tech(
            [_tech_position("SPY270516C00490000")], {"SPY": _make_tech("SPY")}
        )
        assert "SPY: 1d" in out
        assert "underlying" not in out  # plain SYMBOL: prefix

    def test_crypto_underlying(self) -> None:
        out = _format_holdings_tech([_tech_position("BTC/USD")], {"BTC/USD": _make_tech("BTC/USD")})
        assert "BTC/USD: 1d" in out

    def test_empty_without_snapshots(self) -> None:
        assert _format_holdings_tech([_tech_position("AAPL")], None) == ""

    def test_missing_snapshot_is_graceful(self) -> None:
        out = _format_holdings_tech([_tech_position("AAPL")], {"SPY": _make_tech("SPY")})
        assert "AAPL:" not in out  # no snapshot for AAPL → omitted, no error

    def test_shared_underlying_renders_once(self) -> None:
        positions = [
            _tech_position("SPY", market_value="3000"),
            _tech_position("SPY270516C00490000", market_value="2000"),
            _tech_position("SPY270516P00480000", market_value="1000"),
        ]
        out = _format_holdings_tech(positions, {"SPY": _make_tech("SPY")})
        assert out.count("SPY: 1d") == 1
        assert "tech omitted" not in out

    def test_cap_and_truncation_footer(self) -> None:
        positions = [_tech_position(f"SY{i:02d}", market_value=str(1000 - i)) for i in range(16)]
        tech = {f"SY{i:02d}": _make_tech(f"SY{i:02d}") for i in range(16)}
        out = _format_holdings_tech(positions, tech)
        assert out.count(": 1d +0.3%") == 15
        assert "tech omitted for 1 other holding(s)" in out

    def test_excludes_broad_market_indices(self) -> None:
        # A held index (or an option on it) is already shown in Broad Market, so
        # it must not be duplicated here.
        positions = [_tech_position("SPY", market_value="5000"), _tech_position("AAPL", "1000")]
        tech = {"SPY": _make_tech("SPY"), "AAPL": _make_tech("AAPL")}
        out = _format_holdings_tech(positions, tech, exclude={"SPY"})
        assert "AAPL: 1d" in out
        assert "SPY:" not in out
        assert "tech omitted" not in out  # excluded != omitted

    def test_all_holdings_excluded_renders_empty(self) -> None:
        positions = [_tech_position("SPY", market_value="5000")]
        out = _format_holdings_tech(positions, {"SPY": _make_tech("SPY")}, exclude={"SPY"})
        assert out == ""

    def test_omitted_counts_missing_snapshots(self) -> None:
        # A held underlying with no fetched snapshot (e.g. failed fetch) is
        # counted in the footer, not silently dropped.
        positions = [
            _tech_position("AAPL", market_value="2000"),
            _tech_position("NVDA", market_value="1000"),
        ]
        out = _format_holdings_tech(positions, {"AAPL": _make_tech("AAPL")})
        assert "AAPL: 1d" in out
        assert "NVDA" not in out
        assert "tech omitted for 1 other holding(s)" in out


class TestAccountAndRisk:
    def _account(self) -> StrategyAccount:
        return StrategyAccount(
            strategy_name="t",
            invested=Decimal("1000"),
            realized_pnl=Decimal("0"),
            unrealized_pnl=Decimal("0"),
            total_pnl=Decimal("0"),
            position_count=1,
        )

    def test_merges_risk_under_account(self) -> None:
        risk = "- Total Exposure: $1,000 / $5,000 (20%)"
        out = _format_account_and_risk(self._account(), [], risk)
        assert "Invested (cost basis):" in out
        assert "Risk utilization:" in out
        assert "Total Exposure" in out

    def test_account_only_when_no_limits(self) -> None:
        out = _format_account_and_risk(self._account(), [], "")
        assert "Invested (cost basis):" in out
        assert "Risk utilization:" not in out

    def test_invested_names_spreads_only_while_an_option_is_held(self) -> None:
        def held(symbol: str) -> Position:
            return Position(
                symbol=symbol,
                qty=Decimal("1"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("1000"),
                cost_basis=Decimal("1000"),
                realized_pnl=Decimal("0"),
            )

        stock = _format_account_and_risk(self._account(), [held("AAPL")], "")
        assert "Invested (cost basis): $1,000.00" in stock
        option = _format_account_and_risk(self._account(), [held("SPY270115C00600000")], "")
        assert "Invested (cost basis, spreads at max loss): $1,000.00" in option

    def test_header_is_account_and_risk_with_limits(self) -> None:
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._account(), positions=[]),
            risk=BookRisk(risk_limits=RiskLimits(max_exposure=Decimal("5000"))),
        )
        assert "## Account & Risk" in ctx

    def test_header_is_account_when_no_limits(self) -> None:
        # RiskLimits with no numeric caps → no risk-utilization lines → "Account".
        ctx = cycle_prompt(
            live=LiveCycleState(account=self._account(), positions=[]),
            risk=BookRisk(risk_limits=RiskLimits()),
        )
        assert "## Account\n" in ctx
        assert "## Account & Risk" not in ctx

    def test_utilization_floors_usage_and_limit(self) -> None:
        # A loss just under its limit must not read as over it.
        account = self._account().model_copy(update={"realized_pnl": Decimal("-99.70")})
        ctx = cycle_prompt(
            live=LiveCycleState(account=account, positions=[]),
            risk=BookRisk(
                risk_limits=RiskLimits(max_exposure=Decimal("5000.99"), max_loss=Decimal("99.99"))
            ),
        )
        assert "- Total Exposure: $0 / $5,000 (0%)" in ctx
        assert "- Realized Loss: $99 / $99 (100%)" in ctx


def _osnap(occ: str = "SPY260618C00747000", iv: str | None = "0.15") -> OptionSnapshot:
    return OptionSnapshot(
        symbol=occ,
        underlying="SPY",
        expiry=date(2026, 6, 18),
        option_type=OptionType.CALL,
        strike=Decimal("747"),
        implied_volatility=Decimal(iv) if iv is not None else None,
        delta=Decimal("0.50"),
        theta=Decimal("-0.27"),
        gamma=Decimal("0.014"),
        vega=Decimal("0.76"),
        bid_price=Decimal("11.32"),
        ask_price=Decimal("11.38"),
    )


class TestOptionGreeks:
    def test_renders_all_fields(self) -> None:
        out = _format_option_greeks(_osnap())
        assert out is not None
        assert "IV 15.0%" in out
        assert "delta +0.50" in out
        assert "theta -0.27/day" in out
        assert "gamma 0.014" in out
        assert "vega 0.76" in out
        assert "bid/ask $11.32/$11.38" in out

    def test_skips_none_fields(self) -> None:
        out = _format_option_greeks(_osnap(iv=None))
        assert out is not None
        assert "IV" not in out  # IV absent → omitted
        assert "delta +0.50" in out

    def test_all_none_returns_none(self) -> None:
        bare = OptionSnapshot(
            symbol="X",
            underlying="SPY",
            expiry=date(2026, 6, 18),
            option_type=OptionType.CALL,
            strike=Decimal("747"),
        )
        assert _format_option_greeks(bare) is None

    def test_positions_append_greeks_for_option(self) -> None:
        pos = _tech_position("SPY260618C00747000")
        out = _format_positions([pos], None, {"SPY260618C00747000": _osnap()})
        assert "greeks: IV 15.0%" in out

    def test_positions_no_greeks_line_without_snapshot(self) -> None:
        pos = _tech_position("AAPL")
        out = _format_positions([pos], None, {"SPY260618C00747000": _osnap()})
        assert "AAPL" in out
        assert "greeks:" not in out


class TestFormatMacroSnapshotGolden:
    """Pin the exact rendered macro section — the agent reads these bytes."""

    _AS_OF = datetime(2026, 7, 31, tzinfo=UTC)
    _FETCHED = datetime(2026, 8, 1, 14, 30, tzinfo=UTC)

    @classmethod
    def _di(cls, v: str, w: str | None = None, m: str | None = None) -> DailyIndicator:
        return DailyIndicator(
            value=Decimal(v),
            as_of=cls._AS_OF,
            value_1w_ago=Decimal(w) if w else None,
            value_1m_ago=Decimal(m) if m else None,
        )

    def test_full_snapshot_renders_exactly(self) -> None:
        june = datetime(2026, 6, 1, tzinfo=UTC)
        snap = MacroSnapshot(
            fed_funds=FedFundsLevel(
                value=Decimal("4.33"), last_change_date=datetime(2025, 12, 10, tzinfo=UTC)
            ),
            yield_3m=self._di("4.35", "4.30", "4.20"),
            yield_2y=self._di("3.90", "3.95", "4.05"),
            yield_10y=self._di("4.25", "4.20", "4.40"),
            spread_2s10s=self._di("0.35", None, "0.30"),
            spread_3m10y=self._di("-0.10", None, "-0.05"),
            breakeven_10y=self._di("2.30", None, "2.25"),
            hy_oas=self._di("3.12", "3.05", "3.40"),
            ig_oas=self._di("0.95", "0.93", "1.02"),
            vix=self._di("16.5", "14.2", "19.8"),
            usd_broad=self._di("121.3", "120.8", "122.6"),
            cpi_yoy=YoyIndicator(value=Decimal("2.9"), period=june, prior_value=Decimal("3.1")),
            core_pce_yoy=YoyIndicator(
                value=Decimal("2.6"), period=june, prior_value=Decimal("2.7")
            ),
            nfp_mom=MonthlyIndicator(value=Decimal("140"), period=june, prior_value=Decimal("110")),
            unemployment=MonthlyIndicator(
                value=Decimal("4.2"), period=june, prior_value=Decimal("4.1")
            ),
            jobless_claims=WeeklyIndicator(
                value=Decimal("221000"), period=datetime(2026, 7, 25, tzinfo=UTC)
            ),
            oil_wti=self._di("78.40", "76.10", "82.30"),
            nat_gas=self._di("2.85", "2.95", "2.60"),
            fetched_at=self._FETCHED,
        )
        assert format_macro_snapshot(snap) == (
            "Last prints — directional context only; pull tools/news for specifics.\n"
            "Policy: Fed funds 4.33% (held since Dec '25)\n"
            "Yields: 3M 4.35% (as of Jul 31, 1w +5bps, 1m +15bps), "
            "2Y 3.90% (as of Jul 31, 1w -5bps, 1m -15bps), "
            "10Y 4.25% (as of Jul 31, 1w +5bps, 1m -15bps)\n"
            "Curve: 2s10s +35bps (as of Jul 31, 1m +5bps), 3m10y -10bps (as of Jul 31, 1m -5bps)\n"
            "Inflation: Core PCE 2.6% YoY (Jun, prior 2.7%) | CPI 2.9% YoY (Jun, prior 3.1%) | "
            "10y breakeven 2.30% (as of Jul 31, 1m +5bps)\n"
            "Jobs: NFP +140k (Jun, prior +110k) | Unemployment 4.2% (prior 4.1%) | "
            "Initial claims 221k\n"
            "Credit: HY OAS 312bps (as of Jul 31, 1w +7bps, 1m -28bps) | "
            "IG OAS 95bps (as of Jul 31, 1w +2bps, 1m -7bps)\n"
            "Commodities: WTI $78.40 (as of Jul 31, 1w +3.0%, 1m -4.7%) | "
            "NatGas $2.85 (as of Jul 31, 1w -3.4%, 1m +9.6%)\n"
            "Vol: VIX 16.5 (as of Jul 31, 1w +2.3, 1m -3.3)\n"
            "Dollar: USD broad index 121.3 (as of Jul 31, 1w +0.4%, 1m -1.1%)\n"
            "Snapshot fetched 2026-08-01 14:30 UTC."
        )

    def test_missing_year_ago_month_renders_na(self) -> None:
        october = datetime(2026, 10, 1, tzinfo=UTC)
        snap = MacroSnapshot(
            cpi_yoy=YoyIndicator(value=None, period=october, prior_value=Decimal("3.72")),
            core_pce_yoy=YoyIndicator(value=None, period=october),
            fetched_at=self._FETCHED,
        )
        assert format_macro_snapshot(snap) == (
            "Last prints — directional context only; pull tools/news for specifics.\n"
            "Inflation: Core PCE n/a YoY (Oct; Oct '25 not published) | "
            "CPI n/a YoY (Oct, prior 3.7%; Oct '25 not published)\n"
            "Snapshot fetched 2026-08-01 14:30 UTC."
        )

    def test_sparse_snapshot_renders_only_present_sections(self) -> None:
        snap = MacroSnapshot(vix=self._di("22.1"), fetched_at=self._FETCHED)
        assert format_macro_snapshot(snap) == (
            "Last prints — directional context only; pull tools/news for specifics.\n"
            "Vol: VIX 22.1 (as of Jul 31)\n"
            "Snapshot fetched 2026-08-01 14:30 UTC."
        )
