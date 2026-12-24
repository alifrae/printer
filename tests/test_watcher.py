"""Tests for the watcher system — conditional early wake during agent sleep."""

import asyncio
import contextlib
import json
import re
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from printer.agents.role_run import RoleRunResult, RoleRunSpec, RoleTools
from printer.agents.sleep.feed_pollers import FEED_BASELINES
from printer.agents.sleep.feed_streams import FeedStreamManager
from printer.agents.sleep.numeric_triggers import (
    FeedPollTrigger,
    OptimizedWatcher,
    OrderFillTrigger,
    PriceTrigger,
)
from printer.agents.sleep.relevance import EmbeddingGate
from printer.agents.sleep.trigger_eval import StockSessionState
from printer.agents.sleep.watcher import (
    WatcherCheckResult,
    WatcherConfig,
    WatcherSleepSummary,
    WatcherSpec,
    WatcherTriggerContext,
    _build_watcher_user_prompt,
    _next_check_interval,
    _wall_remaining,
    _WatcherSession,
    sleep_with_watcher,
    sleep_without_watcher,
)
from printer.harnesses.base import AgentResult
from printer.harnesses.noop import NoOpHarness
from printer.mcp.run_context import (
    AgentRunContext,
    McpConfig,
    RunContextRegistry,
    StrategyToolFilters,
)
from printer.mcp.tools.meta.advisor import (
    AdvisorOverride,
    AdvisorVerdict,
    PriorVerdict,
    consult_advisor,
    verify_proposed_fire,
)
from printer.support.alerts import NOOP_ALERTS, AlertEvent, AlertManager
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.models import WatcherStatus
from printer.tracking.store import TrackingStore
from printer.trading.models import NewsArticle
from tests.helpers import (
    EMPTY_TRIGGERS_JSON,
    ManualClock,
    NewsFixture,
    clock_datetime,
    harness_mock,
    loopback_socket,
    make_news_article,
    make_services,
    make_settings,
    make_strategy,
    mcp_client_roundtrip,
    production_mcp,
    record_agent_run,
    running_mcp_server,
    seed_watcher_check,
    session_watchers,
    store_clock,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

MCP_HTTP_URL = "http://127.0.0.1:9090/mcp"


async def _watch(
    watcher: WatcherConfig,
    sleep_seconds: float,
    store: TrackingStore,
    stop_requested: asyncio.Event,
    run_context_registry: RunContextRegistry,
    *,
    settings: Any,
    log: Any,
    feed_streams: FeedStreamManager | None = None,
    embedding_gate: EmbeddingGate | None = None,
    alert_manager: AlertManager = NOOP_ALERTS,
    wake: asyncio.Event | None = None,
) -> WatcherTriggerContext | WatcherSleepSummary | None:
    """sleep_with_watcher, its MCP server at MCP_HTTP_URL."""
    return await sleep_with_watcher(
        watcher,
        sleep_seconds,
        make_services(
            store,
            settings,
            run_context_registry=run_context_registry,
            mcp_http_url=MCP_HTTP_URL,
            alert_manager=alert_manager,
            feed_streams=feed_streams,
            embedding_gate=embedding_gate,
        ),
        log=log,
        stop_requested=stop_requested,
        wake=wake,
    )


@pytest.fixture(autouse=True)
def tier_one_stub(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Skip real Alpaca HTTP calls (market clock, quotes) in watcher tests.

    ``sleep_with_watcher`` now requires ``settings`` and opens a
    ``tier_one_clients`` context per call. Without this stub, every test
    pays the 401 round-trip cost and a sub-second ``sleep_seconds`` budget
    can be entirely consumed by the broker construction, yielding
    ``check_number == 0`` (which returns ``None`` instead of a summary).

    Returns the stub so tests can customize it (e.g. the market clock).
    """
    stub = AsyncMock()
    stub.is_stock_market_open = AsyncMock(return_value=True)
    stub.get_quote = AsyncMock(return_value=None)

    # Mirror the real method's regular-hours branch so tests that drive
    # is_stock_market_open keep working.
    async def _tradeable() -> StockSessionState:
        return StockSessionState(await stub.is_stock_market_open(), False, None)

    stub.stock_tradeable_state = AsyncMock(side_effect=_tradeable)

    @contextlib.asynccontextmanager
    async def _stub_cm(_settings: object, _feed_streams: object):  # type: ignore[no-untyped-def]
        yield stub

    monkeypatch.setattr("printer.agents.sleep.watcher.tier_one_clients", _stub_cm)
    return stub


@pytest.fixture(autouse=True)
def no_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optimizer extracts no Tier 1 triggers unless a test patches in its own."""

    async def _empty(**_: object) -> tuple[OptimizedWatcher, str | None]:
        return OptimizedWatcher(), None

    monkeypatch.setattr("printer.agents.sleep.watcher.optimize_watcher", _empty)


@pytest.fixture
def watcher_spec() -> WatcherSpec:
    return WatcherSpec(
        prompt="Wake me if SPY > 505 or any Fed news",
        symbols=["SPY", "AAPL"],
        poll_seconds=120,
        baseline="SPY at 502.30, AAPL at 178.50. No Fed news today.",
    )


@pytest.fixture
def mcp_config() -> McpConfig:
    return McpConfig.for_trading(MCP_HTTP_URL, "test-token")


@pytest.fixture
def run_context_registry() -> RunContextRegistry:
    return RunContextRegistry()


def _make_truth_post(post_id: str, content_text: str) -> object:
    """Build a TruthSocialPost with the common test defaults — timestamp,
    placeholder URL, no media, not a reblog. Use when only id+text matter."""
    from datetime import UTC
    from datetime import datetime as _dt

    from printer.mcp.tools.research.truth_social import TruthSocialPost

    return TruthSocialPost(
        id=post_id,
        created_at=_dt(2025, 5, 22, 18, 30, tzinfo=UTC),
        content_text=content_text,
        url="https://truthsocial.com/...",
        is_reblog=False,
        media_urls=[],
    )


def _fake_tier_one_clients_with_stream(posts: list[object]) -> object:
    """Return a ``tier_one_clients(settings, feed_streams)`` substitute whose
    yielded ``TierOneClients`` exposes a stub ``get_truth_social_stream`` that
    returns ``posts`` regardless of cursor — sufficient for the feed-loop tests
    where the stream's filtering is mocked out and only the candidate list
    matters."""
    from unittest.mock import AsyncMock as _AsyncMock

    from printer.agents.sleep.trigger_eval import TierOneClients

    @contextlib.asynccontextmanager
    async def _cm(_settings: object, _feed_streams: object):  # type: ignore[no-untyped-def]
        stream = _AsyncMock()
        stream.get_posts_since.return_value = posts
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_truth_social_stream.return_value = stream
        clients.is_stock_market_open.return_value = True
        clients.stock_tradeable_state.return_value = StockSessionState(True, False, None)
        yield clients

    return _cm


def _fake_tier_one_clients_with_quote(
    quote: object, stock_state: StockSessionState | None = None
) -> object:
    """``tier_one_clients`` substitute whose quote client always returns *quote*
    and whose stock market reads open (regular hours unless *stock_state* says
    otherwise) — the shape every Tier-1 price-cross test needs. Sibling of
    ``_fake_tier_one_clients_with_stream``."""
    from unittest.mock import AsyncMock as _AsyncMock

    from printer.agents.sleep.trigger_eval import TierOneClients

    @contextlib.asynccontextmanager
    async def _cm(_settings: object, _feed_streams: object):  # type: ignore[no-untyped-def]
        md = _AsyncMock()
        md.get_latest_quote.return_value = quote
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_quote_client.return_value = md
        clients.is_stock_market_open.return_value = True
        clients.stock_tradeable_state.return_value = stock_state or StockSessionState(
            True, False, None
        )
        yield clients

    return _cm


def _btc_price_trigger() -> PriceTrigger:
    """BTC/USD above 70k — crypto so the closed-market check never skips it."""
    return PriceTrigger(
        market="crypto",
        symbol="BTC/USD",
        price_side="mid",
        direction="above",
        threshold=Decimal("70000"),
    )


def _crossing_price_optimizer(trigger: PriceTrigger | None = None) -> object:
    """``optimize_watcher`` substitute yielding *trigger*, by default ``_btc_price_trigger()``."""

    async def _fake(**_: object) -> tuple[object, str | None]:
        return OptimizedWatcher(price_triggers=[trigger or _btc_price_trigger()]), "run-1"

    return _fake


def _crossing_quote() -> object:
    """A BTC/USD quote whose mid sits above ``_btc_price_trigger()``'s threshold."""
    from decimal import Decimal

    from printer.trading.models import Quote

    return Quote(
        symbol="BTC/USD",
        bid_price=Decimal("72100"),
        ask_price=Decimal("72200"),
        bid_size=Decimal("1"),
        ask_size=Decimal("1"),
        timestamp=datetime.now(UTC),
    )


async def _fake_helper_agent_run_row(
    store: TrackingStore,
    run_id: str,
    *,
    status: str = "completed",
    session_id: str = "s1",
    cycle_id: str = "c1",
) -> None:
    """Stand in for the ``agent_runs`` row ``run_role_agent`` would have written.

    Tests that patch ``run_role_agent`` bypass the helper's tracked context
    manager, which means the ``watcher_checks_full`` view's JOIN against
    ``agent_runs`` would otherwise find no matching row.  Call this with the
    same ``run_id`` the watcher passed to ``run_role_agent`` and the
    intended terminal status ("completed" for success, "failed" for an
    unexpected exception escape).
    """
    from printer.tracking._helpers import _now

    now = _now()
    await record_agent_run(
        store,
        run_id=run_id,
        agent_type=AgentRole.WATCHER,
        session_id=session_id,
        cycle_id=cycle_id,
        started_at=now,
        ended_at=now,
        duration_ms=0,
        status=status,
    )


async def _mocked_role_run(
    store: TrackingStore,
    check: WatcherCheckResult,
    *,
    run_id: str,
    session_id: str = "s1",
    cycle_id: str = "c1",
) -> RoleRunResult[WatcherCheckResult]:
    """Build a RoleRunResult for the watcher polling loop, with a real agent_runs row."""
    await _fake_helper_agent_run_row(
        store, run_id, status="completed", session_id=session_id, cycle_id=cycle_id
    )
    return RoleRunResult(parsed=check, run_id=run_id, success=True)


def _previous_summary_from_prompt(user_prompt: str) -> str:
    """Pull the body of the ``## Previous Check`` section out of a built prompt.

    Several `TestSleepWithWatcher` tests mock `run_role_agent` and need to
    inspect what `_build_watcher_user_prompt` baked into the prompt for the
    previous check, since `previous_summary` is no longer a kwarg. The section
    header is either ``## Previous Check`` or ``## Previous Check (recorded ...)``
    depending on whether a timestamp was carried alongside the summary.
    """
    match = re.search(r"## Previous Check(?: \([^)]*\))?\n", user_prompt)
    if match is None:
        return ""
    body = user_prompt[match.end() :]
    return body.rsplit("\n## ", 1)[0].strip()


def _interval_recorder() -> tuple[list[float], Callable[..., float]]:
    """Stand-in for ``_next_check_interval`` that records the real interval per
    poll window and returns 0 so the loop doesn't wait."""
    recorded: list[float] = []

    def spy(poll_seconds: int, consecutive_failures: int, *, capacity_failure: bool) -> float:
        recorded.append(
            _next_check_interval(
                poll_seconds, consecutive_failures, capacity_failure=capacity_failure
            )
        )
        return 0.0

    return recorded, spy


def _rr(check: WatcherCheckResult) -> RoleRunResult[WatcherCheckResult]:
    """Lightweight RoleRunResult wrapper for tests that don't inspect the DB.

    For tests that DO inspect ``watcher_checks_full`` (which JOINs against
    ``agent_runs``) use :func:`_mocked_role_run` instead — that path writes
    the ``agent_runs`` row so the JOIN succeeds.
    """
    import uuid

    return RoleRunResult(parsed=check, run_id=uuid.uuid4().hex, success=True)


def _make_watcher_run_context(
    cycle_id: str = "c1",
    session_id: str = "s1",
    *,
    strategy_name: str = "test",
    market_types: frozenset[MarketType] = frozenset({MarketType.STOCKS}),
) -> AgentRunContext:
    return AgentRunContext(
        cycle_id=cycle_id,
        session_id=session_id,
        strategy_name=strategy_name,
        market_types=market_types,
        read_only=True,
        risk_overrides={},
        unrestricted=False,
        capital_allocation=Decimal("100000"),
        harness=AgentHarnessType.CLAUDE_AGENT_SDK,
        model="opus",
        effort="max",
        role=AgentRole.WATCHER,
        strategy_tools=StrategyToolFilters(),
    )


def _watcher_config(spec: WatcherSpec, **overrides: Any) -> WatcherConfig:
    """A watcher over *spec* on the default run context, whose advisor lets every
    fire stand (a no-op harness); *overrides* replace any field. The optimizer
    harness is a stand-in: ``no_fast_path`` or the test's own patch answers for it."""
    fields: dict[str, Any] = {
        "run_context": _make_watcher_run_context(),
        "harness": AsyncMock(),
        "advisor_harness": NoOpHarness(),
        "optimizer_harness": NoOpHarness(),
        "strategy": make_strategy(),
    }
    return WatcherConfig(spec=spec, **(fields | overrides))


# ── sleep_with_watcher ──────────────────────────────────────────────────────


class TestSleepWithWatcher:
    async def test_no_watcher_simple_sleep(self) -> None:
        """With no watcher, should just sleep and return None."""
        shutdown = asyncio.Event()
        log = MagicMock()

        result = await sleep_without_watcher(
            0.05,
            stop_requested=shutdown,
            wake=None,
            log=log,
        )

        assert result is None

    async def test_trigger_returns_context(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When a watcher check returns triggered, sleep ends early with context."""
        shutdown = asyncio.Event()
        log = MagicMock()

        # Pre-create session for the store
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0
        check_watches: list[WatcherSpec | None] = []

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            run_context = cast(RoleTools, kwargs["tools"]).run_context
            assert isinstance(run_context, AgentRunContext)
            check_watches.append(run_context.watch)
            if call_count >= 2:
                return _rr(
                    WatcherCheckResult(
                        triggered=True,
                        reason="SPY > 505",
                        summary="SPY at $505.20",
                    )
                )
            return _rr(WatcherCheckResult(triggered=False))

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0  # skip real wait between checks

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert result is not None
        assert isinstance(result, WatcherTriggerContext)
        assert "SPY > 505" in result.trigger_reason
        assert "505.20" in result.market_summary
        assert call_count == 2
        assert check_watches == [watcher_spec, watcher_spec]

    async def test_each_check_gets_its_own_url_failure_budget(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A URL that failed three times in one check is fetched again in the
        next; within a check the fourth attempt is still refused. The fetch
        cache stays shared across checks."""
        from unittest.mock import patch

        from fastmcp.exceptions import ToolError

        from printer.mcp.state import UnifiedResources
        from printer.mcp.tools.research.web_fetch import WebFetchClient, fetch_webpage

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        web = AsyncMock(spec=WebFetchClient)
        web.fetch = AsyncMock(side_effect=ToolError("Failed to fetch webpage: HTTP 404"))
        tool_ctx = MagicMock()
        tool_ctx.lifespan_context = UnifiedResources(
            settings=make_settings(),
            tracker=tracking_store,
            virtual_book=tracking_store.virtual_book,
            registry=run_context_registry,
            mcp_http_url=MCP_HTTP_URL,
        )
        errors_per_check: list[list[str]] = []
        caches: list[object] = []

        async def check(*, mcp_config: McpConfig, **_kwargs: object) -> AgentResult:
            run_ctx = run_context_registry.lookup(mcp_config.bearer_token)
            assert run_ctx is not None
            caches.append(run_ctx.fetch_cache)
            errors: list[str] = []
            with patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=run_ctx,
            ):
                for _ in range(4):
                    with pytest.raises(ToolError) as exc:
                        await fetch_webpage("https://dead.example/x", tool_ctx)
                    errors.append(str(exc.value))
            errors_per_check.append(errors)
            fired = len(errors_per_check) == 2
            return AgentResult(
                output="",
                exit_code=0,
                structured_output=WatcherCheckResult(triggered=fired, reason="done"),
            )

        harness = harness_mock()
        harness.run = AsyncMock(side_effect=check)
        watcher_spec.poll_seconds = 0
        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=web),
            patch("printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=None),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=harness),
                60,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        for errors in errors_per_check:
            assert ["HTTP 404" in e for e in errors] == [True, True, True, False]
            assert "already failed 3 times" in errors[3]
        assert web.fetch.await_count == 6
        assert caches[0] is caches[1]

    @pytest.mark.parametrize(
        ("poll", "checks", "market_open", "plan", "override_at"),
        [
            pytest.param(1800, 8, True, OptimizedWatcher(), 6, id="fomc"),
            pytest.param(3600, 17, True, OptimizedWatcher(), None, id="multiday"),
            pytest.param(1800, 3, False, OptimizedWatcher(), None, id="weekend-closed"),
            pytest.param(
                600,
                3,
                True,
                OptimizedWatcher(order_fill_triggers=[OrderFillTrigger()]),
                None,
                id="covered",
            ),
        ],
    )
    async def test_checks_run_at_requested_poll(
        self,
        poll: int,
        checks: int,
        market_open: bool,
        plan: OptimizedWatcher,
        override_at: int | None,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
        tier_one_stub: AsyncMock,
    ) -> None:
        """Every judgment check comes due at the agent's poll_seconds — quiet
        checks, a closed market and fast-path coverage leave it untouched."""
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        tier_one_stub.is_stock_market_open.return_value = market_open
        intervals, interval_spy = _interval_recorder()

        call_count = 0

        async def mock_check(**_: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            if call_count in (override_at, checks):
                return _rr(WatcherCheckResult(triggered=True, reason="fired", summary="moved"))
            return _rr(WatcherCheckResult(triggered=False, summary="quiet"))

        async def fake_verify(**_: object) -> AdvisorOverride | None:
            return AdvisorOverride("baseline unchanged") if call_count == override_at else None

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", return_value=(plan, "run-1")),
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=fake_verify),
            patch("printer.agents.sleep.watcher._next_check_interval", side_effect=interval_spy),
        ):
            result = await _watch(
                _watcher_config(
                    spec=watcher_spec.model_copy(update={"poll_seconds": poll}),
                    advisor_harness=AsyncMock(),
                ),
                60,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert intervals == [float(poll)] * checks

    async def test_failed_check_still_shortens_interval(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A failed check retries sooner than the agent's poll — the one
        remaining shortener."""
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        intervals, interval_spy = _interval_recorder()

        call_count = 0

        async def mock_check(**_: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _rr(WatcherCheckResult(triggered=False, error="SDK outage"))
            return _rr(WatcherCheckResult(triggered=True, reason="fired", summary="moved"))

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._next_check_interval", side_effect=interval_spy),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec.model_copy(update={"poll_seconds": 3600})),
                60,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert intervals == [3600.0, 300.0]

    async def test_tier1_coverage_reaches_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A plan with triggers and no residual conditions reports the watch as
        covered; residual conditions or an empty plan don't."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import OrderTerminalTrigger

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        cases = [
            (OptimizedWatcher(order_fill_triggers=[OrderFillTrigger()]), True),
            (OptimizedWatcher(order_terminal_triggers=[OrderTerminalTrigger()]), True),
            (
                OptimizedWatcher(
                    order_fill_triggers=[OrderFillTrigger()],
                    residual_conditions=["major escalation headlines"],
                ),
                False,
            ),
            # Nothing extracted — the LLM tier carries the whole watch.
            (OptimizedWatcher(), False),
        ]
        for plan, expected in cases:
            with patch(
                "printer.agents.sleep.watcher.optimize_watcher", return_value=(plan, "run-1")
            ):
                result = await _watch(
                    _watcher_config(spec=watcher_spec),
                    # Too short for a check: the summary comes from the plan alone.
                    0.05,
                    tracking_store,
                    asyncio.Event(),
                    run_context_registry,
                    settings=make_settings(),
                    log=MagicMock(),
                )
            assert isinstance(result, WatcherSleepSummary)
            assert result.tier1_covers_prompt == expected

    async def test_shutdown_returns_none(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Shutdown event should cause clean exit with None."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            shutdown.set()
            return _rr(WatcherCheckResult(triggered=False))

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0  # skip real wait between checks

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert result is None

    async def test_check_timeout_continues_loop(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A hanging check should be cancelled and the loop should continue."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Simulate a hanging check
                await asyncio.sleep(999)
            # Second call triggers to end the test
            return _rr(WatcherCheckResult(triggered=True, reason="done", summary="done"))

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0  # skip real wait between checks

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._CHECK_TIMEOUT", 0.05),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert call_count >= 2
        assert result is not None

    async def test_checks_are_logged_to_store(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Each watcher check should create a watcher_checks record."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            run_id = str(kwargs["run_id"])
            if call_count >= 3:
                return await _mocked_role_run(
                    tracking_store,
                    WatcherCheckResult(triggered=True, reason="done", summary="triggered"),
                    run_id=run_id,
                )
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary=f"check {call_count}"),
                run_id=run_id,
            )

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0  # skip real wait between checks

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert result is not None
        # Find the watcher ID from the store
        all_watchers = await session_watchers(tracking_store, "s1")
        assert len(all_watchers) == 1
        watcher_id = str(all_watchers[0]["id"])
        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert len(checks) == 3
        assert checks[0]["check_number"] == 1
        assert checks[2]["triggered"] is True

    async def test_deadline_enforcement(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """With a very short sleep, the loop exits cleanly with a zero-check summary."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        from unittest.mock import patch

        # sleep_seconds shorter than _MIN_REMAINING_FOR_CHECK → no checks run
        with patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 999.0):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                0.1,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        # Armed-but-never-polled must be reportable, not silent.
        assert isinstance(result, WatcherSleepSummary)
        assert result.never_checked

    async def _sleep_on_virtual_clock(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
        *,
        sleep_seconds: float,
        wake_after: float | None = None,
    ) -> tuple[WatcherTriggerContext | WatcherSleepSummary | None, float]:
        """A watched sleep whose waits advance a virtual wall clock, with no LLM
        check due. Returns the result and the virtual seconds slept; a manual
        wake lands once *wake_after* virtual seconds have passed."""
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        start = datetime.now(UTC)
        clock = ManualClock(start)
        wake = asyncio.Event()

        async def advance(*_events: asyncio.Event, timeout: float) -> None:
            clock.advance(timeout)
            if wake_after is not None and (clock.now - start).total_seconds() >= wake_after:
                wake.set()

        watcher_spec.poll_seconds = 3600
        with (
            patch("printer.agents.sleep.watcher.datetime", clock_datetime(clock)),
            patch("printer.agents.sleep.watcher._wait_any_event", advance),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                sleep_seconds,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                wake=wake,
            )
        return result, (clock.now - start).total_seconds()

    async def test_watched_sleep_runs_to_its_deadline(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """The pre-check margin stops a check from starting late, not the sleep:
        an 85s sleep sliced at 60s must not end with 25s still to go."""
        result, slept = await self._sleep_on_virtual_clock(
            watcher_spec, tracking_store, run_context_registry, sleep_seconds=85
        )
        assert isinstance(result, WatcherSleepSummary)
        assert slept == pytest.approx(85)

    async def test_wake_in_the_last_check_margin_still_wakes(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Wakes keep being watched for after the last check could have started."""
        result, slept = await self._sleep_on_virtual_clock(
            watcher_spec, tracking_store, run_context_registry, sleep_seconds=85, wake_after=70
        )
        assert isinstance(result, WatcherTriggerContext)
        assert result.trigger_reason == "Manual wake requested"
        assert slept == pytest.approx(85)

    async def test_wake_event_no_watcher(self) -> None:
        """Wake event during simple sleep returns manual trigger context."""
        shutdown = asyncio.Event()
        wake = asyncio.Event()
        log = MagicMock()

        # Set wake immediately — should return before timeout
        wake.set()

        result = await sleep_without_watcher(
            60,
            stop_requested=shutdown,
            wake=wake,
            log=log,
        )

        assert isinstance(result, WatcherTriggerContext)
        assert result.trigger_reason == "Manual wake requested"
        assert result.watcher_label == "manual"
        # Wake event should be cleared
        assert not wake.is_set()

    async def test_no_watcher_wall_clock_deadline(self) -> None:
        """No-watcher path exits when wall-clock deadline passes."""
        shutdown = asyncio.Event()
        log = MagicMock()

        # Very short sleep — completes via wall clock check
        result = await sleep_without_watcher(
            0.1,
            stop_requested=shutdown,
            wake=None,
            log=log,
        )

        assert result is None

    async def test_no_watcher_manual_wake_during_chunked_sleep(self) -> None:
        """Manual wake is detected within a chunk of the no-watcher sleep loop."""
        shutdown = asyncio.Event()
        wake = asyncio.Event()
        log = MagicMock()

        async def set_wake_soon() -> None:
            await asyncio.sleep(0.05)
            wake.set()

        task = asyncio.create_task(set_wake_soon())

        result = await sleep_without_watcher(
            60,
            stop_requested=shutdown,
            wake=wake,
            log=log,
        )

        assert isinstance(result, WatcherTriggerContext)
        assert result.trigger_reason == "Manual wake requested"
        task.cancel()

    async def test_wall_remaining_returns_zero_for_past_deadline(self) -> None:
        """_wall_remaining returns 0 when deadline is in the past."""
        from datetime import UTC, datetime, timedelta

        past = datetime.now(UTC) - timedelta(seconds=10)
        assert _wall_remaining(past) == 0.0

    async def test_timeout_logs_check(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When a check times out, it should still be logged in the DB."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def slow_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            try:
                await asyncio.Event().wait()  # until the check timeout cancels it
            except asyncio.CancelledError:
                # Leave a cancelled agent_runs row the way the helper does on its
                # way out, so save_watcher_check_extras lands on a row the
                # watcher_checks_full view can join. Written after the cancel, so
                # DB latency can't race the patched 50ms timeout.
                from printer.tracking._helpers import _now

                now = _now()
                await record_agent_run(
                    tracking_store,
                    run_id=str(kwargs["run_id"]),
                    agent_type=AgentRole.WATCHER,
                    session_id="s1",
                    cycle_id="c1",
                    started_at=now,
                    ended_at=now,
                    duration_ms=0,
                    status="cancelled",
                )
                shutdown.set()
                raise
            raise AssertionError("the check only ends by timing out")

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=slow_check),
            patch("printer.agents.sleep.watcher._CHECK_TIMEOUT", 0.05),
        ):
            await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert call_count == 1
        # Check that the timed-out check is logged
        all_watchers = await session_watchers(tracking_store, "s1")
        watcher_id = str(all_watchers[0]["id"])
        checks = await tracking_store.get_watcher_checks(watcher_id)
        [timeout_check] = [c for c in checks if c["summary"] == "timeout"]
        assert timeout_check["error"] == "timeout"

    async def test_cross_check_summary_propagation(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Previous check's summary should be passed to the next check."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        received_summaries: list[str] = []
        call_count = 0

        async def track_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            received_summaries.append(
                _previous_summary_from_prompt(cast(RoleRunSpec[Any], kwargs["spec"]).user_prompt)
            )
            if call_count >= 3:
                return _rr(WatcherCheckResult(triggered=True, reason="done", summary="final"))
            return _rr(
                WatcherCheckResult(triggered=False, summary=f"summary from check {call_count}")
            )

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=track_check):
            await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert len(received_summaries) == 3
        # First check has no previous summary
        assert received_summaries[0] == ""
        # Second check gets summary from check 1
        assert received_summaries[1] == "summary from check 1"
        # Third check gets summary from check 2
        assert received_summaries[2] == "summary from check 2"

    async def test_initial_summary_seeds_first_check(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """initial_summary should be passed as previous_summary to the first check."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        received_summaries: list[str] = []

        async def track_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            received_summaries.append(
                _previous_summary_from_prompt(cast(RoleRunSpec[Any], kwargs["spec"]).user_prompt)
            )
            return _rr(WatcherCheckResult(triggered=True, reason="done", summary="final"))

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=track_check):
            await _watch(
                _watcher_config(
                    spec=watcher_spec, harness=mock_harness, initial_summary="prior watcher context"
                ),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert len(received_summaries) == 1
        assert received_summaries[0] == "prior watcher context"

    async def test_empty_summary_preserves_previous(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When a check returns empty summary, previous non-empty summary carries forward."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        received_summaries: list[str] = []
        call_count = 0

        async def track_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            received_summaries.append(
                _previous_summary_from_prompt(cast(RoleRunSpec[Any], kwargs["spec"]).user_prompt)
            )
            if call_count == 1:
                return _rr(WatcherCheckResult(triggered=False, summary="SPY at $500"))
            if call_count == 2:
                # Empty summary — should NOT overwrite the previous one
                return _rr(WatcherCheckResult(triggered=False, summary=""))
            return _rr(WatcherCheckResult(triggered=True, reason="done", summary="final"))

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=track_check):
            await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert len(received_summaries) == 3
        assert received_summaries[0] == ""
        assert received_summaries[1] == "SPY at $500"
        # Check 2 returned empty summary — check 3 should still see check 1's summary
        assert received_summaries[2] == "SPY at $500"

    async def test_timeout_preserves_last_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When a check times out, last_summary from prior check carries forward."""
        shutdown = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        received_summaries: list[str] = []
        call_count = 0

        async def track_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            received_summaries.append(
                _previous_summary_from_prompt(cast(RoleRunSpec[Any], kwargs["spec"]).user_prompt)
            )
            if call_count == 1:
                return _rr(WatcherCheckResult(triggered=False, summary="initial state"))
            if call_count == 2:
                # Simulate a hanging check that will be cancelled by timeout
                await asyncio.sleep(999)
            return _rr(WatcherCheckResult(triggered=True, reason="done", summary="done"))

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=track_check),
            patch("printer.agents.sleep.watcher._CHECK_TIMEOUT", 0.05),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert result is not None
        assert len(received_summaries) == 3
        assert received_summaries[0] == ""
        assert received_summaries[1] == "initial state"
        # Check 2 timed out — check 3 should still see check 1's summary
        assert received_summaries[2] == "initial state"

    async def test_wake_event_with_watcher(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Wake event during watcher sleep returns manual trigger context."""
        shutdown = asyncio.Event()
        wake = asyncio.Event()
        log = MagicMock()
        mock_harness = harness_mock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        # Set wake before entering sleep
        wake.set()

        result = await _watch(
            _watcher_config(spec=watcher_spec, harness=mock_harness),
            60,
            tracking_store,
            shutdown,
            run_context_registry,
            settings=make_settings(),
            log=log,
            wake=wake,
        )

        assert isinstance(result, WatcherTriggerContext)
        assert result.trigger_reason == "Manual wake requested"
        assert not wake.is_set()

    async def test_non_expected_exception_records_error_and_continues(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A non-EXPECTED_AGENT_ERRORS exception in a check must not kill the loop.

        ``run_role_agent`` only catches ``OSError``/``TimeoutError``/``RuntimeError``;
        anything else (e.g. ``ValueError``) would propagate past the watcher
        loop without the dedicated ``except Exception`` arm.  Regression test
        for the deleted ``TestCheckOnceErrorHandling::test_unexpected_error``.
        """
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            run_id = str(kwargs["run_id"])
            if call_count == 1:
                # Mimic the helper's agent_run context-manager exit on
                # BaseException: the row exists (status=failed) when ValueError fires.
                await _fake_helper_agent_run_row(tracking_store, run_id, status="failed")
                raise ValueError("boom")
            shutdown.set()
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="quiet"),
                run_id=run_id,
            )

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        # Loop kept polling past the first ValueError
        assert call_count >= 2
        # First check recorded with error="boom" and status="error"
        all_watchers = await session_watchers(tracking_store, "s1")
        watcher_id = str(all_watchers[0]["id"])
        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert any(c["error"] and "boom" in c["error"] and c["triggered"] is False for c in checks)

    async def test_helper_returns_parsed_none_with_error_records_error_check(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When ``run_role_agent`` returns ``RoleRunResult(parsed=None, error=...)``
        (e.g. the harness raised an EXPECTED_AGENT_ERROR), the watcher synthesizes
        a non-triggered result with the error attached, persists watcher_checks
        with ``error`` populated, and overwrites ``agent_runs.status='error'``."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            run_id = str(kwargs["run_id"])
            # Mirror what the real helper does for EXPECTED errors: write the
            # agent_runs row (status=failed), then return parsed=None + error.
            await _fake_helper_agent_run_row(tracking_store, run_id, status="failed")
            if call_count == 1:
                return RoleRunResult(
                    parsed=None,
                    run_id=run_id,
                    success=False,
                    error="connection refused",
                )
            shutdown.set()
            return RoleRunResult(parsed=None, run_id=run_id, success=False, error="still broken")

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        all_watchers = await session_watchers(tracking_store, "s1")
        watcher_id = str(all_watchers[0]["id"])
        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert len(checks) >= 1
        first = checks[0]
        assert first["error"] == "connection refused"
        assert first["triggered"] is False
        # agent_runs row was overwritten to semantic 'error' status.
        run = await tracking_store.get_agent_run(str(first["id"]))
        assert run is not None
        assert run["status"] == "error"

    async def test_no_trigger_returns_sleep_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When watcher runs checks but never triggers, returns WatcherSleepSummary."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="all quiet"),
                run_id=str(kwargs["run_id"]),
            )

        mock_harness = harness_mock()
        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, harness=mock_harness),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.check_count > 0
        assert result.symbols == ["SPY", "AAPL"]
        assert result.duration_seconds >= 0
        assert result.vetoed_fires == []

    async def test_window_shorter_than_poll_returns_zero_check_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A window that ends before the first check comes due still returns a summary.

        The next-cycle prompt must distinguish armed-but-never-polled from
        having armed no watcher at all — and the blind-watcher alert is for
        attempted checks that failed, not for a poll that never came due.
        """
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="all quiet"),
                run_id=str(kwargs["run_id"]),
            )

        watcher_spec.poll_seconds = 120  # far beyond the 1s window
        mock_alert = MagicMock()

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                1,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                alert_manager=mock_alert,
            )

        assert call_count == 0
        assert isinstance(result, WatcherSleepSummary)
        assert result.never_checked
        assert not result.no_checks_completed
        assert result.check_count == 0
        assert result.poll_seconds == 120
        assert result.fast_path_watches == []
        mock_alert.send_nowait.assert_not_called()

    async def test_vetoed_fire_surfaces_in_sleep_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """An advisor-overridden proposal reaches the no-fire summary."""
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            check = (
                WatcherCheckResult(triggered=True, reason="SPY > 505", summary="SPY at 505.2")
                if call_count == 1
                else WatcherCheckResult(triggered=False, summary="quiet")
            )
            return await _mocked_role_run(tracking_store, check, run_id=str(kwargs["run_id"]))

        async def fake_verify(**_: object) -> AdvisorOverride | None:
            return AdvisorOverride("stale quote, not a real cross")

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=fake_verify),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherSleepSummary)
        assert len(result.vetoed_fires) == 1
        assert result.vetoed_fires[0].proposed == "SPY > 505"
        assert result.vetoed_fires[0].override == "stale quote, not a real cross"

    async def test_consecutive_check_failures_alert(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Three consecutive check failures should fire a warning alert."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            if call_count >= 4:
                shutdown.set()
            return _rr(WatcherCheckResult(triggered=False, error="SDK outage"))

        mock_harness = harness_mock()
        mock_alert = MagicMock()
        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check):
            await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    harness=mock_harness,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
                alert_manager=mock_alert,
            )

        assert call_count >= 3
        # Alert should have been called at check 3
        mock_alert.send_nowait.assert_called()
        call_args = mock_alert.send_nowait.call_args
        from printer.support.alerts import AlertEvent

        assert call_args.args[0] == AlertEvent.WATCHER_CHECKS_FAILING
        assert call_args.kwargs["severity"] == "warning"
        assert call_args.kwargs["strategy"] == "test-strat"

    async def test_all_checks_failed_summary_reports_no_completions(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A window where every check errored must not read as a quiet window."""
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, error="rate_limit mid-stream"),
                run_id=str(kwargs["run_id"]),
            )

        watcher_spec.poll_seconds = 0
        mock_alert = MagicMock()

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                alert_manager=mock_alert,
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.check_count > 0
        assert result.error_count == result.check_count
        assert result.last_success_at is None
        assert result.no_checks_completed

        # Both alerts must be able to land: they share a session, so a shared
        # AlertEvent would put them in one cooldown bucket and the in-loop
        # alert — which fires first — would suppress the fuller message.
        from printer.support.alerts import AlertEvent

        events = {c.args[0] for c in mock_alert.send_nowait.call_args_list}
        assert AlertEvent.WATCHER_RAN_BLIND in events
        if result.check_count >= 3:
            assert AlertEvent.WATCHER_CHECKS_FAILING in events

    async def test_final_check_timeout_is_still_tallied(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A timeout that exhausts the window counts — it leaves the agent just as blind.

        The timeout branch leaves the loop, and a 300s timeout usually burns
        whatever is left of the window, so this is the common shape for the
        last check of a sleep.
        """
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            raise TimeoutError

        watcher_spec.poll_seconds = 0
        mock_alert = MagicMock()

        from unittest.mock import patch

        # _MIN_REMAINING_FOR_CHECK above the window: the post-timeout check
        # always finds the window exhausted and breaks.
        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch("printer.agents.sleep.watcher._CHECK_TIMEOUT", 0.05),
        ):
            result = await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                1,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                alert_manager=mock_alert,
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.check_count > 0
        # Every attempted check timed out — none of them are quiet checks.
        assert result.error_count == result.check_count
        assert result.last_success_at is None
        titles = [c.args[1] for c in mock_alert.send_nowait.call_args_list]
        assert "Watcher Expired Without a Completed Check" in titles

    async def test_blind_watcher_alerts_below_the_consecutive_threshold(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A watcher that expires blind alerts without reaching 3 failures in a row."""
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        # Each check burns 0.4s of the 2s window, so the deadline caps the run at
        # two checks — under the >=3 consecutive-failure threshold — and a slow
        # machine can only lower that count, never raise it.
        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.4)
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, error="SDK outage"),
                run_id=str(kwargs["run_id"]),
            )

        watcher_spec.poll_seconds = 0
        mock_alert = MagicMock()

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 1.2),
        ):
            await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                alert_manager=mock_alert,
            )

        assert 0 < call_count < 3
        from printer.support.alerts import AlertEvent

        calls = mock_alert.send_nowait.call_args_list
        titles = [c.args[1] for c in calls]
        # The consecutive-failure alert never fired — this one is the only signal.
        assert "Consecutive Watcher Check Failures" not in titles
        blind = next(c for c in calls if c.args[1] == "Watcher Expired Without a Completed Check")
        # Its own event: sharing WATCHER_CHECKS_FAILING would let the in-loop
        # alert's cooldown swallow this one on any window with 3+ failures.
        assert blind.args[0] == AlertEvent.WATCHER_RAN_BLIND
        assert f"{call_count} check" in blind.args[2]
        assert "none completed" in blind.args[2]
        assert "SDK outage" in blind.args[2]

    async def test_mixed_window_records_partial_failures_and_last_success(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A window with some completed checks reports the tally and the last success."""
        shutdown = asyncio.Event()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            call_count += 1
            check = (
                WatcherCheckResult(triggered=False, error="SDK outage")
                if call_count == 1
                else WatcherCheckResult(triggered=False, summary="all quiet")
            )
            return await _mocked_role_run(tracking_store, check, run_id=str(kwargs["run_id"]))

        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        # Room to spare at the deadline: a check cut short there would time out.
        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.5),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.error_count == 1
        assert result.check_count > result.error_count
        assert result.last_success_at is not None

    async def test_consecutive_check_failures_reset_on_success(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Successful check resets counter — no alert for 2 fail + 1 ok + 2 fail."""
        shutdown = asyncio.Event()
        log = MagicMock()

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        call_count = 0
        # Pattern: fail, fail, success, fail, fail, then stop
        responses = [
            WatcherCheckResult(triggered=False, error="err"),
            WatcherCheckResult(triggered=False, error="err"),
            WatcherCheckResult(triggered=False, summary="ok"),
            WatcherCheckResult(triggered=False, error="err"),
            WatcherCheckResult(triggered=False, error="err"),
        ]

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal call_count
            idx = min(call_count, len(responses) - 1)
            call_count += 1
            if call_count >= len(responses):
                shutdown.set()
            return _rr(responses[idx])

        mock_harness = harness_mock()
        mock_alert = MagicMock()
        watcher_spec.poll_seconds = 0

        from unittest.mock import patch

        with patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check):
            await _watch(
                _watcher_config(
                    spec=watcher_spec,
                    harness=mock_harness,
                    run_context=_make_watcher_run_context(strategy_name="test-strat"),
                ),
                60,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
                alert_manager=mock_alert,
            )

        # Counter never reached 3 in a row — no alert
        mock_alert.send_nowait.assert_not_called()

    async def test_check_failures_leave_the_cycle_failure_warning_its_own_cooldown(
        self, tracking_store: TrackingStore
    ) -> None:
        """One provider outage fails a session's watcher checks and then its cycles:
        the watcher's warning must not silence the session's cycle warning."""
        from printer.core.orchestrator import _CycleOutcomeTracker

        alerts = AlertManager("https://hooks.slack.com/services/T/B/X")
        dispatch = AsyncMock()
        session = _watcher_session(tracking_store, alert_manager=alerts)
        store = MagicMock()
        store.set_streak_starts = AsyncMock()
        cycles = _CycleOutcomeTracker(
            settings=make_settings(),
            store=store,
            strategy_name="test-strat",
            session_id=session.config.session_id,
            alert_manager=alerts,
            log=MagicMock(),
        )
        failed = AgentResult(output="", exit_code=1, error="overloaded")

        with patch.object(alerts, "_dispatch", dispatch):
            for _ in range(3):
                session._tally_check(WatcherCheckResult(error="overloaded"), capacity_failure=False)
            await asyncio.sleep(0)
            for _ in range(3):
                await cycles.record(failed, None, is_throttled=False, attempts_since_report=1)
            await alerts.close()

        titles = [c.args[0] for c in dispatch.call_args_list]
        assert titles == ["Consecutive Watcher Check Failures", "Consecutive Cycle Failures"]


# ── Carried-over poll clock (restart resume) ─────────────────────────────────


class TestPollAnchor:
    """A restart mid-sleep must not reset the LLM poll countdown to zero."""

    async def _run(
        self,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
        *,
        poll_anchor: datetime | None,
    ) -> int:
        """Sleep briefly with a 1h poll interval; return how many checks ran."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        spec = WatcherSpec(
            prompt="Wake me if SPY > 505",
            symbols=["SPY"],
            poll_seconds=3600,
            baseline="SPY at 502.30",
        )

        checks = 0

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal checks
            checks += 1
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="quiet"),
                run_id=str(kwargs["run_id"]),
            )

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            await _watch(
                _watcher_config(spec=spec, poll_anchor=poll_anchor),
                0.5,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )
        return checks

    async def test_elapsed_interval_checks_immediately(
        self, tracking_store: TrackingStore, run_context_registry: RunContextRegistry
    ) -> None:
        """A poll interval that came due during the downtime runs at once."""
        anchor = datetime.now(UTC) - timedelta(seconds=3700)
        assert await self._run(tracking_store, run_context_registry, poll_anchor=anchor) == 1

    async def test_without_anchor_the_countdown_restarts(
        self, tracking_store: TrackingStore, run_context_registry: RunContextRegistry
    ) -> None:
        """Regression: the pre-fix behavior — a fresh countdown, so no check."""
        assert await self._run(tracking_store, run_context_registry, poll_anchor=None) == 0

    async def test_interval_not_yet_due_still_waits(
        self, tracking_store: TrackingStore, run_context_registry: RunContextRegistry
    ) -> None:
        """A carried-over clock only fires early when the interval actually elapsed."""
        anchor = datetime.now(UTC) - timedelta(seconds=60)
        assert await self._run(tracking_store, run_context_registry, poll_anchor=anchor) == 0


# ── Tier 1 integration ───────────────────────────────────────────────────────


class TestSleepWithWatcherTier1:
    """End-to-end: optimizer → sleep_with_watcher → Tier 1 fire → WatcherTriggerContext."""

    async def test_order_fill_trigger_fires_via_tier1(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        from datetime import timedelta
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import OptimizedWatcher, OrderFillTrigger

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return OptimizedWatcher(order_fill_triggers=[OrderFillTrigger()]), "run-1"

        # Future-stamped so the fill is strictly > wall_start (captured inside sleep_with_watcher).
        fill_ts = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        await tracking_store._conn.execute(
            "INSERT INTO fill_events (id, session_id, order_id, symbol, side, "
            "fill_qty, fill_price, total_filled_qty, total_qty, order_type, "
            "limit_price, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "fill-1",
                "s1",
                "order-1",
                "SPY",
                "buy",
                "10",
                "500",
                "10",
                "10",
                "market",
                None,
                fill_ts,
            ),
        )
        await tracking_store._conn.commit()

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "Order fill" in result.trigger_reason
        assert "SPY" in result.trigger_reason

    async def test_order_terminal_trigger_fires_via_tier1(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        from datetime import timedelta
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import OptimizedWatcher, OrderTerminalTrigger

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return OptimizedWatcher(
                order_terminal_triggers=[OrderTerminalTrigger(symbol="ADBE")]
            ), "run-1"

        await tracking_store.record_session_order(
            order_id="order-1",
            client_order_id="ptr-s1-order-1",
            session_id="s1",
            strategy_name="test",
            symbol="ADBE",
            side="sell",
            qty=Decimal("5"),
            status="pending_cancel",
        )
        # Future-stamped so the transition is strictly > wall_start (captured
        # inside sleep_with_watcher).
        with store_clock(datetime.now(UTC) + timedelta(hours=1)):
            await tracking_store.update_session_order("order-1", status="canceled")

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "final status" in result.trigger_reason
        assert "ADBE" in result.trigger_reason
        assert "canceled" in result.trigger_reason

    async def test_price_trigger_fires_via_tier1(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        with (
            patch(
                "printer.agents.sleep.watcher.optimize_watcher",
                side_effect=_crossing_price_optimizer(),
            ),
            patch(
                "printer.agents.sleep.watcher.tier_one_clients",
                _fake_tier_one_clients_with_quote(_crossing_quote()),
            ),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),  # truthy → tier_one_clients gets called
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "BTC/USD" in result.trigger_reason
        assert "above" in result.trigger_reason

    async def test_quiet_summary_names_the_side_an_overnight_pass_compared(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Overnight, a "mid" stock level is compared on the side that crosses
        last, so the no-trigger summary names that side."""
        from unittest.mock import patch

        from printer.trading.models import MarketSession, Quote

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        trigger = PriceTrigger(
            market="stocks",
            symbol="AAPL",
            price_side="mid",
            direction="below",
            threshold=Decimal("210"),
        )

        quote = Quote(
            symbol="AAPL",
            bid_price=Decimal("215"),
            ask_price=Decimal("216"),
            bid_size=Decimal("1"),
            ask_size=Decimal("1"),
            timestamp=datetime.now(UTC),
        )
        overnight = StockSessionState(True, True, MarketSession.OVERNIGHT)
        watcher_spec.poll_seconds = 120  # no judgment check inside the 1s window
        with (
            patch(
                "printer.agents.sleep.watcher.optimize_watcher",
                side_effect=_crossing_price_optimizer(trigger),
            ),
            patch(
                "printer.agents.sleep.watcher.tier_one_clients",
                _fake_tier_one_clients_with_quote(quote, overnight),
            ),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                1,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),  # truthy → tier_one_clients gets called
                log=MagicMock(),
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.fast_path_watches == ["AAPL ask below 210"]

    async def test_tier1_evaluates_before_an_overdue_llm_check(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """A poll clock carried over from before a restart is due immediately —
        Tier 1 must still get its evaluation first, rather than waiting out a
        full LLM check (which averages ~36s in prod and can reach ~4 minutes).
        """
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        llm_check = AsyncMock()

        with (
            patch(
                "printer.agents.sleep.watcher.optimize_watcher",
                side_effect=_crossing_price_optimizer(),
            ),
            patch(
                "printer.agents.sleep.watcher.tier_one_clients",
                _fake_tier_one_clients_with_quote(_crossing_quote()),
            ),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch("printer.agents.sleep.watcher.run_role_agent", new=llm_check),
        ):
            result = await _watch(
                _watcher_config(
                    spec=watcher_spec, poll_anchor=datetime.now(UTC) - timedelta(seconds=3600)
                ),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "BTC/USD" in result.trigger_reason
        llm_check.assert_not_awaited()

    async def _run_tier1_price_fire_with_advisor(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
        *,
        verify_returns: AdvisorOverride | None,
    ) -> tuple[object, int]:
        """Drive a crossing Tier-1 price trigger with an advisor present.

        Returns (result, verify_call_count).
        """
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        verify_calls = 0

        async def fake_verify(**_: object) -> AdvisorOverride | None:
            nonlocal verify_calls
            verify_calls += 1
            return verify_returns

        with (
            patch(
                "printer.agents.sleep.watcher.optimize_watcher",
                side_effect=_crossing_price_optimizer(),
            ),
            patch(
                "printer.agents.sleep.watcher.tier_one_clients",
                _fake_tier_one_clients_with_quote(_crossing_quote()),
            ),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=fake_verify),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
            )
        return result, verify_calls

    async def test_tier1_price_fire_vetoed_by_advisor(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        result, verify_calls = await self._run_tier1_price_fire_with_advisor(
            watcher_spec,
            tracking_store,
            run_context_registry,
            verify_returns=AdvisorOverride("stale one-sided quote; no real crossing"),
        )
        assert not isinstance(result, WatcherTriggerContext)
        # Re-fire guard: the still-crossed trigger must not re-consult every tick.
        assert verify_calls == 1

    async def test_tier1_price_fire_advisor_agrees(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        result, verify_calls = await self._run_tier1_price_fire_with_advisor(
            watcher_spec,
            tracking_store,
            run_context_registry,
            verify_returns=None,
        )
        assert isinstance(result, WatcherTriggerContext)
        assert "BTC/USD" in result.trigger_reason
        assert verify_calls == 1

    async def test_feed_poll_trigger_fires_via_tier1(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """End-to-end: optimizer → FeedPollTrigger → Tier 1 poll → new post wakes the agent."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[TruthSocialFeedTrigger(acct="realDonaldTrump")]
                ),
                "run-1",
            )

        new_post = _make_truth_post("112000000000000001", "major tariff announcement")

        fake_tier_one_clients = _fake_tier_one_clients_with_stream([new_post])

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "112000000000000001" in result.trigger_reason
        assert "major tariff announcement" in result.trigger_reason

    async def test_feed_poll_relevance_gate_blocks_irrelevant_post(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """When ``relevance_query`` is set and the gate says ``passed=False``,
        the feed loop must NOT wake the agent and the cursor must still advance
        so we don't re-evaluate the same item next tick."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )
        from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="tariffs and trade policy",
                        )
                    ]
                ),
                "run-1",
            )

        irrelevant_post = _make_truth_post("112000000000000001", "happy birthday wishes")

        fake_tier_one_clients = _fake_tier_one_clients_with_stream([irrelevant_post])

        # Stub the embedding gate to always report "not relevant".
        stub_gate = EmbeddingGate()

        async def fake_classify_batch(
            candidate_texts: list[str], *, query: str
        ) -> list[ClassifyResult]:
            return [ClassifyResult(passed=False, score=0.1) for _ in candidate_texts]

        stub_gate.classify_batch = fake_classify_batch  # type: ignore[method-assign,assignment]
        # Stub warmup too: loading the real fastembed model inside the watcher's
        # wall-clock budget makes this test flaky under parallel load.
        stub_gate.warmup = AsyncMock(return_value=True)  # type: ignore[method-assign]

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                1,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
                embedding_gate=stub_gate,
            )

        # Gate said no → no early wake context, no fire row.
        assert not isinstance(result, WatcherTriggerContext)

    async def test_feed_poll_gate_passes_and_advisor_agrees_fires(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Positive flow: relevance gate passes, advisor agrees → agent woken
        with a WatcherTriggerContext carrying the candidate's reason + summary."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )
        from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="tariffs and trade policy",
                        )
                    ]
                ),
                "run-1",
            )

        relevant_post = _make_truth_post(
            "112000000000000099", "100% tariff on Chinese steel effective immediately"
        )

        fake_tier_one_clients = _fake_tier_one_clients_with_stream([relevant_post])

        stub_gate = EmbeddingGate()

        async def fake_classify_batch(
            candidate_texts: list[str], *, query: str
        ) -> list[ClassifyResult]:
            return [ClassifyResult(passed=True, score=0.85) for _ in candidate_texts]

        stub_gate.classify_batch = fake_classify_batch  # type: ignore[method-assign,assignment]
        # Stub warmup too: loading the real fastembed model inside the watcher's
        # wall-clock budget makes this test flaky under parallel load.
        stub_gate.warmup = AsyncMock(return_value=True)  # type: ignore[method-assign]

        verify_kwargs: dict[str, object] = {}

        async def fake_verify_proposed_fire(**kwargs: object) -> AdvisorOverride | None:
            verify_kwargs.update(kwargs)
            return None  # None == advisor agreed → fire stands

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch(
                "printer.agents.sleep.watcher.verify_proposed_fire",
                side_effect=fake_verify_proposed_fire,
            ),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
                embedding_gate=stub_gate,
            )

        assert isinstance(result, WatcherTriggerContext)
        assert "tariff" in result.trigger_reason.lower()
        assert "112000000000000099" in result.trigger_reason
        # News-like feeds verify fail-closed: an advisor error suppresses.
        assert verify_kwargs["fail_open"] is False
        # Label uses the relevance_query when set, truncated.
        assert result.watcher_label == "tariffs and trade policy"

        # Sanity-check that the positive feed-fire path commits a TRIGGERED row
        # before the coordinator returns — i.e. the order in feed_loop is
        # store.trigger_watcher → fire, not the other way around (which would
        # let expire_session_watchers stomp the row).
        cursor = await tracking_store._conn.execute(
            "SELECT status, trigger_details FROM watchers WHERE session_id = ?", ("s1",)
        )
        rows = list(await cursor.fetchall())
        triggered_rows = [r for r in rows if r["status"] == "triggered"]
        assert triggered_rows, (
            f"expected at least one TRIGGERED watcher row, got: {[dict(r) for r in rows]}"
        )
        assert "112000000000000099" in triggered_rows[0]["trigger_details"]

    async def test_feed_poll_advisor_crash_suppresses_fail_closed_fire(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """An advisor crash on a fail-closed feed suppresses the candidate.

        Runs the real ``verify_proposed_fire`` — the regression is that the
        error path used to let the fire through regardless of
        ``advisor_fail_open``.
        """
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )
        from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="tariffs and trade policy",
                        )
                    ]
                ),
                "run-1",
            )

        relevant_post = _make_truth_post(
            "112000000000000100", "100% tariff on Chinese steel effective immediately"
        )
        fake_tier_one_clients = _fake_tier_one_clients_with_stream([relevant_post])

        stub_gate = EmbeddingGate()

        async def fake_classify_batch(
            candidate_texts: list[str], *, query: str
        ) -> list[ClassifyResult]:
            return [ClassifyResult(passed=True, score=0.85) for _ in candidate_texts]

        stub_gate.classify_batch = fake_classify_batch  # type: ignore[method-assign,assignment]
        stub_gate.warmup = AsyncMock(return_value=True)  # type: ignore[method-assign]

        # TruthSocial feeds are fail-closed. ValueError escapes run_role_agent's
        # EXPECTED_AGENT_ERRORS, so this exercises the raise path rather than
        # the missing-verdict path.
        crashing_advisor = harness_mock()
        crashing_advisor.run.side_effect = ValueError("advisor blew up")

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=crashing_advisor),
                # Suppression means no early return — the call sleeps out the
                # whole window, so keep it short.
                0.5,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
                embedding_gate=stub_gate,
            )

        # The advisor was actually reached and its crash suppressed the
        # candidate — without this the no-fire assertions would pass vacuously
        # if the candidate never made it past the gate.
        assert crashing_advisor.run.called
        assert isinstance(result, WatcherSleepSummary)
        [dropped] = result.vetoed_fires
        assert dropped.unchecked
        all_watchers = await session_watchers(tracking_store, "s1")
        assert all_watchers
        assert all(w["status"] != WatcherStatus.TRIGGERED for w in all_watchers)

    async def test_feed_poll_same_candidate_advised_once_across_triggers(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Two feed triggers on the same account surface the same post id. Only
        the loop that claims it first escalates to the advisor — the sibling
        skips, so verify_proposed_fire runs exactly once for that id (TOCTOU
        dedup)."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )
        from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="tariffs and trade policy",
                        ),
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="geopolitics and foreign policy",
                        ),
                    ]
                ),
                "run-1",
            )

        # Same post reaches both feed loops via the shared account stream.
        shared_post = _make_truth_post(
            "112000000000000099", "100% tariff on Chinese steel effective immediately"
        )
        fake_tier_one_clients = _fake_tier_one_clients_with_stream([shared_post])

        stub_gate = EmbeddingGate()

        async def fake_classify_batch(
            candidate_texts: list[str], *, query: str
        ) -> list[ClassifyResult]:
            return [ClassifyResult(passed=True, score=0.85) for _ in candidate_texts]

        stub_gate.classify_batch = fake_classify_batch  # type: ignore[method-assign,assignment]
        # Stub warmup too: loading the real fastembed model inside the watcher's
        # wall-clock budget makes this test flaky under parallel load.
        stub_gate.warmup = AsyncMock(return_value=True)  # type: ignore[method-assign]

        verify_calls: list[str] = []

        async def counting_verify_proposed_fire(**kwargs: object) -> AdvisorOverride | None:
            # Yield so the sibling loop runs and hits the (already-claimed) id
            # before this advisor call resolves and fires.
            await asyncio.sleep(0)
            # Feed candidates aren't agent runs — the advisor must not record
            # the candidate id as its parent run.
            assert kwargs["parent_run_id"] is None
            verify_calls.append(str(kwargs["check_id"]))
            return None  # advisor agreed → fire stands

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch(
                "printer.agents.sleep.watcher.verify_proposed_fire",
                side_effect=counting_verify_proposed_fire,
            ),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
                embedding_gate=stub_gate,
            )

        assert isinstance(result, WatcherTriggerContext)
        assert verify_calls == ["112000000000000099"]

    async def test_feed_poll_advisor_overrides_blocks_fire(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Gate passes but advisor says ``agree=False`` → no fire, watcher continues
        polling until the sleep deadline."""
        from unittest.mock import patch

        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            TruthSocialFeedTrigger,
        )
        from printer.agents.sleep.relevance import ClassifyResult, EmbeddingGate

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def fake_optimizer(**_: object) -> tuple[OptimizedWatcher, str | None]:
            return (
                OptimizedWatcher(
                    feed_poll_triggers=[
                        TruthSocialFeedTrigger(
                            acct="realDonaldTrump",
                            relevance_query="tariffs",
                        )
                    ]
                ),
                "run-1",
            )

        borderline_post = _make_truth_post("112000000000000050", "generic post about trade")

        fake_tier_one_clients = _fake_tier_one_clients_with_stream([borderline_post])

        stub_gate = EmbeddingGate()

        async def fake_classify_batch(
            candidate_texts: list[str], *, query: str
        ) -> list[ClassifyResult]:
            return [ClassifyResult(passed=True, score=0.6) for _ in candidate_texts]

        stub_gate.classify_batch = fake_classify_batch  # type: ignore[method-assign,assignment]
        # Stub warmup too: loading the real fastembed model inside the watcher's
        # wall-clock budget makes this test flaky under parallel load.
        stub_gate.warmup = AsyncMock(return_value=True)  # type: ignore[method-assign]

        async def fake_verify_proposed_fire(**_: object) -> AdvisorOverride | None:
            return AdvisorOverride("Not a tariff announcement, just general commentary")

        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", side_effect=fake_optimizer),
            patch("printer.agents.sleep.watcher.tier_one_clients", fake_tier_one_clients),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
            patch(
                "printer.agents.sleep.watcher.verify_proposed_fire",
                side_effect=fake_verify_proposed_fire,
            ),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                1,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=cast(Any, MagicMock()),
                log=MagicMock(),
                embedding_gate=stub_gate,
            )

        assert not isinstance(result, WatcherTriggerContext)

    async def test_advisor_override_blocks_tier2_fire(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
    ) -> None:
        """Tier 2 fire that the advisor disagrees with should NOT wake the agent —
        the watcher_check row records the override, no trigger context is returned."""
        from unittest.mock import patch

        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def mock_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(
                    triggered=True,
                    reason="SPY just printed 719.95 below 720",
                    summary="SPY 719.95 (-0.007%)",
                ),
                run_id=str(kwargs["run_id"]),
            )

        async def mock_verify(**_: object) -> AdvisorOverride | None:
            return AdvisorOverride("Threshold crossed by 0.007% — well inside flicker tolerance")

        watcher_spec.poll_seconds = 0  # skip real wait between checks

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=mock_check),
            patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=mock_verify),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            from tests.helpers import make_settings as _make_settings

            result = await _watch(
                _watcher_config(spec=watcher_spec, advisor_harness=AsyncMock()),
                2,
                tracking_store,
                asyncio.Event(),
                run_context_registry,
                settings=_make_settings(),
                log=MagicMock(),
            )

        # No early wake — sleep finished with the override applied to the recorded check.
        assert not isinstance(result, WatcherTriggerContext)
        cursor = await tracking_store._conn.execute(
            "SELECT reason FROM watcher_checks WHERE reason LIKE '%Advisor override%'"
        )
        rows = list(await cursor.fetchall())
        assert rows, "expected at least one watcher_check row with [Advisor override]"
        assert any("0.007%" in (r["reason"] or "") for r in rows)


def _watcher_session(store: TrackingStore, **overrides: Any) -> _WatcherSession:
    """A watcher session with inert collaborators; *overrides* replace any field."""
    fields: dict[str, Any] = {
        "config": _watcher_config(
            spec=WatcherSpec(prompt="wake if BTC breaks 70k", symbols=["BTC/USD"], baseline="b"),
            run_context=_make_watcher_run_context(market_types=frozenset({MarketType.CRYPTO})),
            advisor_harness=AsyncMock(),
        ),
        "watcher_id": "w1",
        "run_context_registry": RunContextRegistry(),
        "mcp_http_url": MCP_HTTP_URL,
        "settings": cast(Any, MagicMock()),
        "store": store,
        "log": MagicMock(),
        "stop_requested": asyncio.Event(),
        "wake": None,
        "alert_manager": MagicMock(),
        "wall_start": datetime.now(UTC),
        "wall_deadline": datetime.now(UTC) + timedelta(minutes=5),
        "embedding_gate": EmbeddingGate(),
    }
    return _WatcherSession(**(fields | overrides))


_FEED_LOOP_ARGS = ("initial_cursor", "t1_clients")


async def _run_feed_loop(*, trigger: FeedPollTrigger, **overrides: Any) -> _WatcherSession:
    """Run a watcher session's feed loop on *trigger* with inert collaborators and
    return the session; *overrides* replace any loop argument or session field."""
    loop_args: dict[str, Any] = {
        "initial_cursor": None,
        "t1_clients": MagicMock(),
    }
    fields: dict[str, Any] = {
        "config": _watcher_config(
            spec=WatcherSpec(prompt="p", symbols=[], baseline=""),
            run_context=_make_watcher_run_context(market_types=frozenset()),
        ),
        "wall_deadline": datetime.now(UTC) + timedelta(seconds=30),
    }
    for key, value in overrides.items():
        (loop_args if key in _FEED_LOOP_ARGS else fields)[key] = value
    store = fields.pop("store", MagicMock())
    session = _watcher_session(store, **fields)
    await session.feed_loop(trigger, **loop_args)
    return session


class TestTier1VetoHistory:
    """A re-consult on the same price trigger sees this window's earlier rejections."""

    @staticmethod
    def _session(store: TrackingStore) -> _WatcherSession:
        session = _watcher_session(store)
        session.price_triggers = [_btc_price_trigger()]
        return session

    async def test_second_consult_receives_first_rejection(
        self, tracking_store: TrackingStore
    ) -> None:
        from unittest.mock import patch

        import printer.agents.sleep.trigger_eval as trigger_eval_mod

        session = self._session(tracking_store)
        clients = _fake_tier_one_clients_with_quote(_crossing_quote())
        seen_prior: list[list[PriorVerdict]] = []

        async def fake_verify(**kwargs: object) -> AdvisorOverride | None:
            seen_prior.append(list(cast(list[PriorVerdict], kwargs["prior_vetoes"])))
            return AdvisorOverride("thin print, 1x1 on a $100 spread")

        with (
            patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=fake_verify),
            # Cooldown expired → the still-crossed level earns a fresh re-consult.
            patch.object(trigger_eval_mod, "_VETO_RECONSULT_COOLDOWN", timedelta(0)),
        ):
            async with clients(None, None) as t1:  # type: ignore[operator]
                first, _ = await session.run_tier1_pass(t1)
                second, _ = await session.run_tier1_pass(t1)

        assert first is None and second is None
        assert seen_prior[0] == []
        (verdict,) = seen_prior[1]
        assert verdict.proposed == (
            "crypto:BTC/USD mid 72150.0000 above 70000 (bid 72100 x 1 / ask 72200 x 1)"
        )
        assert verdict.rejected == "thin print, 1x1 on a $100 spread"
        assert len(session.tier1_veto_history[0]) == 2

    async def test_history_shown_after_uncross_rearm(self, tracking_store: TrackingStore) -> None:
        """Un-crossing lifts the suppression entry but keeps the verdicts for the next consult."""
        from unittest.mock import patch

        session = self._session(tracking_store)
        earlier = PriorVerdict(datetime.now(UTC), "crypto:BTC/USD mid 70001 above 70000", "thin")
        session.tier1_veto_history[0] = deque([earlier])
        clients = _fake_tier_one_clients_with_quote(_crossing_quote())
        seen_prior: list[list[PriorVerdict]] = []

        async def fake_verify(**kwargs: object) -> AdvisorOverride | None:
            seen_prior.append(list(cast(list[PriorVerdict], kwargs["prior_vetoes"])))
            return None

        with patch("printer.agents.sleep.watcher.verify_proposed_fire", side_effect=fake_verify):
            async with clients(None, None) as t1:  # type: ignore[operator]
                result, _ = await session.run_tier1_pass(t1)

        assert isinstance(result, WatcherTriggerContext)
        assert result.market_summary == (
            "crypto:BTC/USD mid 72150.0000 above 70000 (bid 72100 x 1 / ask 72200 x 1)"
        )
        assert seen_prior == [[earlier]]


# ── The poll loop on a scripted clock ────────────────────────────────────────

_T0 = datetime(2026, 3, 2, 15, 0, tzinfo=UTC)


class _ScriptedWindow:
    """Runs ``_WatcherSession.watch`` on a scripted clock. A wait ends at its
    timeout or when the scripted wake lands; each Tier-1 pass and LLM check takes
    the seconds given, finds nothing, and is recorded in ``calls`` with the
    second it started."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        window: float,
        poll_seconds: int,
        tier1_interval: float,
        check_seconds: float = 0,
        tier1_seconds: float = 0,
        poll_anchor: float | None = None,
        wake_at: float | None = None,
    ) -> None:
        self.clock = ManualClock(_T0)
        monkeypatch.setattr("printer.agents.sleep.watcher.datetime", clock_datetime(self.clock))
        monkeypatch.setattr("printer.agents.sleep.watcher._wait_any_event", self._wait)
        self.tier1_interval = tier1_interval
        self.check_seconds = check_seconds
        self.tier1_seconds = tier1_seconds
        self.wake_at = wake_at
        self.calls: list[tuple[str, float]] = []
        spec = WatcherSpec(prompt="p", symbols=[], baseline="", poll_seconds=poll_seconds)
        anchor = None if poll_anchor is None else _T0 + timedelta(seconds=poll_anchor)
        self.session = _watcher_session(
            MagicMock(),
            config=_watcher_config(spec, poll_anchor=anchor),
            wake=asyncio.Event(),
            wall_start=_T0,
            wall_deadline=_T0 + timedelta(seconds=window),
        )
        self.session.price_triggers = [_btc_price_trigger()]
        monkeypatch.setattr(self.session, "run_tier1_pass", self._tier1)
        monkeypatch.setattr(self.session, "run_llm_check", self._check)

    def elapsed(self) -> float:
        return (self.clock.now - _T0).total_seconds()

    def _advance(self, seconds: float, *, until_set: tuple[asyncio.Event, ...] = ()) -> None:
        """Move the clock *seconds* on, landing the wake if it passes it; stop early
        there when that sets an event in *until_set*."""
        target = self.clock.now + timedelta(seconds=seconds)
        if self.wake_at is not None and _T0 + timedelta(seconds=self.wake_at) <= target:
            self.clock.now = max(self.clock.now, _T0 + timedelta(seconds=self.wake_at))
            self.wake_at = None
            cast(asyncio.Event, self.session.wake).set()
            if any(e.is_set() for e in until_set):
                return
        self.clock.now = max(self.clock.now, target)

    async def _wait(self, *events: asyncio.Event, timeout: float) -> None:
        if not any(e.is_set() for e in events):
            self._advance(timeout, until_set=events)

    async def _tier1(self, _clients: object) -> tuple[None, timedelta]:
        self.calls.append(("tier1", self.elapsed()))
        self._advance(self.tier1_seconds)
        return None, timedelta(seconds=self.tier1_interval)

    async def _check(self, _remaining: float) -> None:
        self.calls.append(("check", self.elapsed()))
        self._advance(self.check_seconds)

    async def watch(self) -> WatcherTriggerContext | None:
        return await self.session.watch(cast(Any, MagicMock()))


class TestWatchLoop:
    async def test_tier1_runs_right_after_an_llm_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A check restarts the Tier-1 interval: a price that crossed during the
        check is read as soon as it ends, not at the next 300 s pass."""
        window = _ScriptedWindow(
            monkeypatch, window=200, poll_seconds=120, tier1_interval=300, check_seconds=10
        )

        assert await window.watch() is None
        assert window.calls == [("tier1", 0), ("check", 120), ("tier1", 130)]
        assert window.elapsed() == 200

    async def test_wake_during_a_tier1_pass_comes_before_a_due_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wake that lands while a pass waits on the advisor ends the window
        when the pass returns, rather than after the check that came due."""
        window = _ScriptedWindow(
            monkeypatch,
            window=600,
            poll_seconds=120,
            poll_anchor=-120,
            tier1_interval=30,
            tier1_seconds=20,
            check_seconds=30,
            wake_at=10,
        )

        result = await window.watch()

        assert result is not None
        assert result.trigger_reason == "Manual wake requested"
        assert window.calls == [("tier1", 0)]
        assert window.elapsed() == 20

    async def test_a_slow_tier1_pass_does_not_carry_the_window_past_its_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wait after a pass is sized from the time left once it returns."""
        window = _ScriptedWindow(
            monkeypatch, window=50, poll_seconds=120, tier1_interval=300, tier1_seconds=40
        )

        assert await window.watch() is None
        assert window.calls == [("tier1", 0)]
        assert window.elapsed() == 50


# ── Window-wide no-fire summary ──────────────────────────────────────────────


async def _arm(
    store: TrackingStore, cycle_id: str = "c1", *, session_id: str = "s1", hours_ago: float = 0
) -> str:
    """A watcher for *cycle_id*'s sleep, armed *hours_ago*."""
    spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
    with store_clock(datetime.now(UTC) - timedelta(hours=hours_ago)):
        return await store.create_watcher(
            session_id, cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )


async def _consult(
    store: TrackingStore,
    check_id: str,
    question: str = "Is the dip real?",
    reason: str = "One print; not a break.",
    *,
    error: str | None = None,
    args_json: str | None = None,
    result_text: str | None = None,
) -> None:
    """An audited ``consult_advisor`` call from check *check_id*."""
    args = {"question": question, "evidence": "SPY 501.10", "proposed_decision": "hold"}
    verdict = {"agree": True, "reason": reason, "suggested_action": ""}
    await store.log_tool_call(
        "c1",
        consult_advisor.__name__,
        args_json or json.dumps(args),
        5,
        error=error,
        result_text=result_text or (None if error else json.dumps(verdict)),
        role=AgentRole.WATCHER,
        run_id=check_id,
    )


class TestWatchWindowSummary:
    """The no-fire summary spans every watcher armed for the sleep, so a restart
    mid-sleep doesn't truncate what the agent reads."""

    @pytest.fixture(autouse=True)
    async def _sessions(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_session("s2", "test", "claude_agent_sdk", "opus")

    async def test_restart_before_the_next_check_still_reads_as_watched(
        self, tracking_store: TrackingStore, run_context_registry: RunContextRegistry
    ) -> None:
        """A restart mid-sleep must not make a watched window read "armed, but … ended
        before the first judgment check", or count only the checks since the restart."""
        stop = asyncio.Event()
        checks = 0

        async def quiet_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            nonlocal checks
            checks += 1
            if checks == 3:
                stop.set()  # the deploy
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="quiet"),
                run_id=str(kwargs["run_id"]),
            )

        async def sleep(poll_seconds: int, sleep_seconds: float) -> object:
            spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
            return await _watch(
                _watcher_config(spec=spec.model_copy(update={"poll_seconds": poll_seconds})),
                sleep_seconds,
                tracking_store,
                stop,
                run_context_registry,
                settings=make_settings(),
                log=MagicMock(),
            )

        from unittest.mock import patch

        with (
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=quiet_check),
            patch("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0),
        ):
            assert await sleep(poll_seconds=0, sleep_seconds=60) is None
            stop.clear()
            # The resumed watcher's first check isn't due before the window ends.
            summary = await sleep(poll_seconds=3600, sleep_seconds=0.3)

        assert isinstance(summary, WatcherSleepSummary)
        assert (summary.check_count, summary.error_count) == (3, 0)
        assert not summary.never_checked

    async def test_counts_span_a_restart_and_stop_at_the_window(
        self, tracking_store: TrackingStore
    ) -> None:
        before = await _arm(tracking_store, hours_ago=3)
        await seed_watcher_check(tracking_store, before, 1, False, "quiet", 10)
        await seed_watcher_check(tracking_store, before, 2, False, "", 10, error="SDK outage")
        last_ok = await seed_watcher_check(tracking_store, before, 3, False, "quiet", 10)
        # Restarted, and the window ended before the new watcher's first check.
        after = await _arm(tracking_store)
        for other in (
            await _arm(tracking_store, "c0"),
            await _arm(tracking_store, session_id="s2"),
        ):
            await seed_watcher_check(tracking_store, other, 1, False, "quiet", 10)

        summary = await _watcher_session(tracking_store, watcher_id=after).build_summary()

        assert (summary.check_count, summary.error_count) == (3, 1)
        assert not summary.never_checked
        run = await tracking_store.get_agent_run(last_ok)
        assert run is not None
        assert summary.last_success_at == datetime.fromisoformat(str(run["ended_at"]))
        assert 3 * 3600 <= summary.duration_seconds < 3 * 3600 + 60

    async def test_a_fired_check_stays_out_of_the_quiet_count(
        self, tracking_store: TrackingStore
    ) -> None:
        """A fire whose wake a restart lost isn't a quiet check."""
        fired = await _arm(tracking_store, hours_ago=1)
        await seed_watcher_check(tracking_store, fired, 1, False, "quiet", 10)
        fired_check = await seed_watcher_check(tracking_store, fired, 2, True, "SPY 505.2", 10)
        await _consult(tracking_store, fired_check)
        resumed = await _arm(tracking_store)
        await seed_watcher_check(tracking_store, resumed, 1, False, "quiet", 10)

        summary = await _watcher_session(tracking_store, watcher_id=resumed).build_summary()

        assert (summary.check_count, summary.error_count, summary.consults) == (2, 0, [])

    async def test_consults_from_completed_checks_oldest_first(
        self, tracking_store: TrackingStore
    ) -> None:
        before = await _arm(tracking_store, hours_ago=2)
        first = await seed_watcher_check(tracking_store, before, 1, False, "quiet", 10)
        failed = await seed_watcher_check(tracking_store, before, 2, False, "", 10, error="timeout")
        after = await _arm(tracking_store)
        last = await seed_watcher_check(tracking_store, after, 1, False, "quiet", 10)
        await _consult(tracking_store, first)
        await _consult(tracking_store, first, "Again?", error="advisor failed to produce a verdict")
        await _consult(tracking_store, failed, "On a check that failed?")
        await _consult(tracking_store, last, "Is the Fed headline new?", "Same as the baseline.")

        summary = await _watcher_session(tracking_store, watcher_id=after).build_summary()

        assert [(c.question, c.advice) for c in summary.consults] == [
            ("Is the dip real?", "One print; not a break."),
            ("Is the Fed headline new?", "Same as the baseline."),
        ]

    async def test_stored_consults_are_read_leniently(self, tracking_store: TrackingStore) -> None:
        """Rows outlive edits to the tool and its verdict: unknown keys are ignored,
        and a row that won't parse is skipped instead of failing the wake."""
        watcher_id = await _arm(tracking_store)
        check = await seed_watcher_check(tracking_store, watcher_id, 1, False, "quiet", 10)
        await _consult(
            tracking_store,
            check,
            args_json=json.dumps({"question": "Older shape?", "urgency": "high"}),
            result_text=json.dumps({"agree": False, "reason": "Kept.", "confidence": 0.4}),
        )
        await _consult(tracking_store, check, result_text='{"agree": true, "reason": "Cut...[trunc')
        await _consult(tracking_store, check, result_text=json.dumps({"agree": True}))
        await _consult(tracking_store, check, args_json="[]")

        summary = await _watcher_session(tracking_store, watcher_id=watcher_id).build_summary()

        assert [(c.question, c.advice) for c in summary.consults] == [("Older shape?", "Kept.")]

    async def test_blind_alert_reads_the_whole_window(self, tracking_store: TrackingStore) -> None:
        """It fires only when no check in the window completed, and names the latest
        failure even when that came before the restart."""
        before = await _arm(tracking_store, hours_ago=1)
        await seed_watcher_check(tracking_store, before, 1, False, "", 10, error="SDK outage")
        await seed_watcher_check(tracking_store, before, 2, False, "", 10, error="rate limited")
        after = await _arm(tracking_store)
        alerts = MagicMock()

        session = _watcher_session(tracking_store, watcher_id=after, alert_manager=alerts)
        assert (await session.build_summary()).no_checks_completed
        [blind] = alerts.send_nowait.call_args_list
        assert blind.args[0] == AlertEvent.WATCHER_RAN_BLIND
        assert blind.args[2].endswith("2 checks attempted, none completed\nLatest: rate limited")

        await seed_watcher_check(tracking_store, after, 1, False, "quiet", 10)
        alerts.reset_mock()
        await session.build_summary()
        alerts.send_nowait.assert_not_called()

    async def test_consult_reaches_the_summary_through_the_audit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Read back from the audit's rendering of the real tool's verdict, so a change
        to that rendering fails here instead of dropping consults silently."""
        verdict = AdvisorVerdict(agree=False, reason="One region, one source.", suggested_action="")
        monkeypatch.setattr(
            "printer.mcp.tools.meta.advisor.invoke_advisor", AsyncMock(return_value=verdict)
        )
        sock, port = loopback_socket()
        async with production_mcp() as (mcp, registry, store):
            await store.create_session("s1", "test", "claude_agent_sdk", "opus")
            watcher_id = await _arm(store)
            check = await seed_watcher_check(store, watcher_id, 1, False, "quiet", 10)
            token = registry.register(
                replace(_make_watcher_run_context(), run_id=check), make_settings()
            )
            async with running_mcp_server(mcp, sock):
                await mcp_client_roundtrip(
                    port,
                    token,
                    lambda c: c.call_tool(
                        consult_advisor.__name__,
                        {"question": "Capex cut?", "evidence": "e", "proposed_decision": "hold"},
                    ),
                )
            summary = await _watcher_session(store, watcher_id=watcher_id).build_summary()

        [consult] = summary.consults
        assert (consult.question, consult.advice) == ("Capex cut?", "One region, one source.")


# ── WatcherSleepSummary model ────────────────────────────────────────────────


class TestWatcherSleepSummaryModel:
    def test_construction(self) -> None:
        summary = WatcherSleepSummary(
            check_count=5,
            duration_seconds=900,
            symbols=["SPY", "AAPL"],
        )
        assert summary.check_count == 5
        assert summary.duration_seconds == 900
        assert summary.symbols == ["SPY", "AAPL"]

    def test_frozen(self) -> None:
        summary = WatcherSleepSummary(check_count=1, duration_seconds=60, symbols=["SPY"])
        with pytest.raises(ValidationError):
            summary.check_count = 2  # type: ignore[misc]

    def test_zero_checks_is_never_checked_not_blind(self) -> None:
        summary = WatcherSleepSummary(check_count=0, duration_seconds=110, symbols=["SPY"])
        assert summary.never_checked
        assert not summary.no_checks_completed

    def test_all_failed_checks_is_blind_not_never_checked(self) -> None:
        summary = WatcherSleepSummary(
            check_count=2, error_count=2, duration_seconds=600, symbols=["SPY"]
        )
        assert not summary.never_checked
        assert summary.no_checks_completed


# ── Store CRUD ───────────────────────────────────────────────────────────────


class TestWatcherStore:
    async def test_create_and_get_active(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(
            prompt="Watch SPY", symbols=["SPY"], poll_seconds=120, baseline="SPY at 500"
        )

        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )
        assert watcher_id

        active = await tracking_store.get_active_watchers("s1")
        assert len(active) == 1
        assert active[0]["prompt"] == "Watch SPY"
        assert active[0]["symbols"] == ["SPY"]
        assert active[0]["poll_seconds"] == 120
        assert active[0]["baseline"] == "SPY at 500"

    async def test_trigger_watcher(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await tracking_store.trigger_watcher(watcher_id, "SPY > 505")

        # Should no longer be active
        active = await tracking_store.get_active_watchers("s1")
        assert len(active) == 0

    async def test_expire_session_watchers(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec1 = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        spec2 = WatcherSpec(prompt="Watch AAPL", symbols=["AAPL"], baseline="AAPL at 178")

        await tracking_store.create_watcher("s1", "c1", spec1, triggers_json=EMPTY_TRIGGERS_JSON)
        await tracking_store.create_watcher("s1", "c1", spec2, triggers_json=EMPTY_TRIGGERS_JSON)

        count = await tracking_store.expire_session_watchers("s1")
        assert count == 2

        active = await tracking_store.get_active_watchers("s1")
        assert len(active) == 0

    async def test_seed_and_get_watcher_checks(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        check_id = await seed_watcher_check(
            tracking_store,
            watcher_id=watcher_id,
            check_number=1,
            triggered=False,
            summary="SPY at $500",
            duration_ms=1500,
        )
        assert check_id

        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert len(checks) == 1
        assert checks[0]["check_number"] == 1
        assert checks[0]["triggered"] is False
        assert checks[0]["summary"] == "SPY at $500"
        assert checks[0]["duration_ms"] == 1500
        assert checks[0]["reason"] == ""
        assert checks[0]["error"] is None

    async def test_seed_watcher_check_with_reason_and_error(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(
            tracking_store,
            watcher_id=watcher_id,
            check_number=1,
            triggered=False,
            summary="SPY holding steady",
            duration_ms=1200,
            reason="SPY at 501, no material change from baseline",
        )
        await seed_watcher_check(
            tracking_store,
            watcher_id=watcher_id,
            check_number=2,
            triggered=False,
            summary="timeout",
            duration_ms=30000,
            error="timeout",
        )

        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert len(checks) == 2
        assert checks[0]["reason"] == "SPY at 501, no material change from baseline"
        assert checks[0]["error"] is None
        assert checks[1]["reason"] == ""
        assert checks[1]["error"] == "timeout"

    async def test_watcher_checks_ordered(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        for i in range(1, 4):
            await seed_watcher_check(
                tracking_store,
                watcher_id=watcher_id,
                check_number=i,
                triggered=(i == 3),
                summary=f"Check {i}",
                duration_ms=1000 + i * 100,
            )

        checks = await tracking_store.get_watcher_checks(watcher_id)
        assert len(checks) == 3
        assert [c["check_number"] for c in checks] == [1, 2, 3]
        assert checks[2]["triggered"] is True

    async def test_get_watcher_check_stats(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(tracking_store, watcher_id, 1, False, "ok", 1000)
        await seed_watcher_check(tracking_store, watcher_id, 2, False, "ok", 2000)
        await seed_watcher_check(tracking_store, watcher_id, 3, True, "triggered", 1500)

        stats = await tracking_store.get_watcher_check_stats([watcher_id])
        assert watcher_id in stats
        assert stats[watcher_id]["check_count"] == 3
        assert stats[watcher_id]["trigger_count"] == 1
        assert stats[watcher_id]["error_count"] == 0
        assert stats[watcher_id]["avg_duration_ms"] == 1500

    async def test_get_watcher_check_stats_counts_errors(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        watcher_id = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(tracking_store, watcher_id, 1, False, "ok", 1000)
        await seed_watcher_check(tracking_store, watcher_id, 2, False, "", 1000, error="rate_limit")
        await seed_watcher_check(
            tracking_store, watcher_id, 3, False, "timeout", 1000, error="timeout"
        )

        stats = await tracking_store.get_watcher_check_stats([watcher_id])
        assert stats[watcher_id]["check_count"] == 3
        assert stats[watcher_id]["error_count"] == 2

    async def test_get_watcher_check_stats_empty(self, tracking_store: TrackingStore) -> None:
        stats = await tracking_store.get_watcher_check_stats([])
        assert stats == {}

    async def test_expire_only_affects_target_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_session("s2", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")

        await tracking_store.create_watcher("s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON)
        await tracking_store.create_watcher("s2", "c2", spec, triggers_json=EMPTY_TRIGGERS_JSON)

        await tracking_store.expire_session_watchers("s1")

        assert len(await tracking_store.get_active_watchers("s1")) == 0
        assert len(await tracking_store.get_active_watchers("s2")) == 1


# ── System prompt selection ──────────────────────────────────────────────────


class TestFeedBaselines:
    """Framework pre-fetches the cursor at watcher spawn so the first poll
    captures items arriving in the spawn → first-poll gap. Agent doesn't
    track post ids."""

    async def test_alpaca_news_returns_watcher_start_iso(self) -> None:
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import AlpacaNewsFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients

        trigger = AlpacaNewsFeedTrigger(symbols="AAPL")
        clients = _AsyncMock(spec=TierOneClients)
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", MagicMock()
        )
        assert baseline == "2026-05-24T05:30:00+00:00"

    async def test_truth_social_fetches_latest_post_id(self) -> None:
        from datetime import UTC
        from datetime import datetime as _dt
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import TruthSocialFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients
        from printer.mcp.tools.research.truth_social import TruthSocialPost

        latest = TruthSocialPost(
            id="116627644735216408",
            created_at=_dt(2026, 5, 24, 5, 30, tzinfo=UTC),
            content_text="latest",
            url="https://...",
            is_reblog=False,
            media_urls=[],
        )
        stream = _AsyncMock()
        stream.get_posts_since.return_value = [latest]
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_truth_social_stream.return_value = stream

        trigger = TruthSocialFeedTrigger(acct="realDonaldTrump")
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", MagicMock()
        )
        assert baseline == "116627644735216408"
        clients.get_truth_social_stream.assert_awaited_once_with("realDonaldTrump")
        stream.get_posts_since.assert_awaited_once_with(None)

    async def test_truth_social_empty_timeline_returns_none(self) -> None:
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import TruthSocialFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients

        stream = _AsyncMock()
        stream.get_posts_since.return_value = []
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_truth_social_stream.return_value = stream

        trigger = TruthSocialFeedTrigger(acct="x")
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", MagicMock()
        )
        # No posts → no cursor → poller's cold-start path will handle it on first poll.
        assert baseline is None

    async def test_truth_social_client_error_returns_none(self) -> None:
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import TruthSocialFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients

        stream = _AsyncMock()
        stream.get_posts_since.side_effect = RuntimeError("upstream down")
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_truth_social_stream.return_value = stream

        trigger = TruthSocialFeedTrigger(acct="realDonaldTrump")
        log = MagicMock()
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", log
        )
        # Fail-safe to None — poller's cold-start path kicks in instead.
        assert baseline is None
        log.warning.assert_called()

    async def test_kalshi_resolution_snapshots_market_statuses(self) -> None:
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import KalshiResolutionFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients
        from printer.trading.prediction import Market, MarketStatus

        broker = _AsyncMock()
        broker.get_markets_by_tickers.return_value = {
            "KXFED-25DEC": Market(ticker="KXFED-25DEC", status=MarketStatus.ACTIVE, result="")
        }
        clients = _AsyncMock(spec=TierOneClients)
        clients.get_prediction_broker.return_value = broker

        trigger = KalshiResolutionFeedTrigger(tickers="KXFED-25DEC")
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", MagicMock()
        )
        assert baseline == '{"KXFED-25DEC": "active"}'
        broker.get_markets_by_tickers.assert_awaited_once_with(["KXFED-25DEC"])

    async def test_kalshi_resolution_broker_error_returns_none(self) -> None:
        from unittest.mock import AsyncMock as _AsyncMock

        from printer.agents.sleep.numeric_triggers import KalshiResolutionFeedTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients

        clients = _AsyncMock(spec=TierOneClients)
        clients.get_prediction_broker.side_effect = RuntimeError("kalshi down")

        trigger = KalshiResolutionFeedTrigger(tickers="KXFED-25DEC")
        log = MagicMock()
        baseline = await FEED_BASELINES[trigger.feed](
            trigger, clients, "2026-05-24T05:30:00+00:00", log
        )
        # Fail-safe to None — poller's cold-start path kicks in instead.
        assert baseline is None
        log.warning.assert_called()


class TestFeedLoopCursor:
    async def test_gate_failure_does_not_advance_cursor(self) -> None:
        """A classify_batch crash must leave the cursor untouched so the same
        items are re-evaluated next tick instead of being silently dropped."""
        from unittest.mock import patch

        from printer.agents.sleep import watcher as watcher_mod
        from printer.agents.sleep.feed_pollers import FeedCandidate, FeedPollResult
        from printer.agents.sleep.numeric_triggers import TruthSocialFeedTrigger
        from printer.support.types import FeedSource

        trigger = TruthSocialFeedTrigger(acct="x", relevance_query="tariffs")
        shutdown = asyncio.Event()
        seen_cursors: list[str | None] = []

        async def fake_poller(
            trg: object, cursor: str | None, clients: object, log: object
        ) -> FeedPollResult:
            seen_cursors.append(cursor)
            if len(seen_cursors) >= 3:
                shutdown.set()
            return FeedPollResult(
                new_cursor="post-2",
                candidates=[
                    FeedCandidate(id="post-2", relevance_text="t", reason="r", summary="s")
                ],
            )

        gate = MagicMock()
        gate.classify_batch = AsyncMock(side_effect=RuntimeError("gate crashed"))

        with (
            patch.dict(watcher_mod.FEED_POLLERS, {FeedSource.TRUTH_SOCIAL: fake_poller}),
            patch.object(watcher_mod, "_NON_PRICE_TIER1_INTERVAL", timedelta(milliseconds=5)),
        ):
            await _run_feed_loop(
                trigger=trigger,
                initial_cursor="post-1",
                embedding_gate=gate,
                stop_requested=shutdown,
            )

        # Every tick re-polled from the original cursor — never "post-2".
        assert seen_cursors == ["post-1", "post-1", "post-1"]

    async def test_feed_loop_fires_on_item_visible_after_a_newer_one(self) -> None:
        """An article stamped earlier than one already read still fires when it
        becomes visible later."""
        from unittest.mock import patch

        from printer.agents.sleep import watcher as watcher_mod
        from printer.agents.sleep.feed_pollers import FeedPollResult, _poll_alpaca_news
        from printer.agents.sleep.numeric_triggers import AlpacaNewsFeedTrigger
        from printer.support.types import FeedSource

        start = datetime(2026, 11, 12, 14, 0, tzinfo=UTC)

        def article(article_id: int, offset_seconds: int, symbol: str) -> NewsArticle:
            return make_news_article().model_copy(
                update={
                    "id": article_id,
                    "created_at": start + timedelta(seconds=offset_seconds),
                    "updated_at": start + timedelta(seconds=offset_seconds),
                    "symbols": [symbol],
                }
            )

        news = await NewsFixture.seeded(start)
        await news.fetch(article(9001, 3, "XYZ"))

        cursors: list[str | None] = []

        async def poll_then_reveal_late_item(
            trg: AlpacaNewsFeedTrigger, cursor: str | None, clients: Any, log: Any
        ) -> FeedPollResult:
            result = await _poll_alpaca_news(trg, cursor, clients, log)
            cursors.append(result.new_cursor)
            if len(cursors) == 1:
                await news.fetch(article(1001, -240, "NVDA"))
            return result

        clients = MagicMock()
        clients.get_alpaca_news_stream = AsyncMock(return_value=news.stream)
        store = MagicMock()
        store.trigger_watcher = AsyncMock()

        with patch.dict(
            watcher_mod.FEED_POLLERS, {FeedSource.ALPACA_NEWS: poll_then_reveal_late_item}
        ):
            session = await asyncio.wait_for(
                _run_feed_loop(
                    trigger=AlpacaNewsFeedTrigger(symbols="NVDA"),
                    initial_cursor=start.isoformat(),
                    t1_clients=clients,
                    embedding_gate=MagicMock(),
                    store=store,
                ),
                timeout=5.0,
            )

        # The first poll read past the newer-stamped article before the late one appeared.
        assert cursors == ["1", "2"]
        late_stamp = (start - timedelta(seconds=240)).isoformat()
        fired = session.fire_ctx
        assert fired is not None
        assert fired.trigger_reason == (
            f'alpaca_news:Benzinga {late_stamp}: "Market rallies on Fed news"'
        )
        store.trigger_watcher.assert_awaited_once()


class TestCommitFire:
    async def test_the_first_fire_stands_and_a_stop_writes_nothing(self) -> None:
        """Two loops firing at once both write the row, and the first one's wake
        stands; a later fire, or one after a stop, writes nothing and sets nothing."""
        writes: list[str] = []
        release = asyncio.Event()

        async def trigger_watcher(_watcher_id: str, reason: str) -> None:
            writes.append(reason)
            await release.wait()

        store = MagicMock(trigger_watcher=trigger_watcher)
        session = _watcher_session(store)
        fires = [
            asyncio.create_task(session._commit_fire(label=r, reason=r, summary=r))
            for r in ("first", "second")
        ]
        while len(writes) < 2:
            await asyncio.sleep(0)
        release.set()

        assert await asyncio.gather(*fires) == [True, True]
        assert session.fire_ctx is not None and session.fire_ctx.trigger_reason == "first"
        assert not await session._commit_fire(label="late", reason="late", summary="late")
        stop = asyncio.Event()
        stop.set()
        stopped = _watcher_session(store, stop_requested=stop)
        assert not await stopped._commit_fire(label="s", reason="stopped", summary="s")
        assert writes == ["first", "second"]
        assert stopped.fire_ctx is None and not stopped.fire_event.is_set()


class TestFeedTriggerSetup:
    async def test_dead_gate_degrades_tier1_coverage(
        self,
        tracking_store: TrackingStore,
        embedding_gate: EmbeddingGate,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A gate that can't load must not leave its news condition counted as watched."""
        from printer.agents.sleep.numeric_triggers import AlpacaNewsFeedTrigger, OrderFillTrigger
        from printer.agents.sleep.trigger_eval import TierOneClients

        def broken_load() -> object:
            raise RuntimeError("model file corrupt")

        monkeypatch.setattr("printer.agents.sleep.relevance._load_model", broken_load)
        session = _watcher_session(tracking_store, embedding_gate=embedding_gate)
        plan = OptimizedWatcher(
            order_fill_triggers=[OrderFillTrigger()],
            feed_poll_triggers=[AlpacaNewsFeedTrigger(relevance_query="Fed emergency cut")],
        )
        feed_tasks: list[asyncio.Task[None]] = []

        await session.setup_triggers(AsyncMock(spec=TierOneClients), plan, feed_tasks)

        assert feed_tasks == []
        assert session.feed_triggers == []
        assert session.tier1_covers_prompt is False
        setup_log = cast(MagicMock, session.log).bind.return_value
        setup_log.warning.assert_any_call("feed_triggers_skipped_gate_unavailable", count=1)


# ── WatcherSpec model ────────────────────────────────────────────────────────


class TestWatcherSpecModel:
    def test_defaults(self) -> None:
        spec = WatcherSpec(prompt="test", symbols=["SPY"], baseline="SPY at 500")
        assert spec.poll_seconds == 1800

    def test_poll_seconds_validation(self) -> None:
        with pytest.raises(ValueError):
            WatcherSpec(prompt="test", symbols=["SPY"], baseline="x", poll_seconds=60)
        with pytest.raises(ValueError):
            WatcherSpec(prompt="test", symbols=["SPY"], baseline="x", poll_seconds=30000)

    def test_valid_poll_range(self) -> None:
        spec = WatcherSpec(prompt="test", symbols=["SPY"], baseline="x", poll_seconds=120)
        assert spec.poll_seconds == 120
        spec = WatcherSpec(prompt="test", symbols=["SPY"], baseline="x", poll_seconds=21600)
        assert spec.poll_seconds == 21600

    def test_empty_symbols_allowed(self) -> None:
        """Watchers can monitor news/events without specific symbols."""
        spec = WatcherSpec(prompt="Watch for Fed announcements", symbols=[], baseline="No news")
        assert spec.symbols == []

    def test_script_seconds_bounds(self) -> None:
        def spec(**script_seconds: int) -> WatcherSpec:
            return WatcherSpec(prompt="", symbols=[], baseline="", script="w.py", **script_seconds)

        assert spec().script_seconds == 300
        assert spec(script_seconds=30).script_seconds == 30
        assert spec(script_seconds=21600).script_seconds == 21600
        for out_of_bounds in (29, 21601):
            with pytest.raises(ValidationError):
                spec(script_seconds=out_of_bounds)


# ── WatcherStatus enum ───────────────────────────────────────────────────────


class TestWatcherStatusEnum:
    def test_enum_values(self) -> None:
        assert WatcherStatus.ACTIVE.value == "active"
        assert WatcherStatus.TRIGGERED.value == "triggered"
        assert WatcherStatus.EXPIRED.value == "expired"

    async def test_create_watcher_uses_active_status(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        await tracking_store.create_watcher("s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON)

        active = await tracking_store.get_active_watchers("s1")
        assert len(active) == 1
        assert active[0]["status"] == WatcherStatus.ACTIVE

    async def test_trigger_sets_triggered_status(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )
        await tracking_store.trigger_watcher(wid, "SPY > 505")

        watcher = await tracking_store.get_watcher(wid)
        assert watcher is not None
        assert watcher["status"] == WatcherStatus.TRIGGERED

    async def test_expire_sets_expired_status(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        await tracking_store.create_watcher("s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON)
        await tracking_store.expire_session_watchers("s1")

        all_watchers = await session_watchers(tracking_store, "s1")
        assert len(all_watchers) == 1
        assert all_watchers[0]["status"] == WatcherStatus.EXPIRED


# ── trigger_watcher active guard ─────────────────────────────────────────────


class TestTriggerWatcherActiveGuard:
    async def test_trigger_only_active_watcher(self, tracking_store: TrackingStore) -> None:
        """trigger_watcher should only update watchers with status='active'."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        # Expire it first
        await tracking_store.expire_session_watchers("s1")

        # Now try to trigger — should be a no-op since it's already expired
        await tracking_store.trigger_watcher(wid, "SPY > 505")

        watcher = await tracking_store.get_watcher(wid)
        assert watcher is not None
        # Should still be expired, not triggered
        assert watcher["status"] == WatcherStatus.EXPIRED

    async def test_double_trigger_is_noop(self, tracking_store: TrackingStore) -> None:
        """Triggering an already-triggered watcher should be a no-op."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await tracking_store.trigger_watcher(wid, "SPY > 505")
        await tracking_store.trigger_watcher(wid, "SPY > 510")

        watcher = await tracking_store.get_watcher(wid)
        assert watcher is not None
        assert watcher["trigger_details"] == "SPY > 505"  # First trigger wins


# ── expired_at timestamp ─────────────────────────────────────────────────────


class TestExpiredAtTimestamp:
    async def test_expire_sets_expired_at(self, tracking_store: TrackingStore) -> None:
        """expire_session_watchers should set expired_at timestamp."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        await tracking_store.create_watcher("s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON)

        await tracking_store.expire_session_watchers("s1")

        all_watchers = await session_watchers(tracking_store, "s1")
        assert len(all_watchers) == 1
        assert all_watchers[0]["expired_at"] is not None

    async def test_active_watcher_has_no_expired_at(self, tracking_store: TrackingStore) -> None:
        """Active watchers should not have expired_at set."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        watcher = await tracking_store.get_watcher(wid)
        assert watcher is not None
        assert watcher["expired_at"] is None


# ── get_latest_watcher_check ─────────────────────────────────────────────────


class TestGetLatestWatcherCheck:
    async def test_returns_latest_check(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(tracking_store, wid, 1, False, "check 1", 1000)
        await seed_watcher_check(tracking_store, wid, 2, False, "check 2", 1200)
        await seed_watcher_check(tracking_store, wid, 3, True, "triggered", 900)

        latest = await tracking_store.get_latest_watcher_check(wid)
        assert latest is not None
        assert latest["check_number"] == 3
        assert latest["summary"] == "triggered"
        assert latest["triggered"] is True

    async def test_returns_none_when_no_checks(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        latest = await tracking_store.get_latest_watcher_check(wid)
        assert latest is None


# ── run_id scoping on tool calls ─────────────────────────────────────────────


class TestWatcherCheckIdToolCalls:
    async def test_log_tool_call_with_run_id(self, tracking_store: TrackingStore) -> None:
        """Tool calls logged with run_id should be retrievable via run_id query."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.WATCHER, session_id="s1"
        )

        check_id = "watcher-check-abc"
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_quote",
            args_json='{"symbol": "SPY"}',
            duration_ms=150,
            role="watcher",
            run_id=check_id,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_news",
            args_json='{"symbol": "SPY"}',
            duration_ms=200,
            role="watcher",
            run_id=check_id,
        )

        calls = await tracking_store.get_tool_calls_by_run(check_id)
        assert len(calls) == 2
        tool_names = [c.tool_name for c in calls]
        assert "get_quote" in tool_names
        assert "get_news" in tool_names

    async def test_count_tool_calls_by_run(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.WATCHER, session_id="s1"
        )

        check_id = "watcher-check-xyz"
        for i in range(3):
            await tracking_store.log_tool_call(
                cycle_id=cycle_id,
                tool_name=f"tool_{i}",
                args_json="{}",
                duration_ms=100,
                role="watcher",
                run_id=check_id,
            )

        count = await tracking_store.count_tool_calls_by_run(check_id)
        assert count == 3

    async def test_tool_calls_without_run_id_not_returned(
        self, tracking_store: TrackingStore
    ) -> None:
        """Tool calls without run_id should not appear in run_id queries."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="s1"
        )

        # Log a regular agent tool call (no run_id)
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="place_order",
            args_json="{}",
            duration_ms=500,
            role="agent",
        )
        # Log a watcher tool call with run_id
        check_id = "watcher-check-123"
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_quote",
            args_json="{}",
            duration_ms=100,
            role="watcher",
            run_id=check_id,
        )

        calls = await tracking_store.get_tool_calls_by_run(check_id)
        assert len(calls) == 1
        assert calls[0].tool_name == "get_quote"

    async def test_get_tool_calls_with_run_id_filter(self, tracking_store: TrackingStore) -> None:
        """get_tool_calls with run_id= returns only matching rows."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.WATCHER, session_id="s1"
        )

        run_a = "run-aaa"
        run_b = "run-bbb"
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_quote",
            args_json='{"symbol": "SPY"}',
            duration_ms=100,
            role="watcher",
            run_id=run_a,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_news",
            args_json='{"symbol": "AAPL"}',
            duration_ms=150,
            role="watcher",
            run_id=run_b,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="fetch_webpage",
            args_json='{"url": "https://example.com"}',
            duration_ms=200,
            role="watcher",
            run_id=run_a,
        )

        # Filter by run_id alone
        calls_a = await tracking_store.get_tool_calls(cycle_id, run_id=run_a)
        assert len(calls_a) == 2
        assert {c.tool_name for c in calls_a} == {"get_quote", "fetch_webpage"}

        calls_b = await tracking_store.get_tool_calls(cycle_id, run_id=run_b)
        assert len(calls_b) == 1
        assert calls_b[0].tool_name == "get_news"

    async def test_get_tool_calls_combined_role_and_run_id(
        self, tracking_store: TrackingStore
    ) -> None:
        """Combining role and run_id filters returns only matching rows."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT, session_id="s1"
        )

        run_id = "shared-run"
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_quote",
            args_json="{}",
            duration_ms=100,
            role="watcher",
            run_id=run_id,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="place_order",
            args_json="{}",
            duration_ms=200,
            role="agent",
            run_id=run_id,
        )

        # Filter by both role and run_id
        watcher_calls = await tracking_store.get_tool_calls(
            cycle_id, role=AgentRole.WATCHER, run_id=run_id
        )
        assert len(watcher_calls) == 1
        assert watcher_calls[0].tool_name == "get_quote"

        agent_calls = await tracking_store.get_tool_calls(
            cycle_id, role=AgentRole.AGENT, run_id=run_id
        )
        assert len(agent_calls) == 1
        assert agent_calls[0].tool_name == "place_order"

    async def test_seed_watcher_check_with_explicit_check_id(
        self, tracking_store: TrackingStore
    ) -> None:
        """seed_watcher_check should use the provided check_id instead of generating one."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        spec = WatcherSpec(prompt="Watch SPY", symbols=["SPY"], baseline="SPY at 500")
        wid = await tracking_store.create_watcher(
            "s1", "c1", spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        explicit_id = "my-custom-check-id"
        returned_id = await seed_watcher_check(
            tracking_store,
            watcher_id=wid,
            check_number=1,
            triggered=False,
            summary="ok",
            duration_ms=1000,
            check_id=explicit_id,
        )

        assert returned_id == explicit_id
        check = await tracking_store.get_watcher_check(explicit_id)
        assert check is not None
        assert check["id"] == explicit_id


# Per-check session token registration / deregistration is now owned by
# ``run_role_agent`` (via :func:`registered_run_context`).  Tests for that
# behavior belong with the helper, not the watcher loop.


class TestGetLastWatcherCheckTime:
    async def _seed_two_generations(
        self, store: TrackingStore, *, second_summary: str, second_error: str | None = None
    ) -> str:
        """Two watcher generations in one session, one check each. Returns the
        second check's id — the one the query should find."""
        await store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        spec = WatcherSpec(symbols=["SPY"], prompt="price > 500", baseline="SPY at $499")
        for generation, (summary, error) in enumerate(
            [("older", None), (second_summary, second_error)]
        ):
            watcher_id = await store.create_watcher(
                "s1", cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
            )
            check_id = await seed_watcher_check(
                store,
                watcher_id=watcher_id,
                check_number=1,
                triggered=False,
                duration_ms=100,
                summary=summary,
                error=error,
            )
            if generation == 1:
                return check_id
        raise AssertionError

    async def _assert_finds(self, store: TrackingStore, check_id: str) -> None:
        check = await store.get_watcher_check(check_id)
        assert check is not None
        assert await store.get_last_watcher_check_time("s1") == datetime.fromisoformat(
            check["timestamp"]
        )

    async def test_returns_latest_across_watcher_generations(
        self, tracking_store: TrackingStore
    ) -> None:
        newer = await self._seed_two_generations(tracking_store, second_summary="newer")
        await self._assert_finds(tracking_store, newer)

    async def test_counts_checks_without_a_summary(self, tracking_store: TrackingStore) -> None:
        """An errored check still consumed a poll interval, unlike the seed query."""
        errored = await self._seed_two_generations(
            tracking_store, second_summary="", second_error="boom"
        )
        await self._assert_finds(tracking_store, errored)

    async def test_returns_none_when_no_checks(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        assert await tracking_store.get_last_watcher_check_time("s1") is None


class TestGetLastWatcherCheckSeed:
    async def test_returns_most_recent_non_empty_summary(
        self, tracking_store: TrackingStore
    ) -> None:
        """Should return the most recent non-empty summary across all watchers in a session."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        spec = WatcherSpec(symbols=["SPY"], prompt="price > 500", baseline="SPY at $499")

        # First watcher with a check
        w1 = await tracking_store.create_watcher(
            "s1", cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )
        await seed_watcher_check(
            tracking_store,
            watcher_id=w1,
            check_number=1,
            triggered=False,
            duration_ms=100,
            summary="first summary",
        )

        # Second watcher with a later check
        w2 = await tracking_store.create_watcher(
            "s1", cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )
        await seed_watcher_check(
            tracking_store,
            watcher_id=w2,
            check_number=1,
            triggered=False,
            duration_ms=100,
            summary="latest summary",
        )

        summary, timestamp = await tracking_store.get_last_watcher_check_seed("s1")
        assert summary == "latest summary"
        assert timestamp is not None
        assert timestamp.tzinfo is not None

    async def test_skips_empty_summaries(self, tracking_store: TrackingStore) -> None:
        """Should skip empty summaries and return the most recent non-empty one."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        spec = WatcherSpec(symbols=["SPY"], prompt="price > 500", baseline="SPY at $499")
        w1 = await tracking_store.create_watcher(
            "s1", cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(
            tracking_store,
            watcher_id=w1,
            check_number=1,
            triggered=False,
            duration_ms=100,
            summary="good summary",
        )
        await seed_watcher_check(
            tracking_store,
            watcher_id=w1,
            check_number=2,
            triggered=False,
            duration_ms=100,
            summary="",
        )

        summary, timestamp = await tracking_store.get_last_watcher_check_seed("s1")
        assert summary == "good summary"
        assert timestamp is not None

    async def test_returns_empty_when_no_checks(self, tracking_store: TrackingStore) -> None:
        """Should return empty/None when no watcher checks exist."""
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")

        summary, timestamp = await tracking_store.get_last_watcher_check_seed("s1")
        assert summary == ""
        assert timestamp is None

    async def test_timeout_is_not_seeded_as_a_market_observation(
        self, tracking_store: TrackingStore
    ) -> None:
        """The timeout path records summary="timeout", which is not an observation.

        It is non-empty, so it would otherwise win the recency ordering and be
        handed to the next watcher as the last observed market state.
        """
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )
        spec = WatcherSpec(symbols=["SPY"], prompt="price > 500", baseline="SPY at $499")
        w1 = await tracking_store.create_watcher(
            "s1", cycle_id, spec, triggers_json=EMPTY_TRIGGERS_JSON
        )

        await seed_watcher_check(
            tracking_store,
            watcher_id=w1,
            check_number=1,
            triggered=False,
            duration_ms=100,
            summary="SPY at 501, holding",
        )
        await seed_watcher_check(
            tracking_store,
            watcher_id=w1,
            check_number=2,
            triggered=False,
            duration_ms=100,
            summary="timeout",
            error="timeout",
        )

        summary, timestamp = await tracking_store.get_last_watcher_check_seed("s1")
        assert summary == "SPY at 501, holding"
        assert timestamp is not None


class TestBuildWatcherUserPrompt:
    def _spec(self) -> WatcherSpec:
        # No baseline: these tests cover the Previous Check section alone.
        return WatcherSpec(symbols=["SPY"], prompt="SPY drops below 500", baseline="")

    def test_previous_check_includes_timestamp_when_provided(self) -> None:
        """The Previous Check section header should embed the recorded-at timestamp."""
        ts = datetime(2026, 5, 22, 18, 26, tzinfo=UTC)
        prompt = _build_watcher_user_prompt(
            self._spec(),
            check_number=1,
            watching_seconds=10800,
            previous_summary="Check #1, 2h mark: SPY $747.67",
            previous_summary_timestamp=ts,
        )
        assert "## Previous Check (recorded " in prompt
        assert "2026-05-22 18:26" in prompt
        assert "Check #1, 2h mark: SPY $747.67" in prompt

    def test_previous_check_without_timestamp_falls_back(self) -> None:
        """When no timestamp is available the bare ``## Previous Check`` header still renders."""
        prompt = _build_watcher_user_prompt(
            self._spec(),
            check_number=1,
            watching_seconds=600,
            previous_summary="something happened",
            previous_summary_timestamp=None,
        )
        assert "## Previous Check\n" in prompt
        assert "(recorded" not in prompt
        assert "something happened" in prompt

    def test_no_previous_section_when_summary_empty(self) -> None:
        """Empty summary omits the section entirely, regardless of timestamp."""
        ts = datetime(2026, 5, 22, 18, 26, tzinfo=UTC)
        prompt = _build_watcher_user_prompt(
            self._spec(),
            check_number=1,
            watching_seconds=0,
            previous_summary="",
            previous_summary_timestamp=ts,
        )
        assert "## Previous Check" not in prompt


# ── advisor auto-invoke (verify_proposed_fire) ───────────────────────────────


def _stub_advisor_verdict(harness: AsyncMock, verdict: AdvisorVerdict) -> None:
    harness.run.return_value = AgentResult(output="", exit_code=0, structured_output=verdict)


async def _run_verify(
    harness: AsyncMock,
    store: TrackingStore,
    check_id: str = "check-1",
    fail_open: bool = True,
) -> AdvisorOverride | None:

    return await verify_proposed_fire(
        proposed_reason="SPY mid 719.95 below 720 threshold",
        proposed_summary="SPY $719.95 (-0.01%)",
        check_id=check_id,
        parent_run_id=check_id,
        cycle_id="c1",
        session_id="s1",
        store=store,
        settings=make_settings(),
        advisor_harness=harness,
        log=MagicMock(),
        run_context_registry=RunContextRegistry(),
        mcp_http_url=MCP_HTTP_URL,
        watch=None,
        fail_open=fail_open,
    )


class TestAdvisorAutoInvoke:
    async def test_agree_returns_none(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        _stub_advisor_verdict(mock_harness, AdvisorVerdict(agree=True, reason="clean cross"))
        assert await _run_verify(mock_harness, tracking_store) is None

    async def test_disagree_returns_override_reason(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        _stub_advisor_verdict(
            mock_harness,
            AdvisorVerdict(
                agree=False,
                reason="Threshold crossed by 0.01% on what looks like stale data.",
                suggested_action="wait for confirmation",
            ),
        )
        override = await _run_verify(mock_harness, tracking_store)
        assert override is not None
        assert "stale data" in override.reason

    # A consult this check stands in for the auto-verify only if it returned a
    # verdict — an errored or refused one (both record an error) did not.
    @pytest.mark.parametrize(
        ("consult_errors", "verified"),
        [([None], False), (["no verdict"], True), (["no verdict", None], False)],
    )
    async def test_consult_this_check_skips_only_with_a_verdict(
        self,
        mock_harness: AsyncMock,
        tracking_store: TrackingStore,
        consult_errors: list[str | None],
        verified: bool,
    ) -> None:
        for error in consult_errors:
            await _consult(tracking_store, "check-3", error=error)
        _stub_advisor_verdict(mock_harness, AdvisorVerdict(agree=False, reason="real override"))
        override = await _run_verify(mock_harness, tracking_store, check_id="check-3")
        assert override == (AdvisorOverride("real override") if verified else None)
        assert mock_harness.run.call_count == int(verified)

    async def test_consult_in_different_run_id_does_not_skip(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """Prior consult under a different run_id must NOT skip this check."""
        await _consult(tracking_store, "other-check")
        _stub_advisor_verdict(mock_harness, AdvisorVerdict(agree=False, reason="real override"))
        override = await _run_verify(mock_harness, tracking_store, check_id="check-X")
        assert override == AdvisorOverride("real override")
        mock_harness.run.assert_called_once()

    # ConnectionError is an OSError and gets absorbed inside run_role_agent
    # (missing-verdict path); ValueError escapes it (raise path). Both must
    # resolve through fail_open — the raise path used to bypass it entirely.
    @pytest.mark.parametrize(
        "failure", [ConnectionError("advisor unreachable"), ValueError("bug in the advisor path")]
    )
    async def test_advisor_failure_returns_none(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, failure: Exception
    ) -> None:
        """fail_open=True → advisor failure returns None so the fire stands."""
        mock_harness.run.side_effect = failure
        assert await _run_verify(mock_harness, tracking_store) is None

    @pytest.mark.parametrize(
        "failure", [ConnectionError("advisor unreachable"), ValueError("bug in the advisor path")]
    )
    async def test_fail_closed_suppresses_on_advisor_failure(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore, failure: Exception
    ) -> None:
        """fail_open=False → advisor failure drops the fire unchecked."""
        mock_harness.run.side_effect = failure
        override = await _run_verify(mock_harness, tracking_store, fail_open=False)
        assert override is not None and not override.checked

    async def test_dedup_lookup_failure_resolves_through_fail_open(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """The dedup lookup sits inside the guard — a DB error can't escape it."""
        import sqlite3
        from unittest.mock import patch

        with patch.object(
            tracking_store, "tool_call_succeeded", side_effect=sqlite3.OperationalError("db locked")
        ):
            override = await _run_verify(mock_harness, tracking_store, fail_open=False)
        assert override is not None and not override.checked
        mock_harness.run.assert_not_called()

    async def test_fail_closed_agree_still_fires(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """fail_open=False only changes the error path — an agree verdict fires."""
        _stub_advisor_verdict(mock_harness, AdvisorVerdict(agree=True, reason="clean cross"))
        assert await _run_verify(mock_harness, tracking_store, fail_open=False) is None

    async def test_noop_harness_never_suppresses(
        self, mock_harness: AsyncMock, tracking_store: TrackingStore
    ) -> None:
        """Absent advisor (NOOP harness) ≠ errored advisor — fire stands even fail-closed."""
        mock_harness.harness_type = AgentHarnessType.NOOP
        assert await _run_verify(mock_harness, tracking_store, fail_open=False) is None
        mock_harness.run.assert_not_called()


class TestFailureRetryInterval:
    """A failed check must not cost a full poll interval (a 1.4s rate-limit
    error once bought 6 hours of blindness) — but capacity caps never retry
    sooner, and the ladder is capped so an outage can't multiply call volume."""

    def test_transient_failures_shorten_bounded(self) -> None:
        from printer.agents.sleep.watcher import _next_check_interval

        long_poll = 21_600
        assert _next_check_interval(long_poll, 0, capacity_failure=False) == 21_600
        assert _next_check_interval(long_poll, 1, capacity_failure=False) == 300
        assert _next_check_interval(long_poll, 2, capacity_failure=False) == 600
        assert _next_check_interval(long_poll, 3, capacity_failure=False) == 1200
        # Cap reached — back to full cadence, not endless fast retries.
        assert _next_check_interval(long_poll, 4, capacity_failure=False) == 21_600

    def test_capacity_failures_never_shorten(self) -> None:
        from printer.agents.sleep.watcher import _next_check_interval

        for n in range(1, 6):
            assert _next_check_interval(21_600, n, capacity_failure=True) == 21_600

    def test_retry_only_tightens(self) -> None:
        from printer.agents.sleep.watcher import _next_check_interval

        # A base cadence already faster than the retry ladder stays as-is.
        assert _next_check_interval(120, 1, capacity_failure=False) == 120
        # The test suite's zero-interval hook keeps the loop from waiting.
        assert _next_check_interval(0, 1, capacity_failure=False) == 0

    def test_capacity_flag_set_from_rate_limited_role_result(
        self, tracking_store: TrackingStore
    ) -> None:
        # Wiring check without asyncio plumbing: the flag comes from
        # RoleRunResult.rate_limited only when parsing produced nothing.
        from printer.agents.role_run import RoleRunResult

        capped: RoleRunResult[WatcherCheckResult] = RoleRunResult(
            parsed=None,
            run_id="r1",
            success=False,
            error="Agent run aborted: rate_limit mid-stream",
            error_type="rate_limit",
        )
        assert capped.rate_limited is True
        clean: RoleRunResult[WatcherCheckResult] = RoleRunResult(
            parsed=None, run_id="r2", success=False, error="boom"
        )
        assert clean.rate_limited is False


class TestFastPathFailedSurfaced:
    @pytest.mark.parametrize(
        ("optimizer", "run_id"),
        [
            (AsyncMock(return_value=(None, "opt-run-1")), "opt-run-1"),
            (AsyncMock(side_effect=RuntimeError("optimizer exploded")), None),
        ],
        ids=["no_plan", "raised"],
    )
    async def test_optimizer_failure_reaches_summary(
        self,
        watcher_spec: WatcherSpec,
        tracking_store: TrackingStore,
        run_context_registry: RunContextRegistry,
        optimizer: AsyncMock,
        run_id: str | None,
    ) -> None:
        """A failed optimizer run must not be indistinguishable from a
        legitimately-empty trigger extraction — the summary says the fast
        path was unarmed. One that raises doesn't end the sleep, and the
        watcher links no optimizer run."""
        shutdown = asyncio.Event()
        await tracking_store.create_session("s1", "test", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="s1"
        )

        async def quiet_check(**kwargs: object) -> RoleRunResult[WatcherCheckResult]:
            return await _mocked_role_run(
                tracking_store,
                WatcherCheckResult(triggered=False, summary="quiet"),
                run_id=str(kwargs["run_id"]),
            )

        watcher_spec.poll_seconds = 0
        from unittest.mock import patch

        log = MagicMock()
        with (
            patch("printer.agents.sleep.watcher.optimize_watcher", optimizer),
            patch("printer.agents.sleep.watcher.run_role_agent", side_effect=quiet_check),
        ):
            result = await _watch(
                _watcher_config(spec=watcher_spec),
                0.2,
                tracking_store,
                shutdown,
                run_context_registry,
                settings=make_settings(),
                log=log,
            )

        assert isinstance(result, WatcherSleepSummary)
        assert result.fast_path_failed is True
        [watcher] = await session_watchers(tracking_store, "s1")
        assert watcher["optimizer_run_id"] == run_id
        if run_id is None:
            log.warning.assert_any_call("optimizer_unexpected_error", exc_info=True)
