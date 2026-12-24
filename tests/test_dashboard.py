"""Tests for the web dashboard."""

import base64
import hashlib
import importlib.metadata
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from html import unescape
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog
from fastapi import FastAPI

import printer.dashboard
from printer.brokers import BrokerName, SessionBrokers
from printer.config import LIVE_ALLOCATION_WARNING, UNBOUNDED_WARNING, RiskLimits, Settings
from printer.core.manager import LiquidationInProgressError, LiquidationResult, StrategyManager
from printer.core.reconciliation import run_reconciliation
from printer.core.strategy import Strategy, StrategyCatalog, StrategyNotFoundError
from printer.dashboard.deps import dashboard_state, get_mcp_host
from printer.dashboard.routes._data import (
    LiveSessionMetrics,
    build_session_rows,
    build_summary,
    home_figures,
)
from printer.dashboard.routes.charts import _downsample, _to_chart_points
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness, ClaudeCodeLogin
from printer.support.credentials import Credential, Credentials, CredentialState
from printer.support.model_config import RoleConfig
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.support.utils import generate_id
from printer.tracking._runs import BudgetMetrics, TokenMetrics
from printer.tracking.metrics import compute_alpha
from printer.tracking.models import (
    CycleStatus,
    OperatorOutcome,
    PortfolioSnapshot,
    ResumeReason,
    Session,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import MarketClock, OrderSide, Position
from printer.trading.sessions import trading_day_anchor
from tests.agent_fakes import FakeOpenAIAuth
from tests.conftest import TEST_HASH as _TEST_HASH
from tests.conftest import dashboard_client as _client
from tests.helpers import (
    EMPTY_TRIGGERS_JSON,
    ROW_EQUITY,
    account_surfaces,
    app_over_credentials,
    at_et,
    attention_needs_you,
    backdate_runs,
    backdate_session,
    backdate_session_end,
    captured_sql,
    claude_sign_in,
    complete_seeded_dream,
    complete_seeded_ops_run,
    fake_services,
    make_settings,
    make_strategy,
    mock_alpaca_client,
    money,
    override_services,
    record_agent_run,
    run_capped,
    run_served,
    seed_cycle,
    seed_dream,
    seed_dream_screen,
    seed_feedback,
    seed_light_dream_entry,
    seed_ops_finding,
    seed_ops_run,
    seed_position,
    seed_rate_limited,
    seed_recorded_close,
    seed_report_cycle,
    seed_session,
    seed_snapshot_at,
    seed_watcher_check,
    status_badge_html,
    summary_tiles,
    tool_mcp_host,
)


def _connected_alpaca() -> AsyncMock:
    """Create a mock AlpacaClient with market clock data."""
    mock = AsyncMock()
    mock.name = BrokerName.ALPACA
    now = datetime(2024, 6, 15, 14, 30, tzinfo=UTC)
    mock.get_clock.return_value = MarketClock(
        timestamp=now,
        is_open=True,
        next_open=now.replace(hour=9, minute=30),
        next_close=now.replace(hour=16, minute=0),
    )
    return mock


async def _seed_trade(
    store: TrackingStore,
    cycle_id: str,
    *,
    session_id: str = "sess1",
    order_id: str | None = None,
    thesis: str | None = None,
    invalidation: str | None = None,
) -> str:
    """Record an order via the orders table."""
    if order_id is None:
        order_id = generate_id()
    await store.record_session_order(
        order_id=order_id,
        client_order_id=f"ptr-{session_id[:8]}-{order_id}",
        session_id=session_id,
        strategy_name="test-strategy",
        symbol="AAPL",
        side="buy",
        qty=Decimal("10"),
        order_type="market",
        cycle_id=cycle_id,
        thesis=thesis,
        invalidation=invalidation,
    )
    await store.virtual_book.record_fill(order_id, Decimal("10"), Decimal("150.00"))
    await store.virtual_book.record_order_status(order_id, "filled")
    return order_id


async def _seed_tool_call(store: TrackingStore, cycle_id: str, error: str | None = None) -> str:
    """Log a tool call in the store."""
    return await store.log_tool_call(
        cycle_id=cycle_id,
        tool_name="get_account",
        args_json=json.dumps({}),
        duration_ms=150,
        error=error,
        result_text=None if error else "Account info retrieved",
    )


@dataclass
class _FakeWatcher:
    """Satisfies the _WatcherLike protocol for testing."""

    prompt: str = "Watch for SPY drop > 1%"
    symbols: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    poll_seconds: int = 60
    baseline: str = "SPY at 500, QQQ at 430"


async def _seed_watcher(store: TrackingStore, session_id: str, cycle_id: str) -> str:
    """Create a watcher and return its ID."""
    return await store.create_watcher(
        session_id, cycle_id, _FakeWatcher(), triggers_json=EMPTY_TRIGGERS_JSON
    )


async def _seed_watcher_check(
    store: TrackingStore, watcher_id: str, check_number: int = 1, triggered: bool = False
) -> str:
    """Log a watcher check and return its ID."""
    return await seed_watcher_check(
        store,
        watcher_id=watcher_id,
        check_number=check_number,
        triggered=triggered,
        summary="SPY at $450.25, QQQ at $380.10",
        duration_ms=5000,
    )


_UNLOADED_CONFIRM = (
    "Its strategy file couldn't be loaded, so its capital isn't shown. "
    "It runs in LIVE mode, and any order it places uses real money."
)


class TestSessionsPage:
    async def test_renders(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Printer" in resp.text

    async def test_shows_sessions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert sid[:12] in resp.text
            assert "test-strategy" in resp.text

    async def test_empty_state(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "No sessions found" in resp.text

    async def test_a_recorded_close_shows_on_any_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A stock session gains the Settlements tab once it has a settlement; the
        row names who recorded it, and the note prints as text."""
        closed = await seed_session(tracking_store)
        await seed_recorded_close(
            tracking_store, closed, "EXMPL", "10", "100", "110", note="<b>sold</b> on the app"
        )
        plain = await seed_session(tracking_store)
        async with _client(make_app()) as client:
            page = (await client.get(f"/sessions/{closed}")).text
            rows = (await client.get(f"/partials/sessions/{closed}/settlements")).text
            other = (await client.get(f"/sessions/{plain}")).text

        assert "Settlements (1)" in page
        assert "Settlements (" not in other
        assert "Closed outside Printer, by operator" in rows
        assert "&lt;b&gt;sold&lt;/b&gt; on the app" in rows
        assert "<b>sold</b>" not in rows

    async def test_live_sessions_lead_and_the_stopped_fold_below(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Stopped sessions wait, closed, under Stopped (N); in the table their Resume
        is quiet, where the session's own page keeps it the main control."""
        live = await seed_session(tracking_store)
        stopped = await seed_session(tracking_store)
        await tracking_store.complete_session(stopped, status=SessionStatus.STOPPED)
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
            detail = (await client.get(f"/sessions/{stopped}")).text
        active = page.index('<h2 class="group-title">Active <span class="dim">1</span></h2>')
        fold = page.index('<details id="stopped-sessions" class="section-fold group-fold">')
        assert active < page.index(f'href="/sessions/{live}"') < fold
        assert fold < page.index(f'href="/sessions/{stopped}"')
        resume = f'hx-post="/api/sessions/{stopped}/resume"'
        assert f'<button class="outline secondary btn-sm"\n        {resume}' in page
        assert f'<button class="outline primary btn-sm"\n        {resume}' in detail

    async def test_says_the_checkboxes_drive_the_compare_chart(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        await seed_session(tracking_store)
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        assert (
            '<th style="width:2rem" title="Tick sessions to compare them on the chart above">'
            in page
        )
        assert "Tick sessions in the table to compare them" in page

    async def test_start_dialog_cards_start_only_from_their_button(
        self, make_app: Callable[..., FastAPI]
    ):
        """Tapping a card to read its description must not start that strategy."""
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        cards = re.findall(r'<div class="strategy-card"[^>]*>', resp.text)
        assert cards
        assert not [c for c in cards if "onclick" in c or "onkeydown" in c]
        starts = re.findall(r'<button type="submit" class="btn-sm"[^>]*>Start</button>', resp.text)
        assert len(starts) == len(cards)

    @pytest.mark.parametrize(
        ("mode", "warnings"),
        [
            (TradingMode.PAPER, [UNBOUNDED_WARNING, None, None]),
            (TradingMode.LIVE, [LIVE_ALLOCATION_WARNING, LIVE_ALLOCATION_WARNING, None]),
        ],
    )
    async def test_start_dialog_warns_on_strategies_that_need_an_allocation(
        self,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        mode: TradingMode,
        warnings: list[str | None],
    ):
        """Paper flags a strategy only the account bounds; live, every one without an
        allocation, which it refuses to start."""
        bare = make_strategy(name="bare")
        limited = make_strategy(name="limited", risk=RiskLimits(max_positions=3))
        funded = make_strategy(name="funded", capital_allocation=Decimal("1"))
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([bare, limited, funded], []),
        )
        app = make_app(settings={"trading_mode": mode, **_SIGNED_IN})
        async with _client(app) as client:
            page = (await client.get("/")).text
        cards = page.split('<div class="strategy-card"')[1:]
        shown = [
            next((w for w in (UNBOUNDED_WARNING, LIVE_ALLOCATION_WARNING) if w in card), None)
            for card in cards
        ]
        assert shown == warnings

    async def test_the_start_dialog_lists_a_file_it_cant_load_with_why(
        self, make_app: Callable[..., FastAPI], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """A copy saved as my.strategy.yml would otherwise vanish from the dialog, with
        the reason only in the server log. It is listed, and can't be started."""
        (tmp_path / "noop.yml").write_text("name: noop\nharness: noop\nstrategy: x\n")
        (tmp_path / "example-copy.v2.yml").write_text("name: example-copy.v2\nharness: noop\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        async with _client(make_app()) as client:
            page = (await client.get("/")).text

        dialog = page[page.index('<dialog id="strategy-dialog">') :]
        dialog = dialog[: dialog.index("</dialog>")]
        skipped = dialog[dialog.index('class="strategy-skipped"') :]
        assert (
            "<code>example-copy.v2.yml</code>: Invalid strategy name: &#39;example-copy.v2&#39;."
            in skipped
        )
        assert 'value="example-copy.v2"' not in dialog
        assert 'data-name="noop"' in dialog

    @pytest.mark.parametrize(
        ("broken", "summary"),
        [(1, "1 strategy file didn't load"), (2, "2 strategy files didn't load")],
    )
    async def test_the_files_it_cant_load_fold_under_one_closed_line(
        self,
        make_app: Callable[..., FastAPI],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        broken: int,
        summary: str,
    ):
        """Open, the list would take the phone's dialog, and grow with every file: closed,
        it's one line that opens to the list, with no script."""
        (tmp_path / "noop.yml").write_text("name: noop\nharness: noop\nstrategy: x\n")
        for n in range(broken):
            (tmp_path / f"example-{n}.v2.yml").write_text(f"name: example-{n}.v2\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        async with _client(make_app()) as client:
            page = (await client.get("/")).text

        skipped = page[page.index('<details class="strategy-skipped">') :]
        skipped = skipped[: skipped.index("</details>")]
        assert f"<summary>{summary}</summary>" in skipped
        assert skipped.count("<li>") == broken

    @pytest.mark.parametrize(
        ("mode", "chip", "title", "rule"),
        [
            (TradingMode.PAPER, "paper", "<title>Sessions", '<header class="topbar">'),
            (
                TradingMode.LIVE,
                "live · real money",
                "<title>LIVE · Sessions",
                '<header class="topbar topbar-live">',
            ),
        ],
    )
    async def test_header_shows_the_trading_mode(
        self, make_app: Callable[..., FastAPI], mode: TradingMode, chip: str, title: str, rule: str
    ):
        """The shared header says whether orders use real money, outside the phone menu;
        live mode also leads the tab title and draws a red rule along the top bar."""
        app = make_app(settings={"trading_mode": mode})
        async with _client(app) as client:
            page = (await client.get("/")).text
        header = page[: page.index('id="nav-toggle"')]
        assert f'class="market-badge mode-badge mode-{mode}"' in header
        assert f">{chip}</span>" in header
        assert title in page
        assert rule in page

    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_login_card_says_live(self, make_app: Callable[..., FastAPI], mode: TradingMode):
        app = make_app(settings={"trading_mode": mode})
        async with _client(app) as client:
            await client.post("/logout")
            page = (await client.get("/login")).text
        live = mode is TradingMode.LIVE
        assert ("<title>LIVE · Login" in page) is live
        assert ('title="Live trading: real money">live · real money</span>' in page) is live

    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_start_and_resume_ask_first_only_in_live_mode(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        mode: TradingMode,
    ):
        """Live, Start names the real capital and Resume the mode before acting; paper
        keeps both one click."""
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        funded = make_strategy(name="funded", capital_allocation=Decimal("1000"))
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([funded], []),
        )

        monkeypatch.setattr(
            "printer.dashboard.routes._setup.load_strategy",
            lambda name, **_: make_strategy(
                name="test-strategy", capital_allocation=Decimal("1000")
            ),
        )
        app = make_app(settings={"trading_mode": mode})
        async with _client(app) as client:
            page = (await client.get("/")).text
        start = re.search(r'<form hx-post="/api/strategies/start"[^>]*>', page)
        resume = re.search(r'<button[^>]*hx-post="/api/sessions/[^"]+/resume"[^>]*>', page)
        assert start is not None and resume is not None
        if mode is TradingMode.PAPER:
            assert "hx-confirm" not in start.group(0) + resume.group(0)
            return
        assert 'hx-confirm="It trades in LIVE mode with $1,000 of real capital."' in start.group(0)
        assert 'data-confirm-title="Start funded?" data-confirm-ok="Start"' in start.group(0)
        assert 'hx-confirm="It trades in LIVE mode with $1,000 of real capital."' in resume.group(0)
        assert 'data-confirm-title="Resume test-strategy?"' in resume.group(0)

    @pytest.mark.parametrize("where", ["home", "session"])
    async def test_live_resume_names_the_allocation_it_will_run_on(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        where: str,
    ):
        """Not the equity it last recorded: a resume loads the strategy file, whose live
        allocation the operator may have changed since."""
        sid = await seed_session(tracking_store)
        await seed_snapshot_at(
            tracking_store, sid, datetime.now(UTC), Decimal("0"), capital_allocation=Decimal("5000")
        )
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        current = make_strategy(name="test-strategy", capital_allocation=Decimal("1000"))

        monkeypatch.setattr(
            "printer.dashboard.routes._setup.load_strategy", lambda name, **_: current
        )
        app = make_app(settings={"trading_mode": TradingMode.LIVE})
        async with _client(app) as client:
            page = (await client.get("/" if where == "home" else f"/sessions/{sid}")).text
        resume = re.search(r'<button[^>]*hx-post="/api/sessions/[^"]+/resume"[^>]*>', page)
        assert resume is not None
        assert 'hx-confirm="It trades in LIVE mode with $1,000 of real capital."' in resume.group(0)

    @pytest.mark.parametrize("where", ["home", "session"])
    @pytest.mark.parametrize(
        ("load", "confirm"),
        [
            (StrategyNotFoundError("test-strategy", []), _UNLOADED_CONFIRM),
            (ValueError("invalid YAML"), _UNLOADED_CONFIRM),
            (make_strategy(name="test-strategy"), "It trades in LIVE mode with real money."),
        ],
        ids=["missing", "invalid", "unallocated"],
    )
    async def test_live_resume_asks_first_without_a_capital_figure(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        where: str,
        load: Exception | Strategy,
        confirm: str,
    ):
        """Fails closed: a file fixed between render and click resumes live, so Resume
        asks first whether or not the page could name the capital."""
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)

        def load_strategy(name: str, **_: object) -> Strategy:
            if isinstance(load, Exception):
                raise load
            return load

        monkeypatch.setattr("printer.dashboard.routes._setup.load_strategy", load_strategy)
        app = make_app(settings={"trading_mode": TradingMode.LIVE})
        async with _client(app) as client:
            page = (await client.get("/" if where == "home" else f"/sessions/{sid}")).text
        resume = re.search(r'<button[^>]*hx-post="/api/sessions/[^"]+/resume"[^>]*>', page)
        assert resume is not None
        assert f'hx-confirm="{confirm}"' in unescape(resume.group(0))
        assert 'data-confirm-title="Resume test-strategy?"' in resume.group(0)

    async def test_start_card_states_its_capital_and_limits(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        sized = make_strategy(
            name="sized",
            capital_allocation=Decimal("10000"),
            risk=RiskLimits(
                max_positions=8,
                max_position_value_pct=Decimal("20"),
                max_exposure=Decimal("9000"),
                max_drawdown=Decimal("0.15"),
            ),
        )
        bare = make_strategy(name="bare")
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([sized, bare], []),
        )
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        facts = re.findall(r'<p class="strategy-facts">([^<]*)</p>', page)
        sized_facts = (
            "$10,000 allocated · max 8 positions · max $2,000 per position · max $9,000 exposure"
            " · max 15% drawdown"
        )
        assert facts == [sized_facts, "the whole broker account"]

    async def test_live_card_without_an_allocation_cannot_start(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        """Its Start is disabled with the refusal as its reason, shown once."""
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([make_strategy(name="bare")], []),
        )
        app = make_app(settings={"trading_mode": TradingMode.LIVE})
        async with _client(app) as client:
            page = (await client.get("/")).text
        assert (
            f'<button type="submit" class="btn-sm" disabled title="{LIVE_ALLOCATION_WARNING}">'
            in page
        )
        assert page.count(f'<p class="strategy-warning">{LIVE_ALLOCATION_WARNING}</p>') == 1

    async def test_stale_note_sits_outside_the_phone_menu(self, make_app: Callable[..., FastAPI]):
        """The phone collapses the "Updated" stamp into its menu; the stale note
        that stands in for it must stay in the top row, hidden until a refresh fails."""
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
            note = page.index('<small id="stale-note" class="stale-note warning" hidden></small>')
            assert note < page.index('id="nav-toggle"')

    async def test_failed_last_cycle_flagged(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A session whose last cycle failed gets a needs-attention marker."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, CycleStatus.FAILED, error="boom")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Last cycle failed" in resp.text

    async def test_stopped_session_failure_not_flagged(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A retired session's old failure is history, not something to act on."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, CycleStatus.FAILED, error="boom")
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        assert "Last cycle failed" not in resp.text


async def _backdate_stop(store: TrackingStore, session_id: str, *, days: int) -> None:
    """Move a stopped session's end and its stop record into the past."""
    await backdate_session_end(store, session_id, days=days)
    await store._conn.execute(
        "UPDATE session_lifecycle_events SET created_at = ? WHERE session_id = ?",
        ((datetime.now(UTC) - timedelta(days=days)).isoformat(), session_id),
    )
    await store._conn.commit()


async def _backdate_finding(store: TrackingStore, finding_id: str, *, days: int) -> None:
    when = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    await store._conn.execute(
        "UPDATE ops_findings SET created_at = ? WHERE id = ?", (when, finding_id)
    )
    await store._conn.commit()


# A model sign-in (an Anthropic API key) beside the test Alpaca keys: setup is done.
_SIGNED_IN = {"anthropic_api_key": "sk"}
# Scheduled ops reviews off.
_OFF = {"ops_monitor_enabled": False}


def _badge_count(html: str) -> int:
    match = re.search(r'id="ops-badge"[^>]*data-count="(\d+)"', html)
    assert match, html
    return int(match.group(1))


def _broker_position(symbol: str, *, qty: str = "10", price: str = "100") -> Position:
    return Position(
        symbol=symbol,
        qty=Decimal(qty),
        side=OrderSide.BUY,
        avg_entry_price=Decimal(price),
        cost_basis=Decimal(qty) * Decimal(price),
        realized_pnl=Decimal("0"),
    )


async def _reconcile(store: TrackingStore, alpaca: AsyncMock) -> None:
    """One full reconciliation pass against *alpaca*, as the background loop runs it."""
    await run_reconciliation(
        store, make_settings(), structlog.get_logger(), brokers={BrokerName.ALPACA: alpaca}
    )


class TestAttentionLine:
    async def test_all_clear_is_one_dim_line(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        await seed_session(tracking_store)
        # A warning finding and an open issue are counted, never raised as needs-you.
        await seed_ops_finding(tracking_store, "warn0001", severity="warning")
        stopped = await seed_session(tracking_store)
        await seed_feedback(tracking_store, stopped, "issue", ago=timedelta(days=2))
        app = make_app(settings=_SIGNED_IN)
        async with _client(app) as client:
            page = (await client.get("/")).text
            badge = (await client.get("/partials/ops-badge")).text
        assert attention_needs_you(page) == []
        assert '<li class="attention-clear status-dot">All clear</li>' in page
        for item in ("2 active", "1 open finding", "1 open agent feedback"):
            assert f">{item}</a>" in page, item
        assert _badge_count(badge) == 0
        assert " hidden" in badge

    async def test_feedback_outside_the_queue_is_not_counted(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Observations never wait in the queue, and a triaged issue has left it."""
        sid = await seed_session(tracking_store)
        await seed_feedback(tracking_store, sid, "observation")
        done = await seed_feedback(tracking_store, sid, "issue")
        await tracking_store.set_feedback_outcome(done, OperatorOutcome.RESOLVED)
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
        assert '<a href="/ops#feedback">no open agent feedback</a>' in page

    async def test_needs_you_items_and_badge(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        now = datetime.now(UTC)
        failing = await seed_session(tracking_store)
        await tracking_store.set_streak_starts(
            failing,
            rate_limited_since=None,
            failing_since=now - timedelta(minutes=45),
            failing_reason=None,
        )
        # A streak under 30 minutes may clear itself: not raised yet.
        fresh = await seed_session(tracking_store)
        await tracking_store.set_streak_starts(
            fresh,
            rate_limited_since=None,
            failing_since=now - timedelta(minutes=5),
            failing_reason=None,
        )
        auto = await seed_session(tracking_store)
        await tracking_store.complete_session(
            auto, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_FAILURES
        )
        await _backdate_stop(tracking_store, auto, days=2)
        # Auto-stops older than a week read as retired.
        retired = await seed_session(tracking_store)
        await tracking_store.complete_session(
            retired, SessionStatus.STOPPED, reason=StopReason.CRASH
        )
        await _backdate_stop(tracking_store, retired, days=9)
        operator = await seed_session(tracking_store)
        await tracking_store.complete_session(operator, SessionStatus.STOPPED)
        await seed_ops_finding(
            tracking_store, "crit0001", severity="critical", finding="Capacity runs out Monday."
        )
        # Ages under two minutes render to the second, so a fresh finding could read
        # 0s on one request and 1s on the next.
        await _backdate_finding(tracking_store, "crit0001", days=2)
        await seed_feedback(tracking_store, failing, "issue", ago=timedelta(hours=3))
        await seed_feedback(tracking_store, failing, "suggestion", ago=timedelta(hours=3))

        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
            partial = (await client.get("/partials/attention")).text
            badge = (await client.get("/partials/ops-badge")).text
        needs = attention_needs_you(page)
        assert needs == [
            "test-strategy · " + failing[:8] + " failing 45m",
            "test-strategy · " + auto[:8] + " auto-stopped after failures 2d ago",
            "Critical finding open 2d: Capacity runs out Monday.",
        ]
        assert f'href="/sessions/{failing}"' in page
        assert 'href="/ops/findings/crit0001"' in page
        assert "All clear" not in page
        assert ">2 open agent feedback</a>" in page
        assert attention_needs_you(partial) == needs
        assert "<html" not in partial
        assert _badge_count(badge) == 3
        # Home carries the badge with its attention line instead of polling for it.
        assert _badge_count(page) == 3
        assert 'hx-get="/partials/ops-badge"' not in page
        assert 'hx-swap-oob="true"' in partial and _badge_count(partial) == 3

    async def test_held_open_critical_finding_is_counted_not_raised(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A critical finding the operator keeps open for over a week stops raising the
        alarm; a newer one, as the monitor files when a problem changes, raises it."""
        await seed_ops_finding(tracking_store, "crit0001", severity="critical", finding="Old.")
        await seed_ops_finding(tracking_store, "crit0002", severity="critical", finding="New.")
        await _backdate_finding(tracking_store, "crit0001", days=8)
        await _backdate_finding(tracking_store, "crit0002", days=6)
        app = make_app(settings=_SIGNED_IN)
        async with _client(app) as client:
            page = (await client.get("/")).text
            badge = (await client.get("/partials/ops-badge")).text
        assert attention_needs_you(page) == ["Critical finding open 6d: New."]
        assert ">2 open findings, 1 older critical</a>" in page
        assert _badge_count(badge) == 1

        await tracking_store.set_ops_finding_outcome("crit0002", OperatorOutcome.RESOLVED)
        async with _client(app) as client:
            page = (await client.get("/")).text
        assert attention_needs_you(page) == []
        assert '<li class="attention-clear status-dot">All clear</li>' in page
        assert ">1 open finding, 1 older critical</a>" in page

    @pytest.mark.usefixtures("drift_clock")
    async def test_positions_no_session_holds_are_named_until_a_pass_finds_none(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """An account that held positions before Printer: the drift is named by symbol
        once it is persistent, and the line reads all clear again after a clean pass."""
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = [
            _broker_position(symbol) for symbol in ("MSFT", "AAPL", "GOOG", "AMZN", "META")
        ]
        app = make_app(settings=_SIGNED_IN)

        await _reconcile(tracking_store, alpaca)  # a first sighting isn't persistent yet
        async with _client(app) as client:
            assert attention_needs_you((await client.get("/")).text) == []

        await _reconcile(tracking_store, alpaca)
        async with _client(app) as client:
            page = (await client.get("/")).text
            badge = (await client.get("/partials/ops-badge")).text
        (item,) = attention_needs_you(page)
        assert item == "Broker positions differ from the session books: AAPL, AMZN, GOOG (+2)"
        assert 'href="/logs?event=position_drift"' in page
        assert "All clear" not in page
        assert _badge_count(badge) == 1

        alpaca.get_positions.return_value = []
        await _reconcile(tracking_store, alpaca)
        async with _client(app) as client:
            page = (await client.get("/")).text
        assert attention_needs_you(page) == []
        assert '<li class="attention-clear status-dot">All clear</li>' in page

    @pytest.mark.usefixtures("drift_clock")
    async def test_the_item_names_symbols_never_a_quantity_or_price(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A session's matched position isn't named; a stray one is, by symbol alone,
        and the hover says what drift means for the books, in no figures."""
        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "40", "200", "0")
        alpaca = mock_alpaca_client()
        alpaca.get_positions.return_value = [
            _broker_position("AAPL", qty="40"),
            _broker_position("MSFT", qty="70", price="300"),
        ]
        for _ in range(2):
            await _reconcile(tracking_store, alpaca)
        async with _client(make_app(settings=_SIGNED_IN)) as client:
            page = (await client.get("/")).text
        (item,) = attention_needs_you(page)
        assert item == "Broker positions differ from the session books: MSFT"
        assert not re.search(r"\d", item)
        hover = re.search(r'href="/logs\?event=position_drift" title="([^"]+)"', page)
        assert hover is not None
        assert "no session opened" in hover[1]
        assert "printer ctl record-close" in hover[1]
        assert not re.search(r"\d", hover[1])

    @pytest.mark.parametrize(
        ("broker", "login", "missing"),
        [
            (False, False, "no broker or model sign-in"),
            (True, False, "no model sign-in"),
            (False, True, "no broker configured"),
            (True, True, None),
        ],
    )
    async def test_setup_needed_leads_until_a_broker_and_a_sign_in_exist(
        self, make_app: Callable[..., FastAPI], broker: bool, login: bool, missing: str | None
    ):
        """Until then nothing can trade, so the line never reads all clear."""
        settings: dict[str, object] = {"anthropic_api_key": "sk" if login else None}
        if not broker:
            settings |= {"alpaca_api_key": "", "alpaca_secret_key": ""}
        async with _client(make_app(settings=settings, confined=True)) as client:
            for path in ("/", "/partials/attention"):
                line = (await client.get(path)).text
                if missing:
                    assert (
                        '<li class="attention-setup status-dot"><a href="/#setup">'
                        f"Setup needed: {missing}</a></li>"
                    ) in line, path
                    assert "All clear" not in line, path
                else:
                    assert "attention-setup" not in line, path
                    assert "All clear" in line, path

    async def test_rate_limit_streak_is_noted_not_raised(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_rate_limited(
            tracking_store, sid, datetime.now(UTC) - timedelta(hours=3, minutes=10)
        )
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
        assert attention_needs_you(page) == []
        assert ">test-strategy rate-limited 3h</a>" in page

    @pytest.mark.parametrize(
        ("state", "needs_you", "summary"),
        [
            ("available", [], "Claude available"),
            ("capped", ["Claude account capped · next try in 11m"], "Claude capped"),
            ("refused", ["Claude account a refused 2w"], "Claude refused"),
        ],
    )
    async def test_the_sign_in_needs_the_operator_when_it_cant_serve(
        self,
        make_app: Callable[..., FastAPI],
        state: CredentialState,
        needs_you: list[str],
        summary: str,
    ):
        credentials = claude_sign_in(state, datetime.now(UTC))
        async with _client(app_over_credentials(make_app, credentials)) as client:
            page = (await client.get("/")).text
        assert attention_needs_you(page) == needs_you
        assert f">{summary}</a>" in page

    async def test_a_failing_session_says_why_on_its_row_and_page(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The streak's latest failure, escaped, under the home row and in the header;
        it stays through a stop after failures, and a stop for rate limits shows none."""
        now = datetime.now(UTC)
        why = "cycle setup failed: example API error 401: <b>unauthorized</b>"
        failing = await seed_session(tracking_store)
        await tracking_store.set_streak_starts(
            failing,
            rate_limited_since=None,
            failing_since=now - timedelta(minutes=5),
            failing_reason=why,
        )
        stopped = await seed_session(tracking_store)
        await tracking_store.set_streak_starts(
            stopped, rate_limited_since=None, failing_since=now, failing_reason="example error"
        )
        await tracking_store.complete_session(
            stopped, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_FAILURES
        )
        limited = await seed_session(tracking_store)
        await tracking_store.set_streak_starts(
            limited, rate_limited_since=None, failing_since=now, failing_reason="stale error"
        )
        await tracking_store.complete_session(
            limited, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_RATE_LIMITS
        )
        shown = (
            "Latest failure: cycle setup failed: example API error 401: "
            "&lt;b&gt;unauthorized&lt;/b&gt;"
        )
        async with _client(make_app()) as client:
            home = (await client.get("/")).text
            active = (await client.get("/partials/sessions-active")).text
            table = (await client.get("/partials/sessions-table")).text
            page = (await client.get(f"/sessions/{failing}")).text
            header = (await client.get(f"/partials/sessions/{failing}/header")).text
            gone = (await client.get(f"/sessions/{stopped}")).text
        for html in (home, active, page, header):
            assert shown in html
            assert "<b>unauthorized</b>" not in html
        assert "Latest failure: example error" in table + gone
        assert "stale error" not in table

    async def test_status_cell_reads_health(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        now = datetime.now(UTC)
        limited = await seed_session(tracking_store)
        await seed_rate_limited(tracking_store, limited, now - timedelta(hours=3))
        # Its next try is running: that reads as running, the streak's start unchanged.
        retrying = await seed_session(tracking_store)
        await seed_rate_limited(tracking_store, retrying, now - timedelta(seconds=91))
        await tracking_store.mark_session_running(retrying)
        auto = await seed_session(tracking_store)
        await tracking_store.complete_session(
            auto, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_RATE_LIMITS
        )
        await _backdate_stop(tracking_store, auto, days=2)  # a fresh stop reads to the second
        retired = await seed_session(tracking_store)
        await tracking_store.complete_session(
            retired, SessionStatus.STOPPED, reason=StopReason.CRASH
        )
        await _backdate_stop(tracking_store, retired, days=91)
        app = make_app()
        async with _client(app) as client:
            html = "".join(
                [
                    (await client.get("/partials/sessions-active")).text,
                    (await client.get("/partials/sessions-table")).text,
                ]
            )
        notes = re.findall(
            r'<span class="status-note (\w+)" title="([^"]+)">· ([^<]+)</span>', html
        )
        # The cell stays short enough for the row's actions; the reason is on hover.
        assert [(css, text) for css, _, text in notes] == [
            ("warning", "rate-limited 3h"),
            ("negative", "auto-stopped 2d ago"),
        ]
        assert notes[1][1].startswith("Auto-stopped while rate-limited, ")

    async def test_full_page_today_pnl_feeds_the_tab_title(self, make_app: Callable[..., FastAPI]):
        """The title script reads the tile by id, on first load as on refresh."""
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
            tiles = (await client.get("/partials/summary-bar")).text
        assert 'id="today-pnl-value"' in page
        assert 'id="today-pnl-value"' in tiles
        assert 'id="ops-badge"' in page

    async def test_badge_loads_on_its_own_off_home(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/ops")).text
            badge = (await client.get("/partials/ops-badge")).text
        assert 'hx-trigger="load, refresh from:body"' in page
        # The swapped-in badge keeps polling but must not re-fire on load.
        assert 'hx-trigger="refresh from:body"' in badge


class TestRowCards:
    async def test_home_session_card(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The phone card reads the laptop row: name and P&L, a status line, and the
        failure the laptop flags on hover as visible text."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, CycleStatus.FAILED, error="boom")
        app = make_app()
        async with _client(app) as client:
            html = (await client.get("/partials/sessions-active")).text
        assert 'class="clickable row-cards sessions-table"' in html
        assert f'<td class="rc-title"><a class="row-link" href="/sessions/{sid}">' in html
        assert '<td class="num rc-meta-end" data-label="today">' in html
        # The status cell is the shared badge: a muted word behind its colored dot.
        assert '<td class="rc-meta">' + status_badge_html("running", "status-running") in html
        # A running session has no next wake: the card hides the placeholder cell.
        assert '<td class="rc-meta"><span class="blank">—</span></td>' in html
        note = '<span class="status-failed">&#9888;</span> Last cycle failed</td>'
        assert f'<td class="rc-note rc-only">{note}' in html

    async def test_order_card_time_is_short(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """On the phone an order's time drops to "Tue 15:21"; the laptop keeps full UTC."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/orders")).text
        assert re.search(
            r'<span class="rc-hide">[\d-]{10} [\d:]{8} UTC</span>'
            r'<span class="rc-only">(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d\d:\d\d</span>',
            html,
        )
        assert '<td class="num rc-meta" data-label="@">$150.00</td>' in html

    async def test_feedback_message_wraps(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """An agent's feedback wraps in its cell with its line breaks (one unbroken
        line made the table thousands of px wide); on the phone it's the card's body."""
        sid = await seed_session(tracking_store)
        await tracking_store.add_feedback(sid, None, "test", "issue", "Blocked.\n\nRetry failed.")
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/feedback")).text
        assert '<td class="wrap rc-body">Blocked.\n\nRetry failed.</td>' in html


async def _home_rows(
    store: TrackingStore, sessions: list[Session], metrics: LiveSessionMetrics | None = None
) -> list[dict[str, Any]]:
    """Home's rows for *sessions*, as its routes build them."""
    metrics = metrics or LiveSessionMetrics({}, {})
    return await build_session_rows(store, sessions, await home_figures(store, sessions, metrics))


async def _home_summary(
    store: TrackingStore, sessions: list[Session], metrics: LiveSessionMetrics
) -> dict[str, Any]:
    """Home's tiles for *sessions*, as its routes build them."""
    return await build_summary(store, sessions, await home_figures(store, sessions, metrics))


async def _seed_books(store: TrackingStore) -> None:
    """Four sessions whose totals the tests below work by hand:

    | session | status  | position rows (qty @ avg entry, realized) | snapshot equity, P&L |
    |---------|---------|-------------------------------------------|----------------------|
    | active  | running | AAPL 10 @ 100, +30; MSFT closed, +12.50   | 10,050, +50          |
    | idle    | running | none                                      | 5,000, 0             |
    | holding | stopped | TSLA 2 @ 200, -8                          | 2,000, 0             |
    | flat    | stopped | AMD closed, -4.50                         | 995.50, -4.50        |

    Each held its snapshot P&L at today's open too, so its Today is its P&L since.
    At AAPL $110 and TSLA $190 (`_BOOK_PRICES`), AAPL is +100 unrealized and TSLA -20.
    """
    active, idle, holding, flat = [await seed_session(store) for _ in range(4)]
    for sid, symbol, qty, avg, realized in (
        (active, "AAPL", "10", "100", "30"),
        (active, "MSFT", "0", "300", "12.50"),
        (holding, "TSLA", "2", "200", "-8"),
        (flat, "AMD", "0", "90", "-4.50"),
    ):
        await seed_position(store, sid, symbol, qty, avg, realized)
    for sid, equity, pnl in (
        (active, "10050", "50"),
        (idle, "5000", "0"),
        (holding, "2000", "0"),
        (flat, "995.50", "-4.50"),
    ):
        day_open = trading_day_anchor(datetime.now(UTC))
        await seed_snapshot_at(store, sid, day_open - timedelta(hours=1), Decimal(pnl))
        await store.log_portfolio_snapshot(
            None, Decimal(equity), Decimal(equity), Decimal(pnl), session_id=sid
        )
    for sid in (holding, flat):
        await store.complete_session(sid, status=SessionStatus.STOPPED)


# The tile counts rows the closed table doesn't list, so it says which.
_REALIZED_TOOLTIP = (
    "Realized P&amp;L of every position, earlier trades in symbols still held included"
)

_BOOK_PRICES = {"AAPL": Decimal("110"), "TSLA": Decimal("190")}


def _quoted(make_app: Callable[..., FastAPI], symbols: Iterable[str] = _BOOK_PRICES) -> FastAPI:
    """An app whose stock quotes price *symbols* at `_BOOK_PRICES` and leave the rest
    unpriced."""
    from tests.helpers import make_snapshot

    quotes = AsyncMock()
    quotes.get_snapshots = AsyncMock(
        return_value=[make_snapshot(s, price=_BOOK_PRICES[s]) for s in symbols]
    )
    return _app_with_stock_quotes(make_app, quotes)


class TestPortfolioPage:
    async def test_open_positions_read_by_strategy_then_symbol(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ):
        """In the table's own first two columns, whatever order the store hands the
        sessions in: a restart reorders a set, not the table."""
        from printer.dashboard.routes._data import fetch_portfolio_data

        for sid, name, symbols in (
            ("s-1", "example-alpha", ("BTC/USD",)),
            ("s-2", "example-zeta", ("MSFT", "AAPL")),
        ):
            await tracking_store.create_session(sid, name, "noop", "")
            for symbol in symbols:
                await seed_position(tracking_store, sid, symbol, "1", "100", "0")

        class _Reversed(set[str]):
            def __iter__(self) -> Iterator[str]:
                return iter(sorted(set.__iter__(self), reverse=True))

        held = await tracking_store.get_sessions_with_open_positions()

        async def _held() -> set[str]:
            return _Reversed(held)

        monkeypatch.setattr(tracking_store, "get_sessions_with_open_positions", _held)
        data = await fetch_portfolio_data(tracking_store, clients=fake_services(tracking_store))
        assert [(r["strategy"], r["symbol"]) for r in data.position_rows] == [
            ("example-alpha", "BTC/USD"),
            ("example-zeta", "AAPL"),
            ("example-zeta", "MSFT"),
        ]

    async def test_realized_tile_counts_every_row_and_reconciles_with_home(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A symbol still held keeps the realized P&L of its earlier trades on its row:
        the tile counts it, so realized plus unrealized is home's Total P&L, and a line
        under it shows that part, so the tile is the closed table plus the line.

        Each row is rounded to the cent, as the table shows it, then added. Closed:
        MSFT +12.50, AMD -4.50 and two rows of 0.004, which show 0.00: +8.00. On open
        positions: AAPL +30 and TSLA -8, +22.00. Realized +30.00 (rounded per session,
        +0.008 read +30.01). Unrealized: AAPL +100 + TSLA -20 = +80.00. Home: active
        +142.50 + idle 0 + holding -28 + flat -4.50 + the 0.00 session = +110.00."""
        await _seed_books(tracking_store)
        crumbs = await seed_session(tracking_store)
        for symbol in ("NVDA", "ORCL"):
            await seed_position(tracking_store, crumbs, symbol, "0", "100", "0.004")
        async with _client(_quoted(make_app)) as client:
            home = (await client.get("/")).text
            for url in ("/portfolio", "/partials/portfolio"):
                html = (await client.get(url)).text
                tiles = summary_tiles(html)
                assert tiles["Realized P&L"] == "+$30.00 incl. +$22.00 on open positions", url
                assert f'data-tooltip="{_REALIZED_TOOLTIP}">' in html, url
                assert tiles["Unrealized P&L"] == "+$80.00", url
                closed = html[html.index('id="closed-positions"') : html.index("</details>")]
                shown = re.findall(r'<td class="num"><span class="[^"]*">([^<]+)</span>', closed)
                assert sorted(shown) == ["$0.00", "$0.00", "+$12.50", "-$4.50"], url
        assert summary_tiles(home)["Total P&L"] == (
            "+$110.00 all sessions incl. -$32.50 in stopped sessions"
        )

    @pytest.mark.parametrize(
        ("quoted", "portfolio_tile", "home_tile"),
        [
            (
                ("AAPL", "TSLA"),
                "$1,480.00",
                "2 ($1,480.00) incl. 1 ($380.00) in stopped sessions",
            ),
            (
                ("AAPL",),
                "$1,500.00 (1 at cost)",
                "2 ($1,500.00, 1 at cost) incl. 1 ($400.00) in stopped sessions",
            ),
        ],
    )
    async def test_exposure_is_market_value_as_on_home(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        quoted: tuple[str, ...],
        portfolio_tile: str,
        home_tile: str,
    ):
        """Exposure is market value on every page, an unpriced position at its cost basis,
        marked so.

        Priced: AAPL 10 x 110 = 1,100 + TSLA 2 x 190 = 380, 1,480.00. TSLA unpriced:
        1,100 + its cost basis 2 x 200 = 400, 1,500.00. Cost basis alone was 1,400.00.
        Home's tile names the part the stopped holding session holds: TSLA."""
        await _seed_books(tracking_store)
        async with _client(_quoted(make_app, quoted)) as client:
            home = (await client.get("/")).text
            for url in ("/portfolio", "/partials/portfolio"):
                html = (await client.get(url)).text
                assert summary_tiles(html)["Total Exposure"] == portfolio_tile, url
        assert summary_tiles(home)["Open Positions"] == home_tile

    async def test_position_totals_add_up_the_rows_as_shown_to_the_cent(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Three sessions each hold one share bought at 100 and quoted at 100.004: each
        row shows market value 100.00 and unrealized 0.00. Exposure on both pages adds
        the shown rows, 300.00, and Unrealized 0.00, where the raw sums (300.012 and
        0.012) read 300.01 and +0.01."""
        from tests.helpers import make_snapshot

        for symbol in ("AAPL", "MSFT", "NVDA"):
            sid = await seed_session(tracking_store)
            await seed_position(tracking_store, sid, symbol, "1", "100", "0")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[
                make_snapshot(s, price=Decimal("100.004")) for s in ("AAPL", "MSFT", "NVDA")
            ]
        )
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            home = (await client.get("/")).text
            portfolio = (await client.get("/portfolio")).text
        assert summary_tiles(home)["Open Positions"] == "3 ($300.00)"
        assert summary_tiles(portfolio)["Total Exposure"] == "$300.00"
        assert summary_tiles(portfolio)["Unrealized P&L"] == "$0.00"

    async def test_home_and_portfolio_agree_to_the_cent(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Both pages round once, at the position (realized P&L at the session), and
        then only add, so a position page and a session page give the same totals.

        One session holds AAPL and MSFT, one share each bought at 100, quoted 100.004:
        each position shows 100.00 and +0.00, so exposure is 200.00 and unrealized
        0.00 on both pages (raw 200.008 and 0.008 read 200.01 and +0.01 on home). Two
        flat sessions each realized 0.004: 0.00 each, so Realized is 0.00 and home's
        Total P&L, 0.00 + 0.00 + 0.00, equals it plus Unrealized."""
        from tests.helpers import make_snapshot

        holder = await seed_session(tracking_store)
        for symbol in ("AAPL", "MSFT"):
            await seed_position(tracking_store, holder, symbol, "1", "100", "0")
        for _ in range(2):
            flat = await seed_session(tracking_store)
            await seed_position(tracking_store, flat, "NVDA", "0", "100", "0.004")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[make_snapshot(s, price=Decimal("100.004")) for s in ("AAPL", "MSFT")]
        )
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            home = summary_tiles((await client.get("/")).text)
            portfolio = summary_tiles((await client.get("/portfolio")).text)
        assert home["Open Positions"] == "2 ($200.00)"
        assert portfolio["Total Exposure"] == "$200.00"
        assert (portfolio["Realized P&L"], portfolio["Unrealized P&L"]) == ("$0.00", "$0.00")
        assert home["Total P&L"] == "$0.00 all sessions"

    async def test_positions_that_cannot_be_priced_count_at_cost_on_both_pages(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """An exception escaping pricing, for every session at once, leaves each
        position unpriced: counted at its cost basis, not dropped, and marked so, since
        the figure is no longer market value.

        AAPL 10 x 100 = 1,000 + TSLA 2 x 200 = 400: 1,400.00 on both pages, both at
        cost, and 1,000.00 and 400.00 in the two rows, one at cost each."""

        async def outage(*_: object, **__: object) -> list[object]:
            raise ConnectionError("markets feed down")

        monkeypatch.setattr("printer.dashboard.routes._data.enrich_for_markets", outage)
        await _seed_books(tracking_store)
        async with _client(make_app()) as client:
            home = (await client.get("/")).text
            portfolio = (await client.get("/portfolio")).text
        assert summary_tiles(portfolio)["Total Exposure"] == "$1,400.00 (2 at cost)"
        assert summary_tiles(home)["Open Positions"] == (
            "2 ($1,400.00, 2 at cost) incl. 1 ($400.00) in stopped sessions"
        )
        exposures = [
            " ".join(re.sub(r"<[^>]+>", "", cell).split())
            for cell in re.findall(r'<td class="num">(.*?)</td>\s*<td class="num rc-value">', home)
        ]
        assert sorted(exposures) == [  # the flat two hold none
            "$1,000.00 (1 at cost)",
            "$400.00 (1 at cost)",
            "—",
            "—",
        ]

    async def test_the_rightmost_tiles_open_their_tooltips_leftward(
        self, make_app: Callable[..., FastAPI]
    ):
        """Centred over the right edge, the end of the text, the part each tooltip
        exists for, is cut off on a laptop."""
        async with _client(make_app()) as client:
            home = (await client.get("/")).text
            portfolio = (await client.get("/portfolio")).text
        rightmost = re.findall(r"<article\b[^>]*>(?=\s*<strong>)", home)[-1]
        assert 'data-placement="left"' in rightmost
        assert re.search(r'<article data-placement="left" data-tooltip="Realized', portfolio)

    async def test_calendar_leads_and_closed_positions_fold(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The calendar sits under the tiles rather than below hundreds of closed
        rows, which fold; the refresh re-renders the tiles out of band."""
        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0.412875318", "150", "0")
        await seed_position(tracking_store, sid, "GOOG", "0.00051847", "150", "0")
        await seed_position(tracking_store, sid, "MSFT", "0", "300", "12.5")
        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/portfolio")).text
            partial = (await client.get("/partials/portfolio")).text
        order = [
            page.index(s) for s in ('id="portfolio-summary"', "pnl-calendar", "Open Positions</h3>")
        ]
        assert order == sorted(order)
        assert '<details class="section-fold" id="closed-positions">' in page
        assert '<td class="num rc-meta" title="0.412875318">0.4129</td>' in page
        # A small lot keeps four significant digits rather than rounding to 0.0005.
        assert '<td class="num rc-meta" title="0.00051847">0.0005185</td>' in page
        assert '<div class="summary-bar" id="portfolio-summary" hx-swap-oob="true">' in partial
        assert "pnl-calendar" not in partial

    @pytest.mark.parametrize(("quoted", "tile"), [(("AAPL", "MSFT"), "+$50.00"), (("AAPL",), "—")])
    async def test_unrealized_tile_is_unknown_while_a_position_is_unpriced(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        quoted: tuple[str, ...],
        tile: str,
    ):
        """A missing quote leaves the total unknown rather than counting it as $0."""
        from tests.helpers import make_snapshot

        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "0")
        await seed_position(tracking_store, sid, "MSFT", "5", "300", "0")
        prices = {"AAPL": Decimal("110"), "MSFT": Decimal("290")}
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[make_snapshot(sym, price=prices[sym]) for sym in quoted]
        )
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            for url in ("/portfolio", "/partials/portfolio"):
                html = (await client.get(url)).text
                shown = _UNREALIZED_TILE.search(html)
                assert shown and shown.group(1) == tile, url
                assert re.search(r"Open Positions</strong><br>\s*2\s*</article>", html), url

    async def test_unpriced_position_row_reads_unknown(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A position with no quote shows an unknown P&L on both position tables,
        not break-even."""
        from tests.helpers import make_snapshot

        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "0")
        await seed_position(tracking_store, sid, "MSFT", "5", "300", "0")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL", price=Decimal("110"))])
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            for url in ("/portfolio", f"/partials/sessions/{sid}/positions"):
                html = (await client.get(url)).text
                assert _position_row_pnl(html, "AAPL") == ["+$100.00", "+10.00%"], url
                assert _position_row_pnl(html, "MSFT") == ["—", "—"], url


class TestClickableRows:
    async def test_rows_lead_with_a_real_link(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Each clickable table's row opens through a real link (cmd-click, long-press,
        Enter), not a scripted row handler that also fires from the row's buttons."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        check_id = await _seed_watcher_check(tracking_store, wid)
        dream_id = await seed_dream(tracking_store, sid, cid)
        await complete_seeded_dream(tracking_store, dream_id, status="completed", duration_ms=1)
        screen_id = await seed_dream_screen(tracking_store, sid, cid)
        memory_id = await seed_light_dream_entry(
            tracking_store, session_id=sid, content="memory", cycle_number=1
        )
        await seed_ops_run(tracking_store, "opsrun1", datetime(2026, 1, 1, tzinfo=UTC))
        links = {
            "/partials/sessions-active": f"/sessions/{sid}",
            f"/partials/sessions/{sid}/cycles": f"/cycles/{cid}",
            f"/partials/watchers/{wid}/checks": f"/watcher-checks/{check_id}",
            f"/partials/sessions/{sid}/dreams": f"/dreams/{dream_id}",
            f"/partials/sessions/{sid}/dream-screens": f"/dream-screens/{screen_id}",
            f"/partials/sessions/{sid}/memory": f"/light-dreams/{memory_id}",
            "/partials/runs": f"/runs/{dream_id}",
            "/partials/ops/runs": "/ops/opsrun1",
        }
        app = make_app()
        async with _client(app) as client:
            for url, href in links.items():
                html = (await client.get(url)).text
                assert re.search(r'<table class="[^"]*\bclickable\b', html), url
                assert f'<a class="row-link" href="{href}">' in html, url
                assert "window.location" not in html, url
                assert "<tr tabindex" not in html, url

    async def test_home_row_controls_stay_out_of_the_row_link(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The compare checkbox and Stop/⋮ sit in control cells the row click skips."""
        await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            html = (await client.get("/partials/sessions-active")).text
        cells = re.findall(r'<td class="row-controls">\s*(<input|<div class="action-cell">)', html)
        assert cells == ["<input", '<div class="action-cell">']


class TestVendoredAssets:
    async def test_pages_load_every_script_and_stylesheet_from_this_server(
        self, make_app: Callable[..., FastAPI]
    ):
        """Stop and every other control keep working with no CDN reachable."""
        app = make_app()
        async with _client(app) as client:
            for url in ("/", "/login"):
                page = (await client.get(url)).text
                assets = re.findall(
                    r'<(?:script\b[^>]*\bsrc|link rel="stylesheet" href)="([^"]+)"', page
                )
                assert any("/vendor/pico.min.css" in a for a in assets), url
                for asset in assets:
                    assert asset.startswith("/static/"), asset
                    assert (await client.get(asset)).status_code == 200, asset

    def test_vendored_files_match_the_hashes_in_their_notice(self):
        """Each file is the upstream release its NOTICE row names, byte for byte."""
        vendor = Path(printer.dashboard.__file__).parent / "static" / "vendor"
        rows = re.findall(
            r"^\| `([^`]+)` \|.*\| `([A-Za-z0-9+/=]+)` \|", (vendor / "NOTICE.md").read_text(), re.M
        )
        assert {name for name, _ in rows} == {p.name for p in vendor.iterdir()} - {"NOTICE.md"}
        for name, digest in rows:
            actual = base64.b64encode(hashlib.sha384((vendor / name).read_bytes()).digest())
            assert actual.decode() == digest, name


class TestSetup:
    async def test_first_run_shows_the_setup_card_in_place_of_the_chart(
        self, make_app: Callable[..., FastAPI]
    ):
        app = make_app(settings={"kalshi_api_key_id": "", "kalshi_private_key": ""}, confined=True)
        async with _client(app) as client:
            page = (await client.get("/")).text
        card = page[page.index('<section id="setup"') : page.index('<section id="sessions"')]
        assert '<h2 id="setup-title">Set up Printer</h2>' in card
        assert 'Alpaca <span class="dim">(crypto, options, stocks)</span>:\n' in card
        assert "configured" in card
        assert "<code>KALSHI_API_KEY_ID</code> and <code>KALSHI_PRIVATE_KEY</code>" in card
        assert 'Claude <span class="dim">(claude_agent_sdk)</span>: not signed in' in card
        assert '<input type="hidden" name="strategy_name" value="noop">' in card
        assert '<button type="submit" class="btn-sm">Start noop</button>' in card
        assert 'id="compare-chart"' not in page

    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_paper_keys_are_offered_only_on_paper(
        self, make_app: Callable[..., FastAPI], mode: TradingMode
    ):
        """Paper keys don't authenticate against the live API."""
        async with _client(make_app(settings={"trading_mode": mode})) as client:
            page = (await client.get("/")).text
        assert ("Free Alpaca paper keys are enough to begin" in page) is (mode is TradingMode.PAPER)

    async def test_a_strategy_that_places_no_orders_still_asks_first_live(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Every live Start and Resume asks: a page drawn before a restart may hold a
        strategy since edited to trade. noop and test strategies say they place none."""
        quiet = [
            make_strategy(name="noop", harness="noop", capital_allocation=Decimal("15000")),
            make_strategy(name="probe", test=True, capital_allocation=Decimal("1000")),
        ]
        sid = await tracking_store.create_session("s-noop", "noop", "noop", "")
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog(quiet, []),
        )

        monkeypatch.setattr(
            "printer.dashboard.routes._setup.load_strategy", lambda name, **_: quiet[0]
        )
        app = make_app(settings={"trading_mode": TradingMode.LIVE, **_SIGNED_IN})
        async with _client(app) as client:
            page = (await client.get("/")).text
        starts = re.findall(r'<form hx-post="/api/strategies/start"[^>]*>', page)
        resume = re.search(r'<button[^>]*hx-post="/api/sessions/[^"]+/resume"[^>]*>', page)
        assert len(starts) == 2
        assert resume is not None
        for control in (*starts, resume.group(0)):
            assert 'hx-confirm="It runs in LIVE mode and places no orders."' in control

    async def test_setup_card_leaves_once_set_up_with_a_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        await seed_session(tracking_store)
        async with _client(make_app(settings=_SIGNED_IN)) as client:
            page = (await client.get("/")).text
        assert 'id="setup"' not in page
        assert 'id="compare-chart"' in page

    async def test_a_card_whose_broker_has_no_keys_cannot_start(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        kalshi = make_strategy(name="kalshi", markets=[MarketType.PREDICTION])
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([kalshi], []),
        )
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        refusal = (
            "Needs Kalshi credentials for prediction: set KALSHI_API_KEY_ID and"
            " KALSHI_PRIVATE_KEY in .env."
        )
        assert f'<p class="strategy-warning">{refusal}</p>' in page
        start = f'<button type="submit" class="btn-sm" disabled title="{refusal}">Start</button>'
        assert start in page

    async def test_sign_ins_are_read_from_each_harness(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        """OpenAI from its auth, Claude from its sign-in or API key, Codex from its file:
        in the README's order."""
        from printer.dashboard.routes._setup import build_setup
        from printer.harnesses.custom.openai_auth import AuthStatus

        (tmp_path / "auth.json").write_text("{}")
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        claude = Credentials(Credential(token="sk-ant-a", label="a"))
        manager = StrategyManager(
            Settings(),
            credentials={AgentHarnessType.CLAUDE_AGENT_SDK: claude},
            clear_refs_fd=None,
            openai_auth=MagicMock(status=lambda: AuthStatus("ChatGPT plan", "available", "")),
            refused_keys={},
        )
        setup = await build_setup(Settings(), manager)
        details = [(login.label, login.detail) for login in setup.logins]
        assert details == [
            ("OpenAI", "ChatGPT plan"),
            ("Claude", "subscription sign-in"),
            ("Codex CLI", "signed in"),
        ]
        assert setup.missing is None

    async def test_keys_the_broker_refused_are_not_configured(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        """Present is not accepted: keys the broker refused at startup read as refused,
        with what to do; the status line says setup is needed, not all clear; and a
        strategy on that broker can't start, for that reason."""
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog(
                [make_strategy(name="stocks-only", markets=[MarketType.STOCKS])], []
            ),
        )
        answer = 'Alpaca API error 401: {"message": "unauthorized."}'
        manager = MagicMock(
            spec=StrategyManager,
            credentials={},
            openai_auth=FakeOpenAIAuth(),
            claude_code=ClaudeCodeLogin(),
            refused_keys={BrokerName.ALPACA: f"{answer}\nAlpaca refused these keys."},
        )
        async with _client(make_app(manager=manager, settings=_SIGNED_IN)) as client:
            page = " ".join(unescape((await client.get("/")).text).split())
            line = unescape((await client.get("/partials/attention")).text)
        fix = "Fix them in .env, then restart Printer."
        assert "All clear" not in page + line
        assert "Setup needed: Alpaca refused its keys" in page
        assert "Setup needed: Alpaca refused its keys" in line
        assert (
            f'Alpaca <span class="dim">(crypto, options, stocks)</span>: refused when Printer '
            f"started. {answer} Alpaca refused these keys. {fix}"
        ) in page
        assert f'disabled title="{answer} Alpaca refused these keys. {fix}">Start' in page

    async def test_with_no_model_sign_in_the_panel_says_so_and_names_each_step(
        self, make_app: Callable[..., FastAPI]
    ):
        """Each harness reads as readiness has it, in the README's order with none first
        by default: one that surely can't sign in says so and how to, as a broker line
        does. With none signed in, the step says that too, and so does the status line,
        beside keys a broker refused."""
        manager = MagicMock(
            spec=StrategyManager,
            credentials={},
            openai_auth=FakeOpenAIAuth(),
            claude_code=ClaudeCodeLogin(),
            refused_keys={BrokerName.ALPACA: "Alpaca API error 401."},
        )
        async with _client(make_app(manager=manager, confined=True)) as client:
            page = " ".join(unescape((await client.get("/")).text).split())
            line = unescape((await client.get("/partials/attention")).text)
        card = page[page.index('<section id="setup"') : page.index("A first strategy")]
        lines = [
            # Setup's ChatGPT sign-in stays on the host.
            (
                "OpenAI (custom_openai): not signed in. Follow docs/operations.md, Sign-ins in "
                "the container."
            ),
            (
                "Claude (claude_agent_sdk): not signed in. Set ANTHROPIC_API_KEY in .env, or "
                "run uv run printer setup for a Claude subscription, then restart Printer."
            ),
            "Codex CLI (codex): not signed in. Run uv run printer setup, then restart Printer.",
        ]
        text = re.sub(r"<[^>]+>", "", card)
        assert [text.index(want) for want in lines] == sorted(text.index(w) for w in lines)
        assert "No model sign-in yet: an agent strategy needs one of these." in text
        assert "Setup needed: Alpaca refused its keys, and no model sign-in" in line

    @pytest.mark.parametrize(
        ("settings", "claude", "dot"),
        [
            ({}, "may be signed in through Claude Code&#39;s own login", "dim"),
            (_SIGNED_IN, "API key (billed)", "positive"),
        ],
        ids=["claude-code-login", "confirmed"],
    )
    async def test_an_unconfirmed_sign_in_is_named_and_blocks_nothing(
        self,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, str],
        claude: str,
        dot: str,
    ):
        """Claude Code's own login may sign a run in, which this process can't confirm
        while its CLI gives no answer: the step neither claims it done nor blocks Start.
        Only a confirmed sign-in turns the dot green."""
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([make_strategy(name="claude")], []),
        )
        async with _client(make_app(settings=settings)) as client:
            page = (await client.get("/")).text
        assert f'Claude <span class="dim">(claude_agent_sdk)</span>: {claude}' in page
        assert f'<span class="status-dot {dot}"></span>Model sign-in</strong>' in page
        assert '<button type="submit" class="btn-sm">Start</button>' in page
        assert "Setup needed: no model sign-in" not in page

    async def test_a_card_whose_agent_has_no_sign_in_cannot_start(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        """Its first cycle would fail on the missing sign-in: say which, and how to fix it."""
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([make_strategy(name="claude")], []),
        )
        async with _client(make_app(confined=True)) as client:
            page = (await client.get("/")).text
        refusal = (
            "Needs a sign-in for Claude (claude_agent_sdk): set ANTHROPIC_API_KEY in .env, or "
            "run uv run printer setup for a Claude subscription, then restart Printer."
        )
        assert f'<p class="strategy-warning">{refusal}</p>' in page
        assert f'disabled title="{refusal}">Start</button>' in page

    @pytest.mark.parametrize(
        ("cli_login", "claude", "start"),
        [
            (True, "signed in through Claude Code&#39;s own login", '"btn-sm">Start'),
            (False, "not signed in", '"btn-sm" disabled title="Needs a sign-in for Claude'),
        ],
        ids=["signed-in", "signed-out"],
    )
    async def test_from_source_the_claude_code_login_is_asked(
        self,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        cli_login: bool,
        claude: str,
        start: str,
    ):
        """With no token or key, a run from source falls back on Claude Code's own login:
        the CLI's answer confirms it, or blocks a Claude start before it fails a cycle."""
        from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin

        monkeypatch.setattr(ClaudeCodeLogin, "_ask", AsyncMock(return_value=cli_login))
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([make_strategy(name="claude")], []),
        )
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        assert f'Claude <span class="dim">(claude_agent_sdk)</span>: {claude}' in page
        assert start in page

    async def test_a_role_without_a_sign_in_is_named_but_does_not_block(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        strategy = make_strategy(
            name="split", roles={"watcher": RoleConfig(harness=AgentHarnessType.CODEX)}
        )
        monkeypatch.setattr(
            "printer.dashboard.routes.pages.strategy_catalog",
            lambda **_: StrategyCatalog([strategy], []),
        )
        async with _client(make_app(settings=_SIGNED_IN)) as client:
            page = (await client.get("/")).text
        note = (
            "Runs roles on a harness with no sign-in (watcher on codex): they fail until it "
            "has one."
        )
        assert f'<p class="strategy-warning">{note}</p>' in page
        assert '<button type="submit" class="btn-sm">Start</button>' in page

    @pytest.mark.parametrize(
        ("mode", "webhook", "shown"),
        [
            (TradingMode.LIVE, None, True),
            (TradingMode.LIVE, "https://hooks.example.test/x", False),
            (TradingMode.PAPER, None, False),
        ],
    )
    async def test_live_mode_says_when_no_alert_webhook_is_set(
        self, make_app: Callable[..., FastAPI], mode: TradingMode, webhook: str | None, shown: bool
    ):
        """Without one nothing announces a stopped session or a tripped breaker."""
        app = make_app(settings={"trading_mode": mode, "alert_webhook_url": webhook, **_SIGNED_IN})
        async with _client(app) as client:
            for path in ("/", "/partials/attention"):
                line = (await client.get(path)).text
                assert ("No alert webhook: set <code>ALERT_WEBHOOK_URL</code>" in line) is shown
                assert ("All clear" in line) is not shown


class TestNav:
    async def test_sessions_leads_the_nav_and_marks_the_pages_under_it(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cycle_id = await seed_cycle(tracking_store, sid)
        current = '<a href="/" aria-current="page">Sessions</a>'
        app = make_app()
        app.dependency_overrides[get_mcp_host] = lambda: tool_mcp_host(
            mcp=MagicMock(list_tools=AsyncMock(return_value=[]))
        )
        async with _client(app) as client:
            pages = {
                path: (await client.get(path)).text
                for path in ("/", f"/sessions/{sid}", f"/cycles/{cycle_id}", "/tools", "/runs")
            }
        links = re.search(r'<ul class="nav-links">\s*<li>(.*?)</li>', pages["/"], re.S)
        assert links is not None and links.group(1) == current
        for path in ("/", f"/sessions/{sid}", f"/cycles/{cycle_id}"):
            assert current in pages[path], path
        assert current not in pages["/tools"]
        assert "<h1>Tools</h1>" in pages["/tools"]
        assert "<h1>Runs</h1>" in pages["/runs"]


class TestFooter:
    async def test_names_the_version_build_mode_and_address(self, make_app: Callable[..., FastAPI]):
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        footer = page[page.index('<footer class="site-footer') :]
        assert f"Printer {importlib.metadata.version('printer')} &middot; dev build" in footer
        assert "&middot; paper trading &middot; serving on 127.0.0.1:8080" in footer

    async def test_links_the_package_docs_and_issues_and_names_the_build(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        """The URLs come from the package's metadata: the product names no repository."""
        urls = [
            "Homepage, https://example.test",
            "Issues, https://example.test/issues",
            "Documentation, https://example.test/docs",
        ]
        monkeypatch.setattr(
            "printer.dashboard.web.metadata", lambda _: MagicMock(get_all=lambda _: urls)
        )
        monkeypatch.setenv("BUILD_SHA", "0123456789abcdef")
        async with _client(make_app()) as client:
            page = (await client.get("/")).text
        footer = page[page.index('<footer class="site-footer') :]
        assert "build <code>0123456789ab</code>" in footer
        links = re.findall(r'<a href="([^"]+)" target="_blank" rel="noopener">(\w+)</a>', footer)
        assert links == [
            ("https://example.test/docs", "Documentation"),
            ("https://example.test/issues", "Issues"),
        ]


class TestErrorPages:
    @pytest.mark.parametrize(
        ("path", "title"),
        [
            ("/sessions/nope", "Session not found"),
            ("/cycles/nope", "Cycle not found"),
            ("/runs/nope", "Run not found"),
            ("/ops/findings/nope", "Finding not found"),
            ("/no/such/page", "Page not found"),
        ],
    )
    async def test_a_missing_page_renders_the_error_page(
        self, make_app: Callable[..., FastAPI], path: str, title: str
    ):
        """A browser gets the dashboard's own page, with its nav and a way home."""
        async with _client(make_app(), browser=True) as client:
            resp = await client.get(path)
        assert resp.status_code == 404
        assert resp.headers["content-type"].startswith("text/html")
        assert '<header class="topbar">' in resp.text
        assert f"<h1>{title}</h1>" in resp.text
        assert '<a href="/" role="button"' in resp.text

    @pytest.mark.parametrize(
        ("path", "browser"),
        [("/sessions/nope", False), ("/no/such/page", False), ("/api/ctl/nope", True)],
    )
    async def test_api_and_htmx_requests_keep_their_json(
        self, make_app: Callable[..., FastAPI], path: str, browser: bool
    ):
        """An htmx request, or any request under /api/, gets FastAPI's JSON 404."""
        async with _client(make_app(), browser=browser) as client:
            resp = await client.get(path)
        assert resp.status_code == 404
        assert "detail" in resp.json()

    async def test_an_unhandled_error_renders_the_error_page_for_a_browser(
        self, make_app: Callable[..., FastAPI]
    ):
        app = make_app()

        @app.get("/boom")
        async def boom() -> None:
            raise RuntimeError("boom")

        async with _client(app, browser=True, raise_app_exceptions=False) as client:
            page = await client.get("/boom")
        async with _client(app, raise_app_exceptions=False) as client:
            fragment = await client.get("/boom")
        assert page.status_code == fragment.status_code == 500
        # Rendered outside the guard that adds it to every other page.
        assert page.headers["content-security-policy"] == "frame-ancestors 'none'"
        assert "<h1>Something went wrong</h1>" in page.text
        assert '<a href="/logs?level=error"' in page.text
        assert fragment.text == "Internal Server Error"


class TestSessionDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "test-strategy" in resp.text

    async def test_404(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/sessions/nonexistent")
            assert resp.status_code == 404

    async def test_tabs_poll_only_while_visible(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Hidden tabs skip the 30 s refresh and catch up when shown; the lazy
        stubs prefetch after the visible content instead of all at load."""
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            page = (await client.get(f"/sessions/{sid}")).text
            start = page.index('<section class="tabs">')
            tabs = page[start : page.index("</section>", start)]
            triggers = re.findall(r'hx-trigger="([^"]*)"', tabs)
            # Seven paginated stubs; Settlements renders only for prediction markets.
            assert triggers.count("load delay:1s once, tab-shown once") == 7
            for trigger in triggers:
                assert trigger.startswith("load delay:1s once") or (
                    "refresh[tabVisible(this)] from:body" in trigger and "tab-shown" in trigger
                ), trigger

            for tab in (
                "orders",
                "fills",
                "settlements",
                "messages",
                "feedback",
                "dreams",
                "dream-screens",
                "memory",
                "cycles",
            ):
                body = (await client.get(f"/partials/sessions/{sid}/{tab}")).text
                assert 'hx-trigger="refresh[tabVisible(this)] from:body, tab-shown"' in body, tab

    async def test_liquidate_survives_the_header_refresh(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A stopped session holding only a resting order can be liquidated from
        the header the page renders and the one its refresh swaps in."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.record_session_order(
            order_id="o1",
            client_order_id="c1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("100"),
            cycle_id=cid,
            status="new",
        )
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                resp = await client.get(url)
                assert resp.status_code == 200, url
                assert f'hx-post="/api/sessions/{sid}/liquidate"' in resp.text, url
                confirm = "Cancels its resting orders. The session stays stopped and resumable."
                assert f'hx-confirm="{confirm}"' in resp.text, url
                assert "<span>1 order</span>" in resp.text, url

    async def test_header_refresh_keeps_the_live_hero_pnl(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """With the account view down, the refreshed header keeps the page's live
        P&L instead of reverting to the last snapshot's, and divides it by the
        newest allocation, as the snapshot return does."""
        sid = await seed_session(tracking_store)
        now = datetime.now(UTC)
        await seed_snapshot_at(
            tracking_store,
            sid,
            now - timedelta(hours=2),
            Decimal("0"),
            capital_allocation=Decimal("10000"),
        )
        await seed_snapshot_at(
            tracking_store,
            sid,
            now - timedelta(hours=1),
            Decimal("100"),
            capital_allocation=Decimal("20000"),
        )
        await seed_position(tracking_store, sid, "AAPL", "0", "150", "250")

        async def _boom(*args: object, **kwargs: object) -> list[object]:
            raise RuntimeError("broker down")

        monkeypatch.setattr("printer.dashboard.routes._data.fetch_enriched_positions", _boom)
        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                assert _HERO.findall(html) == ["+$250.00", "+1.25%"], url

    async def test_hero_names_the_realized_pnl_on_open_positions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The hero counts realized P&L a held symbol keeps from earlier trades, which
        the Positions tab lists nowhere: a line says how much, so the hero is the tab's
        closed realized plus its open unrealized plus the line.

        MSFT closed +12.50; AAPL held, 10 bought at 100 and quoted at 110, +30 realized
        on its row and +100 unrealized: hero +142.50, incl. +30.00 realized on open
        positions. "Realized" keeps it from reading as the open position's whole P&L."""
        from tests.helpers import make_snapshot

        sid = "noop-open-realized"
        await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "claude-opus-4-8")
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "30")
        await seed_position(tracking_store, sid, "MSFT", "0", "300", "12.50")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL", price=Decimal("110"))])
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            tab = (await client.get(f"/partials/sessions/{sid}/positions")).text
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                assert _HERO.findall(html)[0] == "+$142.50", url
                assert re.search(
                    r'class="dim hero-pnl-note">incl\. \+\$30\.00 realized on open positions<', html
                ), url
        assert _position_row_pnl(tab, "AAPL")[0] == "+$100.00"
        assert '<span class="positive">+$12.50</span>' in tab

    async def test_an_open_positions_note_shows_even_when_it_is_the_whole_figure(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """All of the session's realized P&L sits on its one open row, and the row is
        quoted at its entry: Portfolio's Realized and the hero are both +30.00, all of it
        on open positions. No table on either page lists that realized P&L (Portfolio's
        Closed table is empty), so the note still says where it sits."""
        from tests.helpers import make_snapshot

        sid = "noop-all-open"
        await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "claude-opus-4-8")
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "30")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL", price=Decimal("100"))])
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            portfolio = (await client.get("/portfolio")).text
            page = (await client.get(f"/sessions/{sid}")).text
        assert summary_tiles(portfolio)["Realized P&L"] == "+$30.00 incl. +$30.00 on open positions"
        assert _HERO.findall(page)[0] == "+$30.00"
        assert 'class="dim hero-pnl-note">incl. +$30.00 realized on open positions<' in page

    async def test_hero_note_stays_out_beside_an_unknown_pnl(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """With a position unpriced the hero reads "—", and an "incl." part of an unknown
        total would mean nothing: the note stays out."""
        sid = "noop-unpriced-note"
        await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "claude-opus-4-8")
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "30")
        async with _client(_quoted(make_app, ())) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                assert _HERO.findall(html)[0] == "—", url
                assert "hero-pnl-note" not in html, url

    async def test_header_agrees_with_its_home_row_to_the_cent(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The header rounds as the home row does: each position row to the cent, then
        added.

        Two shares bought at 100, quoted at 100.004, each show +0.00, and two closed rows
        of +0.004 each show 0.00: P&L reads $0.00 and Equity 15,000.00 on the header, its
        refresh and the home row. Added raw, +0.008 unrealized read +$0.01; rounded once
        per session, +0.008 realized reads +$0.01 too."""
        from tests.helpers import make_snapshot

        sid = "noop-cents-header"
        await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "claude-opus-4-8")
        for symbol in ("AAPL", "MSFT"):
            await seed_position(tracking_store, sid, symbol, "1", "100", "0")
        for symbol in ("NVDA", "ORCL"):
            await seed_position(tracking_store, sid, symbol, "0", "100", "0.004")
        await tracking_store.log_portfolio_snapshot(
            None, Decimal("15000"), Decimal("15000"), Decimal("0"), session_id=sid
        )
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[make_snapshot(s, price=Decimal("100.004")) for s in ("AAPL", "MSFT")]
        )
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            home = (await client.get("/")).text
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                assert _HERO.findall(html)[0] == "$0.00", url
                assert _HERO_EQUITY.findall(html) == ["$15,000.00"], url
        assert _ROW_PNL.findall(home) == ["$0.00"]
        assert ROW_EQUITY.findall(home) == ["$15,000.00"]

    @pytest.mark.parametrize(
        ("quoted", "hero"),
        [
            (("AAPL", "MSFT"), ["+$90.00", "+0.60%", "$15,090.00"]),
            (("AAPL",), ["—", "—", "—"]),
        ],
    )
    async def test_hero_is_unknown_while_a_position_is_unpriced(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        quoted: tuple[str, ...],
        hero: list[str],
    ):
        """The hero P&L, return and equity count no unpriced position as $0, on the
        page and on the header its refresh swaps in."""
        from tests.helpers import make_snapshot

        sid = "noop-unpriced-hero"
        await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "claude-opus-4-8")
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "40")
        await seed_position(tracking_store, sid, "MSFT", "5", "300", "0")
        prices = {"AAPL": Decimal("110"), "MSFT": Decimal("290")}
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[make_snapshot(sym, price=prices[sym]) for sym in quoted]
        )
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                assert _HERO.findall(html) + _HERO_EQUITY.findall(html) == hero, url

    @pytest.mark.parametrize(
        ("positions", "orders", "confirm"),
        [
            (
                2,
                1,
                (
                    "Cancels its resting orders and closes its 2 open positions first, then "
                    "deletes it and all its data; nothing is deleted if a cancel fails or a "
                    "close hasn't filled yet. This cannot be undone."
                ),
            ),
            (
                0,
                1,
                (
                    "Cancels its resting orders first, then deletes it and all its data; "
                    "nothing is deleted if a cancel fails. This cannot be undone."
                ),
            ),
            (
                2,
                0,
                (
                    "Closes its 2 open positions first, then deletes it and all its data; "
                    "nothing is deleted if a close hasn't filled yet. This cannot be undone."
                ),
            ),
        ],
        ids=["both", "orders", "positions"],
    )
    async def test_delete_confirm_names_the_teardown_it_runs_first(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        positions: int,
        orders: int,
        confirm: str,
    ):
        """Delete cancels resting orders, then closes positions, and deletes nothing
        unless both leave the session flat: the confirm says which of them it runs."""
        sid = await seed_session(tracking_store)
        for symbol in ("AAPL", "MSFT")[:positions]:
            await seed_position(tracking_store, sid, symbol, "10", "150", "0")
        for n in range(orders):
            await tracking_store.record_session_order(
                order_id=f"o{n}",
                client_order_id=f"c{n}",
                session_id=sid,
                strategy_name="test-strategy",
                symbol="NVDA",
                side="buy",
                qty=Decimal("5"),
                order_type="limit",
                limit_price=Decimal("100"),
                status="new",
            )
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        async with _client(make_app()) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                page = (await client.get(url)).text
                delete = re.search(r'<button[^>]*hx-delete="/api/sessions/[^"]+"[^>]*>', page)
                assert delete is not None, url
                assert f'hx-confirm="{confirm}"' in unescape(delete.group(0)), url

    async def test_stop_asks_first(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Stop sits beside the ⋮ menu, so a near-miss must not stop a live session
        unasked — on both the home row and the session header. The dialog names the
        session and the action."""
        sid = await seed_session(tracking_store)
        confirm = (
            'hx-confirm="It finishes the current cycle and stays resumable."\n'
            '        data-confirm-title="Stop test-strategy?" data-confirm-ok="Stop">Stop</button>'
        )
        app = make_app()
        async with _client(app) as client:
            for url in ("/", f"/sessions/{sid}"):
                resp = await client.get(url)
                assert resp.status_code == 200, url
                assert confirm in resp.text, url

    async def test_resumed_session_explains_its_cycle_gap(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Without this the gap a pause leaves behind reads as a missed wake.

        Asserted on both the page and the htmx partial that replaces the
        header on every refresh.
        """
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        await backdate_session_end(tracking_store, sid, days=6)
        await tracking_store.reopen_session(sid, harness="claude_agent_sdk", model="opus")

        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                resp = await client.get(url)
                assert resp.status_code == 200, url
                assert "paused 6d" in resp.text, url

    async def test_old_pause_ages_out(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A pause from weeks ago explains no gap on the page anymore."""
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        await backdate_session_end(tracking_store, sid, days=6)
        await tracking_store.reopen_session(sid, harness="claude_agent_sdk", model="opus")
        await tracking_store._conn.execute(
            "UPDATE session_lifecycle_events SET created_at = ? WHERE event = 'resumed'",
            ((datetime.now(UTC) - timedelta(days=8)).isoformat(),),
        )
        await tracking_store._conn.commit()
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/header")
        assert "paused" not in resp.text

    async def test_header_meta_reads_in_relative_time(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Wake, watcher and last cycle read as "in"/"ago", exact UTC on hover; the
        watcher's state sits in the header, not deep in the output box."""
        now = datetime.now(UTC)
        sid = await seed_session(tracking_store)
        cid = await seed_report_cycle(tracking_store, sid)
        wid = await tracking_store.create_watcher(
            sid, cid, _FakeWatcher(poll_seconds=10800), triggers_json=EMPTY_TRIGGERS_JSON
        )
        await _seed_watcher_check(tracking_store, wid)
        # Mid-minute, as the wake is: an age under two minutes reads to the second, and
        # could tick between the two requests.
        ran = (now - timedelta(minutes=20, seconds=30)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE agent_runs SET started_at = ?, ended_at = ? WHERE session_id = ?",
            (ran, ran, sid),
        )
        await tracking_store._conn.commit()
        await tracking_store.set_next_wake_at(
            sid, cid, now + timedelta(hours=3, minutes=50, seconds=30)
        )
        await tracking_store.set_streak_starts(
            sid,
            rate_limited_since=now - timedelta(hours=2),
            failing_since=None,
            failing_reason=None,
        )
        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/header"):
                html = (await client.get(url)).text
                meta = html[html.index('class="hero-pnl-meta"') :]
                assert re.search(
                    r'<span title="[\d-]{10} [\d:]{8} UTC">wakes in 3h 50m</span>', meta
                ), url
                assert f'<a href="/watchers/{wid}" title="Every 3h 0m: ' in meta, url
                assert ">watching · 1 check, last 20m ago</a>" in meta, url
                assert re.search(
                    r'title="[\d-]{10} [\d:]{8} UTC">last cycle 20m ago</span>', meta
                ), url
                assert "· rate-limited 2h</span>" in meta, url
                assert " UTC</span>" not in meta, url

    async def test_stopped_session_is_not_watching(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Only a sleeping session is on guard, as home's Next Cycle says."""
        sid = await seed_session(tracking_store)
        cid = await seed_report_cycle(tracking_store, sid)
        await _seed_watcher(tracking_store, sid, cid)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/header")).text
        assert "watching" not in html

    async def test_watcher_interval_reads_as_a_duration(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_report_cycle(tracking_store, sid)
        wid = await tracking_store.create_watcher(
            sid, cid, _FakeWatcher(poll_seconds=10800), triggers_json=EMPTY_TRIGGERS_JSON
        )
        app = make_app()
        async with _client(app) as client:
            for url in (f"/partials/sessions/{sid}/output", f"/cycles/{cid}", f"/watchers/{wid}"):
                html = (await client.get(url)).text
                assert "10800s" not in html, url
                assert "3h 0m" in html, url

    async def test_watcher_card_shows_the_watch_script_from_the_report(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The watchers row doesn't store the script; both cards read it from the
        report that set the watcher."""
        sid = await seed_session(tracking_store)
        spec = {"prompt": "", "symbols": [], "baseline": "", "script": "watch.py"}
        cid = await seed_report_cycle(tracking_store, sid, watcher={**spec, "script_seconds": 90})
        await tracking_store.create_watcher(
            sid, cid, _FakeWatcher(prompt="", symbols=[]), triggers_json=EMPTY_TRIGGERS_JSON
        )
        app = make_app()
        async with _client(app) as client:
            for url in (f"/partials/sessions/{sid}/output", f"/cycles/{cid}"):
                html = (await client.get(url)).text
                assert "Script <code>watch.py</code> every 90s" in html, url

    async def test_restart_gap_is_not_shown_as_an_operator_pause(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A long gap spanned by a restart is churn, however long it was."""
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(
            sid, status=SessionStatus.STOPPED, reason=StopReason.REAPED_ON_BOOT
        )
        await backdate_session_end(tracking_store, sid, days=6)
        await tracking_store.reopen_session(
            sid, harness="claude_agent_sdk", model="opus", reason=ResumeReason.AUTO_RESUME_BOOT
        )

        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "paused 6d" not in resp.text

    async def test_delete_confirm_plain_when_no_positions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A flat stopped session shows the plain delete confirm — no liquidation warning."""
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "hasn't filled" not in resp.text
            assert (
                'hx-confirm="All its data is deleted with it. This cannot be undone."' in resp.text
            )
            assert (
                'data-confirm-title="Delete test-strategy?" data-confirm-ok="Delete"' in resp.text
            )

    async def test_shows_cycles(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert cid[:12] in resp.text

    async def test_tabs_are_lazy_containers(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Non-default tabs ship as lazy hx-get containers — their bodies load
        from the partial endpoints, not in the initial response."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_trade(tracking_store, cid, session_id=sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            for tab in (
                "orders",
                "fills",
                "trades",
                "positions",
                "notes",
                "messages",
                "feedback",
                "dreams",
                "dream-screens",
                "memory",
                "risk",
            ):
                assert f'hx-get="/partials/sessions/{sid}/{tab}"' in resp.text, tab
            # Order rows moved out of the initial response (partial endpoints
            # cover the content itself).
            assert "AAPL" not in resp.text
            # Broker-backed tabs stay fully lazy: fetched on first selection
            # (tab-shown), never on page load.
            assert 'hx-trigger="refresh[tabVisible(this)] from:body, tab-shown"' in resp.text
            # Tab labels keep server-rendered counts (1 filled order, 0 open).
            assert "Orders (0/1)" in resp.text

    async def test_shows_output(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "Analysis complete" in resp.text

    async def test_has_notes_tab(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "tab-notes" in resp.text

    async def test_has_watchers_tab(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "tab-notes" in resp.text

    async def test_shows_session_metrics(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id=sid,
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10200"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("200"),
            session_id=sid,
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sessions/{sid}")
            assert resp.status_code == 200
            assert "Max Drawdown" in resp.text
            assert "Equity" in resp.text


class TestUnknownHarnessRows:
    async def test_pages_show_the_harness_a_row_recorded(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Rows from a harness this version doesn't have render with the name they
        stored."""
        sid = await seed_session(tracking_store, harness="old_harness")
        cid = await seed_cycle(tracking_store, sid, harness="old_harness")
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            pages = {
                path: await client.get(path)
                for path in ("/", f"/sessions/{sid}", f"/cycles/{cid}", "/runs", f"/runs/{cid}")
            }
        assert {path: resp.status_code for path, resp in pages.items()} == dict.fromkeys(pages, 200)
        assert "old_harness" in pages[f"/sessions/{sid}"].text
        assert "old_harness" in pages[f"/cycles/{cid}"].text


class TestToolsPageSubagentsTab:
    async def test_full_page_renders_subagents_tab(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        from printer.dashboard.deps import get_mcp_host

        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # researcher invoked twice in this cycle (counts as 1 active cycle, 2 tool calls)
        await tracking_store.log_tool_call(cid, "get_quote", "{}", 100, subagent_name="researcher")
        await tracking_store.log_tool_call(cid, "get_quote", "{}", 200, subagent_name="researcher")
        # Main-agent call shouldn't appear in the subagent rollup
        await tracking_store.log_tool_call(cid, "get_quote", "{}", 50)

        app = make_app()
        app.dependency_overrides[get_mcp_host] = lambda: tool_mcp_host(
            mcp=MagicMock(list_tools=AsyncMock(return_value=[]))
        )
        async with _client(app) as client:
            resp = await client.get("/tools")
            assert resp.status_code == 200
            assert "researcher" in resp.text
            # Tab label shows active/total count (1 active out of registered)
            assert "Subagents (1/" in resp.text
            # Unused subagents render the em-dash, not "Never"
            assert "Never" not in resp.text

    async def test_subagents_partial_renders(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_tool_call(cid, "get_quote", "{}", 100, subagent_name="challenger")

        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/tools/subagents")
            assert resp.status_code == 200
            assert "challenger" in resp.text
            # OOB label updates with active/total
            assert "tools-subagents-label" in resp.text


class TestCycleDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "Analysis complete" in resp.text

    async def test_404(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/cycles/nonexistent")
            assert resp.status_code == 404

    async def test_header_shows_the_cycles_llm_cost(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The cycle's own run cost as the Runs page shows it, under the session's
        label: billed when an API key paid it, else a list-price estimate."""
        sid = await seed_session(tracking_store)
        costs = {"estimated": (Decimal("1.0953"), None), "billed": (Decimal("0.0089"), True)}
        cycles = {}
        for name, (cost, billed) in costs.items():
            cycles[name] = await seed_cycle(tracking_store, sid)
            await tracking_store.complete_cycle(
                cycles[name],
                status=CycleStatus.COMPLETED,
                token_metrics=TokenMetrics(cost_usd=cost, billed=billed),
            )
        cycles["running"] = await seed_cycle(tracking_store, sid)
        async with _client(make_app()) as client:
            pages = {
                name: (await client.get(f"/cycles/{cid}")).text for name, cid in cycles.items()
            }
            header = (await client.get(f"/partials/cycles/{cycles['billed']}/header")).text
            runs = (await client.get(f"/runs?session_id={sid}")).text
        tiles = {name: summary_tiles(page)["LLM Cost"] for name, page in pages.items()}
        assert tiles == {"estimated": "$1.0953", "billed": "$0.0089 billed", "running": "—"}
        assert summary_tiles(header)["LLM Cost"] == "$0.0089 billed"
        assert "$1.0953" in runs and "$0.0089" in runs
        assert (
            'data-tooltip="LLM cost of this cycle\'s agent run: a list-price estimate"'
            in pages["estimated"]
        )
        assert 'agent run: billed API-key spend"' in pages["billed"]

    async def test_identity_and_neighbors(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The page names the cycle by number and time, not by hash, and steps to
        its neighbors without a trip back through the session."""
        sid = await seed_session(tracking_store)
        first = await seed_report_cycle(tracking_store, sid)
        middle = await seed_report_cycle(tracking_store, sid)
        last = await seed_report_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            page = (await client.get(f"/cycles/{middle}")).text
            header = (await client.get(f"/partials/cycles/{middle}/header")).text
            edge = (await client.get(f"/cycles/{last}")).text
        assert "<title>Cycle #2 &middot; test-strategy &mdash; Printer Dashboard</title>" in page
        assert "<li>Cycle #2</li>" in page
        assert "<h1>Cycle #2</h1>" in page
        assert f'href="/cycles/{first}" rel="prev">&lsaquo; #1</a>' in page
        assert f'href="/cycles/{last}" rel="next">#3 &rsaquo;</a>' in page
        for html in (page, header):
            meta = html[html.index('<p class="cycle-meta">') :]
            assert re.match(r'<p class="cycle-meta"><span title="[\d-]{10} [\d:]{8} UTC">', meta)
            assert re.search(r">\w{3} \w{3} \d{1,2}, \d\d:\d\d UTC</span>", meta)
            assert "completed" not in meta.split("</p>")[0]
        assert 'rel="next"' not in edge
        assert f"Cycle {middle[:12]}" not in page

    async def test_early_wake_links_the_check_that_fired(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        armed = await seed_report_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, armed)
        await _seed_watcher_check(tracking_store, wid, check_number=1)
        fired = await _seed_watcher_check(tracking_store, wid, check_number=2, triggered=True)
        await tracking_store.trigger_watcher(wid, "SPY broke 740")
        woken = await tracking_store.create_cycle(
            session_id=sid,
            harness="claude_agent_sdk",
            model="claude-opus-4-8",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            wake_reason="SPY broke 740",
        )
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/cycles/{woken}")).text
        assert f'<a href="/watcher-checks/{fired}">SPY broke 740</a>' in html
        assert "<h1>Cycle #2</h1>" in html
        assert '<p class="cycle-meta">' + status_badge_html("running", "status-running") in html

    async def test_failed_cycle_shows_error(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A failed cycle surfaces its error reason on the detail header."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.FAILED, error="agent timed out")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "agent timed out" in resp.text
            assert "Cycle failed:" in resp.text

    async def test_rate_limited_cycle_banner_wording(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A rate-limited cycle renders its own banner wording, not 'failed'."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.RATE_LIMITED, error="rate limit during cycle"
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "Cycle rate limited:" in resp.text
            assert "Cycle failed:" not in resp.text

    async def test_wake_reason_badge(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A cycle woken early by a watcher shows the trigger reason."""
        sid = await seed_session(tracking_store)
        cid = await tracking_store.create_cycle(
            session_id=sid,
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            wake_reason="BTC dropped 5%",
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "BTC dropped 5%" in resp.text

    async def test_shows_prompt(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert "Do some trading" in resp.text

    async def test_shows_orders(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_trade(tracking_store, cid, session_id=sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "150" in resp.text

    async def test_shows_tool_calls(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_tool_call(tracking_store, cid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "get_account" in resp.text
            assert "150ms" in resp.text

    async def test_shows_subagent_column(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # Seed tool calls from different subagents
        await tracking_store.log_tool_call(
            cycle_id=cid,
            tool_name="research_tool",
            args_json="{}",
            duration_ms=100,
            subagent_name="researcher",
        )
        await tracking_store.log_tool_call(
            cycle_id=cid,
            tool_name="analysis_tool",
            args_json="{}",
            duration_ms=50,
            subagent_name="analyzer",
        )
        # Also add a non-subagent call
        await tracking_store.log_tool_call(
            cycle_id=cid,
            tool_name="main_tool",
            args_json="{}",
            duration_ms=200,
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            # Tool-calls table attributes each call to its subagent
            assert "researcher" in resp.text
            assert "analyzer" in resp.text

    async def test_shows_metrics(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id=sid,
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10200"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("200"),
            session_id=sid,
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            # Equity shows the latest snapshot value
            assert "10,200" in resp.text

    async def test_structured_output(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        structured = json.dumps(
            {
                "summary": "Bought AAPL",
                "next_cycle_plan": "Monitor position",
                "wait_seconds": 900,
                "wake_at": "",
            }
        )
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.COMPLETED, structured_output=structured
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "Bought AAPL" in resp.text
            assert "Monitor position" in resp.text
            assert "15m" in resp.text

    async def test_structured_output_with_watcher(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        structured = json.dumps(
            {
                "summary": "Watching tech stocks",
                "next_cycle_plan": "",
                "wait_seconds": 1800,
                "wake_at": "",
                "watcher": {
                    "symbols": ["AAPL", "MSFT"],
                    "prompt": "Wake if price drops below $150",
                    "poll_seconds": 60,
                },
            }
        )
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.COMPLETED, structured_output=structured
        )
        # Create a watcher record so the inline watcher section shows it
        watcher = MagicMock()
        watcher.prompt = "Wake if price drops below $150"
        watcher.symbols = ["AAPL", "MSFT"]
        watcher.poll_seconds = 60
        watcher.baseline = "AAPL at 155, MSFT at 410"
        await tracking_store.create_watcher(sid, cid, watcher, triggers_json=EMPTY_TRIGGERS_JSON)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "MSFT" in resp.text
            assert "Wake if price drops below $150" in resp.text
            assert "60s" in resp.text
            assert ">Watcher<" in resp.text

    async def test_structured_output_with_wake_at(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        structured = json.dumps(
            {
                "summary": "Waiting for market open",
                "next_cycle_plan": "",
                "wait_seconds": 900,
                "wake_at": "2026-02-26T14:30:00+00:00",
            }
        )
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.COMPLETED, structured_output=structured
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "Wakes at" in resp.text
            assert "Feb 26 14:30 UTC" in resp.text

    async def test_has_tabs(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "tab-output" in resp.text
            assert "tab-cycle-orders" in resp.text
            assert "tab-tool-calls" in resp.text
            assert "tab-prompt" in resp.text

    async def test_tab_from_hash_is_picked_before_the_strip_paints(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Tabbed pages check the hash's tab right after their radios, ahead of the
        strip and panels, so a reload or shared link never flashes the default tab."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            for url in (f"/cycles/{cid}", f"/sessions/{sid}", "/activity"):
                page = (await client.get(url)).text
                pick = page.index("<script>pickHashTab();</script>")
                strip = page.index('<div class="tab-bar">')
                assert page.rindex('type="radio"', 0, strip) < pick < strip, url

    async def test_no_structured_output_shows_fallback(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "No structured summary" in resp.text
            # Agent log is in the Agent Log tab (seeded by seed_cycle)
            assert "Analysis complete" in resp.text

    async def test_running_cycle_streams_output(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Cycle detail page streams output live for a running cycle (SSE from scratch)."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(cid, seq=1, event_type="text", content="Running output")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert f"/sse/cycles/{cid}/output" in resp.text

    async def test_completed_cycle_shows_output_statically(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A completed cycle renders its output statically (no live stream)."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(cid, seq=1, event_type="text", content="Done output")
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/cycles/{cid}")
            assert resp.status_code == 200
            assert "Done output" in resp.text
            assert "sse-connect" not in resp.text
            # A finished log never changes, so the page doesn't poll it.
            assert f'hx-get="/partials/cycles/{cid}/output"' not in resp.text


class TestSessionPartials:
    async def test_summary_bar(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/summary-bar")
            assert resp.status_code == 200
            assert "<!DOCTYPE" not in resp.text

    async def test_sessions_table(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/sessions-active")
            assert resp.status_code == 200
            assert sid[:12] in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_session_header(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/header")
            assert resp.status_code == 200
            assert "test-strategy" in resp.text

    async def test_session_header_missing(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/sessions/nonexistent/header")
            assert resp.status_code == 200
            assert resp.text == ""

    async def test_cycles_table(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/cycles")
            assert resp.status_code == 200
            assert cid[:12] in resp.text

    async def test_cycles_table_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/cycles")
            assert resp.status_code == 200
            assert "No cycles" in resp.text

    async def test_cycles_table_leads_with_the_summary(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """What a cycle did reads first; status shows only when it wasn't a clean run."""
        sid = await seed_session(tracking_store)
        old = await seed_report_cycle(tracking_store, sid, summary="Held flat.")
        await backdate_runs(tracking_store, sid, datetime.now(UTC) - timedelta(days=400))
        failed = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(failed, CycleStatus.FAILED, error="boom")
        old_cycle = await tracking_store.get_cycle(old)
        assert old_cycle is not None
        old_start = old_cycle.started_at
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/cycles")).text
        headers = re.findall(r"<th[^>]*>([^<]*)</th>", html)
        assert headers == ["#", "When", "Summary", "Orders", "Equity Chg", "Duration"]
        assert '<div class="clamp-2">Held flat.</div>' in html
        assert '<span class="negative">&#9888; failed</span> boom</div>' in html
        assert "completed" not in html
        # Past the week the date shows, with its year once it's another year's
        assert f">{old_start:%b} {old_start.day} {old_start.year} {old_start:%H:%M}</td>" in html
        assert re.search(r">(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d\d:\d\d</td>", html)
        assert 'title="0 tool calls"' in html

    async def test_risk_partial_renders_without_banner(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/risk")
            assert resp.status_code == 200
            assert "Positions unavailable" not in resp.text

    async def test_risk_tab_shows_the_limits_the_next_cycle_enforces(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Percentage limits resolve as a cycle resolves them, against the allocation
        plus realized P&L, not marked equity: 20% of 10,000 + 100 is 2,020.00. The last
        cycle recorded 2,120.00 (20% of marked equity, 10,600)."""
        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "MSFT", "0", "300", "100")
        await seed_position(tracking_store, sid, "AAPL", "10", "100", "0")
        await tracking_store.create_cycle(
            session_id=sid,
            harness="claude_agent_sdk",
            model="claude-opus-4-8",
            agent_role=AgentRole.AGENT,
            strategy_name="test-strategy",
            config_snapshot={
                "risk_limits": {"max_position_value": "2120"},
                "risk_limits_pct_sources": {"max_position_value": "20"},
            },
            prompt="Do some trading",
        )
        strategy = make_strategy(
            capital_allocation=Decimal("10000"),
            risk=RiskLimits(max_position_value_pct=Decimal("20")),
        )
        monkeypatch.setattr(
            "printer.dashboard.routes._setup.load_strategy", lambda name, **_: strategy
        )
        async with _client(make_app()) as client:
            with structlog.testing.capture_logs() as logs:
                html = (await client.get(f"/partials/sessions/{sid}/risk")).text
        assert "$2,020.00 (20% equity)" in html
        assert "$2,120.00" not in html
        # The tab refreshes every 30 s; resolving is a cycle's event to log, not a render's.
        assert [e for e in logs if e["event"] == "pct_risk_resolved"] == []

    async def test_risk_partial_flags_unavailable_positions(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A failed position fetch is surfaced, not silently rendered as zero exposure."""
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)

        async def _boom(*args: object, **kwargs: object) -> list[object]:
            raise RuntimeError("broker down")

        monkeypatch.setattr("printer.dashboard.routes.partials.fetch_enriched_positions", _boom)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/risk")
            assert resp.status_code == 200
            assert "Positions unavailable" in resp.text
            assert "utilization may understate exposure" in resp.text

    async def test_session_orders_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/orders")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_session_orders_rationale_popover(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        oid = await _seed_trade(
            tracking_store,
            cid,
            session_id=sid,
            thesis="Oversold bounce off support",
            invalidation="Closes below 145",
        )
        # A plain order with no claims should not get an ⓘ affordance.
        await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/orders")
            assert resp.status_code == 200
            assert f'popovertarget="reason-{oid}"' in resp.text
            assert "Oversold bounce off support" in resp.text
            assert "Closes below 145" in resp.text
            # Exactly one order carries a thesis → exactly one popover trigger.
            assert resp.text.count("reason-btn") == 1

    async def test_session_orders_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/orders")
            assert resp.status_code == 200
            assert "No orders" in resp.text

    async def test_session_orders_pagination(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # Seed 3 orders so we can paginate with per_page=2
        for _ in range(3):
            await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            # Page 1 with per_page=2: should show 2 orders and Next button
            resp = await client.get(f"/partials/sessions/{sid}/orders?per_page=2&page=1")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "Next" in resp.text
            assert "1/2" in resp.text

            # Page 2: should show 1 order and Prev button
            resp = await client.get(f"/partials/sessions/{sid}/orders?per_page=2&page=2")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "Prev" in resp.text

            # Page beyond total: should clamp to last page
            resp = await client.get(f"/partials/sessions/{sid}/orders?per_page=2&page=99")
            assert resp.status_code == 200
            assert "AAPL" in resp.text

    async def test_session_fills_paginate_newest_first(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        for symbol in ("AAA", "BBB", "CCC"):
            order_id = f"ord-{symbol}"
            await tracking_store.record_session_order(
                order_id=order_id,
                client_order_id=f"ptr-{order_id}",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=symbol,
                side="buy",
                qty=Decimal("1"),
            )
            await tracking_store.virtual_book.record_fill(order_id, Decimal("1"), Decimal("100"))
        app = make_app()
        async with _client(app) as client:
            first, second, beyond = [
                (await client.get(f"/partials/sessions/{sid}/fills?per_page=2&page={page}")).text
                for page in (1, 2, 99)
            ]
        assert "CCC" in first and "BBB" in first and "AAA" not in first
        assert first.index("CCC") < first.index("BBB")
        assert "AAA" in second and "BBB" not in second
        assert "AAA" in beyond  # clamps to the last page

    async def test_positions_alpaca_error(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/positions")
            assert resp.status_code == 200
            assert "<!DOCTYPE" not in resp.text

    async def test_session_output_completed(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output")
            assert resp.status_code == 200
            assert "Analysis complete" in resp.text

    async def test_agent_log_is_keyed_to_its_cycle(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The preserved log carries its cycle's id, and the poll names that cycle,
        so a newer cycle's log replaces it instead of being preserved away."""
        sid = await seed_session(tracking_store)
        old = await seed_cycle(tracking_store, sid, output="Old cycle log")
        await tracking_store.complete_cycle(old, status=CycleStatus.COMPLETED)
        new = await seed_cycle(tracking_store, sid, output="New cycle log")
        await tracking_store.complete_cycle(new, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            page = await client.get(f"/sessions/{sid}")
            assert f'id="agent-log-{new}"' in page.text
            assert f"/partials/sessions/{sid}/output?have={new}" in page.text

            # A client still showing the old cycle's log gets the new one in full.
            resp = await client.get(f"/partials/sessions/{sid}/output?have={old}")
            assert f'id="agent-log-{new}"' in resp.text
            assert "New cycle log" in resp.text

    async def test_unchanged_agent_log_comes_back_as_empty_shell(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Polling with the latest finished cycle skips the log body; the client
        keeps its own node through hx-preserve."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid, output="Long agent log")
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output?have={cid}")
            assert resp.status_code == 200
            shell = f'<details id="agent-log-{cid}" class="sidebar-card" hx-preserve></details>'
            assert shell in resp.text
            assert "Long agent log" not in resp.text
            assert f"?have={cid}" in resp.text  # the next poll still names it

    async def test_summary_links_its_full_report(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The session's summary clamps on a phone and links out to the cycle that
        wrote it; the cycle page, already the full report, links nowhere."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        structured = json.dumps({"summary": "Bought AAPL", "wait_seconds": 900})
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.COMPLETED, structured_output=structured
        )
        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/output"):
                resp = await client.get(url)
                assert '<p class="clamp-lines report-summary">Bought AAPL</p>' in resp.text, url
                assert f'<a class="report-link" href="/cycles/{cid}">' in resp.text, url

            resp = await client.get(f"/cycles/{cid}")
            assert "<p>Bought AAPL</p>" in resp.text
            assert "report-link" not in resp.text

    async def test_next_cycle_plan_starts_collapsed(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The plan sits in a closed <details> on both pages. The session poll swaps
        its card whole, so there the plan is preserved per cycle to stay open."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        structured = json.dumps({"summary": "Bought AAPL", "next_cycle_plan": "Trim on strength"})
        await tracking_store.complete_cycle(
            cid, status=CycleStatus.COMPLETED, structured_output=structured
        )
        app = make_app()
        async with _client(app) as client:
            for url in (f"/sessions/{sid}", f"/partials/sessions/{sid}/output"):
                resp = await client.get(url)
                assert (
                    f'<details class="plan-details" id="plan-{cid}" hx-preserve>\n'
                    "        <summary>Next Cycle Plan</summary>"
                ) in resp.text, url

            resp = await client.get(f"/cycles/{cid}")
            assert '<details class="plan-details">' in resp.text
            assert "Trim on strength" in resp.text

    async def test_session_output_no_cycles_matches_the_page(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A new session's output panel reads the same on the page and on its refresh,
        rather than flipping to an empty agent log on the first poll."""
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            page = await client.get(f"/sessions/{sid}")
            partial = await client.get(f"/partials/sessions/{sid}/output")
        assert page.status_code == partial.status_code == 200
        assert "Starting agent" in page.text
        assert "Starting agent" in partial.text
        assert "Agent Log" not in partial.text

    async def test_session_output_running_streams_via_sse(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Running cycle streams from scratch over SSE — empty container, after=-1,
        and a self-contained #session-output region (no static pre-render)."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(cid, seq=1, event_type="text", content="Agent working...")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output")
            assert resp.status_code == 200
            assert f"/sse/cycles/{cid}/output?after=-1" in resp.text
            assert 'id="session-output"' in resp.text
            assert "data-reload-url" in resp.text
            # Live output is streamed over SSE, not pre-rendered into the HTML.
            assert "Agent working..." not in resp.text

    async def test_notes_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await tracking_store.save_note(session_id=sid, key="market_view", content="Bullish on tech")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert "market_view" in resp.text
            assert "Bullish on tech" in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_notes_partial_for_a_strategy_file_the_schema_now_refuses(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """After an upgrade, a stopped session's file may set a field that no longer
        exists: the page falls back to the default budget instead of failing."""
        (tmp_path / "example-old.yml").write_text(
            "name: example-old\nharness: noop\nstrategy: Example.\nfavourite_colour: blue\n"
        )
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("example-sid", "example-old", "noop", "")
        await tracking_store.complete_session("example-sid", SessionStatus.STOPPED)
        await tracking_store.save_note("example-sid", "thesis", "Example thesis")
        async with _client(make_app()) as client:
            resp = await client.get("/partials/sessions/example-sid/notes")
        assert resp.status_code == 200
        assert "14 of 40,000 chars" in resp.text

    async def test_notes_partial_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert "No agent notes" in resp.text

    async def test_notes_partial_flags_over_budget_volume(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The summary line states usage against the budget and turns into a
        warning once the store sits over it."""
        sid = await seed_session(tracking_store)
        await tracking_store.save_note(sid, "small", "fits fine")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert "1 note " in resp.text
            assert "9 of 40,000 chars" in resp.text
            assert "over budget" not in resp.text

            # A store written past the budget (only possible before the budget
            # applied, or after it was lowered) is flagged as ratchet-only.
            await tracking_store.save_note(sid, "huge", "X" * 40_000)
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert "40,009 of 40,000 chars" in resp.text
            assert "over budget: saves that grow the total are refused" in resp.text

    async def test_notes_partial_shows_history_and_deleted(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Overwritten notes get a version expander; deleted notes surface below."""
        sid = await seed_session(tracking_store)
        await tracking_store.save_note(sid, "thesis", "v1")
        await tracking_store.save_note(sid, "thesis", "v2")
        await tracking_store.save_note(sid, "stale", "gone soon")
        await tracking_store.delete_note(sid, "stale")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert "1 prior version" in resp.text
            assert f"/partials/sessions/{sid}/note-history?key=thesis" in resp.text
            assert "Deleted notes" in resp.text
            assert "stale" in resp.text
            assert "1 archived version" in resp.text

    async def test_notes_fold(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Each live note folds to its key line (open by default; base.html closes it
        on a phone), and the deleted list arrives folded with its count."""
        sid = await seed_session(tracking_store)
        await tracking_store.save_note(sid, "thesis", "X" * 1_234)
        await tracking_store.save_note(sid, "gone", "old")
        await tracking_store.delete_note(sid, "gone")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/notes")
            assert resp.status_code == 200
            assert (
                '<details class="agent-note" id="note-thesis" open data-phone-closed>' in resp.text
            )
            assert "1,234 chars" in resp.text
            assert (
                '<details class="deleted-notes" id="deleted-notes">\n'
                "    <summary>Deleted notes (1)</summary>"
            ) in resp.text

    async def test_note_history_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await tracking_store.save_note(sid, "thesis", "old thesis body")
        await tracking_store.save_note(sid, "thesis", "new thesis body")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/note-history?key=thesis")
            assert resp.status_code == 200
            assert "old thesis body" in resp.text
            assert "new thesis body" not in resp.text
            assert "overwrite" in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_output_partial_shows_watcher(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        watcher = MagicMock()
        watcher.prompt = "Watch for dip below $150"
        watcher.symbols = ["AAPL"]
        watcher.poll_seconds = 60
        watcher.baseline = "AAPL at 155"
        await tracking_store.create_watcher(
            session_id=sid,
            cycle_id=cid,
            watcher=watcher,
            triggers_json=EMPTY_TRIGGERS_JSON,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "60s" in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_latest_watcher_check_reads_at_body_size(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The freshest live status on the page isn't shrunk below its card's text."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        wid = await _seed_watcher(tracking_store, sid, cid)
        await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output")
            assert resp.status_code == 200
            check = resp.text[resp.text.index("Latest check:") :]
            check = check[: check.index("</div>")]
            assert "SPY at $450.25, QQQ at $380.10" in check
            assert "<small>SPY" not in check

    async def test_output_partial_hides_triggered_watcher(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Session output section should only show active watchers, not triggered."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        watcher = MagicMock()
        watcher.prompt = "Watch for dip"
        watcher.symbols = ["AAPL"]
        watcher.poll_seconds = 60
        watcher.baseline = "AAPL at 155"
        wid = await tracking_store.create_watcher(
            sid, cid, watcher, triggers_json=EMPTY_TRIGGERS_JSON
        )
        await tracking_store.trigger_watcher(wid, "AAPL dropped 3%")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/output")
            assert resp.status_code == 200
            assert "triggered</span>" not in resp.text


class TestCyclePartials:
    async def test_cycle_header(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/header")
            assert resp.status_code == 200
            running = status_badge_html("running", "status-running")
            assert f'<p class="cycle-meta">{running}' in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_cycle_header_missing(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/cycles/nonexistent/header")
            assert resp.status_code == 200
            assert resp.text == ""

    async def test_cycle_header_with_metrics(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # Record a buy+sell round trip to produce realized P&L
        await tracking_store.record_session_order(
            order_id="ord-buy-1",
            client_order_id="ptr-test-buy1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=cid,
        )
        await tracking_store.virtual_book.record_fill("ord-buy-1", Decimal("10"), Decimal("150.00"))
        await tracking_store.record_session_order(
            order_id="ord-sell-1",
            client_order_id="ptr-test-sell1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="sell",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=cid,
        )
        await tracking_store.virtual_book.record_fill(
            "ord-sell-1", Decimal("10"), Decimal("170.00")
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10200"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("200"),
            session_id=sid,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/header")
            assert resp.status_code == 200
            # Realized P&L: (170 - 150) * 10 = $200
            assert "$200" in resp.text

    async def test_cycle_orders(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/orders")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "150" in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_cycle_orders_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/orders")
            assert resp.status_code == 200
            assert "No orders" in resp.text

    async def test_cycle_tool_calls(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_tool_call(tracking_store, cid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/tool-calls")
            assert resp.status_code == 200
            assert "get_account" in resp.text
            assert status_badge_html("ok", "dim") in resp.text
            assert "<!DOCTYPE" not in resp.text

    async def test_cycle_tool_calls_with_error(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_tool_call(tracking_store, cid, error="Connection failed")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/tool-calls")
            assert resp.status_code == 200
            assert status_badge_html("error", "negative") in resp.text
            assert "Connection failed" in resp.text

    async def test_cycle_tool_calls_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/tool-calls")
            assert resp.status_code == 200
            assert "No tool calls" in resp.text

    async def test_cycle_watchers_show_check_count(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Cycle structured section should show watcher check stats."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        watcher = MagicMock()
        watcher.prompt = "Watch SPY"
        watcher.symbols = ["SPY"]
        watcher.poll_seconds = 30
        watcher.baseline = "SPY at 500"
        wid = await tracking_store.create_watcher(
            sid, cid, watcher, triggers_json=EMPTY_TRIGGERS_JSON
        )
        await seed_watcher_check(tracking_store, wid, 1, False, "ok", 1000)
        await seed_watcher_check(tracking_store, wid, 2, True, "triggered", 1500)
        await tracking_store.trigger_watcher(wid, "SPY > 505")
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/structured")
            assert resp.status_code == 200
            assert "2 checks" in resp.text

    async def test_cycle_output_completed(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/output")
            assert resp.status_code == 200
            assert "Analysis complete" in resp.text

    async def test_cycle_output_prefers_stream(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Completed cycle should show streamed output over SDK result text."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(
            cid, seq=1, event_type="text", content="[thinking]\nAnalyzing market...\n"
        )
        await tracking_store.append_event(
            cid, seq=2, event_type="text", content="[tool: get_positions]\n"
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/output")
            assert resp.status_code == 200
            assert "Analyzing market" in resp.text
            assert "Short result" not in resp.text

    async def test_cycle_output_running_static(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Cycle output partial renders static HTML (no SSE) even for running cycles."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/output")
            assert resp.status_code == 200
            assert "sse-connect" not in resp.text

    async def test_cycle_output_running_prepopulated(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Running cycle output partial shows existing output statically."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(
            cid, seq=1, event_type="text", content="Partial output so far..."
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/output")
            assert resp.status_code == 200
            assert "sse-connect" not in resp.text
            assert "Partial output so far..." in resp.text

    async def test_cycle_output_missing(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/cycles/nonexistent/output")
            assert resp.status_code == 200


class TestSSE:
    async def test_stream_completed_cycle(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(cid, seq=1, event_type="text", content="Hello world\n")
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sse/cycles/{cid}/output")
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            # Should contain the output and a done event
            assert "Hello world" in resp.text
            assert "event: done" in resp.text

    async def test_stream_nonexistent_cycle(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/sse/cycles/nonexistent/output")
            assert resp.status_code == 200
            # Should immediately send done event for missing cycle
            assert "event: done" in resp.text

    async def test_stream_multiline_output(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Multi-line output should use data: prefix per line (SSE spec)."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.append_event(
            cid, seq=1, event_type="text", content="Line 1\nLine 2\nLine 3"
        )
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/sse/cycles/{cid}/output")
            assert resp.status_code == 200
            # Formatted HTML is sent; content is preserved and multiline SSE works
            assert "Line 1" in resp.text
            assert "Line 2" in resp.text
            assert "Line 3" in resp.text
            assert "event: output" in resp.text

    async def test_stream_after_parameter(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The after param should skip output rows up to that line_num."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid, output="")
        await tracking_store.append_event(cid, seq=0, event_type="text", content="First chunk")
        await tracking_store.append_event(cid, seq=1, event_type="text", content="Second chunk")
        await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            # after=0 should skip seq 0 and only return seq 1+
            resp = await client.get(f"/sse/cycles/{cid}/output?after=0")
            assert "Second chunk" in resp.text
            assert "First chunk" not in resp.text


class TestLogsPage:
    async def test_the_event_filter_lists_events_not_the_lines_of_a_traceback(
        self, make_app: Callable[..., FastAPI], tmp_path: Path
    ):
        """A record carrying an HTML error page (a broker's 401) adds no events to the
        filter; the page shows that HTML escaped, as the record's own lines."""
        from tests.test_log_reader import _NGINX_401

        log_file = tmp_path / "printer.log"
        log_file.write_text(_NGINX_401)
        app = make_app()
        dashboard_state(app).log_path = log_file
        async with _client(app) as client:
            page = (await client.get("/logs")).text
            only = (await client.get("/logs?event=cycle_setup_failed")).text
        options = re.findall(r'<option value="([^"]*)"', page[page.index('id="log-event"') :])
        assert [o for o in options if o] == ["cycle_setup_failed", "portfolio_snapshot"]
        assert "&lt;hr&gt;&lt;center&gt;nginx&lt;/center&gt;" in only
        assert "<center>" not in page

    async def test_empty_state_when_no_matching_lines(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ):
        """A filter that matches nothing shows an empty-state message, not a blank panel."""
        monkeypatch.setattr("printer.dashboard.routes.pages.read_tail", lambda *a, **k: ([], 0))
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/logs")
            assert resp.status_code == 200
            assert "No log lines match the current filters" in resp.text


class TestEquityAPI:
    async def test_session_equity(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id=sid,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 1
            assert "timestamp" in data[0]
            # All of a session's history: its P&L, from $0 at its start.
            assert data[0]["pnl"] == 100.0

    async def test_session_equity_multiple_snapshots(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        for equity, pnl in [(10000, 50), (10100, 150), (10050, 100)]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=cid,
                equity=Decimal(str(equity)),
                buying_power=Decimal("5000"),
                total_pnl=Decimal(str(pnl)),
                session_id=sid,
            )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 3
            # The whole history, as recorded: no shift.
            assert [d["pnl"] for d in data] == [50.0, 150.0, 100.0]

    async def test_all_ends_on_the_session_pnl_and_a_window_shows_its_change(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A first snapshot that already carries P&L (+25 here) shifted the All line to end
        at 40 - 25 = 15, beside a header of +40.00. All now ends on +40.00, the books'
        realized 40; 1D still starts at $0 and shows the day's change, 40 - 30 = 10."""
        sid = await seed_session(tracking_store)
        await seed_position(tracking_store, sid, "MSFT", "0", "300", "40")
        now = datetime.now(UTC)
        for when, pnl in ((now - timedelta(days=3), "25"), (now - timedelta(hours=3), "30")):
            await seed_snapshot_at(tracking_store, sid, when, Decimal(pnl))
        await seed_snapshot_at(tracking_store, sid, now, Decimal("40"))
        async with _client(make_app()) as client:
            full = (await client.get(f"/api/equity/{sid}")).json()
            day = (await client.get(f"/api/equity/{sid}?range=1D")).json()
            compare = (await client.get(f"/api/equity/compare?session_ids={sid}")).json()
            page = (await client.get(f"/sessions/{sid}")).text
        assert _HERO.findall(page)[0] == "+$40.00"
        assert full[-1]["pnl"] == compare["series"][sid][-1]["pnl"] == 40.0
        assert [d["pnl"] for d in day] == [0.0, 10.0]

    async def test_empty_equity(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/api/equity/nonexistent")
            assert resp.status_code == 200
            assert resp.json() == []

    async def test_aggregate_equity(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Aggregate endpoint computes PnL from total_pnl when available."""
        from printer.support.utils import AGGREGATE_SESSION_ID

        # Seed aggregate sentinel snapshots (as manager.py would)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("15000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("200"),
            session_id=AGGREGATE_SESSION_ID,
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("15500"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("700"),
            session_id=AGGREGATE_SESSION_ID,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/api/equity/aggregate")
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 2
            # The whole history, as recorded: no shift.
            pnls = [d["pnl"] for d in data]
            assert pnls == [200.0, 700.0]

    async def test_aggregate_equity_uses_total_pnl(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Aggregate endpoint reads total_pnl directly — capital adds don't show as gains."""
        from printer.support.utils import AGGREGATE_SESSION_ID

        # Equity jumps 10k→20k from a capital add; total_pnl unchanged → flat chart.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=AGGREGATE_SESSION_ID,
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("20000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=AGGREGATE_SESSION_ID,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/api/equity/aggregate")
            data = resp.json()
            assert len(data) == 2
            pnls = [d["pnl"] for d in data]
            assert pnls == [0.0, 0.0]

    async def test_aggregate_equity_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """range filters the aggregate curve to a rolling window, rebased to $0 at its
        start; All is the whole history, as recorded."""
        from printer.support.utils import AGGREGATE_SESSION_ID

        now = datetime.now(UTC)
        await seed_snapshot_at(
            tracking_store, AGGREGATE_SESSION_ID, now - timedelta(days=10), Decimal("100")
        )
        await seed_snapshot_at(
            tracking_store, AGGREGATE_SESSION_ID, now - timedelta(hours=2), Decimal("400")
        )
        await seed_snapshot_at(
            tracking_store, AGGREGATE_SESSION_ID, now - timedelta(minutes=5), Decimal("600")
        )
        app = make_app()
        async with _client(app) as client:
            day = (await client.get("/api/equity/aggregate?range=1D")).json()
            # Only the last day's two points, rebased to the window start ($400).
            assert [d["pnl"] for d in day] == [0.0, 200.0]
            full = (await client.get("/api/equity/aggregate?range=all")).json()
            assert [d["pnl"] for d in full] == [100.0, 400.0, 600.0]
            assert (await client.get("/api/equity/aggregate?range=bogus")).status_code == 400

    async def test_session_equity_includes_benchmark_pnl(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """When snapshots have benchmark prices, the API includes benchmark_pnl."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # Baseline: $10k capital, SPY at $500.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        # SPY +1% → benchmark_pnl = $10k * 0.01 = $100.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10200"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("200"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("505"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 2
            assert data[0]["benchmark_pnl"] == 0.0
            assert data[1]["benchmark_pnl"] == 100.0
            # The chart's legend names the benchmark line by its symbol.
            page = (await client.get(f"/sessions/{sid}")).text
            assert f'data-url="/api/equity/{sid}" data-benchmark="SPY"' in page

    async def test_session_equity_omits_benchmark_pnl_when_no_data(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Snapshots without a benchmark price get no benchmark_pnl key."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=sid,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 1
            assert "benchmark_pnl" not in data[0]

    async def test_session_equity_omits_benchmark_pnl_with_only_one_priced_snapshot(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Need at least 2 priced snapshots in the bench run; otherwise the field is omitted."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # First snap predates the feature: no benchmark.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=sid,
        )
        # Second snap has benchmark — but with only one priced row, alpha can't be computed.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10100"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("100"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 2
            assert all("benchmark_pnl" not in d for d in data)

    async def test_session_equity_benchmark_rebases_when_capture_starts_late(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Benchmark line starts at the strategy's total_pnl when bench capture began.

        Without rebase, the chart's visual gap doesn't match the alpha KPI for
        sessions that booked P&L before the benchmark feature shipped.
        """
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # Pre-feature snapshot — strategy already booked $300 P&L.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10300"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("300"),
            session_id=sid,
        )
        # Bench capture begins at $300 P&L, SPY at $500.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10300"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("300"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        # Strategy gains another $200 (now +$500), SPY +1%.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10500"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("500"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("505"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 3
            # All is the history as recorded: the strategy had booked $300 already.
            assert "benchmark_pnl" not in data[0]
            assert data[0]["pnl"] == 300.0
            # Benchmark starts level with the strategy at bench-run start.
            assert data[1]["benchmark_pnl"] == 300.0
            # SPY +1% on $10k base → +$100.
            assert data[2]["benchmark_pnl"] == 400.0
            # Strategy gained $200 since; gap = $200 - $100 = $100 = alpha.
            assert data[2]["pnl"] == 500.0

    async def test_session_equity_omits_benchmark_pnl_when_base_capital_zero(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Mirrors compute_alpha's base <= 0 early-return — chart and KPI suppress together."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # equity == total_pnl on both → base_capital = 0; can't compute meaningful alpha.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("100"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("100"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("200"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("200"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("505"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 2
            assert all("benchmark_pnl" not in d for d in data)

    async def test_session_equity_benchmark_rebases_on_capital_add(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A capital add buys into the benchmark at its snapshot's price, and the line holds it."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        # $10k capital, SPY=500.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=sid,
            capital_allocation=Decimal("10000"),
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        # Strategy +$300; SPY +2% (500→510). Bench gain = $10k * 2% = $200.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10300"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("300"),
            session_id=sid,
            capital_allocation=Decimal("10000"),
            benchmark_symbol="SPY",
            benchmark_price=Decimal("510"),
        )
        # +$10k capital. SPY unchanged → no bench delta this segment; bench stays at $200.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("20300"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("300"),
            session_id=sid,
            capital_allocation=Decimal("20000"),
            benchmark_symbol="SPY",
            benchmark_price=Decimal("510"),
        )
        # Strategy +$200 more; SPY 510→561 (+10%) on the $20k plus the benchmark's $200.
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("20500"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("500"),
            session_id=sid,
            capital_allocation=Decimal("20000"),
            benchmark_symbol="SPY",
            benchmark_price=Decimal("561"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 4
            assert data[0]["benchmark_pnl"] == 0.0
            assert data[1]["benchmark_pnl"] == 200.0
            # Capital add itself doesn't move the benchmark line.
            assert data[2]["benchmark_pnl"] == 200.0
            assert data[3]["benchmark_pnl"] == 200 + (20000 + 200) * 51 / 510

    async def test_session_equity_benchmark_symbol_switch_uses_latest(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """If the benchmark symbol changes mid-session, only the latest contiguous run shows."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id=sid,
            benchmark_symbol="QQQ",
            benchmark_price=Decimal("400"),
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10100"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("100"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500"),
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10200"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("200"),
            session_id=sid,
            benchmark_symbol="SPY",
            benchmark_price=Decimal("510"),
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}")
            data = resp.json()
            assert len(data) == 3
            assert "benchmark_pnl" not in data[0]
            # SPY pair rebases level with the strategy at bench-run start (total_pnl=0).
            assert data[1]["benchmark_pnl"] == 100.0
            # SPY +2% on $10k base → +$200.
            assert data[2]["benchmark_pnl"] == 300.0

    async def test_session_equity_range_filters_to_window(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """range=1D keeps only the last day's snapshots; range=all keeps everything."""
        sid = await seed_session(tracking_store)
        now = datetime.now(UTC)
        await seed_snapshot_at(tracking_store, sid, now - timedelta(days=10), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, now - timedelta(hours=12), Decimal("300"))
        await seed_snapshot_at(tracking_store, sid, now - timedelta(minutes=5), Decimal("500"))
        app = make_app()
        async with _client(app) as client:
            day = (await client.get(f"/api/equity/{sid}?range=1D")).json()
            assert len(day) == 2
            # Rebased to the window's first in-range snapshot ($300): 300→0, 500→200.
            assert [d["pnl"] for d in day] == [0.0, 200.0]

            full = (await client.get(f"/api/equity/{sid}?range=all")).json()
            assert len(full) == 3
            # The whole history, as recorded: no shift.
            assert [d["pnl"] for d in full] == [100.0, 300.0, 500.0]

    async def test_session_equity_invalid_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}?range=bogus")
            assert resp.status_code == 400


class TestEquityCustomRange:
    """range=custom windows the curve by a pair of ET calendar dates."""

    @staticmethod
    async def _seed_days(store: TrackingStore, session_id: str) -> None:
        """One snapshot per ET day, June 1-4, plus the edges of June 3 ET."""
        for day, hour, pnl in [
            (1, 12, "100"),
            (2, 12, "200"),
            (3, 0, "300"),  # first instant of June 3 ET
            (3, 23, "400"),  # last hour of June 3 ET
            (4, 12, "500"),
        ]:
            await seed_snapshot_at(store, session_id, at_et(date(2026, 6, day), hour), Decimal(pnl))

    async def test_both_bounds_include_the_end_day(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            data = (
                await client.get(f"/api/equity/{sid}?range=custom&start=2026-06-02&end=2026-06-03")
            ).json()
            # June 2 noon + both June 3 edges; June 4 excluded. Rebased to $200.
            assert [d["pnl"] for d in data] == [0.0, 100.0, 200.0]

    async def test_one_sided_bounds(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            since = (await client.get(f"/api/equity/{sid}?range=custom&start=2026-06-03")).json()
            # June 3 00:00 ET onward — rebased to $300.
            assert [d["pnl"] for d in since] == [0.0, 100.0, 200.0]

            through = (await client.get(f"/api/equity/{sid}?range=custom&end=2026-06-02")).json()
            # No start: the history from the session's start, as recorded.
            assert [d["pnl"] for d in through] == [100.0, 200.0]

    async def test_window_with_no_snapshots_is_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(
                f"/api/equity/{sid}?range=custom&start=2026-05-01&end=2026-05-31"
            )
            assert resp.status_code == 200
            assert resp.json() == []

    @pytest.mark.parametrize(
        "qs",
        [
            "range=custom",  # neither bound
            "range=custom&start=not-a-date",
            "range=custom&end=2026-13-01",  # month 13
            "range=custom&start=2026-06-05&end=2026-06-01",  # inverted
            "range=custom&start=2026-6-1",  # not zero-padded
        ],
    )
    async def test_invalid_custom_windows_are_rejected(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], qs: str
    ):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            assert (await client.get(f"/api/equity/{sid}?{qs}")).status_code == 400

    @pytest.mark.parametrize("qs", ["start=0001-01-01", "end=9999-12-31"])
    async def test_extreme_bounds_are_open_ended_not_errors(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], qs: str
    ):
        """Both edges of the date range degrade to "no bound", symmetrically.

        ``date.max`` has no next day to build the exclusive upper bound from; that
        must not read as an error when the equivalent ``start`` is accepted.
        """
        sid = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}?range=custom&{qs}")
            assert resp.status_code == 200
            assert len(resp.json()) == 5

    async def test_start_end_ignored_for_preset_ranges(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A stale date pair on a preset request doesn't narrow (or 400) the window."""
        sid = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/{sid}?range=all&start=bogus&end=2026-06-01")
            assert resp.status_code == 200
            assert len(resp.json()) == 5

    async def test_aggregate_custom_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        from printer.support.utils import AGGREGATE_SESSION_ID

        await self._seed_days(tracking_store, AGGREGATE_SESSION_ID)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(
                "/api/equity/aggregate?range=custom&start=2026-06-03&end=2026-06-04"
            )
            assert [d["pnl"] for d in resp.json()] == [0.0, 100.0, 200.0]
            assert (
                await client.get("/api/equity/aggregate?range=custom&start=nope")
            ).status_code == 400

    @pytest.mark.parametrize("path", ["/", "session"])
    async def test_pages_render_the_custom_control(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], path: str
    ):
        """Both chart pages ship the Custom pill and its popover panel."""
        sid = await seed_session(tracking_store)
        url = f"/sessions/{sid}" if path == "session" else path
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(url)
            assert resp.status_code == 200
            assert 'popovertarget="range-pop"' in resp.text
            assert 'id="range-pop" popover' in resp.text
            assert 'data-range="custom"' in resp.text
            assert 'type="date" name="start"' in resp.text
            # Exactly one bar per page — the CSS anchor the panel pins to is
            # named on a class, so a second would silently mis-position.
            assert resp.text.count('id="range-pop" popover') == 1

    @pytest.mark.parametrize("path", ["/", "session"])
    async def test_every_offered_range_is_accepted_by_the_api(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], path: str
    ):
        """The buttons a page renders and the ranges the API accepts can't drift apart.

        The template names the range vocabulary independently of ``_RANGE_DELTAS``;
        a key in one and not the other renders a button that 400s into a blank chart.
        """
        sid = await seed_session(tracking_store)
        url = f"/sessions/{sid}" if path == "session" else path
        app = make_app()
        async with _client(app) as client:
            page = (await client.get(url)).text
            offered = set(re.findall(r'data-range="([^"]+)"', page))
            assert offered, "no range buttons rendered"
            # 'custom' carries dates; the presets stand alone.
            for range_ in offered:
                qs = "range=custom&start=2026-06-01" if range_ == "custom" else f"range={range_}"
                assert (await client.get(f"/api/equity/{sid}?{qs}")).status_code == 200, range_
            # The button pre-marked active must be the window the JS defaults to.
            assert 'class="range-btn active" data-range="all"' in page

    async def test_compare_custom_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid1 = await seed_session(tracking_store)
        sid2 = await seed_session(tracking_store)
        await self._seed_days(tracking_store, sid1)
        await self._seed_days(tracking_store, sid2)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(
                f"/api/equity/compare?session_ids={sid1},{sid2}"
                "&range=custom&start=2026-06-01&end=2026-06-02"
            )
            assert resp.status_code == 200
            series = resp.json()["series"]
            assert [d["pnl"] for d in series[sid1]] == [0.0, 100.0]
            assert [d["pnl"] for d in series[sid2]] == [0.0, 100.0]
            assert (
                await client.get(
                    f"/api/equity/compare?session_ids={sid1}&range=custom"
                    "&start=2026-06-05&end=2026-06-01"
                )
            ).status_code == 400


class TestDownsample:
    @staticmethod
    def _snaps(n: int) -> list[PortfolioSnapshot]:
        z = Decimal("0")
        return [
            PortfolioSnapshot(id=str(i), equity=z, buying_power=z, cash=z, total_pnl=Decimal(i))
            for i in range(n)
        ]

    def test_returns_input_unchanged_under_target(self):
        snaps = self._snaps(5)
        assert _downsample(snaps, 10) is snaps

    def test_caps_length_and_keeps_endpoints(self):
        snaps = self._snaps(1000)
        out = _downsample(snaps, 100)
        assert len(out) <= 101
        assert out[0].id == "0"
        assert out[-1].id == "999"

    def test_benchmark_line_ends_on_the_alpha_figure(self, monkeypatch: pytest.MonkeyPatch):
        """A downsampled chart's benchmark line, from a run that starts between the kept
        points, still spans the run that alpha reads."""
        monkeypatch.setattr("printer.dashboard.routes.charts._CHART_POINT_TARGET", 4)
        prices = [None, None, None, "100", "110", "99", "120", "125", "100", "108"]
        pnls = ["0", "10", "20", "40", "60", "30", "90", "120", "80", "100"]
        snaps = [
            PortfolioSnapshot(
                id=f"s{hour}",
                timestamp=datetime(2026, 1, 5, tzinfo=UTC) + timedelta(hours=hour),
                equity=Decimal("10000") + Decimal(pnl),
                buying_power=Decimal("0"),
                cash=Decimal("0"),
                total_pnl=Decimal(pnl),
                capital_allocation=Decimal("10000"),
                benchmark_symbol="SPY" if price else None,
                benchmark_price=Decimal(price) if price else None,
            )
            for hour, (price, pnl) in enumerate(zip(prices, pnls, strict=True))
        ]
        points = _to_chart_points(snaps, since=None)
        bench = [p["benchmark_pnl"] for p in points if "benchmark_pnl" in p]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert len(points) < len(snaps)
        assert bench[0] == 40.0
        assert (bench[-1] - bench[0]) / 10000 == float(alpha.benchmark_return) == 0.08


class TestSessionRowsToday:
    async def test_same_name_sessions_are_labelled_apart(self, tracking_store: TrackingStore):

        await tracking_store.create_session("aaaaaaaaaaaa", "example-options-trader", "h", "m")
        await tracking_store.create_session("bbbbbbbbbbbb", "example-options-trader", "h", "m")
        await tracking_store.create_session("cccccccccccc", "example-stock-trader", "h", "m")

        rows = await _home_rows(tracking_store, await tracking_store.list_sessions())

        assert sorted(r["strategy"] for r in rows) == [
            "example-options-trader · aaaaaaaa",
            "example-options-trader · bbbbbbbb",
            "example-stock-trader",
        ]

    async def test_today_pnl_is_day_scoped(self, tracking_store: TrackingStore):
        """Today = live cumulative - cumulative at today's ET open; Started is gone."""
        from printer.dashboard.formatters import fmt_pnl
        from printer.dashboard.routes._data import LiveSessionMetrics
        from printer.trading.sessions import trading_day_anchor

        sid = await seed_session(tracking_store)
        anchor = trading_day_anchor(datetime.now(UTC))
        # Older history and the at-open baseline; newest pre-anchor snapshot wins as baseline.
        await seed_snapshot_at(tracking_store, sid, anchor - timedelta(days=7), Decimal("50"))
        await seed_snapshot_at(tracking_store, sid, anchor - timedelta(minutes=5), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, anchor + timedelta(hours=1), Decimal("130"))

        sessions = await tracking_store.list_sessions(limit=10)
        # Live cumulative 160 → today = 160 - 100 (baseline at open) = 60, on the live basis.
        metrics = LiveSessionMetrics(pnl={sid: Decimal("160")}, exposure={})
        rows = await _home_rows(tracking_store, sessions, metrics)
        row = next(r for r in rows if r["id"] == sid)
        assert row["today_pnl"] == fmt_pnl(Decimal("60"))
        assert "started" not in row

    async def test_today_pnl_without_live_uses_latest_snapshot(self, tracking_store: TrackingStore):
        """No live metrics → 'today' = latest snapshot - at-open baseline."""
        from printer.dashboard.formatters import fmt_pnl
        from printer.trading.sessions import trading_day_anchor

        sid = await seed_session(tracking_store)
        anchor = trading_day_anchor(datetime.now(UTC))
        await seed_snapshot_at(tracking_store, sid, anchor - timedelta(minutes=5), Decimal("100"))
        await seed_snapshot_at(tracking_store, sid, anchor + timedelta(hours=1), Decimal("130"))

        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)  # no metrics
        row = next(r for r in rows if r["id"] == sid)
        assert row["today_pnl"] == fmt_pnl(Decimal("30"))  # 130 - 100

    async def test_fallback_pnl_counts_from_zero(self, tracking_store: TrackingStore):
        """No live metrics → lifetime P&L is the latest snapshot's: zero at the session's
        birth, not its first snapshot, which a fill can precede."""
        from printer.dashboard.formatters import fmt_pnl

        sid = await seed_session(tracking_store)
        now = datetime.now(UTC)
        await seed_snapshot_at(tracking_store, sid, now - timedelta(days=9), Decimal("10"))
        for i, pnl in enumerate(["40", "60", "80", "110"]):
            await seed_snapshot_at(tracking_store, sid, now - timedelta(days=4 - i), Decimal(pnl))

        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)  # no metrics
        row = next(r for r in rows if r["id"] == sid)
        assert row["pnl"] == fmt_pnl(Decimal("110"))  # the latest, from zero
        assert row["equity"] == "$10,000.00"  # the latest snapshot's

    async def test_today_pnl_counts_from_zero_when_opened_today(
        self, tracking_store: TrackingStore
    ):
        """A session with no pre-open snapshot was born today: 'today' counts from zero,
        its P&L at birth, so it equals its total."""
        from printer.dashboard.formatters import fmt_pnl
        from printer.dashboard.routes._data import LiveSessionMetrics
        from printer.trading.sessions import trading_day_anchor

        sid = await seed_session(tracking_store)
        anchor = trading_day_anchor(datetime.now(UTC))
        await seed_snapshot_at(tracking_store, sid, anchor + timedelta(minutes=30), Decimal("10"))
        await seed_snapshot_at(tracking_store, sid, anchor + timedelta(hours=1), Decimal("25"))

        sessions = await tracking_store.list_sessions(limit=10)
        metrics = LiveSessionMetrics(pnl={sid: Decimal("40")}, exposure={})
        rows = await _home_rows(tracking_store, sessions, metrics)
        row = next(r for r in rows if r["id"] == sid)
        assert row["today_pnl"] == fmt_pnl(Decimal("40"))  # live 40 - zero at birth
        assert row["pnl"] == row["today_pnl"]


class TestTodayPnlReconciles:
    """Regression: 'Today' keys off the live cumulative, immune to noisy mid-day snapshots."""

    async def test_today_reconciles_with_live_through_noisy_snapshots(
        self, tracking_store: TrackingStore
    ):
        """A noisy intraday sequence.

        At-open baseline -96, then volatile intraday snapshots (-69/-138/-195/-44).
        The old snapshot-delta 'today' read -99 at the -195 dip; keying off the live
        cumulative makes per-row and summary 'Today' agree and tie to the 'P&L' column
        (P&L_today = P&L_cumulative_live - baseline).
        """
        from printer.dashboard.formatters import fmt_pnl
        from printer.dashboard.routes._data import (
            LiveSessionMetrics,
        )
        from printer.trading.sessions import trading_day_anchor

        sid = await seed_session(tracking_store)
        anchor = trading_day_anchor(datetime.now(UTC))
        await seed_snapshot_at(tracking_store, sid, anchor - timedelta(minutes=10), Decimal("-96"))
        for mins, pnl in ((60, "-69"), (90, "-138"), (120, "-195"), (150, "-44")):
            await seed_snapshot_at(
                tracking_store, sid, anchor + timedelta(minutes=mins), Decimal(pnl)
            )

        sessions = await tracking_store.list_sessions(limit=10)
        # Live cumulative is -44 (recovered) → today = -44 - (-96) = +52, never -99.
        metrics = LiveSessionMetrics(pnl={sid: Decimal("-44")}, exposure={})
        rows = await _home_rows(tracking_store, sessions, metrics)
        row = next(r for r in rows if r["id"] == sid)
        assert row["today_pnl"] == fmt_pnl(Decimal("52"))
        assert row["pnl"] == fmt_pnl(Decimal("-44"))  # P&L column = live cumulative
        summary = await _home_summary(tracking_store, sessions, metrics)
        assert summary["today_pnl"] == fmt_pnl(Decimal("52"))  # aggregate matches per-row


class TestTradingDayAnchor:
    def test_anchor_is_et_midnight_in_utc(self):
        from printer.trading.sessions import trading_day_anchor

        # Summer (EDT = UTC-4): 16:00 UTC on the 25th → midnight ET = 04:00 UTC same day.
        assert trading_day_anchor(datetime(2026, 6, 25, 16, 0, tzinfo=UTC)) == datetime(
            2026, 6, 25, 4, 0, tzinfo=UTC
        )
        # 02:00 UTC is still the prior ET date (22:00 EDT) → anchor rolls back a day.
        assert trading_day_anchor(datetime(2026, 6, 25, 2, 0, tzinfo=UTC)) == datetime(
            2026, 6, 24, 4, 0, tzinfo=UTC
        )
        # Winter (EST = UTC-5): midnight ET = 05:00 UTC.
        assert trading_day_anchor(datetime(2026, 1, 15, 12, 0, tzinfo=UTC)) == datetime(
            2026, 1, 15, 5, 0, tzinfo=UTC
        )


class TestSessionRowsIdleBadge:
    async def _seed_idle_cycles(
        self,
        store: TrackingStore,
        sid: str,
        n: int,
        *,
        idle_days: int = 6,
        status: CycleStatus = CycleStatus.COMPLETED,
    ) -> str:
        """Seed *n* finished cycles, backdated *idle_days* into the past."""
        cid = ""
        for _ in range(n):
            cid = await seed_cycle(store, sid, output="")
            await store.complete_cycle(cid, status)
        backdated = (datetime.now(UTC) - timedelta(days=idle_days)).isoformat()
        await store._conn.execute(
            "UPDATE agent_runs SET started_at = ? WHERE session_id = ?", (backdated, sid)
        )
        await store._conn.commit()
        return cid

    async def test_badge_for_no_order_cash_heavy_session(self, tracking_store: TrackingStore):
        from printer.dashboard.routes._data import _IDLE_BADGE_MIN_CYCLES

        sid = await seed_session(tracking_store)
        cid = await self._seed_idle_cycles(tracking_store, sid, _IDLE_BADGE_MIN_CYCLES)
        await tracking_store.log_portfolio_snapshot(
            cid,
            equity=Decimal("10000"),
            buying_power=Decimal("9600"),
            total_pnl=Decimal("0"),
            session_id=sid,
            cash=Decimal("9600"),
        )
        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)
        row = next(r for r in rows if r["id"] == sid)
        assert "No orders in 6d" in row["idle_detail"]
        assert f"({_IDLE_BADGE_MIN_CYCLES} cycles)" in row["idle_detail"]
        assert "96% cash" in row["idle_detail"]

    async def test_no_badge_when_quiet_stretch_is_an_outage(self, tracking_store: TrackingStore):
        """Failed attempts are infrastructure, not idleness — they must not
        count toward the badge's cycle threshold."""
        from printer.dashboard.routes._data import _IDLE_BADGE_MIN_CYCLES

        sid = await seed_session(tracking_store)
        cid = await self._seed_idle_cycles(
            tracking_store, sid, _IDLE_BADGE_MIN_CYCLES, status=CycleStatus.FAILED
        )
        await tracking_store.log_portfolio_snapshot(
            cid,
            equity=Decimal("10000"),
            buying_power=Decimal("9600"),
            total_pnl=Decimal("0"),
            session_id=sid,
            cash=Decimal("9600"),
        )
        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)
        row = next(r for r in rows if r["id"] == sid)
        assert row["idle_detail"] == ""

    async def test_no_badge_for_recent_idle_stretch(self, tracking_store: TrackingStore):
        """Enough quiet cycles, but the capital hasn't been idle long enough yet."""
        from printer.dashboard.routes._data import _IDLE_BADGE_MIN_CYCLES

        sid = await seed_session(tracking_store)
        cid = await self._seed_idle_cycles(tracking_store, sid, _IDLE_BADGE_MIN_CYCLES, idle_days=1)
        await tracking_store.log_portfolio_snapshot(
            cid,
            equity=Decimal("10000"),
            buying_power=Decimal("9600"),
            total_pnl=Decimal("0"),
            session_id=sid,
            cash=Decimal("9600"),
        )
        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)
        row = next(r for r in rows if r["id"] == sid)
        assert row["idle_detail"] == ""

    async def test_no_badge_for_invested_session(self, tracking_store: TrackingStore):
        """A long no-order stretch while fully deployed is holding, not idleness."""
        from printer.dashboard.routes._data import _IDLE_BADGE_MIN_CYCLES

        sid = await seed_session(tracking_store)
        cid = await self._seed_idle_cycles(tracking_store, sid, _IDLE_BADGE_MIN_CYCLES)
        await tracking_store.log_portfolio_snapshot(
            cid,
            equity=Decimal("10000"),
            buying_power=Decimal("500"),
            total_pnl=Decimal("0"),
            session_id=sid,
            cash=Decimal("500"),
        )
        sessions = await tracking_store.list_sessions(limit=10)
        rows = await _home_rows(tracking_store, sessions)
        row = next(r for r in rows if r["id"] == sid)
        assert row["idle_detail"] == ""


class TestSessionExposure:
    async def test_exposure_column_reflects_market_value(self, tracking_store: TrackingStore):
        """The Exposure column shows live market-value exposure; '—' without metrics."""
        from printer.dashboard.formatters import fmt_decimal
        from printer.dashboard.routes._data import (
            LiveSessionMetrics,
        )

        sid = await seed_session(tracking_store)
        sessions = await tracking_store.list_sessions(limit=10)

        # Without metrics → em dash.
        rows = await _home_rows(tracking_store, sessions)
        assert next(r for r in rows if r["id"] == sid)["exposure"] == "—"

        # With live metrics → formatted exposure, and the summary total matches.
        metrics = LiveSessionMetrics(pnl={sid: Decimal("0")}, exposure={sid: Decimal("3500")})
        rows = await _home_rows(tracking_store, sessions, metrics)
        assert next(r for r in rows if r["id"] == sid)["exposure"] == fmt_decimal(Decimal("3500"))

        summary = await _home_summary(tracking_store, sessions, metrics)
        assert summary["total_exposure"] == fmt_decimal(Decimal("3500"))

    async def test_summary_exposure_hidden_when_zero(self, tracking_store: TrackingStore):
        from printer.dashboard.routes._data import LiveSessionMetrics

        sessions = await tracking_store.list_sessions(limit=10)
        summary = await _home_summary(
            tracking_store, sessions, LiveSessionMetrics(pnl={}, exposure={})
        )
        assert summary["total_exposure"] is None


def _app_with_stock_quotes(make_app: Callable[..., FastAPI], market_data: AsyncMock) -> FastAPI:
    from printer.support.types import MarketType

    app = make_app()
    override_services(app, market_data={MarketType.STOCKS: market_data})
    return app


_TOTAL_PNL = re.compile(r"Total P&amp;L</strong><br>\s*<span[^>]*>([^<]*)</span>")
_UNREALIZED_TILE = re.compile(r"Unrealized P&amp;L</strong><br>\s*<span[^>]*>([^<]*)</span>")
_HERO = re.compile(r'class="hero-pnl-(?:value|return) [^"]*">([^<]*)<')
_HERO_EQUITY = re.compile(r">Equity</div>\s*([^<]+?)\s*</div>")


_TODAY_PNL = re.compile(r'id="today-pnl-value" class="[^"]*">([^<]*)</span>')
_ROW_PNL = re.compile(r'<td class="num rc-value"><span class="[^"]*">([^<]+)</span>')


def _position_row_pnl(html: str, symbol: str) -> list[str]:
    """The unrealized P&L and P&L % a position table shows for *symbol*'s row."""
    row = re.search(rf"<tr>(?:(?!</tr>).)*>{symbol}</td>(?:(?!</tr>).)*</tr>", html, re.S)
    assert row, symbol
    return re.findall(r'<td class="num rc-(?:value|meta-end)"><span[^>]*>([^<]*)</span>', row[0])


class TestHomeTotalPnl:
    async def test_failed_quote_keeps_the_snapshot_pnl(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A quote that can't be read leaves the position unpriced; its session counts
        at its snapshot values rather than as if the position had no gain."""
        from printer.trading.sessions import trading_day_anchor

        sid = await seed_session(tracking_store)
        now = datetime.now(UTC)
        day_open = trading_day_anchor(now)
        await seed_snapshot_at(tracking_store, sid, day_open - timedelta(hours=1), Decimal("0"))
        await seed_snapshot_at(tracking_store, sid, now, Decimal("40"))
        await seed_position(
            tracking_store,
            session_id=sid,
            symbol="AAPL",
            qty="10",
            avg_entry_price="100",
            realized_pnl="0",
        )
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(side_effect=ConnectionError("feed down"))
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            page = (await client.get("/")).text
        quotes.get_snapshots.assert_awaited()
        total, today = _TOTAL_PNL.search(page), _TODAY_PNL.search(page)
        assert total and total.group(1) == "+$40.00"
        assert today and today.group(1) == "+$40.00"
        assert "$10,000.00" in page  # Total Equity: the active row's snapshot equity
        assert _ROW_PNL.findall(page) == ["+$40.00"]
        # Exposure needs no quote: the position still counts at its cost basis, marked so.
        assert '<td class="num">$1,000.00 <small class="dim"' in page
        assert summary_tiles(page)["Open Positions"] == "1 ($1,000.00, 1 at cost)"

    async def test_one_quote_request_prices_every_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Sessions holding the same symbol share one request per market, and each
        keeps its own quantity in the totals."""
        from tests.helpers import make_snapshot

        for qty in ("10", "5"):
            sid = await seed_session(tracking_store)
            await seed_position(
                tracking_store,
                session_id=sid,
                symbol="AAPL",
                qty=qty,
                avg_entry_price="100",
                realized_pnl="0",
            )
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(return_value=[make_snapshot("AAPL", price=Decimal("110"))])
        async with _client(_app_with_stock_quotes(make_app, quotes)) as client:
            page = (await client.get("/")).text
        quotes.get_snapshots.assert_awaited_once()
        assert quotes.get_snapshots.call_args.args[0] == ["AAPL"]
        rows = _ROW_PNL.findall(page)
        assert sorted(rows) == ["+$100.00", "+$50.00"]
        total = _TOTAL_PNL.search(page)
        assert total and total.group(1) == "+$150.00"

    async def test_lifetime_pnl_moves_with_live_prices(self, tracking_store: TrackingStore):
        """Total P&L sums each session's P&L as its row shows it, live where priced;
        Total Equity sums the active rows' equity."""
        from printer.dashboard.formatters import fmt_decimal, fmt_pnl
        from printer.dashboard.routes._data import LiveSessionMetrics

        now = datetime.now(UTC)
        live = await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, live, now - timedelta(hours=2), Decimal("100"))
        retired = await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, retired, now - timedelta(days=31), Decimal("0"))
        await seed_snapshot_at(tracking_store, retired, now - timedelta(days=30), Decimal("-40"))
        await tracking_store.complete_session(retired, SessionStatus.STOPPED)

        sessions = await tracking_store.get_sessions_bulk([live, retired])
        metrics = LiveSessionMetrics(pnl={live: Decimal("130")}, exposure={})
        summary = await _home_summary(tracking_store, sessions, metrics)
        assert summary["total_pnl"] == fmt_pnl(Decimal("90"))  # 130 live + -40 retired
        # The live session's snapshot equity, moved by its P&L since: 10000 + (130 - 100).
        assert summary["total_equity"] == fmt_decimal(Decimal("10030"))

    async def test_tile_on_home(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        now = datetime.now(UTC)
        await seed_snapshot_at(tracking_store, sid, now - timedelta(days=1), Decimal("0"))
        await seed_snapshot_at(tracking_store, sid, now, Decimal("25"))
        app = make_app()
        async with _client(app) as client:
            for url in ("/", "/partials/summary-bar"):
                html = (await client.get(url)).text
                assert "<strong>Total P&amp;L</strong>" in html, url
                assert '<span class="positive">+$25.00</span>' in html, url
                assert "Active Sessions" not in html, url

    async def test_totals_cover_every_session_and_match_the_rows(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Past the stopped group's first page, sessions still count in the totals, and
        the page and its refresh agree: the tiles sum every row, on every page."""
        now = datetime.now(UTC)
        page_two = []
        for days in (40, 41):  # oldest: sorts past page 1
            sid = await seed_session(tracking_store)
            await backdate_session(tracking_store, sid, now - timedelta(days=days))
            page_two.append(sid)
        # One priced from its book, one from its snapshots.
        await seed_position(
            tracking_store,
            session_id=page_two[0],
            symbol="AAPL",
            qty="0",
            avg_entry_price="0",
            realized_pnl="50",
        )
        await seed_snapshot_at(tracking_store, page_two[1], now - timedelta(days=3), Decimal("10"))
        await seed_snapshot_at(tracking_store, page_two[1], now - timedelta(days=2), Decimal("40"))
        on_page_one = await seed_session(tracking_store)
        await seed_snapshot_at(tracking_store, on_page_one, now - timedelta(days=2), Decimal("0"))
        await seed_snapshot_at(tracking_store, on_page_one, now - timedelta(days=1), Decimal("5"))
        for _ in range(19):
            await seed_session(tracking_store)
        for session in await tracking_store.list_sessions(limit=None):
            await tracking_store.complete_session(session.id, status=SessionStatus.STOPPED)

        app = make_app()
        async with _client(app) as client:
            page = (await client.get("/")).text
            tiles = (await client.get("/partials/summary-bar")).text
            rows = [(await client.get(f"/partials/sessions-table?page={n}")).text for n in (1, 2)]
        assert all(f'href="/sessions/{sid}"' not in page for sid in page_two)
        assert all(f'href="/sessions/{sid}"' in rows[1] for sid in page_two)
        row_sum = sum((money(v) for html in rows for v in _ROW_PNL.findall(html)), Decimal(0))
        assert row_sum == Decimal("95")  # 50 live + the latest snapshots' 40 and 5
        page_total, refresh_total = _TOTAL_PNL.search(page), _TOTAL_PNL.search(tiles)
        assert page_total and refresh_total
        assert page_total.group(1) == refresh_total.group(1) == "+$95.00"
        # Nothing active and nothing held: no figure, and no stopped line.
        assert summary_tiles(page)["Total Equity"] == "— active sessions"

    async def test_total_equity_is_the_active_rows_equity(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Total Equity adds up the Active rows, a line under it the stopped sessions still
        holding positions, and Total P&L, every session's, says so.

        Each row's equity is its snapshot's, moved by its live P&L since: active
        10,050 + (142.50 - 50) = 10,142.50 and idle 5,000. Total Equity is 15,142.50.
        Of the stopped rows, holding (2,000 + (-28 - 0) = 1,972.00) holds TSLA and flat
        (995.50) holds nothing: the line reads +1,972.00. The old reading, live capital
        17,000 plus every session's P&L (+110), was 17,110."""
        await _seed_books(tracking_store)
        async with _client(_quoted(make_app)) as client:
            active = (await client.get("/partials/sessions-active")).text
            for url in ("/", "/partials/summary-bar"):
                html = (await client.get(url)).text
                tiles = summary_tiles(html)
                assert tiles["Total Equity"] == (
                    "$15,142.50 active sessions +$1,972.00 in stopped sessions"
                ), url
        assert sorted(ROW_EQUITY.findall(active)) == ["$10,142.50", "$5,000.00"]

    async def test_pnl_tiles_say_what_part_stopped_sessions_hold(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Total P&L and Today P&L cover every session, while the stopped rows sit folded
        away: each says so, and a line names the stopped part, so the Active rows plus
        the line make the tile.

        Today: active 142.50 - 50 = 92.50, idle 0, holding -28 - 0 = -28.00, flat 0:
        +64.50, -28.00 of it stopped. Total: active +142.50, holding -28, flat -4.50:
        +110.00, -32.50 of it stopped."""
        await _seed_books(tracking_store)
        async with _client(_quoted(make_app)) as client:
            for url in ("/", "/partials/summary-bar"):
                tiles = summary_tiles((await client.get(url)).text)
                assert tiles["Total P&L"] == (
                    "+$110.00 all sessions incl. -$32.50 in stopped sessions"
                ), url
                assert tiles["Today P&L"] == (
                    "+$64.50 all sessions incl. -$28.00 in stopped sessions"
                ), url

    async def test_total_equity_with_nothing_active_still_counts_stopped_holdings(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Nothing active leaves the tile unknown, not $0; the stopped sessions still
        holding positions keep their line: active (now stopped, AAPL) 10,142.50 +
        holding (TSLA) 1,972.00 = 12,114.50. idle and flat hold nothing."""
        await _seed_books(tracking_store)
        for session in await tracking_store.list_sessions(limit=None):
            await tracking_store.complete_session(session.id, status=SessionStatus.STOPPED)
        async with _client(_quoted(make_app)) as client:
            html = (await client.get("/")).text
        tiles = summary_tiles(html)
        assert tiles["Total Equity"] == "— active sessions +$12,114.50 in stopped sessions"
        # Each "incl." part here is the whole tile, so it adds nothing and stays out.
        assert tiles["Total P&L"] == "+$110.00 all sessions"
        assert tiles["Today P&L"] == "+$64.50 all sessions"
        assert tiles["Open Positions"] == "2 ($1,480.00)"

    async def test_stopped_line_leaves_out_a_session_with_no_equity(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A stopped session holding a position but with no snapshot shows "—" for
        Equity, which no one can add: the line adds the rest (holding, 1,972.00), and
        drops out when no holder has a figure."""
        await _seed_books(tracking_store)
        blank = await seed_session(tracking_store)
        await seed_position(tracking_store, blank, "AMD", "3", "90", "0")
        await tracking_store.complete_session(blank, status=SessionStatus.STOPPED)
        async with _client(_quoted(make_app)) as client:
            html = (await client.get("/")).text
        assert summary_tiles(html)["Total Equity"] == (
            "$15,142.50 active sessions +$1,972.00 in stopped sessions"
        )

    async def test_live_totals_add_up_as_the_rows_show_them(self, tracking_store: TrackingStore):
        """Three sessions priced live at +0.004 each show $0.00, so Total and Today P&L
        read $0.00, not the raw sum's +$0.01."""
        sids = [await seed_session(tracking_store) for _ in range(3)]
        sessions = await tracking_store.get_sessions_bulk(sids)
        metrics = LiveSessionMetrics(pnl=dict.fromkeys(sids, Decimal("0.004")), exposure={})
        rows = await _home_rows(tracking_store, sessions, metrics)
        summary = await _home_summary(tracking_store, sessions, metrics)
        assert [r["pnl"]["value"] for r in rows] == ["$0.00"] * 3
        assert summary["total_pnl"]["value"] == summary["today_pnl"]["value"] == "$0.00"

    async def test_tiles_add_up_the_rows_as_shown_to_the_cent(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A tile is the sum a person gets adding its column, row by shown row.

        Three sessions, each holding a share with no quote, so each row reads its
        snapshots: P&L 0 at equity 10,000, then 0.004 at 10,000.004. Each row shows
        Equity 10,000.00, P&L and Today 0.00. The tiles add the shown rows: 30,000.00
        and 0.00, where the raw sums (30,000.012 and 0.012) read 30,000.01 and +0.01."""
        now = datetime.now(UTC)
        for _ in range(3):
            sid = await seed_session(tracking_store)
            await seed_position(tracking_store, sid, "AAPL", "1", "100", "0")
            await seed_snapshot_at(tracking_store, sid, now - timedelta(hours=1), Decimal("0"))
            await tracking_store.log_portfolio_snapshot(
                None, Decimal("10000.004"), Decimal("0"), Decimal("0.004"), session_id=sid
            )
        async with _client(_quoted(make_app, ())) as client:
            page = (await client.get("/")).text
        assert sorted(ROW_EQUITY.findall(page)) == ["$10,000.00"] * 3
        assert _ROW_PNL.findall(page) == ["$0.00"] * 3
        tiles = summary_tiles(page)
        assert tiles["Total Equity"] == "$30,000.00 active sessions"
        assert tiles["Total P&L"] == "$0.00 all sessions"
        assert tiles["Today P&L"] == "$0.00 all sessions"

    @pytest.mark.parametrize(
        "path",
        ["/", "/partials/summary-bar", "/partials/sessions-active", "/partials/sessions-table"],
    )
    async def test_query_count_does_not_grow_with_sessions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], path: str
    ):
        """Home reads each kind of fact in one bulk query, however many sessions it
        shows: live ones with a report, watcher and streak, and recently auto-stopped."""
        app = make_app()

        async def seed_mix() -> None:
            sid = await seed_session(tracking_store)
            cid = await seed_report_cycle(tracking_store, sid)
            await _seed_watcher(tracking_store, sid, cid)
            await seed_snapshot_at(tracking_store, sid, datetime.now(UTC), Decimal("5"))
            await tracking_store.set_streak_starts(
                sid,
                rate_limited_since=datetime.now(UTC),
                failing_since=None,
                failing_reason=None,
            )
            stopped = await seed_session(tracking_store)
            await seed_report_cycle(tracking_store, stopped)
            await tracking_store.complete_session(
                stopped, SessionStatus.STOPPED, reason=StopReason.AUTO_STOP_FAILURES
            )

        counts = []
        for batch in (1, 5):
            for _ in range(batch):
                await seed_mix()
            async with _client(app) as client, captured_sql(tracking_store) as statements:
                assert (await client.get(path)).status_code == 200
            counts.append(len(statements))
        assert counts[0] == counts[1], counts


class TestHomeReportHeadlines:
    async def test_live_session_shows_its_newest_report(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """The teaser is the newest *report*: a later failed attempt has none to show."""
        sid = await seed_session(tracking_store)
        await seed_report_cycle(tracking_store, sid, summary="Old report.")
        long = "C12, Mon 3/2\n\npost-close. " + "Book FLAT, realized +$40.0. " * 10
        report = await seed_report_cycle(tracking_store, sid, summary=long)
        failed = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(failed, CycleStatus.FAILED, error="boom")
        stopped = await seed_session(tracking_store)
        await seed_report_cycle(tracking_store, stopped, summary="Retired report.")
        await tracking_store.complete_session(stopped, SessionStatus.STOPPED)

        app = make_app()
        async with _client(app) as client:
            html = (await client.get("/partials/sessions-active")).text
        cells = re.findall(
            r'<td colspan="11" class="rc-note"><a class="headline-link clamp-2" '
            r'href="([^"]+)"[^>]*>([^<]+)</a>',
            html,
        )
        assert len(cells) == 1
        href, text = cells[0]
        assert href == f"/cycles/{report}"
        assert text.startswith("C12, Mon 3/2 post-close. Book FLAT")  # whitespace collapsed
        assert len(text) <= 140 and text.endswith("…")
        assert "Retired report." not in html


class TestAlpacaIntegration:
    """Tests with a connected (mock) Alpaca client returning realistic data."""

    async def test_positions_partial_with_data(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        # Seed a virtual position (not an Alpaca position)
        await seed_position(
            tracking_store,
            session_id=sid,
            symbol="AAPL",
            qty="10",
            avg_entry_price="140",
            realized_pnl="0",
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/positions")
            assert resp.status_code == 200
            assert "AAPL" in resp.text
            assert "$140" in resp.text

    async def test_sessions_page_shows_open_positions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Open Positions" in resp.text

    async def test_positions_empty_when_no_virtual_positions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        # No virtual positions for this strategy -> empty
        app = make_app(alpaca_factory=_connected_alpaca)
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/positions")
            assert resp.status_code == 200
            assert "No open positions" in resp.text


class TestAgentControl:
    """Tests for dashboard agent control routes (start/stop/resume)."""

    async def test_control_bar_shown(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Start Strategy" in resp.text

    async def test_stop_button_shown_for_running_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Stop" in resp.text

    async def test_resume_button_shown_for_stopped_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Resume" in resp.text

    async def test_stop_not_found(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.stop_session = AsyncMock(return_value=False)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/nonexistent/stop")
            assert resp.status_code == 404

    async def test_force_stop_not_found(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.force_stop_session = AsyncMock(return_value=False)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/nonexistent/force-stop")
            assert resp.status_code == 404

    async def test_force_stop_button_shown_for_stopping_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        await tracking_store.mark_session_stopping(sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Force Stop" in resp.text

    async def test_start_empty_strategy(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.post("/api/strategies/start", data={"strategy_name": ""})
            assert resp.status_code == 400

    async def test_start_strategy_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.start_strategy = AsyncMock(return_value=None)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post(
                "/api/strategies/start", data={"strategy_name": "test-strategy"}
            )
            assert resp.status_code == 200
            assert "Started" in resp.text
            assert "test-strategy" in resp.text
            mock_manager.start_strategy.assert_called_once_with("test-strategy")

    async def test_start_strategy_not_found(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.start_strategy = AsyncMock(side_effect=StrategyNotFoundError("missing", []))
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/strategies/start", data={"strategy_name": "nonexistent"})
            assert resp.status_code == 404
            assert "not found" in resp.text

    async def test_start_strategy_conflict(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.start_strategy = AsyncMock(side_effect=ValueError("Strategy already running"))
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post(
                "/api/strategies/start", data={"strategy_name": "test-strategy"}
            )
            assert resp.status_code == 409

    async def test_stop_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.stop_session = AsyncMock(return_value=True)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/stop")
            assert resp.status_code == 200
            assert "Stopping" in resp.text

    async def test_force_stop_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.force_stop_session = AsyncMock(return_value=True)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/force-stop")
            assert resp.status_code == 200
            assert "Force stopped" in resp.text

    async def test_resume_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.resume_session = AsyncMock(return_value=None)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/resume")
            assert resp.status_code == 200
            assert "Resumed" in resp.text
            mock_manager.resume_session.assert_called_once_with("some-id")

    async def test_resume_conflict(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.resume_session = AsyncMock(side_effect=ValueError("Session already running"))
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/resume")
            assert resp.status_code == 409
            assert "Session already running" in resp.text

    async def test_liquidate_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.liquidate_session = AsyncMock(
            return_value=LiquidationResult(closed=2, cancel_failed=[], close_failed=[])
        )
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/liquidate")
            assert resp.status_code == 200
            assert "Sent 2 closing orders" in resp.text
            mock_manager.liquidate_session.assert_called_once_with("some-id")

    async def test_liquidate_not_stopped(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.liquidate_session = AsyncMock(return_value=None)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/nonexistent/liquidate")
            assert resp.status_code == 404

    async def test_liquidate_cancel_failure_conflicts(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.liquidate_session = AsyncMock(
            return_value=LiquidationResult(closed=0, cancel_failed=["AAPL"], close_failed=[])
        )
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.post("/api/sessions/some-id/liquidate")
            assert resp.status_code == 409
            assert "Failed to cancel orders" in resp.text

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("POST", "/api/sessions/some-id/liquidate"),
            ("DELETE", "/api/sessions/some-id"),
        ],
    )
    async def test_liquidation_in_progress_conflicts(
        self, make_app: Callable[..., FastAPI], method: str, path: str
    ):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.liquidate_session = mock_manager.delete_session = AsyncMock(
            side_effect=LiquidationInProgressError("already in progress")
        )
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.request(method, path)
            assert resp.status_code == 409
            assert "already in progress" in resp.text

    async def test_delete_success(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.delete_session = AsyncMock(
            return_value=LiquidationResult(closed=1, cancel_failed=[], close_failed=[])
        )
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.delete("/api/sessions/some-id")
            assert resp.status_code == 200
            assert "deleted" in resp.text.lower()
            mock_manager.delete_session.assert_called_once_with("some-id")

    async def test_delete_not_found(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.delete_session = AsyncMock(return_value=None)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.delete("/api/sessions/nonexistent")
            assert resp.status_code == 404

    async def test_delete_running_session_rejected(self, make_app: Callable[..., FastAPI]):
        mock_manager = MagicMock(spec=StrategyManager)
        mock_manager.delete_session = AsyncMock(return_value=None)
        app = make_app(manager=mock_manager)
        async with _client(app) as client:
            resp = await client.delete("/api/sessions/some-id")
            assert resp.status_code == 404
            assert "not stopped" in resp.text.lower()

    async def test_delete_button_shown_for_stopped_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Delete" in resp.text

    async def test_delete_button_not_shown_for_running_session(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            assert "Delete" not in resp.text


class TestEquityCompareAPI:
    async def test_compare_multiple_sessions(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid1 = await seed_session(tracking_store)
        cid1 = await seed_cycle(tracking_store, sid1)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid1,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id=sid1,
        )
        sid2 = await seed_session(tracking_store)
        cid2 = await seed_cycle(tracking_store, sid2)
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid2,
            equity=Decimal("20000"),
            buying_power=Decimal("10000"),
            total_pnl=Decimal("200"),
            session_id=sid2,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/compare?session_ids={sid1},{sid2}")
            assert resp.status_code == 200
            data = resp.json()
            assert sid1 in data["series"]
            assert sid2 in data["series"]
            assert sid1 in data["labels"]
            assert sid2 in data["labels"]
            assert len(data["series"][sid1]) == 1
            # All compares lifetime P&L: each series as recorded.
            assert data["series"][sid1][0]["pnl"] == 100.0

    async def test_compare_empty_ids(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/api/equity/compare?session_ids=")
            assert resp.status_code == 200
            data = resp.json()
            assert data == {"series": {}, "labels": {}}

    async def test_compare_too_many_ids(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        ids = ",".join(f"s{i}" for i in range(11))
        async with _client(app) as client:
            resp = await client.get(f"/api/equity/compare?session_ids={ids}")
            assert resp.status_code == 200
            data = resp.json()
            assert data == {"series": {}, "labels": {}}


class TestAccountFallbackDedup:
    """Broker-balance fallback should query a shared Alpaca instance only once."""

    async def test_alpaca_stocks_plus_crypto_single_query(self, tracking_store: TrackingStore):
        """Session spanning STOCKS + CRYPTO on one Alpaca broker hits the API once."""
        from printer.dashboard.routes._data import format_account_data
        from printer.support.types import MarketType

        await tracking_store.create_session(
            "s1",
            "nonexistent-strategy",
            "claude_agent_sdk",
            "opus",
            market=frozenset({MarketType.STOCKS, MarketType.CRYPTO}),
        )
        session = await tracking_store.get_session("s1")
        assert session is not None

        # A single mock is placed in both stock and crypto slots — dedup should
        # collapse the two market iterations into a single ``get_account_summary``.
        mock_alpaca = AsyncMock()
        mock_alpaca.name = BrokerName.ALPACA
        mock_alpaca.get_account_summary = AsyncMock(
            return_value=(Decimal("100000"), Decimal("200000"), Decimal("50000"))
        )

        brokers = SessionBrokers(
            stocks=mock_alpaca,  # type: ignore[arg-type]
            crypto=mock_alpaca,  # type: ignore[arg-type]
        )
        clients = fake_services(tracking_store, brokers=brokers)
        # Strategy name that won't resolve — load_strategy raises FileNotFoundError
        # (suppressed), so ``allocation`` stays None and the fallback runs.
        settings = Settings(printer_password=_TEST_HASH)

        account = await format_account_data(tracking_store, session, settings, clients=clients)

        assert "100,000" in account["equity"]
        assert "200,000" in account["buying_power"]
        mock_alpaca.get_account_summary.assert_awaited_once()


class TestAccountDataRecordedBasis:
    async def test_stopped_session_keeps_its_recorded_allocation(
        self, tracking_store: TrackingStore
    ):
        """The noop YAML says 15000; the retired session last recorded 10000."""
        from printer.dashboard.routes._data import format_account_data

        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            None,
            Decimal("10000"),
            Decimal("10000"),
            Decimal("0"),
            session_id="s1",
            capital_allocation=Decimal("10000"),
        )
        await seed_position(tracking_store, "s1", "AAPL", "0", "100", "50")
        settings = Settings(printer_password=_TEST_HASH)
        clients = fake_services(tracking_store)

        async def account_equity() -> str:
            session = await tracking_store.get_session("s1")
            assert session is not None
            account = await format_account_data(tracking_store, session, settings, clients=clients)
            return str(account["equity"])

        assert "15,050" in await account_equity()  # running: the current YAML
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        assert "10,050" in await account_equity()


class TestPagination:
    """Tests for paginated tables: sessions, cycles, cycle orders, tool calls."""

    async def test_sessions_table_pagination(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """Pages turn the stopped group alone, inside its fold, and update the fold's
        count out of band; the live sessions are a group of their own."""
        live = await seed_session(tracking_store)
        for _ in range(3):
            sid = await seed_session(tracking_store)
            await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            pages = [
                (await client.get(f"/partials/sessions-table?per_page=2&page={n}")).text
                for n in (1, 2)
            ]
            active = (await client.get("/partials/sessions-active")).text
        for n, page in enumerate(pages, start=1):
            assert f"{n}/2" in page
            assert f'href="/sessions/{live}"' not in page
            assert '<span id="stopped-count" class="dim" hx-swap-oob="true">3</span>' in page
            assert 'hx-swap="outerHTML">' in page.split('class="pagination"')[1]
        assert pages[1].count('<tr data-status="stopped">') == 1
        assert f'href="/sessions/{live}"' in active

    async def test_sessions_table_page_beyond_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        await tracking_store.complete_session(sid, status=SessionStatus.STOPPED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/partials/sessions-table?per_page=50&page=999")
            assert resp.status_code == 200
            # Should clamp to last valid page
            assert "test-strategy" in resp.text

    async def test_cycles_table_pagination(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        for _ in range(3):
            cid = await seed_cycle(tracking_store, sid)
            await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/cycles?per_page=2&page=1")
            assert resp.status_code == 200
            assert "paginated-table" in resp.text
            assert "1/2" in resp.text

    async def test_cycles_table_page_2(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        for _ in range(3):
            cid = await seed_cycle(tracking_store, sid)
            await tracking_store.complete_cycle(cid, status=CycleStatus.COMPLETED)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/cycles?per_page=2&page=2")
            assert resp.status_code == 200
            assert "2/2" in resp.text

    async def test_cycle_orders_pagination(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        for _ in range(3):
            await _seed_trade(tracking_store, cid, session_id=sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/orders?per_page=2&page=1")
            assert resp.status_code == 200
            assert "paginated-table" in resp.text
            assert "1/2" in resp.text

    async def test_cycle_orders_empty(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/orders?per_page=50&page=1")
            assert resp.status_code == 200
            assert "No orders" in resp.text

    async def test_tool_calls_pagination(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        for _ in range(3):
            await _seed_tool_call(tracking_store, cid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/tool-calls?per_page=2&page=1")
            assert resp.status_code == 200
            assert "paginated-table" in resp.text
            assert "1/2" in resp.text

    async def test_tool_calls_page_beyond_range(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await _seed_tool_call(tracking_store, cid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/cycles/{cid}/tool-calls?per_page=50&page=999")
            assert resp.status_code == 200
            assert "get_account" in resp.text

    @pytest.mark.parametrize(
        "path",
        [
            "/partials/runs",
            "/partials/runs/{cid}/tool-calls",
            "/partials/ops/runs",
            "/partials/ops/findings",
            "/partials/ops/feedback",
            "/partials/activity/orders",
            "/partials/activity/fills",
            "/partials/tools/recent",
            "/partials/sessions/{sid}/cycles",
            "/partials/sessions/{sid}/settlements",
            "/partials/sessions/{sid}/dreams",
            "/partials/sessions/{sid}/dream-screens",
            "/partials/sessions/{sid}/memory",
            "/partials/cycles/{cid}/orders",
            "/partials/cycles/{cid}/tool-calls",
            "/partials/watcher-checks/{check_id}/tool-calls",
        ],
    )
    async def test_queries_read_the_clamped_page_size(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], path: str
    ):
        """A per_page outside 1-200 reads the window the pager shows: -1 would
        lift the LIMIT entirely."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        check_id = await _seed_watcher_check(
            tracking_store, await _seed_watcher(tracking_store, sid, cid)
        )
        url = path.format(sid=sid, cid=cid, check_id=check_id)
        app = make_app()
        async with _client(app) as client, captured_sql(tracking_store) as statements:
            for per_page in (-1, 500):
                resp = await client.get(url, params={"per_page": per_page})
                assert resp.status_code == 200, per_page
        limits = {int(n) for sql in statements for n in re.findall(r"\bLIMIT (-?\d+)", sql)}
        assert {1, 200} <= limits
        assert not limits & {-1, 500}

    def test_every_per_page_route_clamps_it_in_its_type(self, make_app: Callable[..., FastAPI]):
        """PageInfo trusts per_page, so each route must take it as PerPage; a plain
        int would let -1 reach SQL as an unbounded LIMIT."""
        from typing import get_type_hints

        from fastapi.routing import APIRoute, iter_route_contexts

        from printer.dashboard.routes._data import PerPage

        # Flattens included routers, which app.routes keeps nested.
        routes = [ctx.original_route for ctx in iter_route_contexts(make_app().routes)]
        paginated = {
            route.path: get_type_hints(route.endpoint, include_extras=True)["per_page"]
            for route in routes
            if isinstance(route, APIRoute)
            and any(p.name == "per_page" for p in route.dependant.query_params)
        }
        assert "/partials/runs" in paginated
        assert {path for path, hint in paginated.items() if hint != PerPage} == set()

    async def test_a_route_taking_per_page_gets_it_clamped(self):
        """The clamp lives in the parameter type, so a new paginated route
        can't read a size its pager wouldn't show."""
        from printer.dashboard.routes._data import DEFAULT_PAGE_SIZE, PerPage

        app = FastAPI()

        @app.get("/sized")
        async def sized(per_page: PerPage = DEFAULT_PAGE_SIZE) -> int:
            return per_page

        async with _client(app) as client:
            for raw, size in ((-1, 1), (500, 200), (50, 50)):
                resp = await client.get("/sized", params={"per_page": raw})
                assert (resp.status_code, resp.json()) == (200, size), raw


class TestWatcherDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        await _seed_watcher_check(tracking_store, wid, check_number=1)
        await _seed_watcher_check(tracking_store, wid, check_number=2)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watchers/{wid}")
            assert resp.status_code == 200
            assert "Watch for SPY drop" in resp.text
            assert "Checks" in resp.text

    async def test_404(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/watchers/nonexistent")
            assert resp.status_code == 404

    async def test_header_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/watchers/{wid}/header")
            assert resp.status_code == 200
            assert "Watcher" in resp.text

    async def test_renders_fast_path_when_optimizer_ran(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        from printer.agents.sleep.numeric_triggers import (
            OptimizedWatcher,
            OrderFillTrigger,
            OrderTerminalTrigger,
            PriceTrigger,
        )
        from printer.support.types import MarketType

        plan = OptimizedWatcher(
            price_triggers=[
                PriceTrigger(
                    market=MarketType.STOCKS,
                    symbol="SPY",
                    price_side="mid",
                    direction="below",
                    threshold=Decimal("580"),
                )
            ],
            order_fill_triggers=[OrderFillTrigger(symbol="AAPL")],
            order_terminal_triggers=[OrderTerminalTrigger(symbol="ADBE")],
        )
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await tracking_store.create_watcher(
            sid,
            cid,
            _FakeWatcher(),
            triggers_json=plan.model_dump_json(),
            optimizer_run_id="opt-run-123",
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watchers/{wid}")
            assert resp.status_code == 200
            assert "Fast Path" in resp.text
            assert "SPY" in resp.text
            assert "580" in resp.text
            assert "AAPL order fills" in resp.text
            assert "ADBE orders reaching a final status" in resp.text
            assert "/runs/opt-run-123" in resp.text

    async def test_hides_fast_path_when_no_optimizer_run(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watchers/{wid}")
            assert resp.status_code == 200
            assert "Fast Path" not in resp.text

    async def test_checks_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/watchers/{wid}/checks")
            assert resp.status_code == 200
            assert "SPY at $450.25" in resp.text


class TestWatcherCheckDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watcher-checks/{chk_id}")
            assert resp.status_code == 200
            assert "Check #1" in resp.text
            assert "SPY at $450.25" in resp.text

    async def test_404(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/watcher-checks/nonexistent")
            assert resp.status_code == 404

    async def test_shows_output(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        # Output now lives in cycle_events keyed by check_id
        await tracking_store.append_event(
            chk_id,
            seq=0,
            event_type="text",
            content="No significant movement detected",
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watcher-checks/{chk_id}")
            assert resp.status_code == 200
            assert "No significant movement detected" in resp.text

    async def test_tool_calls_partial(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/watcher-checks/{chk_id}/tool-calls")
            assert resp.status_code == 200

    async def test_has_tabs(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watcher-checks/{chk_id}")
            assert resp.status_code == 200
            assert "tab-check-output" in resp.text
            assert "tab-check-tool-calls" in resp.text

    async def test_shows_advisor_verdict_when_present(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        from printer.support.types import AgentRole
        from printer.tracking._helpers import _now

        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        await record_agent_run(
            tracking_store,
            run_id="advisor-row-1",
            agent_type=AgentRole.ADVISOR,
            session_id=sid,
            cycle_id=cid,
            started_at=_now(),
            ended_at=_now(),
            duration_ms=300,
            status="completed",
            result_json=(
                '{"agree":false,"reason":"headline is from yesterday","suggested_action":"wait"}'
            ),
            parent_run_id=chk_id,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watcher-checks/{chk_id}")
            assert resp.status_code == 200
            assert "Advisor verdict" in resp.text
            assert "Overrode" in resp.text
            assert "headline is from yesterday" in resp.text
            assert "/runs/advisor-row-1" in resp.text

    async def test_omits_advisor_card_when_no_child_run(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/watcher-checks/{chk_id}")
            assert resp.status_code == 200
            assert "Advisor verdict" not in resp.text


class TestStoreWatcherMethods:
    async def test_get_watcher(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        watcher = await tracking_store.get_watcher(wid)
        assert watcher is not None
        assert watcher["prompt"] == "Watch for SPY drop > 1%"
        assert watcher["symbols"] == ["SPY", "QQQ"]
        assert watcher["status"] == "active"

    async def test_get_watcher_missing(self, tracking_store: TrackingStore):
        assert await tracking_store.get_watcher("nonexistent") is None

    async def test_get_watcher_check(self, tracking_store: TrackingStore):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        wid = await _seed_watcher(tracking_store, sid, cid)
        chk_id = await _seed_watcher_check(tracking_store, wid, check_number=3, triggered=True)
        check = await tracking_store.get_watcher_check(chk_id)
        assert check is not None
        assert check["check_number"] == 3
        assert check["triggered"] is True
        assert "SPY at $450.25" in check["summary"]

    async def test_get_watcher_check_missing(self, tracking_store: TrackingStore):
        assert await tracking_store.get_watcher_check("nonexistent") is None


class TestDreamDetailPage:
    @pytest.mark.parametrize(
        "budget",
        [
            BudgetMetrics(
                calls=52,
                chars=775_632,
                call_limit=None,
                char_limit=1_000_000,
                delegate_call_limit=None,
                delegate_char_limit=750_000,
                refusals=2,
                exhausted=True,
            ),
            None,
        ],
        ids=["capacity-hit", "unbudgeted"],
    )
    async def test_budget_badge_renders_only_when_ceiling_hit(
        self,
        tracking_store: TrackingStore,
        make_app: Callable[..., FastAPI],
        budget: BudgetMetrics | None,
    ):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        dream_id = await seed_dream(tracking_store, sid, cid, reason="post_cycle")
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status="completed",
            duration_ms=1000,
            assessment="Reviewed.",
            learnings_json="[]",
            budget=budget,
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/dreams/{dream_id}")
            assert resp.status_code == 200
            if budget is not None:
                assert "Ceiling hit" in resp.text
                assert "2 refused" in resp.text
            else:
                assert "Ceiling hit" not in resp.text

    async def test_status_badge(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A running dream reads "dreaming" in the live color on its page and on the
        session's dream card; finished, it's a plain lowercase word, not bold caps."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        dream_id = await seed_dream(tracking_store, sid, cid, reason="post_cycle")
        app = make_app()
        async with _client(app) as client:
            for url in (f"/dreams/{dream_id}", f"/partials/sessions/{sid}/output"):
                html = (await client.get(url)).text
                assert status_badge_html("dreaming", "status-running") in html, url
            await complete_seeded_dream(
                tracking_store, dream_id, status="completed", duration_ms=1000
            )
            page = (await client.get(f"/dreams/{dream_id}")).text
            assert status_badge_html("completed", "") in page

    async def test_output_polls_only_while_running(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ):
        """A running dream's log polls; the finished render it swaps in drops the
        trigger, and a finished dream's page never polls its unchanging log."""
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        dream_id = await seed_dream(tracking_store, sid, cid, reason="post_cycle")
        poll = f'hx-get="/partials/dreams/{dream_id}/output"'
        app = make_app()
        async with _client(app) as client:
            running = (await client.get(f"/dreams/{dream_id}")).text
            assert poll in running
            assert 'hx-swap="morph:outerHTML"' in running

            await complete_seeded_dream(
                tracking_store, dream_id, status="completed", duration_ms=1000
            )
            partial = (await client.get(f"/partials/dreams/{dream_id}/output")).text
            assert 'id="dream-output"' in partial
            assert poll not in partial
            assert poll not in (await client.get(f"/dreams/{dream_id}")).text


class TestLightDreamDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        from printer.support.types import AgentRole

        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        async with tracking_store.agent_run(
            agent_type=AgentRole.LIGHT_DREAMER,
            session_id=sid,
            cycle_id=cid,
        ) as run:
            await tracking_store.save_running_memory_content(
                run_id=run.id, cycle_number=1, content="Running memory findings"
            )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/light-dreams/{run.id}")
            assert resp.status_code == 200

    async def test_not_found(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/light-dreams/nonexistent")
            assert resp.status_code == 404


class TestDreamScreenDetailPage:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        cid = await seed_cycle(tracking_store, sid)
        screen_id = await seed_dream_screen(
            tracking_store, sid, cid, approved=False, reason="Not enough activity"
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/dream-screens/{screen_id}")
            assert resp.status_code == 200

    async def test_not_found(self, make_app: Callable[..., FastAPI]):
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/dream-screens/nonexistent")
            assert resp.status_code == 404


class TestSessionMemoryPartial:
    async def test_renders(self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]):
        sid = await seed_session(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get(f"/partials/sessions/{sid}/memory")
            assert resp.status_code == 200


class TestBackgroundAgentsOff:
    """A switched-off dream says so on its tab rather than promising a run."""

    @staticmethod
    def _app(make_app: Callable[..., FastAPI], **switches: bool) -> FastAPI:
        return make_app(settings=switches)

    @pytest.mark.parametrize("light_dream", [True, False])
    async def test_memory_tab(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], light_dream: bool
    ) -> None:
        empty, kept = await seed_session(tracking_store), await seed_session(tracking_store)
        await seed_light_dream_entry(tracking_store, session_id=kept, content="SPY gaps fade.")
        app = self._app(make_app, light_dream_enabled=light_dream)
        async with _client(app) as client:
            none = (await client.get(f"/partials/sessions/{empty}/memory")).text
            last = (await client.get(f"/partials/sessions/{kept}/memory")).text
        assert ("Running memory appears after the first sleep cycle" in none) is light_dream
        assert ("Running memory is off" in none) is not light_dream
        assert "SPY gaps fade." in last
        assert ("Current Memory" in last) is light_dream
        assert ("Running memory is off; the agent no longer sees this" in last) is not light_dream

    @pytest.mark.parametrize("dreamer", [True, False])
    async def test_dreams_tab(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI], dreamer: bool
    ) -> None:
        sid = await seed_session(tracking_store)
        app = self._app(make_app, dreamer_enabled=dreamer)
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/dreams")).text
        assert ("Journal reviews run automatically" in html) is dreamer
        assert ("Journal reviews are off" in html) is not dreamer


class TestShortRowTime:
    def test_weekday_then_date_then_year(self):
        """A row's short time names the weekday within a week, else the date,
        with the year once it differs, so older pages never collide."""
        from printer.dashboard.routes._formatting import _fmt_when

        now = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)
        assert _fmt_when(datetime(2026, 11, 3, 21, 5, tzinfo=UTC), now) == "Tue 21:05"
        assert _fmt_when(datetime(2026, 10, 28, 21, 5, tzinfo=UTC), now) == "Oct 28 21:05"
        assert _fmt_when(datetime(2025, 10, 28, 21, 5, tzinfo=UTC), now) == "Oct 28 2025 21:05"


class TestFormatOrderRows:
    def test_thesis_invalidation_exposed_for_popover(self):
        from printer.dashboard.routes._formatting import format_order_rows
        from printer.tracking.models import OrderLog

        order = OrderLog(
            order_id="test-thesis",
            cycle_id="cycle1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("10"),
            order_type="market",
            status="filled",
            thesis="Oversold bounce",
            invalidation="Breaks 145",
        )
        rows = format_order_rows([order])
        assert rows[0]["order_id"] == "test-thesis"
        assert rows[0]["thesis"] == "Oversold bounce"
        assert rows[0]["invalidation"] == "Breaks 145"
        # No claims recorded → empty strings, macro renders no ⓘ affordance.
        order2 = order.model_copy(update={"thesis": None, "invalidation": None})
        row2 = format_order_rows([order2])[0]
        assert row2["thesis"] == ""
        assert row2["invalidation"] == ""

    def test_option_prices_read_per_share(self):
        from printer.dashboard.routes._formatting import (
            format_fill_rows,
            format_open_order_rows,
            format_order_rows,
        )
        from printer.tracking.models import FillEvent, OrderLog

        order = OrderLog(
            order_id="opt1",
            cycle_id="cycle1",
            symbol="SPY250127C00608000",
            side=OrderSide.BUY,
            qty=Decimal("2"),
            filled_qty=Decimal("2"),
            order_type="limit",
            limit_price=Decimal("150"),
            filled_avg_price=Decimal("145"),
            status="filled",
        )
        row = format_order_rows([order], include_limit=True)[0]
        assert (row["limit"], row["fill"]) == ("$1.50", "$1.45")
        open_row = format_open_order_rows([order])[0]
        assert (open_row["limit"], open_row["fill_price"]) == ("$1.50", "$1.45")
        fill = FillEvent(
            id="fe1",
            session_id="s1",
            order_id="opt1",
            symbol="SPY250127C00608000",
            side=OrderSide.BUY,
            fill_qty=Decimal("2"),
            fill_price=Decimal("145"),
            total_filled_qty=Decimal("2"),
            total_qty=Decimal("2"),
            limit_price=Decimal("150"),
        )
        fill_row = format_fill_rows([fill])[0]
        assert (fill_row["fill_price"], fill_row["limit"]) == ("$1.45", "$1.50")

    def test_partial_fill_shows_fraction(self):
        from printer.dashboard.routes._formatting import format_order_rows
        from printer.tracking.models import OrderLog

        order = OrderLog(
            order_id="test1",
            cycle_id="cycle1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("100"),
            filled_qty=Decimal("50"),
            order_type="limit",
            status="canceled",
        )
        rows = format_order_rows([order])
        assert rows[0]["qty"] == "50/100"

    def test_full_fill_shows_qty_only(self):
        from printer.dashboard.routes._formatting import format_order_rows
        from printer.tracking.models import OrderLog

        order = OrderLog(
            order_id="test2",
            cycle_id="cycle1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("100"),
            filled_qty=Decimal("100"),
            order_type="market",
            status="filled",
        )
        rows = format_order_rows([order])
        assert rows[0]["qty"] == "100"

    def test_unfilled_shows_zero_fraction(self):
        from printer.dashboard.routes._formatting import format_order_rows
        from printer.tracking.models import OrderLog

        order = OrderLog(
            order_id="test3",
            cycle_id="cycle1",
            symbol="AAPL",
            side=OrderSide.BUY,
            qty=Decimal("100"),
            order_type="limit",
            status="new",
        )
        rows = format_order_rows([order])
        assert rows[0]["qty"] == "0/100"


# ── Ops finding outcomes ─────────────────────────────────────────────────────


async def _seed_two_findings(store: TrackingStore) -> None:
    await seed_ops_finding(store, "open0001", category="tool_usage", finding="Still needs a look")
    await seed_ops_finding(store, "done0001", category="configuration", finding="Already judged")
    await store.set_ops_finding_outcome(
        "done0001", OperatorOutcome.DISMISSED, note="expected: breakers opt-in"
    )


_ACCOUNTS_NOW = datetime(2026, 11, 2, 23, 51, tzinfo=UTC)
# custom_openai never set up: no OpenAI row.
_UNSET_OPENAI = FakeOpenAIAuth().status()


class TestCredentialAccounts:
    def test_the_openai_sign_in_shows_with_its_usage_link(self) -> None:
        from printer.dashboard.routes._ops import build_account_rows
        from printer.harnesses.custom.openai_auth import AuthStatus

        signed_in = AuthStatus(
            "ChatGPT plan",
            "capped",
            "Usage limit reached; next try in 5 min",
            "https://chatgpt.com/settings/usage",
        )
        (row,) = build_account_rows({}, _ACCOUNTS_NOW, claude_api_key=False, openai=signed_in)
        (account,) = row["accounts"]
        assert (row["title"], account["label"], account["state_label"]) == (
            "OpenAI account",
            "ChatGPT plan",
            "Capped",
        )
        assert account["manage_url"] == "https://chatgpt.com/settings/usage"
        unset = build_account_rows({}, _ACCOUNTS_NOW, claude_api_key=False, openai=_UNSET_OPENAI)
        assert unset == []

    @pytest.mark.parametrize(
        ("settings", "confined", "label"),
        [
            ({}, True, "Idle: no model sign-in"),
            (_SIGNED_IN, True, "Idle: no active sessions"),
            ({}, False, "Idle: no model sign-in"),
            (_SIGNED_IN | _OFF, True, "Scheduled reviews off — run on demand"),
            (_OFF, False, "Scheduled reviews off — run on demand"),
        ],
        ids=[
            "no-sign-in",
            "a-key",
            "only-the-machines-own-login",
            "off-with-a-key",
            "off-with-only-the-machines-own-login",
        ],
    )
    async def test_ops_page_labels_the_next_review_by_what_may_run_it(
        self,
        make_app: Callable[..., FastAPI],
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, object],
        confined: bool,
        label: str,
    ) -> None:
        """A scheduled review never runs on the machine's own Claude Code login; one
        started by hand may."""
        logged_in = AsyncMock(return_value=True)
        monkeypatch.setattr("printer.harnesses.claude_agent_sdk.ClaudeCodeLogin._ask", logged_in)
        async with _client(make_app(settings=settings, confined=confined)) as client:
            page = (await client.get("/ops")).text
        assert f'<span class="dim">{label}</span>' in page

    async def test_ops_page_without_accounts_has_no_panel(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        async with _client(make_app()) as client:
            resp = await client.get("/ops")
        assert resp.status_code == 200
        assert 'id="accounts"' not in resp.text

    async def test_api_key_shows_as_the_claude_account(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With the key set no subscription token is used: every surface that lists
        accounts names the key, billed, instead."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-fake")
        async with _client(make_app()) as client:
            page = (await client.get("/ops")).text
            partial = (await client.get("/partials/ops/accounts")).text
            api = (await client.get("/api/ctl/credentials")).json()
        for html in (page, partial):
            assert "<h3>Claude account</h3>" in html
            assert html.count('class="account-row"') == 1
            assert "API key (billed)" in html
            assert 'status-dot positive">Available' in html
            assert "sk-ant-api03-fake" not in html
        (claude,) = api["providers"]
        assert claude["provider"] == "Claude"
        (account,) = claude["accounts"]
        assert (account["label"], account["state"]) == ("API key (billed)", "available")
        assert "sk-ant-api03-fake" not in str(api)

    @pytest.mark.parametrize(
        ("state", "label", "detail"),
        [
            ("available", "Available", "used 3m ago"),
            ("capped", "Capped", "next try 00:03Z (in 12m) · 5 caps in a row"),
            ("refused", "Refused", "since Oct 14 23:51Z (2w 5d) · tried 23:21Z"),
        ],
    )
    def test_the_sign_in_row_says_where_it_stands(
        self, state: CredentialState, label: str, detail: str
    ) -> None:
        from printer.dashboard.routes._ops import build_account_rows

        credentials = claude_sign_in(state, _ACCOUNTS_NOW)
        (row,) = build_account_rows(
            {AgentHarnessType.CLAUDE_AGENT_SDK: credentials},
            _ACCOUNTS_NOW,
            claude_api_key=False,
            openai=_UNSET_OPENAI,
        )
        assert row["provider"] == "Claude"
        (account,) = row["accounts"]
        assert (account["state"], account["state_label"], account["detail"]) == (
            state,
            label,
            detail,
        )
        if state == "refused":
            assert account["refusal_error"].startswith("Your organization")
        else:
            assert account["refusal_error"] is None

    def test_a_restored_refusal_says_since_when(self) -> None:
        """Right after a deploy a restored refusal has no try yet, and none is scheduled."""
        from printer.dashboard.routes._ops import build_account_rows

        restored = Credential(
            token="sk-ant-a", label="a", refused_since=_ACCOUNTS_NOW - timedelta(hours=3)
        )
        (row,) = build_account_rows(
            {AgentHarnessType.CLAUDE_AGENT_SDK: Credentials(restored)},
            _ACCOUNTS_NOW,
            claude_api_key=False,
            openai=_UNSET_OPENAI,
        )
        assert [a["detail"] for a in row["accounts"]] == ["since Nov 02 20:51Z (3h 0m)"]

    async def test_the_panel_shows_a_refused_sign_in_whole(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        credentials = claude_sign_in("refused", datetime.now(UTC))
        async with _client(app_over_credentials(make_app, credentials)) as client:
            page = (await client.get("/ops")).text
            partial = (await client.get("/partials/ops/accounts")).text
        assert page.index('id="accounts"') < page.index("<h3>Findings</h3>")
        assert "<html" not in partial
        for html in (page, partial):
            assert 'id="accounts"' in html
            assert 'hx-get="/partials/ops/accounts"' in html
            assert "<h3>Claude account</h3>" in html
            assert html.count('class="account-row"') == 1
            assert 'status-dot negative">Refused' in html
            # The whole provider text, not only in a hover title.
            refusal = ("Your organization has disabled Claude subscription access " * 5).strip()
            assert refusal in html
            assert "sk-ant-" not in html

    async def test_credentials_api_shape(self, make_app: Callable[..., FastAPI]) -> None:
        credentials = claude_sign_in("refused", _ACCOUNTS_NOW)
        async with _client(app_over_credentials(make_app, credentials)) as client:
            resp = await client.get("/api/ctl/credentials")
        assert resp.status_code == 200
        assert "sk-ant-" not in resp.text
        (claude,) = resp.json()["providers"]
        assert claude["provider"] == "Claude"
        (refused,) = claude["accounts"]
        assert (refused["label"], refused["state"]) == ("a", "refused")
        assert refused["refused_since"] == (_ACCOUNTS_NOW - timedelta(days=19)).isoformat()
        assert set(refused) >= {
            "fingerprint",
            "detail",
            "available_at",
            "consecutive_caps",
            "refusal_error",
            "last_check_at",
            "last_used",
        }


# A reset well past any run of these tests: Dec 24 14:00 UTC.
_WEEKLY_REFUSAL = {"status": "rejected", "rateLimitType": "seven_day", "resetsAt": 2113740000}
_WEEKLY_PHRASE = "weekly limit reached · resets Dec 24 14:00Z (provider)"


class TestProviderLimitOnEverySurface:
    """A run the provider refuses at a usage limit, through the harness's real path:
    every surface that shows the account names the limit and the provider's reset."""

    async def test_a_weekly_cap_reads_as_one_until_a_success(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Beside the short cooldown's next try, and still once that lapses and the
        account is due a try: it never reads as available meanwhile."""
        cred = Credential(token="sk-ant-a", label="a")
        credentials = Credentials(cred, provider="Claude")
        harness = ClaudeAgentSdkHarness(credentials=credentials)
        app = app_over_credentials(make_app, credentials)

        assert (await run_capped(harness, "s1", _WEEKLY_REFUSAL)).is_rate_limited
        cooling = await account_surfaces(app, monkeypatch)
        ((label, state, detail),) = cooling.panel
        assert (label, state) == ("a", "Capped")
        phrase = re.escape(_WEEKLY_PHRASE)
        assert re.fullmatch(
            rf"{phrase} · next try \d\d:\d\dZ \(in \d+s\) · 1 cap in a row",
            detail,
        )
        (line,) = cooling.needs_you
        assert re.fullmatch(rf"Claude account capped · {phrase} · next try in \d+s", line)
        assert cooling.summary == "Claude capped"
        # Rendered a moment apart, so the countdowns may differ by a second.
        countdown = re.compile(r"\(in \d+s\)")
        assert countdown.sub("", detail) in countdown.sub("", cooling.ctl)

        cred.cooldown_until = datetime.now(UTC) - timedelta(seconds=1)  # 60 s later
        lapsed = await account_surfaces(app, monkeypatch)
        due = f"{_WEEKLY_PHRASE} · next try due · 1 cap in a row"
        assert lapsed.panel == [("a", "Capped", due)]
        assert lapsed.needs_you == [f"Claude account capped · {_WEEKLY_PHRASE} · next try due"]
        assert lapsed.summary == "Claude capped"
        assert re.search(rf"a\s+│\s+Capped\s+│\s+{re.escape(due)}", lapsed.ctl)

        assert (await run_served(harness, "s1")).exited_clean
        served = await account_surfaces(app, monkeypatch)
        assert [(row[0], row[1]) for row in served.panel] == [("a", "Available")]
        assert "limit" not in served.panel[0][2]
        assert (served.needs_you, served.summary) == ([], "Claude available")
        assert "limit" not in served.ctl

    async def test_a_cap_the_provider_named_no_limit_for_reads_as_before(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cred = Credential(token="sk-ant-a", label="a")
        credentials = Credentials(cred, provider="Claude")
        harness = ClaudeAgentSdkHarness(credentials=credentials)
        app = app_over_credentials(make_app, credentials)

        assert (await run_capped(harness, "s1")).is_rate_limited
        cooling = await account_surfaces(app, monkeypatch)
        ((_, state, detail),) = cooling.panel
        assert state == "Capped"
        assert re.fullmatch(r"next try \d\d:\d\dZ \(in \d+s\) · 1 cap in a row", detail)
        (line,) = cooling.needs_you
        assert re.fullmatch(r"Claude account capped · next try in \d+s", line)

        cred.cooldown_until = datetime.now(UTC) - timedelta(seconds=1)
        lapsed = await account_surfaces(app, monkeypatch)
        ((_, state, detail),) = lapsed.panel
        assert (state, lapsed.needs_you, lapsed.summary) == ("Available", [], "Claude available")
        assert re.fullmatch(r"used \d+s ago · 1 cap in a row", detail)

    @pytest.mark.parametrize(
        ("kind", "named"),
        [
            ("five_hour", "5-hour"),
            ("seven_day", "weekly"),
            ("seven_day_opus", "weekly Opus"),
            ("seven_day_sonnet", "weekly Sonnet"),
            ("overage", "overage"),
            (None, "usage"),
        ],
    )
    def test_limit_names(self, kind: str | None, named: str) -> None:
        from printer.dashboard.routes._ops import usage_limit_text
        from printer.support.credentials import UsageLimit

        assert usage_limit_text(UsageLimit(kind, None)) == f"{named} limit reached (provider)"


class TestOpsSystemPage:
    async def test_peer_sections_and_monitor_line_under_findings(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """The page reads as the operator's system page, not as the daily review's
        output: the monitor's schedule and Run Now describe the findings only."""
        credentials = claude_sign_in("available", datetime.now(UTC))
        async with _client(app_over_credentials(make_app, credentials)) as client:
            html = (await client.get("/ops")).text
        assert "<h1>Ops</h1>" in html
        assert "Ops Monitor" not in html
        order = ['id="accounts"', 'id="findings"', 'id="feedback"', 'id="monitor-runs"']
        positions = [html.index(marker) for marker in order]
        assert positions == sorted(positions)
        findings = html[positions[1] : positions[2]]
        assert "From the ops monitor, every 1d 0h" in findings
        assert 'hx-post="/api/ops/trigger-run"' in findings

    async def test_disabled_monitor_shows_no_schedule(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """A monitor switched off runs only on demand: no interval, no countdown,
        and Run Now stays."""
        app = make_app(settings={"ops_monitor_enabled": False, **_SIGNED_IN})
        async with _client(app) as client:
            html = (await client.get("/ops")).text
            runs = (await client.get("/partials/ops/runs")).text
        findings = html[html.index('id="findings"') : html.index('id="feedback"')]
        assert "every" not in findings and "Next run" not in findings
        assert "Scheduled reviews off — run on demand" in findings
        assert 'hx-post="/api/ops/trigger-run"' in findings
        for page in (html, runs):
            assert "Scheduled reviews are off; Run Now starts one" in page
            assert "first review will run" not in page

    async def test_agent_feedback_lists_the_open_queue(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        """Open = issues, missing capabilities and suggestions with no outcome, however
        old; observations and triaged items show under All."""
        first = await seed_session(tracking_store)
        second = await seed_session(tracking_store)
        await seed_feedback(tracking_store, first, "issue", ago=timedelta(days=40))
        await seed_feedback(tracking_store, second, "suggestion", ago=timedelta(hours=2))
        await seed_feedback(
            tracking_store, second, "observation", ago=timedelta(hours=1), message="fyi only"
        )
        done = await seed_feedback(tracking_store, first, "missing_capability", message="wish")
        await tracking_store.set_feedback_outcome(
            done, OperatorOutcome.DISMISSED, note="expected: exists as get_orders"
        )
        app = make_app()
        async with _client(app) as client:
            for url in ("/ops", "/partials/ops/feedback"):
                html = (await client.get(url)).text
                assert 'hx-get="/partials/ops/feedback?per_page=20&amp;show=open&amp;page=1"' in (
                    html
                ), url
                assert "2 open" in html, url
                for sid in (first, second):
                    assert f'href="/sessions/{sid}#tab-feedback">test-strategy</a>' in html, url
                assert '<span class="negative">issue</span>' in html, url
                assert '<span class="positive">suggestion</span>' in html, url
                # The queue shows messages whole.
                assert '<td class="wrap rc-body">it broke</td>' in html, url
                assert "fyi only" not in html, url
                assert "wish" not in html, url
                assert "off-queue" not in html, url
            everything = (await client.get("/partials/ops/feedback?show=all")).text
            # /ops?show= filters the findings; feedback still opens on its queue.
            findings_all = (await client.get("/ops?show=all")).text
            empty = (await client.get(f"/partials/sessions/{first}/feedback")).text
        assert 'title="fyi only">fyi only</div>' in everything
        assert status_badge_html("dismissed", "dim") in everything
        assert "expected: exists as get_orders" in everything
        assert everything.count('<tr class="off-queue">') == 2
        assert everything.count('<tr class="rc-cont off-queue">') == 2
        assert "fyi only" not in findings_all
        # The session tab shares the rows, without the session column.
        assert "<th>Strategy</th>" not in empty
        assert '<td class="wrap rc-body">it broke</td>' in empty

    async def test_empty_queue_and_all_view(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        app = make_app()
        async with _client(app) as client:
            html = (await client.get("/ops")).text
            everything = (await client.get("/partials/ops/feedback?show=all")).text
        assert "No open agent feedback" in html
        assert "No agent feedback yet" in everything

    async def test_finished_run_log_is_not_polled(
        self, tracking_store: TrackingStore, make_app: Callable[..., FastAPI]
    ) -> None:
        await seed_ops_run(tracking_store, "done1", datetime(2026, 1, 1, tzinfo=UTC))
        await complete_seeded_ops_run(
            tracking_store, "done1", status="completed", assessment="ok", duration_ms=1, prompt=""
        )
        await seed_ops_run(tracking_store, "live1", datetime(2026, 1, 2, tzinfo=UTC))
        app = make_app()
        async with _client(app) as client:
            done = (await client.get("/ops/done1")).text
            live = (await client.get("/ops/live1")).text
        assert 'hx-get="/partials/ops/done1/output"' not in done
        assert "No output captured." in done
        assert "/sse/runs/live1/output" in live


class TestOpsFindingOutcomePage:
    async def test_open_view_default_and_all_toggle(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await _seed_two_findings(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/ops")
            assert resp.status_code == 200
            assert 'id="f-open0001"' in resp.text
            assert 'href="/ops/findings/open0001"' in resp.text
            assert "<summary>Still needs a look</summary>" in resp.text
            assert 'class="chart-range" role="group"' in resp.text
            assert 'role="link"' not in resp.text
            assert 'name="note"' in resp.text
            assert "hx-preserve" in resp.text
            assert 'value="resolved"' in resp.text and 'value="dismissed"' in resp.text
            assert "1 open" in resp.text
            assert "done0001" not in resp.text
            # Findings lead the page; the runs table follows.
            assert resp.text.index('id="findings"') < resp.text.index('id="monitor-runs"')

            resp = await client.get("/ops?show=all")
            assert 'id="f-done0001"' in resp.text
            assert "ops-finding-card triaged" in resp.text
            assert status_badge_html("dismissed", "dim") in resp.text
            assert "expected: breakers opt-in" in resp.text
            assert 'value="open"' in resp.text  # Reopen

    async def test_htmx_outcome_post_and_refresh(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await _seed_two_findings(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.post(
                "/api/ops/findings/open0001/outcome",
                data={"outcome": "resolved", "note": "fixed: x"},
            )
            assert resp.status_code == 200
            assert "Marked resolved" in resp.text
            assert "htmx.trigger(document.body,'refresh')" in resp.text

            resp = await client.get("/partials/ops/findings?show=all")
            assert status_badge_html("resolved", "positive") in resp.text
            assert "fixed: x" in resp.text
            assert "0 open" in resp.text

            resp = await client.post("/api/ops/findings/nope/outcome", data={"outcome": "open"})
            assert resp.status_code == 404
            resp = await client.post("/api/ops/findings/open0001/outcome", data={"outcome": "?"})
            assert resp.status_code == 400

    async def test_htmx_overlong_note_is_rejected_with_toast(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await _seed_two_findings(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.post(
                "/api/ops/findings/open0001/outcome",
                data={"outcome": "resolved", "note": "x" * 501},
            )
        assert resp.status_code == 400
        assert (
            '<div class="toast negative">note is 501 characters; the limit is 500</div>'
            in resp.text
        )
        assert "refresh" not in resp.text
        finding = await tracking_store.get_ops_finding("open0001")
        assert finding is not None
        assert finding["outcome"] is None

    async def test_finding_page_and_partial(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await _seed_two_findings(tracking_store)
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/ops/findings/open0001")
            assert resp.status_code == 200
            assert "Still needs a look" in resp.text
            assert 'href="/ops/run1"' in resp.text
            assert 'name="note"' in resp.text
            assert "<summary>" not in resp.text  # full text, not collapsed

            resp = await client.get("/ops/findings/done0001")
            assert status_badge_html("dismissed", "dim") in resp.text
            assert "expected: breakers opt-in" in resp.text

            resp = await client.get("/partials/ops/findings/open0001")
            assert resp.status_code == 200
            assert "Still needs a look" in resp.text and "<html" not in resp.text

            assert (await client.get("/ops/findings/nope")).status_code == 404

    async def test_open_list_orders_critical_first(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "warnnew1", finding="Newer warning")
        await seed_ops_finding(
            tracking_store, "critold1", severity="critical", finding="Older critical"
        )
        await tracking_store._conn.execute(
            "UPDATE ops_findings SET created_at = '2026-01-01T00:00:00+00:00' WHERE id = 'critold1'"
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/ops")
            assert resp.text.index('id="f-critold1"') < resp.text.index('id="f-warnnew1"')

    async def test_run_detail_cards_carry_the_control(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await _seed_two_findings(tracking_store)
        await complete_seeded_ops_run(
            tracking_store, "run1", status="completed", assessment="ok", duration_ms=1, prompt="p"
        )
        app = make_app()
        async with _client(app) as client:
            resp = await client.get("/ops/run1")
            assert resp.status_code == 200
            assert 'id="f-open0001"' in resp.text and 'name="note"' in resp.text
            assert 'id="f-done0001"' in resp.text
            assert status_badge_html("dismissed", "dim") in resp.text


class TestFeedbackOutcomePage:
    async def test_session_tab_rows_carry_the_controls(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        app = make_app()
        async with _client(app) as client:
            html = (await client.get(f"/partials/sessions/{sid}/feedback")).text
        controls = html[html.index('<tr class="rc-cont">') :]
        assert f'hx-post="/api/feedback/{fid}/outcome"' in controls
        assert f'id="fb-note-{fid}"' in controls and "hx-preserve" in controls
        assert 'value="resolved"' in controls and 'value="dismissed"' in controls

    async def test_htmx_outcome_post_and_refresh(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        app = make_app()
        async with _client(app) as client:
            resp = await client.post(
                f"/api/feedback/{fid[:6]}/outcome",
                data={"outcome": "resolved", "note": "fixed: x"},
            )
            assert resp.status_code == 200
            assert "Marked resolved" in resp.text
            assert "htmx.trigger(document.body,'refresh')" in resp.text

            queue = (await client.get("/partials/ops/feedback")).text
            assert "0 open" in queue and "No open agent feedback" in queue
            tab = (await client.get(f"/partials/sessions/{sid}/feedback")).text
            assert status_badge_html("resolved", "positive") in tab
            assert "fixed: x" in tab
            assert 'value="open"' in tab  # Reopen
            assert '<tr class="rc-cont off-queue">' in tab

            resp = await client.post(f"/api/feedback/{fid}/outcome", data={"outcome": "open"})
            assert "Reopened" in resp.text
            assert "1 open" in (await client.get("/partials/ops/feedback")).text

            resp = await client.post("/api/feedback/nope/outcome", data={"outcome": "open"})
            assert resp.status_code == 404
            assert "Feedback not found" in resp.text
            resp = await client.post(f"/api/feedback/{fid}/outcome", data={"outcome": "?"})
            assert resp.status_code == 400
