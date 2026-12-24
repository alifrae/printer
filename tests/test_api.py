"""Tests for the JSON API endpoints (/api/ctl/) and Bearer auth."""

import asyncio
import html
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.templating import Jinja2Templates
from httpx import ASGITransport, AsyncClient
from typer.testing import CliRunner

from printer.cli import app as cli_app
from printer.config import UNBOUNDED_WARNING, RiskLimits, Settings
from printer.core.external_close import CloseNotRecordedError, RecordedClose, RefusalKind
from printer.core.manager import (
    LiquidationInProgressError,
    LiquidationResult,
    StartRefusedError,
    StrategyManager,
)
from printer.core.strategy import StrategyNotFoundError
from printer.dashboard.auth import hash_password
from printer.dashboard.deps import (
    dashboard_state,
    get_manager,
    get_mcp_host,
    get_services,
    get_store,
)
from printer.dashboard.routes.api import NO_TOOL_SERVER
from printer.dashboard.web import create_app
from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
from printer.harnesses.custom.openai_auth import AuthStatus
from printer.mcp.run_context import AgentRunContext
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.support.utils import generate_id
from printer.tracking.models import SessionStatus
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    DASHBOARD_URL,
    fake_services,
    loopback_socket,
    make_strategy,
    mock_session_brokers,
    override_services,
    production_mcp,
    running_mcp_server,
    seed_cycle,
    seed_feedback,
    seed_ops_finding,
    seed_position,
    seed_recorded_close,
    seed_session,
    tool_mcp_host,
)

_TEST_PASSWORD = "test-password"
_TEST_HASH = hash_password(_TEST_PASSWORD)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def make_app(
    tracking_store: TrackingStore,
    _jinja_templates: Jinja2Templates,
) -> Callable[..., FastAPI]:
    """Factory that creates a dashboard app for API testing."""

    def _inner(
        *,
        manager: StrategyManager | MagicMock | None = None,
        with_auth: bool = True,
        settings_fields: dict[str, object] | None = None,
    ) -> FastAPI:
        mgr = manager or MagicMock(
            spec=StrategyManager,
            credentials={},
            openai_auth=FakeOpenAIAuth(),
            claude_code=ClaudeCodeLogin(),
        )
        settings = Settings(
            printer_password=_TEST_HASH if with_auth else "", **(settings_fields or {})
        )
        app = create_app(manager=mgr, settings=settings)
        dashboard_state(app).templates = _jinja_templates
        app.dependency_overrides[get_store] = lambda: tracking_store
        app.dependency_overrides[get_services] = lambda: fake_services(
            tracking_store, brokers=mock_session_brokers()
        )
        app.dependency_overrides[get_manager] = lambda: mgr
        return app

    return _inner


@asynccontextmanager
async def _bearer_client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    """HTTP client using Bearer auth."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {_TEST_PASSWORD}"},
    ) as client:
        yield client


@asynccontextmanager
async def _anon_client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    """HTTP client with no auth."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url=DASHBOARD_URL,
    ) as client:
        yield client


async def _seed_order(
    store: TrackingStore,
    session_id: str,
    cycle_id: str,
    *,
    symbol: str = "AAPL",
    qty: str = "10",
    filled_avg_price: str = "150.00",
) -> str:
    order_id = generate_id()
    await store.record_session_order(
        order_id=order_id,
        client_order_id=f"ptr-{session_id[:8]}-{order_id}",
        session_id=session_id,
        strategy_name="test-strategy",
        symbol=symbol,
        side="buy",
        qty=Decimal(qty),
        order_type="market",
        cycle_id=cycle_id,
    )
    await store.virtual_book.record_fill(order_id, Decimal(qty), Decimal(filled_avg_price))
    return order_id


# ── Ops finding outcome ──────────────────────────────────────────────────────


class TestOpsFindingOutcome:
    async def test_resolve_with_note_then_reopen(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "abcd1234")
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                "/api/ctl/ops/findings/abcd/outcome",
                json={"outcome": "resolved", "note": "  fixed: x  "},
            )
            assert resp.status_code == 200
            assert resp.json()["label"] == "Marked resolved"
            finding = resp.json()["finding"]
            assert finding["id"] == "abcd1234"
            assert finding["outcome"] == "resolved"
            assert finding["outcome_note"] == "fixed: x"
            assert finding["outcome_at"] is not None

            resp = await client.post(
                "/api/ctl/ops/findings/abcd1234/outcome", json={"outcome": "open"}
            )
            assert resp.status_code == 200
            assert resp.json()["label"] == "Reopened"
            finding = resp.json()["finding"]
            assert finding["outcome"] is None
            assert finding["outcome_note"] is None

    async def test_unknown_finding_is_404(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                "/api/ctl/ops/findings/nope/outcome", json={"outcome": "dismissed"}
            )
        assert resp.status_code == 404

    async def test_bad_outcome_is_400(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "abcd1234")
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                "/api/ctl/ops/findings/abcd1234/outcome", json={"outcome": "maybe"}
            )
        assert resp.status_code == 400
        assert "outcome must be one of: open, resolved, dismissed" in resp.json()["detail"]

    async def test_overlong_note_is_400_and_leaves_finding_open(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "abcd1234")
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                "/api/ctl/ops/findings/abcd1234/outcome",
                json={"outcome": "dismissed", "note": "x" * 501},
            )
            assert resp.status_code == 400
            assert resp.json()["detail"] == "note is 501 characters; the limit is 500"
            resp = await client.get("/api/ctl/ops/findings/abcd1234")
        finding = resp.json()["finding"]
        assert finding["outcome"] is None
        assert finding["outcome_note"] is None

    async def test_note_at_limit_is_kept_whole(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "abcd1234")
        note = "y" * 499 + "z"
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                "/api/ctl/ops/findings/abcd1234/outcome",
                json={"outcome": "resolved", "note": note},
            )
        assert resp.status_code == 200
        assert resp.json()["finding"]["outcome_note"] == note

    async def test_list_open_only(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        await seed_ops_finding(tracking_store, "open0001")
        await seed_ops_finding(tracking_store, "done0001")
        app = make_app()
        async with _bearer_client(app) as client:
            await client.post(
                "/api/ctl/ops/findings/done0001/outcome", json={"outcome": "dismissed"}
            )
            resp = await client.get("/api/ctl/ops/findings?open_only=true")
            assert [f["id"] for f in resp.json()["findings"]] == ["open0001"]
            resp = await client.get("/api/ctl/ops/findings")
            assert len(resp.json()["findings"]) == 2


# ── Agent feedback outcome ───────────────────────────────────────────────────


class TestFeedbackOutcome:
    async def test_resolve_with_note_then_reopen(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post(
                f"/api/ctl/feedback/{fid[:6]}/outcome",
                json={"outcome": "resolved", "note": "  fixed: x  "},
            )
            assert resp.status_code == 200
            assert resp.json()["label"] == "Marked resolved"
            item = resp.json()["feedback"]
            assert item["id"] == fid
            assert item["outcome"] == "resolved"
            assert item["outcome_note"] == "fixed: x"
            assert item["outcome_at"] is not None

            resp = await client.post(f"/api/ctl/feedback/{fid}/outcome", json={"outcome": "open"})
            assert resp.json()["label"] == "Reopened"
            item = resp.json()["feedback"]
            assert (item["outcome"], item["outcome_note"], item["outcome_at"]) == (None,) * 3

    async def test_unknown_is_404_and_bad_outcome_400(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.post("/api/ctl/feedback/nope/outcome", json={"outcome": "open"})
            assert resp.status_code == 404
            resp = await client.post(f"/api/ctl/feedback/{fid}/outcome", json={"outcome": "maybe"})
            assert resp.status_code == 400

    async def test_list_open_only_is_the_queue(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        issue = await seed_feedback(tracking_store, sid, "issue")
        await seed_feedback(tracking_store, sid, "observation")
        done = await seed_feedback(tracking_store, sid, "suggestion")
        app = make_app()
        async with _bearer_client(app) as client:
            await client.post(f"/api/ctl/feedback/{done}/outcome", json={"outcome": "dismissed"})
            resp = await client.get("/api/ctl/feedback?open_only=true")
            assert [f["id"] for f in resp.json()["feedback"]] == [issue]
            resp = await client.get("/api/ctl/feedback")
            assert len(resp.json()["feedback"]) == 3


# ── Bearer auth tests ────────────────────────────────────────────────────────


class TestBearerAuth:
    async def test_bearer_grants_access(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app()
        async with _bearer_client(app) as client:
            resp = await client.get("/api/ctl/sessions")
            assert resp.status_code == 200

    async def test_wrong_bearer_returns_401(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app()
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer wrong-password"},
        ) as client:
            resp = await client.get("/api/ctl/sessions")
            assert resp.status_code == 401
            assert resp.json()["error"] == "Invalid bearer token"

    async def test_no_auth_returns_401(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app()
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/sessions", follow_redirects=False)
            assert resp.status_code == 401

    async def test_bearer_bypasses_csrf(self, make_app: Callable[..., FastAPI]) -> None:
        """POST via Bearer auth should work without HX-Request header."""
        mgr = MagicMock(spec=StrategyManager)
        mgr.stop_session = AsyncMock(return_value=True)
        app = make_app(manager=mgr)
        async with _bearer_client(app) as client:
            resp = await client.post("/api/ctl/sessions/fake-id/stop")
            assert resp.status_code == 200


# ── Session list endpoint ────────────────────────────────────────────────────


class TestListSessions:
    async def test_empty_sessions(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/sessions")
            assert resp.status_code == 200
            data = resp.json()
            assert data["sessions"] == []

    async def test_sessions_with_data(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        session_id = await seed_session(tracking_store)
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/sessions")
            assert resp.status_code == 200
            sessions = resp.json()["sessions"]
            assert len(sessions) >= 1
            found = next(s for s in sessions if s["session_id"] == session_id)
            assert found["strategy"] == "test-strategy"
            assert found["status"] == "running"
            assert found["cycle_count"] == 0


# ── Session detail endpoint ──────────────────────────────────────────────────


class TestGetSession:
    async def test_session_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/sessions/nonexistent")
            assert resp.status_code == 404

    async def test_session_detail(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        session_id = await seed_session(tracking_store)
        cycle_id = await seed_cycle(tracking_store, session_id)
        await _seed_order(tracking_store, session_id, cycle_id)

        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get(f"/api/ctl/sessions/{session_id}")
            assert resp.status_code == 200
            data = resp.json()
            assert data["session"]["session_id"] == session_id
            assert data["session"]["strategy"] == "test-strategy"
            assert len(data["recent_cycles"]) >= 1
            assert len(data["recent_orders"]) >= 1
            assert "realized" in data["pnl"]
            assert "unrealized" in data["pnl"]
            assert "total" in data["pnl"]

    async def test_settlements_carry_who_recorded_them(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        session_id = await seed_session(tracking_store)
        await seed_recorded_close(
            tracking_store, session_id, "EXMPL", "10", "100", "110", note="sold on the app"
        )
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            data = (await client.get(f"/api/ctl/sessions/{session_id}")).json()
        [row] = data["settlements"]
        assert {
            k: row[k] for k in ("symbol", "qty", "price", "pnl", "result", "source", "note")
        } == {
            "symbol": "EXMPL",
            "qty": "10",
            "price": "110",
            "pnl": "100",
            "result": None,
            "source": "operator",
            "note": "sold on the app",
        }

    async def test_session_says_when_and_why_it_is_failing(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        session_id = await seed_session(tracking_store)
        since = datetime(2026, 12, 18, 15, 59, 23, tzinfo=UTC)
        await tracking_store.set_streak_starts(
            session_id, rate_limited_since=None, failing_since=since, failing_reason="example"
        )
        async with _anon_client(make_app(with_auth=False)) as client:
            session = (await client.get(f"/api/ctl/sessions/{session_id}")).json()["session"]
        assert (session["failing_since"], session["failing_reason"]) == (
            since.isoformat(),
            "example",
        )

    async def test_session_on_an_unknown_harness(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        """A session and cycle recorded on a harness this version doesn't have still list
        and open."""
        session_id = await seed_session(tracking_store, harness="old_harness")
        await seed_cycle(tracking_store, session_id, harness="old_harness")

        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            listed = await client.get("/api/ctl/sessions")
            detail = await client.get(f"/api/ctl/sessions/{session_id}")
        assert listed.status_code == 200
        assert [s["session_id"] for s in listed.json()["sessions"]] == [session_id]
        assert detail.status_code == 200
        assert len(detail.json()["recent_cycles"]) == 1

    async def test_unpriced_position_leaves_unrealized_unknown(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        """Without a quote, the book's unrealized P&L is unknown, not $0."""
        session_id = await seed_session(tracking_store)
        await seed_position(tracking_store, session_id, "AAPL", "10", "150", "40")

        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            data = (await client.get(f"/api/ctl/sessions/{session_id}")).json()

        assert data["positions"][0]["current_price"] is None
        assert data["pnl"] == {
            "realized": "40",
            "realized_on_open": "40",
            "unrealized": None,
            "total": None,
        }

    async def test_pnl_rounds_as_the_dashboard_shows_it(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        """One definition everywhere a person compares: each row's realized to the cent,
        each position's unrealized to the cent, then added. Two closed rows of 0.004 and
        two shares bought at 100, quoted at 100.004, read 0 throughout (raw: 0.008,
        0.008, 0.016; realized rounded once per session, 0.01)."""
        from tests.helpers import make_snapshot

        session_id = await seed_session(tracking_store)
        for symbol in ("NVDA", "ORCL"):
            await seed_position(tracking_store, session_id, symbol, "0", "100", "0.004")
        for symbol in ("AAPL", "MSFT"):
            await seed_position(tracking_store, session_id, symbol, "1", "100", "0")
        quotes = AsyncMock()
        quotes.get_snapshots = AsyncMock(
            return_value=[make_snapshot(s, price=Decimal("100.004")) for s in ("AAPL", "MSFT")]
        )
        app = make_app(with_auth=False)
        override_services(app, market_data={MarketType.STOCKS: quotes})
        async with _anon_client(app) as client:
            data = (await client.get(f"/api/ctl/sessions/{session_id}")).json()

        assert data["pnl"] == {
            "realized": "0",
            "realized_on_open": "0",
            "unrealized": "0",
            "total": "0",
        }

    async def test_option_fill_price_reads_per_share(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
    ) -> None:
        session_id = await seed_session(tracking_store)
        cycle_id = await seed_cycle(tracking_store, session_id)
        await _seed_order(
            tracking_store,
            session_id,
            cycle_id,
            symbol="SPY250127C00608000",
            qty="2",
            filled_avg_price="1.45",  # the broker's per-share fill; booked per contract
        )

        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            data = (await client.get(f"/api/ctl/sessions/{session_id}")).json()
        assert data["recent_orders"][0]["filled_avg_price"] == "1.45"


# ── Strategy list endpoint ───────────────────────────────────────────────────


class TestListStrategies:
    async def test_list_strategies(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/strategies")
            assert resp.status_code == 200
            data = resp.json()
            assert "strategies" in data
            # Should have at least the noop strategy if it exists
            assert isinstance(data["strategies"], list)


class TestGetStrategy:
    async def test_get_strategy(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/strategies/noop")
            assert resp.status_code == 200
            data = resp.json()
            assert data["name"] == "noop"
            assert "name:" in data["content"]
            assert "strategy:" in data["content"]

    async def test_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/strategies/nonexistent-xyz")
            assert resp.status_code == 404

    async def test_path_traversal_blocked(self, make_app: Callable[..., FastAPI]) -> None:
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/strategies/..%2F..%2Fetc%2Fpasswd")
            assert resp.status_code in (400, 404)


# ── Control endpoints ────────────────────────────────────────────────────────


class TestStartStrategy:
    async def test_start_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.start_strategy = AsyncMock(return_value="abc123")
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/strategies/noop/start")
            assert resp.status_code == 200
            data = resp.json()
            assert data["session_id"] == "abc123"
            assert data["strategy"] == "noop"
            assert data["warning"] is None

    async def test_start_warns_when_only_the_account_bounds_the_strategy(
        self, make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bare = make_strategy(name="bare")
        monkeypatch.setattr("printer.dashboard.routes.api.load_strategy", lambda *a, **k: bare)
        mgr = MagicMock(spec=StrategyManager)
        mgr.start_strategy = AsyncMock(return_value="abc123")
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/strategies/bare/start")
        assert resp.status_code == 200
        assert resp.json()["warning"] == UNBOUNDED_WARNING

    async def test_start_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.start_strategy = AsyncMock(side_effect=StrategyNotFoundError("bad", []))
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/strategies/bad/start")
            assert resp.status_code == 404

    async def test_start_already_running(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.start_strategy = AsyncMock(side_effect=ValueError("already running"))
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/strategies/noop/start")
            assert resp.status_code == 409

    async def test_a_missing_base_is_refused_naming_it_on_either_route(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore, tmp_path: Path
    ) -> None:
        """Its own file is there, so not "not found": the refusal a resume gives, with
        the status of the routes' other refusals."""
        from printer.mcp.run_context import RunContextRegistry
        from tests.helpers import make_settings, mock_alpaca_client, mock_mcp_host

        (tmp_path / "example-child.yml").write_text("name: example-child\nextends: variant\n")
        (tmp_path / "variant.yml").write_text("name: variant\nextends: gone-base\n")
        manager = StrategyManager(
            make_settings(), tracking_store, credentials={}, refused_keys={}, clear_refs_fd=None
        )
        manager.configure_mcp(
            RunContextRegistry(), "http://test-mcp", host=mock_mcp_host(alpaca=mock_alpaca_client())
        )
        app = make_app(manager=manager, with_auth=False)
        with patch("printer.core.strategy._strategies_dir", return_value=tmp_path):
            async with _anon_client(app) as client:
                ctl = await client.post("/api/ctl/strategies/example-child/start")
                dialog = await client.post(
                    "/api/strategies/start", data={"strategy_name": "example-child"}
                )

        refusal = (
            "Strategy file &#x27;example-child.yml&#x27; extends &#x27;variant&#x27;, "
            "which extends &#x27;gone-base&#x27;, which wasn&#x27;t found"
        )
        assert (ctl.status_code, dialog.status_code) == (409, 409)
        assert html.unescape(refusal) == ctl.json()["detail"]
        assert refusal in dialog.text
        assert manager.list_active() == []

    async def test_a_misspelled_field_is_refused_naming_the_file_and_the_field(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore, tmp_path: Path
    ) -> None:
        """As a name that doesn't match the file is: one line, no pydantic dump."""
        from printer.mcp.run_context import RunContextRegistry
        from tests.helpers import make_settings, mock_alpaca_client, mock_mcp_host

        (tmp_path / "mine.yml").write_text(
            "name: mine\nharness: noop\nstrategy: Watch.\ncapitol_allocation: 1000\n"
        )
        manager = StrategyManager(
            make_settings(), tracking_store, credentials={}, refused_keys={}, clear_refs_fd=None
        )
        manager.configure_mcp(
            RunContextRegistry(), "http://test-mcp", host=mock_mcp_host(alpaca=mock_alpaca_client())
        )
        app = make_app(manager=manager, with_auth=False)
        with patch("printer.core.strategy._strategies_dir", return_value=tmp_path):
            async with _anon_client(app) as client:
                ctl = await client.post("/api/ctl/strategies/mine/start")

        assert ctl.status_code == 409
        assert ctl.json()["detail"] == (
            "Strategy file 'mine.yml' sets capitol_allocation, but the strategy schema has no "
            "such field (did you mean capital_allocation?)"
        )
        assert manager.list_active() == []

    async def test_a_glob_name_starts_nothing_on_either_route(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
        tmp_path: Path,
    ) -> None:
        """Loaded under "no?p", noop.yml would run as a second session of noop: the
        "already running" guard keys on the name asked for."""
        from printer.mcp.run_context import RunContextRegistry
        from tests.helpers import make_settings, mock_alpaca_client, mock_mcp_host

        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        (strategies_dir / "noop.yml").write_text("name: noop\nharness: noop\nstrategy: x\n")
        manager = StrategyManager(
            make_settings(), tracking_store, credentials={}, refused_keys={}, clear_refs_fd=None
        )
        manager.configure_mcp(
            RunContextRegistry(),
            "http://test-mcp",
            host=mock_mcp_host(alpaca=mock_alpaca_client()),
        )

        async def run_until_stopped(_s: object, _v: object, stop: asyncio.Event, **_: object):
            await stop.wait()

        app = make_app(manager=manager, with_auth=False)
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            patch("printer.core.manager.run_strategy_loop", side_effect=run_until_stopped),
        ):
            async with _anon_client(app) as client:
                started = await client.post("/api/ctl/strategies/noop/start")
                refused = [
                    await client.post("/api/ctl/strategies/no%3Fp/start"),
                    await client.post("/api/ctl/strategies/noo%5Bp%5D/start"),
                    await client.post("/api/strategies/start", data={"strategy_name": "no*"}),
                ]
        try:
            assert started.status_code == 200
            assert [r.status_code for r in refused] == [409, 409, 409]
            assert all("Invalid strategy name" in r.text for r in refused)
            [entry] = manager.list_active()
            assert entry.strategy_name == "noop"
            session = await tracking_store.get_session(entry.session_id)
            assert session is not None and session.strategy_name == "noop"
        finally:
            await manager.force_stop_all()


class TestStopSession:
    async def test_stop_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.stop_session = AsyncMock(return_value=True)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/stop")
            assert resp.status_code == 200
            assert resp.json()["ok"] is True

    async def test_stop_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.stop_session = AsyncMock(return_value=False)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/stop")
            assert resp.status_code == 404


class TestForceStopSession:
    async def test_force_stop_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.force_stop_session = AsyncMock(return_value=True)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/force-stop")
            assert resp.status_code == 200

    async def test_force_stop_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.force_stop_session = AsyncMock(return_value=False)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/force-stop")
            assert resp.status_code == 404


class TestStopAllSessions:
    async def test_stop_all_graceful(self, make_app: Callable[..., FastAPI]) -> None:
        # Non-force signals stop and returns immediately (non-blocking) rather
        # than awaiting every in-flight cycle.
        mgr = MagicMock(spec=StrategyManager)
        mgr.signal_stop_all = AsyncMock()
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/stop-all")
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
            mgr.signal_stop_all.assert_awaited_once()

    async def test_stop_all_force(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.force_stop_all = AsyncMock()
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/stop-all?force=true")
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
            mgr.force_stop_all.assert_awaited_once()


class TestResumeSession:
    async def test_resume_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.resume_session = AsyncMock(return_value="new-session-id")
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/old-id/resume")
            assert resp.status_code == 200
            assert resp.json()["session_id"] == "new-session-id"

    async def test_resume_conflict(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.resume_session = AsyncMock(side_effect=ValueError("cannot resume"))
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/old-id/resume")
            assert resp.status_code == 409


class TestWakeSession:
    async def test_wake_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.wake_session = AsyncMock(return_value=True)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/wake")
            assert resp.status_code == 200

    async def test_wake_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.wake_session = AsyncMock(return_value=False)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/wake")
            assert resp.status_code == 404


class TestLiquidateSession:
    async def test_liquidate_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.liquidate_session = AsyncMock(
            return_value=LiquidationResult(closed=2, cancel_failed=[], close_failed=[])
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/liquidate")
            assert resp.status_code == 200
            assert resp.json() == {"closed": 2}

    async def test_liquidate_not_stopped(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.liquidate_session = AsyncMock(return_value=None)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/liquidate")
            assert resp.status_code == 404

    async def test_liquidate_close_failure_conflicts(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.liquidate_session = AsyncMock(
            return_value=LiquidationResult(closed=1, cancel_failed=[], close_failed=["MSFT"])
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/sessions/abc/liquidate")
            assert resp.status_code == 409
            assert "MSFT" in resp.json()["detail"]

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("POST", "/api/ctl/sessions/abc/liquidate"),
            ("DELETE", "/api/ctl/sessions/abc"),
        ],
    )
    async def test_liquidation_in_progress_conflicts(
        self, make_app: Callable[..., FastAPI], method: str, path: str
    ) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.liquidate_session = mgr.delete_session = AsyncMock(
            side_effect=LiquidationInProgressError("already in progress")
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.request(method, path)
            assert resp.status_code == 409
            assert "already in progress" in resp.json()["detail"]


class TestRecordClose:
    async def test_records_and_reports_the_close(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.record_external_close = AsyncMock(
            return_value=RecordedClose(
                symbol="EXMPL",
                closed=Decimal("-4"),
                price=Decimal("90"),
                pnl=Decimal("40"),
                remaining=Decimal("-6"),
            )
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post(
                "/api/ctl/sessions/abc/record-close",
                json={
                    "symbol": "exmpl",
                    "price": "90",
                    "qty": "4",
                    "fee": "0.05",
                    "note": " at the broker ",
                },
            )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "symbol": "EXMPL",
            "qty_closed": "-4",
            "price": "90",
            "pnl": "40",
            "qty_after": "-6",
        }
        mgr.record_external_close.assert_awaited_once_with(
            "abc",
            "exmpl",
            Decimal("90"),
            qty=Decimal("4"),
            fee=Decimal("0.05"),
            note="at the broker",
        )

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (CloseNotRecordedError("Session not found", RefusalKind.NOT_FOUND), 404),
            (CloseNotRecordedError("Session abc isn't stopped", RefusalKind.CONFLICT), 409),
            (CloseNotRecordedError("A contract's price is at most $1", RefusalKind.INVALID), 400),
            (LiquidationInProgressError("already in progress"), 409),
        ],
    )
    async def test_refusals_carry_their_reason(
        self, make_app: Callable[..., FastAPI], error: Exception, status: int
    ) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.record_external_close = AsyncMock(side_effect=error)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post(
                "/api/ctl/sessions/abc/record-close", json={"symbol": "EXMPL", "price": "1"}
            )
        assert resp.status_code == status
        assert resp.json()["detail"] == str(error)


class TestDeleteSession:
    async def test_delete_success(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.delete_session = AsyncMock(
            return_value=LiquidationResult(closed=1, cancel_failed=[], close_failed=[])
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.delete("/api/ctl/sessions/abc")
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
            mgr.delete_session.assert_called_once_with("abc")

    async def test_delete_not_found(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.delete_session = AsyncMock(return_value=None)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.delete("/api/ctl/sessions/nonexistent")
            assert resp.status_code == 404

    async def test_delete_not_stopped(self, make_app: Callable[..., FastAPI]) -> None:
        mgr = MagicMock(spec=StrategyManager)
        mgr.delete_session = AsyncMock(return_value=None)
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.delete("/api/ctl/sessions/abc")
            assert resp.status_code == 404

    async def test_delete_close_failure_conflicts(self, make_app: Callable[..., FastAPI]) -> None:
        """The ledger must not be wiped while the broker still holds the position."""
        mgr = MagicMock(spec=StrategyManager)
        mgr.delete_session = AsyncMock(
            return_value=LiquidationResult(closed=0, cancel_failed=[], close_failed=["AAPL"])
        )
        app = make_app(manager=mgr, with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.delete("/api/ctl/sessions/abc")
            assert resp.status_code == 409
            assert "AAPL" in resp.json()["detail"]


# ── Control actions: the HTML toast and JSON responses, pinned ───────────────

_REFRESH = "<script>htmx.trigger(document.body,'refresh');</script>"
_NOT_MANAGED = "Session not found or not managed by this process"
_NOT_STOPPED = "Session not found or not stopped"


def _ok_toast(msg: str) -> str:
    return f'<div class="toast positive">{msg}</div>{_REFRESH}'


def _fail_toast(msg: str) -> str:
    return f'<div class="toast negative">{msg}</div>'


def _torn_down(
    closed: int = 1,
    cancel_failed: tuple[str, ...] = (),
    close_failed: tuple[str, ...] = (),
    still_working: tuple[str, ...] = (),
) -> LiquidationResult:
    return LiquidationResult(
        closed=closed,
        cancel_failed=list(cancel_failed),
        close_failed=list(close_failed),
        still_working=list(still_working),
    )


_Request = tuple[str, str, dict[str, object]]
_Expected = tuple[int, object]
# (case, outcome, status, message — or a message per manager method).
_TEARDOWN_FAILURES: list[tuple[str, object, int, str | dict[str, str]]] = [
    ("missing", None, 404, _NOT_STOPPED),
    (
        "cancel-failed",
        _torn_down(cancel_failed=("o1", "o2")),
        409,
        "Failed to cancel orders: o1, o2",
    ),
    # A position left held blocks the delete: wiping the ledger would orphan it at the broker.
    (
        "close-failed",
        _torn_down(close_failed=("AAPL",)),
        409,
        {
            "delete_session": "Nothing deleted: positions still open: AAPL",
            "liquidate_session": "Couldn't close AAPL: its close failed and it's still held",
        },
    ),
    (
        "both-failed",
        _torn_down(cancel_failed=("o1",), close_failed=("AAPL",)),
        409,
        "Failed to cancel orders: o1",
    ),
    # An order the cancel didn't end could still fill: the session it books to stays.
    (
        "still-working",
        _torn_down(still_working=("AAPL",)),
        409,
        "Orders in AAPL are still working at the broker; try again shortly.",
    ),
    ("in-progress", LiquidationInProgressError("already <running>"), 409, "already <running>"),
]

# (manager method, what it returns or raises, HTML request and its (status, text),
# JSON request and its (status, json) — None where the surface has no such case).
_MANAGER_ACTIONS = [
    pytest.param(
        "start_strategy",
        "sid1",
        ("POST", "/api/strategies/start", {"data": {"strategy_name": "noop"}}),
        (
            200,
            (
                '<div class="toast positive">Started &ldquo;noop&rdquo;</div><script>'
                'document.getElementById("strategy-dialog").close();'
                'htmx.trigger(document.body,"refresh");</script>'
            ),
        ),
        ("POST", "/api/ctl/strategies/noop/start", {}),
        (200, {"session_id": "sid1", "strategy": "noop", "warning": None}),
        id="start",
    ),
    pytest.param(
        "start_strategy",
        StrategyNotFoundError("alpha", []),
        ("POST", "/api/strategies/start", {"data": {"strategy_name": "alpha"}}),
        (404, '<div class="toast negative">Strategy &ldquo;alpha&rdquo; not found</div>'),
        ("POST", "/api/ctl/strategies/alpha/start", {}),
        (404, {"detail": "Strategy 'alpha' not found"}),
        id="start-not-found",
    ),
    pytest.param(
        "start_strategy",
        ValueError("alpha's <already> running"),
        ("POST", "/api/strategies/start", {"data": {"strategy_name": "alpha"}}),
        (409, _fail_toast("alpha&#x27;s &lt;already&gt; running")),
        ("POST", "/api/ctl/strategies/alpha/start", {}),
        (409, {"detail": "alpha's <already> running"}),
        id="start-conflict",
    ),
    pytest.param(
        "start_strategy",
        "sid1",
        ("POST", "/api/strategies/start", {"data": {"strategy_name": ""}}),
        (400, _fail_toast("No strategy selected")),
        None,
        None,
        id="start-unselected",
    ),
    pytest.param(
        "signal_stop_all",
        None,
        ("POST", "/api/sessions/stop-all", {}),
        (200, _ok_toast("Stopping all sessions")),
        ("POST", "/api/ctl/sessions/stop-all", {}),
        (200, {"ok": True}),
        id="stop-all",
    ),
    pytest.param(
        "force_stop_all",
        None,
        ("POST", "/api/sessions/force-stop-all", {}),
        (200, _ok_toast("Force stopped all sessions")),
        ("POST", "/api/ctl/sessions/stop-all", {"params": {"force": "true"}}),
        (200, {"ok": True}),
        id="force-stop-all",
    ),
    *(
        pytest.param(
            method,
            ok,
            ("POST", f"/api/sessions/s1/{action}", {}),
            (200, _ok_toast(toast)) if ok else (404, _fail_toast(_NOT_MANAGED)),
            ("POST", f"/api/ctl/sessions/s1/{action}", {}),
            (200, {"ok": True}) if ok else (404, {"detail": _NOT_MANAGED}),
            id=f"{action}-{'ok' if ok else 'missing'}",
        )
        for method, action, toast in [
            ("stop_session", "stop", "Stopping — waiting for cycle to finish"),
            ("force_stop_session", "force-stop", "Force stopped session"),
            ("wake_session", "wake", "Waking session"),
        ]
        for ok in (True, False)
    ),
    pytest.param(
        "resume_session",
        "s2",
        ("POST", "/api/sessions/s1/resume", {}),
        (200, _ok_toast("Resumed session")),
        ("POST", "/api/ctl/sessions/s1/resume", {}),
        (200, {"session_id": "s2"}),
        id="resume",
    ),
    pytest.param(
        "resume_session",
        ValueError("Session <s1> is running"),
        ("POST", "/api/sessions/s1/resume", {}),
        (409, _fail_toast("Session &lt;s1&gt; is running")),
        ("POST", "/api/ctl/sessions/s1/resume", {}),
        (409, {"detail": "Session <s1> is running"}),
        id="resume-conflict",
    ),
    pytest.param(
        "trigger_ops_run",
        True,
        ("POST", "/api/ops/trigger-run", {}),
        (200, _ok_toast("Ops review started")),
        ("POST", "/api/ctl/ops/run", {}),
        (200, {"ok": True}),
        id="ops-run",
    ),
    pytest.param(
        "trigger_ops_run",
        False,
        ("POST", "/api/ops/trigger-run", {}),
        (409, _fail_toast("An ops review is already running")),
        ("POST", "/api/ctl/ops/run", {}),
        (409, {"detail": "An ops review is already running"}),
        id="ops-run-busy",
    ),
    pytest.param(
        "trigger_ops_run",
        StartRefusedError("No model is signed in for the ops monitor to run on."),
        ("POST", "/api/ops/trigger-run", {}),
        (409, _fail_toast("No model is signed in for the ops monitor to run on.")),
        ("POST", "/api/ctl/ops/run", {}),
        (409, {"detail": "No model is signed in for the ops monitor to run on."}),
        id="ops-run-no-sign-in",
    ),
    pytest.param(
        "stop_session",
        RuntimeError("boom"),
        ("POST", "/api/sessions/s1/stop", {}),
        (500, "Internal Server Error"),
        ("POST", "/api/ctl/sessions/s1/stop", {}),
        (500, "Internal Server Error"),
        id="unexpected-error",
    ),
    pytest.param(
        "delete_session",
        _torn_down(),
        ("DELETE", "/api/sessions/s1", {}),
        (200, _ok_toast("Session deleted")),
        ("DELETE", "/api/ctl/sessions/s1", {}),
        (200, {"ok": True}),
        id="delete",
    ),
    *(
        pytest.param(
            "liquidate_session",
            _torn_down(closed=closed),
            ("POST", "/api/sessions/s1/liquidate", {}),
            (200, _ok_toast(toast)),
            ("POST", "/api/ctl/sessions/s1/liquidate", {}),
            (200, {"closed": closed}),
            id=f"liquidate-{closed}",
        )
        for closed, toast in [(1, "Sent 1 closing order"), (2, "Sent 2 closing orders")]
    ),
    *(
        pytest.param(
            method,
            outcome,
            (verb, f"/api/sessions/s1{suffix}", {}),
            (status, _fail_toast(html.escape(msg))),
            (verb, f"/api/ctl/sessions/s1{suffix}", {}),
            (status, {"detail": msg}),
            id=f"{method}-{case}",
        )
        for method, verb, suffix in [
            ("delete_session", "DELETE", ""),
            ("liquidate_session", "POST", "/liquidate"),
        ]
        for case, outcome, status, msgs in _TEARDOWN_FAILURES
        for msg in [msgs if isinstance(msgs, str) else msgs[method]]
    ),
]


class TestControlActionResponses:
    """Every control action answers the dashboard's HTML form with a toast and
    the ctl API with JSON; both carry the same status and message."""

    @pytest.mark.parametrize(
        ("method", "outcome", "html_request", "html_expected", "json_request", "json_expected"),
        _MANAGER_ACTIONS,
    )
    async def test_manager_actions(
        self,
        make_app: Callable[..., FastAPI],
        method: str,
        outcome: object,
        html_request: _Request,
        html_expected: _Expected,
        json_request: _Request | None,
        json_expected: _Expected | None,
    ) -> None:
        mgr = MagicMock(spec=StrategyManager)
        result = (
            AsyncMock(side_effect=outcome)
            if isinstance(outcome, Exception)
            else AsyncMock(return_value=outcome)
        )
        mgr.configure_mock(**{method: result})
        app = make_app(manager=mgr, with_auth=False)
        # An unexpected error answers as the server's 500, as it does in prod.
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url=DASHBOARD_URL) as client:
            for request, expected in [(html_request, html_expected), (json_request, json_expected)]:
                if request is None:
                    continue
                verb, url, kwargs = request
                resp = await client.request(verb, url, **kwargs)
                body = resp.text if isinstance(expected[1], str) else resp.json()
                assert (resp.status_code, body) == expected

    async def test_message_responses(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            html_url, json_url = f"/api/sessions/{sid}/message", f"/api/ctl/sessions/{sid}/message"
            resp = await client.post(html_url, data={"message": "  hello  "})
            assert (resp.status_code, resp.text) == (200, _ok_toast("Message sent"))
            resp = await client.post(json_url, json={"message": "  again  "})
            assert resp.status_code == 200
            assert list(resp.json()) == ["message_id"]
            messages = await tracking_store.get_unacknowledged_messages(sid)
            assert [m.message for m in messages] == ["hello", "again"]
            assert messages[1].id == resp.json()["message_id"]

            resp = await client.post(html_url, data={"message": "   "})
            assert (resp.status_code, resp.text) == (400, _fail_toast("Message cannot be empty"))
            resp = await client.post(json_url, json={"message": "   "})
            assert (resp.status_code, resp.json()) == (400, {"detail": "Message cannot be empty"})

            resp = await client.post("/api/sessions/nope/message", data={"message": "hi"})
            assert (resp.status_code, resp.text) == (404, _fail_toast("Session not found"))
            resp = await client.post("/api/ctl/sessions/nope/message", json={"message": "hi"})
            assert (resp.status_code, resp.json()) == (404, {"detail": "Session not found"})

    @pytest.mark.parametrize(
        ("path", "key", "missing"),
        [
            ("ops/findings", "finding", "Finding not found"),
            ("feedback", "feedback", "Feedback not found"),
        ],
    )
    async def test_outcome_responses(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
        path: str,
        key: str,
        missing: str,
    ) -> None:
        if key == "finding":
            item_id = "f1234567"
            await seed_ops_finding(tracking_store, item_id)
        else:
            item_id = await seed_feedback(tracking_store, await seed_session(tracking_store), "bug")
        html_url = f"/api/{path}/{item_id}/outcome"
        json_url = f"/api/ctl/{path}/{item_id}/outcome"
        app = make_app(with_auth=False)
        async with _anon_client(app) as client:
            resp = await client.post(html_url, data={"outcome": "resolved", "note": " fixed "})
            assert (resp.status_code, resp.text) == (200, _ok_toast("Marked resolved"))
            resp = await client.post(json_url, json={"outcome": "open"})
            assert resp.status_code == 200
            assert resp.json()["label"] == "Reopened"
            assert resp.json()[key]["id"] == item_id
            assert resp.json()[key]["outcome"] is None
            resp = await client.post(json_url, json={"outcome": "dismissed", "note": " dup "})
            assert resp.json()["label"] == "Marked dismissed"
            assert resp.json()[key]["outcome_note"] == "dup"
            resp = await client.post(html_url, data={"outcome": "open"})
            assert (resp.status_code, resp.text) == (200, _ok_toast("Reopened"))

            bad = "outcome must be one of: open, resolved, dismissed"
            resp = await client.post(html_url, data={"outcome": "?"})
            assert (resp.status_code, resp.text) == (400, _fail_toast(bad))
            resp = await client.post(json_url, json={"outcome": "?"})
            assert (resp.status_code, resp.json()) == (400, {"detail": bad})

            long = "note is 501 characters; the limit is 500"
            resp = await client.post(html_url, data={"outcome": "resolved", "note": "x" * 501})
            assert (resp.status_code, resp.text) == (400, _fail_toast(long))
            resp = await client.post(json_url, json={"outcome": "resolved", "note": "x" * 501})
            assert (resp.status_code, resp.json()) == (400, {"detail": long})

            gone_html = html_url.replace(item_id, "nope")
            resp = await client.post(gone_html, data={"outcome": "open"})
            assert (resp.status_code, resp.text) == (404, _fail_toast(missing))
            resp = await client.post(json_url.replace(item_id, "nope"), json={"outcome": "open"})
            assert (resp.status_code, resp.json()) == (404, {"detail": missing})


# ── Tool testing endpoints ────────────────────────────────────────────────


def _no_sign_in() -> MagicMock:
    return MagicMock(
        spec=StrategyManager,
        credentials={},
        openai_auth=FakeOpenAIAuth(),
        claude_code=ClaudeCodeLogin(),
    )


class TestBuildTestSession:
    async def test_default_session(self) -> None:
        from printer.dashboard.routes.api import _test_run_context

        settings = Settings()
        session = await _test_run_context(settings, _no_sign_in(), None)

        assert session.session_id == ""
        assert session.cycle_id is None
        assert session.strategy_name == "_test"
        assert session.read_only is True
        assert session.market_types == frozenset(MarketType)
        assert session.harness == AgentHarnessType.CLAUDE_AGENT_SDK
        assert session.model == "claude-opus-5-5"
        assert session.effort == "xhigh"
        assert session.unrestricted is False
        assert session.risk_overrides == RiskLimits()

    async def test_read_only_false(self) -> None:
        from printer.dashboard.routes.api import _test_run_context

        session = await _test_run_context(Settings(), _no_sign_in(), None, read_only=False)
        assert session.read_only is False

    async def test_a_trading_strategys_tool_test_stays_read_only(self) -> None:
        """`ctl tool` and `test-session` call tools, so a trading strategy's test run is
        read-only too unless asked otherwise; only the tool listing follows `test`."""
        from printer.dashboard.routes.api import _test_run_context

        session = await _test_run_context(Settings(), _no_sign_in(), "example-stock-trader")
        assert session.read_only is True

    async def test_with_noop_strategy(self) -> None:
        from printer.dashboard.routes.api import _test_run_context

        session = await _test_run_context(Settings(), _no_sign_in(), "noop")

        assert session.strategy_name == "noop"
        assert session.harness == AgentHarnessType.NOOP
        assert session.model == "noop"
        assert MarketType.STOCKS in session.market_types

    def test_strategy_roles_apply(self, tmp_path: Path) -> None:
        """`ctl tool --strategy` resolves role runs (summarize, web probe, advisor)
        on the strategy's own config, as its cycles do."""
        from printer.dashboard.routes.api import _strategy_test_context
        from printer.support.model_config import RoleConfig

        (tmp_path / "roles-probe.yml").write_text(
            "name: roles-probe\nharness: claude_agent_sdk\nmodel: opus\nstrategy: probe\n"
            "roles:\n  summarize: {harness: codex, model: gpt-6, effort: low}\n"
        )
        with patch("printer.core.strategy._strategies_dir", return_value=tmp_path):
            session = _strategy_test_context(Settings(), "roles-probe", True, AgentRole.AGENT)

        assert session.strategy_roles == {
            "summarize": RoleConfig(harness=AgentHarnessType.CODEX, model="gpt-6", effort="low")
        }

    def test_invalid_strategy_raises(self) -> None:
        from printer.dashboard.routes.api import _strategy_test_context

        with pytest.raises(FileNotFoundError):
            _strategy_test_context(Settings(), "nonexistent-xyz", True, AgentRole.AGENT)


class TestListToolsEndpoint:
    async def test_list_all_tools(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        fake_tools = [
            {"name": "tool_a", "description": "A"},
            {"name": "tool_b", "description": "B"},
        ]
        with patch(
            "printer.dashboard.routes.api.list_all_tools",
            new_callable=AsyncMock,
            return_value=fake_tools,
        ):
            async with _anon_client(app) as client:
                resp = await client.get("/api/ctl/tools")

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["tools"]) == 2
        assert data["tools"][0]["name"] == "tool_a"

    async def test_strategy_scoped_list_uses_wire_field_names(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """The JSON API mirrors the MCP wire shape (``inputSchema``), which the
        catalog page and ``printer ctl tools`` read — mcp's models dump
        snake_case unless told otherwise."""
        from mcp.types import Tool, ToolAnnotations

        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        wire_tool = Tool(
            name="get_stock_quote",
            description="Quote",
            input_schema={"type": "object", "properties": {"symbol": {"type": "string"}}},
            annotations=ToolAnnotations(read_only_hint=True),
        )
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[wire_tool])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("printer.dashboard.routes.api.Client", return_value=mock_client):
            async with _anon_client(app) as client:
                resp = await client.get("/api/ctl/tools?strategy=noop")

        assert resp.status_code == 200
        [tool] = resp.json()["tools"]
        assert tool["inputSchema"]["properties"]["symbol"] == {"type": "string"}
        assert tool["annotations"] == {"readOnlyHint": True}

    async def test_a_strategys_list_is_what_its_agent_gets(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """A test strategy's agent gets no order tool and a trading one's does, so the
        listing shows the difference; its token lists tools and is gone after."""
        sock, port = loopback_socket()
        async with production_mcp() as (mcp, registry, _), running_mcp_server(mcp, sock):
            host = tool_mcp_host(mcp)
            host.registry = registry
            app = make_app(with_auth=False)
            app.dependency_overrides[get_mcp_host] = lambda: host
            dashboard_state(app).mcp_url = f"http://127.0.0.1:{port}/mcp"
            listed: dict[str, set[str]] = {}
            async with _anon_client(app) as client:
                for name in ("dry-run-claude", "example-stock-trader"):
                    resp = await client.get(f"/api/ctl/tools?strategy={name}")
                    assert resp.status_code == 200, resp.text
                    listed[name] = {tool["name"] for tool in resp.json()["tools"]}
            assert len(registry) == 0

        orders = {
            "place_stock_order",
            "replace_stock_order",
            "cancel_order",
            "close_stock_position",
        }
        assert orders <= listed["example-stock-trader"]
        assert not orders & listed["dry-run-claude"]
        assert "save_note" not in listed["dry-run-claude"]
        assert {"get_portfolio", "get_stock_snapshots"} <= listed["dry-run-claude"]

    async def test_ctl_tools_ends_by_naming_a_strategys_order_tools(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """`ctl tools --strategy` on the server's real list ends with the tools that place,
        change or cancel an order, which are the ones named for it, or says there are none."""
        sock, port = loopback_socket()
        dry_run, portfolio = "dry-run-custom-openai", "example-etf-portfolio-custom-openai"
        async with production_mcp() as (mcp, registry, _), running_mcp_server(mcp, sock):
            host = tool_mcp_host(mcp)
            host.registry = registry
            app = make_app(with_auth=False)
            app.dependency_overrides[get_mcp_host] = lambda: host
            dashboard_state(app).mcp_url = f"http://127.0.0.1:{port}/mcp"
            async with _anon_client(app) as client:
                answers = {
                    name: await client.get(f"/api/ctl/tools?strategy={name}")
                    for name in (dry_run, portfolio)
                }

        def last_line(name: str) -> str:
            assert answers[name].status_code == 200, answers[name].text
            with patch("printer.cli_ctl.httpx.request", return_value=answers[name]):
                result = CliRunner().invoke(cli_app, ["ctl", "tools", "--strategy", name])
            assert result.exit_code == 0, result.output
            # What follows the table's closing corner, unwrapped.
            return " ".join(result.output.rsplit("┘", 1)[-1].split())

        named = sorted(
            tool["name"]
            for tool in answers[portfolio].json()["tools"]
            if tool["name"].startswith(("place_", "replace_", "cancel_", "close_"))
        )
        assert {"place_stock_order", "cancel_order", "close_stock_position"} <= set(named)
        assert last_line(dry_run) == "No tool here places, changes or cancels an order."
        line = last_line(portfolio)
        assert line.startswith(f"{len(named)} tools place, change or cancel orders: ")
        assert sorted(line.removesuffix(".").split(": ", 1)[1].split(", ")) == named

    async def test_a_strategys_tools_without_a_tool_server_are_refused_with_why(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """A strategy's list is read from the tool server; without one running, the
        answer says so, whether or not the strategy exists, instead of a 500."""
        host = tool_mcp_host()
        host.mcp = None
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            answers = [
                await client.get(f"/api/ctl/tools?strategy={name}")
                for name in ("noop", "nonexistent-xyz")
            ]

        assert [(r.status_code, r.json()["detail"]) for r in answers] == [(503, NO_TOOL_SERVER)] * 2

    async def test_list_tools_invalid_strategy(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.get("/api/ctl/tools?strategy=nonexistent-xyz")

        assert resp.status_code == 404


class TestCallToolEndpoint:
    async def test_invalid_strategy_returns_404(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.post(
                "/api/ctl/tools/fetch_webpage/call",
                json={"args": {"url": "https://example.com"}, "strategy": "nonexistent-xyz"},
            )

        assert resp.status_code == 404

    async def test_successful_call(self, make_app: Callable[..., FastAPI]) -> None:
        from fastmcp.client.client import CallToolResult
        from mcp.types import ImageContent, TextContent

        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        mock_result = CallToolResult(
            content=[
                TextContent(type="text", text='{"data": "hello"}'),
                ImageContent(type="image", data="AA==", mime_type="image/png"),
            ],
            structured_content=None,
            meta=None,
        )
        mock_client = AsyncMock()
        mock_client.call_tool = AsyncMock(return_value=mock_result)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("printer.dashboard.routes.api.Client", return_value=mock_client):
            async with _anon_client(app) as client:
                resp = await client.post(
                    "/api/ctl/tools/fetch_webpage/call",
                    json={"args": {"url": "https://example.com"}},
                )

        assert resp.status_code == 200
        data = resp.json()
        assert data["tool"] == "fetch_webpage"
        assert len(data["content"]) == 2
        assert data["content"][0]["text"] == '{"data": "hello"}'
        # Wire field names — ``printer ctl tool`` reads ``mimeType`` off this.
        assert data["content"][1]["mimeType"] == "image/png"
        # Token should be deregistered after call
        assert len(host.registry) == 0

    async def test_tool_error_returns_422(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        mock_client = AsyncMock()
        mock_client.call_tool = AsyncMock(side_effect=RuntimeError("tool failed"))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("printer.dashboard.routes.api.Client", return_value=mock_client):
            async with _anon_client(app) as client:
                resp = await client.post(
                    "/api/ctl/tools/bad_tool/call",
                    json={"args": {}},
                )

        assert resp.status_code == 422
        # Token should still be deregistered on error
        assert len(host.registry) == 0


class TestTestSession:
    async def test_create_test_session(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/test-session", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["mcp_url"] == "http://127.0.0.1:8080/mcp/"
        assert data["strategy"] == "_test"
        assert len(data["token"]) == 64
        # Token should remain registered (long-lived)
        assert len(host.registry) == 1

    @pytest.mark.parametrize(
        ("plan", "runs_on"),
        [
            (True, ("custom_openai", "gpt-6.2-sol", "max")),
            # Claude Code's own login may sign a run in from source.
            (False, ("claude_agent_sdk", "claude-opus-5-5", "xhigh")),
        ],
        ids=["chatgpt-only", "no-confirmed-sign-in"],
    )
    async def test_without_a_strategy_it_runs_on_the_signed_in_harness(
        self, make_app: Callable[..., FastAPI], plan: bool, runs_on: tuple[str, str, str]
    ) -> None:
        """Its web summarizer and page probe run on that harness."""
        host = tool_mcp_host()
        openai = FakeOpenAIAuth()
        if plan:
            openai.state = AuthStatus("ChatGPT plan", "available", "Using ChatGPT plan")
        manager = MagicMock(
            spec=StrategyManager,
            credentials={},
            openai_auth=openai,
            claude_code=ClaudeCodeLogin(),
        )
        app = make_app(manager=manager, with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            token = (await client.post("/api/ctl/test-session", json={})).json()["token"]

        context = host.registry.lookup(token)
        assert context is not None
        assert (context.harness, context.model, context.effort) == runs_on

    async def test_create_replaces_old(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp1 = await client.post("/api/ctl/test-session", json={})
            token1 = resp1.json()["token"]

            resp2 = await client.post("/api/ctl/test-session", json={})
            token2 = resp2.json()["token"]

        assert token1 != token2
        # Old token deregistered, only new one remains
        assert len(host.registry) == 1
        assert host.registry.lookup(token1) is None
        assert host.registry.lookup(token2) is not None

    async def test_delete_test_session(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            # Create first
            await client.post("/api/ctl/test-session", json={})
            assert len(host.registry) == 1

            # Delete
            resp = await client.delete("/api/ctl/test-session")

        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert len(host.registry) == 0
        assert dashboard_state(app).test_token is None

    async def test_delete_when_none_exists(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.delete("/api/ctl/test-session")

        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    async def test_create_with_invalid_strategy(self, make_app: Callable[..., FastAPI]) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.post("/api/ctl/test-session", json={"strategy": "nonexistent-xyz"})

        assert resp.status_code == 404

    async def test_ensure_paper_session_is_idempotent_stopped_and_scoped(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            first = await client.post(
                "/api/ctl/test-session",
                json={
                    "strategy": "external-paper",
                    "read_only": False,
                    "ensure_session": True,
                },
            )
            second = await client.post(
                "/api/ctl/test-session",
                json={
                    "strategy": "external-paper",
                    "read_only": False,
                    "ensure_session": True,
                },
            )

        assert first.status_code == 200
        assert second.status_code == 200
        d1, d2 = first.json(), second.json()
        assert d1["session_id"].startswith("ext-")
        assert d1["session_id"] == d2["session_id"]
        assert d1["token"] != d2["token"]
        assert d2["read_only"] is False
        assert d2["trading_mode"] == "paper"
        session = await tracking_store.get_session(d1["session_id"])
        assert session is not None
        assert session.status == SessionStatus.STOPPED
        assert session.strategy_name == "external-paper"
        ctx = host.registry.lookup(d2["token"])
        assert ctx is not None
        assert ctx.session_id == d1["session_id"]
        assert ctx.read_only is False
        assert ctx.unrestricted is False
        assert "run_agent" in ctx.additional_disabled_tools
        assert host.registry.lookup(d1["token"]) is None

    async def test_writable_or_persistent_session_refused_in_live_mode(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False, settings_fields={"trading_mode": TradingMode.LIVE})
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            writable = await client.post(
                "/api/ctl/test-session",
                json={"strategy": "external-paper", "read_only": False},
            )
            persistent = await client.post(
                "/api/ctl/test-session",
                json={"strategy": "external-paper", "ensure_session": True},
            )

        assert writable.status_code == 403
        assert persistent.status_code == 403
        assert len(host.registry) == 0

    async def test_test_session_validation_errors(
        self, make_app: Callable[..., FastAPI], tracking_store: TrackingStore
    ) -> None:
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            no_strategy = await client.post("/api/ctl/test-session", json={"ensure_session": True})
            both = await client.post(
                "/api/ctl/test-session",
                json={"strategy": "external-paper", "session_id": "s1", "ensure_session": True},
            )
            missing = await client.post("/api/ctl/test-session", json={"session_id": "missing-id"})

        assert no_strategy.status_code == 400
        assert both.status_code == 400
        assert missing.status_code == 404


# ── Position adjustment ─────────────────────────────────────────────────────


class TestAdjustPosition:
    @pytest.mark.parametrize(
        ("typed", "held"),
        [("nvda", "NVDA"), ("KXFICTION-27JAN15-T12:no", "KXFICTION-27JAN15-T12:no")],
    )
    async def test_finds_the_position_by_its_book_symbol(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
        typed: str,
        held: str,
    ) -> None:
        session_id = await seed_session(tracking_store)
        await seed_position(tracking_store, session_id, held, "4", "0.50", "0")

        async with _bearer_client(make_app()) as client:
            resp = await client.post(
                f"/api/ctl/sessions/{session_id}/adjust-position",
                json={"symbol": typed, "old_rate": "1", "new_rate": "2"},
            )

        assert resp.status_code == 200, resp.text
        assert (resp.json()["symbol"], resp.json()["qty_after"]) == (held, "8")

    @pytest.mark.parametrize(
        ("old_rate", "new_rate"), [("1", "inf"), ("Infinity", "2"), ("1", "nan"), ("sNaN", "2")]
    )
    async def test_rejects_a_non_finite_rate(
        self,
        make_app: Callable[..., FastAPI],
        tracking_store: TrackingStore,
        old_rate: str,
        new_rate: str,
    ) -> None:
        session_id = await seed_session(tracking_store)
        await seed_position(tracking_store, session_id, "AAPL", "4", "150", "0")

        async with _bearer_client(make_app()) as client:
            resp = await client.post(
                f"/api/ctl/sessions/{session_id}/adjust-position",
                json={"symbol": "AAPL", "old_rate": old_rate, "new_rate": new_rate},
            )

        assert resp.status_code == 422, resp.text
        assert [e["msg"] for e in resp.json()["detail"]] == ["Input should be a finite number"]
        row = await tracking_store.get_session_position(session_id, "AAPL")
        assert row is not None
        assert (row["qty"], row["avg_entry_price"]) == (Decimal("4"), Decimal("150"))


# ── Request bodies ───────────────────────────────────────────────────────────


class TestRequestBodies:
    """A body of the wrong shape is refused with a 422 naming each bad field,
    before the route touches the store, the manager or an MCP client."""

    @pytest.mark.parametrize(
        ("path", "body", "refused"),
        [
            ("sessions/s1/message", {}, {("message",): "Field required"}),
            (
                "sessions/s1/message",
                {"message": 5},
                {("message",): "Input should be a valid string"},
            ),
            (
                "sessions/s1/adjust-position",
                {"symbol": " ", "old_rate": "0", "new_rate": "two"},
                {
                    ("symbol",): "String should have at least 1 character",
                    ("old_rate",): "Input should be greater than 0",
                    ("new_rate",): "Input should be a valid decimal",
                },
            ),
            (
                "sessions/s1/adjust-position",
                {"symbol": "AAPL", "old_rate": "1", "new_rate": "2", "ratio": "2"},
                {("ratio",): "Extra inputs are not permitted"},
            ),
            (
                "sessions/s1/record-close",
                {"symbol": "AAPL", "price": "-1", "qty": "0"},
                {
                    ("price",): "Input should be greater than or equal to 0",
                    ("qty",): "Input should be greater than 0",
                },
            ),
            (
                "sessions/s1/record-close",
                {"symbol": "AAPL", "price": "ten"},
                {("price",): "Input should be a valid decimal"},
            ),
            (
                "sessions/s1/record-close",
                {"symbol": "AAPL", "price": "1", "note": "x" * 501, "source": "agent"},
                {
                    ("note",): "String should have at most 500 characters",
                    ("source",): "Extra inputs are not permitted",
                },
            ),
            ("ops/findings/f1/outcome", {"note": "x"}, {("outcome",): "Field required"}),
            (
                "feedback/f1/outcome",
                {"outcome": ["resolved"]},
                {("outcome",): "Input should be a valid string"},
            ),
            (
                "tools/get_quote/call",
                {"args": "symbol=AAPL", "timeout": "soon", "role": "boss"},
                {
                    ("args",): "Input should be a valid dictionary",
                    (
                        "timeout",
                    ): "Input should be a valid number, unable to parse string as a number",
                    ("role",): (
                        "Input should be 'agent', 'script_agent', 'hook', 'watch_script', "
                        "'watcher', 'advisor', 'optimizer', 'dreamer', 'dreamer_screen', "
                        "'light_dreamer', 'ops_monitor', 'summarize' or 'webprobe'"
                    ),
                },
            ),
            ("test-session", {"strategy": 5}, {("strategy",): "Input should be a valid string"}),
        ],
    )
    async def test_bad_body_is_422(
        self,
        make_app: Callable[..., FastAPI],
        path: str,
        body: dict[str, object],
        refused: dict[tuple[str, ...], str],
    ) -> None:
        mgr = MagicMock(spec=StrategyManager)
        host = tool_mcp_host()
        app = make_app(manager=mgr, with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host

        async with _anon_client(app) as client:
            resp = await client.post(f"/api/ctl/{path}", json=body)

        assert resp.status_code == 422, resp.text
        assert {tuple(e["loc"][1:]): e["msg"] for e in resp.json()["detail"]} == refused
        assert mgr.mock_calls == []
        assert len(host.registry) == 0

    async def test_tool_call_reads_a_string_flag_as_its_value(
        self, make_app: Callable[..., FastAPI]
    ) -> None:
        """``read_only: "false"`` grants write tools; it was read as truthy before."""
        host = tool_mcp_host()
        app = make_app(with_auth=False)
        app.dependency_overrides[get_mcp_host] = lambda: host
        contexts: list[AgentRunContext | None] = []
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("printer.dashboard.routes.api.Client", return_value=mock_client) as client_cls:

            async def call_tool(*args: object, **kwargs: object) -> None:
                contexts.append(host.registry.lookup(client_cls.call_args.kwargs["auth"]))
                raise RuntimeError("stop here")

            mock_client.call_tool = AsyncMock(side_effect=call_tool)
            async with _anon_client(app) as client:
                resp = await client.post(
                    "/api/ctl/tools/get_quote/call", json={"read_only": "false", "timeout": 5}
                )

        assert resp.status_code == 422
        assert [c.read_only if c else None for c in contexts] == [False]
        assert mock_client.call_tool.await_args.kwargs == {"timeout": 5.0}
