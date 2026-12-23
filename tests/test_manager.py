"""Tests for StrategyManager."""

import asyncio
import contextlib
import itertools
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
import structlog
import structlog.testing
import yaml
from pydantic import SecretStr

from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.kalshi.client import KalshiAPIError
from printer.brokers.names import BrokerName
from printer.config import PortfolioRiskLimits, Settings
from printer.core.manager import LiquidationResult, StartRefusedError, StrategyManager
from printer.core.ops_schedule import OPS_MIN_WAIT, OPS_RETRY_BACKOFF
from printer.core.reconciliation import ReconciliationError
from printer.core.services import SessionServices
from printer.harnesses.custom.openai_auth import AuthStatus
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.paths import PROJECT_ROOT
from printer.support.proc_memory import MemorySample
from printer.support.types import AgentHarnessType, AgentRole, MarketType, TradingMode
from printer.tracking.models import (
    AgentRunStatus,
    LifecycleEvent,
    OrderLog,
    Session,
    SessionStatus,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderSide, OrderStatus, OrderType, TimeInForce
from printer.trading.prediction import (
    ContractOrder,
    ContractOrderStatus,
    ContractPosition,
    ContractSide,
)
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    ManualClock,
    confined_settings,
    fake_loop,
    make_settings,
    mock_response,
    seed_ops_attempt,
    seed_position,
    seed_session,
    seed_stopped_session,
    start_then_stop,
)


@pytest.fixture()
def settings():
    """Minimal Settings for testing (will not be used for real Alpaca calls)."""
    return make_settings()


def _signed_in(settings: Settings) -> Settings:
    """*settings* with a Claude sign-in (an API key), so a fresh start isn't refused."""
    return settings.model_copy(update={"anthropic_api_key": SecretStr("sk")})


def _make_manager(
    settings: Settings,
    store: TrackingStore,
    *,
    refused_keys: Mapping[BrokerName, str] | None = None,
) -> StrategyManager:
    from printer.mcp.run_context import RunContextRegistry
    from tests.helpers import mock_alpaca_client, mock_kalshi_client, mock_mcp_host

    manager = StrategyManager(
        settings, store, credentials={}, clear_refs_fd=None, refused_keys=refused_keys or {}
    )
    manager.configure_mcp(
        RunContextRegistry(),
        "http://test-mcp",
        host=mock_mcp_host(alpaca=mock_alpaca_client(), kalshi=mock_kalshi_client()),
    )
    return manager


async def _boot(manager: StrategyManager, store: TrackingStore) -> Mock:
    """Sweep and auto-resume as the dashboard's lifespan does; returns the alerts mock."""
    from printer.dashboard.web import _auto_resume, _sweep_on_boot

    ids = await _sweep_on_boot(store, Mock(spec=AlertManager))
    manager.alert_manager = alerts = Mock(spec=AlertManager)
    await _auto_resume(manager, store, ids)
    return alerts


# Every compose file in the repo (not a local override, which is partial): each one
# runs the server under the same limits.
_COMPOSE_FILES = sorted(
    p.name for p in PROJECT_ROOT.glob("docker-compose*.yml") if not p.name.endswith(".override.yml")
)


class TestFeedStreamAlerts:
    def test_news_source_monitor_sends_to_the_managers_alert_manager(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        assert manager.feed_streams._news_source_monitor._alerts is manager.alert_manager


class TestStartStrategy:
    async def test_start_creates_session(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        # Mock _run_strategy_loop to just return immediately
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock) as mock_loop:
            session_id = await manager.start_strategy("noop")
            assert session_id
            # Verify the task was created and the loop was called
            assert mock_loop.called
            # Session should exist in the store
            session = await tracking_store.get_session(session_id)
            assert session is not None
            assert session.strategy_name == "noop"

    async def test_refuses_a_copy_that_kept_the_originals_name(
        self, settings: Settings, tracking_store: TrackingStore, tmp_path: Path
    ):
        """Sessions are stored and resumed by `name:`: started, this copy would run
        $777 now and the original's $5,000 after the next restart."""
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        body = "name: original\nharness: noop\nstrategy: x\ncapital_allocation:"
        (strategies_dir / "original.yml").write_text(f"{body} 5000\n")
        (strategies_dir / "copy.yml").write_text(f"{body} 777\n")
        manager = _make_manager(settings, tracking_store)
        with (
            patch("printer.core.strategy._strategies_dir", return_value=strategies_dir),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
            pytest.raises(ValueError, match=r"copy\.yml' has name 'original'"),
        ):
            await manager.start_strategy("copy")
        assert await tracking_store.get_active_session_ids() == []

    async def test_start_already_running_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.start_strategy("noop")
            with pytest.raises(ValueError, match="already running"):
                await manager.start_strategy("noop")

    async def test_concurrent_start_rejects_second(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Two concurrent start_strategy calls for the same name — second should fail."""
        manager = _make_manager(settings, tracking_store)

        started = asyncio.Event()

        async def _slow_loop(*args, **kwargs):
            started.set()
            shutdown = args[2]
            await shutdown.wait()

        with patch("printer.core.manager.run_strategy_loop", side_effect=_slow_loop):
            # Launch two starts concurrently
            task1 = asyncio.create_task(manager.start_strategy("noop"))
            task2 = asyncio.create_task(manager.start_strategy("noop"))

            results = await asyncio.gather(task1, task2, return_exceptions=True)

        # Exactly one should succeed, one should raise ValueError
        successes = [r for r in results if isinstance(r, str)]
        errors = [r for r in results if isinstance(r, ValueError)]
        assert len(successes) == 1
        assert len(errors) == 1
        assert "already running" in str(errors[0])

    async def test_start_nonexistent_strategy_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(FileNotFoundError):
            await manager.start_strategy("nonexistent_strategy_xyz")


class TestBrokerCredentialValidation:
    async def test_kalshi_strategy_without_kalshi_creds_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Starting a Kalshi strategy without Kalshi credentials should raise."""
        manager = _make_manager(settings, tracking_store)
        # Default settings have Alpaca credentials but not Kalshi
        with pytest.raises(ValueError, match="Kalshi credentials"):
            await manager.start_strategy("example-prediction-trader")

    async def test_kalshi_strategy_with_kalshi_creds_succeeds(self, tracking_store: TrackingStore):
        """Starting a Kalshi strategy with Kalshi credentials should work."""
        from tests.helpers import make_kalshi_settings

        kalshi_settings = make_kalshi_settings()
        manager = _make_manager(_signed_in(kalshi_settings), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("example-prediction-trader")
            assert session_id

    async def test_alpaca_strategy_without_alpaca_creds_raises(self, tracking_store: TrackingStore):
        """Starting an Alpaca strategy without Alpaca credentials should raise."""
        from tests.helpers import make_kalshi_settings

        kalshi_only = make_kalshi_settings()
        manager = _make_manager(kalshi_only, tracking_store)
        with pytest.raises(ValueError, match="Alpaca credentials"):
            await manager.start_strategy("noop")

    async def test_crypto_strategy_without_alpaca_creds_raises(self, tracking_store: TrackingStore):
        """Starting a crypto strategy without Alpaca credentials should raise."""
        from tests.helpers import make_kalshi_settings

        kalshi_only = make_kalshi_settings()
        manager = _make_manager(kalshi_only, tracking_store)
        with pytest.raises(ValueError, match="Alpaca credentials for crypto"):
            await manager.start_strategy("example-crypto-trader")

    async def test_crypto_strategy_with_alpaca_creds_succeeds(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Starting a crypto strategy with Alpaca credentials should work."""
        manager = _make_manager(_signed_in(settings), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("example-crypto-trader")
            assert session_id


_REFUSED_ALPACA = {
    BrokerName.ALPACA: (
        'Alpaca API error 401: {"message": "unauthorized."}\nAlpaca refused these keys.'
    )
}


class TestRefusedKeys:
    """Keys the broker refused at startup refuse a fresh start on that broker, with the
    broker's answer; a resume runs as before, so a broker that answers 401 by mistake at
    a deploy can't strand a live session."""

    async def test_a_fresh_start_on_that_broker_is_refused_with_the_answer(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store, refused_keys=_REFUSED_ALPACA)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("noop")
        assert str(refused.value) == (
            "Strategy 'noop' can't start. Alpaca API error 401: "
            '{"message": "unauthorized."} Alpaca refused these keys. Fix them in .env, then '
            "restart Printer."
        )
        assert await tracking_store.count_sessions() == 0

    async def test_a_resume_and_another_brokers_refusal_still_run(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "noop", "")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        resuming = _make_manager(settings, tracking_store, refused_keys=_REFUSED_ALPACA)
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await resuming.resume_session("s1") == "s1"
        await resuming.force_stop_all()

        starting = _make_manager(
            settings, tracking_store, refused_keys={BrokerName.KALSHI: "HTTP 401: refused"}
        )
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await starting.start_strategy("noop")
        await starting.force_stop_all()


class TestSignInRequired:
    """A fresh start needs its agent's harness signed in; a resume runs as before, so a
    boot never strands a session on a sign-in that has gone missing."""

    async def test_a_fresh_start_is_refused_without_one(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        # Confined, as in the container: no Claude Code login to fall back on.
        settings.enable_agent_sandbox()
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("example-crypto-trader")
        assert str(refused.value) == (
            "Strategy 'example-crypto-trader' can't start. Needs a sign-in for Claude "
            "(claude_agent_sdk): set ANTHROPIC_API_KEY in .env, or run uv run printer setup "
            "for a Claude subscription, then restart Printer."
        )
        assert manager.list_active() == []
        assert await tracking_store.count_sessions() == 0

    async def test_unconfined_claude_starts_on_the_cli_login(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A dev run keeps the operator's HOME, so Claude Code's own login may sign it
        in: with no answer from the CLI, this process can't tell, so it doesn't refuse."""
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await manager.start_strategy("example-crypto-trader")
        await manager.force_stop_all()

    async def test_unconfined_claude_is_refused_on_a_fresh_no_from_the_cli(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """The CLI says Claude Code isn't signed in. A refusal asks it again rather
        than trust a cached no, so a login made a moment ago is seen."""
        manager = _make_manager(settings, tracking_store)
        ask = AsyncMock(side_effect=[False, False, True])
        with (
            patch.object(manager.claude_code, "_ask", ask),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            assert (await manager.model_sign_ins()).get(AgentHarnessType.CLAUDE_AGENT_SDK) is None
            with pytest.raises(StartRefusedError) as refused:
                await manager.start_strategy("example-crypto-trader")
            assert str(refused.value) == (
                "Strategy 'example-crypto-trader' can't start. Needs a sign-in for Claude "
                "(claude_agent_sdk): set ANTHROPIC_API_KEY in .env, or run uv run printer "
                "setup for a Claude subscription, then restart Printer."
            )
            assert await manager.start_strategy("example-crypto-trader")
        assert ask.await_count == 3
        await manager.force_stop_all()

    async def test_a_model_free_strategy_needs_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await manager.start_strategy("noop")
        await manager.force_stop_all()

    @pytest.mark.parametrize("auto_resume", [True, False])
    async def test_a_resume_runs_without_one(
        self, settings: Settings, tracking_store: TrackingStore, auto_resume: bool
    ):
        sid = await seed_stopped_session(tracking_store, strategy="example-crypto-trader")
        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.resume_session(sid, auto_resume=auto_resume)
            assert [e.session_id for e in manager.list_active()] == [sid]
        await manager.force_stop_all()


class TestLiveAllocationRequired:
    """Live, a strategy runs only with a capital allocation: its own, its base's, or
    its overrides.live one."""

    _REFUSAL = (
        "Strategy 'bare' can't run. Live trading needs a capital allocation: set "
        "capital_allocation in the strategy file, or overrides.live.capital_allocation. "
        "Strategy files are cached on first read, so restart Printer after the edit (in "
        "Docker, rebuild the image)."
    )

    @pytest.fixture(autouse=True)
    def _strategies(self, tmp_path: Path) -> Iterator[None]:
        strategies_dir = tmp_path / "strategies"
        strategies_dir.mkdir()
        files = {
            "bare": "name: bare\nharness: noop\nstrategy: x\n",
            "funded": "name: funded\nharness: noop\nstrategy: x\ncapital_allocation: 1000\n",
            "variant": "name: variant\nextends: funded\n",
            "live-funded": (
                "name: live-funded\nharness: noop\nstrategy: x\n"
                "overrides:\n  live:\n    capital_allocation: 250\n"
            ),
        }
        for name, text in files.items():
            (strategies_dir / f"{name}.yml").write_text(text)
        with patch("printer.core.strategy._strategies_dir", return_value=strategies_dir):
            yield

    async def test_live_refuses_to_start_without_one(self, tracking_store: TrackingStore):
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.start_strategy("bare")
        assert str(refused.value) == self._REFUSAL
        assert manager.list_active() == []

    async def test_live_refuses_to_resume_without_one(self, tracking_store: TrackingStore):
        sid = await seed_stopped_session(tracking_store, strategy="bare")
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with pytest.raises(StartRefusedError):
            await manager.resume_session(sid)
        session = await tracking_store.get_session(sid)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

    @pytest.mark.parametrize(
        ("name", "allocation"), [("variant", Decimal("1000")), ("live-funded", Decimal("250"))]
    )
    async def test_live_runs_an_inherited_or_live_override_allocation(
        self, tracking_store: TrackingStore, name: str, allocation: Decimal
    ):
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock) as loop:
            await manager.start_strategy(name)
        assert loop.call_args.args[0].capital_allocation == allocation

    async def test_paper_runs_without_one(self, settings: Settings, tracking_store: TrackingStore):
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            assert await _make_manager(settings, tracking_store).start_strategy("bare")
        sid = await seed_stopped_session(tracking_store, strategy="bare")
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await _make_manager(settings, tracking_store).resume_session(sid) == sid

    async def test_boot_leaves_a_refused_session_stopped_and_pages(
        self, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("live", "bare", "noop", "")
        manager = _make_manager(make_settings(trading_mode=TradingMode.LIVE), tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"] == self._REFUSAL
        assert "exc_info" not in refused
        alerts.send_nowait.assert_called_once()
        body = alerts.send_nowait.call_args.args[2]
        assert body.startswith("bare (session live) is stopped")
        assert body.endswith(f"Reason: {self._REFUSAL}")
        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("live")
        assert session is not None
        assert session.status == SessionStatus.STOPPED


class TestStopSession:
    async def test_stop_by_session_id(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        # A strategy task that waits for its stop signal
        stop_requested = None

        async def _fake_loop(*args, **kwargs):
            nonlocal stop_requested
            stop_requested = args[2]  # the 3rd positional arg
            await stop_requested.wait()

        with patch("printer.core.manager.run_strategy_loop", side_effect=_fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.stop_session(session_id)
            assert result is True
            assert stop_requested is not None
            assert stop_requested.is_set()

    async def test_stop_sets_stopping_status(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """stop_session should immediately set DB status to STOPPING."""
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            await manager.stop_session(session_id)

            session = await tracking_store.get_session(session_id)
            assert session is not None
            assert session.status == SessionStatus.STOPPING

    async def test_stop_session_nonexistent(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        result = await manager.stop_session("nonexistent")
        assert result is False


class TestForceStopSession:
    async def test_force_stop_cancels_task(self, settings: Settings, tracking_store: TrackingStore):
        """force_stop_session should cancel the asyncio task."""
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.force_stop_session(session_id)
            assert result is True

    async def test_force_stop_nonexistent(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        result = await manager.force_stop_session("nonexistent")
        assert result is False

    async def test_force_stop_orphaned_stopping_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop marks an orphaned STOPPING session as STOPPED via DB fallback."""
        manager = _make_manager(settings, tracking_store)

        # Simulate session left in STOPPING after process crash (no in-memory task).
        session_id = "orphaned-stopping-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await tracking_store.mark_session_stopping(session_id)

        result = await manager.force_stop_session(session_id)
        assert result is True

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED
        assert session.ended_at is not None

    async def test_force_stop_orphaned_running_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop also works for orphaned RUNNING sessions."""
        manager = _make_manager(settings, tracking_store)

        session_id = "orphaned-running-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")

        result = await manager.force_stop_session(session_id)
        assert result is True

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

    async def test_orphaned_stop_is_labelled_in_the_lifecycle_log(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A session stopped from the DB is not the same event as a clean shutdown."""
        manager = _make_manager(settings, tracking_store)

        session_id = "orphaned-labelled-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await manager.force_stop_session(session_id)

        events = await tracking_store.get_session_lifecycle_events(session_id)
        assert [(e.event, e.reason) for e in events] == [
            (LifecycleEvent.STOPPED, StopReason.ORPHANED.value)
        ]

    async def test_force_stop_already_stopped_returns_false(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """force_stop returns False for an already-STOPPED session."""
        manager = _make_manager(settings, tracking_store)

        session_id = "already-stopped-001"
        await tracking_store.create_session(session_id, "noop", "claude-code", "opus")
        await tracking_store.complete_session(session_id, SessionStatus.STOPPED)

        result = await manager.force_stop_session(session_id)
        assert result is False


class TestResumeSession:
    async def test_resume_stopped_session(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        # Create and stop a session
        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("noop")
            # Wait for task to complete (it returns immediately since mock is AsyncMock)
            await asyncio.sleep(0.05)

        # Mark session as stopped
        await tracking_store.complete_session(session_id, SessionStatus.STOPPED)

        with patch(
            "printer.core.manager.resume_strategy_loop", new_callable=AsyncMock
        ) as mock_resume:
            resumed_id = await manager.resume_session(session_id)
            assert resumed_id == session_id
            assert mock_resume.called

    async def test_resume_nonexistent_session_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(ValueError, match="not found"):
            await manager.resume_session("nonexistent")

    async def test_resume_without_its_strategy_file_is_refused_with_the_reason(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Refused like any other start, so the dashboard shows why, not a bare 500."""
        await tracking_store.create_session("s1", "retired", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.resume_session("s1")
        assert str(refused.value) == "Strategy 'retired' can't run. Its strategy file wasn't found."

    @pytest.mark.parametrize(
        ("chain", "says"),
        [
            ([], "extends 'gone-base', which wasn't found"),
            (["variant"], "extends 'variant', which extends 'gone-base', which wasn't found"),
            (
                ["variant", "example-middle"],
                (
                    "extends 'variant', which extends 'example-middle', which extends "
                    "'gone-base', which wasn't found"
                ),
            ),
        ],
    )
    async def test_resume_names_a_missing_base_down_its_chain(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        chain: list[str],
        says: str,
    ):
        """Its own file is there: the refusal says which file it extends and how that
        leads to the one missing."""
        files = ["example-child", *chain, "gone-base"]
        for name, base in itertools.pairwise(files):
            (tmp_path / f"{name}.yml").write_text(f"name: {name}\nextends: {base}\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-child", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        manager = _make_manager(settings, tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.resume_session("s1")
        assert str(refused.value) == f"Strategy file 'example-child.yml' {says}"

    async def test_boot_refuses_a_strategy_file_that_doesnt_load(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A refusal with the reason on one line, as for a missing file: no traceback,
        no exception type in the alert."""
        (tmp_path / "example-broken.yml").write_text("name: example-broken\nmodel: @x\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-broken", "noop", "")
        manager = _make_manager(settings, tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        reason = (
            "Strategy file 'example-broken.yml' has invalid YAML at line 2, column 8: "
            "found character '@' that cannot start any token"
        )
        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"] == reason
        assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
        assert alerts.send_nowait.call_args.args[2].endswith(f"\nReason: {reason}")

    @pytest.mark.parametrize("at_boot", [False, True], ids=["resume", "boot"])
    async def test_an_unknown_field_is_refused_until_fixed(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        at_boot: bool,
    ):
        """Likeliest after an upgrade (a field the strategy no longer takes): one line,
        no traceback, and the session stays stopped until its file is fixed."""
        good = "name: example-schema\nharness: noop\nstrategy: Example mandate.\n"
        (tmp_path / "example-schema.yml").write_text(good + "favourite_colour: blue\n")
        monkeypatch.setattr("printer.core.strategy._strategies_dir", lambda: tmp_path)
        await tracking_store.create_session("s1", "example-schema", "noop", "")
        manager = _make_manager(settings, tracking_store)
        reason = (
            "Strategy file 'example-schema.yml' sets favourite_colour, but the strategy "
            "schema has no such field"
        )

        if at_boot:
            with structlog.testing.capture_logs() as logs:
                alerts = await _boot(manager, tracking_store)
            [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
            assert refused["reason"] == reason
            assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
            alerts.send_nowait.assert_called_once()
            assert alerts.send_nowait.call_args.args[2].endswith(f"\nReason: {reason}")
        else:
            await tracking_store.complete_session("s1", SessionStatus.STOPPED)
            with pytest.raises(StartRefusedError) as refused_error:
                await manager.resume_session("s1")
            assert str(refused_error.value) == reason

        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("s1")
        assert session is not None and session.status == SessionStatus.STOPPED

        (tmp_path / "example-schema.yml").write_text(good)
        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            assert await manager.resume_session("s1") == "s1"

    async def test_boot_refuses_a_stored_name_outside_the_allowlist(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Stored before names were limited: a refusal like any unstartable session's,
        not a crash with a traceback."""
        await tracking_store.create_session("s1", "Example Old.v1", "noop", "")
        manager = _make_manager(settings, tracking_store)

        with structlog.testing.capture_logs() as logs:
            alerts = await _boot(manager, tracking_store)

        [refused] = [e for e in logs if e["event"] == "session_auto_resume_refused"]
        assert refused["reason"].startswith("Invalid strategy name: 'Example Old.v1'.")
        assert not [e for e in logs if e["event"] == "session_auto_resume_failed"]
        alerts.send_nowait.assert_called_once()
        assert await tracking_store.get_active_session_ids() == []
        session = await tracking_store.get_session("s1")
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_resume_running_session_raises(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

        # Session is still running (not stopped)
        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status != SessionStatus.STOPPED

        with pytest.raises(ValueError, match="not stopped"):
            await manager.resume_session(session_id)


class TestWakeSession:
    async def test_wake_sets_event(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            session_id = await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            result = await manager.wake_session(session_id)
            assert result is True

            # Verify the wake event is set
            entry = manager._entries.get("noop")
            assert entry is not None
            assert entry.wake.is_set()

            # Clean up
            await manager.stop_all(timeout=5.0)

    async def test_wake_nonexistent_returns_false(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        result = await manager.wake_session("nonexistent")
        assert result is False


class TestStopAll:
    async def test_stop_all(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", side_effect=fake_loop):
            await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            active = manager.list_active()
            assert len(active) == 1

            assert await manager.stop_all(timeout=5.0) is True
            active = manager.list_active()
            assert len(active) == 0

    async def test_stop_all_times_out_and_leaves_entries_for_force_stop(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A strategy runs its current cycle to completion, so a deploy landing
        mid-cycle can't drain. stop_all must return at the deadline and keep the
        entries — clearing them would leave force_stop_all nothing to cancel."""
        cleanup = 1.0

        async def unstoppable_loop(*args: object, **kwargs: object) -> None:
            # Mirrors the orchestrator: ignores the shutdown event mid-cycle, and
            # its finally is shielded, so cancelling is not instant. Without that
            # the timing assertion below cannot tell the two implementations apart.
            try:
                await asyncio.sleep(300)
            except asyncio.CancelledError:
                await asyncio.shield(asyncio.sleep(cleanup))
                raise

        manager = _make_manager(settings, tracking_store)
        with patch("printer.core.manager.run_strategy_loop", side_effect=unstoppable_loop):
            await manager.start_strategy("noop")
            await asyncio.sleep(0.05)

            started = time.monotonic()
            assert await manager.stop_all(timeout=0.2) is False
            elapsed = time.monotonic() - started

            # wait_for would cancel at the deadline and then await that teardown,
            # returning at ~0.2 + cleanup and spending budget the caller needs.
            assert elapsed < cleanup, f"stop_all overran its timeout: {elapsed:.2f}s"
            assert len(manager.list_active()) == 1

            await manager.force_stop_all()
            assert len(manager.list_active()) == 0

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_shutdown_budget_fits_the_docker_grace_period(self, compose: str):
        """Overrunning stop_grace_period is a SIGKILL, not a timeout — pin the
        budget against the compose files. Each term is read from where it lives;
        a copy here would keep passing after someone edited the real one."""
        from printer.core.manager import _FORCE_STOP_SECONDS
        from printer.dashboard.web import _GRACEFUL_STOP_SECONDS, HTTP_DRAIN_SECONDS
        from printer.support.alerts import _CLOSE_DRAIN_SECONDS
        from printer.tracking._base import _DETACHED_DRAIN_SECONDS

        text = (PROJECT_ROOT / compose).read_text()
        match = re.search(r"stop_grace_period:\s*(\d+)s", text)
        assert match is not None, f"stop_grace_period missing from {compose}"
        grace = float(match.group(1))
        # Not enforced anywhere — manager.shutdown/mcp_host.stop are unbounded,
        # so this reserves room rather than guaranteeing it. The bounded alert
        # and store close() drains come out of it.
        tail_allowance = 5.0
        drains = _CLOSE_DRAIN_SECONDS + _DETACHED_DRAIN_SECONDS
        assert drains < tail_allowance, f"close() drains {drains}s eat the whole tail allowance"
        budget = HTTP_DRAIN_SECONDS + _GRACEFUL_STOP_SECONDS + _FORCE_STOP_SECONDS + tail_allowance
        assert budget <= grace, f"{compose}: shutdown budget {budget}s exceeds grace {grace}s"

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_compose_runs_an_init(self, compose: str):
        """Chrome's zygote and crashpad helpers outlive every browser teardown; with
        the app as PID 1 nothing reaps them and they pile up as zombies."""
        assert re.search(r"^\s+init:\s*true\b", (PROJECT_ROOT / compose).read_text(), re.M)

    @pytest.mark.parametrize("compose", _COMPOSE_FILES)
    def test_compose_keeps_only_the_root_caps_in_use(self, compose: str):
        """Without KILL, docker-init can't forward a stop to the server, a different
        uid: it exits at once and the server dies without shutting down."""
        service = yaml.safe_load((PROJECT_ROOT / compose).read_text())["services"]["printer"]

        assert service["cap_drop"] == ["ALL"]
        assert sorted(service["cap_add"]) == ["DAC_OVERRIDE", "KILL", "SETGID", "SETUID"]
        assert service["security_opt"] == ["no-new-privileges:true"]

    async def test_shutdown_closes_the_embedding_gate(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr("printer.agents.sleep.relevance._load_model", lambda: object())
        manager = _make_manager(settings, tracking_store)
        assert await manager.embedding_gate.warmup()

        await manager.shutdown()

        with pytest.raises(RuntimeError, match="shutdown"):
            await manager.embedding_gate.classify_batch(["x"], query="q")


class TestBootSweep:
    """What the dashboard lifespan does with the sessions the last process left."""

    async def test_boot_after_kill_alerts_once(self, tracking_store: TrackingStore):
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("killed", "noop", "claude_agent_sdk", "opus")
        alerts = Mock(spec=AlertManager)

        assert await _sweep_on_boot(tracking_store, alerts) == ["killed"]

        alerts.send_nowait.assert_called_once()
        assert alerts.send_nowait.call_args[0][0] is AlertEvent.UNCLEAN_RESTART
        assert alerts.send_nowait.call_args[0][2].startswith("1 session was mid-run")
        assert alerts.send_nowait.call_args.kwargs["severity"] == "critical"

    async def test_boot_after_clean_shutdown_is_quiet(self, tracking_store: TrackingStore):
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("deployed", "noop", "claude_agent_sdk", "opus")
        # Graceful shutdown: flag first, then stop.
        await tracking_store.mark_sessions_for_restart(["deployed"])
        await tracking_store.complete_session("deployed", SessionStatus.STOPPED)
        alerts = Mock(spec=AlertManager)

        assert await _sweep_on_boot(tracking_store, alerts) == ["deployed"]
        alerts.send_nowait.assert_not_called()

    async def test_boot_after_a_shutdown_killed_mid_stop_is_quiet(
        self, tracking_store: TrackingStore
    ):
        """The flags landed before the grace expired: still running/sleeping, but a deploy."""
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("running", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sleeping", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sleeping",
        )
        await tracking_store.set_next_wake_at(
            "sleeping", cycle_id, datetime.now(UTC) + timedelta(hours=1)
        )
        await tracking_store.mark_sessions_for_restart(["running", "sleeping"])
        alerts = Mock(spec=AlertManager)

        assert sorted(await _sweep_on_boot(tracking_store, alerts)) == ["running", "sleeping"]
        alerts.send_nowait.assert_not_called()

    async def test_crash_between_sweep_and_resume_keeps_sessions_resumable(
        self, tracking_store: TrackingStore
    ):
        """A bad build that dies in startup after the sweep must not orphan the fleet."""
        from printer.dashboard.web import _sweep_on_boot

        await tracking_store.create_session("killed", "noop", "claude_agent_sdk", "opus")
        await _sweep_on_boot(tracking_store, Mock(spec=AlertManager))
        # ...the process dies here, before the resume loop...
        alerts = Mock(spec=AlertManager)
        assert await _sweep_on_boot(tracking_store, alerts) == ["killed"]
        alerts.send_nowait.assert_not_called()

    async def test_failed_auto_resume_clears_restart_flag_and_pages(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A resume that raises isn't retried every boot, nor counted as live capital."""
        await tracking_store.create_session("gone", "no-such-strategy", "claude_agent_sdk", "opus")

        alerts = await _boot(_make_manager(settings, tracking_store), tracking_store)

        assert await tracking_store.get_active_session_ids() == []
        alerts.send_nowait.assert_called_once()
        event, title, _ = alerts.send_nowait.call_args.args
        assert (event, title) == (AlertEvent.SESSION_NOT_RESUMED, "Session Not Resumed")
        assert alerts.send_nowait.call_args.kwargs == {
            "severity": "critical",
            "session_id": "gone",
            "strategy": "no-such-strategy",
        }

    async def test_a_bugs_value_error_keeps_its_traceback(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        manager = _make_manager(settings, tracking_store)

        with (
            patch.object(manager, "resume_session", AsyncMock(side_effect=ValueError("bug"))),
            structlog.testing.capture_logs() as logs,
        ):
            alerts = await _boot(manager, tracking_store)

        [failed] = [e for e in logs if e["event"] == "session_auto_resume_failed"]
        assert failed["exc_info"] is True
        assert alerts.send_nowait.call_args.args[2] == (
            "noop (session s1) is stopped, its positions and open orders unmanaged. Resume it "
            "by hand once fixed: a restart alone won't bring it back.\nReason: ValueError: bug"
        )

    async def test_resumed_session_sends_no_alert(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.resume_strategy_loop", new_callable=AsyncMock):
            alerts = await _boot(manager, tracking_store)

        assert [e.session_id for e in manager.list_active()] == ["s1"]
        alerts.send_nowait.assert_not_called()

    async def test_boot_log_names_the_trading_mode_and_restricted_symbols(self):
        """A deploy's trading mode and compliance block are checkable at boot,
        before any cycle runs."""
        from printer.dashboard.web import _lifespan, create_app
        from tests.helpers import make_settings

        settings = make_settings(
            trading_mode=TradingMode.LIVE,
            portfolio_risk=PortfolioRiskLimits(restricted_symbols=["ACME"]),
        )
        app = create_app(manager=Mock(spec=StrategyManager), settings=settings)
        with (
            patch("printer.dashboard.web.TrackingStore.create", side_effect=RuntimeError("stop")),
            structlog.testing.capture_logs() as logs,
            pytest.raises(RuntimeError, match="stop"),
        ):
            async with _lifespan(app):
                pass

        [boot] = [e for e in logs if e["event"] == "printer_starting"]
        assert boot["trading_mode"] == "live"
        assert boot["restricted_symbols"] == ["ACME"]

    @pytest.fixture
    async def opened(self, tmp_path: Path) -> AsyncIterator[list[TrackingStore]]:
        """The stores the lifespan opens, on a file of this test's. Each is closed at
        teardown: its connection thread isn't a daemon, so one left open would hang
        the test run."""
        stores: list[TrackingStore] = []
        create = TrackingStore.create

        async def create_here(*, build_sha: str = "") -> TrackingStore:
            stores.append(await create(tmp_path / "printer.db", build_sha=build_sha))
            return stores[-1]

        with patch("printer.dashboard.web.TrackingStore.create", create_here):
            yield stores
        for store in stores:
            await store.close()

    @staticmethod
    def _host() -> Mock:
        """An MCP host whose start succeeds."""
        from starlette.applications import Starlette

        host = Mock(registry=Mock(), market_data={}, http_app=Starlette())
        host.start, host.stop = AsyncMock(), AsyncMock()
        return host

    @staticmethod
    def _manager() -> Mock:
        return Mock(
            spec=StrategyManager,
            alert_manager=Mock(spec=AlertManager),
            credentials={},
            openai_auth=Mock(),
            documents=Mock(),
            ocr_engine=None,
        )

    async def test_a_failed_startup_closes_the_store_and_raises_its_error(
        self, opened: list[TrackingStore]
    ):
        """Left open, the store's connection thread keeps a failed boot's process alive."""
        from printer.dashboard.web import _lifespan, create_app

        manager = self._manager()
        app = create_app(manager=manager, settings=make_settings())
        bad_key = ValueError("Unable to load PEM file")
        with (
            patch("printer.mcp.host.McpHost.start", AsyncMock(side_effect=bad_key)),
            pytest.raises(ValueError) as raised,
        ):
            async with _lifespan(app):
                pass

        assert raised.value is bad_key
        [store] = opened
        assert store._conn._connection is None
        manager.shutdown.assert_not_awaited()

    async def test_a_startup_failing_after_the_loops_start_stops_everything(
        self, opened: list[TrackingStore]
    ):
        from printer.dashboard.web import _lifespan, create_app

        host = self._host()
        manager = self._manager()
        manager.list_active.return_value = []
        app = create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=host),
            patch("printer.dashboard.web._auto_resume", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            async with _lifespan(app):
                pass

        [store] = opened
        assert store._conn._connection is None
        manager.start.assert_called_once()
        manager.stop_all.assert_awaited_once()
        manager.shutdown.assert_awaited_once()
        host.stop.assert_awaited_once()

    async def test_a_startup_failing_after_a_resume_keeps_its_restart_flag(
        self, opened: list[TrackingStore]
    ):
        """The resumed session reopens during stop_all, after the cleanup marked it,
        and reopening clears the flag: unmarked, the next boot wouldn't resume it."""
        from printer.dashboard import web

        before = await TrackingStore.create()  # the fixture's file, which the boot opens
        await before.create_session("s1", "noop", "noop", "")  # left live by a crash
        await before.close()
        host = self._host()
        manager = self._manager()
        first_step = asyncio.Event()
        sessions: list[asyncio.Task[object]] = []
        entries: list[SimpleNamespace] = []

        async def run_session(sid: str) -> None:
            await first_step.wait()
            await opened[1].reopen_session(sid, harness="noop", model="")

        async def resume(sid: str, *, auto_resume: bool) -> str:
            sessions.append(asyncio.create_task(run_session(sid)))
            entries.append(SimpleNamespace(session_id=sid, stop_requested=asyncio.Event()))
            return sid

        async def stop_all(*, timeout: float) -> bool:
            first_step.set()
            await asyncio.gather(*sessions)
            return True

        manager.resume_session.side_effect = resume
        manager.list_active.side_effect = lambda: entries
        manager.stop_all.side_effect = stop_all
        auto_resume = web._auto_resume

        async def resume_then_fail(*args: Any) -> None:
            await auto_resume(*args)
            raise RuntimeError("after the resumes")

        app = web.create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=host),
            patch("printer.dashboard.web._auto_resume", resume_then_fail),
            pytest.raises(RuntimeError, match="after the resumes"),
        ):
            async with web._lifespan(app):
                pass

        after = await TrackingStore.create()
        assert await after.get_active_session_ids() == ["s1"]

    async def test_a_normal_shutdown_marks_the_sessions_once(self, opened: list[TrackingStore]):
        """The ops monitor reads the log: a normal shutdown logs one mark, as before."""
        from printer.dashboard.web import _lifespan, create_app

        manager = self._manager()
        live = SimpleNamespace(session_id="s1", stop_requested=asyncio.Event())
        manager.list_active.return_value = [live]
        app = create_app(manager=manager, settings=make_settings())
        with (
            patch("printer.mcp.host.McpHost", return_value=self._host()),
            structlog.testing.capture_logs() as logs,
        ):
            async with _lifespan(app):
                pass

        marks = [e for e in logs if e["event"] == "sessions_marked_for_restart"]
        assert [e["count"] for e in marks] == [1]


class TestBackupLoop:
    async def test_backup_loop_sweeps_partials_at_start(
        self, settings: Settings, tracking_store: TrackingStore, tmp_path: Path
    ):
        """A kill mid-backup leaves a partial copy as large as the database; the next
        boot reclaims it, not the next successful backup an interval later."""
        backups = tmp_path / "backups"
        backups.mkdir()
        orphan = backups / "printer-20260101T000000Z.db.part"
        orphan.write_bytes(b"half a copy")
        manager = _make_manager(settings, tracking_store)
        run_backup = Mock()
        with (
            patch("printer.support.paths.DB_PATH", tmp_path / "printer.db"),
            patch("printer.support.backup.run_backup", run_backup),
        ):
            manager._start_backup_loop()
            for _ in range(200):
                if not orphan.exists():
                    break
                await asyncio.sleep(0.01)
            await manager._backup_loop.stop()

        assert not orphan.exists()
        run_backup.assert_not_called()

    async def test_a_failed_backup_leaves_loop_deaths_their_own_alerts(
        self, tracking_store: TrackingStore, tmp_path: Path
    ):
        """A failed backup, then two loops dying within its cooldown: all three page."""
        from pydantic import SecretStr

        settings = make_settings(
            alert_webhook_url=SecretStr("https://hooks.slack.com/services/T/B/X"),
            db_backup_interval_hours=1e-6,
        )
        manager = _make_manager(settings, tracking_store)
        dispatch = AsyncMock()

        async def dies() -> None:
            raise RuntimeError("boom")

        with (
            patch("printer.support.paths.DB_PATH", tmp_path / "printer.db"),
            patch("printer.support.backup.run_backup", side_effect=OSError("disk I/O error")),
            patch.object(manager.alert_manager, "_dispatch", dispatch),
        ):
            manager._start_backup_loop()
            for _ in range(200):
                if dispatch.called:
                    break
                await asyncio.sleep(0.01)
            await manager._backup_loop.stop()
            for loop, name in ((manager._snapshot_loop, "a"), (manager._ops_loop, "b")):
                loop.start(dies(), name=name)
                assert loop._task is not None
                with contextlib.suppress(RuntimeError):
                    await loop._task
            await manager.alert_manager.close()

        titles = [c.args[0] for c in dispatch.call_args_list if c.args[0] != "Disk space low"]
        assert titles == [
            "Database backup failed",
            "Background task crashed: a",
            "Background task crashed: b",
        ]


# ── Reconciliation alarm, replayed over broker failures ──────────────────────

_ALL_ALPACA_CALLS = frozenset(
    {"get_orders_since", "get_order", "get_positions", "get_income_activities"}
)
_ALL_KALSHI_CALLS = frozenset({"get_orders", "get_positions"})
# The manager loop's wait between passes while sessions run, in seconds.
_PASS_GAP = 5.0
# A Kalshi trade that fills mid-outage. All dates and times here are illustrative.
_KALSHI_PRINT = datetime(2026, 3, 5, 21, 0, tzinfo=UTC)


def _t(month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, month, day, hour, minute, second, tzinfo=UTC)


@dataclass(frozen=True)
class _Fault:
    """A broker failure: calls to *methods* inside [start, end)
    raise *error* after *cost* seconds (the client's retries included) — the first
    *times* such calls, or all of them when None."""

    broker: BrokerName
    methods: frozenset[str]
    start: datetime
    end: datetime
    error: Callable[[], Exception]
    cost: float
    times: int | None = None


@dataclass(frozen=True)
class _Replay:
    start: datetime
    end: datetime
    faults: tuple[_Fault, ...]
    # Kalshi's read replica lags a new order: the batch omits it and a direct read 404s.
    kalshi_order_listed_at: datetime | None = None
    # Without a resting order, only full passes reach Kalshi.
    kalshi_resting: bool = True


# Four broker failures, from one failed batch to a two-hour outage.
_ONE_FAILED_BATCH = _Replay(
    _t(3, 1, 15, 0),
    _t(3, 1, 15, 15),
    (
        _Fault(
            BrokerName.ALPACA,
            frozenset({"get_orders_since"}),
            _t(3, 1, 15, 5),
            _t(3, 1, 15, 6),
            lambda: AlpacaAPIError(500, "internal server error"),
            cost=6,
            times=1,
        ),
    ),
)
# About 30 s of refused connections. Each fails fast: two retry backoffs, ~3.4 s.
_HALF_A_MINUTE_OF_CONNECT_ERRORS = _Replay(
    _t(3, 2, 3, 0),
    _t(3, 2, 3, 15),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 2, 3, 5),
            _t(3, 2, 3, 5, 30),
            lambda: httpx.ConnectError("All connection attempts failed"),
            cost=3.4,
        ),
    ),
)
# The same blip for a minute, past the 5-pass threshold.
_ONE_MINUTE_OF_CONNECT_ERRORS = replace(
    _HALF_A_MINUTE_OF_CONNECT_ERRORS,
    faults=(replace(_HALF_A_MINUTE_OF_CONNECT_ERRORS.faults[0], end=_t(3, 2, 3, 6)),),
)
_ONE_FAILED_KALSHI_POSITIONS_READ = _Replay(
    _t(3, 3, 14, 0),
    _t(3, 3, 14, 15),
    (
        _Fault(
            BrokerName.KALSHI,
            frozenset({"get_positions"}),
            _t(3, 3, 14, 0),
            _t(3, 3, 14, 15),
            lambda: KalshiAPIError(500, "internal error"),
            cost=2,
            times=1,
        ),
    ),
    kalshi_order_listed_at=_t(3, 3, 14, 2),
)
# Every Alpaca call fails from 19:10 to 21:25: 503s, then connect timeouts
# (3 attempts x ~30 s) from 19:18. Kalshi stays up.
_ALPACA_OUTAGE = _Replay(
    _t(3, 5, 19, 5),
    _t(3, 5, 21, 45),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 5, 19, 10),
            _t(3, 5, 19, 18),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        ),
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 5, 19, 18),
            _t(3, 5, 21, 25),
            lambda: httpx.ConnectTimeout(""),
            cost=93,
        ),
    ),
)
# An idle Kalshi fails one full pass, then a 45 s Alpaca blip straddles the next:
# neither is an outage.
_KALSHI_FAILURE_THEN_ALPACA_BLIP = _Replay(
    _t(3, 4, 21, 55),
    _t(3, 4, 22, 15),
    (
        _Fault(
            BrokerName.KALSHI,
            frozenset({"get_positions"}),
            _t(3, 4, 21, 55),
            _t(3, 4, 21, 55, 10),
            lambda: KalshiAPIError(500, "internal error"),
            cost=2,
            times=1,
        ),
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 4, 21, 59, 45),
            _t(3, 4, 22, 0, 30),
            lambda: httpx.ConnectError("All connection attempts failed"),
            cost=3.4,
        ),
    ),
    kalshi_resting=False,
)
_TWO_ALPACA_OUTAGES_AN_HOUR_APART = _Replay(
    _t(3, 4, 19, 5),
    _t(3, 4, 20, 35),
    tuple(
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            start,
            start + timedelta(minutes=15),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        )
        for start in (_t(3, 4, 19, 10), _t(3, 4, 20, 10))
    ),
)
# Kalshi goes down ten minutes into an Alpaca outage.
_KALSHI_DOWN_DURING_ALPACA_OUTAGE = _Replay(
    _t(3, 4, 19, 5),
    _t(3, 4, 19, 50),
    (
        _Fault(
            BrokerName.ALPACA,
            _ALL_ALPACA_CALLS,
            _t(3, 4, 19, 10),
            _t(3, 4, 19, 40),
            lambda: AlpacaAPIError(503, "service temporary unavailable"),
            cost=26,
        ),
        _Fault(
            BrokerName.KALSHI,
            _ALL_KALSHI_CALLS,
            _t(3, 4, 19, 20),
            _t(3, 4, 19, 40),
            lambda: KalshiAPIError(503, "service unavailable"),
            cost=5,
        ),
    ),
)


async def _drive_reconcile_loop(
    manager: StrategyManager,
    monkeypatch: pytest.MonkeyPatch,
    clock: ManualClock,
    one_pass: Callable[..., Awaitable[frozenset[BrokerName]]],
    on_alert: Callable[..., None],
) -> None:
    """Run the manager's reconcile loop on *clock* with no real wait between passes,
    *one_pass* standing in for run_reconciliation, until it sets the loop's shutdown."""
    monkeypatch.setattr(
        "printer.core.manager.time", SimpleNamespace(monotonic=lambda: clock.now.timestamp())
    )
    manager.alert_manager = Mock(spec=AlertManager)
    manager.alert_manager.send_nowait.side_effect = on_alert
    monkeypatch.setattr("printer.core.reconciliation.run_reconciliation", one_pass)
    monkeypatch.setattr("printer.core.manager._RECONCILIATION_INTERVAL", 0)
    monkeypatch.setattr("printer.core.manager._RECONCILIATION_INTERVAL_IDLE", 0)
    await asyncio.wait_for(manager._shared_reconciliation_loop(), timeout=60)


class _Alert(NamedTuple):
    at: datetime
    title: str
    body: str
    scope: str | None


@dataclass
class _ReplayResult:
    alerts: list[_Alert]
    failed_passes: int = 0
    faulted_calls: int = 0
    kalshi_booked_at: datetime | None = None


async def _run_replay(
    store: TrackingStore,
    monkeypatch: pytest.MonkeyPatch,
    replay: _Replay,
    *,
    alpaca_symbols: tuple[str, ...] = ("SYMA", "SYMB", "SYMC", "SYMD", "SYME"),
) -> tuple[_ReplayResult, AsyncMock]:
    """Run the real reconcile loop over *replay* on a virtual clock, against fake
    brokers: an equity session with a resting order per *alpaca_symbols*, a Kalshi
    session with one unless the replay leaves it idle."""
    from printer.core import reconciliation

    clock = ManualClock(replay.start)
    result = _ReplayResult(alerts=[])
    await store.create_session("sess-stocks", "stocks", "noop", "m", MarketType.STOCKS)
    await store.create_session("sess-kalshi", "kalshi", "noop", "m", MarketType.PREDICTION)
    resting: list[Order] = []
    for i, symbol in enumerate(alpaca_symbols):
        await store.record_session_order(
            f"alp-{i}", f"ptr-sess-sto-{i}", "sess-stocks", "stocks", symbol, "buy", Decimal("10")
        )
        resting.append(
            Order(
                id=f"alp-{i}",
                client_order_id=f"ptr-sess-sto-{i}",
                symbol=symbol,
                qty=Decimal("10"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.GTC,
                status=OrderStatus.NEW,
            )
        )
    if replay.kalshi_resting:
        await store.record_session_order(
            "kal-1",
            "ptr-sess-kal-1",
            "sess-kalshi",
            "kalshi",
            "KXEXAMPLE:yes",
            "buy",
            Decimal("10"),
        )

    def kalshi_order() -> list[ContractOrder]:
        if replay.kalshi_order_listed_at and clock.now < replay.kalshi_order_listed_at:
            return []
        printed = clock.now >= _KALSHI_PRINT
        return [
            ContractOrder(
                order_id="kal-1",
                ticker="KXEXAMPLE",
                outcome_side=ContractSide.YES,
                status=ContractOrderStatus.EXECUTED if printed else ContractOrderStatus.RESTING,
                count=Decimal("10"),
                filled_count=Decimal("10") if printed else Decimal("0"),
                taker_fill_cost=Decimal("4.50") if printed else Decimal("0"),
                client_order_id="ptr-sess-kal-1",
            )
        ]

    def kalshi_positions() -> list[ContractPosition]:
        if clock.now < _KALSHI_PRINT:
            return []
        return [ContractPosition(ticker="KXEXAMPLE", yes_count=Decimal("10"))]

    def read_lag_404() -> None:
        raise KalshiAPIError(404, '{"error":{"code":"not_found"}}')

    hits = [0] * len(replay.faults)

    def scripted(broker: BrokerName, method: str, healthy: Callable[[], object]) -> object:
        async def call(*_a: object, **_k: object) -> object:
            for i, fault in enumerate(replay.faults):
                if (
                    fault.broker == broker
                    and method in fault.methods
                    and fault.start <= clock.now < fault.end
                    and hits[i] != fault.times
                ):
                    hits[i] += 1
                    result.faulted_calls += 1
                    clock.advance(fault.cost)
                    raise fault.error()
            return healthy()

        return call

    manager = _make_manager(make_settings(), store)
    alpaca = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
    kalshi = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.KALSHI])
    a, k = BrokerName.ALPACA, BrokerName.KALSHI
    alpaca.get_orders_since.side_effect = scripted(a, "get_orders_since", lambda: resting)
    alpaca.get_order.side_effect = scripted(a, "get_order", lambda: pytest.fail("per-order"))
    alpaca.get_positions.side_effect = scripted(a, "get_positions", list)
    alpaca.get_income_activities.side_effect = scripted(a, "get_income_activities", list)
    kalshi.get_orders.side_effect = scripted(k, "get_orders", kalshi_order)
    kalshi.get_order.side_effect = scripted(k, "get_order", read_lag_404)
    kalshi.get_positions.side_effect = scripted(k, "get_positions", kalshi_positions)
    kalshi.get_markets_by_tickers.side_effect = scripted(k, "get_markets_by_tickers", dict)

    real_pass = reconciliation.run_reconciliation

    async def one_pass(*args: Any, **kwargs: Any) -> frozenset[BrokerName]:
        clock.advance(_PASS_GAP)
        try:
            return await real_pass(*args, **kwargs)
        except Exception:
            result.failed_passes += 1
            raise
        finally:
            row = await store.get_session_order("kal-1")
            if result.kalshi_booked_at is None and row is not None and row.filled_qty:
                result.kalshi_booked_at = clock.now
            if clock.now >= replay.end:
                manager._reconcile_loop.shutdown.set()

    await _drive_reconcile_loop(
        manager,
        monkeypatch,
        clock,
        one_pass,
        lambda _event, title, body, **kw: result.alerts.append(
            _Alert(clock.now, title, body, kw.get("cooldown_scope"))
        ),
    )
    return result, alpaca


class TestReconciliationAlarmReplay:
    """A two-hour Alpaca outage pages once; the short blips don't."""

    @pytest.mark.parametrize(
        ("replay", "failed_passes"),
        [
            pytest.param(_ONE_FAILED_BATCH, 1, id="one-failed-batch"),
            pytest.param(_HALF_A_MINUTE_OF_CONNECT_ERRORS, 4, id="half-a-minute-of-connect-errors"),
            pytest.param(
                _ONE_FAILED_KALSHI_POSITIONS_READ, 1, id="one-failed-kalshi-positions-read"
            ),
            pytest.param(_ONE_MINUTE_OF_CONNECT_ERRORS, 8, id="one-minute-of-connect-errors"),
            pytest.param(_KALSHI_FAILURE_THEN_ALPACA_BLIP, 7, id="kalshi-failure-then-alpaca-blip"),
        ],
    )
    async def test_a_blip_does_not_page(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        replay: _Replay,
        failed_passes: int,
    ) -> None:
        result, _ = await _run_replay(tracking_store, monkeypatch, replay)

        assert result.failed_passes == failed_passes
        assert result.alerts == []

    async def test_an_alpaca_outage_pages_once_and_kalshi_keeps_booking(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, alpaca = await _run_replay(tracking_store, monkeypatch, _ALPACA_OUTAGE)

        [alert] = result.alerts
        assert (alert.title, alert.scope) == ("Reconciliation Failing", BrokerName.ALPACA)
        # Five minutes of failing passes (~26 s each plus the loop's waits), inside
        # the 503 phase.
        assert _t(3, 5, 19, 15) <= alert.at <= _t(3, 5, 19, 17)
        assert alert.body == (
            "Alpaca: 11 failing passes in a row over 5m\n"
            "Latest: Alpaca API error 503: service temporary unavailable"
        )
        # Fail-fast: one Alpaca call per failing pass, never a fetch per resting order.
        assert result.faulted_calls == result.failed_passes
        alpaca.get_order.assert_not_awaited()
        # Kalshi books its mid-outage fill within a pass or two, not after the outage.
        assert result.kalshi_booked_at is not None
        assert result.kalshi_booked_at - _KALSHI_PRINT < timedelta(minutes=2)

    async def test_an_outage_pages_with_no_resting_orders_on_the_broker(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With nothing resting at Alpaca only full passes reach it; the fast passes
        between them, Kalshi's alone, leave the streak running."""
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _ALPACA_OUTAGE, alpaca_symbols=()
        )

        [alert] = result.alerts
        assert alert.title == "Reconciliation Failing"
        # Five full passes, 5 min apart.
        assert _t(3, 5, 19, 30) <= alert.at <= _t(3, 5, 19, 40)

    async def test_two_outages_an_hour_apart_page_twice(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _TWO_ALPACA_OUTAGES_AN_HOUR_APART
        )

        [first, second] = [alert.at for alert in result.alerts]
        assert _t(3, 4, 19, 15) <= first <= _t(3, 4, 19, 17)
        assert _t(3, 4, 20, 15) <= second <= _t(3, 4, 20, 17)

    async def test_a_second_broker_outage_pages_on_its_own(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kalshi failing while Alpaca's page stands gets its own page, under its own
        cooldown."""
        result, _ = await _run_replay(
            tracking_store, monkeypatch, _KALSHI_DOWN_DURING_ALPACA_OUTAGE
        )

        [alpaca, kalshi] = result.alerts
        assert (alpaca.scope, kalshi.scope) == (BrokerName.ALPACA, BrokerName.KALSHI)
        assert _t(3, 4, 19, 15) <= alpaca.at <= _t(3, 4, 19, 17)
        assert _t(3, 4, 19, 25) <= kalshi.at <= _t(3, 4, 19, 27)
        assert kalshi.body.startswith("Kalshi: ")


async def _page_passes(
    manager: StrategyManager,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[frozenset[BrokerName] | Exception],
) -> list[int]:
    """Run the reconcile loop over scripted pass outcomes, 100 s apart; the 1-based
    passes that paged."""
    clock = ManualClock(datetime(2026, 3, 5, tzinfo=UTC))
    paged: list[int] = []
    passes = 0

    async def scripted(*_a: object, **_k: object) -> frozenset[BrokerName]:
        nonlocal passes
        clock.advance(100)
        outcome = outcomes[passes]
        passes += 1
        if passes == len(outcomes):
            manager._reconcile_loop.shutdown.set()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    await _drive_reconcile_loop(
        manager, monkeypatch, clock, scripted, lambda *_a, **_k: paged.append(passes)
    )
    return paged


def _down(broker: BrokerName) -> ReconciliationError:
    return ReconciliationError({broker: httpx.ConnectTimeout("")}, [broker])


class TestReconciliationStreak:
    async def test_only_a_pass_that_reconciles_the_failing_broker_ends_the_streak(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pass that had no work for Alpaca says nothing of Alpaca; a pass that
        reconciles it does."""
        down = _down(BrokerName.ALPACA)
        db_error = RuntimeError("database is locked")
        kalshi_only = frozenset({BrokerName.KALSHI})
        both = frozenset({BrokerName.ALPACA, BrokerName.KALSHI})
        outcomes: list[frozenset[BrokerName] | Exception] = [
            down, down, kalshi_only, down, down, down,  # pages on pass 6
            down,  # latched: no second page in the same outage
            both,  # recovered
            db_error, db_error, db_error, db_error, db_error,  # pages on pass 13
        ]  # fmt: skip

        paged = await _page_passes(_make_manager(settings, tracking_store), monkeypatch, outcomes)

        assert paged == [6, 13]

    async def test_a_kalshi_blip_does_not_end_an_alpaca_streak(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing rests at Alpaca, so only full passes reach it, and it fails all six.
        A Kalshi failure on a fast pass, then Kalshi's recovery, neither ends Alpaca's
        streak nor counts toward it."""
        alpaca_down, kalshi_down = _down(BrokerName.ALPACA), _down(BrokerName.KALSHI)
        kalshi_only = frozenset({BrokerName.KALSHI})
        outcomes: list[frozenset[BrokerName] | Exception] = [
            alpaca_down, kalshi_only, alpaca_down, kalshi_down, kalshi_only,
            alpaca_down, kalshi_only, alpaca_down, kalshi_only,
            alpaca_down,  # Alpaca's 5th failure: pages on pass 10
            kalshi_only, alpaca_down,
        ]  # fmt: skip

        paged = await _page_passes(_make_manager(settings, tracking_store), monkeypatch, outcomes)

        assert paged == [10]


class TestCrashHandling:
    async def test_on_task_done_marks_session_stopped(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """When a strategy task crashes, _on_task_done ensures session is STOPPED."""
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = Mock(spec=AlertManager)

        async def _crashing_loop(*args, **kwargs):
            msg = "boom"
            raise RuntimeError(msg)

        with patch("printer.core.manager.run_strategy_loop", side_effect=_crashing_loop):
            session_id = await manager.start_strategy("noop")
            # Wait for the task to crash and the cleanup callback to finish.
            # The callback schedules an async task (_mark_session_stopped) that
            # goes through the store's transaction path, so we poll briefly.
            for _ in range(40):
                await asyncio.sleep(0.05)
                session = await tracking_store.get_session(session_id)
                if session and session.status == SessionStatus.STOPPED:
                    break

        session = await tracking_store.get_session(session_id)
        assert session is not None
        assert session.status == SessionStatus.STOPPED

        crash_alerts = [
            c
            for c in manager.alert_manager.send_nowait.call_args_list
            if c.args[0] is AlertEvent.SESSION_CRASHED
        ]
        assert len(crash_alerts) == 1
        assert "boom" in crash_alerts[0].args[2]


class TestForceStopOutlivedByItsTask:
    """A force-stop whose wait times out leaves the old task running; when it
    finally finishes, its cleanup must touch only its own session."""

    _LOOP = "printer.core.manager.run_strategy_loop"

    @pytest.fixture(autouse=True)
    def _short_force_stop_wait(self) -> Iterator[None]:
        with patch("printer.core.manager._FORCE_STOP_SECONDS", 0.1):
            yield

    @staticmethod
    def _loops(*loops: Callable[..., Awaitable[None]]) -> Callable[..., Awaitable[None]]:
        """run_strategy_loop stand-in: each start runs the next loop."""
        calls = iter(loops)

        async def loop(*args: object, **kwargs: object) -> None:
            await next(calls)(*args, **kwargs)

        return loop

    @staticmethod
    def _slow_teardown(
        release: asyncio.Event, *, crash: bool = False
    ) -> Callable[..., Awaitable[None]]:
        async def loop(*_args: object, **_kwargs: object) -> None:
            try:
                await asyncio.sleep(300)
            except asyncio.CancelledError:
                await asyncio.shield(release.wait())
                if crash:
                    msg = "teardown boom"
                    raise RuntimeError(msg) from None
                raise

        return loop

    @staticmethod
    async def _finish(manager: StrategyManager, task: asyncio.Task[None]) -> None:
        """Wait for *task* and the cleanup its done-callback schedules."""
        await asyncio.wait([task])
        await asyncio.sleep(0)
        await asyncio.gather(*manager._cleanup_tasks)

    async def _status(self, store: TrackingStore, sid: str) -> SessionStatus:
        session = await store.get_session(sid)
        assert session is not None
        return session.status

    @pytest.mark.parametrize("crash", [False, True])
    async def test_new_same_name_session_survives_the_old_tasks_cleanup(
        self, settings: Settings, tracking_store: TrackingStore, crash: bool
    ):
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = Mock(spec=AlertManager)
        release = asyncio.Event()
        slow = self._slow_teardown(release, crash=crash)
        with patch(self._LOOP, side_effect=self._loops(slow, fake_loop)):
            old = await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)
            assert await manager.force_stop_session(old) is True
            assert not old_task.done()

            new = await manager.start_strategy("noop")
            release.set()
            await self._finish(manager, old_task)

            assert await self._status(tracking_store, new) == SessionStatus.RUNNING
            assert [e.session_id for e in manager.list_active()] == [new]
            assert await self._status(tracking_store, old) == SessionStatus.STOPPED
            crashes = [
                c.kwargs["session_id"]
                for c in manager.alert_manager.send_nowait.call_args_list
                if c.args[0] is AlertEvent.SESSION_CRASHED
            ]
            assert crashes == ([old] if crash else [])
            await manager.force_stop_all()

    async def test_resumed_session_survives_its_old_tasks_cleanup(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Same session ID: force-stop times out, the operator resumes it, then the
        old task finishes."""

        async def fake_resume(
            _strategy: object,
            services: SessionServices,
            shutdown: asyncio.Event,
            session: Session,
            **_kwargs: object,
        ) -> None:
            await services.store.reopen_session(
                session.id, harness="claude_agent_sdk", model="opus"
            )
            await shutdown.wait()

        manager = _make_manager(settings, tracking_store)
        release = asyncio.Event()
        with (
            patch(self._LOOP, side_effect=self._slow_teardown(release)),
            patch("printer.core.manager.resume_strategy_loop", side_effect=fake_resume),
        ):
            sid = await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)
            await manager.force_stop_session(sid)
            # Stands in for the orchestrator's finally, which runs before the
            # slow teardown and makes the session resumable.
            await tracking_store.complete_session(sid, SessionStatus.STOPPED)

            await manager.resume_session(sid)
            for _ in range(40):
                if await self._status(tracking_store, sid) == SessionStatus.RUNNING:
                    break
                await asyncio.sleep(0.01)
            release.set()
            await self._finish(manager, old_task)

            assert await self._status(tracking_store, sid) == SessionStatus.RUNNING
            assert [e.session_id for e in manager.list_active()] == [sid]
            await manager.force_stop_all()

    async def test_force_stop_all_keeps_a_start_made_during_its_wait(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(_signed_in(settings), tracking_store)
        release = asyncio.Event()
        with (
            patch(self._LOOP, side_effect=self._loops(self._slow_teardown(release), fake_loop)),
            # A wide window so the start below can't miss it under load.
            patch("printer.core.manager._FORCE_STOP_SECONDS", 2.0),
        ):
            await manager.start_strategy("noop")
            old_task = manager.list_active()[0].task
            await asyncio.sleep(0.05)

            stopping = asyncio.create_task(manager.force_stop_all())
            await asyncio.sleep(0)  # into its wait: nothing before it awaits
            started = await manager.start_strategy("example-crypto-trader")
            assert not stopping.done(), "the start must land inside force_stop_all's wait"
            release.set()
            await stopping
            await self._finish(manager, old_task)

            assert [e.session_id for e in manager.list_active()] == [started]
            await manager.force_stop_all()


class TestCancelSessionOrders:
    """Teardown cancels mark an order terminal only once its outcome is certain."""

    async def _order(self, store: TrackingStore, sid: str, symbol: str) -> OrderLog:
        await store.record_session_order(
            order_id="o1",
            client_order_id="c1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol=symbol,
            side="buy",
            qty=Decimal("10"),
        )
        row = await store.get_session_order("o1")
        assert row is not None
        return row

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (Decimal("10"), "canceled"),
            # 4 filled before the cancel and aren't booked yet: reconciliation books them.
            (Decimal("6"), "submitted"),
            # The venue didn't confirm: reconciliation records the real outcome.
            (None, "submitted"),
        ],
    )
    async def test_terminal_only_when_confirmed_and_booked(
        self, tracking_store: TrackingStore, result: Decimal | None, expected: str
    ) -> None:
        from printer.core.teardown import cancel_session_orders

        sid = await seed_stopped_session(tracking_store, market=MarketType.PREDICTION)
        row = await self._order(tracking_store, sid, "KXT:no")
        broker = AsyncMock()
        broker.cancel_order.return_value = result

        failed = await cancel_session_orders(
            [row], {BrokerName.KALSHI: broker}, tracking_store.virtual_book
        )

        assert failed == []
        broker.cancel_order.assert_awaited_once_with("o1", symbol="KXT:no")
        after = await tracking_store.get_session_order("o1")
        assert after is not None and after.status == expected

    async def test_a_spread_cancels_once_by_its_parent(self, tracking_store: TrackingStore) -> None:
        """The broker cancels a spread by its parent order, not by a leg's id. Its
        legs stay working for reconciliation to record how they ended."""
        from printer.core.teardown import cancel_session_orders

        sid = await seed_stopped_session(tracking_store, market=MarketType.OPTIONS)
        for order_id, symbol, side in (
            ("leg-long", "SPY270115C00600000", "buy"),
            ("leg-short", "SPY270115C00605000", "sell"),
        ):
            await tracking_store.record_session_order(
                order_id=order_id,
                client_order_id="c-spread",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=symbol,
                side=side,
                qty=Decimal("1"),
                order_class="mleg",
                spread_group_id="parent-1",
            )
        await tracking_store.record_session_order(
            order_id="single",
            client_order_id="c-single",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="SPY270115P00500000",
            side="buy",
            qty=Decimal("1"),
        )
        rows = await tracking_store.get_session_orders(sid, open_only=True)
        broker = AsyncMock()
        broker.cancel_order.return_value = None

        failed = await cancel_session_orders(
            rows, {BrokerName.ALPACA: broker}, tracking_store.virtual_book
        )

        assert failed == []
        assert sorted(c.args[0] for c in broker.cancel_order.await_args_list) == [
            "parent-1",
            "single",
        ]
        still_open = await tracking_store.get_session_orders(sid, open_only=True)
        assert len(still_open) == 3


class TestLiquidateSession:
    """Operator panic-flatten of a stopped session (positions + open orders)."""

    _RECON = "printer.core.reconciliation.run_reconciliation"

    async def test_unknown_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        assert await manager.liquidate_session("does-not-exist") is None

    async def test_running_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A session that isn't STOPPED is refused (zero race with a live cycle)."""
        manager = _make_manager(settings, tracking_store)
        sid = uuid.uuid4().hex[:16]
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_running(sid)
        assert await manager.liquidate_session(sid) is None

    async def test_a_session_just_stopped_is_liquidated(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await start_then_stop(manager, "noop")
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.liquidate_session(sid)
        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed=[])

    async def test_no_positions_skips_reconciliation(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        with patch(self._RECON, new_callable=AsyncMock) as recon:
            result = await manager.liquidate_session(sid)
        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed=[])
        recon.assert_not_awaited()
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_closes_each_position_with_session_coid(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "-5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        with patch(self._RECON, new_callable=AsyncMock) as recon:
            result = await manager.liquidate_session(sid)

        assert result is not None
        assert result.closed == 2
        assert result.close_failed == []
        assert broker.close_position.await_count == 2
        by_symbol = {c.args[0]: c for c in broker.close_position.await_args_list}
        # Long sells, short buys-to-cover; close qty is absolutised.
        assert by_symbol["AAPL"].args[1] == 10 and by_symbol["AAPL"].kwargs["is_long"] is True
        assert by_symbol["MSFT"].args[1] == 5 and by_symbol["MSFT"].kwargs["is_long"] is False
        for call in broker.close_position.await_args_list:
            assert call.kwargs["client_order_id"].startswith(f"ptr-{sid[:8]}-")
        # Reconciliation records the tagged closes back into the book.
        recon.assert_awaited_once()
        assert recon.await_args is not None
        assert recon.await_args.kwargs["session_ids"] == {sid}
        assert recon.await_args.kwargs["full"] is True
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_reconciliation_flattens_book_keeps_session(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """End state: book is flat and the session is still resumable."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10"})

        async def _flatten(*_args: object, **_kwargs: object) -> None:
            # Stand in for reconciliation recording the close fill.
            await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "0")

        with patch(self._RECON, side_effect=_flatten):
            result = await manager.liquidate_session(sid)

        assert result is not None and result.closed == 1
        assert await tracking_store.virtual_book.get_positions(sid) == []
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_close_failure_reports_symbol(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        async def _close(symbol: str, _qty: object, **_kw: object) -> None:
            if symbol == "MSFT":
                raise RuntimeError("broker rejected close")

        broker.close_position = AsyncMock(side_effect=_close)

        with patch(self._RECON, new_callable=AsyncMock) as recon:
            result = await manager.liquidate_session(sid)

        assert result is not None
        assert result.closed == 1
        assert result.close_failed == ["MSFT"]
        recon.assert_awaited_once()
        session = await tracking_store.get_session(sid)
        assert session is not None and session.status == SessionStatus.STOPPED

    async def test_failed_close_the_reconcile_flattens_is_not_reported(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """Reconciliation runs even when every close fails — a close can fail because
        its market settled, and booking that leaves nothing to report."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10", "MSFT": "5"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=RuntimeError("market closed"))

        async def _settle(*_args: object, **_kwargs: object) -> None:
            await seed_position(tracking_store, sid, "MSFT", "0", "100.00", "0")

        with patch(self._RECON, side_effect=_settle) as recon:
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed=["AAPL"])
        recon.assert_awaited_once()

    async def test_cancel_failure_skips_close(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A failed order-cancel aborts before closing — no oversell risk, and no
        final snapshot since nothing was closed."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id=f"ptr-{sid[:8]}-ord-1",
            session_id=sid,
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (RuntimeError,)
        broker.error_status_code = Mock(return_value=500)
        broker.cancel_order = AsyncMock(side_effect=RuntimeError("cancel boom"))

        with (
            patch(self._RECON, new_callable=AsyncMock) as recon,
            patch(self._BENCH, AsyncMock(return_value=None)),
        ):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=["AAPL"], close_failed=[])
        broker.close_position.assert_not_awaited()
        recon.assert_not_awaited()
        assert await self._final_rows(tracking_store, sid, prior_id) == []

    # The final snapshot. The noop YAML says 15000 and the SPY default; the
    # session's last row recorded 10000 and QQQ, and the row must keep those.
    _BENCH = "printer.core.snapshot._fetch_benchmark_price"

    async def _seed_noop_with_basis(
        self, store: TrackingStore, positions: dict[str, str] | None = None
    ) -> tuple[str, str]:
        sid = await seed_stopped_session(store, strategy="noop", positions=positions)
        prior_id = await store.log_portfolio_snapshot(
            None,
            Decimal("10000"),
            Decimal("10000"),
            Decimal("0"),
            session_id=sid,
            capital_allocation=Decimal("10000"),
            benchmark_symbol="QQQ",
        )
        return sid, prior_id

    async def _final_rows(self, store: TrackingStore, sid: str, prior_id: str) -> list[object]:
        rows = await store.get_portfolio_snapshots(session_id=sid, limit=None)
        return [
            (r.total_pnl, r.equity, r.capital_allocation, r.benchmark_symbol)
            for r in rows
            if r.id != prior_id
        ]

    async def test_flat_book_gets_a_final_snapshot_on_its_recorded_basis(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with patch(self._BENCH, AsyncMock(return_value=Decimal("480"))):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed=[])
        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]
        # It closed nothing, so it records no exit: the benchmark stays unpriced.
        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        assert [r.benchmark_price for r in rows if r.id != prior_id] == [None]

    async def test_closed_book_gets_a_final_snapshot(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})

        async def _flatten(*_args: object, **_kwargs: object) -> None:
            await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with (
            patch(self._RECON, side_effect=_flatten),
            patch(self._BENCH, AsyncMock(return_value=None)),
        ):
            result = await manager.liquidate_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed=[])
        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]

    async def test_snapshot_loop_catches_a_book_that_went_flat_later(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A close that fills after the last snapshot (here: after liquidation)
        still gets its final row on the next stopped-session pass."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")
        log = structlog.get_logger()

        with patch(self._BENCH, AsyncMock(return_value=None)):
            await manager._snapshot_stopped_sessions(set(), log)
            await manager._snapshot_stopped_sessions(set(), log)  # nothing new to write

        assert await self._final_rows(tracking_store, sid, prior_id) == [
            (Decimal("50"), Decimal("10050"), Decimal("10000"), "QQQ")
        ]

    async def test_liquidation_final_snapshot_is_priced(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """The liquidation's final row records an exit from a book exposed until then."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store, positions={"AAPL": "10"})

        async def _flatten(*_args: object, **_kwargs: object) -> None:
            await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")

        with (
            patch(self._RECON, side_effect=_flatten),
            patch(self._BENCH, AsyncMock(return_value=Decimal("480"))),
        ):
            await manager.liquidate_session(sid)

        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        [final] = [r for r in rows if r.id != prior_id]
        assert (final.benchmark_symbol, final.benchmark_price) == ("QQQ", Decimal("480"))

    async def test_snapshot_loop_leaves_a_flat_book_unpriced(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A stopped book holding nothing has no benchmark exposure, so a later
        row (a late fill, a dividend credit) mustn't price the stopped period."""
        manager = _make_manager(settings, tracking_store)
        sid, prior_id = await self._seed_noop_with_basis(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "50")
        bench = AsyncMock(return_value=Decimal("480"))

        with patch(self._BENCH, bench):
            await manager._snapshot_stopped_sessions(set(), structlog.get_logger())

        bench.assert_not_awaited()
        rows = await tracking_store.get_portfolio_snapshots(session_id=sid, limit=None)
        [final] = [r for r in rows if r.id != prior_id]
        assert (final.total_pnl, final.benchmark_symbol, final.benchmark_price) == (
            Decimal("50"),
            "QQQ",
            None,
        )

    async def test_a_stopped_book_still_holding_prices_its_benchmark(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, strategy="noop", positions={"AAPL": "10"})
        session = await tracking_store.get_session(sid)
        assert session is not None

        with patch("printer.core.manager.snapshot_portfolio", AsyncMock()) as snap:
            await manager._snapshot_stopped(session, structlog.get_logger())

        [call] = snap.await_args_list
        assert call.kwargs["price_benchmark"] is True

    async def test_second_liquidation_while_one_runs_is_refused(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A retry mid-liquidation would re-read the unbooked book and close twice."""
        from printer.core.manager import LiquidationInProgressError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store, positions={"AAPL": "10"})
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        closing = asyncio.Event()
        release = asyncio.Event()

        async def _slow_close(*_args: object, **_kwargs: object) -> None:
            closing.set()
            await release.wait()

        broker.close_position = AsyncMock(side_effect=_slow_close)

        with patch(self._RECON, new_callable=AsyncMock):
            first = asyncio.create_task(manager.liquidate_session(sid))
            await closing.wait()
            with pytest.raises(LiquidationInProgressError):
                await manager.liquidate_session(sid)
            with pytest.raises(LiquidationInProgressError):
                await manager.delete_session(sid)
            with pytest.raises(ValueError, match="has a liquidation in progress"):
                await manager.resume_session(sid)
            release.set()
            assert (await first) is not None

            # Released once done: a later liquidation runs normally.
            assert await manager.liquidate_session(sid) is not None
        assert broker.close_position.await_count == 2


class TestListActive:
    async def test_list_active_empty(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)
        assert manager.list_active() == []

    async def test_reaps_done_tasks(self, settings: Settings, tracking_store: TrackingStore):
        manager = _make_manager(settings, tracking_store)

        with patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock):
            await manager.start_strategy("noop")
            # AsyncMock returns immediately so the task completes
            await asyncio.sleep(0.05)

        # Task is done, should be reaped
        active = manager.list_active()
        assert len(active) == 0


class TestOpsSchedule:
    """`_next_ops_wait` — the ops review scheduler clock."""

    _INTERVAL = 12 * 3600.0

    async def _seed(
        self, store: TrackingStore, run_id: str, *, ago: float, status: AgentRunStatus
    ) -> None:
        await seed_ops_attempt(store, run_id, ago=timedelta(seconds=ago), status=status)

    async def _wait(self, settings: Settings, store: TrackingStore) -> float:
        manager = _make_manager(settings, store)
        return await manager._next_ops_wait(self._INTERVAL, Mock(), "test")

    async def test_no_history_waits_full_interval(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        assert await self._wait(settings, tracking_store) == self._INTERVAL

    async def test_recent_completion_waits_out_the_remainder(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        await self._seed(tracking_store, "c1", ago=3600, status=AgentRunStatus.COMPLETED)
        assert await self._wait(settings, tracking_store) == pytest.approx(
            self._INTERVAL - 3600, abs=5
        )

    async def test_overdue_completion_does_not_fire_immediately(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A long outage leaves the clock overdue — boot must not fire instantly."""
        await self._seed(tracking_store, "c1", ago=30 * 3600, status=AgentRunStatus.COMPLETED)
        assert await self._wait(settings, tracking_store) == OPS_MIN_WAIT

    @pytest.mark.parametrize(
        ("kills", "due"),
        [
            (1, OPS_RETRY_BACKOFF),
            (2, OPS_RETRY_BACKOFF * 2),
            (4, OPS_RETRY_BACKOFF * 8),
            (8, _INTERVAL),  # saturated at the interval
        ],
    )
    async def test_aborted_runs_retry_and_back_off(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        kills: int,
        due: float,
    ):
        """The incident: a stale completed clock plus repeated kills fired a review per boot.

        Each kill must retry sooner than a full interval — an aborted review is
        when ops matters most — while backing off so a restart loop can't
        launch one every few minutes.
        """
        await self._seed(tracking_store, "c1", ago=30 * 3600, status=AgentRunStatus.COMPLETED)
        for i in range(kills):
            await self._seed(
                tracking_store, f"x{i}", ago=60 * (kills - i), status=AgentRunStatus.CANCELLED
            )
        assert await self._wait(settings, tracking_store) == pytest.approx(due - 60, abs=20)

    async def test_live_review_is_not_an_attempt(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """A review still in flight is neither a success nor a failure.

        Counting it shortened the clock and painted /ops red for the whole time a
        healthy review was working.  A row orphaned by SIGKILL never reaches here
        as RUNNING — ``reap_stale_sessions`` cancels it at boot, before the loop
        starts, and CANCELLED already counts.
        """
        await self._seed(tracking_store, "r1", ago=120, status=AgentRunStatus.RUNNING)
        assert await self._wait(settings, tracking_store) == pytest.approx(
            self._INTERVAL - 120, abs=5
        )

    async def test_loop_reschedules_from_the_run_it_just_made(
        self, settings: Settings, tracking_store: TrackingStore
    ):
        """The in-process half of the fix: a review's outcome sets the next wait.

        Before, the loop hardcoded a full interval after every review, so a
        two-second API failure forfeited the whole cycle of ops coverage.
        """
        await seed_session(tracking_store)
        review = AsyncMock()
        waits = await _drive_ops_loop(
            _make_manager(_signed_in(settings), tracking_store), review, lambda: review.called
        )
        assert waits == ["ops_loop_started", "ops_loop_scheduled"]


async def _drive_ops_loop(
    manager: StrategyManager, review: AsyncMock, until: Callable[[], bool]
) -> list[str]:
    """Run the ops loop, waking at once, until *until* holds; return the events
    it asked `_next_ops_wait` for."""
    waits: list[str] = []

    async def _spy(interval: float, log: object, event: str) -> float:
        waits.append(event)
        return 0.01 if event == "ops_loop_started" else 3600.0

    with (
        patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
        patch.object(manager, "_next_ops_wait", side_effect=_spy),
    ):
        manager._ops_loop.start(manager._shared_ops_loop(), name="test-ops")
        async with asyncio.timeout(2):
            while not until():
                await asyncio.sleep(0.01)
        await manager._ops_loop.stop()
    return waits


class TestOpsIdleGate:
    """The scheduled loop skips a review while no session was live in its window."""

    async def test_an_idle_store_skips_and_waits_out_the_interval(
        self, tracking_store: TrackingStore
    ) -> None:
        # An interval short enough to watch the loop wake from it a second time.
        manager = _make_manager(make_settings(ops_monitor_interval_hours=0.00001), tracking_store)
        review = AsyncMock()
        with structlog.testing.capture_logs() as logs:
            waits = await _drive_ops_loop(
                manager, review, lambda: sum(e["event"] == "ops_skipped" for e in logs) >= 2
            )
        review.assert_not_called()
        # Each skip waited the interval itself, never the schedule's retry clock.
        assert waits == ["ops_loop_started"]
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert (skip["reason"], skip["log_level"]) == ("no_live_sessions", "info")

    async def test_reviews_after_every_session_auto_stopped(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """When its one sign-in fails, every session auto-stops at once; the review
        after the last completed one is where the cause gets found."""
        await seed_ops_attempt(
            tracking_store, "c1", ago=timedelta(hours=10), status=AgentRunStatus.COMPLETED
        )
        for _ in range(2):
            await seed_stopped_session(tracking_store, reason=StopReason.AUTO_STOP_FAILURES)
        review = AsyncMock()
        manager = _make_manager(_signed_in(settings), tracking_store)
        await _drive_ops_loop(manager, review, lambda: review.called)
        review.assert_awaited_once()

    async def test_a_manual_run_reviews_an_idle_store(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(_signed_in(settings), tracking_store)
        review = AsyncMock()
        with patch("printer.agents.background.ops_monitor.maybe_ops_review", review):
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        review.assert_awaited_once()


NO_OPS_SIGN_IN = "No model is signed in for the ops monitor to run on: run uv run printer setup."


class TestOpsSignIn:
    """The ops monitor runs on a harness that's signed in; with none, it doesn't run."""

    async def test_with_none_the_schedule_skips_and_says_why(
        self, tracking_store: TrackingStore
    ) -> None:
        await seed_session(tracking_store)
        manager = _make_manager(
            confined_settings(ops_monitor_interval_hours=0.00001), tracking_store
        )
        review = AsyncMock()
        with structlog.testing.capture_logs() as logs:
            waits = await _drive_ops_loop(
                manager, review, lambda: sum(e["event"] == "ops_skipped" for e in logs) >= 2
            )
        review.assert_not_called()
        # A skip makes no failed attempt, so no retry clock: it waits the interval.
        assert waits == ["ops_loop_started"]
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert (skip["reason"], skip["log_level"]) == ("no_model_sign_in", "info")

    async def test_with_none_a_manual_run_is_refused(self, tracking_store: TrackingStore) -> None:
        manager = _make_manager(confined_settings(), tracking_store)
        with pytest.raises(StartRefusedError) as refused:
            await manager.trigger_ops_run()
        assert str(refused.value) == NO_OPS_SIGN_IN
        assert manager._manual_ops_task is None

    @pytest.mark.parametrize(
        ("claude", "harness"),
        [
            # Signed in to both: on Claude.
            (True, AgentHarnessType.CLAUDE_AGENT_SDK),
            (False, AgentHarnessType.CUSTOM_OPENAI),
        ],
        ids=["claude-and-chatgpt", "chatgpt-only"],
    )
    async def test_a_review_runs_on_the_signed_in_harness(
        self, tracking_store: TrackingStore, claude: bool, harness: AgentHarnessType
    ) -> None:
        settings = confined_settings(**({"anthropic_api_key": "sk"} if claude else {}))
        manager = _make_manager(settings, tracking_store)
        manager.openai_auth = _plan()
        review = AsyncMock()
        with patch("printer.agents.background.ops_monitor.maybe_ops_review", review):
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        assert review.await_args is not None
        assert review.await_args.kwargs["harness"] is harness


class TestConcurrentStarts:
    """From source a fresh start asks Claude Code's CLI, an await: two quick starts
    of one strategy, or two quick Run Nows, still make one session or one review."""

    async def test_two_starts_make_one_session(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)

        async def slow_answer() -> None:
            await asyncio.sleep(0.05)

        with (
            patch.object(manager.claude_code, "_ask", slow_answer),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            first, second = await asyncio.gather(
                manager.start_strategy("noop"),
                manager.start_strategy("noop"),
                return_exceptions=True,
            )
        started = [r for r in (first, second) if isinstance(r, str)]
        refused = [r for r in (first, second) if isinstance(r, StartRefusedError)]
        assert len(started) == 1
        assert [str(r) for r in refused] == ["Strategy 'noop' is already running"]
        assert await tracking_store.count_sessions() == 1
        await manager.force_stop_all()

    async def test_two_run_nows_make_one_review(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)

        async def slow_yes() -> bool:
            await asyncio.sleep(0.05)
            return True

        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", slow_yes),
            patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
        ):
            started = await asyncio.gather(manager.trigger_ops_run(), manager.trigger_ops_run())
            assert sorted(started) == [False, True]
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        review.assert_awaited_once()


class TestOpsOnTheMachinesLogin:
    """From source, the machine's own Claude Code login is the person's, for their own
    work: an ops review started by hand takes it only when nothing was given to Printer,
    a scheduled one never, while a Claude strategy the person starts still runs on it."""

    @pytest.mark.parametrize(
        ("plan", "harness"),
        [(True, AgentHarnessType.CUSTOM_OPENAI), (False, AgentHarnessType.CLAUDE_AGENT_SDK)],
        ids=["chatgpt-given", "nothing-given"],
    )
    async def test_the_ops_monitor_takes_it_last(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        plan: bool,
        harness: AgentHarnessType,
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        if plan:
            manager.openai_auth = _plan()
        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", AsyncMock(return_value=True)),
            patch("printer.agents.background.ops_monitor.maybe_ops_review", review),
            patch("printer.core.manager.run_strategy_loop", new_callable=AsyncMock),
        ):
            assert await manager.start_strategy("example-crypto-trader")
            assert await manager.trigger_ops_run()
            assert manager._manual_ops_task is not None
            await manager._manual_ops_task
        assert review.await_args is not None
        assert review.await_args.kwargs["harness"] is harness
        await manager.force_stop_all()

    async def test_a_scheduled_review_never_takes_it(self, tracking_store: TrackingStore) -> None:
        await seed_session(tracking_store)
        manager = _make_manager(make_settings(ops_monitor_interval_hours=0.00001), tracking_store)
        review = AsyncMock()
        with (
            patch.object(manager.claude_code, "_ask", AsyncMock(return_value=True)),
            structlog.testing.capture_logs() as logs,
        ):
            await _drive_ops_loop(
                manager, review, lambda: any(e["event"] == "ops_skipped" for e in logs)
            )
        review.assert_not_called()
        skip = next(e for e in logs if e["event"] == "ops_skipped")
        assert skip["reason"] == "no_model_sign_in"


def _plan() -> FakeOpenAIAuth:
    plan = FakeOpenAIAuth()
    plan.state = AuthStatus("ChatGPT plan", "available", "Using ChatGPT plan (a@b.test)")
    return plan


def _memory_sample(**fields: object) -> MemorySample:
    base: dict[str, object] = {
        "rss_bytes": 1_500_000_000,
        "swap_bytes": 0,
        "peak_rss_bytes": 1_600_000_000,
        "ceiling_source": "host",
        "ceiling_bytes": 4_000_000_000,
        "available_bytes": 2_800_000_000,
        "swap_used_bytes": 0,
        "swap_total_bytes": 0,
        "container_anon_bytes": 900_000_000,
        "oom_kills": 0,
    }
    return MemorySample(**(base | fields))  # type: ignore[arg-type]


class TestMemoryCheck:
    """The memory watch: thin headroom warns and near-exhaustion is critical, so an
    OOM loop doesn't run with nothing alerting on it."""

    @staticmethod
    def _run(manager: StrategyManager, sample: MemorySample, *, reset_ok: bool = True) -> None:
        with (
            patch("printer.core.manager.sample_memory", return_value=sample),
            patch("printer.core.manager.reset_peak_rss", return_value=reset_ok),
        ):
            manager._check_memory(structlog.get_logger())

    def _check(self, settings: Settings, store: TrackingStore, **fields: object) -> Mock:
        manager = _make_manager(settings, store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        self._run(manager, _memory_sample(**fields))
        return manager.alert_manager.send_nowait

    async def test_healthy_headroom_is_quiet(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=2_800_000_000)
        send.assert_not_called()

    async def test_thin_headroom_warns(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=400_000_000)  # 10%
        send.assert_called_once()
        assert send.call_args[0][0] is AlertEvent.MEMORY_PRESSURE
        assert send.call_args.kwargs["severity"] == "warning"

    async def test_near_exhaustion_is_critical(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(settings, tracking_store, available_bytes=200_000_000)  # 5%
        send.assert_called_once()
        assert send.call_args.kwargs["severity"] == "critical"

    async def test_unmeasurable_never_alerts(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A macOS dev box has no MemAvailable — that must not read as 0% free."""
        send = self._check(settings, tracking_store, available_bytes=None)
        send.assert_not_called()

    async def test_unknown_limit_never_alerts(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        send = self._check(
            settings,
            tracking_store,
            available_bytes=100_000_000,
            ceiling_source=None,
            ceiling_bytes=None,
        )
        send.assert_not_called()

    async def test_sample_logs_every_field(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        with structlog.testing.capture_logs() as logs:
            self._run(manager, _memory_sample(swap_bytes=40_000_000))
        (line,) = [entry for entry in logs if entry["event"] == "memory_sample"]
        assert {k: line[k] for k in line if k not in ("event", "log_level")} == {
            "rss_mb": 1500,
            "swap_mb": 40,
            "peak_rss_mb": 1600,
            "ceiling": "host",
            "ceiling_mb": 4000,
            "available_mb": 2800,
            "available_pct": 70.0,
            "swap_used_mb": 0,
            "swap_total_mb": 0,
            "container_anon_mb": 900,
            "oom_kills": 0,
        }

    async def test_peak_is_dropped_after_a_failed_reset(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Without a reset, VmHWM is the lifetime peak, not this interval's."""
        manager = _make_manager(settings, tracking_store)
        with structlog.testing.capture_logs() as logs:
            for _ in range(3):
                self._run(manager, _memory_sample(), reset_ok=False)
        peaks = [entry["peak_rss_mb"] for entry in logs if entry["event"] == "memory_sample"]
        # The first reading follows process start, which counts as a reset.
        assert peaks == [1600, None, None]
        assert sum(entry["event"] == "peak_rss_reset_unavailable" for entry in logs) == 1

    async def test_peak_resets_through_the_fd_start_opened(self, settings: Settings) -> None:
        """A non-dumpable server can't open clear_refs by path, only through the fd
        start opened before the prctl."""
        r, w = os.pipe()
        manager = StrategyManager(settings, credentials={}, refused_keys={}, clear_refs_fd=w)
        try:
            with patch("printer.core.manager.sample_memory", return_value=_memory_sample()):
                manager._check_memory(structlog.get_logger())
            assert os.read(r, 8) == b"5"
        finally:
            os.close(r)
            os.close(w)

    @pytest.mark.parametrize(
        ("swap_used", "swap_total", "clause"),
        [
            (0, 0, None),
            (0, 4_000_000_000, "Swap: 0.0 of 4.0 GB in use."),
            (3_900_000_000, 4_000_000_000, "Swap: 3.9 of 4.0 GB in use."),
            # A cgroup with unbounded swap still shows what's in use.
            (500_000_000, None, "Swap: 0.5 GB in use."),
        ],
    )
    async def test_swap_in_the_body_only_when_the_scope_has_any(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        swap_used: int,
        swap_total: int | None,
        clause: str | None,
    ) -> None:
        send = self._check(
            settings,
            tracking_store,
            available_bytes=200_000_000,
            swap_used_bytes=swap_used,
            swap_total_bytes=swap_total,
        )
        body = send.call_args[0][2]
        if clause is None:
            assert "Swap" not in body
        else:
            assert clause in body

    async def test_body_names_the_ceiling_and_printer_share(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        host = self._check(
            settings,
            tracking_store,
            rss_bytes=3_000_000_000,
            swap_bytes=4_000_000_000,
            peak_rss_bytes=3_500_000_000,
            ceiling_bytes=4_106_000_000,
            available_bytes=196_000_000,
            swap_used_bytes=3_900_000_000,
            swap_total_bytes=4_000_000_000,
        )
        assert host.call_args[0][2] == (
            "Only 5% of host RAM is available (196 of 4106 MB). Swap: 3.9 of 4.0 GB in use. "
            "Printer: 3.0 GB resident + 4.0 GB swapped (peak 3.5 GB since the last reading)."
        )
        cgroup = self._check(
            settings,
            tracking_store,
            rss_bytes=2_600_000_000,
            peak_rss_bytes=2_800_000_000,
            ceiling_source="cgroup",
            ceiling_bytes=3_221_000_000,
            available_bytes=161_000_000,
        )
        assert cgroup.call_args[0][2] == (
            "Only 5% of the container's 3221 MB limit is available (161 MB). "
            "Printer: 2.6 GB resident (peak 2.8 GB since the last reading)."
        )

    async def test_rising_oom_kills_alert_once(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """The counter starts at 0 with the container, so a kill before the first
        reading alerts too; a flat count doesn't re-alert."""
        manager = _make_manager(settings, tracking_store)
        send = Mock()
        manager.alert_manager.send_nowait = send  # type: ignore[method-assign]
        for kills in (1, 1, 3):
            self._run(manager, _memory_sample(oom_kills=kills))

        oom_calls = [c for c in send.call_args_list if c[0][0] is AlertEvent.OOM_KILL]
        assert len(oom_calls) == 2
        assert "killed 1 process(es)" in oom_calls[0][0][2]
        assert "killed 2 process(es)" in oom_calls[1][0][2]
        assert all(c.kwargs["severity"] == "critical" for c in oom_calls)
        assert all(c.kwargs["skip_cooldown"] is True for c in oom_calls)

    @pytest.mark.parametrize("kill_first", [False, True])
    async def test_oom_kill_alert_is_not_suppressed_by_a_memory_pressure_page(
        self, tracking_store: TrackingStore, kill_first: bool
    ) -> None:
        """Host RAM nearly gone is exactly when both fire; each must land."""
        from tests.helpers import make_settings

        settings = make_settings(alert_webhook_url="https://hooks.slack.com/services/T/B/X")
        manager = _make_manager(settings, tracking_store)
        critical = {"available_bytes": 200_000_000}
        samples = (
            [_memory_sample(oom_kills=1), _memory_sample(oom_kills=1, **critical)]
            if kill_first
            else [_memory_sample(**critical), _memory_sample(oom_kills=1, **critical)]
        )
        with patch.object(
            httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=mock_response(200)
        ) as post:
            for sample in samples:
                self._run(manager, sample)
                await asyncio.gather(*manager.alert_manager._tasks)
        titles = sorted(call.kwargs["json"]["text"].split("\n")[0] for call in post.call_args_list)
        assert len(titles) == 2
        assert any("Memory pressure" in t for t in titles)
        assert any("Process killed for memory" in t for t in titles)
        await manager.alert_manager.close()


class TestDeleteSession:
    """delete_session flattens the book before wiping it — a live broker position
    must never outlive the ledger rows that record it."""

    _RECON = "printer.core.reconciliation.run_reconciliation"

    async def test_unknown_session_returns_none(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        assert await manager.delete_session("does-not-exist") is None

    async def test_running_session_refused(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = uuid.uuid4().hex[:16]
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_running(sid)
        assert await manager.delete_session(sid) is None
        assert await tracking_store.get_session(sid) is not None

    async def test_a_session_just_stopped_is_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await start_then_stop(manager, "noop")
        result = await manager.delete_session(sid)
        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed=[])
        assert await tracking_store.get_session(sid) is None

    async def test_flat_session_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)
        assert result == LiquidationResult(closed=0, cancel_failed=[], close_failed=[])
        assert await tracking_store.get_session(sid) is None

    async def test_positions_closed_then_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])

        # Stand in for reconciliation recording the filled close back into the book.
        async def flatten(*_a: object, **_kw: object) -> None:
            await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "0")

        with patch(self._RECON, new=flatten):
            result = await manager.delete_session(sid)

        assert result is not None and result.closed == 1
        broker.close_position.assert_awaited_once()
        assert await tracking_store.get_session(sid) is None

    async def test_close_failure_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A server error closing a position leaves the session — and its ledger —
        intact, so the operator can retry rather than lose the record."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.close_position = AsyncMock(side_effect=AlpacaAPIError(500, "something broke"))

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)

        assert result is not None and result.close_failed == ["AAPL"]
        assert await tracking_store.get_session(sid) is not None

    async def test_failed_close_the_reconcile_flattens_allows_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A close that fails because its market settled doesn't block the delete once
        the reconcile books the settlement."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(side_effect=RuntimeError("market closed"))

        async def settle(*_a: object, **_kw: object) -> None:
            await seed_position(tracking_store, sid, "AAPL", "0", "100.00", "0")

        with patch(self._RECON, new=settle):
            result = await manager.delete_session(sid)

        assert result == LiquidationResult(closed=1, cancel_failed=[], close_failed=[])
        assert await tracking_store.get_session(sid) is None

    async def test_cancel_failure_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Resting orders that won't cancel abort the delete before any close is
        attempted — closing into a live order could oversell."""
        from printer.brokers.alpaca.client import AlpacaAPIError

        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.cancel_order = AsyncMock(side_effect=AlpacaAPIError(500, "nope"))

        result = await manager.delete_session(sid)

        # cancel_session_orders reports the symbol whose order wouldn't cancel.
        assert result is not None and result.cancel_failed == ["AAPL"]
        assert await tracking_store.get_session(sid) is not None

    @pytest.mark.parametrize(
        ("grace", "deleted"), [(timedelta(0), True), (None, False)], ids=["after", "within"]
    )
    async def test_already_gone_order_does_not_block_deletion(
        self,
        settings: Settings,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        grace: timedelta | None,
        deleted: bool,
    ) -> None:
        """A cancel that 404s means the order is already gone, not a failure. The
        broker no longer has it (a paper account reset), so its fetch 404s too: once
        past the read-lag grace, the real pass records it canceled and the session
        deletes. Within the grace it is still working, and the delete waits."""
        from printer.support import retry

        if grace is not None:
            monkeypatch.setattr(retry, "ORDER_READ_LAG_GRACE", grace)
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        for oid, sym in (("ord-404", "AAPL"), ("ord-ok", "MSFT")):
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"coid-{oid}",
                session_id=sid,
                strategy_name="test-strategy",
                symbol=sym,
                side="buy",
                qty=Decimal("5"),
                order_type="limit",
                limit_price=Decimal("150.00"),
            )

        async def cancel(order_id: str, *, symbol: str) -> None:
            if order_id == "ord-404":
                raise AlpacaAPIError(404, "order not found")

        async def get_order(order_id: str) -> Order:
            if order_id == "ord-404":
                raise AlpacaAPIError(404, "order not found")
            return Order(
                id=order_id,
                symbol="MSFT",
                qty=Decimal("5"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.CANCELED,
            )

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.error_types = (AlpacaAPIError,)
        broker.error_status_code = lambda e: e.status_code
        broker.cancel_order = AsyncMock(side_effect=cancel)
        broker.get_orders_since = AsyncMock(return_value=[])
        broker.get_order = AsyncMock(side_effect=get_order)

        result = await manager.delete_session(sid)

        assert result is not None and result.cancel_failed == []
        assert {c.args[0] for c in broker.cancel_order.await_args_list} == {"ord-404", "ord-ok"}
        assert result.still_working == ([] if deleted else ["AAPL"])
        assert (await tracking_store.get_session(sid) is None) is deleted

    async def test_delete_refuses_while_an_order_still_works(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A cancel the broker took but that hasn't shown as ended keeps the
        session: a later fill is booked to it instead of to no session."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="coid-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("5"),
            order_type="limit",
            limit_price=Decimal("150.00"),
        )
        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.cancel_order = AsyncMock(return_value=None)

        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)

        assert result == LiquidationResult(
            closed=0, cancel_failed=[], close_failed=[], still_working=["AAPL"]
        )
        assert await tracking_store.get_session(sid) is not None

    async def test_unfilled_close_blocks_deletion(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """A close order that is accepted but never fills looks like success to
        close_session_positions. Deleting then would wipe the ledger for a
        position the broker still holds, so the book is re-read first."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)
        await seed_position(tracking_store, sid, "AAPL", "10", "100.00", "0")

        broker = cast(AsyncMock, manager._get_reconcile_brokers()[BrokerName.ALPACA])
        broker.close_position = AsyncMock(return_value=None)  # accepted, never fills

        # Reconciliation patched out — nothing flattens the book.
        with patch(self._RECON, new_callable=AsyncMock):
            result = await manager.delete_session(sid)

        assert result is not None and result.close_failed == ["AAPL"]
        assert await tracking_store.get_session(sid) is not None

    async def test_resumed_during_teardown_is_not_deleted(
        self, settings: Settings, tracking_store: TrackingStore
    ) -> None:
        """Teardown spans broker round-trips; a resume in that window must not be
        reported as a successful delete."""
        manager = _make_manager(settings, tracking_store)
        sid = await seed_stopped_session(tracking_store)

        with patch(self._RECON, new_callable=AsyncMock):
            # Flip the session back to running just before the delete lands.
            real_positions = manager._store.virtual_book.get_positions

            async def flip(s_id: str):
                await tracking_store.mark_session_running(s_id)
                return await real_positions(s_id)

            with patch.object(manager._store.virtual_book, "get_positions", side_effect=flip):
                result = await manager.delete_session(sid)

        assert result is None
        assert await tracking_store.get_session(sid) is not None


class TestApiSpendAlert:
    """One webhook alert per UTC day once the day's spend on runs billed to an API key
    reaches the threshold. Inert without the threshold."""

    _DAY = datetime(2026, 12, 14, tzinfo=UTC)

    @staticmethod
    async def _bill(store: TrackingStore, run_id: str, started: datetime, cost: str) -> None:
        from printer.tracking._runs import TokenMetrics
        from tests.helpers import record_agent_run

        await record_agent_run(
            store,
            run_id=run_id,
            agent_type=AgentRole.AGENT,
            session_id=None,
            cycle_id=None,
            started_at=started,
            ended_at=started,
            duration_ms=1,
            status=AgentRunStatus.COMPLETED.value,
            token_metrics=TokenMetrics(cost_usd=Decimal(cost), billed=True),
        )

    @staticmethod
    async def _check_at(
        manager: StrategyManager, at: datetime, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import frozen_datetime

        monkeypatch.setattr("printer.core.manager.datetime", frozen_datetime(at))
        monkeypatch.setattr("printer.support.alerts.datetime", frozen_datetime(at))
        await manager._check_api_spend()
        await manager.alert_manager.close()  # drain the fire-and-forget send

    async def test_fires_once_per_utc_day(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import make_settings

        settings = make_settings(
            anthropic_api_key="sk-ant-api03-fake", daily_api_spend_alert_usd="10"
        )
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager = AlertManager("https://hooks.slack.com/services/T/B/X")
        day = self._DAY
        await self._bill(tracking_store, "d1-a", day + timedelta(hours=1), "6")
        posted = httpx.Response(200, request=httpx.Request("POST", "https://x.test"))

        with (
            patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=posted)) as post,
            structlog.testing.capture_logs() as logs,
        ):
            await self._check_at(manager, day + timedelta(hours=2), monkeypatch)
            assert post.call_count == 0  # $6 is under $10
            await self._bill(tracking_store, "d1-b", day + timedelta(hours=3), "5")
            for hour in (4, 5, 23):
                await self._check_at(manager, day + timedelta(hours=hour), monkeypatch)
            assert post.call_count == 1
            assert "$11.00" in post.call_args.kwargs["json"]["text"]

            next_day = day + timedelta(days=1)
            await self._check_at(manager, next_day + timedelta(minutes=5), monkeypatch)
            assert post.call_count == 1  # yesterday's spend doesn't count
            await self._bill(tracking_store, "d2-a", next_day + timedelta(hours=1), "12")
            for hour in (2, 3):
                await self._check_at(manager, next_day + timedelta(hours=hour), monkeypatch)
            assert post.call_count == 2
        # Logged once per crossed day, not every tick after it.
        assert [e["event"] for e in logs].count("api_spend_high") == 2

    async def test_fires_for_a_billed_openai_key_alone(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """custom_openai on an API key bills per token too, with no Anthropic key set."""
        from printer.config import CustomOpenAISettings, OpenAIAuthMode
        from tests.helpers import make_settings

        settings = make_settings(
            custom_openai=CustomOpenAISettings(auth_mode=OpenAIAuthMode.API_KEY, api_key="sk-x"),
            daily_api_spend_alert_usd="10",
        )
        manager = _make_manager(settings, tracking_store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        await self._bill(tracking_store, "gpt", self._DAY + timedelta(hours=1), "12")

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        manager.alert_manager.send_nowait.assert_called_once()
        title, body = manager.alert_manager.send_nowait.call_args.args[1:3]
        assert "Claude" not in title + body
        assert "$12.00" in body

    async def test_inert_without_the_threshold(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.helpers import make_settings

        manager = _make_manager(make_settings(anthropic_api_key="sk-ant-x"), tracking_store)
        query = AsyncMock()
        monkeypatch.setattr(tracking_store, "billed_cost_since", query)

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        query.assert_not_awaited()

    async def test_unbilled_spend_never_alerts(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Subscription and ChatGPT-plan runs aren't billed, so they count for nothing."""
        from printer.tracking._runs import TokenMetrics
        from tests.helpers import make_settings, record_agent_run

        manager = _make_manager(make_settings(daily_api_spend_alert_usd="1"), tracking_store)
        manager.alert_manager.send_nowait = Mock()  # type: ignore[method-assign]
        started = self._DAY + timedelta(hours=1)
        await record_agent_run(
            tracking_store,
            run_id="plan",
            agent_type=AgentRole.AGENT,
            session_id=None,
            cycle_id=None,
            started_at=started,
            ended_at=started,
            duration_ms=1,
            status=AgentRunStatus.COMPLETED.value,
            token_metrics=TokenMetrics(cost_usd=Decimal("50"), billed=False),
        )

        await self._check_at(manager, self._DAY + timedelta(hours=2), monkeypatch)

        manager.alert_manager.send_nowait.assert_not_called()

    async def test_snapshot_loop_runs_the_check(
        self, settings: Settings, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = _make_manager(settings, tracking_store)
        checked = asyncio.Event()

        async def _check() -> None:
            checked.set()

        monkeypatch.setattr("printer.core.manager._SNAPSHOT_INTERVAL", 0.01)
        monkeypatch.setattr(manager, "_check_api_spend", _check)
        manager._start_snapshot_loop()
        try:
            await asyncio.wait_for(checked.wait(), timeout=2)
        finally:
            await manager._stop_snapshot_loop()
