"""Tests for the CLI entry point."""

import asyncio
import base64
import contextlib
import dataclasses
import importlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
import structlog.testing
from dotenv import dotenv_values
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from typer.testing import CliRunner, Result

from printer.brokers import BROKERS, BrokerName
from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.client import KalshiAPIError
from printer.cli import _exit_unless_bindable, app
from printer.cli_ctl import _ALL_SESSIONS, _LIQUIDATE_TIMEOUT
from printer.cli_setup import _setup_codex_auth, _setup_playwright, mode_account
from printer.config import Settings, _secret_env_names
from printer.dashboard.auth import (
    AuthMiddleware,
    LoginRateLimiter,
    hash_password,
    verify_password,
)
from printer.dashboard.routes.api import _serialize_session
from printer.support.retry import BrokerAPIError
from printer.support.types import TradingMode
from printer.tracking._sessions import ReapResult
from printer.tracking.models import Session, SessionStatus
from printer.tracking.store import TrackingStore
from printer.trading.prediction import Balance
from tests.helpers import kalshi_test_pem, loopback_socket, mock_alpaca_client

runner = CliRunner()
_REAL_ENV_EXAMPLE = Path(__file__).parents[1] / ".env.example"


pytestmark = pytest.mark.usefixtures("cli_stubs")


@pytest.fixture(autouse=True)
def server_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`start` opens the server's database before it serves: each test gets its own."""
    db = tmp_path / "printer.db"
    monkeypatch.setattr("printer.support.paths.DB_PATH", db)
    return db


def _alpaca_env() -> dict[str, str]:
    return {
        "ALPACA_API_KEY": "test-key",
        "ALPACA_SECRET_KEY": "test-secret",
        "PRINTER_PASSWORD": "pbkdf2:test-hash",
    }


def _kalshi_env() -> dict[str, str]:
    return {
        "KALSHI_API_KEY_ID": "test-kalshi-key",
        "KALSHI_PRIVATE_KEY": "test-kalshi-pk",
        "ALPACA_API_KEY": "",
        "ALPACA_SECRET_KEY": "",
        "PRINTER_PASSWORD": "pbkdf2:test-hash",
    }


def _mock_broker_cls() -> Mock:
    """Create a mock broker class whose instances expose get_account_summary."""
    mock_broker = AsyncMock()
    balance = Balance(balance=Decimal("500.00"), portfolio_value=Decimal("500.00"))
    mock_broker.get_balance.return_value = balance
    # (equity, buying_power, cash)
    mock_broker.get_account_summary.return_value = (
        balance.portfolio_value,
        balance.balance,
        balance.balance,
    )
    mock_broker.error_types = (RuntimeError, BrokerAPIError)
    mock_broker.refuses_credentials = lambda e: getattr(e, "status_code", None) in (401, 403)
    mock_broker.format_error = lambda e: str(e)
    mock_broker.__aenter__.return_value = mock_broker
    return Mock(return_value=mock_broker)


def _patch_brokers(**builds: Mock) -> Any:
    """Swap the BROKERS entries named by key (alpaca=, kalshi=) so preflight uses mock adapters."""
    return patch.object(
        importlib.import_module("printer.brokers"),
        "BROKERS",
        {
            name: dataclasses.replace(spec, build=builds[name]) if name in builds else spec
            for name, spec in BROKERS.items()
        },
    )


def _mock_store(**overrides: AsyncMock) -> Mock:
    """Create a mock TrackingStore with common async methods."""
    store = Mock()
    store.reap_stale_sessions = AsyncMock(return_value=ReapResult(reaped=0, unclean_sessions=0))
    store.close = AsyncMock()
    for name, value in overrides.items():
        setattr(store, name, value)
    return store


def _fake_uvicorn_run(store: Mock):
    """Create a fake uvicorn.run that simulates the lifespan startup callback."""

    def run(app: object, **kwargs: object) -> None:
        app.state.store = store  # type: ignore[union-attr]
        callback = getattr(app.state, "startup_callback", None)  # type: ignore[union-attr]
        if callback:
            asyncio.run(callback())

    return run


def _dashboard_patches(
    store: Mock,
    manager_cls: Mock | None = None,
):
    """Common patches for tests that go through the dashboard path."""
    mock_lock = Mock()
    mock_lock.__enter__ = Mock(return_value=None)
    mock_lock.__exit__ = Mock(return_value=False)
    return (
        patch(
            "printer.core.manager.StrategyManager",
            manager_cls or Mock(),
        ),
        patch(
            "printer.dashboard.web.create_app",
            return_value=SimpleNamespace(state=SimpleNamespace()),
        ),
        patch("uvicorn.run", side_effect=_fake_uvicorn_run(store)),
        patch("filelock.FileLock", return_value=mock_lock),
    )


def _start(env: dict[str, str], *args: str, **builds: Mock) -> tuple[Result, Mock]:
    """``printer start *args`` with these broker builds: its result and the server's run."""
    manager_patch, app_patch, _, lock_patch = _dashboard_patches(_mock_store())
    with (
        manager_patch,
        app_patch,
        patch("uvicorn.run") as run,
        lock_patch,
        _patch_brokers(**builds),
        patch.dict("os.environ", env),
    ):
        return runner.invoke(app, ["start", *args]), run


class TestStartCommand:
    def test_a_taken_port_exits_before_the_boot_work(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Otherwise boot checks the brokers, migrates and resumes sessions first, then
        logs one bind error."""
        monkeypatch.setattr("printer.cli._exit_unless_bindable", _exit_unless_bindable)
        broker_cls = _mock_broker_cls()
        manager_patch, app_patch, _, lock_patch = _dashboard_patches(_mock_store())
        taken, port = loopback_socket()
        with (
            taken,
            manager_patch,
            app_patch,
            patch("uvicorn.run") as run,
            lock_patch,
            _patch_brokers(alpaca=broker_cls),
            patch.dict("os.environ", _alpaca_env()),
        ):
            result = runner.invoke(app, ["start", "--port", str(port)])

        assert result.exit_code == 1
        assert f"Port {port} is in use" in result.output
        assert "--port" in result.output
        broker_cls.assert_not_called()
        run.assert_not_called()

    @pytest.mark.parametrize("host", ["localhost", ""])
    def test_a_host_the_server_binds_is_not_refused(
        self, monkeypatch: pytest.MonkeyPatch, host: str
    ) -> None:
        """On a server running asyncio's loop, with IPv6 off but ::1 still named
        localhost: the server skips the address it can't assign, and takes "" as
        every interface, so the check must too."""
        monkeypatch.setattr("printer.cli._exit_unless_bindable", _exit_unless_bindable)
        monkeypatch.setattr("uvicorn.Config.get_loop_factory", lambda _: asyncio.new_event_loop)
        resolve = socket.getaddrinfo

        def ipv6_off(name: str | None, port: object, *args: Any, **kwargs: Any) -> Any:
            if name != "localhost":
                return resolve(name, port, *args, **kwargs)
            unassignable = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", port))
            return [unassignable, (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr(socket, "getaddrinfo", ipv6_off)

        result, run = _start(
            _alpaca_env(), "--host", host, "--port", "0", alpaca=_mock_broker_cls()
        )

        assert result.exit_code == 0, result.output
        run.assert_called_once()

    def test_the_port_check_leaves_uvicorns_logging_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Left to its default, building a uvicorn Config gives uvicorn's loggers their
        own handler and stops them propagating, so the server's errors miss the log."""
        uvicorn_log = logging.getLogger("uvicorn")
        monkeypatch.setattr(uvicorn_log, "propagate", True)
        monkeypatch.setattr(uvicorn_log, "handlers", [])

        _exit_unless_bindable("127.0.0.1", 0)

        assert uvicorn_log.propagate
        assert uvicorn_log.handlers == []

    def test_a_second_instance_is_named_before_the_port_it_holds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from filelock import FileLock

        lock_path = tmp_path / "printer.lock"
        monkeypatch.setattr("printer.support.paths.LOCK_PATH", lock_path)
        monkeypatch.setattr("printer.cli._exit_unless_bindable", _exit_unless_bindable)
        taken, port = loopback_socket()
        with (
            FileLock(lock_path),
            taken,
            patch("uvicorn.run") as run,
            patch.dict("os.environ", _alpaca_env()),
        ):
            result = runner.invoke(app, ["start", "--port", str(port)])

        assert result.exit_code == 1
        assert "Another printer instance is already running" in result.output
        assert "in use" not in result.output
        run.assert_not_called()

    def test_requires_password_on_non_localhost(self) -> None:
        env = {
            **_alpaca_env(),
            "PRINTER_PASSWORD": "",
            "KALSHI_API_KEY_ID": "",
            "KALSHI_PRIVATE_KEY": "",
        }
        with (
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", env),
        ):
            result = runner.invoke(app, ["start", "--host", "0.0.0.0"])

        assert result.exit_code == 1
        assert "PRINTER_PASSWORD" in result.output

    def test_a_token_without_a_password_is_a_configuration_error(self) -> None:
        env = {
            **_alpaca_env(),
            "PRINTER_PASSWORD": "",
            "PRINTER_API_TOKEN": "an-api-token-of-at-least-32-characters",
        }
        with patch.dict("os.environ", env):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 1
        output = " ".join(result.output.split())
        assert "PRINTER_API_TOKEN is set without PRINTER_PASSWORD" in output

    def test_localhost_no_password_starts(self) -> None:
        store = _mock_store()
        _, app_patch, uvicorn_patch, lock_patch = _dashboard_patches(store)

        env = {
            **_alpaca_env(),
            "PRINTER_PASSWORD": "",
            "KALSHI_API_KEY_ID": "",
            "KALSHI_PRIVATE_KEY": "",
        }
        with (
            patch("printer.core.manager.StrategyManager", Mock()),
            app_patch,
            uvicorn_patch,
            lock_patch,
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", env),
        ):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 0

    @pytest.mark.parametrize(("mode", "warned"), [(0o644, True), (0o640, True), (0o600, False)])
    def test_warns_when_other_users_can_read_the_env_file(
        self, tmp_path: Path, mode: int, warned: bool
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("")
        env_file.chmod(mode)

        with patch("printer.cli.ENV_FILE", env_file):
            result, _ = _start(_alpaca_env(), alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        assert ("other users can read .env" in result.output) is warned

    @pytest.mark.parametrize(
        ("unrestricted", "in_container", "warned"),
        [("true", False, True), ("false", False, False), ("true", True, False)],
    )
    def test_warns_when_agents_get_a_shell_nothing_confines(
        self, unrestricted: str, in_container: bool, warned: bool
    ) -> None:
        with (
            patch("printer.cli.harden_process", return_value=in_container),
            patch("printer.cli.prepare_server"),
        ):
            env = {**_alpaca_env(), "UNRESTRICTED": unrestricted}
            result, _ = _start(env, alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        assert ("agents get a shell as you" in result.output) is warned

    @pytest.mark.parametrize(("in_container", "warned"), [(False, True), (True, False)])
    def test_warns_of_a_network_bind_only_from_source(
        self, in_container: bool, warned: bool
    ) -> None:
        """In the container the server binds every interface for its port to be
        published at all, and the publishing decides who reaches it."""
        with (
            patch("printer.cli.harden_process", return_value=in_container),
            patch("printer.cli.prepare_server"),
        ):
            result, run = _start(_alpaca_env(), "--host", "0.0.0.0", alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        run.assert_called_once()
        assert ("network-accessible without TLS" in result.output) is warned

    def test_client_address_ignores_forwarded_headers(self) -> None:
        """The login limiter keys on the client address; agents connect from the
        loopback uvicorn would otherwise let set it through X-Forwarded-For."""
        manager_patch, app_patch, _, lock_patch = _dashboard_patches(_mock_store())
        with (
            manager_patch,
            app_patch,
            patch("uvicorn.run") as run,
            lock_patch,
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", _alpaca_env()),
        ):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 0
        assert run.call_args.kwargs["proxy_headers"] is False

    @pytest.mark.parametrize(
        ("value", "detail"),
        [("[ACME]", 'field "portfolio_risk"'), ("", "portfolio_risk.restricted_symbols:")],
    )
    def test_malformed_setting_exits_with_a_config_error(self, value: str, detail: str) -> None:
        """A value that doesn't decode or validate stops start with one message, no traceback."""
        result, run = _start({**_alpaca_env(), "PORTFOLIO_RISK__RESTRICTED_SYMBOLS": value})

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Configuration error:" in result.output
        assert detail in result.output
        run.assert_not_called()

    @pytest.mark.parametrize("handed_over", [True, False])
    def test_agent_spawns_are_confined_only_after_the_container_handoff(
        self, handed_over: bool
    ) -> None:
        _, app_patch, uvicorn_patch, lock_patch = _dashboard_patches(_mock_store())
        with (
            patch("printer.core.manager.StrategyManager") as manager_cls,
            app_patch,
            uvicorn_patch,
            lock_patch,
            patch("printer.cli.harden_process", return_value=handed_over),
            patch("printer.cli.prepare_server") as prepare_server,
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", _alpaca_env()),
        ):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 0, result.output
        settings = manager_cls.call_args.args[0]
        assert settings.agent_sandbox is handed_over
        prepare_server.assert_called_once_with(settings)

    def test_secrets_load_before_the_environment_is_sealed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every secret consumer reads the environment before start seals it: the
        Claude token reaches the credentials (and is then gone from the environment, so
        no child inherits it), the custom_openai API key reaches Settings, and Settings
        is built once, from the unsealed environment."""
        env = {
            **_alpaca_env(),
            "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-a",
            "CUSTOM_OPENAI__AUTH_MODE": "api_key",
            "CUSTOM_OPENAI__API_KEY": "sk-openai",
        }
        settings_saw_secrets: list[bool] = []

        def settings(**kwargs: object) -> Settings:
            settings_saw_secrets.append("ALPACA_SECRET_KEY" in os.environ)
            return Settings(**kwargs)  # type: ignore[arg-type]

        _, app_patch, uvicorn_patch, lock_patch = _dashboard_patches(_mock_store())
        with (
            patch("printer.core.manager.StrategyManager") as manager_cls,
            app_patch,
            uvicorn_patch,
            lock_patch,
            patch("printer.cli_setup.Settings", side_effect=settings),
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", env),
        ):
            result = runner.invoke(app, ["start"])
            assert _secret_env_names(os.environ) == []
            assert "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ

        assert result.exit_code == 0, result.output
        assert settings_saw_secrets == [True]
        (claude,) = manager_cls.call_args.kwargs["credentials"].values()
        assert claude.env()["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-a"
        openai = manager_cls.call_args.args[0].custom_openai
        assert openai.api_key is not None and openai.api_key.get_secret_value() == "sk-openai"

    def test_api_key_replaces_the_subscription_sign_in(self) -> None:
        """With the key set, Settings holds it, the seal strips it from the
        environment, and no Claude credentials are built: every Claude run bills the key."""
        env = {
            **_alpaca_env(),
            "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-a",
            "ANTHROPIC_API_KEY": "sk-ant-api03-fake",
        }
        _, app_patch, uvicorn_patch, lock_patch = _dashboard_patches(_mock_store())
        with (
            patch("printer.core.manager.StrategyManager") as manager_cls,
            app_patch,
            uvicorn_patch,
            lock_patch,
            patch("printer.brokers.alpaca.broker.AlpacaClient", return_value=mock_alpaca_client()),
            patch.dict("os.environ", env),
        ):
            result = runner.invoke(app, ["start"])
            assert "ANTHROPIC_API_KEY" not in os.environ

        assert result.exit_code == 0, result.output
        settings, kwargs = manager_cls.call_args.args[0], manager_cls.call_args.kwargs
        assert settings.anthropic_api_key.get_secret_value() == "sk-ant-api03-fake"
        assert kwargs["credentials"] == {}


class TestTradingModeGuard:
    @pytest.mark.parametrize(
        ("recorded", "requested"),
        [(TradingMode.PAPER, TradingMode.LIVE), (TradingMode.LIVE, TradingMode.PAPER)],
    )
    def test_a_database_starts_only_in_the_mode_it_first_booted_in(
        self, server_db: Path, recorded: TradingMode, requested: TradingMode
    ) -> None:
        """The refusal comes before the server runs, so before its boot sweep,
        resumes and reconciliation."""
        for _ in range(2):
            result, run = self._boot(recorded)
            assert result.exit_code == 0, result.output
            run.assert_called_once()

        with structlog.testing.capture_logs() as logs:
            result, run = self._boot(requested)

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        run.assert_not_called()
        assert (
            f"Error: The database {server_db} belongs to the {recorded} broker account, "
            f"and TRADING_MODE is {requested}, so Printer won't start on it." in result.output
        )
        assert "Starting dashboard" not in result.output
        assert f"To keep using it, set TRADING_MODE={recorded}." in result.output
        assert "see docs/operations.md#going-live" in result.output
        assert ("liquidate its sessions" in result.output) is (recorded is TradingMode.LIVE)
        [refusal] = [e for e in logs if e["event"] == "trading_mode_mismatch"]
        assert (refusal["recorded"], refusal["requested"]) == (recorded, requested)

    @pytest.mark.parametrize("mode", list(TradingMode))
    def test_a_demo_database_starts_in_no_mode(self, server_db: Path, mode: TradingMode) -> None:
        """The demo's synthetic sessions belong to no broker account: a real start on
        its database is refused before the server runs, in either mode."""

        async def mark_demo() -> None:
            async with await TrackingStore.create(server_db) as store:
                await store.claim_for_demo()

        asyncio.run(mark_demo())
        result, run = self._boot(mode)

        assert result.exit_code == 1
        run.assert_not_called()
        assert f"Error: The database {server_db} holds the demo's synthetic sessions" in (
            result.output
        )
        assert "Starting dashboard" not in result.output

    @staticmethod
    def _boot(mode: TradingMode) -> tuple[Result, Mock]:
        return _start({**_alpaca_env(), "TRADING_MODE": mode.value}, alpaca=_mock_broker_cls())


class TestKalshiOnlyStartup:
    def test_kalshi_only_preflight_succeeds(self) -> None:
        """Kalshi-only credentials should not crash the CLI preflight."""
        result, _ = _start(_kalshi_env(), kalshi=_mock_broker_cls())

        assert result.exit_code == 0
        assert "Kalshi connected" in result.output
        assert "Alpaca connected" not in result.output

    def test_kalshi_preflight_failure_non_fatal(self) -> None:
        """Kalshi connection failure should warn but still start the dashboard."""
        kalshi = _mock_broker_cls()
        kalshi.return_value.get_account_summary.side_effect = RuntimeError("unreachable")

        result, _ = _start(_kalshi_env(), kalshi=kalshi)

        assert result.exit_code == 0
        assert "Kalshi connection failed: unreachable" in result.output

    def test_keys_that_dont_load_stop_start_with_one_line(self) -> None:
        """The server builds every configured broker, so such keys would stop its
        startup anyway, with a traceback and after the boot work."""
        error = ValueError("Unable to load PEM file")

        result, run = _start(_kalshi_env(), kalshi=Mock(side_effect=error))

        assert result.exit_code == 1
        assert "Kalshi keys don't load: Unable to load PEM file" in result.output
        assert "will fail until" not in result.output
        run.assert_not_called()


class TestBrokerPreflight:
    def test_a_broker_with_no_answer_warns_and_boot_continues(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        broker_cls = _mock_broker_cls()
        broker = broker_cls.return_value
        broker.get_account_summary.side_effect = asyncio.Event().wait
        monkeypatch.setattr("printer.cli._PREFLIGHT_TIMEOUT_SECONDS", 0.05)

        result, run = _start(_kalshi_env(), kalshi=broker_cls)

        assert result.exit_code == 0, result.output
        assert "Kalshi connection failed: no answer within 0.05s" in result.output
        broker.close.assert_awaited_once()
        run.assert_called_once()

    def test_brokers_are_checked_concurrently(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both checks wait at one two-party barrier: run in sequence, each hits the bound."""
        summary = (Decimal("500.00"), Decimal("500.00"), Decimal("500.00"))
        barrier = asyncio.Barrier(2)

        async def meet() -> tuple[Decimal, Decimal, Decimal]:
            await barrier.wait()
            return summary

        alpaca_cls, kalshi_cls = _mock_broker_cls(), _mock_broker_cls()
        alpaca_cls.return_value.get_account_summary.side_effect = meet
        kalshi_cls.return_value.get_account_summary.side_effect = meet
        monkeypatch.setattr("printer.cli._PREFLIGHT_TIMEOUT_SECONDS", 1.0)

        result, _ = _start({**_kalshi_env(), **_alpaca_env()}, alpaca=alpaca_cls, kalshi=kalshi_cls)

        assert result.exit_code == 0, result.output
        assert "Alpaca connected" in result.output
        assert "Kalshi connected" in result.output

    @pytest.mark.parametrize(
        ("broker", "mode", "status", "this", "other"),
        [
            ("alpaca", TradingMode.PAPER, 401, "paper", "live"),
            ("alpaca", TradingMode.LIVE, 403, "live", "paper"),
            ("kalshi", TradingMode.PAPER, 401, "demo", "production"),
            ("kalshi", TradingMode.LIVE, 401, "production", "demo"),
        ],
    )
    def test_refused_keys_name_the_mode_and_the_usual_cause(
        self, broker: str, mode: TradingMode, status: int, this: str, other: str
    ) -> None:
        """Boot goes on, since an outage at boot must not strand sessions."""
        broker_cls = _mock_broker_cls()
        broker_cls.return_value.get_account_summary.side_effect = BrokerAPIError(
            status,
            f"API error {status}: request is not authorized\n",  # as Alpaca's body ends
        )
        env = _alpaca_env() if broker == "alpaca" else _kalshi_env()

        result, run = _start({**env, "TRADING_MODE": mode.value}, **{broker: broker_cls})

        assert result.exit_code == 0, result.output
        name = broker.capitalize()
        assert f"{name} connection failed: API error {status}" in result.output
        assert (
            f"request is not authorized\n{name} refused these keys. TRADING_MODE is {mode}, so "
            f"they must be your {name} {this} account's keys: {other} keys are a different pair"
        ) in result.output
        run.assert_called_once()

    @pytest.mark.parametrize(("status", "kept"), [(401, True), (503, False)])
    def test_the_server_keeps_which_brokers_refused_their_keys(
        self, status: int, kept: bool
    ) -> None:
        """The dashboard and a fresh start read it: keys the broker refused, never an
        outage, which may pass."""
        broker_cls = _mock_broker_cls()
        broker_cls.return_value.get_account_summary.side_effect = BrokerAPIError(
            status, f"API error {status}: request is not authorized\n"
        )
        manager_cls = Mock()
        manager_patch, app_patch, _, lock_patch = _dashboard_patches(_mock_store(), manager_cls)
        with (
            manager_patch,
            app_patch,
            patch("uvicorn.run"),
            lock_patch,
            _patch_brokers(alpaca=broker_cls),
            patch.dict("os.environ", _alpaca_env()),
        ):
            result = runner.invoke(app, ["start"])

        assert result.exit_code == 0, result.output
        refused = manager_cls.call_args.kwargs["refused_keys"]
        if not kept:
            assert refused == {}
            return
        assert list(refused) == [BrokerName.ALPACA]
        assert refused[BrokerName.ALPACA].startswith(
            "API error 401: request is not authorized\nAlpaca refused these keys."
        )

    @pytest.mark.parametrize("broker", list(BROKERS))
    def test_every_broker_names_each_modes_account(self, broker: BrokerName) -> None:
        """The hint is built on a refusal at boot, where a missing name would raise."""
        paper, live = (mode_account(broker, mode).name for mode in TradingMode)
        assert paper != live

    @pytest.mark.parametrize(
        "error",
        [
            KalshiAPIError(403, "<html>Request blocked.</html>"),
            KalshiAPIError(401, '{"error":{"code":"header_timestamp_expired"}}'),
        ],
        ids=["cdn-block", "clock-skew"],
    )
    def test_a_block_or_a_clock_problem_doesnt_blame_the_keys(self, error: KalshiAPIError) -> None:
        """Followed, the hint would send an operator to replace keys that work."""
        env = {**_kalshi_env(), "KALSHI_PRIVATE_KEY": kalshi_test_pem()}
        with patch.object(KalshiBroker, "get_account_summary", AsyncMock(side_effect=error)):
            result, _ = _start(env)

        assert result.exit_code == 0, result.output
        assert f"Kalshi connection failed: HTTP {error.status_code}" in result.output
        assert "refused these keys" not in result.output

    def test_another_broker_error_carries_no_key_hint(self) -> None:
        broker_cls = _mock_broker_cls()
        broker_cls.return_value.get_account_summary.side_effect = BrokerAPIError(503, "down")

        result, _ = _start(_alpaca_env(), alpaca=broker_cls)

        assert "Alpaca connection failed: down" in result.output
        assert "refused these keys" not in result.output

    def test_a_malformed_answer_warns_and_the_other_broker_still_prints(self) -> None:
        """A non-JSON 2xx body raises outside the broker's error_types."""
        alpaca_cls, kalshi_cls = _mock_broker_cls(), _mock_broker_cls()
        kalshi_cls.return_value.get_account_summary.side_effect = ValueError("malformed body")

        result, run = _start(
            {**_kalshi_env(), **_alpaca_env()}, alpaca=alpaca_cls, kalshi=kalshi_cls
        )

        assert result.exit_code == 0, result.output
        assert "Alpaca connected" in result.output
        assert "Kalshi connection failed: ValueError: malformed body" in result.output
        kalshi_cls.return_value.close.assert_awaited_once()
        run.assert_called_once()


class TestBackupDbCommand:
    def test_backs_up_without_pruning(
        self, tmp_path: Path, server_db: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The server's backup loop owns retention: a manual backup keeps every
        earlier one, whatever the configured retention."""
        import sqlite3

        with sqlite3.connect(server_db) as conn:
            conn.execute("CREATE TABLE t (x INTEGER)")
        conn.close()
        earlier = [tmp_path / "backups" / f"printer-2026010{d}T000000Z.db.gz" for d in (1, 2)]
        earlier[0].parent.mkdir()
        for path in earlier:
            path.write_bytes(b"x")
        monkeypatch.setenv("DB_BACKUP_KEEP_LAST", "1")

        result = runner.invoke(app, ["backup-db"])

        assert result.exit_code == 0, result.output
        assert len(list((tmp_path / "backups").glob("printer-*.db.gz"))) == 3


_TYPED_PASSWORD = "correct horse battery"
_STORED_HASH = "pbkdf2:sha256:600000:00:00"


def _setup_without_a_terminal(tmp_path: Path) -> subprocess.Popen[bytes]:
    """``printer setup`` as a coding agent's shell runs it: input through a pipe, and
    no terminal for getpass to open, so it reads that pipe too."""
    (tmp_path / ".env.example").write_text("PRINTER_PASSWORD=\n")
    return subprocess.Popen(
        [sys.executable, "-m", "printer", "setup"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=True,
    )


class TestSetupWithoutATerminal:
    @pytest.mark.parametrize("piped", [b"", b"y\n"], ids=["first_prompt", "password_prompt"])
    def test_end_of_input_says_how_to_configure_instead(self, tmp_path: Path, piped: bytes) -> None:
        setup = _setup_without_a_terminal(tmp_path)
        try:
            out, _ = setup.communicate(piped, timeout=60)
        finally:
            setup.kill()

        assert setup.returncode == 1
        shown = " ".join(out.decode().split())
        assert shown.endswith(
            "printer setup needs a terminal. Without one, fill in .env as .env.example "
            "describes, then have a person run uv run printer setup for the model sign-ins."
        )
        assert "Aborted" not in shown and "Traceback" not in shown

    @pytest.mark.timeout(60)
    def test_a_piped_short_password_ends_setup_at_once(self, tmp_path: Path) -> None:
        """``yes | printer setup``: "y" asks for a password, and "y" again is too short.
        No one is there to retype it, so setup ends there rather than asking for ever."""
        setup = _setup_without_a_terminal(tmp_path)
        stdin, stdout = setup.stdin, setup.stdout
        assert stdin is not None and stdout is not None

        def answer_y_for_ever() -> None:
            with contextlib.suppress(OSError, ValueError):
                while True:
                    stdin.write(b"y\n" * 64)

        threading.Thread(target=answer_y_for_ever, daemon=True).start()
        deadline = threading.Timer(30, setup.kill)
        deadline.start()
        try:
            out = stdout.read()
            setup.wait()
        finally:
            deadline.cancel()
            setup.kill()
            setup.wait()
            stdout.close()
            with contextlib.suppress(OSError):
                stdin.close()

        assert setup.returncode == 1
        shown = " ".join(out.decode().split())
        assert shown.count("Too short") == 1
        assert shown.endswith(
            "Too short: a dashboard password needs at least 15 characters. Pressing Enter at "
            "its prompt generates one."
        )


@pytest.mark.timeout(60)
def test_a_short_password_typed_at_the_terminal_is_asked_again(tmp_path: Path) -> None:
    """``printer setup < answers`` at a terminal: getpass reads the password from the
    terminal, where the person can retype it."""
    master, terminal = os.openpty()
    (tmp_path / ".env.example").write_text("PRINTER_PASSWORD=\n")
    take_terminal = (
        f"import fcntl, runpy, termios; fcntl.ioctl({terminal}, termios.TIOCSCTTY, 0); "
        "runpy.run_module('printer', run_name='__main__', alter_sys=True)"
    )
    setup = subprocess.Popen(
        [sys.executable, "-c", take_terminal, "setup"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        pass_fds=(terminal,),
        start_new_session=True,
    )
    os.close(terminal)
    try:
        assert setup.stdin is not None
        setup.stdin.write(b"y\n")
        setup.stdin.flush()
        # The terminal's output is read to the end: the session can't exit before it is.
        for shown_last, typed in [
            (b"one): ", "short"),
            (b"one): ", _TYPED_PASSWORD),
            (b"Confirm:  ", _TYPED_PASSWORD),
            (b"\n", None),
        ]:
            shown = b""
            while not shown.endswith(shown_last):
                read = os.read(master, 1024)
                assert read, shown
                shown += read
            if typed is not None:
                os.write(master, f"{typed}\n".encode())
        out, _ = setup.communicate(timeout=30)
    finally:
        setup.kill()
        os.close(master)

    assert "use at least 15 characters" in " ".join(out.decode().split())
    stored = dotenv_values(tmp_path / ".env")["PRINTER_PASSWORD"] or ""
    assert verify_password(_TYPED_PASSWORD, stored)


class TestSetupCommand:
    def test_creates_env_from_example(self, tmp_path: Path) -> None:
        example = tmp_path / ".env.example"
        example.write_text("ALPACA_API_KEY=your_api_key_here\nPRINTER_PASSWORD=\n")
        env_file = tmp_path / ".env"

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", example),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai, n = skip token
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0
        assert env_file.read_text() == example.read_text()
        assert env_file.stat().st_mode & 0o777 == 0o600
        assert "Created .env" in result.output

    def test_skips_env_creation_if_exists(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ALPACA_API_KEY=real\nALPACA_SECRET_KEY=real\nPRINTER_PASSWORD=\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai, n = skip token
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0
        assert "already exists" in result.output

    @pytest.mark.parametrize(
        ("add_token", "after"), [(True, 0o600), (False, 0o644)], ids=["copied-by-hand", "only-read"]
    )
    def test_a_key_setup_writes_leaves_env_owner_only(
        self, tmp_path: Path, add_token: bool, after: int
    ) -> None:
        """A .env copied by hand from .env.example is readable by others; one setup only
        reads keeps its mode."""
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        env_file.chmod(0o644)
        token = f"y\n{_CLAUDE_TOKEN}\n\n\n" if add_token else "n\n"

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai
            result = runner.invoke(app, ["setup"], input=f"n\nn\nn\n{token}")

        assert result.exit_code == 0, result.output
        assert ("CLAUDE_CODE_OAUTH_TOKEN" in dotenv_values(env_file)) is add_token
        assert env_file.stat().st_mode & 0o777 == after

    def test_writes_password_hash_to_env(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ALPACA_API_KEY=test\nALPACA_SECRET_KEY=test\nPRINTER_PASSWORD=\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("getpass.getpass", side_effect=[_TYPED_PASSWORD, _TYPED_PASSWORD]),
        ):
            # y = set password, n = skip broker keys, n = skip custom_openai, n = skip token
            result = runner.invoke(app, ["setup"], input="y\nn\nn\nn\n")

        assert result.exit_code == 0
        stored = dotenv_values(env_file)["PRINTER_PASSWORD"] or ""
        assert stored.startswith("pbkdf2:")
        assert verify_password(_TYPED_PASSWORD, stored)

    def test_enter_takes_a_generated_password_shown_once(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("getpass.getpass", side_effect=[""]) as prompt,
        ):
            result = runner.invoke(app, ["setup"], input="y\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        (generated,) = re.findall(r"^  ([A-Za-z0-9]{22})$", result.output, re.M)
        assert result.output.count(generated) == 1
        assert "it won't be shown again" in " ".join(result.output.split())
        assert prompt.call_count == 1
        stored = dotenv_values(env_file)["PRINTER_PASSWORD"] or ""
        assert stored.startswith("pbkdf2:")
        assert verify_password(generated, stored)
        assert generated not in env_file.read_text()

    def test_a_short_password_is_refused_and_asked_again(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        short = _TYPED_PASSWORD[:14]

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("printer.cli_setup._a_person_types_the_password", return_value=True),
            patch("getpass.getpass", side_effect=[short, _TYPED_PASSWORD, _TYPED_PASSWORD]),
        ):
            result = runner.invoke(app, ["setup"], input="y\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        output = " ".join(result.output.split())
        assert "use at least 15 characters. An agent in the container can reach the login" in output
        stored = dotenv_values(env_file)["PRINTER_PASSWORD"] or ""
        assert verify_password(_TYPED_PASSWORD, stored)
        assert not verify_password(short, stored)

    @pytest.mark.parametrize(
        ("env_text", "enters", "shown"),
        [
            # Enter at "Change it?" and at the API token offer.
            (f"PRINTER_PASSWORD={_STORED_HASH}\n", 2, "Not set (ctl sends the password hash)"),
            ("PRINTER_PASSWORD=\n", 1, "Not set (optional on localhost)"),
        ],
    )
    def test_enter_through_the_password_step_changes_nothing(
        self, tmp_path: Path, env_text: str, enters: int, shown: str
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(env_text)

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("getpass.getpass") as prompt,
        ):
            result = runner.invoke(app, ["setup"], input="\n" * enters + "n\nn\nn\n")

        assert result.exit_code == 0, result.output
        prompt.assert_not_called()
        assert shown in result.output
        assert env_file.read_text() == env_text

    def test_a_new_password_comes_with_an_api_token(self, tmp_path: Path) -> None:
        example = tmp_path / ".env.example"
        example.write_text(_REAL_ENV_EXAMPLE.read_text())
        env_file = tmp_path / ".env"

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", example),
            patch("getpass.getpass", side_effect=[""]),
        ):
            result = runner.invoke(app, ["setup"], input="y\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        values = dotenv_values(env_file)
        assert (values["PRINTER_PASSWORD"] or "").startswith("pbkdf2:")
        token = values["PRINTER_API_TOKEN"] or ""
        assert len(token) == 43
        assert token not in result.output
        assert env_file.stat().st_mode & 0o777 == 0o600
        output = " ".join(result.output.split())
        assert "Copy its PRINTER_API_TOKEN line into the env file of any other machine" in output
        assert "Add an API token" not in output

    @pytest.mark.parametrize("answer", ["y", "n"])
    def test_an_existing_password_is_offered_a_token(self, tmp_path: Path, answer: str) -> None:
        env_file = tmp_path / ".env"
        env_text = f"PRINTER_PASSWORD={_STORED_HASH}\n"
        env_file.write_text(env_text)
        env_file.chmod(0o600)

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            result = runner.invoke(app, ["setup"], input=f"n\n{answer}\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        assert "Add an API token for printer ctl and scripts" in result.output
        values = dotenv_values(env_file)
        assert values["PRINTER_PASSWORD"] == _STORED_HASH
        if answer == "y":
            assert len(values["PRINTER_API_TOKEN"] or "") == 43
            assert env_file.stat().st_mode & 0o777 == 0o600
        else:
            assert env_file.read_text() == env_text

    def test_a_replaced_password_keeps_the_api_token(self, tmp_path: Path) -> None:
        kept = "an-api-token-kept-across-a-new-password"
        env_file = tmp_path / ".env"
        env_file.write_text(f"PRINTER_PASSWORD={_STORED_HASH}\nPRINTER_API_TOKEN={kept}\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("getpass.getpass", side_effect=[""]),
        ):
            result = runner.invoke(app, ["setup"], input="y\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        values = dotenv_values(env_file)
        assert values["PRINTER_PASSWORD"] != _STORED_HASH
        assert values["PRINTER_API_TOKEN"] == kept
        assert "API token" not in result.output.split("Configuration")[0]

    def test_detects_placeholder_keys(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "ALPACA_API_KEY=your_api_key_here\n"
            "ALPACA_SECRET_KEY=your_secret_key_here\n"
            "PRINTER_PASSWORD=\n"
        )

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai, n = skip token
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0
        assert "Not configured" in result.output

    @pytest.mark.parametrize(
        ("value", "detail"),
        [("[ACME]", 'field "portfolio_risk"'), ("", "portfolio_risk.restricted_symbols:")],
    )
    def test_summary_reports_a_setting_that_fails_to_load(
        self, tmp_path: Path, value: str, detail: str
    ) -> None:
        """The summary names the bad setting instead of calling configured brokers missing."""
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        env = {**_alpaca_env(), "PORTFOLIO_RISK__RESTRICTED_SYMBOLS": value}

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch.dict("os.environ", env),
        ):
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Configuration error:" in result.output
        assert detail in result.output
        assert "Not configured" not in result.output

    @pytest.mark.parametrize(("mode", "shown"), [("live", "LIVE"), ("paper", "Paper")])
    def test_summary_shows_the_mode_the_settings_load(
        self, tmp_path: Path, mode: str, shown: str
    ) -> None:
        """A mode set outside .env (e.g. exported in the shell) is the one reported."""
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch.dict("os.environ", {**_alpaca_env(), "TRADING_MODE": mode}),
        ):
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0
        row = next(line for line in result.output.splitlines() if "Trading mode" in line)
        assert shown in row

    def test_password_mismatch_exits(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ALPACA_API_KEY=test\nPRINTER_PASSWORD=\n")

        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("getpass.getpass", side_effect=[_TYPED_PASSWORD, f"{_TYPED_PASSWORD}!"]),
        ):
            result = runner.invoke(app, ["setup"], input="y\n")

        assert result.exit_code == 1
        assert "do not match" in result.output


class TestSetupBrokerKeys:
    """setup's broker step: keys for the mode .env is in, checked with the boot's call."""

    @pytest.fixture
    def env_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        for spec in BROKERS.values():
            for var in spec.env_keys:
                monkeypatch.delenv(var, raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        env_file.chmod(0o600)
        monkeypatch.setattr("printer.cli_setup.ENV_FILE", env_file)
        monkeypatch.setattr("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example")
        return env_file

    @staticmethod
    def _setup(*answers: str, **builds: Mock) -> Result:
        """Run setup: no password, then *answers*, then no Claude token, no custom_openai."""
        with _patch_brokers(**builds):
            return runner.invoke(app, ["setup"], input="\n".join(["n", *answers, "n", "n", ""]))

    @pytest.mark.parametrize("broker", list(BROKERS))
    def test_each_key_variable_is_a_setting(self, broker: BrokerName) -> None:
        """The step checks entered keys under the setting each variable loads into."""
        assert {var.lower() for var in BROKERS[broker].env_keys} <= set(Settings.model_fields)

    def test_adds_paper_keys_that_work(self, env_file: Path) -> None:
        alpaca = _mock_broker_cls()

        result = self._setup("y", "y", "PK-id", "sk-secret", "n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert "Add Alpaca paper keys?" in result.output
        assert "Alpaca paper keys work" in result.output
        assert "PK-id" not in result.output and "sk-secret" not in result.output
        checked = alpaca.call_args.args[0]
        assert checked.alpaca_api_key.get_secret_value() == "PK-id"
        assert env_file.stat().st_mode & 0o777 == 0o600
        settings = Settings(_env_file=env_file)
        assert settings.alpaca_api_key.get_secret_value() == "PK-id"
        assert settings.alpaca_secret_key.get_secret_value() == "sk-secret"
        assert "TRADING_MODE" not in env_file.read_text()

    def test_a_key_that_would_read_back_changed_is_asked_again(self, env_file: Path) -> None:
        """.env expands ${...} inside any value, quoted or not."""
        alpaca = _mock_broker_cls()

        result = self._setup("y", "y", "PK${HOME}id", "PK-id", "sk-secret", "n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert Settings(_env_file=env_file).alpaca_api_key.get_secret_value() == "PK-id"
        assert "PK${HOME}id" not in result.output

    def test_kalshi_key_file_round_trips(self, env_file: Path, tmp_path: Path) -> None:
        """The key is several lines: setup reads its file and writes it in a form that loads."""
        from printer.brokers.kalshi.auth import KalshiAuth

        pem = kalshi_test_pem()
        (tmp_path / "kalshi.key").write_text(pem)
        kalshi = _mock_broker_cls()

        result = self._setup(
            "y", "n", "y", "kalshi-id", str(tmp_path / "kalshi.key"), kalshi=kalshi
        )

        assert result.exit_code == 0, result.output
        assert "Add Kalshi demo keys?" in result.output
        assert "PRIVATE KEY" not in result.output
        settings = Settings(_env_file=env_file)
        assert settings.kalshi_private_key.get_secret_value() == pem.strip()
        KalshiAuth("kalshi-id", settings.kalshi_private_key.get_secret_value())

    def test_keys_a_person_commented_out_are_kept_and_the_new_ones_appended(
        self, env_file: Path, tmp_path: Path
    ) -> None:
        """Switching to live, a person parks the paper keys as comments: they survive
        byte for byte."""
        (tmp_path / ".env.example").write_text(_REAL_ENV_EXAMPLE.read_text())
        parked = (
            "TRADING_MODE=live\n"
            "# Alpaca API keys (paper keys kept for switching back)\n"
            "# ALPACA_API_KEY='PKPAPER123'\n"
            "# ALPACA_SECRET_KEY='paper-secret-xyz'\n"
        )
        env_file.write_text(parked)

        result = self._setup("y", "y", "AKLIVE999", "live-secret", "n", alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        assert env_file.read_text() == (
            f"{parked}ALPACA_API_KEY='AKLIVE999'\nALPACA_SECRET_KEY='live-secret'\n"
        )

    def test_live_mode_asks_for_live_keys_and_leaves_the_mode(self, env_file: Path) -> None:
        env_file.write_text("TRADING_MODE=live\nPRINTER_PASSWORD=\n")

        result = self._setup("y", "y", "AK-id", "live-secret", "n", alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        assert "Add Alpaca live keys (these trade real money)?" in result.output
        assert "Kalshi production keys" in result.output
        assert env_file.read_text().startswith("TRADING_MODE=live\n")

    @pytest.mark.parametrize(("choice", "saved"), [("2", True), ("3", False)])
    def test_refused_keys_say_why_and_save_only_when_asked(
        self, env_file: Path, choice: str, saved: bool
    ) -> None:
        alpaca = _mock_broker_cls()
        alpaca.return_value.get_account_summary.side_effect = BrokerAPIError(401, "unauthorized")

        result = self._setup("y", "y", "AK-live", "live-secret", choice, "n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert "Alpaca refused these keys. TRADING_MODE is paper" in result.output
        assert "AK-live" not in result.output and "live-secret" not in result.output
        assert ("AK-live" in env_file.read_text()) is saved

    def test_a_key_that_doesnt_load_is_never_saved(self, env_file: Path, tmp_path: Path) -> None:
        """Saved, it would stop every boot: the server builds each configured broker."""
        (tmp_path / "wrong.key").write_text("not a private key\n")

        result = self._setup("y", "n", "y", "kalshi-id", str(tmp_path / "wrong.key"), "2", "n")

        assert result.exit_code == 0, result.output
        assert "KALSHI" not in env_file.read_text()
        assert "Save anyway" not in result.output
        assert "Kalshi demo keys don't load" in result.output

    def test_reentered_keys_replace_the_refused_ones(self, env_file: Path) -> None:
        alpaca = _mock_broker_cls()
        alpaca.return_value.get_account_summary.side_effect = [
            BrokerAPIError(401, "unauthorized"),
            (Decimal("1"), Decimal("1"), Decimal("1")),
        ]

        result = self._setup("y", "y", "bad", "bad", "1", "PK-good", "good", "n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert dotenv_values(env_file)["ALPACA_API_KEY"] == "PK-good"

    def test_keys_already_set_are_kept_or_checked(self, env_file: Path) -> None:
        env_file.write_text("ALPACA_API_KEY=PK-set\nALPACA_SECRET_KEY=sk-set\nPRINTER_PASSWORD=\n")
        before = env_file.read_text()
        alpaca = _mock_broker_cls()

        result = self._setup("y", "2", "1", "n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert "Alpaca keys are set; paper trading needs your paper account's." in result.output
        assert "Alpaca paper keys work" in result.output
        assert env_file.read_text() == before

    def test_a_mistyped_choice_is_asked_again(self, env_file: Path) -> None:
        env_file.write_text("ALPACA_API_KEY=PK-set\nALPACA_SECRET_KEY=sk-set\nPRINTER_PASSWORD=\n")

        result = self._setup("y", "x", "2", "1", "n", alpaca=_mock_broker_cls())

        assert result.exit_code == 0, result.output
        assert result.output.count("[1] Keep  [2] Check  [3] Replace [1]: ") == 3
        assert result.output.count("Enter one of: 1, 2, 3.\n") == 1
        assert "Alpaca paper keys work" in result.output

    def test_skipped_writes_nothing(self, env_file: Path) -> None:
        before = env_file.read_text()
        alpaca = _mock_broker_cls()

        result = self._setup("n", alpaca=alpaca)

        assert result.exit_code == 0, result.output
        assert env_file.read_text() == before
        alpaca.assert_not_called()


class TestCodexSetup:
    """setup's Codex step copies a sign-in into .env only when asked to."""

    @pytest.fixture
    def signed_in(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """A Codex CLI on PATH, signed in, and an empty .env; returns the .env."""
        codex_home = tmp_path / "example-codex-home"
        codex_home.mkdir()
        (codex_home / "auth.json").write_text('{"tokens": {"refresh_token": "example-refresh"}}')
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        env_file = tmp_path / ".env"
        env_file.write_text("")
        monkeypatch.setattr("printer.cli_setup.shutil.which", lambda _: "/example/bin/codex")
        monkeypatch.setattr("printer.cli_setup.ENV_FILE", env_file)
        return env_file

    @staticmethod
    def _answer(monkeypatch: pytest.MonkeyPatch, *answers: bool) -> list[str]:
        """Answer setup's yes/no questions in order; returns the questions asked."""
        asked: list[str] = []
        replies = iter(answers)

        def confirm(question: str, **_: object) -> bool:
            asked.append(question)
            return next(replies)

        monkeypatch.setattr("printer.cli_setup.typer.confirm", confirm)
        return asked

    def test_declining_leaves_the_personal_sign_in_out_of_env(
        self, signed_in: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second copy of one refresh token signs out whichever side refreshes
        second, and .env is the file people copy to a server."""
        asked = self._answer(monkeypatch, False, False)

        assert _setup_codex_auth(has_codex_env=False) is False

        assert signed_in.read_text() == ""
        assert asked[-1].startswith("Copy this Codex sign-in into .env?")

    def test_enter_declines_the_codex_login(
        self, signed_in: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """codex login opens a browser, which only a yes should do."""
        (Path(os.environ["CODEX_HOME"]) / "auth.json").unlink()
        defaults: list[object] = []

        def enter(question: str, *, default: bool) -> bool:
            defaults.append(default)
            return default

        monkeypatch.setattr("printer.cli_setup.typer.confirm", enter)
        ran: list[object] = []
        monkeypatch.setattr("printer.cli_setup.subprocess.run", lambda *a, **k: ran.append(a))

        assert _setup_codex_auth(has_codex_env=False) is False

        assert defaults == [False]
        assert ran == []

    @pytest.mark.parametrize("login", [False, True], ids=["declined", "ran"])
    def test_no_sign_in_file_is_mentioned_only_after_a_login(
        self,
        signed_in: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        login: bool,
    ) -> None:
        """After a No there's nothing to report; after a login that wrote nothing, that is
        the news."""
        (Path(os.environ["CODEX_HOME"]) / "auth.json").unlink()
        self._answer(monkeypatch, login)
        monkeypatch.setattr("printer.cli_setup.subprocess.run", lambda *a, **k: Mock(returncode=0))

        assert _setup_codex_auth(has_codex_env=False) is False

        assert ("skipping .env mirror" in capsys.readouterr().out) is login

    def test_agreeing_copies_it(self, signed_in: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._answer(monkeypatch, False, True)

        assert _setup_codex_auth(has_codex_env=False) is True

        copied = dotenv_values(signed_in)["PRINTER_CODEX_CLI_AUTH"]
        assert copied is not None
        assert b"example-refresh" in base64.b64decode(copied)

    def test_the_summary_shows_a_sign_in_left_out_of_env(self, signed_in: Path) -> None:
        """A local Printer reads the sign-in itself, so the summary doesn't call it missing."""
        signed_in.write_text("PRINTER_PASSWORD=\n")
        with (
            patch("printer.cli_setup.ENV_FILE", signed_in),
            patch("printer.cli_setup._ENV_EXAMPLE", signed_in.parent / ".env.example"),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai, n = no Claude token
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        [row] = [line for line in result.output.splitlines() if "│ Codex CLI auth" in line]
        assert "Signed in" in row

    def test_the_summary_says_when_the_codex_cli_is_missing(
        self, signed_in: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sign-in file alone doesn't run the codex harness."""
        signed_in.write_text("PRINTER_PASSWORD=\n")
        monkeypatch.setattr("printer.cli_setup.shutil.which", lambda _: None)
        with patch("printer.cli_setup._ENV_EXAMPLE", signed_in.parent / ".env.example"):
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        [row] = [line for line in result.output.splitlines() if "│ Codex CLI auth" in line]
        assert "codex CLI isn't on PATH" in row

    @pytest.mark.parametrize(
        ("answer", "kept_in_env", "row"),
        [
            ("", "old", "Configured — auth.json in .env"),
            ("replace", "current", "Configured — auth.json in .env"),
            ("remove", None, "Signed in"),
            ("x\nremove", None, "Signed in"),
        ],
        ids=["keep-by-default", "replace", "remove", "mistyped-then-remove"],
    )
    def test_a_copy_already_in_env_is_kept_replaced_or_removed(
        self,
        signed_in: Path,
        monkeypatch: pytest.MonkeyPatch,
        answer: str,
        kept_in_env: str | None,
        row: str,
    ) -> None:
        """setup keeps a Codex sign-in already copied into .env unless told to replace
        or remove it."""
        old = base64.b64encode(b'{"tokens": {"refresh_token": "example-old"}}').decode()
        signed_in.write_text(f"PRINTER_PASSWORD=\nPRINTER_CODEX_CLI_AUTH={old}\n")
        monkeypatch.setattr("printer.cli_setup._setup_codex_auth", _setup_codex_auth)
        with patch("printer.cli_setup._ENV_EXAMPLE", signed_in.parent / ".env.example"):
            # n = skip password, n = skip broker keys, n = skip custom_openai,
            # n = no Claude token, n = no fresh codex login, then the copy's fate
            result = runner.invoke(app, ["setup"], input=f"n\nn\nn\nn\nn\n{answer}\n")

        assert result.exit_code == 0, result.output
        copied = dotenv_values(signed_in).get("PRINTER_CODEX_CLI_AUTH")
        match kept_in_env:
            case "old":
                assert copied == old
            case "current":
                assert copied is not None
                assert b"example-refresh" in base64.b64decode(copied)
            case None:
                assert copied is None
                assert "Removed the Codex copy from .env" in result.output
            case _:
                raise ValueError(kept_in_env)
        [summary] = [line for line in result.output.splitlines() if "│ Codex CLI auth" in line]
        assert row in summary
        named = "Enter one of: keep, replace, remove.\n" in result.output
        assert named == answer.startswith("x")


class TestSetupByEnter:
    """Pressing Enter throughout follows the README's lead, ChatGPT first, and stops at
    the first question only the person can answer: consent to background use, whose No
    writes nothing and opens nothing."""

    def test_enter_throughout_writes_nothing_and_opens_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        auth_dir = tmp_path / "auth"
        monkeypatch.setattr("printer.support.paths.AUTH_DIR", auth_dir)
        monkeypatch.setattr("printer.cli_setup.shutil.which", lambda _: None)
        opened: list[object] = []
        monkeypatch.setattr("printer.cli_openai.sign_in", lambda *a, **k: opened.append(a))
        monkeypatch.setattr("printer.cli_setup.subprocess.run", lambda *a, **k: opened.append(a))
        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            result = runner.invoke(app, ["setup"], input="\n" * 12)

        assert result.exit_code == 0, result.output
        said = " ".join(result.output.split())
        assert "Allow background use? [y/N]:" in said
        assert "Not signed in: background use wasn't allowed." in said
        # The ChatGPT menu opens on its choices, with no container advice before them.
        assert "For Printer in a container" not in said
        assert "Add a Claude subscription token? [y/N]:" in said
        assert env_file.read_text() == "PRINTER_PASSWORD=\n"
        assert opened == []
        assert not auth_dir.exists()


class TestChromeInstall:
    """setup asks before installing Chrome, and its installer owns the terminal."""

    def test_declining_installs_nothing(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Enter declines: the install is system-wide and may ask for sudo, so only a yes
        runs it."""
        with (
            patch("printer.cli_setup.typer.confirm", return_value=False) as confirm,
            patch("printer.cli_setup.subprocess.run") as run,
        ):
            _setup_playwright()

        assert "sudo password" in confirm.call_args.args[0]
        assert confirm.call_args.kwargs["default"] is False
        run.assert_not_called()
        assert "uv run playwright install chrome" in capsys.readouterr().out

    @pytest.mark.parametrize(("returncode", "said"), [(0, "Google Chrome ready"), (1, "failed")])
    def test_the_installer_runs_on_the_terminal_without_a_timeout(
        self, capsys: pytest.CaptureFixture[str], returncode: int, said: str
    ) -> None:
        with (
            patch("printer.cli_setup.typer.confirm", return_value=True),
            patch(
                "printer.cli_setup.subprocess.run",
                return_value=Mock(returncode=returncode),
            ) as run,
        ):
            _setup_playwright()

        assert run.call_args.args[0][-3:] == ["playwright", "install", "chrome"]
        assert run.call_args.kwargs == {}
        assert said in capsys.readouterr().out


_CLAUDE_TOKEN = "sk-ant-oat01-TEST-pasted-subscription-token"


def _claude_step_at_a_terminal(tmp_path: Path, typed: Sequence[tuple[bytes, bytes]]) -> str:
    """Setup's Claude step in a process whose terminal is a pseudo-terminal, as a person
    runs it: each of *typed* waits for its prompt to end the screen, then types its keys.
    Returns the screen to the end, whose last line says whether echo is on after it."""
    (tmp_path / ".env").write_text("PRINTER_PASSWORD=\n")
    master, terminal = os.openpty()
    child = (
        "import fcntl, termios\n"
        "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
        "from printer.cli_setup import _setup_claude_auth\n"
        "try:\n"
        "    _setup_claude_auth({})\n"
        "except KeyboardInterrupt:\n"
        "    print('INTERRUPTED')\n"
        "print('ECHO', bool(termios.tcgetattr(0)[3] & termios.ECHO))\n"
    )
    step = subprocess.Popen(
        [sys.executable, "-c", child],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONUTF8": "1"},
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        start_new_session=True,
    )
    os.close(terminal)
    shown = b""

    def read_until(pattern: bytes) -> None:
        nonlocal shown
        while not re.search(pattern, shown):
            read = os.read(master, 1024)
            assert read, shown
            shown += read

    try:
        for prompt, keys in typed:
            read_until(re.escape(prompt) + b"$")
            os.write(master, keys)
        # Read to the step's last line rather than to the end, which Linux reports as EIO.
        read_until(rb"ECHO \w+\r?\n$")
        step.wait(timeout=30)
    finally:
        step.kill()
        os.close(master)
    return shown.decode().replace("\r", "")


class TestSetupClaudeToken:
    """setup's Claude step: a Claude subscription token the person makes with Claude
    Code and pastes, and the summary of the Claude sign-in in use."""

    @pytest.mark.parametrize(
        ("in_env_file", "exported", "in_use"),
        [
            ("", None, False),
            ("sk-ant-api03-example", None, True),
            ("", "sk-ant-api03-example", True),
            ("sk-ant-api03-example", "", False),
        ],
        ids=["no-key", "key-in-env-file", "key-exported", "blank-export-hides-env-file"],
    )
    def test_the_sign_in_step_reads_the_key_as_printer_does(
        self, tmp_path: Path, in_env_file: str, exported: str | None, in_use: bool
    ) -> None:
        """The step and the summary read the key as Printer does: the environment over
        .env."""
        env_file = tmp_path / ".env"
        env_file.write_text(f"PRINTER_PASSWORD=\nANTHROPIC_API_KEY={in_env_file}\n")
        environ = {} if exported is None else {"ANTHROPIC_API_KEY": exported}
        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch.dict(Settings.model_config, {"env_file": env_file}),
            patch.dict("os.environ", environ),
        ):
            # n = skip password, n = skip broker keys, n = skip custom_openai, n = no token
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        said = " ".join(result.output.split())
        assert ("ANTHROPIC_API_KEY is set, so Claude runs use the key" in said) is in_use
        [row] = [line for line in result.output.splitlines() if "│ Claude auth" in line]
        if in_use:
            assert "API key (billed)" in row
        else:
            # A blank export hides a key in .env from Printer, so none is in use.
            assert "No key or token in use" in row

    def test_the_summary_shows_an_api_key(self, tmp_path: Path) -> None:
        """With only a key set, Claude runs bill it: the summary and the panel say so."""
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-ant-api03-example"}),
        ):
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        [row] = [line for line in result.output.splitlines() if "│ Claude auth" in line]
        assert "API key (billed)" in row
        [codex] = [line for line in result.output.splitlines() if "│ Codex CLI auth" in line]
        assert "Not signed in (optional, for the codex harness)" in codex
        panel = " ".join(result.output.split("Configuration", 1)[1].split())
        assert "Harnesses ready to run from source on this machine:" in panel
        assert "Claude (claude_agent_sdk): API key (billed)" in panel

    @pytest.mark.parametrize(
        ("chatgpt", "claude_code", "cli_named", "ready"),
        [
            (False, False, True, []),
            (True, False, True, ["OpenAI (custom_openai): ChatGPT plan"]),
            (
                False,
                True,
                True,
                ["Claude (claude_agent_sdk): signed in through Claude Code's own login"],
            ),
            (
                False,
                None,
                True,
                ["Claude (claude_agent_sdk): may be signed in through Claude Code's own login"],
            ),
            (False, True, False, []),
        ],
        ids=[
            "no-sign-in",
            "chatgpt-only",
            "claude-code-signed-in",
            "claude-cli-gives-no-answer",
            "claude-cli-path-names-no-file",
        ],
    )
    def test_the_panel_lists_the_sign_ins_there_are(
        self,
        tmp_path: Path,
        chatgpt: bool,
        claude_code: bool | None,
        cli_named: bool,
        ready: list[str],
    ) -> None:
        """Claude Code's own login is listed as its CLI reports it, asked afresh: left out
        when the CLI says signed out, and "may be" only when it gives no answer. A
        CLAUDE_CLI_PATH naming no file leaves Claude out and says so, without asking."""
        from printer.harnesses.custom.openai_auth import AuthStatus
        from tests.agent_fakes import FakeOpenAIAuth

        openai = FakeOpenAIAuth()
        if chatgpt:
            openai.state = AuthStatus("ChatGPT plan", "available", "")
        ask = AsyncMock(return_value=claude_code)
        missing = Path("/nonexistent/claude")  # short: a long path wraps in the panel
        env_file = tmp_path / ".env"
        env_file.write_text("PRINTER_PASSWORD=\n")
        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
            patch("printer.harnesses.custom.openai_auth.load_openai_auth", return_value=openai),
            patch("printer.harnesses.claude_agent_sdk.ClaudeCodeLogin._ask", ask),
            patch.dict("os.environ", {} if cli_named else {"CLAUDE_CLI_PATH": str(missing)}),
        ):
            result = runner.invoke(app, ["setup"], input="n\nn\nn\nn\n")

        assert result.exit_code == 0, result.output
        assert ask.await_count == (1 if cli_named else 0)
        after = result.output.split("Configuration", 1)[1]
        panel = " ".join(after.replace("│", " ").split())
        if ready:
            assert f"Harnesses ready to run from source on this machine: {ready[0]}" in panel
        else:
            assert (
                "No harness has a model sign-in yet: run uv run printer setup again to add one."
            ) in panel
        assert ("Claude (claude_agent_sdk)" in panel) is (cli_named and claude_code is not False)
        unnamed = (
            f"CLAUDE_CLI_PATH={missing} is not a file: fix or unset it for Claude runs to start."
        )
        assert (unnamed in panel) is not cli_named

    @staticmethod
    def _setup(tmp_path: Path, answers: str, env_text: str = "PRINTER_PASSWORD=\n") -> Result:
        """``printer setup`` on a .env holding *env_text*: No to the password, broker
        and custom_openai steps, then *answers* from the Claude step's question on."""
        env_file = tmp_path / ".env"
        env_file.write_text(env_text)
        with (
            patch("printer.cli_setup.ENV_FILE", env_file),
            patch("printer.cli_setup._ENV_EXAMPLE", tmp_path / ".env.example"),
        ):
            return runner.invoke(app, ["setup"], input=f"n\nn\nn\n{answers}")

    def test_a_pasted_token_is_written_to_env(self, tmp_path: Path) -> None:
        # y = add a token, the token, an empty line to end it, Enter = no label
        result = self._setup(tmp_path, f"y\n{_CLAUDE_TOKEN}\n\n\n")

        assert result.exit_code == 0, result.output
        assert "Claude subscription token written to .env" in result.output
        assert "Nothing shows as you paste or press Enter." in " ".join(result.output.split())
        assert _CLAUDE_TOKEN not in result.output
        assert dotenv_values(tmp_path / ".env") == {
            "PRINTER_PASSWORD": "",
            "CLAUDE_CODE_OAUTH_TOKEN": _CLAUDE_TOKEN,
        }

    def test_new_token_label_written(self, tmp_path: Path) -> None:
        result = self._setup(tmp_path, f"y\n{_CLAUDE_TOKEN}\n\noperator@example.com\n")

        assert result.exit_code == 0, result.output
        assert "Claude account labeled — operator@example.com" in result.output
        assert dotenv_values(tmp_path / ".env")["CLAUDE_CODE_OAUTH_LABEL"] == "operator@example.com"

    def test_a_token_pasted_over_two_lines_is_joined(self, tmp_path: Path) -> None:
        """A terminal may show a long token wrapped, and a copy keeps the break."""
        head, tail = _CLAUDE_TOKEN[:20], _CLAUDE_TOKEN[20:]
        result = self._setup(tmp_path, f"y\n{head}\n   {tail}\n\n\n")

        assert result.exit_code == 0, result.output
        assert dotenv_values(tmp_path / ".env")["CLAUDE_CODE_OAUTH_TOKEN"] == _CLAUDE_TOKEN

    def test_enter_alone_skips(self, tmp_path: Path) -> None:
        result = self._setup(tmp_path, "y\n\n")

        assert result.exit_code == 0, result.output
        assert "No token entered: skipped" in result.output
        assert "Label for this account" not in result.output
        assert (tmp_path / ".env").read_text() == "PRINTER_PASSWORD=\n"

    @pytest.mark.parametrize("then", [_CLAUDE_TOKEN, ""], ids=["then-a-token", "then-enter"])
    @pytest.mark.parametrize(
        ("paste", "refused"),
        [
            ("not-a-token", "That isn't a Claude subscription token: one starts with sk-ant-"),
            # The paste doesn't show, so a person who sees nothing happen may paste again.
            (
                f"{_CLAUDE_TOKEN}\n{_CLAUDE_TOKEN}",
                "That looks like the token pasted twice: paste it once.",
            ),
            # An API key starts sk-ant- too; saved as the token, no Claude run signs in.
            (
                "sk-ant-api03-TEST-not-a-subscription-token",
                (
                    "That is an Anthropic API key, not a subscription token: set it as "
                    "ANTHROPIC_API_KEY in .env."
                ),
            ),
        ],
        ids=["not-a-token", "pasted-twice", "api-key"],
    )
    def test_a_paste_that_isnt_one_token_is_asked_again(
        self, tmp_path: Path, paste: str, refused: str, then: str
    ) -> None:
        result = self._setup(tmp_path, f"y\n{paste}\n\n{then}\n\n\n")

        assert result.exit_code == 0, result.output
        assert " ".join(result.output.split()).count(refused) == 1
        assert dotenv_values(tmp_path / ".env").get("CLAUDE_CODE_OAUTH_TOKEN") == (then or None)

    def test_replacing_takes_a_paste(self, tmp_path: Path) -> None:
        before = "PRINTER_PASSWORD=\nCLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-TEST-old\n"
        result = self._setup(tmp_path, f"y\n{_CLAUDE_TOKEN}\n\n\n", before)

        assert result.exit_code == 0, result.output
        assert "Replace the Claude subscription token? [y/N]:" in result.output
        assert (tmp_path / ".env").read_text() == (
            f"PRINTER_PASSWORD=\nCLAUDE_CODE_OAUTH_TOKEN={_CLAUDE_TOKEN}\n"
        )

    def test_the_token_step_starts_no_process(self, tmp_path: Path) -> None:
        """The person runs Claude Code's ``claude setup-token``; setup reads what they
        paste. Its summary may ask Claude Code whether it is logged in, a status read
        stubbed here."""
        with (
            patch("subprocess.run") as run,
            patch("subprocess.Popen") as popen,
            patch(
                "printer.harnesses.claude_agent_sdk.ClaudeCodeLogin._ask",
                AsyncMock(return_value=None),
            ),
        ):
            result = self._setup(tmp_path, f"y\n{_CLAUDE_TOKEN}\n\n\n")

        assert result.exit_code == 0, result.output
        assert dotenv_values(tmp_path / ".env")["CLAUDE_CODE_OAUTH_TOKEN"] == _CLAUDE_TOKEN
        run.assert_not_called()
        popen.assert_not_called()

    @pytest.mark.timeout(60)
    def test_at_a_terminal_a_token_pasted_over_two_lines_is_whole_and_never_shown(
        self, tmp_path: Path
    ) -> None:
        """Pasted with no newline after its second line, then Enter twice, and the label
        typed straight after: the label question still gets its own answer."""
        head, tail = _CLAUDE_TOKEN[:20], _CLAUDE_TOKEN[20:]
        typed = f"{head}\n{tail}\n\noperator@example.com\n"
        shown = _claude_step_at_a_terminal(
            tmp_path, [(b"[y/N]: ", b"y\n"), (b"CLAUDE_CODE_OAUTH_TOKEN: ", typed.encode())]
        )

        assert dotenv_values(tmp_path / ".env") == {
            "PRINTER_PASSWORD": "",
            "CLAUDE_CODE_OAUTH_TOKEN": _CLAUDE_TOKEN,
            "CLAUDE_CODE_OAUTH_LABEL": "operator@example.com",
        }
        assert head not in shown and tail not in shown
        assert shown.endswith("ECHO True\n")

    @pytest.mark.timeout(60)
    def test_at_a_terminal_ctrl_c_mid_paste_turns_echo_back_on(self, tmp_path: Path) -> None:
        shown = _claude_step_at_a_terminal(
            tmp_path,
            [
                (b"[y/N]: ", b"y\n"),
                (b"CLAUDE_CODE_OAUTH_TOKEN: ", f"{_CLAUDE_TOKEN[:20]}\n\x03".encode()),
            ],
        )

        assert shown.endswith("INTERRUPTED\nECHO True\n")
        assert (tmp_path / ".env").read_text() == "PRINTER_PASSWORD=\n"

    def test_the_summary_names_the_token(self, tmp_path: Path) -> None:
        env_text = f"PRINTER_PASSWORD=\nCLAUDE_CODE_OAUTH_TOKEN={_CLAUDE_TOKEN}\n"
        # n = keep the token
        result = self._setup(tmp_path, "n\n", env_text)

        assert result.exit_code == 0, result.output
        assert "Claude subscription token configured" in result.output
        assert "Keeping the Claude subscription token" in result.output
        [row] = [line for line in result.output.splitlines() if "│ Claude auth" in line]
        assert "subscription token in .env" in row


# ── ctl subcommand tests ─────────────────────────────────────────────────────


def _mock_response(
    status_code: int = 200,
    json_data: dict[str, object] | None = None,
    text: str = "",
) -> httpx.Response:
    """Create a mock httpx.Response."""
    content = json.dumps(json_data).encode() if json_data else text.encode()
    return httpx.Response(
        status_code=status_code,
        content=content,
        headers={"content-type": "application/json"} if json_data else {},
    )


class TestCtlStatus:
    def test_status_shows_sessions(self) -> None:
        resp = _mock_response(
            json_data={
                "sessions": [
                    {
                        "session_id": "abc123def456",
                        "strategy": "example-stock-trader",
                        "status": "sleeping",
                        "cycle_count": 5,
                        "markets": ["stocks"],
                        "next_wake_at": "2026-03-13T10:00:00+00:00",
                    }
                ]
            }
        )
        # Wide enough that the name doesn't fold (an 80-column terminal is the test below).
        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp) as request,
            patch("printer.cli_ctl.console._width", 200),
        ):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 0
        assert "example-stock-trader" in result.output
        assert "abc123def456"[:12] in result.output
        # Every session, not the API's default first page.
        assert request.call_args_list[0].args[1].endswith(f"?limit={_ALL_SESSIONS}")

    def test_status_shows_the_accounts_table(self) -> None:
        sessions = _mock_response(json_data={"sessions": []})
        credentials = _mock_response(
            json_data={
                "providers": [
                    {
                        "provider": "OpenAI",
                        "title": "OpenAI account",
                        "accounts": [
                            {
                                "label": "[tag] ChatGPT plan",
                                "state": "available",
                                "state_label": "Available",
                                "detail": "signed in",
                                "refusal_error": None,
                            },
                        ],
                    },
                    {
                        "provider": "Claude",
                        "title": "Claude account",
                        "accounts": [
                            {
                                "label": "operator@example.com",
                                "state": "refused",
                                "state_label": "Refused",
                                "detail": "since Jan 01 00:00Z (2w 5d) · tried 05:51Z",
                                "refusal_error": "Your organization has disabled [Claude] access",
                            },
                        ],
                    },
                ]
            }
        )
        with patch("printer.cli_ctl.httpx.request", side_effect=[sessions, credentials]) as req:
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 0, result.output
        assert req.call_args_list[1].args[1].endswith("/api/ctl/credentials")
        assert "OpenAI account" in result.output
        assert "Claude account" in result.output
        for text in ("Available", "operator@example.com", "Refused", "05:51Z"):
            assert text in result.output
        # Labels and provider text are printed, not read as Rich markup.
        assert "[tag] ChatGPT plan" in result.output
        assert "[Claude]" in result.output

    def test_status_reads_a_server_from_before_the_account_titles(self) -> None:
        account = {
            "label": "a",
            "state": "available",
            "state_label": "Available",
            "detail": "used 3m ago",
            "refusal_error": None,
        }
        payload = {"sessions": [], "providers": [{"provider": "Claude", "accounts": [account]}]}
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=payload)):
            result = runner.invoke(app, ["ctl", "status"], env={"COLUMNS": "200"})

        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[1].strip() == "Claude"

    def test_status_empty(self) -> None:
        resp = _mock_response(json_data={"sessions": []})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 0
        assert "No sessions" in result.output

    # Per session: name, ID, status, cycles, markets, next_wake_at, and the wake as shown.
    _Row = tuple[str, str, str, int, list[str], str | None, str]

    @pytest.mark.parametrize(
        "rows",
        [
            [
                (
                    "a-strategy-with-a-long-name",
                    "9dd04a69a540",
                    "sleeping",
                    1234,
                    ["crypto", "options", "stocks"],
                    "2026-12-21T14:49:59.123456+00:00",
                    "Dec 21 14:49Z",
                ),
                ("dry-run-claude", "23d7fecb8ec7", "stopping", 1, ["prediction"], None, "—"),
            ],
            [
                (
                    "dry-run-custom-openai",
                    "9dd04a69a540",
                    "sleeping",
                    1,
                    ["stocks"],
                    "2026-12-21T14:50:00+00:00",
                    "Dec 21 14:50Z",
                ),
                ("noop", "1b2c3d4e5f60", "stopped", 1, ["stocks"], None, "—"),
            ],
        ],
        ids=["long-name", "newcomer"],
    )
    def test_fixed_columns_stay_whole_at_80_columns(self, rows: list[_Row]) -> None:
        """On an 80-column terminal the name and markets fold onto more lines; the ID,
        status, cycles and wake time stay whole on the session's row, and nothing is cut."""
        sessions = [
            {
                "strategy": name,
                "session_id": sid,
                "status": status,
                "cycle_count": cycles,
                "markets": markets,
                "next_wake_at": wake_at,
            }
            for name, sid, status, cycles, markets, wake_at, _ in rows
        ]
        resp = _mock_response(json_data={"sessions": sessions})
        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp),
            patch("printer.cli_ctl.console._width", 80),
        ):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 0, result.output
        assert "…" not in result.output
        lines = result.output.splitlines()
        for _, sid, status, cycles, _, _, shown in rows:
            [line] = [line for line in lines if sid in line]
            cells = [cell.strip() for cell in line.split("│")]
            assert cells[3:5] == [status, str(cycles)] and cells[6] == shown

    def test_only_a_sleeping_session_shows_a_next_wake(self) -> None:
        """Each session here keeps its last cycle's wake time, but only a sleeping one
        wakes."""
        sids = {status: f"{n}" * 6 for n, status in enumerate(SessionStatus, 1)}
        sessions = [_served(status, sid) for status, sid in sids.items()]
        resp = _mock_response(json_data={"sessions": sessions})
        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp),
            patch("printer.cli_ctl.console._width", 200),
        ):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        for status, sid in sids.items():
            [line] = [line for line in lines if sid in line]
            shown = "Dec 21 14:49Z" if status is SessionStatus.SLEEPING else "—"
            assert [cell.strip() for cell in line.split("│")][6] == shown

    def test_status_connection_error(self) -> None:
        with patch("printer.cli_ctl.httpx.request", side_effect=httpx.ConnectError("refused")):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 1
        assert "Cannot connect" in result.output
        output = " ".join(result.output.split())
        assert "--local right after ctl" in output
        assert "--prod" in output

    def test_connection_error_local_names_the_container(self) -> None:
        with patch("printer.cli_ctl.httpx.request", side_effect=httpx.ConnectError("refused")):
            result = runner.invoke(app, ["ctl", "--local", "status"])

        assert result.exit_code == 1
        assert "127.0.0.1:8081" in result.output
        hint = result.output.splitlines()[-1]
        assert hint.startswith("Start the local container with uv run s docker start.")
        assert hint.endswith(
            "If it is already running, docker compose logs printer says why it isn't answering."
        )

    @pytest.mark.parametrize(
        ("error", "shown"),
        [
            (
                httpx.RemoteProtocolError("Server disconnected without sending a response."),
                "Server disconnected without sending a response.",
            ),
            (httpx.ReadError(""), "ReadError"),
        ],
    )
    def test_a_dropped_connection_is_one_line(
        self, error: httpx.TransportError, shown: str
    ) -> None:
        """A listener that accepts and drops, as Docker's port proxy does in front of a
        restart-looping container, ends like a refused connection: no traceback."""
        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=error):
            result = runner.invoke(app, ["ctl", "--url", "http://127.0.0.1:18391", "status"])

        assert isinstance(result.exception, SystemExit) and result.exit_code == 1
        assert " ".join(result.output.split()) == (
            f"Error: Request to http://127.0.0.1:18391 failed: {shown}"
        )

    def test_a_read_timeout_says_the_server_may_still_be_working(self) -> None:
        """A liquidation that outlasts the client's wait may still be closing positions."""

        def _server(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"sessions": [_OLD]})
            raise httpx.ReadTimeout("timed out", request=request)

        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=_server):
            result = runner.invoke(
                app, ["ctl", "--url", "http://127.0.0.1:18391", "liquidate", "0123456789ab", "-y"]
            )

        assert isinstance(result.exception, SystemExit) and result.exit_code == 1
        error = result.output[result.output.index("Error:") :]
        assert " ".join(error.split()) == (
            "Error: No answer from http://127.0.0.1:18391 within 300s. The server may still "
            "be working: check the session's status before running the command again."
        )

    def test_status_auth_failure(self) -> None:
        resp = _mock_response(status_code=401)
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "status"])

        assert result.exit_code == 1
        assert "Authentication failed" in result.output


class TestCtlCredential:
    """ctl sends the API token from its env file, else the password hash, to a server
    behind the real auth middleware."""

    _HASH = hash_password("ctl-test-password")
    _TOKEN = "ctl-api-token-of-at-least-32-chars"

    def _ctl(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        server_token: str,
        env: str,
        exported: Mapping[str, str] | None = None,
    ) -> Result:
        async def ok(_request: Request) -> JSONResponse:
            return JSONResponse({"sessions": [], "providers": []})

        server = Starlette(routes=[Route("/{path:path}", ok)])
        server.add_middleware(
            AuthMiddleware,
            password_hash=self._HASH,
            api_token=server_token,
            limiter=LoginRateLimiter(),
        )

        def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
            async def send() -> httpx.Response:
                transport = httpx.ASGITransport(app=server)
                async with httpx.AsyncClient(transport=transport) as client:
                    return await client.request(method, url, **kwargs)

            return asyncio.run(send())

        env_file = tmp_path / ".env"
        env_file.write_text(env)
        monkeypatch.delenv("PRINTER_API_TOKEN", raising=False)
        monkeypatch.delenv("PRINTER_PASSWORD", raising=False)
        for var, value in (exported or {}).items():
            monkeypatch.setenv(var, value)
        with (
            patch("printer.cli_ctl.ENV_FILE", env_file),
            patch("printer.cli_ctl.httpx.request", side_effect=request),
        ):
            return runner.invoke(app, ["ctl", "status"])

    @pytest.mark.parametrize("server_token", [_TOKEN, ""], ids=["token", "no-token"])
    def test_finds_its_credential_in_the_env_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_token: str
    ) -> None:
        env = f"PRINTER_PASSWORD={self._HASH}\n"
        if server_token:
            env += f"PRINTER_API_TOKEN={server_token}\n"
        result = self._ctl(tmp_path, monkeypatch, server_token=server_token, env=env)
        assert result.exit_code == 0, result.output
        assert "No sessions" in result.output

    def test_an_exported_token_wins_over_an_exported_password(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exported = {"PRINTER_PASSWORD": self._HASH, "PRINTER_API_TOKEN": self._TOKEN}
        result = self._ctl(
            tmp_path, monkeypatch, server_token=self._TOKEN, env="", exported=exported
        )
        assert result.exit_code == 0, result.output

    def test_a_wrong_token_fails_authentication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = f"PRINTER_PASSWORD={self._HASH}\nPRINTER_API_TOKEN=stale-token\n"
        result = self._ctl(tmp_path, monkeypatch, server_token=self._TOKEN, env=env)
        assert result.exit_code == 1
        assert "Authentication failed" in result.output


_WAKE = "2026-12-21T14:49:59+00:00"


def _served(status: SessionStatus, sid: str = "abc123") -> dict[str, Any]:
    """A session that stored a wake time, as the API sends it."""
    session = Session(
        id=sid,
        strategy_name="example-stock-trader",
        harness="noop",
        model="noop",
        status=status,
        next_wake_at=datetime.fromisoformat(_WAKE),
    )
    return _serialize_session(session)


def _session_detail(pnl: dict[str, str | None]) -> dict[str, object]:
    return {
        "session": {
            "session_id": "abc123",
            "strategy": "example-stock-trader",
            "status": "sleeping",
            "cycle_count": 3,
            "markets": ["stocks"],
            "started_at": "2026-03-13T10:00:00+00:00",
            "ended_at": None,
            "next_wake_at": None,
        },
        "positions": [],
        "recent_orders": [],
        "recent_cycles": [],
        "pnl": pnl,
    }


class TestCtlSession:
    def test_session_detail(self) -> None:
        # Mock _resolve_target's session list call + the detail call
        sessions_resp = _mock_response(
            json_data={
                "sessions": [
                    {
                        "session_id": "abc123",
                        "strategy": "example-stock-trader",
                        "status": "sleeping",
                    }
                ]
            }
        )
        detail_resp = _mock_response(
            json_data=_session_detail(
                {"realized": "0", "realized_on_open": "0", "unrealized": "0", "total": "0"}
            )
        )

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            if "/api/ctl/sessions/" in url and method == "GET" and not url.endswith("/sessions"):
                return detail_resp
            return sessions_resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
            result = runner.invoke(app, ["ctl", "session", "example-stock-trader"])

        assert result.exit_code == 0
        assert "example-stock-trader" in result.output

    def test_settlements_show_who_recorded_them(self) -> None:
        detail = {
            **_session_detail({"realized": "106", "unrealized": "0", "total": "106"}),
            "settlements": [
                {
                    "settled_at": "2026-12-18T15:00:00+00:00",
                    "symbol": "EXMPL",
                    "qty": "10",
                    "price": "110",
                    "pnl": "100",
                    "result": None,
                    "source": "operator",
                    "note": "sold on the app",
                },
                {
                    "settled_at": "2026-12-17T21:00:00+00:00",
                    "symbol": "KX-1:yes",
                    "qty": "10",
                    "price": "1",
                    "pnl": "6",
                    "result": "yes",
                    "source": None,
                    "note": None,
                },
            ],
        }
        with (
            patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)),
            patch("printer.cli_ctl.console._width", 200),
        ):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        rows = [" ".join(line.replace("│", " ").split()) for line in result.output.splitlines()]
        assert any(
            "EXMPL 10 110 100 closed outside Printer (operator) sold on the app" in r for r in rows
        )
        assert any("KX-1:yes 10 1 6 yes" in r for r in rows)

    def test_unknown_unrealized_reads_as_a_dash(self) -> None:
        detail = _session_detail(
            {"realized": "40", "realized_on_open": "0", "unrealized": None, "total": None}
        )
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        assert "Realized: $40  |  Unrealized: —  |  Total: —" in result.output

    def test_a_failing_session_says_why(self) -> None:
        """The failure streak's start and latest failure, printed as the server sent
        them: a reason with Rich markup in it reads literally."""
        detail = _session_detail({"realized": "0", "unrealized": "0", "total": "0"})
        session = detail["session"]
        assert isinstance(session, dict)
        session["failing_since"] = "2026-12-18T15:59:23+00:00"
        session["failing_reason"] = "cycle setup failed: example API error 401: [red]no[/red]"
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        line = " ".join(result.output.replace("│", " ").split())  # the panel wraps it
        assert (
            "Failing since 2026-12-18T15:59:23+00:00: cycle setup failed: example API error "
            "401: [red]no[/red]"
        ) in line

    @pytest.mark.parametrize("status", list(SessionStatus))
    def test_next_wake_reads_as_a_dash_unless_sleeping(self, status: SessionStatus) -> None:
        detail = _session_detail({"realized": "0", "unrealized": "0", "total": "0"})
        detail["session"] = _served(status)
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        sleeping = status is SessionStatus.SLEEPING
        assert f"Next wake: {_WAKE if sleeping else '—'}" in result.output
        assert (_WAKE in result.output) is sleeping

    def test_reads_a_server_from_before_the_open_positions_part(self) -> None:
        """ctl runs one release either side of the server: an older one sends no
        realized_on_open, and the line reads as it did."""
        detail = _session_detail({"realized": "40", "unrealized": "10", "total": "50"})
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        assert "Realized: $40  |  Unrealized: $10  |  Total: $50" in result.output

    def test_realized_names_the_part_on_open_positions(self) -> None:
        """As the dashboard's hero line: realized P&L a held symbol keeps from earlier
        trades, which no position table lists as realized."""
        detail = _session_detail(
            {"realized": "42.5", "realized_on_open": "30", "unrealized": "100", "total": "142.5"}
        )
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=detail)):
            result = runner.invoke(app, ["ctl", "session", "abc123"])

        assert result.exit_code == 0, result.output
        line = " ".join(result.output.split())  # rich wraps at the terminal's width
        assert (
            "Realized: $42.5 (incl. $30 on open positions) | Unrealized: $100 | Total: $142.5"
        ) in line


class TestCtlStartStrategy:
    def test_start_success(self) -> None:
        resp = _mock_response(json_data={"session_id": "abc123def456", "strategy": "noop"})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "start", "noop"])

        assert result.exit_code == 0
        assert "Started" in result.output
        assert "noop" in result.output

    def test_start_prints_the_servers_warning(self) -> None:
        resp = _mock_response(
            json_data={"session_id": "abc123def456", "strategy": "bare", "warning": "Unbounded."}
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "start", "bare"])

        assert result.exit_code == 0
        assert "Warning: Unbounded." in result.output

    def test_start_not_found(self) -> None:
        resp = _mock_response(status_code=404, json_data={"detail": "Strategy 'bad' not found"})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "start", "bad"])

        assert result.exit_code == 1
        assert "not found" in result.output


class TestCtlStop:
    def test_stop_by_strategy_name(self) -> None:
        sessions_resp = _mock_response(
            json_data={
                "sessions": [
                    {
                        "session_id": "abc123",
                        "strategy": "example-stock-trader",
                        "status": "running",
                        "started_at": "2026-09-25T18:00:00+00:00",
                    }
                ]
            }
        )
        stop_resp = _mock_response(json_data={"ok": True})

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            if method == "POST":
                return stop_resp
            return sessions_resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
            result = runner.invoke(app, ["ctl", "stop", "example-stock-trader"])

        assert result.exit_code == 0
        assert "Stopping" in result.output

    def test_stop_force(self) -> None:
        sessions_resp = _mock_response(
            json_data={
                "sessions": [
                    {
                        "session_id": "abc123",
                        "strategy": "example-stock-trader",
                        "status": "running",
                        "started_at": "2026-09-25T18:00:00+00:00",
                    }
                ]
            }
        )
        stop_resp = _mock_response(json_data={"ok": True})

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            if method == "POST":
                assert "force-stop" in url
                return stop_resp
            return sessions_resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
            result = runner.invoke(app, ["ctl", "stop", "--force", "example-stock-trader"])

        assert result.exit_code == 0
        assert "Force stopped" in result.output


class _Clock:
    """Stands in for the time module: a sleep moves the clock instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _named(strategy: str, sid: str, status: SessionStatus) -> dict[str, Any]:
    return {**_served(status, sid), "strategy": strategy}


_ALPHA, _BETA = "0123456789ab", "ba9876543210"


class TestCtlDrain:
    @staticmethod
    def _drain(
        polls: Sequence[list[dict[str, Any]] | Exception], *args: str
    ) -> tuple[Result, Mock, _Clock]:
        """Run `ctl drain` against a server that answers each poll with the next of *polls*."""
        clock = _Clock()
        answers = [
            p if isinstance(p, Exception) else _mock_response(json_data={"sessions": p})
            for p in polls
        ]
        with (
            patch("printer.cli_ctl.httpx.request", side_effect=answers) as request,
            patch("printer.cli_ctl.time", clock),
            patch("printer.cli_ctl.console._width", 200),
        ):
            result = runner.invoke(app, ["ctl", "drain", *args])
        return result, request, clock

    def test_an_idle_instance_drains_at_once(self) -> None:
        idle = [_named("alpha", _ALPHA, SessionStatus.SLEEPING)]
        result, request, clock = self._drain([idle])

        assert result.exit_code == 0, result.output
        assert result.output.splitlines() == ["Drained: no cycle in flight"]
        assert request.call_args.args[1].endswith(f"/api/ctl/sessions?limit={_ALL_SESSIONS}")
        assert request.call_count == 1 and clock.sleeps == []

    def test_waits_for_each_cycle_polling_every_5s(self) -> None:
        both = [
            _named("alpha", _ALPHA, SessionStatus.RUNNING),
            _named("beta", _BETA, SessionStatus.RUNNING),
        ]
        beta_only = [
            _named("alpha", _ALPHA, SessionStatus.SLEEPING),
            _named("beta", _BETA, SessionStatus.RUNNING),
        ]
        idle = [
            _named("alpha", _ALPHA, SessionStatus.SLEEPING),
            _named("beta", _BETA, SessionStatus.STOPPED),
        ]
        result, _, clock = self._drain([both, both, beta_only, idle])

        assert result.exit_code == 0, result.output
        assert result.output.splitlines() == [
            f"Waiting for 2 cycles in flight: alpha ({_ALPHA}), beta ({_BETA})",
            f"Waiting for 1 cycle in flight: beta ({_BETA})",
            "Drained: no cycle in flight",
        ]
        assert clock.sleeps == [5.0, 5.0, 5.0]

    def test_a_stopping_session_is_in_a_cycle(self) -> None:
        """A graceful stop lets the cycle in flight finish."""
        stopping = [_named("alpha", _ALPHA, SessionStatus.STOPPING)]
        stopped = [_named("alpha", _ALPHA, SessionStatus.STOPPED)]
        result, _, clock = self._drain([stopping, stopped])

        assert result.exit_code == 0, result.output
        assert f"Waiting for 1 cycle in flight: alpha ({_ALPHA})" in result.output
        assert clock.sleeps == [5.0]

    def test_a_cycle_still_running_at_the_timeout_exits_3_naming_it(self) -> None:
        running = [_named("alpha", _ALPHA, SessionStatus.RUNNING)]
        result, request, clock = self._drain([running] * 4, "--timeout", "12")

        assert result.exit_code == 3, result.output
        assert result.output.splitlines()[-1] == (
            f"Timed out after 12s with 1 cycle in flight: alpha ({_ALPHA})"
        )
        # The last poll lands on the deadline.
        assert clock.sleeps == [5.0, 5.0, 2.0] and request.call_count == 4

    def test_timeout_0_checks_once(self) -> None:
        running = [_named("alpha", _ALPHA, SessionStatus.RUNNING)]
        result, request, clock = self._drain([running], "--timeout", "0")

        assert result.exit_code == 3, result.output
        assert request.call_count == 1 and clock.sleeps == []

    def test_a_server_gone_mid_wait_exits_1(self) -> None:
        running = [_named("alpha", _ALPHA, SessionStatus.RUNNING)]
        result, _, _ = self._drain([running, httpx.ConnectError("refused")])

        assert result.exit_code == 1
        assert "Cannot connect" in result.output

    def test_a_timeout_past_an_hour_is_refused(self) -> None:
        result, request, _ = self._drain([], "--timeout", "3601")

        assert result.exit_code == 2
        assert "3601 is not in the range 0<=x<=3600" in result.output
        request.assert_not_called()


_OLD = {
    "session_id": "0123456789ab",
    "strategy": "example-options-trader",
    "status": "stopped",
    "started_at": "2026-06-02T13:30:00+00:00",
}
_NEW = {
    "session_id": "fedcba987654",
    "strategy": "example-options-trader",
    "status": "sleeping",
    "started_at": "2026-09-25T18:00:00+00:00",
}


def _invoke_against(
    sessions: Sequence[Mapping[str, object]], *args: str
) -> tuple[Result, list[tuple[str, str]]]:
    """Run a ctl command against a fixed session list, recording non-list requests."""
    calls: list[tuple[str, str]] = []
    list_resp = _mock_response(json_data={"sessions": sessions})

    def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
        if method == "GET" and url.endswith(f"/api/ctl/sessions?limit={_ALL_SESSIONS}"):
            return list_resp
        calls.append((method, url))
        return _mock_response(
            json_data={"ok": True, "closed": 0, "session_id": "fedcba987654", "symbol": "X"}
        )

    with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
        result = runner.invoke(app, ["ctl", *args])
    return result, calls


class TestCtlResolveByScope:
    """Two sessions of one strategy: a retired stopped one and a new live one."""

    @pytest.mark.parametrize(
        ("args", "expected_id"),
        [
            (["resume", "example-options-trader"], "0123456789ab"),
            (["stop", "example-options-trader"], "fedcba987654"),
            (["stop", "--force", "example-options-trader"], "fedcba987654"),
            (["wake", "example-options-trader"], "fedcba987654"),
            (["msg", "example-options-trader", "hi"], "fedcba987654"),
        ],
    )
    def test_name_resolves_within_command_scope(self, args: list[str], expected_id: str) -> None:
        result, calls = _invoke_against([_NEW, _OLD], *args)

        assert result.exit_code == 0, result.output
        assert calls
        assert all(f"/sessions/{expected_id}/" in url for _, url in calls)
        assert f"→ example-options-trader {expected_id}" in result.output

    def test_session_detail_prefers_live(self) -> None:
        _, calls = _invoke_against([_OLD, _NEW], "session", "example-options-trader")

        assert calls[0] == ("GET", "http://127.0.0.1:8080/api/ctl/sessions/fedcba987654")

    def test_message_falls_back_to_the_stopped_session(self) -> None:
        result, calls = _invoke_against([_OLD], "msg", "example-options-trader", "hi")

        assert result.exit_code == 0, result.output
        assert calls == [("POST", "http://127.0.0.1:8080/api/ctl/sessions/0123456789ab/message")]

    def test_unique_prefix_resolves_and_announces(self) -> None:
        result, calls = _invoke_against([_NEW, _OLD], "wake", "fedc")

        assert result.exit_code == 0, result.output
        assert calls == [("POST", "http://127.0.0.1:8080/api/ctl/sessions/fedcba987654/wake")]
        assert "→ example-options-trader fedcba987654 (sleeping" in result.output

    @pytest.mark.parametrize(
        "args",
        [
            ["liquidate", "example-options-trader", "-y"],
            [
                "adjust-position",
                "example-options-trader",
                "NVDA",
                "--old-rate",
                "1",
                "--new-rate",
                "2",
            ],
            ["record-close", "example-options-trader", "NVDA", "--price", "110", "-y"],
        ],
    )
    def test_money_commands_refuse_an_ambiguous_name(self, args: list[str]) -> None:
        result, calls = _invoke_against([_NEW, _OLD], *args)

        assert result.exit_code == 1
        assert calls == []
        assert "matches 2 sessions" in result.output
        assert "0123456789ab" in result.output
        assert "fedcba987654" in result.output

    def test_liquidate_resolves_a_unique_name_and_announces_it(self) -> None:
        result, calls = _invoke_against([_OLD], "liquidate", "example-options-trader", "-y")

        assert result.exit_code == 0, result.output
        assert calls == [("POST", "http://127.0.0.1:8080/api/ctl/sessions/0123456789ab/liquidate")]
        assert "→ example-options-trader 0123456789ab (stopped, started 2026-06-02 13:30)" in (
            result.output
        )

    @staticmethod
    def _held(symbol: str, qty: str, avg: str) -> Callable[..., httpx.Response]:
        """The server, holding one position in session 0123456789ab."""
        list_resp = _mock_response(json_data={"sessions": [_OLD]})
        detail = _mock_response(
            json_data={"positions": [{"symbol": symbol, "qty": qty, "avg_entry_price": avg}]}
        )

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            return detail if url.endswith("/sessions/0123456789ab") else list_resp

        return _mock_request

    @pytest.mark.parametrize(
        ("held", "args", "preview"),
        [
            (
                ("NVDA", "10", "100"),
                ("nvda", "--price", "110", "--fee", "0.05"),
                "10 of 10 NVDA closed outside Printer at $110, fee $0.05, realizing +$99.95.",
            ),
            (
                ("EXMPL991231C00200000", "2", "250"),
                ("EXMPL991231C00200000", "--price", "3.10", "--qty", "1", "--fee", "0.07"),
                (
                    "1 of 2 EXMPL991231C00200000 closed outside Printer at $3.10, fee $0.07, "
                    "realizing +$59.93."
                ),
            ),
            (
                ("EXMPL", "-10", "100"),
                ("EXMPL", "--price", "90"),
                "10 of 10 short EXMPL closed outside Printer at $90, fee $0, realizing +$100.00.",
            ),
            (  # an option priced per contract instead of per share
                ("EXMPL991231C00200000", "2", "250"),
                ("EXMPL991231C00200000", "--price", "310"),
                (
                    "2 of 2 EXMPL991231C00200000 closed outside Printer at $310, fee $0, "
                    "realizing +$61,500.00."
                ),
            ),
            (
                ("KXEXMPL-27JAN15:no", "3.5", "0.70"),
                ("KXEXMPL-27JAN15:no", "--price", "0.65", "--fee", "0.06"),
                (
                    "3.5 of 3.5 KXEXMPL-27JAN15:no closed outside Printer at $0.65, fee $0.06, "
                    "realizing -$0.24."
                ),
            ),
        ],
        ids=["long", "option_part", "short", "option_per_contract", "half_cent"],
    )
    def test_record_close_shows_what_it_books(
        self, held: tuple[str, str, str], args: tuple[str, ...], preview: str
    ) -> None:
        with patch("printer.cli_ctl.httpx.request", side_effect=self._held(*held)) as request:
            result = runner.invoke(app, ["ctl", "record-close", "0123456789ab", *args], input="n\n")

        assert result.exit_code == 0, result.output
        assert result.output == (
            "→ example-options-trader 0123456789ab (stopped, started 2026-06-02 13:30)\n"
            f"{preview}\n"
            "Nothing is sent to the broker, and this can't be undone. Record it? [y/N]: n\n"
        )
        assert all(c.args[0] == "GET" for c in request.call_args_list)

    def test_record_close_without_the_position_asks_nothing(self) -> None:
        with patch(
            "printer.cli_ctl.httpx.request", side_effect=self._held("NVDA", "10", "100")
        ) as request:
            result = runner.invoke(
                app, ["ctl", "record-close", "0123456789ab", "AAPL", "--price", "1"]
            )

        assert result.exit_code == 1
        assert "No open AAPL position in this session" in result.output
        assert all(c.args[0] == "GET" for c in request.call_args_list)

    def test_record_close_names_a_bare_ticker_s_book(self) -> None:
        with patch(
            "printer.cli_ctl.httpx.request",
            side_effect=self._held("KXEXMPL-27JAN15:yes", "5", "0.4"),
        ):
            result = runner.invoke(
                app, ["ctl", "record-close", "0123456789ab", "KXEXMPL-27JAN15", "--price", "1"]
            )

        assert result.exit_code == 1
        assert (
            "No open KXEXMPL-27JAN15 position in this session; it holds KXEXMPL-27JAN15:yes"
            in " ".join(result.output.split())
        )

    def test_record_close_asks_then_posts_the_close(self) -> None:
        posted: list[object] = []
        held = self._held("NVDA", "10", "100")

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            if method == "GET":
                return held(method, url)
            posted.append((url, kwargs["json"]))
            return _mock_response(
                json_data={
                    "symbol": "NVDA",
                    "qty_closed": "10",
                    "price": "110",
                    "pnl": "-8.9",
                    "qty_after": "0",
                }
            )

        args = [
            *("ctl", "record-close", "0123456789ab", "nvda"),
            *("--price", "110", "--fee", "0.05", "--note", "x"),
        ]
        with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
            declined = runner.invoke(app, args, input="n\n")
            accepted = runner.invoke(app, [*args, "--yes"])

        assert declined.exit_code == 0, declined.output
        assert "Nothing is sent to the broker" in declined.output
        assert accepted.exit_code == 0, accepted.output
        assert posted == [
            (
                "http://127.0.0.1:8080/api/ctl/sessions/0123456789ab/record-close",
                {"symbol": "nvda", "price": "110", "fee": "0.05", "note": "x"},
            )
        ]
        assert "NVDA: 10 closed at $110, P&L -$8.90; 0 left" in accepted.output

    def test_liquidate_waits_for_the_server(self) -> None:
        timeouts: list[object] = []
        list_resp = _mock_response(json_data={"sessions": [_OLD]})

        def _mock_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            if method == "GET":
                return list_resp
            timeouts.append(kwargs["timeout"])
            return _mock_response(json_data={"closed": 1})

        with patch("printer.cli_ctl.httpx.request", side_effect=_mock_request):
            result = runner.invoke(app, ["ctl", "liquidate", "0123456789ab", "-y"])

        assert result.exit_code == 0, result.output
        assert timeouts == [_LIQUIDATE_TIMEOUT]
        assert "Sent 1 closing order" in result.output

    def test_two_live_sessions_of_one_name_error(self) -> None:
        other_live = {**_OLD, "status": "running"}
        result, calls = _invoke_against([_NEW, other_live], "stop", "example-options-trader")

        assert result.exit_code == 1
        assert calls == []
        assert "matches 2 sessions" in result.output

    def test_no_in_scope_session_names_the_others(self) -> None:
        result, calls = _invoke_against([_NEW], "resume", "example-options-trader")

        assert result.exit_code == 1
        assert calls == []
        assert "No 'example-options-trader' session this command can act on" in result.output
        assert "fedcba987654 (sleeping" in result.output

    def test_full_id_wins_over_scope(self) -> None:
        """An explicit ID goes to the server even outside the command's scope."""
        result, calls = _invoke_against([_NEW, _OLD], "stop", "0123456789ab")

        assert result.exit_code == 0, result.output
        assert calls == [("POST", "http://127.0.0.1:8080/api/ctl/sessions/0123456789ab/stop")]

    def test_ambiguous_prefix(self) -> None:
        a = {**_NEW, "session_id": "abc123000000"}
        b = {**_NEW, "session_id": "abc456000000", "strategy": "example-stock-trader"}
        result, calls = _invoke_against([a, b], "stop", "abc")

        assert result.exit_code == 1
        assert calls == []
        assert "Ambiguous prefix 'abc'" in result.output

    def test_truncated_list_refuses_names_but_passes_full_ids(self) -> None:
        filler = [
            {"session_id": f"{i:012x}", "strategy": f"s{i}", "status": "stopped"}
            for i in range(_ALL_SESSIONS)
        ]
        by_name, calls = _invoke_against(filler, "resume", "example-options-trader")
        assert by_name.exit_code == 1
        assert "Too many sessions" in by_name.output
        assert calls == []

        by_id, calls = _invoke_against(filler, "resume", "fedcba987654")
        assert by_id.exit_code == 0, by_id.output
        assert calls == [("POST", "http://127.0.0.1:8080/api/ctl/sessions/fedcba987654/resume")]


class TestCtlTools:
    def test_list_tools(self) -> None:
        resp = _mock_response(
            json_data={
                "tools": [
                    {
                        "name": "fetch_webpage",
                        "description": "Fetch a web page",
                        "tags": ["research"],
                    },
                    {"name": "get_quote", "description": "Get stock quote", "tags": ["stocks"]},
                ]
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "tools"])

        assert result.exit_code == 0
        assert "fetch_webpage" in result.output
        assert "get_quote" in result.output

    def test_list_tools_with_strategy(self) -> None:
        resp = _mock_response(
            json_data={
                "tools": [
                    {"name": "get_quote", "description": "Get stock quote", "tags": ["stocks"]}
                ],
                "strategy": "example-stock-trader",
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "tools", "--strategy", "example-stock-trader"])

        assert result.exit_code == 0
        assert "get_quote" in result.output
        assert "example-stock-trader" in result.output

    def test_list_tools_empty(self) -> None:
        resp = _mock_response(json_data={"tools": []})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "tools"])

        assert result.exit_code == 0
        assert "No tools" in result.output


class TestCtlTool:
    def test_call_tool(self) -> None:
        resp = _mock_response(
            json_data={
                "tool": "fetch_webpage",
                "content": [
                    {"type": "text", "text": '{"url": "https://example.com", "content": "Hello"}'}
                ],
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(
                app, ["ctl", "tool", "fetch_webpage", "--arg", "url=https://example.com"]
            )

        assert result.exit_code == 0
        assert "example.com" in result.output

    def test_call_tool_plain_text(self) -> None:
        resp = _mock_response(
            json_data={
                "tool": "fetch_webpage",
                "content": [{"type": "text", "text": "Just some plain text content"}],
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(
                app, ["ctl", "tool", "fetch_webpage", "--arg", "url=https://ex.com"]
            )

        assert result.exit_code == 0
        assert "Just some plain text" in result.output

    def test_call_tool_image_block_described(self) -> None:
        # An image result has no `text` field; the CLI should describe it, not
        # render empty output.
        resp = _mock_response(
            json_data={
                "tool": "fetch_webpage",
                "content": [{"type": "image", "data": "QUJDRA==", "mimeType": "image/jpeg"}],
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(
                app, ["ctl", "tool", "fetch_webpage", "--arg", "url=https://ex.com/x.jpg"]
            )

        assert result.exit_code == 0
        assert "image content" in result.output
        assert "image/jpeg" in result.output

    def test_call_tool_invalid_arg_format(self) -> None:
        result = runner.invoke(app, ["ctl", "tool", "fetch_webpage", "--arg", "badformat"])

        assert result.exit_code == 1
        assert "KEY=VALUE" in result.output

    def test_call_tool_error_response(self) -> None:
        resp = _mock_response(status_code=422, json_data={"detail": "Tool not found"})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "tool", "nonexistent", "--arg", "x=1"])

        assert result.exit_code == 1
        assert "Tool not found" in result.output

    def test_rejected_body_names_each_field(self) -> None:
        detail = [
            {
                "type": "float_parsing",
                "loc": ["body", "timeout"],
                "msg": "Input should be a valid number",
                "input": "soon",
            },
            {"type": "missing", "loc": ["body"], "msg": "Field required", "input": None},
        ]
        resp = _mock_response(status_code=422, json_data={"detail": detail})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "tool", "get_quote"])

        assert result.exit_code == 1
        assert "timeout: Input should be a valid number; body: Field required" in result.output


class TestCtlTestSession:
    def test_create_test_session(self) -> None:
        resp = _mock_response(
            json_data={
                "mcp_url": "http://127.0.0.1:12345/mcp",
                "token": "abc123hex",
                "strategy": "_test",
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "test-session"])

        assert result.exit_code == 0
        assert "http://127.0.0.1:12345/mcp" in result.output
        assert "abc123hex" in result.output

    def test_create_test_session_with_strategy(self) -> None:
        resp = _mock_response(
            json_data={
                "mcp_url": "http://127.0.0.1:12345/mcp",
                "token": "abc123hex",
                "strategy": "example-stock-trader",
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(
                app, ["ctl", "test-session", "--strategy", "example-stock-trader"]
            )

        assert result.exit_code == 0
        assert "example-stock-trader" in result.output

    def test_delete_test_session(self) -> None:
        resp = _mock_response(json_data={"ok": True})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "test-session", "--delete"])

        assert result.exit_code == 0
        assert "deleted" in result.output

    def test_inspect_launches_inspector(self) -> None:
        resp = _mock_response(
            json_data={
                "mcp_url": "http://127.0.0.1:12345/mcp",
                "token": "abc123hex",
                "strategy": "_test",
            }
        )
        mock_popen = MagicMock()
        mock_popen.wait = MagicMock(return_value=0)

        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp),
            patch("printer.cli_ctl.shutil.which", return_value="/usr/bin/npx"),
            patch("printer.cli_ctl.subprocess.Popen", return_value=mock_popen) as popen_call,
        ):
            result = runner.invoke(app, ["ctl", "test-session", "--inspect"])

        assert result.exit_code == 0
        # Should launch npx with transport, URL, and auth header
        popen_args = popen_call.call_args[0][0]
        assert popen_args[0:2] == ["npx", "@modelcontextprotocol/inspector"]
        assert "--transport" in popen_args
        assert "--server-url" in popen_args
        assert "http://127.0.0.1:12345/mcp" in popen_args
        assert "--header" in popen_args
        assert "Authorization: Bearer abc123hex" in popen_args

    def test_inspect_no_npx(self) -> None:
        resp = _mock_response(
            json_data={
                "mcp_url": "http://127.0.0.1:12345/mcp",
                "token": "abc123hex",
                "strategy": "_test",
            }
        )
        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp),
            patch("printer.cli_ctl.shutil.which", return_value=None),
        ):
            result = runner.invoke(app, ["ctl", "test-session", "--inspect"])

        assert result.exit_code == 1
        assert "npx not found" in result.output


# Each ctl command that records an operator outcome: its endpoint and response key.
_OUTCOME_COMMANDS = [
    ("triage", "/api/ctl/ops/findings", "finding"),
    ("feedback", "/api/ctl/feedback", "feedback"),
]

_TRIAGED_FEEDBACK: dict[str, object] = {
    "id": "fb12345678ab",
    "category": "issue",
    "strategy_name": "example-prediction-trader",
    "message": "Order refused",
    "session_id": "a1b2c3d4e5f6",
    "created_at": "2026-10-29T08:00:00Z",
    "outcome": "dismissed",
    "outcome_note": "duplicate of 0a1b2c3d4e5f",
    "outcome_at": "2026-11-12T18:00:00Z",
}


class TestCtlFindings:
    def test_list_findings(self) -> None:
        resp = _mock_response(
            json_data={
                "findings": [
                    {
                        "id": "find1234abcd",
                        "severity": "critical",
                        "category": "tool_usage",
                        "strategy_name": "example-stock-trader",
                        "finding": "get_quote failing consistently",
                        "created_at": "2026-04-08T12:00:00Z",
                    },
                    {
                        "id": "find5678efgh",
                        "severity": "warning",
                        "category": "agent_behavior",
                        "strategy_name": None,
                        "finding": "Agent ignoring data",
                        "created_at": "2026-04-08T11:00:00Z",
                    },
                ]
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "findings"])

        assert result.exit_code == 0
        assert "find1234" in result.output
        assert "critical" in result.output
        assert "tool_usage" in result.output

    def test_list_findings_defaults_to_open_only(self) -> None:
        resp = _mock_response(json_data={"findings": []})

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            assert "open_only=true" in url
            return resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(app, ["ctl", "findings"])

        assert result.exit_code == 0
        assert "No open findings" in result.output

    def test_list_findings_all_shows_outcome_column(self) -> None:
        resp = _mock_response(
            json_data={
                "findings": [
                    {
                        "id": "fdone789",
                        "severity": "warning",
                        "category": "test",
                        "strategy_name": None,
                        "finding": "Handled",
                        "created_at": "2026-04-08T11:00:00Z",
                        "outcome": "resolved",
                        "outcome_note": "fixed",
                        "outcome_at": "2026-04-09T10:00:00Z",
                    },
                ]
            }
        )

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            assert "open_only" not in url
            return resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(app, ["ctl", "findings", "--all"])

        assert result.exit_code == 0
        assert "fdone789" in result.output
        assert "Outcome" in result.output
        # rich wraps the cell at the test terminal width; check both halves
        assert "resolved" in result.output
        assert "04-09" in result.output

    @pytest.mark.parametrize(("command", "path", "key"), _OUTCOME_COMMANDS)
    def test_triage_resolve_posts_outcome_with_note(
        self, command: str, path: str, key: str
    ) -> None:
        resp = _mock_response(
            json_data={
                key: {"id": "find1234abcd", "outcome": "resolved"},
                "label": "Marked resolved",
            }
        )
        seen: dict[str, object] = {}

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            seen["method"] = method
            seen["url"] = url
            seen["json"] = kwargs.get("json")
            return resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(
                app, ["ctl", command, "find1234", "resolve", "--note", "fixed: x, abc123"]
            )

        assert result.exit_code == 0, result.output
        assert seen["method"] == "POST"
        assert str(seen["url"]).endswith(f"{path}/find1234/outcome")
        assert seen["json"] == {"outcome": "resolved", "note": "fixed: x, abc123"}
        assert "Marked resolved" in result.output
        assert "find1234" in result.output

    @pytest.mark.parametrize(("command", "path", "key"), _OUTCOME_COMMANDS)
    @pytest.mark.parametrize(
        ("verb", "outcome", "label"),
        [("dismiss", "dismissed", "Marked dismissed"), ("reopen", "open", "Reopened")],
    )
    def test_triage_dismiss_and_reopen(
        self, command: str, path: str, key: str, verb: str, outcome: str, label: str
    ) -> None:
        resp = _mock_response(
            json_data={key: {"id": "find1234abcd", "outcome": None}, "label": label}
        )
        seen: dict[str, object] = {}

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            seen["json"] = kwargs.get("json")
            return resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(app, ["ctl", command, "find1234", verb])

        assert result.exit_code == 0, result.output
        assert seen["json"] == {"outcome": outcome, "note": ""}
        assert label in result.output

    def test_triage_errors(self) -> None:
        cases = [
            (["ctl", "triage", "find1234", "reopen", "--note", "why"], 1, "--note requires"),
            (["ctl", "triage", "find1234", "bogus"], 2, "bogus"),
            (["ctl", "triage", "find1234"], 2, "Missing argument"),
            (["ctl", "feedback", "fb1234", "reopen", "--note", "why"], 1, "--note requires"),
            (["ctl", "feedback", "fb1234", "--note", "why"], 1, "--note requires"),
            (["ctl", "feedback", "fb1234", "bogus"], 2, "bogus"),
            (["ctl", "feedback", "fb1234", "resolve", "--json"], 1, "--json shows records"),
        ]
        for argv, code, expected in cases:
            with patch("printer.cli_ctl.httpx.request") as req:
                result = runner.invoke(app, argv)
            assert result.exit_code == code, (argv, result.output)
            assert expected in result.output, (argv, result.output)
            req.assert_not_called()

    def test_list_findings_empty(self) -> None:
        resp = _mock_response(json_data={"findings": []})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "findings"])

        assert result.exit_code == 0
        assert "No open findings" in result.output

    def test_finding_detail(self) -> None:
        resp = _mock_response(
            json_data={
                "finding": {
                    "id": "find1234abcd",
                    "severity": "critical",
                    "category": "tool_usage",
                    "strategy_name": "example-stock-trader",
                    "finding": "get_quote failing consistently",
                    "recommendation": "Check Alpaca API status",
                    "evidence": "12 failures in cycles abc1, abc2",
                    "created_at": "2026-04-08T12:00:00Z",
                    "outcome": "dismissed",
                    "outcome_note": "expected: paper feed outage",
                    "outcome_at": "2026-04-09T08:30:00+00:00",
                }
            }
        )
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "findings", "find1234abcd"])

        assert result.exit_code == 0
        assert "get_quote failing" in result.output
        assert "Check Alpaca" in result.output
        assert "12 failures" in result.output
        assert "dismissed (2026-04-09T08:30)" in result.output
        assert "expected: paper feed outage" in result.output

    def test_severity_filter_passes_to_api(self) -> None:
        resp = _mock_response(json_data={"findings": []})

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            assert "severity=critical" in url
            return resp

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(app, ["ctl", "findings", "--severity", "critical"])

        assert result.exit_code == 0


_OPEN_FINDING: dict[str, object] = {
    "id": "find1234abcd",
    "severity": "warning",
    "category": "tool_usage",
    "strategy_name": "example-prediction-trader",
    "finding": "A finding long enough that the table cuts it short, but the JSON keeps it whole.",
    "created_at": "2026-11-12T03:00:00Z",
    "outcome": None,
}

# Rich markup, a close tag Rich can't match, and terminal escapes (OSC 52 clipboard
# write, CSI color), as agent or DB text might carry them.
_HOSTILE = "[/p] [bold]x[/bold] \x1b]52;c;cm0g\x07\x1b[31mz"
_HOSTILE_SHOWN = "[/p] [bold]x[/bold] ]52;c;cm0g[31mz"
_HOSTILE_FINDING = {
    **_OPEN_FINDING,
    "finding": _HOSTILE,
    "recommendation": _HOSTILE,
    "evidence": _HOSTILE,
    "outcome": "dismissed",
    "outcome_note": _HOSTILE,
    "outcome_at": "2026-11-12T18:00:00Z",
}
_HOSTILE_FEEDBACK = {**_TRIAGED_FEEDBACK, "message": _HOSTILE, "outcome_note": _HOSTILE}
_HOSTILE_SESSION = {
    **_session_detail({"realized": "0", "realized_on_open": "0", "unrealized": "0", "total": "0"}),
    "positions": [{"symbol": _HOSTILE, "qty": "1", "side": "long", "avg_entry_price": "2"}],
}
_HOSTILE_SETTLEMENT = {
    **_session_detail({"realized": "0", "realized_on_open": "0", "unrealized": "0", "total": "0"}),
    "settlements": [
        {
            "settled_at": "2026-12-18T15:00:00+00:00",
            "symbol": "EXMPL",
            "qty": "10",
            "price": "110",
            "pnl": "100",
            "result": None,
            "source": "operator",
            "note": _HOSTILE,
        }
    ],
}


# Each list command (also the response key it reads) and a record to return.
_LIST_COMMANDS = [
    ("findings", _OPEN_FINDING),
    ("feedback", _TRIAGED_FEEDBACK),
    ("findings", _HOSTILE_FINDING),
    ("feedback", _HOSTILE_FEEDBACK),
]


class TestCtlListOutput:
    """The findings and feedback lists: --json for scripts, and a note when a page is full."""

    @staticmethod
    def _run(command: str, records: list[dict[str, object]], *argv: str) -> Result:
        resp = _mock_response(json_data={command: records})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", command, *argv])
        assert result.exit_code == 0, result.output
        return result

    @pytest.mark.parametrize(("command", "record"), _LIST_COMMANDS)
    def test_json_prints_the_full_records(self, command: str, record: dict[str, object]) -> None:
        stdout = self._run(command, [record], "--json").stdout
        assert stdout == json.dumps([record], indent=2) + "\n"

    @pytest.mark.parametrize(("command", "record"), _LIST_COMMANDS)
    def test_json_with_an_id_prints_that_record(
        self, command: str, record: dict[str, object]
    ) -> None:
        detail_key = {"findings": "finding", "feedback": "feedback"}[command]
        resp = _mock_response(json_data={detail_key: record})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", command, "abc123", "--json"])
        assert result.exit_code == 0, result.output
        assert result.stdout == json.dumps(record, indent=2) + "\n"

    @pytest.mark.parametrize("as_json", [False, True])
    @pytest.mark.parametrize("count", [1, 2])
    @pytest.mark.parametrize(("command", "record"), _LIST_COMMANDS)
    def test_only_a_full_page_says_more_may_exist(
        self, command: str, record: dict[str, object], count: int, as_json: bool
    ) -> None:
        records = [{**record, "id": f"rec{i}"} for i in range(count)]
        argv = ["--limit", "2", *(["--json"] if as_json else [])]
        assert ("Showing the first 2" in self._run(command, records, *argv).stderr) == (count == 2)


class TestCtlFeedback:
    @staticmethod
    def _list(argv: list[str], items: list[dict[str, object]]) -> tuple[str, str]:
        """Run a feedback listing; returns (requested URL, output)."""
        seen: dict[str, str] = {}

        def _check_request(method: str, url: str, **kwargs: object) -> httpx.Response:
            seen["url"] = url
            return _mock_response(json_data={"feedback": items})

        with patch("printer.cli_ctl.httpx.request", side_effect=_check_request):
            result = runner.invoke(app, ["ctl", "feedback", *argv])
        assert result.exit_code == 0, result.output
        return seen["url"], result.output

    def test_default_lists_the_open_queue(self) -> None:
        url, output = self._list([], [])
        assert "open_only=true" in url
        assert "No open feedback" in output

    def test_all_lists_everything_with_outcomes(self) -> None:
        url, output = self._list(["--all"], [_TRIAGED_FEEDBACK])
        assert "open_only" not in url
        assert "Outcome" in output
        assert "dismissed" in output and "11-12" in output

    def test_observations_list_without_the_queue_filter(self) -> None:
        """Observations never wait in the queue, so asking for them lists them all."""
        url, output = self._list(["--category", "observation"], [])
        assert "category=observation" in url
        assert "open_only" not in url
        assert "No feedback" in output
        url, _ = self._list(["--category", "issue"], [])
        assert "category=issue" in url and "open_only=true" in url

    def test_detail_shows_the_outcome(self) -> None:
        resp = _mock_response(json_data={"feedback": {**_TRIAGED_FEEDBACK, "cycle_id": "cyc12345"}})
        with patch("printer.cli_ctl.httpx.request", return_value=resp):
            result = runner.invoke(app, ["ctl", "feedback", "fb1234"])

        assert result.exit_code == 0, result.output
        assert "Order refused" in result.output
        assert "dismissed (2026-11-12T18:00)" in result.output
        assert "duplicate of 0a1b2c3d4e5f" in result.output


class TestCtlRendersTextLiterally:
    """Agent and DB text prints as written: no markup, no crash, no terminal escapes."""

    @pytest.mark.parametrize(
        ("argv", "payload", "exit_code"),
        [
            (["findings", "--all"], {"findings": [_HOSTILE_FINDING]}, 0),
            (["findings", "find1234"], {"finding": _HOSTILE_FINDING}, 0),
            (["feedback", "--all"], {"feedback": [_HOSTILE_FEEDBACK]}, 0),
            (["feedback", "fb1234"], {"feedback": _HOSTILE_FEEDBACK}, 0),
            (["tool", "fetch_webpage"], {"content": [{"type": "text", "text": _HOSTILE}]}, 0),
            (["session", "abc123"], _HOSTILE_SESSION, 0),
            (["session", "abc123"], _HOSTILE_SETTLEMENT, 0),
            (["findings", "find1234"], {"detail": _HOSTILE}, 1),
        ],
        ids=[
            "findings",
            "finding",
            "feedback",
            "feedback-item",
            "tool",
            "session",
            "settlement-note",
            "error",
        ],
    )
    def test_rendered_literally(
        self, argv: list[str], payload: dict[str, object], exit_code: int
    ) -> None:
        resp = _mock_response(status_code=400 if exit_code else 200, json_data=payload)
        # The consoles read COLUMNS once at import, so pin their width here or the
        # list tables wrap the hostile text on an 80-column CI runner.
        with (
            patch("printer.cli_ctl.httpx.request", return_value=resp),
            patch("printer.cli_ctl.console._width", 200),
            patch("printer.cli_ctl.err_console._width", 200),
        ):
            result = runner.invoke(app, ["ctl", *argv])

        assert result.exit_code == exit_code, result.output
        assert _HOSTILE_SHOWN in result.output
        assert "\x1b" not in result.output and "\x07" not in result.output

    @pytest.mark.parametrize("count", [1, 2, 3])
    def test_trailing_backslashes_print_as_written(self, count: int) -> None:
        """Escaped Rich markup mangles a trailing backslash run: extra, halved, or
        escaping the closing style tag. Plain and styled cells both keep it."""
        text = "err" + "\\" * count
        account = {
            "label": "a",
            "state": "refused",
            "state_label": "Refused",
            "detail": text,
            "refusal_error": text,
        }
        claude = {"provider": "Claude", "title": "Claude account", "accounts": [account]}
        payload = {"sessions": [], "providers": [claude]}
        with patch("printer.cli_ctl.httpx.request", return_value=_mock_response(json_data=payload)):
            result = runner.invoke(app, ["ctl", "status"], env={"COLUMNS": "200"})

        assert result.exit_code == 0, result.output
        assert re.findall(r"err(\\*)", result.output) == ["\\" * count] * 2
        assert "[/" not in result.output


class TestParseArgValue:
    def test_string_value(self) -> None:
        from printer.cli_ctl import _parse_arg_value

        assert _parse_arg_value("hello") == "hello"
        assert _parse_arg_value("https://example.com") == "https://example.com"

    def test_numeric_value(self) -> None:
        from printer.cli_ctl import _parse_arg_value

        assert _parse_arg_value("42") == 42
        assert _parse_arg_value("3.14") == 3.14

    def test_boolean_null(self) -> None:
        from printer.cli_ctl import _parse_arg_value

        assert _parse_arg_value("true") is True
        assert _parse_arg_value("false") is False
        assert _parse_arg_value("null") is None

    def test_json_object(self) -> None:
        from printer.cli_ctl import _parse_arg_value

        assert _parse_arg_value('{"key": "value"}') == {"key": "value"}

    def test_malformed_json_returns_string(self) -> None:
        from printer.cli_ctl import _parse_arg_value

        assert _parse_arg_value("{bad json") == "{bad json"


class TestBootstrapCodexAuth:
    def test_writes_auth_when_env_set(self, tmp_path: Path, monkeypatch: Any) -> None:
        import base64 as _b64

        from printer.cli_setup import bootstrap_codex_auth

        payload = b'{"auth_mode": "chatgpt", "tokens": {"refresh_token": "rt"}}'
        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", _b64.b64encode(payload).decode("ascii"))
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        auth_path = tmp_path / "codex" / "auth.json"
        assert auth_path.read_bytes() == payload
        # POSIX-only: skip mode check on Windows-style filesystems.
        assert (auth_path.stat().st_mode & 0o777) == 0o600
        import os as _os

        assert _os.environ["CODEX_HOME"] == str(auth_path.parent)

    def test_noop_when_env_unset(self, tmp_path: Path, monkeypatch: Any) -> None:
        from printer.cli_setup import bootstrap_codex_auth

        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.delenv("PRINTER_CODEX_CLI_AUTH", raising=False)
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        assert not (tmp_path / "codex").exists()
        import os as _os

        assert "CODEX_HOME" not in _os.environ

    def test_a_fresh_sign_in_replaces_a_stored_copy_dated_in_the_future(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """Signing in again recovers: a stored copy whose last_refresh is past the clock
        can't be trusted to be newer, so the sign-in from .env replaces it."""
        from printer.cli_setup import bootstrap_codex_auth

        codex_dir = tmp_path / "codex"
        codex_dir.mkdir()
        stored = {"tokens": {"refresh_token": "junk"}, "last_refresh": "2099-01-01T00:00:00Z"}
        (codex_dir / "auth.json").write_text(json.dumps(stored))
        now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        fresh = json.dumps({"tokens": {"refresh_token": "fresh"}, "last_refresh": now})
        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", base64.b64encode(fresh.encode()).decode())

        bootstrap_codex_auth()

        on_disk = json.loads((codex_dir / "auth.json").read_text())
        assert on_disk["tokens"]["refresh_token"] == "fresh"

    def test_preserves_newer_on_disk_auth(self, tmp_path: Path, monkeypatch: Any) -> None:
        """A container restart shouldn't clobber a freshly-rotated on-disk auth.json
        with the stale snapshot from PRINTER_CODEX_CLI_AUTH (which was captured at
        printer setup time and can easily be weeks old)."""
        import base64 as _b64
        import json as _json

        from printer.cli_setup import bootstrap_codex_auth

        codex_dir = tmp_path / "codex"
        codex_dir.mkdir()
        on_disk = codex_dir / "auth.json"
        on_disk.write_text(
            _json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"refresh_token": "RT_NEW"},
                    "last_refresh": "2026-05-18T18:00:00Z",
                }
            )
        )
        env_blob = _json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"refresh_token": "RT_OLD"},
                "last_refresh": "2026-05-05T04:35:36Z",
            }
        ).encode("utf-8")

        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", _b64.b64encode(env_blob).decode("ascii"))
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        data = _json.loads(on_disk.read_text())
        assert data["tokens"]["refresh_token"] == "RT_NEW", (
            "Bootstrap clobbered a newer on-disk auth.json — refresh_token_reused incident waiting "
            "to happen"
        )

    def test_overwrites_when_env_is_newer(self, tmp_path: Path, monkeypatch: Any) -> None:
        """A fresh `printer setup` should overwrite older on-disk state."""
        import base64 as _b64
        import json as _json

        from printer.cli_setup import bootstrap_codex_auth

        codex_dir = tmp_path / "codex"
        codex_dir.mkdir()
        on_disk = codex_dir / "auth.json"
        on_disk.write_text(
            _json.dumps(
                {
                    "auth_mode": "chatgpt",
                    "tokens": {"refresh_token": "RT_OLD"},
                    "last_refresh": "2026-05-01T00:00:00Z",
                }
            )
        )
        env_blob = _json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"refresh_token": "RT_NEW"},
                "last_refresh": "2026-05-18T18:00:00Z",
            }
        ).encode("utf-8")

        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", _b64.b64encode(env_blob).decode("ascii"))
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        assert _json.loads(on_disk.read_text())["tokens"]["refresh_token"] == "RT_NEW"

    def test_preserves_on_disk_when_no_last_refresh(self, tmp_path: Path, monkeypatch: Any) -> None:
        """Conservative default: when we can't compare timestamps, keep on-disk.
        The on-disk file might have been freshly rotated by an older codex CLI
        that didn't write last_refresh — clobbering it would resurrect the
        refresh_token_reused bug."""
        import base64 as _b64
        import json as _json

        from printer.cli_setup import bootstrap_codex_auth

        codex_dir = tmp_path / "codex"
        codex_dir.mkdir()
        on_disk = codex_dir / "auth.json"
        on_disk.write_text(
            _json.dumps({"auth_mode": "chatgpt", "tokens": {"refresh_token": "RT_DISK"}})
        )
        env_blob = _json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"refresh_token": "RT_ENV"},
                "last_refresh": "2026-05-18T18:00:00Z",
            }
        ).encode("utf-8")

        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", _b64.b64encode(env_blob).decode("ascii"))
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        assert _json.loads(on_disk.read_text())["tokens"]["refresh_token"] == "RT_DISK"

    def test_overwrites_corrupt_on_disk(self, tmp_path: Path, monkeypatch: Any) -> None:
        """Best-effort recovery: if on-disk is garbage, the env blob is at least
        a valid (if stale) starting point — codex CLI can refresh from there."""
        import base64 as _b64
        import json as _json

        from printer.cli_setup import bootstrap_codex_auth

        codex_dir = tmp_path / "codex"
        codex_dir.mkdir()
        on_disk = codex_dir / "auth.json"
        on_disk.write_text("{not valid json")
        env_blob = _json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {"refresh_token": "RT_ENV"},
                "last_refresh": "2026-05-01T00:00:00Z",
            }
        ).encode("utf-8")

        monkeypatch.setattr("printer.cli_setup.PRINTER_DIR", tmp_path)
        monkeypatch.setenv("PRINTER_CODEX_CLI_AUTH", _b64.b64encode(env_blob).decode("ascii"))
        monkeypatch.delenv("CODEX_HOME", raising=False)

        bootstrap_codex_auth()

        assert _json.loads(on_disk.read_text())["tokens"]["refresh_token"] == "RT_ENV"
