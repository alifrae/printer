"""What this instance needs before it can run a strategy."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from printer.brokers.names import BrokerName
from printer.config import OPENAI_API_BASE_URL, CustomOpenAISettings, OpenAIAuthMode, Settings
from printer.core.readiness import (
    SignIn,
    keys_refusal,
    model_sign_ins,
    sign_in_refusal,
    sign_ins,
    start_refusal,
    system_harness,
    unsigned_roles,
)
from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
from printer.harnesses.custom.openai_auth import AuthStatus
from printer.harnesses.custom.openai_provider import VALID_EFFORTS
from printer.support.credentials import Credential, Credentials
from printer.support.model_config import RoleConfig, RoleDefaults
from printer.support.types import AgentHarnessType, MarketType
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import confined_settings, make_strategy

CLAUDE = AgentHarnessType.CLAUDE_AGENT_SDK
_GPT = AgentHarnessType.CUSTOM_OPENAI
_LOCAL = "http://127.0.0.1:11434/v1"
_NO_WINDOW = (
    f"No context window is known for standin-pro-1 at {_LOCAL}: set "
    "CUSTOM_OPENAI__CONTEXT_WINDOW to the window the server gives it, in tokens"
)
_API_KEY = SignIn("API key (billed)", confirmed=True)
_CLAUDE_CODE = SignIn(
    "signed in through Claude Code's own login", confirmed=True, machine_login=True
)


class TestSignIns:
    def test_reads_each_harness(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        """Claude from its sign-in or API key, OpenAI from its auth, Codex from its file."""
        (tmp_path / "auth.json").write_text("{}")
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        claude = Credentials(Credential(token="sk-ant-a", label="a"))
        openai = MagicMock(status=lambda: AuthStatus("ChatGPT plan", "available", ""))
        assert sign_ins(Settings(), {CLAUDE: claude}, openai, claude_code_login=None) == {
            CLAUDE: SignIn("subscription sign-in", confirmed=True),
            AgentHarnessType.CUSTOM_OPENAI: SignIn("ChatGPT plan", confirmed=True),
            AgentHarnessType.CODEX: SignIn("signed in", confirmed=True),
        }

    def test_an_api_key_signs_claude_in_and_a_refused_openai_is_out(self):
        openai = MagicMock(status=lambda: AuthStatus("ChatGPT plan", "refused", "Not signed in"))
        found = sign_ins(Settings(anthropic_api_key="sk"), {}, openai, claude_code_login=False)
        assert found == {CLAUDE: _API_KEY}

    def test_none_without_a_sign_in_when_runs_are_confined(self):
        """A confined run has no Claude Code login to fall back on, whatever the CLI
        here says."""
        assert sign_ins(confined_settings(), {}, FakeOpenAIAuth(), claude_code_login=True) == {}

    @pytest.mark.parametrize(
        ("claude_code_login", "found"),
        [
            (True, {CLAUDE: _CLAUDE_CODE}),
            (False, {}),
            (
                None,
                {
                    CLAUDE: SignIn(
                        "may be signed in through Claude Code's own login",
                        confirmed=False,
                        machine_login=True,
                    )
                },
            ),
        ],
        ids=["signed-in", "signed-out", "no-answer"],
    )
    def test_unconfined_claude_falls_back_on_the_cli_login(
        self, claude_code_login: bool | None, found: dict[AgentHarnessType, SignIn]
    ):
        """A run keeps the operator's HOME, where Claude Code may be logged in. The CLI
        says whether it is; when it can't say, a start isn't refused on a guess."""
        signed_in = sign_ins(Settings(), {}, FakeOpenAIAuth(), claude_code_login=claude_code_login)
        assert signed_in == found

    async def test_the_cli_is_asked_only_when_its_login_is_the_fallback(self):
        login = _ScriptedLogin(True)
        found = await model_sign_ins(
            Settings(anthropic_api_key="sk"), {}, FakeOpenAIAuth(), login, fresh=False
        )
        assert (found, login.asks) == ({CLAUDE: _API_KEY}, 0)
        found = await model_sign_ins(Settings(), {}, FakeOpenAIAuth(), login, fresh=False)
        assert (found, login.asks) == ({CLAUDE: _CLAUDE_CODE}, 1)
        assert (
            await model_sign_ins(confined_settings(), {}, FakeOpenAIAuth(), login, fresh=False)
            == {}
        )
        assert login.asks == 1


class _ScriptedLogin(ClaudeCodeLogin):
    """A Claude Code login whose CLI answers *answers* in turn, counting the asks."""

    def __init__(self, *answers: bool | None, ttl: float = 60.0) -> None:
        self.clock = 0.0
        super().__init__(ttl=ttl, clock=lambda: self.clock)
        self._answers = list(answers)
        self.asks = 0

    async def _ask(self) -> bool | None:
        self.asks += 1
        return self._answers[min(self.asks, len(self._answers)) - 1]


def _fake_cli(tmp_path: Path, script: str) -> Path:
    cli = tmp_path / "claude"
    cli.write_text(f"#!/bin/sh\n{script}\n")
    cli.chmod(0o755)
    return cli


class TestClaudeCodeLogin:
    """`claude auth status` says whether Claude Code's own login is signed in."""

    @pytest.mark.parametrize(("logged_in", "answer"), [("true", True), ("false", False)])
    async def test_reads_the_cli_answer(self, tmp_path: Path, logged_in: str, answer: bool):
        cli = _fake_cli(
            tmp_path,
            f'[ "$*" = "auth status --json" ] && echo \'{{"loggedIn": {logged_in}}}\'',
        )
        assert await ClaudeCodeLogin(cli=cli).signed_in() is answer

    @pytest.mark.parametrize(
        "script",
        ["echo 'not json'", 'echo \'{"loggedIn": "yes"}\'', "echo '[]'", "exit 3"],
        ids=["not-json", "not-a-bool", "not-an-object", "no-output"],
    )
    async def test_an_answer_it_cant_read_is_no_answer(self, tmp_path: Path, script: str):
        assert await ClaudeCodeLogin(cli=_fake_cli(tmp_path, script)).signed_in() is None

    async def test_a_missing_or_slow_cli_is_no_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        assert await ClaudeCodeLogin(cli=tmp_path / "missing").signed_in() is None
        assert await ClaudeCodeLogin(cli=None).signed_in() is None  # none installed (conftest)
        monkeypatch.setattr("printer.harnesses.claude_agent_sdk._LOGIN_TIMEOUT", 0.2)
        slow = _fake_cli(tmp_path, "sleep 5; echo '{\"loggedIn\": true}'")
        assert await ClaudeCodeLogin(cli=slow).signed_in() is None

    async def test_an_answer_stands_for_its_ttl_unless_asked_fresh(self):
        login = _ScriptedLogin(False, True, True)
        assert await login.signed_in() is False
        login.clock = 59.0
        assert (await login.signed_in(), login.asks) == (False, 1)
        assert (await login.signed_in(fresh=True), login.asks) == (True, 2)
        login.clock = 119.0
        assert (await login.signed_in(), login.asks) == (True, 3)


class TestRefusals:
    def test_a_broker_without_keys_names_the_keys(self):
        refusal = start_refusal(
            Settings(), make_strategy(markets=[MarketType.PREDICTION], harness="noop")
        )
        assert refusal == (
            "Needs Kalshi credentials for prediction: set KALSHI_API_KEY_ID and "
            "KALSHI_PRIVATE_KEY in .env."
        )

    @pytest.mark.parametrize(
        ("harness", "signed_in", "refused"),
        [
            (CLAUDE, set(), True),
            (CLAUDE, {CLAUDE}, False),
            (AgentHarnessType.CODEX, {CLAUDE}, True),
            (AgentHarnessType.NOOP, set(), False),
        ],
    )
    def test_the_agent_harness_needs_a_sign_in(
        self, harness: AgentHarnessType, signed_in: set[AgentHarnessType], refused: bool
    ):
        refusal = sign_in_refusal(Settings(), make_strategy(harness=harness), signed_in)
        assert (refusal is not None) is refused

    @pytest.mark.parametrize(
        ("harness", "confined", "next_step"),
        [
            # Claude's token or API key is read from .env at boot.
            (
                CLAUDE,
                False,
                (
                    "set ANTHROPIC_API_KEY in .env, or run uv run printer setup for a Claude "
                    "subscription, then restart Printer."
                ),
            ),
            # Each run copies codex's auth.json; in the container it comes from .env at boot.
            (AgentHarnessType.CODEX, False, "run uv run printer setup."),
            (AgentHarnessType.CODEX, True, "run uv run printer setup, then restart Printer."),
            # The sign-in record is re-read when it changes.
            (
                AgentHarnessType.CUSTOM_OPENAI,
                False,
                (
                    "run uv run printer setup (on a server, see docs/operations.md, Signing "
                    "in with ChatGPT on a server)."
                ),
            ),
            # Setup's sign-in stays on the host.
            (
                AgentHarnessType.CUSTOM_OPENAI,
                True,
                "follow docs/operations.md, Sign-ins in the container.",
            ),
        ],
    )
    def test_names_the_missing_sign_in_and_its_next_step(
        self, harness: AgentHarnessType, confined: bool, next_step: str
    ):
        settings = confined_settings() if confined else Settings()
        refusal = sign_in_refusal(settings, make_strategy(harness=harness), set())
        label = {CLAUDE: "Claude", AgentHarnessType.CODEX: "Codex CLI"}.get(harness, "OpenAI")
        assert refusal == f"Needs a sign-in for {label} ({harness}): {next_step}"

    @pytest.mark.parametrize(
        ("base_url", "custom", "light", "harness", "refusal"),
        [
            pytest.param(
                _LOCAL, {"model": "standin-pro-1"}, None, _GPT, _NO_WINDOW, id="no-window"
            ),
            pytest.param(
                _LOCAL,
                {"model": "standin-pro-1", "effort": "turbo", "context_window": 32_768},
                None,
                _GPT,
                f"Invalid effort 'turbo', must be one of {sorted(VALID_EFFORTS)}",
                id="unknown-effort",
            ),
            pytest.param(
                _LOCAL,
                {},
                RoleConfig(harness=_GPT, model="standin-pro-1"),
                AgentHarnessType.NOOP,
                _NO_WINDOW,
                id="a-role-off-the-agents-harness",
            ),
            pytest.param(
                _LOCAL,
                {"model": "standin-pro-1", "context_window": 32_768},
                None,
                _GPT,
                None,
                id="window-set",
            ),
            pytest.param(
                OPENAI_API_BASE_URL,
                {"model": "gpt-unlisted"},
                None,
                _GPT,
                None,
                id="openai-guesses-200k",
            ),
        ],
    )
    def test_a_custom_openai_run_its_harness_cant_build(
        self,
        base_url: str,
        custom: dict[str, Any],
        light: RoleConfig | None,
        harness: AgentHarnessType,
        refusal: str | None,
    ):
        """The provider's own reason, for the agent or a role on custom_openai: an effort
        it can't send, or a model with no known window off OpenAI's endpoint."""
        endpoint = CustomOpenAISettings(
            auth_mode=OpenAIAuthMode.API_KEY, api_key="placeholder", base_url=base_url, **custom
        )
        settings = Settings(
            custom_openai=endpoint, models=RoleDefaults(light=light or RoleConfig())
        )
        assert start_refusal(settings, make_strategy(harness=harness, model="")) == refusal


class TestUnsignedRoles:
    def test_roles_follow_the_agent_harness_by_default(self):
        strategy = make_strategy(harness=AgentHarnessType.CUSTOM_OPENAI)
        assert unsigned_roles(Settings(), strategy, {AgentHarnessType.CUSTOM_OPENAI}) == {}

    def test_a_role_on_another_harness_without_a_sign_in(self):
        """A global default or the strategy's roles block can move a role off the
        agent's harness; the screen follows the dreamer."""
        settings = Settings(models=RoleDefaults(watcher=RoleConfig(harness=CLAUDE)))
        strategy = make_strategy(
            harness=AgentHarnessType.CUSTOM_OPENAI, roles={"dreamer": RoleConfig(harness=CLAUDE)}
        )
        unsigned = unsigned_roles(settings, strategy, {AgentHarnessType.CUSTOM_OPENAI})
        assert unsigned == {CLAUDE: ["watcher", "dreamer", "screen"]}

    def test_a_fallback_without_a_sign_in(self):
        strategy = make_strategy(
            harness=CLAUDE, fallback={"harness": AgentHarnessType.CUSTOM_OPENAI}
        )
        unsigned = unsigned_roles(Settings(), strategy, {CLAUDE})
        assert unsigned == {AgentHarnessType.CUSTOM_OPENAI: ["fallback"]}

    def test_switched_off_dreams_are_not_counted(self):
        settings = Settings(dreamer_enabled=False, light_dream_enabled=False)
        roles = unsigned_roles(settings, make_strategy(harness=CLAUDE), set())[CLAUDE]
        assert not {"dreamer", "screen", "light"} & set(roles)


_PLAN = SignIn("ChatGPT plan", confirmed=True)
_MAY_BE = SignIn(
    "may be signed in through Claude Code's own login", confirmed=False, machine_login=True
)
_CODEX = SignIn("signed in", confirmed=True)


class TestSystemHarness:
    """A run no strategy decides takes a sign-in given to Printer before the machine's
    own Claude Code login, which the person may use for their own work, not for it."""

    @pytest.mark.parametrize(
        ("found", "harness"),
        [
            # Signed in to both: on Claude.
            ({CLAUDE: _API_KEY, AgentHarnessType.CUSTOM_OPENAI: _PLAN}, CLAUDE),
            ({CLAUDE: _API_KEY, AgentHarnessType.CODEX: _CODEX}, CLAUDE),
            ({AgentHarnessType.CUSTOM_OPENAI: _PLAN, AgentHarnessType.CODEX: _CODEX}, _GPT),
            ({AgentHarnessType.CODEX: _CODEX}, AgentHarnessType.CODEX),
            ({CLAUDE: _CLAUDE_CODE, AgentHarnessType.CUSTOM_OPENAI: _PLAN}, _GPT),
            ({CLAUDE: _CLAUDE_CODE, AgentHarnessType.CODEX: _CODEX}, AgentHarnessType.CODEX),
            ({CLAUDE: _CLAUDE_CODE}, CLAUDE),
            # Not on a login nobody can confirm.
            ({CLAUDE: _MAY_BE, AgentHarnessType.CUSTOM_OPENAI: _PLAN}, _GPT),
            ({CLAUDE: _MAY_BE}, None),
            ({}, None),
        ],
        ids=[
            "claude-and-gpt",
            "claude-and-codex",
            "gpt-and-codex",
            "codex-only",
            "claude-code-and-gpt",
            "claude-code-and-codex",
            "claude-code-only",
            "unconfirmed-claude-code-and-gpt",
            "unconfirmed-claude-code-only",
            "none",
        ],
    )
    def test_picks_the_first_given_to_printer_then_the_machine_s_login(
        self, found: dict[AgentHarnessType, SignIn], harness: AgentHarnessType | None
    ):
        assert system_harness(found) is harness


_REFUSED = {BrokerName.ALPACA: "Alpaca API error 401: unauthorized.\nAlpaca refused these keys."}


class TestKeysRefusal:
    """A broker that refused its keys at startup refuses a fresh start on it, and only
    on it."""

    def test_a_strategy_on_that_broker_is_refused_with_its_answer(self):
        strategy = make_strategy(markets=[MarketType.STOCKS])
        assert keys_refusal(strategy, _REFUSED) == (
            "Alpaca API error 401: unauthorized. Alpaca refused these keys. Fix them in "
            ".env, then restart Printer."
        )

    def test_another_brokers_strategy_and_no_refusal_pass(self):
        assert keys_refusal(make_strategy(markets=[MarketType.PREDICTION]), _REFUSED) is None
        assert keys_refusal(make_strategy(markets=[MarketType.STOCKS]), {}) is None
