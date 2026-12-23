"""The custom_openai endpoint check (`printer openai-auth check`, and setup's Check): a
run's requests for each model and effort pair custom_openai runs use, and a report of how
the endpoint answered."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from printer import cli_openai
from printer.cli import app
from printer.config import OPENAI_API_BASE_URL, Settings
from printer.harnesses.custom.openai_provider import (
    FINAL_ONLY,
    NOT_A_STREAM,
    OpenAIResponsesProvider,
)
from printer.support.model_config import RoleConfig, RoleDefaults
from printer.support.types import AgentHarnessType
from tests.agent_fakes import FakeOpenAIAuth, FakeResponsesServer, completed, sse

LOCAL = "http://127.0.0.1:11434/v1"
DOCS = 'docs/operations.md, "Other OpenAI-compatible endpoints"'
NO_SEARCH = "Tool type 'web_search' is not supported; only function tools are."
EVERY_ROLE = "advisor, agent, dreamer, light, ops, optimizer, screen, summarize, watcher, webprobe"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeResponsesServer:
    """The endpoint every provider the check builds talks to."""
    fake = FakeResponsesServer(models={})

    def http(provider: OpenAIResponsesProvider) -> httpx.AsyncClient:
        provider._client = provider._client or fake.client()
        return provider._client

    monkeypatch.setattr(OpenAIResponsesProvider, "_http", http)
    return fake


def _local_endpoint(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    env = {
        "CUSTOM_OPENAI__AUTH_MODE": "api_key",
        "CUSTOM_OPENAI__BASE_URL": LOCAL,
        "CUSTOM_OPENAI__API_KEY": "placeholder",
        "MODELS__AGENT__MODEL": "qwen3:32b",
        "MODELS__AGENT__EFFORT": "none",
    } | extra
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def _one_model(monkeypatch: pytest.MonkeyPatch, effort: str = "low", **extra: str) -> None:
    """Every custom_openai role on qwen3:32b at *effort*, its window set, at LOCAL."""
    _local_endpoint(
        monkeypatch,
        CUSTOM_OPENAI__CONTEXT_WINDOW="32768",
        CUSTOM_OPENAI__MODEL="qwen3:32b",
        CUSTOM_OPENAI__EFFORT=effort,
        **extra,
    )
    for name in ("MODELS__AGENT__MODEL", "MODELS__AGENT__EFFORT"):
        monkeypatch.delenv(name)


async def _check(capsys: pytest.CaptureFixture[str], settings: Settings | None = None) -> str:
    """The check's report, whitespace collapsed, after asserting its verdict matches its
    last line."""
    works = await cli_openai.check(settings or Settings(_env_file=None))  # type: ignore[call-arg]
    shown = " ".join(capsys.readouterr().err.split())
    assert works is (" pair works (" in shown)
    return shown


def _responses(
    answer: Callable[[dict[str, Any]], httpx.Response | None],
) -> Callable[[httpx.Request], httpx.Response | None]:
    """An endpoint answer for /responses requests alone, from their bodies."""

    def answering(request: httpx.Request) -> httpx.Response | None:
        if not request.url.path.endswith("/responses"):
            return None
        return answer(json.loads(request.content))

    return answering


def _refused(param: str, message: str, code: str, status: int = 400) -> httpx.Response:
    error = {"message": message, "type": "invalid_request_error", "param": param, "code": code}
    return httpx.Response(status, json={"error": error})


@pytest.mark.parametrize(
    ("effort", "reasoning", "usage", "facts"),
    [
        (
            "low",
            True,
            {"input_tokens": 9, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 0}},
            "reasoning: came back usage: reported, with cached-token counts",
        ),
        (
            "low",
            False,
            {"input_tokens": 9, "output_tokens": 2},
            "usage: reported, without cached-token counts",
        ),
        (
            "none",
            False,
            None,
            (
                "reasoning: not asked for (effort none) "
                "usage: not reported, so runs show no tokens or cost and never compact"
            ),
        ),
    ],
    ids=["everything", "no-reasoning-no-cache-counts", "effort-none-no-usage"],
)
async def test_a_pair_reports_its_round_trip_reasoning_usage_window_and_price(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    server: FakeResponsesServer,
    effort: str,
    reasoning: bool,
    usage: dict[str, Any] | None,
    facts: str,
) -> None:
    _one_model(monkeypatch, effort)
    server.models = {"qwen3:32b": None}
    server.reasoning, server.usage = reasoning, usage
    shown = await _check(capsys)
    assert shown == (
        f"Checking custom_openai at {LOCAL} (API key) "
        f"✓ qwen3:32b at {effort} ({EVERY_ROLE}) model list: listed "
        f"round trip: called the tool, then submitted the report {facts} "
        "context window: 32,768 tokens price: none known, so its runs show no cost "
        "✓ Every model and effort pair works (1 checked)"
    )
    # A run's two requests: the check's tool call, then its report.
    assert [b["model"] for b in server.bodies] == ["qwen3:32b", "qwen3:32b"]


async def test_openais_models_have_a_window_and_a_price_and_the_key_stays_unsaid(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    monkeypatch.setattr(
        "printer.harnesses.custom.openai_auth.load_openai_auth",
        lambda _settings: FakeOpenAIAuth(base_url=OPENAI_API_BASE_URL),
    )
    monkeypatch.setenv("CUSTOM_OPENAI__MODEL", "gpt-6.2-sol")
    monkeypatch.setenv("CUSTOM_OPENAI__EFFORT", "max")
    server.models = {"gpt-6.2-sol": ["max"]}
    shown = await _check(capsys)
    assert shown.startswith(f"Checking custom_openai at {OPENAI_API_BASE_URL} (ChatGPT plan) ✓")
    assert "context window: 872,000 tokens price: known" in shown
    assert "tok-1" not in shown


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (
            lambda body: httpx.Response(404, json={"detail": "Not Found"}),
            (
                f"{LOCAL}/responses answered 404: the endpoint doesn't serve the Responses API, "
                f"which custom_openai needs. A gateway in front of it can ({DOCS})."
            ),
        ),
        (
            lambda body: httpx.Response(200, json={"status": "completed", "output": []}),
            f"{LOCAL}/responses {NOT_A_STREAM} ({DOCS}).",
        ),
        (
            lambda body: httpx.Response(
                200,
                content=sse(completed(output=[{"type": "message", "content": []}])).encode(),
                headers={"content-type": "text/event-stream"},
            ),
            f"{LOCAL}/responses {FINAL_ONLY} ({DOCS}).",
        ),
        (
            lambda body: _refused(
                "text.verbosity", "Unknown parameter: 'text.verbosity'.", "unknown_parameter"
            ),
            (
                "the endpoint refused text.verbosity: Unknown parameter: 'text.verbosity'. Every "
                "custom_openai request sends it, and no setting leaves it out: a gateway in front "
                f"of the endpoint that drops it can ({DOCS})."
            ),
        ),
        (
            lambda body: _refused(
                "include",
                "Unsupported value for 'include': 'reasoning.encrypted_content'.",
                "unsupported_value",
            ),
            (
                "the endpoint refused include: Unsupported value for 'include': "
                "'reasoning.encrypted_content'. Effort none leaves the reasoning fields out, and "
                "the model's reasoning with them."
            ),
        ),
        (
            lambda body: _refused("tools", NO_SEARCH, "unsupported_tool"),
            (
                f"the endpoint refused tools: {NO_SEARCH} If it's the hosted web search, "
                "CUSTOM_OPENAI__WEB_SEARCH=false leaves it out."
            ),
        ),
        (
            # OpenAI's own answer to a model it doesn't serve: not a missing Responses API.
            lambda body: _refused(
                "model", "The requested model 'qwen3:32b' does not exist.", "model_not_found", 404
            ),
            (
                "the endpoint refused model: The requested model 'qwen3:32b' does not exist. Set a "
                "model it serves: CUSTOM_OPENAI__MODEL, or MODELS__<ROLE>__MODEL for one role."
            ),
        ),
    ],
    ids=[
        "no-responses-api",
        "one-json-body",
        "output-only-in-completed",
        "verbosity",
        "include",
        "hosted-search",
        "model",
    ],
)
async def test_an_answer_a_run_cant_use_is_named_in_plain_words_at_once(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    server: FakeResponsesServer,
    answer: Callable[[dict[str, Any]], httpx.Response],
    reason: str,
) -> None:
    _one_model(monkeypatch, CUSTOM_OPENAI__WEB_SEARCH="true")
    server.models = {"qwen3:32b": None}
    server.answer = _responses(answer)
    shown = await _check(capsys)
    assert f"✕ qwen3:32b at low ({EVERY_ROLE}) model list: listed {reason} context window" in shown
    assert shown.endswith("✕ 1 of 1 model and effort pairs failed")
    # No retry: each is final at its first answer.
    assert server.paths.count("/v1/responses") == 1


async def test_items_streamed_only_in_their_done_events_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    """Each item in its output_item.done event alone, listed again in response.completed:
    a run reads that stream, so the check does too."""
    _one_model(monkeypatch)
    server.models = {"qwen3:32b": None}
    server.done_only = True
    shown = await _check(capsys)
    assert "round trip: called the tool, then submitted the report" in shown
    assert shown.endswith("✓ Every model and effort pair works (1 checked)")


async def test_a_missing_model_list_is_a_warning_and_the_round_trip_goes_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    _one_model(monkeypatch)
    server.answer = lambda request: (
        httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path.endswith("/models")
        else None
    )
    shown = await _check(capsys)
    assert (
        f"! {LOCAL}/models: HTTP 404: no model list to check the names against. Runs don't "
        f"read it, so the check goes on. ✓ qwen3:32b at low ({EVERY_ROLE}) round trip: called"
    ) in shown
    assert shown.endswith("✓ Every model and effort pair works (1 checked)")


def _refuses_medium(body: dict[str, Any]) -> httpx.Response | None:
    if body.get("reasoning", {}).get("effort") != "medium":
        return None
    return _refused(
        "reasoning.effort",
        "Invalid value: 'medium'. Supported values are: 'low', 'high', and 'max'.",
        "invalid_value",
    )


_FALSE_GREEN = (
    "✓ qwen3:32b at max (advisor, agent, dreamer, light, ops, optimizer, screen, summarize, "
    "webprobe) model list: listed round trip: called the tool, then submitted the report "
    "usage: reported, without cached-token counts context window: 32,768 tokens price: none "
    "known, so its runs show no cost ✕ qwen3:32b at medium (watcher) model list: listed the "
    "endpoint refused "
    "reasoning.effort: Invalid value: 'medium'. Supported values are: 'low', 'high', and "
    "'max'. Set an effort it takes: CUSTOM_OPENAI__EFFORT, or MODELS__<ROLE>__EFFORT for one "
    "role. context window: 32,768 tokens price: none known, so its runs show no cost ✕ 1 of 2 "
    "model and effort pairs failed"
)


@pytest.mark.usefixtures("cli_stubs")
def test_setup_and_the_command_run_the_one_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server: FakeResponsesServer
) -> None:
    """The agent at an effort the endpoint takes, the watcher at one it refuses. The model
    list names no efforts, so it can't tell: the round trip at the watcher's own effort
    does."""
    _one_model(monkeypatch, "max", MODELS__WATCHER__EFFORT="medium")
    server.models = {"qwen3:32b": None}
    server.answer = _responses(_refuses_medium)
    command = CliRunner().invoke(app, ["openai-auth", "check"])
    env_file = tmp_path / ".env"
    env_file.touch()
    with CliRunner().isolation(input="4\n6\n") as (_out, err, _both):
        cli_openai.setup_menu(str(env_file))
        setup = " ".join(err.getvalue().decode().split())
    report = " ".join(command.stderr.split())
    assert command.exit_code == 1
    assert report == f"Checking custom_openai at {LOCAL} (API key) {_FALSE_GREEN}"
    assert report in setup


async def test_moved_roles_are_left_out_and_each_pair_is_tried(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    """MODELS__* overrides are what's checked; a role moved to another harness, ops left
    on its own and a screen following the dreamer off custom_openai aren't. A model or
    effort the model list doesn't offer fails its pair."""
    server.models = {"gpt-test": ["low", "max"], "gpt-6.2-sol": None, "gpt-6-luna": None}
    monkeypatch.setattr(
        "printer.harnesses.custom.openai_auth.load_openai_auth",
        lambda _settings: FakeOpenAIAuth(base_url=OPENAI_API_BASE_URL),
    )
    models = RoleDefaults(
        # The agent runs on its strategy's harness whatever the global override says.
        agent=RoleConfig(
            harness=AgentHarnessType.CLAUDE_AGENT_SDK, model="gpt-test", effort="ultra"
        ),
        watcher=RoleConfig(model="gpt-test", effort="medium"),
        light=RoleConfig(harness=AgentHarnessType.CLAUDE_AGENT_SDK),
        dreamer=RoleConfig(harness=AgentHarnessType.CLAUDE_AGENT_SDK),
    )
    shown = await _check(capsys, Settings(models=models))
    assert "✓ gpt-test at ultra (agent) model list: listed round trip" in shown
    assert "✕ gpt-test at medium (watcher) model list: doesn't offer effort medium" in shown
    assert "✕ gpt-6-sol at low (summarize) model list: isn't listed" in shown
    for absent in ("claude", "light", "dreamer", "screen", "ops"):
        assert absent not in shown
    # OpenAI's own endpoint: no word about its own default models.
    assert "Still on OpenAI's default models" not in shown
    assert shown.endswith("✕ 2 of 5 model and effort pairs failed")
    tried = {(b["model"], b["reasoning"]["effort"]) for b in server.bodies}
    assert tried == {
        ("gpt-test", "max"),
        ("gpt-test", "medium"),
        ("gpt-6.2-sol", "medium"),
        ("gpt-6-sol", "low"),
        ("gpt-6-luna", "low"),
    }


async def test_a_local_model_passes_and_the_roles_left_on_openai_are_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    """A server that refuses reasoning and hosted tools, as Ollama and llama.cpp do,
    passes at effort none with web search left at its default."""
    _local_endpoint(
        monkeypatch,
        CUSTOM_OPENAI__CONTEXT_WINDOW="32768",
        MODELS__WATCHER__MODEL="qwen3:8b",
        MODELS__WATCHER__EFFORT="none",
    )
    server.models = {"qwen3:32b": None, "qwen3:8b": None}
    server.refuses_reasoning = server.function_tools_only = True
    shown = await _check(capsys)
    assert "✓ qwen3:32b at none (agent) model list: listed round trip: called" in shown
    assert "✓ qwen3:8b at none (watcher) model list: listed round trip: called" in shown
    # The ops monitor too: with no Claude sign-in it runs on custom_openai.
    stale = "advisor, dreamer, light, ops, optimizer, screen, summarize, webprobe"
    assert f"Still on OpenAI's default models, which {LOCAL} doesn't list: {stale}." in shown
    assert "Set CUSTOM_OPENAI__MODEL and CUSTOM_OPENAI__EFFORT for every custom_openai" in shown
    assert shown.endswith("✕ 4 of 6 model and effort pairs failed")
    assert {t["type"] for b in server.bodies for t in b["tools"]} == {"function"}


async def test_every_role_on_the_one_custom_openai_model_is_one_pair(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    """With Claude signed in, the ops monitor runs there and isn't in the pair."""
    _one_model(monkeypatch, "none")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test")
    server.models = {"qwen3:32b": None}
    server.refuses_reasoning = True
    shown = await _check(capsys)
    roles = EVERY_ROLE.replace("ops, ", "")
    assert f"✓ qwen3:32b at none ({roles}) model list: listed" in shown
    assert "Still on OpenAI's default models" not in shown
    assert shown.endswith("✓ Every model and effort pair works (1 checked)")


async def test_a_model_with_no_known_window_names_the_setting_and_sends_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], server: FakeResponsesServer
) -> None:
    """What a start refuses: no request for that pair."""
    _local_endpoint(monkeypatch)
    shown = await _check(capsys)
    assert (
        f"✕ qwen3:32b at none (agent) No context window is known for qwen3:32b at {LOCAL}: "
        "set CUSTOM_OPENAI__CONTEXT_WINDOW"
    ) in shown
    assert "qwen3:32b" not in {b["model"] for b in server.bodies}
