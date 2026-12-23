"""The custom harness's OpenAI provider: request shape, stream translation, the error
classifier, retries and lease reporting. Offline: every response is a MockTransport's."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog
from pydantic import SecretStr

from printer.harnesses.custom import openai_provider
from printer.harnesses.custom._http import MAX_ATTEMPTS, MAX_AUTH_RETRIES, MAX_BACKOFF_SECONDS
from printer.harnesses.custom.harness import CustomHarness
from printer.harnesses.custom.mcp_client import ToolDescriptor, ToolResult
from printer.harnesses.custom.openai_auth import (
    ApiKeyAuth,
    ChatGPTPlanAuth,
    LoginNeededError,
    OpenAIAuth,
    PlanPausedError,
    TokenUnavailableError,
)
from printer.harnesses.custom.openai_provider import (
    OpenAIResponsesProvider,
    ProbeProvider,
    catalog_gap,
    classify,
)
from printer.harnesses.custom.openai_record import AuthFiles, save_record
from printer.harnesses.custom.types import (
    ImageChunk,
    Message,
    MessageStopEvent,
    ProviderErrorEvent,
    ProviderEvent,
    ServerToolBlock,
    ServerToolCallEvent,
    StopReason,
    StreamResetEvent,
    TextBlock,
    TextChunk,
    TextDeltaEvent,
    TextStopEvent,
    ThinkingBlock,
    ToolResultBlock,
    ToolSchema,
    ToolUseBlock,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from printer.mcp.run_context import McpConfig
from printer.support.types import AgentHarnessType
from tests.agent_fakes import (
    SIGNED_IN_AT,
    FakeOpenAIAuth,
    FakeResponsesServer,
    RecordingSink,
    body_of,
    completed,
    item_added,
    item_done,
    make_sign_in_record,
    sse,
    text,
)
from tests.helpers import UNCONFINED, make_settings

# ── Helpers ─────────────────────────────────────────────────────────────────


OK = sse(text("recovered"), completed())
OVERLOADED = sse({"type": "error", "error": {"type": "server_error", "message": "overloaded"}})

type Reply = str | httpx.Response | Exception


def provider_with(
    *replies: Reply,
    auth: OpenAIAuth | None = None,
    model: str = "gpt-6-sol",
    effort: str = "low",
    native_web_search: bool = True,
) -> tuple[OpenAIResponsesProvider, list[httpx.Request]]:
    """A provider over a MockTransport answering each request with the next reply
    (the last one repeats): an SSE body, a whole Response, or an exception."""
    p = OpenAIResponsesProvider(
        model, effort, auth=auth or FakeOpenAIAuth(), native_web_search=native_web_search
    )
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = replies[min(len(requests) - 1, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(
            200, content=reply.encode(), headers={"content-type": "text/event-stream"}
        )

    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return p, requests


OPENAI = "https://api.openai.com/v1"
LOCAL = "http://127.0.0.1:11434/v1"


def _local() -> FakeOpenAIAuth:
    """A local server's endpoint: no hosted search, a configured window."""
    return FakeOpenAIAuth(base_url=LOCAL, web_search=False, context_window=32_768)


USER = [Message(role="user", content=[TextBlock(text="hi")])]


async def drain(
    p: OpenAIResponsesProvider, *, tools: list[ToolSchema] | None = None, **prepare: Any
) -> list[ProviderEvent]:
    template = p.prepare(system="sys", tools=tools or [], **prepare)
    events = [ev async for ev in p.stream(template=template, messages=USER)]
    await p.aclose()
    return events


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No real sleeps; the waits the provider asked for."""
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(openai_provider.asyncio, "sleep", sleep)
    monkeypatch.setattr(openai_provider, "backoff", lambda *a, **k: 0.0)
    return sleeps


_CLOSED_EMPTY: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}


def _closed(properties: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
        **extra,
    }


QUOTE = ToolSchema(
    name="get_quote", description="Quote.", input_schema=_closed({"symbol": {"type": "string"}})
)

# ── Request shape ───────────────────────────────────────────────────────────


async def test_a_turn_sends_the_documented_request() -> None:
    p, requests = provider_with(OK)
    await drain(p, tools=[QUOTE])
    [request] = requests
    assert str(request.url) == "https://api.openai.test/v1/responses"
    transport = {"host", "content-length", "accept-encoding", "connection"}
    headers = {k: v for k, v in request.headers.items() if k not in transport}
    body = body_of(request)
    assert headers == {
        "authorization": "Bearer tok-1",
        "content-type": "application/json",
        "accept": "text/event-stream",
        "user-agent": "printer/test",
        "session-id": body["prompt_cache_key"],
    }
    assert "instructions" not in body
    assert body["input"][0] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "sys"}],
    }
    assert body["input"][1]["role"] == "user"
    assert (body["store"], body["stream"], body["tool_choice"], body["parallel_tool_calls"]) == (
        False,
        True,
        "auto",
        True,
    )
    assert [t["type"] for t in body["tools"]] == ["function", "web_search"]
    assert body["tools"][1] == {"type": "web_search", "external_web_access": True}


async def test_a_toolless_request_sends_no_tool_fields() -> None:
    p, requests = provider_with(OK)
    await drain(p, native_tools=False)
    body = body_of(requests[0])
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & body.keys()


@pytest.mark.parametrize(
    ("auth_search", "native", "offered"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
async def test_web_search_needs_the_toggle_and_the_research_tools(
    auth_search: bool, native: bool, offered: bool
) -> None:
    p, requests = provider_with(
        OK, auth=FakeOpenAIAuth(web_search=auth_search), native_web_search=native
    )
    await drain(p, tools=[QUOTE])
    assert ("web_search" in [t["type"] for t in body_of(requests[0])["tools"]]) is offered


@pytest.mark.parametrize("base_url", [OPENAI, LOCAL])
@pytest.mark.parametrize("setting", [None, "true", "false"])
@pytest.mark.parametrize("disabled", [[], ["research"]])
def test_a_run_offers_web_search_exactly_when_its_prompt_says_so(
    monkeypatch: pytest.MonkeyPatch, base_url: str, setting: str | None, disabled: list[str]
) -> None:
    """The provider's tools and the system prompt's claim (``web_search_for``) agree."""
    from printer.harnesses.custom.openai_auth import load_openai_auth

    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "placeholder")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", base_url)
    if setting is not None:
        monkeypatch.setenv("CUSTOM_OPENAI__WEB_SEARCH", setting)
    settings = make_settings(disabled_tools=disabled)
    p = OpenAIResponsesProvider(
        "gpt-6.2-sol",
        "low",
        auth=load_openai_auth(settings),
        native_web_search=settings.native_web_search,
    )
    offered = "web_search" in [t["type"] for t in p.prepare(system="s", tools=[QUOTE]).tools]
    assert offered is settings.web_search_for(AgentHarnessType.CUSTOM_OPENAI)


async def test_a_conversation_keeps_one_cache_key_across_turns() -> None:
    p, requests = provider_with(OK)
    template = p.prepare(system="sys", tools=[])
    other = p.prepare(system="sys", tools=[])
    for t in (template, template, other):
        [_ async for _ in p.stream(template=t, messages=USER)]
    keys = [(r.headers["session-id"], body_of(r)["prompt_cache_key"]) for r in requests]
    assert keys[0] == keys[1] and keys[0][0] == keys[0][1]
    assert keys[2] != keys[0]
    continued = p.prepare(system="sys", tools=[], cache_key="conv-1")
    assert continued.cache_key == "conv-1"
    await p.aclose()


async def test_bodies_to_api_openai_com_go_zstd_compressed() -> None:
    p, requests = provider_with(OK, auth=FakeOpenAIAuth(base_url="https://api.openai.com/v1"))
    await drain(p, tools=[QUOTE])
    [request] = requests
    assert request.headers["content-encoding"] == "zstd"
    assert body_of(request)["model"] == "gpt-6-sol"

    plain, plain_requests = provider_with(OK)
    await drain(plain)
    assert "content-encoding" not in plain_requests[0].headers
    assert json.loads(plain_requests[0].content)["model"] == "gpt-6-sol"


def test_strict_only_for_already_compatible_schemas_and_never_null() -> None:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    loose = {"type": "object", "properties": {"a": {"type": "string"}}}
    converted = p.convert_tools(
        [QUOTE, ToolSchema(name="my tool!", description="", input_schema=loose)]
    )
    assert [c["strict"] for c in converted] == [True, False]
    assert converted[1]["name"] == "my_tool_"
    assert converted[1]["parameters"] is loose  # never rewritten to fit


@pytest.mark.parametrize(
    ("schema", "strict"),
    [
        (_CLOSED_EMPTY, True),
        (_closed({"symbol": {"type": "string", "description": "Ticker."}}), True),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                "required": ["a"],
                "additionalProperties": False,
            },
            False,
        ),
        (_closed({"inner": {"type": "object", "properties": {"c": {"type": "string"}}}}), False),
        (_closed({"limit": {"type": "integer", "default": 5}}), False),
        (_closed({"content": {"type": "string", "maxLength": 500}}), False),
        (_closed({"amount": {"type": "string", "pattern": "^[0-9]+$"}}), False),
        (_closed({"side": {"type": "string", "enum": ["buy", "sell"]}}), False),
        (_closed({"x": {"allOf": [{"type": "string"}]}}), False),
        ({"anyOf": [_CLOSED_EMPTY, _closed({"a": {"type": "string"}})]}, False),
    ],
    ids=[
        "zero-arg-closed",
        "all-required-closed",
        "optional-param",
        "open-nested-object",
        "default",
        "maxLength",
        "pattern",
        "enum",
        "allOf",
        "root-anyOf",
    ],
)
def test_strict_mode_by_schema(schema: dict[str, Any], strict: bool) -> None:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    [converted] = p.convert_tools([ToolSchema(name="t", description="", input_schema=schema)])
    assert converted["strict"] is strict


async def test_strict_covers_every_zero_arg_tool() -> None:
    """Every zero-arg tool in the full registry — the confabulation class — goes strict."""
    from fastmcp import FastMCP

    from printer.mcp.run_context import RunContextRegistry
    from printer.mcp.server import register_all_tools

    settings = make_settings(fmp_api_key="k", semantic_scholar_api_key="k")
    server = FastMCP(name="strict")
    register_all_tools(server, settings, RunContextRegistry())
    tools = [
        ToolSchema(name=t.name, description=t.description or "", input_schema=t.parameters)
        for t in await server.list_tools()
    ]
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    strict = {c["name"]: c["strict"] for c in p.convert_tools(tools)}
    zero_arg = [t.name for t in tools if not t.input_schema.get("properties")]
    assert {"get_trading_clock", "get_notes", "get_portfolio"} <= set(zero_arg)
    assert all(strict[name] is True for name in zero_arg)


def test_the_cycle_report_submit_schema_stays_non_strict() -> None:
    """The cycle report's decoding mode is pinned: a change to it is deliberate."""
    from printer.harnesses.models import CycleReport
    from printer.mcp.middleware.submit_schema import wrap_output

    schema = wrap_output(CycleReport.model_json_schema())
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    [converted] = p.convert_tools(
        [ToolSchema(name="submit_output", description="", input_schema=schema)]
    )
    assert converted["strict"] is False


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("max", "max"),
        ("ultra", "max"),
        ("xhigh", "xhigh"),
        ("high", "high"),
        ("minimal", "minimal"),
    ],
)
def test_the_configured_effort_goes_out_ultra_as_max(effort: str, expected: str) -> None:
    p = OpenAIResponsesProvider("gpt-6.1-terra", effort, auth=FakeOpenAIAuth())
    assert p.prepare(system="s", tools=[]).effort == expected


async def _turn_and_summary(p: OpenAIResponsesProvider) -> None:
    template = p.prepare(system="sys", tools=[QUOTE])
    [_ async for _ in p.stream(template=template, messages=USER)]
    await p.summarize(system="s", user_text="t")
    await p.aclose()


async def test_effort_none_elsewhere_sends_no_reasoning_on_any_request() -> None:
    p, requests = provider_with(OK, model="qwen3:32b", effort="none", auth=_local())
    await _turn_and_summary(p)
    assert len(requests) == 2
    for request in requests:
        body = body_of(request)
        assert not {"reasoning", "include"} & body.keys()
        assert body["model"] == "qwen3:32b"


async def test_effort_none_on_openai_is_openais_own_effort() -> None:
    p, requests = provider_with(OK, effort="none", auth=FakeOpenAIAuth(base_url=OPENAI))
    await _turn_and_summary(p)
    turn, summary = (body_of(r) for r in requests)
    assert turn["reasoning"] == {"effort": "none", "summary": "auto"}
    assert turn["include"] == ["reasoning.encrypted_content"]
    assert summary["reasoning"]["effort"] == "low"


async def test_other_efforts_keep_the_reasoning_fields() -> None:
    p, requests = provider_with(OK, effort="medium")
    await _turn_and_summary(p)
    turn, summary = (body_of(r) for r in requests)
    assert turn["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert turn["include"] == ["reasoning.encrypted_content"]
    assert summary["reasoning"] == {"effort": "low", "summary": "auto"}
    assert "include" not in summary


def test_an_unknown_effort_is_refused() -> None:
    with pytest.raises(ValueError, match="Invalid effort"):
        OpenAIResponsesProvider("gpt-5.6-sol", "impossible", auth=FakeOpenAIAuth())


def test_any_model_name_passes_unpriced() -> None:
    p = OpenAIResponsesProvider("my-local-model", "high", auth=FakeOpenAIAuth(base_url=OPENAI))
    assert p.model == "my-local-model"
    assert p.cost_estimate(Usage(input_tokens=10, output_tokens=10)) is None


@pytest.mark.parametrize(
    ("model", "base_url", "setting", "window"),
    [
        # Unset: the table, else the 200k guess on OpenAI's endpoint, as always.
        ("gpt-6.2-sol", OPENAI, None, 872_000),
        ("my-local-model", OPENAI, None, 200_000),
        ("gpt-6.2-sol", LOCAL, None, 872_000),
        # Set: the setting, whether or not the table knows the model.
        ("my-local-model", OPENAI, 64_000, 64_000),
        ("qwen3-opus-distill:14b", LOCAL, 32_768, 32_768),
    ],
)
def test_the_context_window_is_the_setting_else_the_tables(
    model: str, base_url: str, setting: int | None, window: int
) -> None:
    auth = FakeOpenAIAuth(base_url=base_url, context_window=setting)
    assert OpenAIResponsesProvider(model, "high", auth=auth).context_window == window


def test_an_unknown_model_elsewhere_needs_the_context_window_setting() -> None:
    with pytest.raises(ValueError, match=r"qwen3:32b at http.*CUSTOM_OPENAI__CONTEXT_WINDOW"):
        OpenAIResponsesProvider("qwen3:32b", "high", auth=FakeOpenAIAuth(base_url=LOCAL))


def test_the_context_window_setting_reaches_a_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    from printer.harnesses.base import create_harness
    from printer.harnesses.custom.openai_auth import load_openai_auth

    monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
    monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "placeholder")
    monkeypatch.setenv("CUSTOM_OPENAI__BASE_URL", LOCAL)
    monkeypatch.setenv("CUSTOM_OPENAI__CONTEXT_WINDOW", "32768")
    harness = create_harness(
        AgentHarnessType.CUSTOM_OPENAI,
        "qwen3:32b",
        "high",
        native_web_search=True,
        claude_api_key=None,
        openai_auth=load_openai_auth(make_settings()),
    )
    assert isinstance(harness, CustomHarness)
    assert harness._provider.context_window == 32_768


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # 1M input fully cached → no uncached-input charge: output + cache_read.
        ("gpt-6.3-astra", Decimal("40.40")),
        ("gpt-6.2-sol", Decimal("10.10")),
        ("gpt-6-astra", Decimal("51.00")),
        ("gpt-6-sol", Decimal("10.20")),
        ("gpt-6-luna", Decimal("0.51")),
        ("gpt-5.6-sol", Decimal("30.50")),
        ("gpt-5.6-terra", Decimal("12.20")),
        ("gpt-5.6-luna", Decimal("1.22")),
    ],
)
def test_cost_estimate(model: str, expected: Decimal) -> None:
    p = OpenAIResponsesProvider(model, "low", auth=FakeOpenAIAuth())
    usage = Usage(
        input_tokens=1_000_000, output_tokens=1_000_000, cache_read_input_tokens=1_000_000
    )
    assert p.cost_estimate(usage) == expected
    assert p.cost_estimate(Usage()) == 0


def test_an_empty_system_prompt_falls_back_to_a_neutral_one() -> None:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    assert p.prepare(system="", tools=[]).system == "You are a helpful assistant."
    assert p.prepare(system="Be terse.", tools=[]).system == "Be terse."


def test_replay_shapes_every_block_kind() -> None:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    search = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    wire = p._messages_to_wire(
        [
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(thinking="planning", encrypted_content="blob"),
                    ThinkingBlock(thinking="no blob: dropped"),
                    ServerToolBlock(raw=search),
                    TextBlock(text="Checking.", phase="commentary"),
                    TextBlock(text="Done."),
                    ToolUseBlock(id="c1", name="get_quote", input={"symbol": "SPY"}),
                ],
            ),
            Message(
                role="user",
                content=[
                    ToolResultBlock(
                        tool_use_id="c1",
                        content=[TextChunk(text="here"), ImageChunk("image/png", "ZmFrZQ==")],
                    )
                ],
            ),
        ]
    )
    assert wire == [
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "planning"}],
            "encrypted_content": "blob",
        },
        search,
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking."}],
            "phase": "commentary",
        },
        # No phase captured: none sent.
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Done."}],
        },
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "get_quote",
            "arguments": '{"symbol": "SPY"}',
        },
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "here"},
                {"type": "input_image", "image_url": "data:image/png;base64,ZmFrZQ=="},
            ],
        },
    ]


# ── Stream translation ──────────────────────────────────────────────────────


async def test_items_finish_on_output_item_done_when_the_response_lists_none() -> None:
    """``response.completed``'s output is often empty: tool calls and text come
    from ``output_item.done``, even without the deltas."""
    call = {"type": "function_call", "call_id": "c1", "name": "get_quote", "arguments": '{"s":1}'}
    message = {
        "type": "message",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "Done."}],
    }
    usage = {
        "input_tokens": 100,
        "output_tokens": 5,
        "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 30},
    }
    p, _ = provider_with(
        sse(item_done(call, 0), item_done(message, 1), completed(output=[], usage=usage))
    )
    events = await drain(p)
    assert [type(e) for e in events] == [
        ToolUseStartEvent,
        ToolUseDeltaEvent,
        ToolUseStopEvent,
        openai_provider.TextStartEvent,
        TextDeltaEvent,
        TextStopEvent,
        UsageEvent,
        MessageStopEvent,
    ]
    assert events[1] == ToolUseDeltaEvent(tool_id="c1", json_fragment='{"s":1}')
    assert events[5] == TextStopEvent(phase="final_answer")
    assert events[6] == UsageEvent(
        Usage(
            input_tokens=100,
            output_tokens=5,
            cache_read_input_tokens=60,
            cache_creation_input_tokens=30,
        )
    )
    assert events[7] == MessageStopEvent(stop_reason=StopReason.TOOL_USE)


async def test_streamed_arguments_and_text_are_not_repeated() -> None:
    call = {"type": "function_call", "call_id": "c1", "name": "get_quote", "arguments": "{}"}
    p, _ = provider_with(
        sse(
            item_added(call, 0),
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": "{}"},
            item_done(call, 0),
            item_added({"type": "message"}, 1),
            text("Hi", 1),
            item_done({"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}, 1),
            completed(),
        )
    )
    events = await drain(p)
    assert [e for e in events if isinstance(e, ToolUseDeltaEvent | TextDeltaEvent)] == [
        ToolUseDeltaEvent(tool_id="c1", json_fragment="{}"),
        TextDeltaEvent(delta="Hi"),
    ]


async def test_a_web_search_call_round_trips_verbatim() -> None:
    search = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "spx close"},
    }
    p, _ = provider_with(
        sse(item_added({"type": "web_search_call"}), item_done(search), completed())
    )
    [call] = [e for e in await drain(p) if isinstance(e, ServerToolCallEvent)]
    assert call.raw_blocks == [search]
    assert (call.tool_id, call.input_summary, call.result_summary) == (
        "ws_1",
        "query: spx close",
        "executed by OpenAI (status=completed)",
    )


async def test_a_refusal_accumulates_its_deltas() -> None:
    p, _ = provider_with(
        sse(
            {"type": "response.created"},
            {"type": "response.refusal.delta", "delta": "I cannot "},
            {"type": "response.refusal.delta", "delta": "help."},
            {"type": "response.refusal.done", "refusal": "I cannot help."},
        )
    )
    events = await drain(p)
    assert "".join(e.delta for e in events if isinstance(e, TextDeltaEvent)) == "I cannot help."
    assert events[-1] == MessageStopEvent(stop_reason=StopReason.REFUSAL)


def _incomplete(reason: str | None) -> str:
    response = {
        "status": "incomplete",
        "incomplete_details": {"reason": reason},
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }
    return sse(text("partial"), {"type": "response.incomplete", "response": response})


@pytest.mark.parametrize("reason", ["interrupted", None])
async def test_an_incomplete_response_otherwise_retries(
    no_backoff: list[float], reason: str | None
) -> None:
    p, requests = provider_with(_incomplete(reason))
    events = await drain(p)
    assert len(requests) == MAX_ATTEMPTS
    assert events[-1] == ProviderErrorEvent(
        kind="transient", message=f"response incomplete ({reason or 'unknown'})"
    )


@pytest.mark.parametrize(
    ("reason", "stop_reason"),
    [("max_output_tokens", StopReason.MAX_TOKENS), ("content_filter", StopReason.REFUSAL)],
)
async def test_an_incomplete_response_for_truncation_or_filtering_ends_the_turn(
    reason: str, stop_reason: StopReason
) -> None:
    p, requests = provider_with(_incomplete(reason))
    events = await drain(p)
    assert len(requests) == 1
    usage = next(e.usage for e in events if isinstance(e, UsageEvent))
    assert (usage.input_tokens, usage.output_tokens) == (7, 3)
    assert events[-1] == MessageStopEvent(stop_reason=stop_reason)


@pytest.mark.parametrize(
    ("reasons", "warns"),
    [({"prefix_mismatch": 2, "turn_boundary": 1}, True), ({"turn_boundary": 1}, False)],
)
async def test_removed_reasoning_warns_unless_at_a_turn_boundary(
    reasons: dict[str, int], warns: bool
) -> None:
    transformations = [
        {"type": "reasoning", "action": "removed", "reason": r}
        for r, n in reasons.items()
        for _ in range(n)
    ]
    p, _ = provider_with(sse(completed(input_transformations=transformations)))
    with structlog.testing.capture_logs() as logs:
        await drain(p)
    rows = [log for log in logs if log["event"] == "openai_reasoning_removed"]
    assert bool(rows) is warns


# ── Classifier ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("source", "status", "code", "type_", "verdict"),
    [
        # Codes decide whatever the status.
        ("http", 500, "subscription_sharing_usage_limit_exceeded", None, ("rate_limit", "cap")),
        ("failed", None, "subscription_sharing_usage_limit_exceeded", None, ("rate_limit", "cap")),
        ("http", 403, "usage_not_included", None, ("rate_limit", "final")),
        # Usage names decide from the type too.
        ("http", 503, None, "usage_limit_reached", ("rate_limit", "cap")),
        ("failed", None, None, "usage_not_included", ("rate_limit", "final")),
        ("http", 503, "subscription_sharing_usage_unavailable", None, ("transient", "retry")),
        ("error", None, "subscription_sharing_user_unavailable", None, ("transient", "retry")),
        ("http", 401, "subscription_sharing_invalid_user", None, ("auth", "renew")),
        ("error", None, "token_expired", None, ("auth", "renew")),
        ("error", None, None, "authentication_error", ("auth", "renew")),
        ("http", 403, "subscription_sharing_user_not_eligible", None, ("auth", "final")),
        ("http", 400, "chatpass_v2_scope_not_authorized", None, ("auth", "final")),
        ("http", 429, None, "insufficient_quota", ("auth", "final")),
        ("http", 429, "credit_balance_exhausted", None, ("auth", "final")),
        ("http", 429, "organization_spend_limit_exceeded", None, ("auth", "final")),
        ("http", 429, "project_spend_limit_exceeded", None, ("auth", "final")),
        ("http", 429, "api_key_spend_limit_exceeded", None, ("auth", "final")),
        ("http", 429, "organization_usage_limit_exceeded", None, ("auth", "final")),
        ("error", None, "rate_limit_exceeded", None, ("rate_limit", "retry")),
        ("http", 429, "slow_down", None, ("rate_limit", "retry")),
        ("failed", None, None, "rate_limit_error", ("rate_limit", "retry")),
        ("failed", None, "server_is_overloaded", None, ("transient", "retry")),
        ("failed", None, "reasoning_deadline_exceeded", None, ("transient", "retry")),
        ("error", None, "max_messages", None, ("transient", "retry")),
        (
            "http",
            400,
            "subscription_sharing_unsupported_capability",
            None,
            ("client_error", "final"),
        ),
        ("http", 404, "model_not_found", None, ("client_error", "final")),
        ("http", 403, "misalignment_policy_violation", None, ("client_error", "final")),
        # Unrecognised codes keep each source's default.
        ("failed", None, "internal_error", None, ("other", "final")),
        ("error", None, "mystery", None, ("transient", "retry")),
        ("http", 429, None, None, ("rate_limit", "retry")),
        ("http", 502, None, None, ("transient", "retry")),
        ("http", 408, None, None, ("transient", "retry")),
        ("http", 401, None, None, ("auth", "renew")),
        ("http", 403, None, None, ("auth", "final")),
        ("http", 404, None, None, ("client_error", "final")),
        ("http", 413, None, None, ("client_error", "final")),
    ],
)
def test_classify(
    source: Any, status: int | None, code: str | None, type_: str | None, verdict: tuple[str, str]
) -> None:
    got = classify(source, status, code, type_)
    assert (got.kind, got.handling) == verdict


def _error_event(err: dict[str, Any], *, flat: bool) -> str:
    return sse({"type": "error", **err} if flat else {"type": "error", "error": err})


CAP = "subscription_sharing_usage_limit_exceeded"
CAP_429 = httpx.Response(429, json={"error": {"code": CAP, "message": "cap"}})
CAP_MID_STREAM = sse(text("partial"), {"type": "error", "code": CAP, "message": "cap"})


@pytest.mark.parametrize(
    "body",
    [
        sse({"type": "response.failed", "response": {"error": {"code": CAP, "message": "cap"}}}),
        _error_event({"code": CAP, "message": "cap"}, flat=True),
        _error_event({"code": CAP, "message": "cap"}, flat=False),
        sse(text("partial"), {"type": "error", "code": CAP, "message": "cap"}),
    ],
    ids=["response.failed", "error-flat", "error-nested", "mid-stream"],
)
async def test_a_plan_cap_reports_cap_with_one_request(body: str) -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(body, auth=auth)
    events = await drain(p)
    assert len(requests) == 1
    assert isinstance(events[-1], ProviderErrorEvent)
    assert (events[-1].kind, events[-1].retry_after_s) == ("rate_limit", None)
    assert "capped" in auth.log
    # Reported before the error event reached the consumer.
    assert auth.log.index("capped") < auth.log.index("release")


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(503, json={"error": {"code": "usage_limit_reached"}}),
        sse({"type": "response.failed", "response": {"error": {"code": "usage_limit_reached"}}}),
        _error_event({"code": "usage_limit_reached", "message": "cap"}, flat=True),
        httpx.Response(503, json={"error": {"type": "usage_limit_reached"}}),
        sse({"type": "response.failed", "response": {"error": {"type": "usage_limit_reached"}}}),
        _error_event({"type": "usage_limit_reached", "message": "cap"}, flat=False),
    ],
    ids=["http-503", "response.failed", "error", "type-http-503", "type-failed", "type-error"],
)
async def test_usage_limit_reached_is_a_plan_cap_on_every_channel(reply: Reply) -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(reply, auth=auth)
    events = await drain(p)
    assert len(requests) == 1
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == "rate_limit"
    assert "capped" in auth.log


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(403, json={"error": {"code": "usage_not_included"}}),
        sse({"type": "response.failed", "response": {"error": {"code": "usage_not_included"}}}),
        _error_event({"code": "usage_not_included", "message": "not included"}, flat=True),
        httpx.Response(503, json={"error": {"type": "usage_not_included"}}),
        sse({"type": "response.failed", "response": {"error": {"type": "usage_not_included"}}}),
        _error_event({"type": "usage_not_included", "message": "not included"}, flat=False),
    ],
    ids=["http-403", "response.failed", "error", "type-http-503", "type-failed", "type-error"],
)
async def test_usage_not_included_rate_limits_the_run_not_the_plan(reply: Reply) -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(reply, auth=auth)
    events = await drain(p)
    assert len(requests) == 1
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == "rate_limit"
    assert "capped" not in auth.log


async def test_usage_not_included_keeps_the_servers_retry_after() -> None:
    body = {"error": {"code": "usage_not_included"}}
    p, _ = provider_with(httpx.Response(429, json=body, headers={"retry-after": "120"}))
    [err] = await drain(p)
    assert isinstance(err, ProviderErrorEvent) and err.retry_after_s == 120.0


async def test_usage_unavailable_mid_stream_resets_and_retries(no_backoff: list[float]) -> None:
    unavailable = sse(
        text("part"), {"type": "error", "code": "subscription_sharing_usage_unavailable"}
    )
    p, requests = provider_with(unavailable, OK)
    events = await drain(p)
    assert len(requests) == 2
    reset = next(i for i, e in enumerate(events) if isinstance(e, StreamResetEvent))
    assert TextDeltaEvent(delta="recovered") in events[reset:]
    assert isinstance(events[-1], MessageStopEvent)


async def test_an_in_stream_expired_token_is_renewed_then_retried(
    no_backoff: list[float],
) -> None:
    auth = FakeOpenAIAuth()
    expired = sse({"type": "error", "error": {"code": "token_expired", "message": "expired"}})
    p, requests = provider_with(expired, OK, auth=auth)
    events = await drain(p)
    assert [r.headers["authorization"] for r in requests] == ["Bearer tok-1", "Bearer tok-2"]
    assert isinstance(events[-1], MessageStopEvent)
    # One admission for the whole request; a bearer for each attempt.
    assert (auth.count("admit"), auth.count("bearer"), auth.count("renew")) == (1, 2, 1)


async def test_a_401_renews_the_token_and_retries() -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(httpx.Response(401), OK, auth=auth)
    events = await drain(p)
    assert [r.headers["authorization"] for r in requests] == ["Bearer tok-1", "Bearer tok-2"]
    assert isinstance(events[-1], MessageStopEvent)


async def test_repeated_401s_end_as_auth_after_the_renewal_budget() -> None:
    auth = FakeOpenAIAuth(tokens=tuple(f"tok-{i}" for i in range(10)))
    p, requests = provider_with(httpx.Response(401), auth=auth)
    events = await drain(p)
    assert len(requests) == MAX_AUTH_RETRIES + 1
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == "auth"


async def test_an_api_key_401_is_auth_at_once() -> None:
    key = ApiKeyAuth(
        SecretStr("sk-1"), base_url="https://api.openai.test/v1", web_search=True, user_agent="u"
    )
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=key)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "bad"}})

    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    events = await drain(p)
    assert len(requests) == 1
    assert events == [ProviderErrorEvent(kind="auth", message="HTTP error invalid_api_key: bad")]


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        (
            sse({"type": "response.failed", "response": {"error": {"code": "internal_error"}}}),
            "other",
        ),
        (
            sse({"type": "response.failed", "response": {"error": {"code": "model_not_found"}}}),
            "client_error",
        ),
    ],
)
async def test_unretried_in_stream_failures_surface_once(body: str, kind: str) -> None:
    p, requests = provider_with(body)
    events = await drain(p)
    assert len(requests) == 1
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == kind


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (
            httpx.Response(404, json={"error": {"code": "nope", "message": "missing"}}),
            "client_error",
        ),
        (
            httpx.Response(
                400,
                json={
                    "error": {
                        "code": "misalignment_policy_violation",
                        "param": "input",
                        "message": "refused",
                    }
                },
            ),
            "client_error",
        ),
        (httpx.Response(429, json={"error": {"type": "insufficient_quota"}}), "auth"),
        (httpx.Response(403, json={"error": {"code": "unknown"}}), "auth"),
    ],
)
async def test_final_http_errors_surface_without_retry(response: httpx.Response, kind: str) -> None:
    p, requests = provider_with(response)
    events = await drain(p)
    assert len(requests) == 1
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == kind


async def test_a_redirect_is_a_final_error_not_a_stream() -> None:
    p, requests = provider_with(httpx.Response(307, headers={"location": "https://elsewhere"}))
    [err] = await drain(p)
    assert len(requests) == 1
    assert err == ProviderErrorEvent(kind="client_error", message="HTTP 307")


async def test_a_client_error_names_its_param() -> None:
    error = {"code": "subscription_sharing_unsupported_capability", "param": "tools[3]"}
    p, _ = provider_with(httpx.Response(400, json={"error": {**error, "message": "no"}}))
    [err] = await drain(p)
    assert err == ProviderErrorEvent(
        kind="client_error",
        message="HTTP error subscription_sharing_unsupported_capability (param tools[3]): no",
    )


async def test_server_error_text_never_carries_the_credential() -> None:
    echo = "bad header Bearer sk-proj-ECHOED and token tok-1 again"
    p, _ = provider_with(httpx.Response(400, json={"error": {"message": echo}}))
    [err] = await drain(p)
    assert isinstance(err, ProviderErrorEvent)
    assert "sk-proj-ECHOED" not in err.message and "tok-1" not in err.message
    assert err.message.count("[redacted]") == 2


async def test_a_429_retries_with_backoff_and_never_pauses_the_plan(
    no_backoff: list[float],
) -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(httpx.Response(429), auth=auth)
    events = await drain(p)
    assert len(requests) == MAX_ATTEMPTS
    assert isinstance(events[-1], ProviderErrorEvent) and events[-1].kind == "rate_limit"
    assert "capped" not in auth.log


async def test_slow_down_with_a_short_retry_after_is_retried(no_backoff: list[float]) -> None:
    slow = httpx.Response(429, json={"error": {"code": "slow_down"}}, headers={"retry-after": "2"})
    p, requests = provider_with(slow, OK)
    events = await drain(p)
    assert len(requests) == 2
    assert no_backoff == [2.0]
    assert isinstance(events[-1], MessageStopEvent)


async def test_a_long_retry_after_surfaces_without_sleeping(no_backoff: list[float]) -> None:
    p, requests = provider_with(httpx.Response(429, headers={"retry-after": "7200"}))
    [err] = await drain(p)
    assert len(requests) == 1 and no_backoff == []
    assert isinstance(err, ProviderErrorEvent) and err.kind == "rate_limit"
    assert err.retry_after_s is not None and err.retry_after_s > MAX_BACKOFF_SECONDS


async def test_an_in_band_transient_error_retries_in_place(no_backoff: list[float]) -> None:
    p, requests = provider_with(OVERLOADED, OK)
    events = await drain(p)
    assert len(requests) == 2
    assert not any(isinstance(e, ProviderErrorEvent | StreamResetEvent) for e in events)
    assert isinstance(events[-1], MessageStopEvent)


async def test_a_persistent_transient_error_surfaces_once(no_backoff: list[float]) -> None:
    p, requests = provider_with(OVERLOADED)
    [err] = await drain(p)
    assert len(requests) == MAX_ATTEMPTS
    assert isinstance(err, ProviderErrorEvent) and err.kind == "transient"
    assert "overloaded" in err.message


async def test_a_mid_stream_drop_resets_and_retries_the_turn(no_backoff: list[float]) -> None:
    attempts = 0

    async def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:

            async def chunks() -> AsyncGenerator[bytes]:
                yield sse(text("partial")).encode()
                raise httpx.RemoteProtocolError("peer closed mid-stream")

            return httpx.Response(
                200, content=chunks(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200, content=OK.encode(), headers={"content-type": "text/event-stream"}
        )

    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(flaky))
    events = await drain(p)
    assert attempts == 2
    reset = next(i for i, e in enumerate(events) if isinstance(e, StreamResetEvent))
    assert TextDeltaEvent(delta="partial") in events[:reset]
    assert TextDeltaEvent(delta="recovered") in events[reset:]


async def test_a_401_in_a_request_id_is_free_text(no_backoff: list[float]) -> None:
    """Only machine fields classify: a '401' inside a message keeps the retries."""
    request_id_401 = sse(
        {
            "type": "error",
            "error": {"type": "server_error", "message": "Request ID 7c1e4401-aa90"},
        }
    )
    p, requests = provider_with(request_id_401)
    with structlog.testing.capture_logs() as logs:
        [err] = await drain(p)
    assert len(requests) == MAX_ATTEMPTS
    assert isinstance(err, ProviderErrorEvent) and err.kind == "transient"
    rows = [
        (log["source"], log["err_type"], log["kind"])
        for log in logs
        if log["event"] == "openai_request_error"
    ]
    assert rows == [("error", "server_error", "transient")] * MAX_ATTEMPTS


# ── Admission and lease reporting ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("refusal", "expected"),
    [
        (PlanPausedError(90.0), ("rate_limit", 90.0)),
        (LoginNeededError("Sign in with ChatGPT"), ("auth", None)),
    ],
)
async def test_an_unadmitted_request_fails_without_a_request(
    refusal: Exception, expected: tuple[str, float | None]
) -> None:
    auth = FakeOpenAIAuth()
    auth.refuse = refusal
    p, requests = provider_with(OK, auth=auth)
    [err] = await drain(p)
    assert requests == []
    assert isinstance(err, ProviderErrorEvent)
    assert (err.kind, err.retry_after_s) == expected


@pytest.mark.parametrize(
    ("error", "kind"),
    [(TokenUnavailableError("not answering"), "transient"), (LoginNeededError("lost"), "auth")],
)
async def test_a_bearer_that_fails_ends_the_request(error: Exception, kind: str) -> None:
    auth = FakeOpenAIAuth()
    auth.bearer_error = error
    p, requests = provider_with(OK, auth=auth)
    events = await drain(p)
    assert requests == []
    assert events == [ProviderErrorEvent(kind=kind, message=str(error))]  # type: ignore[arg-type]
    assert auth.log == ["admit", "bearer", "release"]


async def test_completion_is_reported_before_the_stop() -> None:
    auth = FakeOpenAIAuth()
    p, _ = provider_with(sse({"type": "response.created"}, text("hi"), completed()), auth=auth)
    template = p.prepare(system="s", tools=[])
    stream = p.stream(template=template, messages=USER)
    async with contextlib.aclosing(stream):
        async for ev in stream:
            if isinstance(ev, MessageStopEvent):
                # The consumer may stop here: the lease already knows how it went.
                assert auth.log[-1] == "completed"
                break
    await p.aclose()
    assert auth.log == ["admit", "bearer", "completed", "release"]


async def test_an_early_break_releases_the_lease_at_once() -> None:
    """The runner closes the stream on any exit, so the lease ends now, not at GC."""
    auth = FakeOpenAIAuth()
    p, _ = provider_with(sse(text("a"), text("b"), completed()), auth=auth)
    template = p.prepare(system="s", tools=[])
    stream = p.stream(template=template, messages=USER)
    async with contextlib.aclosing(stream):
        async for _ in stream:
            break
    assert auth.log[-1] == "release"
    await p.aclose()


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(429, json={"error": {"code": CAP, "message": "cap"}}),
        httpx.Response(503, json={"error": {"code": "usage_limit_reached"}}),
        sse({"type": "response.failed", "response": {"error": {"code": CAP}}}),
        _error_event({"code": CAP, "message": "cap"}, flat=False),
        sse(text("partial"), {"type": "error", "code": CAP, "message": "cap"}),
    ],
    ids=["http-429", "http-503-usage_limit_reached", "response.failed", "error", "mid-stream"],
)
async def test_a_plan_cap_pauses_the_real_auth(tmp_path: Path, reply: Reply) -> None:
    """End to end on the plan auth: a capped request, in any shape, pauses the next."""
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files, expires_at=4_102_444_800.0))
    plan = ChatGPTPlanAuth(files, web_search=True, user_agent="printer/test")
    p, requests = provider_with(reply, auth=plan)
    first = await drain(p)
    [second] = await drain(p)
    assert len(requests) == 1 and requests[0].url.host == "api.openai.com"
    assert isinstance(first[-1], ProviderErrorEvent) and first[-1].kind == "rate_limit"
    assert isinstance(second, ProviderErrorEvent) and second.retry_after_s == pytest.approx(300, 1)


@pytest.mark.parametrize("cap", [CAP_429, CAP_MID_STREAM], ids=["http", "mid-stream"])
async def test_a_cap_has_paused_the_plan_when_its_error_is_read(tmp_path: Path, cap: Reply) -> None:
    """The runner and the summarizer stop reading at the first error event, so the
    pause must already hold by then, or a capped plan keeps receiving requests."""
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files, expires_at=4_102_444_800.0))
    plan = ChatGPTPlanAuth(files, web_search=True, user_agent="printer/test")
    p, _ = provider_with(cap, auth=plan)
    stream = p.stream(template=p.prepare(system="sys", tools=[]), messages=USER)
    async with contextlib.aclosing(stream):
        async for ev in stream:
            if isinstance(ev, ProviderErrorEvent):
                break
    with pytest.raises(PlanPausedError):
        async with plan.admit():
            pass
    await p.aclose()


@pytest.mark.parametrize("cap", [CAP_429, CAP_MID_STREAM], ids=["http", "mid-stream"])
async def test_a_response_completed_after_a_pause_resets_its_step(
    tmp_path: Path, cap: Reply
) -> None:
    """End to end: once the wait runs out, a completed response puts the next cap back
    at the first step; without one, the next cap doubles it."""
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files, expires_at=4_102_444_800.0))
    now = [SIGNED_IN_AT]
    plan = ChatGPTPlanAuth(files, web_search=True, user_agent="printer/test", clock=lambda: now[0])
    p, requests = provider_with(cap, OK, cap, cap, auth=plan)

    async def request() -> ProviderEvent:
        template = p.prepare(system="sys", tools=[])
        return [ev async for ev in p.stream(template=template, messages=USER)][-1]

    async def wait_after_a_cap() -> float | None:
        await request()
        refused = await request()
        assert isinstance(refused, ProviderErrorEvent)
        now[0] = plan._pause.until
        return refused.retry_after_s

    assert await wait_after_a_cap() == 300.0
    assert isinstance(await request(), MessageStopEvent)
    assert await wait_after_a_cap() == 300.0
    assert await wait_after_a_cap() == 600.0
    assert len(requests) == 4
    await p.aclose()


# ── Billing, endpoint check ─────────────────────────────────────────────────


async def test_an_api_key_run_is_billed(tmp_path: Path) -> None:
    auth = FakeOpenAIAuth(billed=True)
    harness = CustomHarness(AgentHarnessType.CUSTOM_OPENAI, "gpt-6-sol", "low", openai_auth=auth)
    harness._provider, _ = provider_with(OK, auth=auth)
    result = await harness.run(
        prompt="hi",
        mcp_config=McpConfig.empty(),
        session_id="usage-test",
        output=RecordingSink(),  # type: ignore[arg-type]
        workspace=tmp_path,
        timeout=10,
        spawn=UNCONFINED,
    )
    await harness.aclose()
    assert result.exited_clean
    assert result.metadata["billed"] == "true"


async def test_a_plan_run_is_not_billed(tmp_path: Path) -> None:
    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-6-sol", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider, _ = provider_with(OK)
    result = await harness.complete("summarize this page", spawn=UNCONFINED)
    await harness.aclose()
    assert result.text == "recovered" and "billed" not in result.metadata


async def test_a_completion_offers_no_tools() -> None:
    harness = CustomHarness(
        AgentHarnessType.CUSTOM_OPENAI, "gpt-6-sol", "low", openai_auth=FakeOpenAIAuth()
    )
    harness._provider, requests = provider_with(OK)
    await harness.complete("summarize this page", spawn=UNCONFINED)
    await harness.aclose()
    body = body_of(requests[0])
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & body.keys()
    assert body["input"][0]["content"] == [
        {"type": "input_text", "text": "You are a helpful assistant."}
    ]


async def test_a_missing_sign_in_fails_a_run_as_auth(tmp_path: Path) -> None:
    plan = ChatGPTPlanAuth(AuthFiles(tmp_path / "auth"), web_search=True, user_agent="u")
    harness = CustomHarness(AgentHarnessType.CUSTOM_OPENAI, "gpt-6-sol", "low", openai_auth=plan)
    result = await harness.run(
        prompt="hi",
        mcp_config=McpConfig.empty(),
        session_id="auth-test",
        output=RecordingSink(),  # type: ignore[arg-type]
        workspace=tmp_path,
        timeout=10,
        spawn=UNCONFINED,
    )
    assert result.error_type == "auth" and result.is_auth_rejected
    assert "printer setup" in (result.error or "")


async def test_summarize_sends_its_prompt_as_a_developer_message() -> None:
    p, requests = provider_with(OK)
    text_out, _ = await p.summarize(system="compact", user_text="log")
    await p.aclose()
    body = body_of(requests[0])
    assert text_out == "recovered"
    assert [i["role"] for i in body["input"]] == ["developer", "user"]
    assert "instructions" not in body and "include" not in body


async def test_summarize_discards_a_partial_summary_on_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())

    async def fake_request(body: dict[str, Any]) -> AsyncGenerator[ProviderEvent]:
        yield TextDeltaEvent(delta="PARTIAL")
        yield StreamResetEvent()
        yield TextDeltaEvent(delta="the real summary")
        yield UsageEvent(usage=Usage(input_tokens=5, output_tokens=3))
        yield MessageStopEvent(stop_reason=StopReason.END_TURN)

    monkeypatch.setattr(p, "_request", fake_request)
    text_out, usage = await p.summarize(system="s", user_text="u")
    assert text_out == "the real summary" and usage.input_tokens == 5


@pytest.mark.parametrize(
    ("catalog", "gap"),
    [
        # The plan's catalog: slugs, with efforts.
        (
            {
                "models": [
                    {"slug": "gpt-6.2-sol", "supported_reasoning_levels": [{"effort": "max"}]}
                ]
            },
            None,
        ),
        # An API key's: ids, no efforts (logged as unknown, not refused).
        ({"data": [{"id": "gpt-6.2-sol"}]}, None),
        ({"data": [{"id": "gpt-6-luna"}]}, "isn't listed"),
        (
            {"models": [{"slug": "gpt-6.2-sol", "supported_reasoning_levels": ["low"]}]},
            "doesn't offer effort max (it lists low)",
        ),
    ],
)
async def test_the_catalog_reads_both_shapes_and_names_a_missing_model_or_effort(
    catalog: dict[str, Any], gap: str | None
) -> None:
    p = OpenAIResponsesProvider("gpt-6.2-sol", "max", auth=FakeOpenAIAuth())
    p._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=catalog))
    )
    assert catalog_gap(await p.catalog(), "gpt-6.2-sol", "max") == gap
    await p.aclose()


async def test_the_round_trip_is_shaped_as_a_runs_turns() -> None:
    from printer.harnesses.models import CycleReport
    from printer.mcp.middleware.submit_schema import wrap_output

    server = FakeResponsesServer(models={})
    p = ProbeProvider("gpt-6.2-sol", "max", auth=FakeOpenAIAuth())
    p._client = server.client()
    await p.round_trip()
    await p.aclose()
    call, answer = server.bodies
    # The configured effort, function tools (the check's, then the cycle report's), then
    # hosted search.
    assert call["reasoning"] == {"effort": "max", "summary": "auto"}
    names = [t.get("name", t["type"]) for t in call["tools"]]
    assert names == ["get_check_code", "submit_output", "web_search"]
    assert call["tools"][1]["parameters"] == wrap_output(CycleReport.model_json_schema())
    assert (call["tool_choice"], call["stream"]) == ("auto", True)
    replayed = [item["type"] for item in answer["input"][2:]]
    assert replayed == ["function_call", "function_call_output"]


def _checked(
    server: FakeResponsesServer,
    effort: str = "low",
    handler: Callable[[httpx.Request], httpx.Response] | None = None,
) -> ProbeProvider:
    p = ProbeProvider("qwen3:32b", effort, auth=_local())
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler or server.handle))
    return p


async def test_the_round_trip_fails_a_model_that_never_calls_the_tool() -> None:
    from printer.harnesses.custom.provider import ProviderError

    p = _checked(FakeResponsesServer(models={"qwen3:32b": None}, calls_tools=False))
    with pytest.raises(ProviderError, match="without calling the check's tool"):
        await p.round_trip()
    await p.aclose()


async def test_the_round_trip_fails_a_report_that_ignores_the_tool_result() -> None:
    from printer.harnesses.custom.provider import ProviderError

    server = FakeResponsesServer(models={"qwen3:32b": None})

    def forgetful(request: httpx.Request) -> httpx.Response:
        if b"function_call_output" in request.content:
            return httpx.Response(200, content=OK.encode())
        return server.handle(request)

    p = _checked(server, handler=forgetful)
    with pytest.raises(ProviderError, match=r"didn't submit its report with the code.*recovered"):
        await p.round_trip()
    await p.aclose()


async def test_the_round_trip_reports_a_server_that_refuses_the_reasoning_field() -> None:
    """Ollama's answer to reasoning for a model that can't reason; effort none passes."""
    from printer.harnesses.custom.provider import ProviderError

    server = FakeResponsesServer(models={"qwen3:32b": ["low"]}, refuses_reasoning=True)
    p = _checked(server)
    with pytest.raises(ProviderError, match=r"client_error.*does not support thinking"):
        await p.round_trip()
    await p.aclose()
    p = _checked(server, effort="none")
    await p.round_trip()
    await p.aclose()
    assert not any("reasoning" in body for body in server.bodies[1:])


def test_max_auth_retries_stays_bounded() -> None:
    assert 1 <= MAX_AUTH_RETRIES <= 5


def test_events_are_redacted_when_dumped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from printer.harnesses.custom import _http

    monkeypatch.setenv("PRINTER_AGENT_DEBUG", "1")
    monkeypatch.setattr(_http, "DEBUG_DIR", tmp_path)
    _http.maybe_dump_response(
        "openai", [("response.output_item.done", item_done({"encrypted_content": "x" * 40}))]
    )
    [dump] = (tmp_path / "agent").glob("openai-*.response.json")
    assert json.loads(dump.read_text())[0]["data"]["item"]["encrypted_content"] == "<40 chars>"


async def test_parallel_requests_share_nothing_but_the_auth() -> None:
    auth = FakeOpenAIAuth()
    p, requests = provider_with(OK, auth=auth)
    templates = [p.prepare(system="s", tools=[]) for _ in range(4)]

    async def one(t: Any) -> list[ProviderEvent]:
        return [ev async for ev in p.stream(template=t, messages=USER)]

    results = await asyncio.gather(*(one(t) for t in templates))
    await p.aclose()
    assert all(isinstance(r[-1], MessageStopEvent) for r in results)
    assert len({r.headers["session-id"] for r in requests}) == 4
    assert (auth.count("admit"), auth.count("release")) == (4, 4)


# ── The plan route's tool namespace ─────────────────────────────────────────

_NAMESPACE = {"type": "namespace", "name": "tools", "description": "Tools available in this run."}
_SEARCH = {"type": "web_search", "external_web_access": True}
_NOTE = ToolSchema(
    name="save_note",
    description="Save a note.",
    input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
)


def _plan_shape() -> FakeOpenAIAuth:
    return FakeOpenAIAuth(namespaced_tools=True)


def _flat(tools: list[ToolSchema]) -> list[dict[str, Any]]:
    return OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth()).convert_tools(tools)


async def test_the_plan_route_groups_the_function_tools_in_one_namespace() -> None:
    p, requests = provider_with(OK, auth=_plan_shape())
    await drain(p, tools=[QUOTE, _NOTE])
    body = body_of(requests[0])
    # Strict and non-strict tools side by side, hosted search beside the namespace.
    assert body["tools"] == [_NAMESPACE | {"tools": _flat([QUOTE, _NOTE])}, _SEARCH]
    assert [t["strict"] for t in body["tools"][0]["tools"]] == [True, False]
    assert (body["tool_choice"], body["parallel_tool_calls"]) == ("auto", True)


async def test_no_namespace_without_function_tools() -> None:
    search_only, requests = provider_with(OK, auth=_plan_shape())
    await drain(search_only)
    assert body_of(requests[0])["tools"] == [_SEARCH]
    toolless, requests = provider_with(OK, auth=_plan_shape())
    await drain(toolless, native_tools=False)
    assert "tools" not in body_of(requests[0])


async def test_a_plan_sign_in_sends_the_namespace_and_an_api_key_the_flat_tools(
    tmp_path: Path,
) -> None:
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files, expires_at=4_102_444_800.0))
    plan = ChatGPTPlanAuth(files, web_search=True, user_agent="printer/test")
    key = ApiKeyAuth(SecretStr("sk-x"), base_url=OPENAI, web_search=True, user_agent="u")
    sent: list[list[dict[str, Any]]] = []
    for auth in (plan, key):
        p, requests = provider_with(OK, auth=auth)
        await drain(p, tools=[QUOTE])
        sent.append(body_of(requests[0])["tools"])
    assert sent == [[_NAMESPACE | {"tools": _flat([QUOTE])}, _SEARCH], [*_flat([QUOTE]), _SEARCH]]


def test_the_plan_route_replays_each_call_in_its_namespace() -> None:
    search = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    conversation = [
        Message(role="user", content=[TextBlock(text="Check ZZQX.")]),
        Message(
            role="assistant",
            content=[
                ThinkingBlock(thinking="quote first", encrypted_content="blob"),
                ServerToolBlock(raw=search),
                TextBlock(text="Checking.", phase="commentary"),
                ToolUseBlock(id="c1", name="get_quote", input={"symbol": "ZZQX"}),
                ToolUseBlock(id="c2", name="tools_scan", input={}),
            ],
        ),
        Message(
            role="user",
            content=[
                ToolResultBlock(tool_use_id="c1", content="41.07"),
                ToolResultBlock(tool_use_id="c2", content="none", is_error=True),
            ],
        ),
    ]
    flat = OpenAIResponsesProvider("gpt-6-sol", "low", auth=FakeOpenAIAuth())
    plan = OpenAIResponsesProvider("gpt-6-sol", "low", auth=_plan_shape())
    flat_wire = flat._messages_to_wire(conversation)
    assert [i["type"] for i in flat_wire].count("function_call") == 2
    assert plan._messages_to_wire(conversation) == [
        item | {"namespace": "tools"} if item["type"] == "function_call" else item
        for item in flat_wire
    ]


@dataclass
class _QuoteMCP:
    """An MCP server with get_quote alone: any other name is an unknown tool, as
    fastmcp answers one. Records the calls it gets."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    url: str = "http://fake/"
    bearer_token: str = ""

    def list_descriptors(self) -> list[ToolDescriptor]:
        return [ToolDescriptor("get_quote", "Quote.", QUOTE.input_schema, is_concurrency_safe=True)]

    def is_concurrency_safe(self, name: str) -> bool:
        return True

    async def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        self.calls.append((name, args))
        if name != "get_quote":
            return ToolResult(text=f"Unknown tool: {name}", is_error=True)
        return ToolResult(text='{"last": 41.07}', is_error=False)

    async def __aenter__(self) -> _QuoteMCP:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def _scripted_api(
    script: Callable[[dict[str, Any]], str | Awaitable[str]],
) -> tuple[list[dict[str, Any]], Callable[[httpx.Request], Awaitable[httpx.Response]]]:
    """A Responses endpoint answering each request body with *script*'s SSE."""
    bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = body_of(request)
        bodies.append(body)
        reply = script(body)
        if not isinstance(reply, str):
            reply = await reply
        return httpx.Response(
            200, content=reply.encode(), headers={"content-type": "text/event-stream"}
        )

    return bodies, handler


def _plan_provider(
    handler: Callable[[httpx.Request], Awaitable[httpx.Response]],
) -> OpenAIResponsesProvider:
    p = OpenAIResponsesProvider("gpt-6-sol", "low", auth=_plan_shape())
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return p


def _system(body: dict[str, Any]) -> str:
    return str(body["input"][0]["content"][0]["text"])


def _calls(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in body["input"] if i["type"] == "function_call"]


def _outputs(body: dict[str, Any]) -> list[Any]:
    return [i["output"] for i in body["input"] if i["type"] == "function_call_output"]


def _namespaced_calls(*calls: tuple[str, str, dict[str, Any]]) -> str:
    """A turn calling each ``(call_id, name, arguments)`` in the namespace."""
    events: list[dict[str, Any]] = []
    for index, (call_id, name, arguments) in enumerate(calls):
        call = {"type": "function_call", "call_id": call_id, "name": name, "namespace": "tools"}
        events += [
            item_added(call | {"arguments": ""}, index),
            item_done(call | {"arguments": json.dumps(arguments)}, index),
        ]
    return sse(*events, completed())


async def test_plan_calls_reach_their_tools_and_an_unknown_name_gets_an_error(
    tmp_path: Path,
) -> None:
    """The tool a call names in the namespace runs under its own name, in the trace
    and the transcript; a name the namespace doesn't hold is an error result the
    next turn replays."""
    from printer.harnesses.custom.runner import AgentRunner
    from printer.tracking.models import ToolCallEvent, ToolErrorEvent, ToolResultEvent

    def script(body: dict[str, Any]) -> str:
        if _outputs(body):
            return sse(text("41.07"), completed())
        return _namespaced_calls(
            ("c1", "get_quote", {"symbol": "ZZQX"}), ("c2", "get_quotes", {"symbol": "ZZQX"})
        )

    bodies, handler = _scripted_api(script)
    mcp = _QuoteMCP()
    sink = RecordingSink()
    runner = AgentRunner(
        provider=_plan_provider(handler),
        mcp_client=mcp,  # type: ignore[arg-type]
        sink=sink,  # type: ignore[arg-type]
        workspace=tmp_path,
        system_prompt="parent",
        user_prompt="Quote ZZQX.",
    )
    result = await runner.run()
    await runner._provider.aclose()

    assert result.success and result.output_text == "41.07"
    assert mcp.calls == [("get_quote", {"symbol": "ZZQX"}), ("get_quotes", {"symbol": "ZZQX"})]
    first, second = bodies
    assert first["tools"][0]["type"] == "namespace"
    assert [t["name"] for t in first["tools"][0]["tools"]] == ["get_quote"]
    traced = [
        (type(e).__name__, e.tool_name)
        for e in sink.events
        if isinstance(e, ToolCallEvent | ToolResultEvent | ToolErrorEvent)
    ]
    assert sorted(traced) == [
        ("ToolCallEvent", "get_quote"),
        ("ToolCallEvent", "get_quotes"),
        ("ToolErrorEvent", "get_quotes"),
        ("ToolResultEvent", "get_quote"),
    ]
    assert [b.name for b in runner.messages[1].content if isinstance(b, ToolUseBlock)] == [
        "get_quote",
        "get_quotes",
    ]
    assert [(c["name"], c["namespace"]) for c in _calls(second)] == [
        ("get_quote", "tools"),
        ("get_quotes", "tools"),
    ]
    assert _outputs(second) == ['{"last": 41.07}', "Unknown tool: get_quotes"]


@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
async def test_subagents_on_the_shared_provider_send_the_plan_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background: bool
) -> None:
    from printer.harnesses.custom import runner as runner_module
    from printer.harnesses.custom.runner import AgentRunner
    from printer.harnesses.custom.subagent import SubagentEntry, SubagentRegistry
    from printer.support.task_registry import BackgroundTaskRegistry

    child_mcp = _QuoteMCP()
    monkeypatch.setattr(runner_module, "MCPClient", lambda **_: child_mcp)
    child_answered = asyncio.Event()
    spawn = {"subagent_type": "researcher", "description": "d", "prompt": "go"}

    async def script(body: dict[str, Any]) -> str:
        if _system(body) == "child":
            if _outputs(body):
                child_answered.set()
                return sse(text("child done"), completed())
            return _namespaced_calls(("k1", "get_quote", {"symbol": "ZZQX"}))
        if _outputs(body):
            # A background child answers on its own schedule: wait for it.
            await asyncio.wait_for(child_answered.wait(), 5)
            return sse(text("parent done"), completed())
        return _namespaced_calls(
            ("p1", "spawn_subagent", spawn | {"run_in_background": background})
        )

    bodies, handler = _scripted_api(script)
    runner = AgentRunner(
        provider=_plan_provider(handler),
        mcp_client=_QuoteMCP(),  # type: ignore[arg-type]
        sink=RecordingSink(),  # type: ignore[arg-type]
        workspace=tmp_path,
        system_prompt="parent",
        user_prompt="Delegate.",
        subagents=SubagentRegistry(
            [SubagentEntry(name="researcher", description="d", system_prompt="child")]
        ),
        background_tasks=BackgroundTaskRegistry(),
        session_scope="sess-1",
    )
    result = await runner.run()
    await runner._provider.aclose()

    assert result.success
    parent = [b for b in bodies if _system(b) == "parent"]
    child = [b for b in bodies if _system(b) == "child"]
    assert len(parent) == len(child) == 2
    for body in (parent[0], child[0]):
        assert [t["type"] for t in body["tools"]] == ["namespace", "web_search"]
    assert "spawn_subagent" in [t["name"] for t in parent[0]["tools"][0]["tools"]]
    assert child_mcp.calls == [("get_quote", {"symbol": "ZZQX"})]
    assert [(c["name"], c["namespace"]) for c in _calls(child[1])] == [("get_quote", "tools")]
    assert [(c["name"], c["namespace"]) for c in _calls(parent[1])] == [("spawn_subagent", "tools")]


async def test_the_plan_check_round_trips_in_the_plan_shape(tmp_path: Path) -> None:
    """The endpoint check on a plan sign-in sends the namespace and replays the check's
    call in it."""
    files = AuthFiles(tmp_path / "auth")
    save_record(files, make_sign_in_record(files, expires_at=4_102_444_800.0))
    plan = ChatGPTPlanAuth(files, web_search=True, user_agent="printer/test")
    server = FakeResponsesServer(models={"gpt-6.2-sol": ["max"]})
    p = ProbeProvider("gpt-6.2-sol", "max", auth=plan)
    p._client = server.client()
    await p.round_trip()
    await p.aclose()
    call, answer = server.bodies
    [grouped] = p.convert_tools([openai_provider._CHECK_TOOL, openai_provider._CHECK_REPORT])
    assert call["tools"] == [_NAMESPACE | {"tools": grouped["tools"]}, _SEARCH]
    assert [(c["name"], c["namespace"]) for c in _calls(answer)] == [("get_check_code", "tools")]
