"""Shared fakes for harness tests: the custom harness's Provider/Sink/MCPClient and
the Claude SDK's client."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from compression import zstd
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import httpx

from printer.harnesses.custom import compaction
from printer.harnesses.custom.openai_auth import AuthStatus, Lease, OpenAIAuth
from printer.harnesses.custom.openai_record import (
    PLAN_SCOPE,
    AuthFiles,
    SignInRecord,
    load_host,
)
from printer.harnesses.custom.provider import Provider, RequestTemplate
from printer.harnesses.custom.types import (
    Message,
    MessageStopEvent,
    ProviderEvent,
    StopReason,
    ToolSchema,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from printer.support.types import AgentHarnessType
from printer.tracking.models import CycleEvent


@dataclass
class ScriptedProvider(Provider[RequestTemplate]):
    """Fake provider: emits scripted ProviderEvents per turn; ``summarize()``
    returns a scripted (text, usage) or raises/sleeps on demand."""

    harness_type: AgentHarnessType = AgentHarnessType.CUSTOM_OPENAI
    model: str = "claude-haiku-4-5"
    effort: str = "low"
    # 200K, so the compaction tests trip the 150K threshold with ~170K-token turns.
    context_window: int = 200_000
    turns: list[list[ProviderEvent]] = field(default_factory=list)
    _turn_idx: int = 0
    prepare_calls: int = 0
    summarize_responses: list[tuple[str, Usage]] = field(default_factory=list)
    summarize_calls: list[tuple[str, str]] = field(default_factory=list)
    summarize_should_raise: BaseException | None = None
    summarize_should_timeout: bool = False
    # Snapshot of the request messages per stream() call, in call order.
    stream_messages: list[list[Message]] = field(default_factory=list)
    # The cache key each prepare() got, in call order.
    cache_keys: list[str | None] = field(default_factory=list)

    def prepare(
        self,
        *,
        system: str,
        tools: list[ToolSchema],
        native_tools: bool = True,
        cache_key: str | None = None,
    ) -> RequestTemplate:
        self.prepare_calls += 1
        self.cache_keys.append(cache_key)
        return RequestTemplate()

    async def stream(
        self,
        *,
        template: RequestTemplate,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        self.stream_messages.append(list(messages))
        events = self.turns[self._turn_idx]
        self._turn_idx += 1
        for ev in events:
            yield ev

    def cost_estimate(self, usage: Usage) -> Decimal:
        return Decimal("0")

    async def summarize(self, *, system: str, user_text: str) -> tuple[str, Usage]:
        self.summarize_calls.append((system, user_text))
        if self.summarize_should_timeout:
            await asyncio.sleep(compaction.TIMEOUT_SECONDS + 5)
        if self.summarize_should_raise is not None:
            raise self.summarize_should_raise
        if not self.summarize_responses:
            return "", Usage()
        return self.summarize_responses.pop(0)


def submit_turn(payload: dict[str, object]) -> list[ProviderEvent]:
    """A ``ScriptedProvider`` turn that calls ``submit_output`` with *payload*."""
    return [
        ToolUseStartEvent(tool_id="tu_sub", name="submit_output"),
        ToolUseDeltaEvent(tool_id="tu_sub", json_fragment=json.dumps({"output": payload})),
        ToolUseStopEvent(tool_id="tu_sub"),
        UsageEvent(usage=Usage(input_tokens=10, output_tokens=5)),
        MessageStopEvent(stop_reason=StopReason.TOOL_USE),
    ]


@dataclass
class RecordingSink:
    """EventSink that records each emitted :class:`CycleEvent`."""

    events: list[CycleEvent] = field(default_factory=list)

    async def emit(self, event: CycleEvent) -> None:
        self.events.append(event)


@dataclass
class FakeMCPClient:
    """Drop-in MCPClient stand-in.

    Default (no ``output_capture``): advertises no tools; every call returns a
    canned result. In submit mode (``output_capture`` + ``output_model`` set):
    advertises ``submit_output`` and, on a ``submit_output`` call, validates the
    ``output`` arg and writes the captured value — mirroring the in-process MCP
    server the custom harness talks to.
    """

    output_capture: Any = None
    output_model: Any = None
    url: str = "http://fake/"
    bearer_token: str = ""

    def list_descriptors(self) -> list[Any]:
        if self.output_capture is None:
            return []
        from printer.harnesses.custom.mcp_client import ToolDescriptor

        return [
            ToolDescriptor(
                name="submit_output",
                description="Submit your final structured output.",
                input_schema={"type": "object", "properties": {"output": {"type": "object"}}},
                is_concurrency_safe=False,
            )
        ]

    def is_concurrency_safe(self, name: str) -> bool:
        return True

    async def call_tool(self, name: str, args: dict[str, Any], **kw: Any) -> Any:
        from printer.harnesses.custom.mcp_client import ToolResult

        if name == "submit_output" and self.output_capture is not None:
            if self.output_model is not None:
                self.output_capture.value = self.output_model.model_validate(args["output"])
            return ToolResult(text='{"ok": true}', is_error=False)
        return ToolResult(text=f"unused-{name}", is_error=False)


def patch_sdk_client(
    mock_query: Any,
    *,
    after_interrupt: Callable[[], Any] | None = None,
    on_query: Callable[[str], None] | None = None,
) -> Any:
    """Patch ``ClaudeSDKClient`` with a stand-in driven by a
    ``mock_query(prompt, options)`` async generator — the one-shot shape the
    tests script runs in. ``after_interrupt`` supplies what the CLI would emit
    once the harness interrupts it (its aborted-turn result). ``on_query`` sees
    every prompt sent, including re-prompts the harness sends mid-run."""
    from claude_agent_sdk import ResultMessage

    class FakeClient:
        def __init__(self, options: Any) -> None:
            self.options = options
            self._gen: Any = None

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *exc: object) -> bool:
            return False

        async def query(self, prompt: str) -> None:
            if on_query is not None:
                on_query(prompt)
            if self._gen is None:
                self._gen = mock_query(prompt, self.options)

        async def receive_messages(self) -> Any:
            async for message in self._gen:
                yield message

        async def receive_response(self) -> Any:
            async for message in self._gen:
                yield message
                if isinstance(message, ResultMessage):
                    return

        async def interrupt(self) -> None:
            if after_interrupt is not None:
                self._gen = after_interrupt()

    return patch("claude_agent_sdk.ClaudeSDKClient", FakeClient)


def make_result_message(
    result: str = "",
    *,
    is_error: bool = False,
    num_turns: int = 1,
    duration_ms: int = 100,
    duration_api_ms: int = 80,
    total_cost_usd: float | None = None,
    usage: dict[str, Any] | None = None,
    model_usage: dict[str, Any] | None = None,
    stop_reason: str | None = None,
    api_error_status: int | None = None,
) -> Any:
    from claude_agent_sdk import ResultMessage

    return ResultMessage(
        subtype="result",
        duration_ms=duration_ms,
        duration_api_ms=duration_api_ms,
        is_error=is_error,
        num_turns=num_turns,
        session_id="test-session",
        total_cost_usd=total_cost_usd,
        usage=usage,
        model_usage=model_usage,
        result=result,
        stop_reason=stop_reason,
        api_error_status=api_error_status,
    )


def make_rate_limit_event(**info: Any) -> Any:
    """The CLI's usage event, built as the SDK parses it: *info* is the raw
    ``rate_limit_info`` dict."""
    from claude_agent_sdk.types import RateLimitEvent, RateLimitInfo

    return RateLimitEvent(
        rate_limit_info=RateLimitInfo(
            status=info.get("status"),
            resets_at=info.get("resetsAt"),
            rate_limit_type=info.get("rateLimitType"),
            utilization=info.get("utilization"),
            raw=info,
        ),
        uuid="evt-1",
        session_id="cli-session",
    )


class FakeOpenAIAuth(OpenAIAuth):
    """An OpenAI auth with scripted tokens: a 401 renewal hands out the next one.
    Records admissions, bearers, caps and completions in order in ``log``."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.test/v1",
        web_search: bool = True,
        context_window: int | None = None,
        billed: bool = False,
        tokens: tuple[str, ...] = ("tok-1", "tok-2", "tok-3"),
        namespaced_tools: bool = False,
    ) -> None:
        self.base_url = base_url
        self.web_search = web_search
        self.context_window = context_window
        self.billed = billed
        self.namespaced_tools = namespaced_tools
        self.user_agent = "printer/test"
        self.tokens = list(tokens)
        self.log: list[str] = []
        # Raised by admit(), and by each lease's bearer(), when set.
        self.refuse: BaseException | None = None
        self.bearer_error: BaseException | None = None
        # Never signed in unless a test says otherwise: no status line.
        self.state = AuthStatus("ChatGPT plan", "refused", "Not signed in", configured=False)

    @contextlib.asynccontextmanager
    async def admit(self) -> AsyncIterator[Lease]:
        if self.refuse is not None:
            raise self.refuse
        self.log.append("admit")
        try:
            yield _FakeLease(self)
        finally:
            self.log.append("release")

    def status(self) -> AuthStatus:
        return self.state

    def count(self, entry: str) -> int:
        return sum(1 for e in self.log if e == entry)


# ── Responses API stream builders ───────────────────────────────────────────


def sse(*events: dict[str, Any]) -> str:
    """SSE frames for *events*, each named by its own type."""
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def completed(**response: Any) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
        | response,
    }


def text(delta: str, index: int = 0) -> dict[str, Any]:
    return {"type": "response.output_text.delta", "output_index": index, "delta": delta}


def item_done(item: dict[str, Any], index: int = 0) -> dict[str, Any]:
    return {"type": "response.output_item.done", "output_index": index, "item": item}


def item_added(item: dict[str, Any], index: int = 0) -> dict[str, Any]:
    return {"type": "response.output_item.added", "output_index": index, "item": item}


def body_of(request: httpx.Request) -> dict[str, Any]:
    """A Responses request's JSON body, zstd-compressed or not."""
    raw = request.content
    if request.headers.get("content-encoding") == "zstd":
        raw = zstd.decompress(raw)
    return dict(json.loads(raw))


@dataclass
class FakeResponsesServer:
    """An OpenAI-compatible endpoint over ``httpx.MockTransport``. ``/models`` lists
    *models* (each with its efforts, or None when unlisted). ``/responses`` streams a
    call to the first function tool offered (named in its namespace when the tools come
    grouped in one), then, once given that call's output, a ``submit_output`` call quoting
    it where that tool is offered, else a reply quoting it; *calls_tools* off answers in
    text instead. *refuses_reasoning* answers a reasoning field with a 400, as Ollama
    does for a model that can't reason, and *function_tools_only* a hosted tool, as
    llama.cpp does. *reasoning* streams a reasoning item before each answer to a request
    asking for reasoning, and every response carries *usage* (none when None).
    *done_only* streams each item in its output_item.done event alone, and lists them
    all in response.completed. *answer* sees each request first, and answers it where it
    returns a response."""

    models: dict[str, list[str] | None]
    calls_tools: bool = True
    refuses_reasoning: bool = False
    function_tools_only: bool = False
    reasoning: bool = False
    usage: dict[str, Any] | None = field(
        default_factory=lambda: {"input_tokens": 1, "output_tokens": 1}
    )
    done_only: bool = False
    answer: Callable[[httpx.Request], httpx.Response | None] | None = None
    paths: list[str] = field(default_factory=list)
    bodies: list[dict[str, Any]] = field(default_factory=list)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if self.answer is not None and (answered := self.answer(request)) is not None:
            return answered
        if request.url.path.endswith("/models"):
            listed = [
                {"id": m}
                if efforts is None
                else {"id": m, "supported_reasoning_levels": [{"effort": e} for e in efforts]}
                for m, efforts in self.models.items()
            ]
            return httpx.Response(200, json={"data": listed})
        body = body_of(request)
        self.bodies.append(body)
        tools = body.get("tools", [])
        if self.refuses_reasoning and "reasoning" in body:
            return _bad_request(f"{body['model']} does not support thinking")
        if self.function_tools_only and any(t["type"] != "function" for t in tools):
            return _bad_request("only function tools are supported")
        # (namespace, function) for each function tool offered.
        functions = [
            (t["name"] if t["type"] == "namespace" else None, f)
            for t in tools
            for f in (t["tools"] if t["type"] == "namespace" else [t])
            if f["type"] == "function"
        ]
        outputs = [i["output"] for i in body["input"] if i.get("type") == "function_call_output"]
        reports = [(ns, f) for ns, f in functions if f["name"] == "submit_output"]
        if outputs and reports:
            report = {"output": {"summary": outputs[-1]}}
            return self._turn(body, _call(*reports[0], "call_2", report))
        if outputs:
            return self._turn(body, _message(f"Done: {outputs[-1]}"))
        if self.calls_tools and functions:
            return self._turn(body, _call(*functions[0], "call_1", {"check": "setup"}))
        return self._turn(body, _message("ok"))

    def _turn(self, body: dict[str, Any], item: dict[str, Any]) -> httpx.Response:
        items = [item]
        if self.reasoning and "reasoning" in body:
            items.insert(0, {"type": "reasoning", "summary": [], "encrypted_content": "enc"})
        if self.done_only:
            done = [item_done(it, i) for i, it in enumerate(items)]
            return _streamed(*done, completed(usage=self.usage, output=items))
        events = [e for i, it in enumerate(items) for e in (item_added(it, i), item_done(it, i))]
        return _streamed(*events, completed(usage=self.usage))


def _call(
    namespace: str | None, function: dict[str, Any], call_id: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    call = {
        "type": "function_call",
        "call_id": call_id,
        "name": function["name"],
        "arguments": json.dumps(arguments),
    }
    return call if namespace is None else call | {"namespace": namespace}


def _message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def _streamed(*events: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200, content=sse(*events).encode(), headers={"content-type": "text/event-stream"}
    )


def _bad_request(message: str) -> httpx.Response:
    return httpx.Response(
        400, json={"error": {"message": message, "type": "invalid_request_error"}}
    )


class _FakeLease(Lease):
    def __init__(self, auth: FakeOpenAIAuth) -> None:
        self._auth = auth

    async def bearer(self) -> str:
        self._auth.log.append("bearer")
        if self._auth.bearer_error is not None:
            raise self._auth.bearer_error
        return self._auth.tokens[0]

    async def renew_after_401(self, rejected: str) -> bool:
        self._auth.log.append("renew")
        if len(self._auth.tokens) > 1 and self._auth.tokens[0] == rejected:
            self._auth.tokens.pop(0)
            return True
        return False

    def capped(self, *, request_id: str | None = None) -> None:
        self._auth.log.append("capped")

    def completed(self) -> None:
        self._auth.log.append("completed")


# The sign-in fakes' "now": a record made then has an hour left.
SIGNED_IN_AT = 1_800_000_000.0


def make_sign_in_record(files: AuthFiles, **overrides: Any) -> SignInRecord:
    """A valid sign-in record for *files*' host: refreshed here, an hour from expiry
    at ``SIGNED_IN_AT``, unless *overrides* say otherwise."""
    now = SIGNED_IN_AT
    fields: dict[str, Any] = {
        "issuer": "https://auth.openai.com",
        "subject": "user-1",
        "email": "me@example.com",
        "client_id": "app_issued",
        "ext_agent_host_id": load_host(files).ext_agent_host_id,
        "id_token": "id-token-secret",
        "access_token": "access-1",
        "refresh_token": "refresh-1",
        "token_type": "Bearer",
        "scopes": ("openid", "offline_access", PLAN_SCOPE),
        "expires_at": now + 3600,
        "earliest_refresh_at": now + 3240,
        "signed_in_at": now - 60,
        "refreshed_at": now - 60,
        "background_use_consented_at": now - 120,
    }
    return SignInRecord(**(fields | overrides))


def token_response(n: int, **extra: Any) -> httpx.Response:
    """The token endpoint's answer to a refresh: the *n*th access and refresh tokens,
    an hour long."""
    body = {
        "access_token": f"access-{n}",
        "refresh_token": f"refresh-{n}",
        "expires_in": 3600,
        "earliest_refresh_at": SIGNED_IN_AT + 3240,
        "scope": f"openid offline_access {PLAN_SCOPE}",
        **extra,
    }
    return httpx.Response(200, json=body)


type TokenReply = httpx.Response | Exception | Callable[[httpx.Request], Any]


class TokenEndpoint:
    """A fake token endpoint answering each POST with the next scripted reply."""

    def __init__(self, *replies: TokenReply) -> None:
        self.replies = list(replies)
        self.forms: list[dict[str, str]] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.forms.append(dict(httpx.QueryParams(request.content.decode())))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply) and not isinstance(reply, httpx.Response):
            reply = await reply(request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
