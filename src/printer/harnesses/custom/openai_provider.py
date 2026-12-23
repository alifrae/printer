"""The custom harness's provider: OpenAI's Responses API, or any endpoint that implements it.

It signs requests through an injected :class:`OpenAIAuth` (a ChatGPT plan sign-in or an
API key), holds one lease per provider request across all its attempts, and turns the
API's errors into the runner's five kinds by their machine fields: a recognised code
decides whatever the HTTP status, and each source keeps its own default otherwise.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import secrets
from collections import Counter
from collections.abc import AsyncGenerator
from compression import zstd
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import structlog

from printer.config import OPENAI_API_BASE_URL
from printer.harnesses.custom._http import (
    BASE_BACKOFF_SECONDS,
    MAX_ATTEMPTS,
    MAX_AUTH_RETRIES,
    MAX_BACKOFF_SECONDS,
    TRANSIENT_HTTPX_EXCEPTIONS,
    agent_debug,
    json_or_none,
    maybe_dump_request,
    maybe_dump_response,
    read_error_body,
    redact,
    request_id,
)
from printer.harnesses.custom.openai_auth import (
    Lease,
    LoginNeededError,
    OpenAIAuth,
    PlanPausedError,
    TokenUnavailableError,
)
from printer.harnesses.custom.openai_record import MANAGE_USAGE_URL
from printer.harnesses.custom.provider import (
    AuthError,
    Provider,
    ProviderError,
    RequestTemplate,
    drain_text_stream,
    new_cache_key,
)
from printer.harnesses.custom.sse import iter_sse
from printer.harnesses.custom.types import (
    AssistantMessage,
    ContentBlock,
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
    TextStartEvent,
    TextStopEvent,
    ThinkingBlock,
    ThinkingDeltaEvent,
    ThinkingStartEvent,
    ThinkingStopEvent,
    ToolResultBlock,
    ToolResultChunk,
    ToolSchema,
    ToolUseBlock,
    ToolUseDeltaEvent,
    ToolUseStartEvent,
    ToolUseStopEvent,
    Usage,
    UsageEvent,
)
from printer.harnesses.models import OPENAI_WEB_SEARCH_TOOL, CycleReport
from printer.harnesses.openai_common import estimate_openai_cost, openai_web_search_text
from printer.mcp.middleware.submit_schema import wrap_output
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.backoff import backoff
from printer.support.model_config import (
    DEFAULT_CONTEXT_WINDOW,
    NO_REASONING_EFFORT,
    known_context_window,
    resolve_model,
)
from printer.support.retry import retry_after_seconds
from printer.support.types import AgentHarnessType, AgentRole

logger = structlog.get_logger()

# Bodies to these hosts go zstd-compressed: their gateway caps plain request bodies.
_ZSTD_HOSTS = frozenset({"api.openai.com"})

# ``external_web_access: true`` = live results.
_WEB_SEARCH_WIRE_TOOL: dict[str, Any] = {"type": "web_search", "external_web_access": True}

# The one namespace function tools go out in where the auth asks for it. It exists on
# the wire alone: a call comes back under its own name with the namespace beside it,
# and every replayed call names it again.
_TOOL_NAMESPACE = "tools"
_TOOL_NAMESPACE_DESCRIPTION = "Tools available in this run."

# The strict-mode subset verified live. Every request carries every tool, so one
# rejected strict schema fails every custom run — widen only with a live check.
# String-length bounds stay out deliberately: under strict decoding an over-long
# argument would be cut, not refused.
_STRICT_KEYWORDS = frozenset(
    {"type", "description", "properties", "required", "additionalProperties"}
)

# One-shot completions (web-fetch summarizer, content probe) carry no system prompt.
_FALLBACK_SYSTEM = "You are a helpful assistant."

# The endpoint check's round trip: the model calls this tool, then submits a cycle's
# report, as a run ends, quoting the code the tool's result carries, which no model
# can guess.
_CHECK_TOOL = ToolSchema(
    name="get_check_code",
    description="Returns the code for a connectivity check.",
    input_schema={
        "type": "object",
        "properties": {"check": {"type": "string"}},
        "required": ["check"],
        "additionalProperties": False,
    },
)
_CHECK_REPORT = ToolSchema(
    name=SUBMIT_FN_NAME,
    description="Submit your final structured output.",
    input_schema=wrap_output(CycleReport.model_json_schema()),
)
_CHECK_PROMPT = (
    'Call get_check_code with check set to "setup". Then call submit_output with the '
    "output's summary set to the code it returns, and nothing else."
)

# The answers a run can't read, named by the endpoint check.
NOT_A_STREAM = (
    "answered with one JSON body, not an event stream: custom_openai needs the Responses "
    "API's streaming (stream: true)"
)
FINAL_ONLY = (
    "streamed its output only in the final response.completed event: custom_openai reads "
    "each item from its response.output_item.done event"
)

VALID_EFFORTS: frozenset[str] = frozenset(
    {NO_REASONING_EFFORT, "low", "medium", "high", "max", "minimal", "xhigh", "ultra"}
)


def wire_effort(effort: str, base_url: str) -> str | None:
    """The reasoning effort a request to *base_url* sends for a Printer effort name, or
    None to send no reasoning field.

    ``ultra`` is a Codex CLI mode (max reasoning plus automatic task delegation),
    not a wire value — the Responses API rejects it, so it lands as ``max`` here.
    ``none`` is OpenAI's own effort on its endpoint; elsewhere it leaves the field out,
    which servers need for a model that can't reason.
    """
    if effort not in VALID_EFFORTS:
        msg = f"Invalid effort {effort!r}, must be one of {sorted(VALID_EFFORTS)}"
        raise ValueError(msg)
    if effort == NO_REASONING_EFFORT and base_url != OPENAI_API_BASE_URL:
        return None
    return "max" if effort == "ultra" else effort


def catalog_gap(catalog: dict[str, list[str] | None], model: str, effort: str | None) -> str | None:
    """Why *catalog* doesn't offer *model* at the wire *effort*, or None when it does,
    including when it lists no efforts for it or no effort is sent."""
    if model not in catalog:
        return "isn't listed"
    efforts = catalog[model]
    if effort is None or efforts is None or effort in efforts:
        return None
    return f"doesn't offer effort {effort} (it lists {', '.join(efforts)})"


# ── Classifier ──────────────────────────────────────────────────────────────

type ErrorKind = Literal["auth", "rate_limit", "transient", "client_error", "other"]
# cap: the plan's usage limit (pauses every request); retry: bounded retry in
# process; renew: refresh the credential, then retry; final: surface as is.
type Handling = Literal["cap", "retry", "renew", "final"]
type ErrorSource = Literal["http", "failed", "error"]


@dataclass(frozen=True)
class Verdict:
    kind: ErrorKind
    handling: Handling


# The ChatGPT backend has sent the second under 429, 500 and 503 alike.
_CAP_CODES = frozenset({"subscription_sharing_usage_limit_exceeded", "usage_limit_reached"})
# The plan doesn't include what was asked, which can be one model: no retry clears
# it, and it limits this run rather than pausing the whole plan.
_RUN_LIMIT_CODES = frozenset({"usage_not_included"})
# Billing stops on an API key: checked before the generic rate-limit rule.
_BILLING_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }
)
_AUTH_CODES = frozenset(
    {
        "subscription_sharing_user_not_eligible",
        "subscription_sharing_route_not_supported",
        "chatpass_v2_scope_not_authorized",
        "chatpass_v2_invalid_authorization_context",
    }
)
_RENEW_CODES = frozenset(
    {"subscription_sharing_invalid_user", "token_expired", "invalid_token", "invalid_api_key"}
)
_RATE_LIMIT_CODES = frozenset({"rate_limit_exceeded", "slow_down"})
_TRANSIENT_CODES = frozenset(
    {
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        "server_error",
        "server_is_overloaded",
        # The turn ran past a server-side bound: a fresh attempt usually fits.
        "reasoning_deadline_exceeded",
        "max_messages",
    }
)
_CLIENT_CODES = frozenset(
    {
        "subscription_sharing_unsupported_capability",
        "model_not_found",
        "misalignment_policy_violation",
    }
)


def classify(
    source: ErrorSource, status: int | None, code: str | None, type_: str | None
) -> Verdict:
    """The kind and handling of one API error, from its machine fields only. A
    recognised code or type decides whatever the HTTP status; otherwise each source
    keeps its default. A renewal an API key can't make ends as ``auth``."""
    renew = Verdict("auth", "renew")
    # Usage names can arrive as the type alone, which is where the Codex CLI reads them.
    if code in _CAP_CODES or type_ in _CAP_CODES:
        return Verdict("rate_limit", "cap")
    if code in _RUN_LIMIT_CODES or type_ in _RUN_LIMIT_CODES:
        return Verdict("rate_limit", "final")
    if code in _BILLING_CODES or code in _AUTH_CODES or type_ == "insufficient_quota":
        return Verdict("auth", "final")
    if code in _RENEW_CODES or type_ == "authentication_error":
        return renew
    if code in _RATE_LIMIT_CODES or type_ == "rate_limit_error":
        return Verdict("rate_limit", "retry")
    if code in _TRANSIENT_CODES or type_ in ("server_error", "service_unavailable_error"):
        return Verdict("transient", "retry")
    if code in _CLIENT_CODES:
        return Verdict("client_error", "final")
    match source:
        case "failed":
            return Verdict("other", "final")
        case "error":
            return Verdict("transient", "retry")
        case "http":
            if status == 401:
                return renew
            if status == 429:
                return Verdict("rate_limit", "retry")
            if status is not None and (status >= 500 or status in (408, 425)):
                return Verdict("transient", "retry")
            if status == 403:
                return Verdict("auth", "final")
            return Verdict("client_error", "final")
        case _:
            raise ValueError(f"Unknown error source: {source!r}")


@dataclass(frozen=True)
class ApiError:
    """An error's machine fields and its message, from any of the three sources."""

    code: str | None = None
    type: str | None = None
    param: str | None = None
    message: str = ""

    @classmethod
    def from_object(cls, obj: object, *, flat: bool = False) -> ApiError:
        """Fields of ``{"error": {...}}`` (an HTTP body, a nested ``error`` event, a
        ``response.failed``'s response), or of the event itself when *flat*."""
        err = obj.get("error") if isinstance(obj, dict) else None
        if not isinstance(err, dict):
            if not (flat and isinstance(obj, dict)):
                return cls()
            # The flat error event: its own type field is the event name.
            return cls(
                code=_opt_str(obj.get("code")),
                param=_opt_str(obj.get("param")),
                message=str(obj.get("message") or ""),
            )
        return cls(
            code=_opt_str(err.get("code")),
            type=_opt_str(err.get("type")),
            param=_opt_str(err.get("param")),
            message=str(err.get("message") or ""),
        )

    def describe(self, where: str) -> str:
        """The error for a run's record: where it came from and its code, when it has
        one, then its message."""
        label = self.code or self.type
        if not label:
            return self.message or where
        detail = f"{where} {label}" + (f" (param {self.param})" if self.param else "")
        return f"{detail}: {self.message}" if self.message else detail


def _opt_str(value: object) -> str | None:
    return str(value) if value else None


# ── Provider ────────────────────────────────────────────────────────────────


@dataclass
class _ResponsesTemplate(RequestTemplate):
    system: str
    # Function tools (in their namespace where the auth asks), then hosted web search
    # when offered.
    tools: list[dict[str, Any]]
    # None: the request sends no reasoning field.
    effort: str | None
    # One conversation's cache affinity: sent as prompt_cache_key and session-id.
    cache_key: str


@dataclass(frozen=True)
class _InbandError:
    """An error event inside a 200 stream, before the retry loop decides on it."""

    verdict: Verdict
    error: ApiError
    source: ErrorSource


@dataclass
class _StreamState:
    """Per-stream accumulators keyed by output item index."""

    item_types: dict[int, str] = field(default_factory=dict)
    tool_ids: dict[int, str] = field(default_factory=dict)
    tool_args_streamed: set[int] = field(default_factory=set)
    text_streamed: set[int] = field(default_factory=set)
    text_open: bool = False
    thinking_open: bool = False
    refusal_chunks: list[str] = field(default_factory=list)
    saw_function_call: bool = False


class OpenAIResponsesProvider(Provider[_ResponsesTemplate]):
    harness_type = AgentHarnessType.CUSTOM_OPENAI

    def __init__(
        self,
        model: str | None = None,
        effort: str | None = None,
        *,
        auth: OpenAIAuth,
        native_web_search: bool = True,
    ) -> None:
        if model is None or effort is None:
            default_model, default_effort = resolve_model(
                AgentRole.AGENT, AgentHarnessType.CUSTOM_OPENAI
            )
            model, effort = model or default_model, effort or default_effort
        self.model = model
        self.effort = effort
        self._wire_effort = wire_effort(effort, auth.base_url)
        self.context_window = resolve_context_window(model, auth.base_url, auth.context_window)
        self._auth = auth
        self.billed = auth.billed
        self._web_search = auth.web_search and native_web_search
        self._namespace = _TOOL_NAMESPACE if auth.namespaced_tools else None
        self._url = f"{auth.base_url}/responses"
        self._compress = urlsplit(auth.base_url).hostname in _ZSTD_HOSTS
        self._log = logger.bind(component="openai_provider", model=model)
        self._client: httpx.AsyncClient | None = None

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ── Provider interface ──────────────────────────────────────────────

    def prepare(
        self,
        *,
        system: str,
        tools: list[ToolSchema],
        native_tools: bool = True,
        cache_key: str | None = None,
    ) -> _ResponsesTemplate:
        wire_tools = self.convert_tools(tools)
        if self._web_search and native_tools:
            wire_tools.append(_WEB_SEARCH_WIRE_TOOL)
        return _ResponsesTemplate(
            system=system or _FALLBACK_SYSTEM,
            tools=wire_tools,
            effort=self._wire_effort,
            cache_key=cache_key or new_cache_key(),
        )

    async def stream(
        self,
        *,
        template: _ResponsesTemplate,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        body = self._body(
            system=template.system,
            items=self._messages_to_wire(messages),
            tools=template.tools,
            effort=template.effort,
            cache_key=template.cache_key,
        )
        async with contextlib.aclosing(self._request(body)) as events:
            async for event in events:
                yield event

    def convert_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        # Strict only where the schema already qualifies as written; ``false``
        # elsewhere, the API's reading of ``null`` — no schema is rewritten to fit.
        functions = [
            {
                "type": "function",
                "name": _sanitize_tool_name(t.name),
                "description": t.description,
                "parameters": t.input_schema,
                "strict": _strict_compatible(t.input_schema),
            }
            for t in tools
        ]
        if self._namespace is None or not functions:
            return functions
        return [
            {
                "type": "namespace",
                "name": self._namespace,
                "description": _TOOL_NAMESPACE_DESCRIPTION,
                "tools": functions,
            }
        ]

    async def catalog(self) -> dict[str, list[str] | None]:
        """The endpoint's models, each with its listed efforts (None when unlisted)."""
        try:
            async with self._auth.admit() as lease:
                token = await lease.bearer()
                resp = await self._http().get(
                    f"{self._auth.base_url}/models",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                        "User-Agent": self._auth.user_agent,
                    },
                )
        except LoginNeededError as e:
            raise AuthError(str(e)) from None
        except (PlanPausedError, TokenUnavailableError) as e:
            raise ProviderError(str(e)) from None
        if resp.status_code == 401:
            raise AuthError(f"{self._auth.base_url}/models refused the credentials (HTTP 401)")
        if resp.status_code != 200:
            raise ProviderError(f"{self._auth.base_url}/models: HTTP {resp.status_code}")
        payload = resp.json()
        models = payload.get("data") or payload.get("models") or []
        out: dict[str, list[str] | None] = {}
        for m in models:
            levels = m.get("supported_reasoning_levels")
            out[str(m.get("id") or m.get("slug"))] = (
                None
                if levels is None
                else [str(lv.get("effort") if isinstance(lv, dict) else lv) for lv in levels]
            )
        return out

    async def summarize(
        self,
        *,
        system: str,
        user_text: str,
    ) -> tuple[str, Usage]:
        """Tool-free single-completion call for compaction. No web_search."""
        body = self._body(
            system=system,
            items=[{"type": "message", "role": "user", "content": user_text}],
            tools=[],
            # "low" rather than "minimal": every reasoning model accepts it.
            effort=None if self._wire_effort is None else "low",
            cache_key=new_cache_key(),
            # Nothing continues from a summary.
            replay_reasoning=False,
        )
        return await drain_text_stream(self._request(body), context="OpenAI summarize")

    def cost_estimate(self, usage: Usage) -> Decimal | None:
        return estimate_openai_cost(
            self.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cache_read_input_tokens,
        )

    # ── Request construction ────────────────────────────────────────────

    def _headers(self, token: str, cache_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": self._auth.user_agent,
            # Routes a conversation's turns to one cache: without it, almost no hits.
            "session-id": cache_key,
        }

    def _body(
        self,
        *,
        system: str,
        items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        effort: str | None,
        cache_key: str,
        replay_reasoning: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            # The system prompt as the first input item, not top-level instructions:
            # from GPT-6.2 the API appends instructions after the input and bills
            # them uncached on every turn, even on a cache hit.
            "input": [_developer_message(system), *items],
            "stream": True,
            "store": False,
            "prompt_cache_key": cache_key,
            "text": {"verbosity": "low"},
        }
        if effort is not None:
            body["reasoning"] = {"effort": effort, "summary": "auto"}
            if replay_reasoning:
                # The encrypted reasoning a later turn replays, as nothing is stored.
                body["include"] = ["reasoning.encrypted_content"]
        if tools:
            body |= {"tools": tools, "tool_choice": "auto", "parallel_tool_calls": True}
        return body

    def _encode(self, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        if self._compress:
            return zstd.compress(raw), {"Content-Encoding": "zstd"}
        return raw, {}

    def _messages_to_wire(self, messages: list[Message]) -> list[dict[str, Any]]:
        # Responses API takes a flat item list, not role-grouped messages.
        out: list[dict[str, Any]] = []
        for msg in messages:
            for block in msg.content:
                wire = self._block_to_wire(msg.role, block)
                if wire is not None:
                    out.append(wire)
        return out

    def _block_to_wire(self, role: str, block: ContentBlock) -> dict[str, Any] | None:
        match block:
            case TextBlock():
                if not block.text:
                    return None
                item: dict[str, Any] = {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": block.text}]
                    if role == "user"
                    else [{"type": "output_text", "text": block.text}],
                }
                if block.phase:
                    item["phase"] = block.phase
                return item
            case ThinkingBlock():
                # Replay encrypted reasoning so the model keeps its thought chain across turns.
                if not block.encrypted_content:
                    return None
                summary: list[dict[str, str]] = (
                    [{"type": "summary_text", "text": block.thinking}] if block.thinking else []
                )
                return {
                    "type": "reasoning",
                    "summary": summary,
                    "encrypted_content": block.encrypted_content,
                }
            case ToolUseBlock():
                call = {
                    "type": "function_call",
                    "call_id": block.id,
                    "name": _sanitize_tool_name(block.name),
                    "arguments": json.dumps(block.input, default=str),
                }
                if self._namespace is not None:
                    call["namespace"] = self._namespace
                return call
            case ToolResultBlock():
                return {
                    "type": "function_call_output",
                    "call_id": block.tool_use_id,
                    "output": (
                        block.content
                        if isinstance(block.content, str)
                        else [_wire_chunk(c) for c in block.content]
                    ),
                }
            case ServerToolBlock():
                # web_search_call — round-trip verbatim.
                return block.raw or None
            case _:
                raise ValueError(f"Unknown content block type: {type(block).__name__}")

    # ── Streaming with retry ────────────────────────────────────────────

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, read=300.0), follow_redirects=False
            )
        return self._client

    async def _request(self, body: dict[str, Any]) -> AsyncGenerator[ProviderEvent]:
        """One provider request: one lease across every attempt."""
        try:
            async with (
                self._auth.admit() as lease,
                contextlib.aclosing(self._attempts(body, lease)) as events,
            ):
                async for event in events:
                    yield event
        except PlanPausedError as e:
            yield ProviderErrorEvent(
                kind="rate_limit",
                message=f"{e} (manage usage: {MANAGE_USAGE_URL})",
                retry_after_s=e.retry_after,
            )
        except LoginNeededError as e:
            yield ProviderErrorEvent(kind="auth", message=str(e))

    async def _attempts(self, body: dict[str, Any], lease: Lease) -> AsyncGenerator[ProviderEvent]:
        attempts = 0
        auth_attempts = 0
        # Persists across retries: once we've yielded, restarting would dup deltas.
        yielded_any = False
        content, encoding = self._encode(body)
        client = self._http()
        rid: str | None = None

        while True:
            attempts += 1
            try:
                token = await lease.bearer()
            except LoginNeededError as e:
                final = ProviderErrorEvent(kind="auth", message=str(e))
                break
            except TokenUnavailableError as e:
                final = ProviderErrorEvent(kind="transient", message=str(e))
                break
            headers = self._headers(token, body["prompt_cache_key"]) | encoding
            maybe_dump_request("openai", body, headers)
            failure: _InbandError | None = None
            retry_after: float | None = None
            try:
                async with client.stream(
                    "POST", self._url, content=content, headers=headers
                ) as resp:
                    rid = request_id(resp)
                    # Only a 200 is a stream: a redirect, never followed, is an error too.
                    if resp.status_code != 200:
                        error = ApiError.from_object(json_or_none(await read_error_body(resp)))
                        if not error.message:
                            error = replace(error, message=f"HTTP {resp.status_code}")
                        verdict = classify("http", resp.status_code, error.code, error.type)
                        failure = _InbandError(verdict, error, "http")
                        retry_after = retry_after_seconds(resp.headers)
                    else:
                        async with contextlib.aclosing(self._translate_stream(resp)) as events:
                            async for ev in events:
                                if isinstance(ev, _InbandError):
                                    failure = ev
                                    break
                                if isinstance(ev, MessageStopEvent):
                                    # Before the consumer sees the end: it may stop reading.
                                    lease.completed()
                                    yield ev
                                    return
                                yield ev
                                yielded_any = True
                        if failure is None:
                            failure = _InbandError(
                                Verdict("transient", "retry"),
                                ApiError(message="stream closed without response.completed"),
                                "error",
                            )
            except TRANSIENT_HTTPX_EXCEPTIONS as e:
                failure = _InbandError(
                    Verdict("transient", "retry"),
                    ApiError(message=f"{type(e).__name__}: {e}"),
                    "http",
                )

            verdict, error = failure.verdict, failure.error
            self._log.info(
                "openai_request_error",
                source=failure.source,
                err_code=error.code,
                err_type=error.type,
                kind=verdict.kind,
                handling=verdict.handling,
                attempt=attempts,
                request_id=rid,
            )
            described = redact(error.describe(_WHERE[failure.source]), token)
            rate_retry_after = retry_after if verdict.kind == "rate_limit" else None
            match verdict.handling:
                case "cap":
                    # Before the consumer sees the error: it may stop reading there.
                    lease.capped(request_id=rid)
                    final = ProviderErrorEvent(
                        kind="rate_limit",
                        message=f"ChatGPT usage limit reached (manage usage: {MANAGE_USAGE_URL})",
                    )
                    break
                case "final":
                    final = ProviderErrorEvent(
                        kind=verdict.kind, message=described, retry_after_s=rate_retry_after
                    )
                    break
                case "renew":
                    auth_attempts += 1
                    if auth_attempts > MAX_AUTH_RETRIES:
                        final = ProviderErrorEvent(
                            kind="auth", message=f"credentials kept being refused: {described}"
                        )
                        break
                    try:
                        renewed = await lease.renew_after_401(token)
                    except TokenUnavailableError as e:
                        final = ProviderErrorEvent(kind="transient", message=str(e))
                        break
                    if not renewed:
                        final = ProviderErrorEvent(kind="auth", message=described)
                        break
                case "retry":
                    # A long rate-limit wait belongs to the orchestrator: sleeping it
                    # here would outlast the cycle's timeout.
                    long_wait = (
                        verdict.kind == "rate_limit"
                        and retry_after is not None
                        and retry_after > MAX_BACKOFF_SECONDS
                    )
                    if long_wait or attempts >= MAX_ATTEMPTS:
                        final = ProviderErrorEvent(
                            kind=verdict.kind, message=described, retry_after_s=rate_retry_after
                        )
                        break
                    wait = min(
                        retry_after
                        or backoff(
                            attempts,
                            base_seconds=BASE_BACKOFF_SECONDS,
                            max_seconds=MAX_BACKOFF_SECONDS,
                        ),
                        MAX_BACKOFF_SECONDS,
                    )
                    self._log.warning(
                        "openai_retry", kind=verdict.kind, attempt=attempts, backoff_s=wait
                    )
                    await asyncio.sleep(wait)
                case _:
                    raise ValueError(f"Unknown handling: {verdict.handling!r}")
            if yielded_any:
                # Discard the partial turn and re-request it whole.
                yield StreamResetEvent()
                yielded_any = False
        yield final

    # ── SSE → ProviderEvent ─────────────────────────────────────────────

    async def _translate_stream(
        self, resp: httpx.Response
    ) -> AsyncGenerator[ProviderEvent | _InbandError]:
        """Translate Responses SSE events into ProviderEvents. Items finish on
        ``output_item.done``: a terminal response's own output list is often empty."""
        state = _StreamState()
        # Kept only for a debug dump: a stream can run to thousands of deltas.
        seen: list[tuple[str, Any]] | None = [] if agent_debug() else None
        try:
            async for event_name, data in iter_sse(resp):
                if not isinstance(data, dict):
                    continue
                if seen is not None:
                    seen.append((event_name, data))
                etype = str(data.get("type", event_name))
                for ev in self._translate_event(etype, data, state):
                    yield ev
                    if isinstance(ev, MessageStopEvent | _InbandError):
                        return
        finally:
            if seen is not None:
                maybe_dump_response("openai", seen)

    def _translate_event(
        self, etype: str, data: dict[str, Any], state: _StreamState
    ) -> list[ProviderEvent | _InbandError]:
        out: list[ProviderEvent | _InbandError] = []
        index = int(data.get("output_index", 0))
        match etype:
            case "response.output_item.added":
                item = data.get("item", {})
                item_type = str(item.get("type", ""))
                state.item_types[index] = item_type
                if item_type == "function_call" and item.get("call_id"):
                    state.tool_ids[index] = str(item["call_id"])
                    out.append(
                        ToolUseStartEvent(
                            tool_id=state.tool_ids[index], name=str(item.get("name", ""))
                        )
                    )
                elif item_type == "reasoning":
                    state.thinking_open = True
                    out.append(ThinkingStartEvent())
            case "response.content_part.added":
                part = data.get("part", {})
                # Reasoning items can carry generic "text" parts — only open for messages.
                if (
                    state.item_types.get(index) == "message"
                    and part.get("type") in ("output_text", "text")
                    and not state.text_open
                ):
                    state.text_open = True
                    out.append(TextStartEvent())
            case "response.output_text.delta":
                if delta := str(data.get("delta", "")):
                    state.text_streamed.add(index)
                    if not state.text_open:
                        state.text_open = True
                        out.append(TextStartEvent())
                    out.append(TextDeltaEvent(delta=delta))
            case "response.refusal.delta":
                if chunk := str(data.get("delta", "")):
                    state.refusal_chunks.append(chunk)
            case "response.refusal.done":
                # Prefer the done event's full refusal field; fall back to joined deltas.
                refusal_text = str(data.get("refusal", "")) or "".join(state.refusal_chunks)
                if state.text_open:
                    state.text_open = False
                    out.append(TextStopEvent())
                if refusal_text:
                    out += [TextStartEvent(), TextDeltaEvent(delta=refusal_text), TextStopEvent()]
                out += [UsageEvent(usage=Usage()), MessageStopEvent(stop_reason=StopReason.REFUSAL)]
            case "response.reasoning_summary_text.delta":
                if delta := str(data.get("delta", "")):
                    if not state.thinking_open:
                        state.thinking_open = True
                        out.append(ThinkingStartEvent())
                    out.append(ThinkingDeltaEvent(delta=delta))
            case "response.function_call_arguments.delta":
                tool_id = state.tool_ids.get(index, "")
                if tool_id and (fragment := str(data.get("delta", ""))):
                    state.tool_args_streamed.add(index)
                    out.append(ToolUseDeltaEvent(tool_id=tool_id, json_fragment=fragment))
            case "response.output_item.done":
                out += self._item_done(index, data.get("item", {}), state)
            case "response.completed":
                response = _response_body(data)
                self._record_reasoning_removals(response)
                stop = StopReason.TOOL_USE if state.saw_function_call else StopReason.END_TURN
                out += [
                    UsageEvent(usage=_response_usage(response)),
                    MessageStopEvent(stop_reason=stop),
                ]
            case "response.incomplete":
                response = _response_body(data)
                self._record_reasoning_removals(response)
                reason = _incomplete_reason(response)
                match reason:
                    case "max_output_tokens":
                        stop_reason = StopReason.MAX_TOKENS
                    case "content_filter":
                        stop_reason = StopReason.REFUSAL
                    case _:
                        # Any other reason keeps the whole-turn retry.
                        return [
                            _InbandError(
                                Verdict("transient", "retry"),
                                ApiError(message=f"response incomplete ({reason or 'unknown'})"),
                                "failed",
                            )
                        ]
                out += [
                    UsageEvent(usage=_response_usage(response)),
                    MessageStopEvent(stop_reason=stop_reason),
                ]
            case "response.failed":
                error = ApiError.from_object(data.get("response"))
                verdict = classify("failed", None, error.code, error.type)
                out.append(_InbandError(verdict, error, "failed"))
            case "error":
                error = ApiError.from_object(data, flat=True)
                verdict = classify("error", None, error.code, error.type)
                out.append(_InbandError(verdict, error, "error"))
            case _:
                # Lifecycle and done-markers carry nothing the items don't.
                pass
        return out

    def _item_done(
        self, index: int, item: object, state: _StreamState
    ) -> list[ProviderEvent | _InbandError]:
        if not isinstance(item, dict):
            return []
        out: list[ProviderEvent | _InbandError] = []
        match state.item_types.get(index) or str(item.get("type", "")):
            case "reasoning":
                # Present iff ``include: ["reasoning.encrypted_content"]`` is set.
                if encrypted := str(item.get("encrypted_content") or ""):
                    if not state.thinking_open:
                        state.thinking_open = True
                        out.append(ThinkingStartEvent())
                    out.append(ThinkingDeltaEvent(delta="", encrypted_content=encrypted))
                if state.thinking_open:
                    state.thinking_open = False
                    out.append(ThinkingStopEvent())
            case "message":
                if index not in state.text_streamed and (text := _message_text(item)):
                    if not state.text_open:
                        state.text_open = True
                        out.append(TextStartEvent())
                    out.append(TextDeltaEvent(delta=text))
                if state.text_open:
                    state.text_open = False
                    phase = item.get("phase")
                    out.append(TextStopEvent(phase=str(phase) if phase else None))
            case "function_call":
                state.saw_function_call = True
                tool_id = state.tool_ids.get(index) or str(item.get("call_id", ""))
                if index not in state.tool_ids:
                    state.tool_ids[index] = tool_id
                    out.append(ToolUseStartEvent(tool_id=tool_id, name=str(item.get("name", ""))))
                if index not in state.tool_args_streamed and (
                    args := str(item.get("arguments") or "")
                ):
                    out.append(ToolUseDeltaEvent(tool_id=tool_id, json_fragment=args))
                out.append(ToolUseStopEvent(tool_id=tool_id))
            case "web_search_call":
                # Results reach the model server-side; the call round-trips verbatim.
                call, result = openai_web_search_text(item, "OpenAI")
                out.append(
                    ServerToolCallEvent(
                        tool_id=str(item.get("id", "")),
                        tool_name=OPENAI_WEB_SEARCH_TOOL,
                        input_summary=call,
                        result_summary=result,
                        raw_blocks=[item],
                    )
                )
            case _:
                pass
        return out

    def _record_reasoning_removals(self, response: dict[str, Any]) -> None:
        """Warn when the server dropped replayed reasoning from this response's input
        for any reason but a turn boundary."""
        transformations = response.get("input_transformations")
        reasons = Counter(
            str(t.get("reason") or "unknown")
            for t in (transformations if isinstance(transformations, list) else [])
            if isinstance(t, dict) and t.get("type") == "reasoning" and t.get("action") == "removed"
        )
        # A turn boundary is the API pruning earlier turns' reasoning; any other
        # reason means replayed reasoning the model never saw.
        if reasons.keys() - {"turn_boundary"}:
            self._log.warning(
                "openai_reasoning_removed", count=reasons.total(), reasons=dict(reasons)
            )


class ProbeProvider(OpenAIResponsesProvider):
    """A run's provider for the endpoint check, with its ``round_trip``. Its requests are
    a run's; it also keeps what the endpoint answered that a run doesn't report, and ends
    a request at once on a stream a run can't read, with the reason (``NOT_A_STREAM``,
    ``FINAL_ONLY``)."""

    # The last refused /responses request's HTTP status and error fields.
    status: int | None = None
    error: ApiError = ApiError()
    # The reason a stream couldn't be read, when one couldn't.
    unreadable: str | None = None
    # Each completed response's usage object, None where it had none.
    usages: tuple[object, ...] = ()
    # Whether the stream being read has sent an output_item.done event.
    _saw_item_done: bool = False

    async def round_trip(self) -> list[AssistantMessage]:
        """A tool call, then the final report, in requests shaped as a run's: the model
        calls a tool, then submits a cycle report quoting the tool's result. Returns its
        two turns."""
        template = self.prepare(
            system="You are running a connectivity check.", tools=[_CHECK_TOOL, _CHECK_REPORT]
        )
        messages: list[Message] = [Message(role="user", content=[TextBlock(text=_CHECK_PROMPT)])]
        turn = await self._check_turn(template, messages)
        if _CHECK_TOOL.name not in {call.name for call in turn.tool_calls()}:
            raise ProviderError(
                f"{self.model} answered without calling the check's tool: runs need function "
                f"calling from the model and from {self._auth.base_url}"
            )
        code = f"{secrets.randbelow(1_000_000):06d}"
        results: list[ContentBlock] = [
            ToolResultBlock(tool_use_id=call.id, content=f"The code is {code}.")
            for call in turn.tool_calls()
        ]
        messages += [turn, Message(role="user", content=results)]
        reply = await self._check_turn(template, messages)
        reports = [json.dumps(c.input) for c in reply.tool_calls() if c.name == SUBMIT_FN_NAME]
        if not any(code in report for report in reports):
            raise ProviderError(
                f"{self.model} didn't submit its report with the code from the tool's result: "
                f"{(reports[0] if reports else reply.text_only())[:200]!r}"
            )
        return [turn, reply]

    async def _check_turn(
        self, template: _ResponsesTemplate, messages: list[Message]
    ) -> AssistantMessage:
        """One round-trip turn, assembled as a run assembles it."""
        turn = AssistantMessage()
        stream = self.stream(template=template, messages=messages)
        async with contextlib.aclosing(stream) as events:
            async for event in events:
                if isinstance(event, StreamResetEvent):
                    turn = AssistantMessage()
                elif isinstance(event, ProviderErrorEvent):
                    error = AuthError if event.kind == "auth" else ProviderError
                    raise error(f"check request failed ({event.kind}): {event.message}")
                elif isinstance(event, MessageStopEvent):
                    return turn
                else:
                    turn.apply(event)
        raise ProviderError("check request ended without a response")

    def _http(self) -> httpx.AsyncClient:
        client = super()._http()
        client.event_hooks = {"response": [self._note_refusal]}
        return client

    async def _note_refusal(self, resp: httpx.Response) -> None:
        if resp.status_code != 200 and resp.url.path.endswith("/responses"):
            self.status = resp.status_code
            body = (await resp.aread()).decode(errors="replace")
            self.error = ApiError.from_object(json_or_none(body))

    async def _translate_stream(
        self, resp: httpx.Response
    ) -> AsyncGenerator[ProviderEvent | _InbandError]:
        if resp.headers.get("content-type", "").startswith("application/json"):
            yield self._unreadable(NOT_A_STREAM)
            return
        self._saw_item_done = False
        async with contextlib.aclosing(super()._translate_stream(resp)) as events:
            async for event in events:
                yield event

    def _translate_event(
        self, etype: str, data: dict[str, Any], state: _StreamState
    ) -> list[ProviderEvent | _InbandError]:
        if etype == "response.output_item.done":
            self._saw_item_done = True
        elif etype == "response.completed":
            response = _response_body(data)
            self.usages += (response.get("usage"),)
            if response.get("output") and not self._saw_item_done:
                return [self._unreadable(FINAL_ONLY)]
        return super()._translate_event(etype, data, state)

    def _unreadable(self, reason: str) -> _InbandError:
        self.unreadable = reason
        return _InbandError(Verdict("client_error", "final"), ApiError(message=reason), "error")


# ── Helpers ─────────────────────────────────────────────────────────────────


def resolve_context_window(model: str, base_url: str, configured: int | None) -> int:
    """*configured* (``CUSTOM_OPENAI__CONTEXT_WINDOW``) when set, else the table's window
    for *model*, else the 200k guess on OpenAI's endpoint alone. Elsewhere an unknown
    model raises ``ValueError``: compaction measured against a guess would start too late."""
    if configured is not None:
        return configured
    if (known := known_context_window(model)) is not None:
        return known
    if base_url != OPENAI_API_BASE_URL:
        msg = (
            f"No context window is known for {model} at {base_url}: set "
            "CUSTOM_OPENAI__CONTEXT_WINDOW to the window the server gives it, in tokens"
        )
        raise ValueError(msg)
    return DEFAULT_CONTEXT_WINDOW


def _developer_message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": text}],
    }


_WHERE: dict[ErrorSource, str] = {
    "http": "HTTP error",
    "failed": "response.failed",
    "error": "stream error",
}


def _message_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    return "".join(
        str(part.get("text") or "")
        for part in (content if isinstance(content, list) else [])
        if isinstance(part, dict) and part.get("type") in ("output_text", "text")
    )


def _response_body(data: dict[str, Any]) -> dict[str, Any]:
    """A terminal event's ``response`` object; empty when it carries none."""
    response = data.get("response")
    return response if isinstance(response, dict) else {}


def _response_usage(response: dict[str, Any]) -> Usage:
    usage = response.get("usage", {})
    if not isinstance(usage, dict):
        return Usage()
    details = usage.get("input_tokens_details") or {}
    return Usage(
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        cache_read_input_tokens=int(details.get("cached_tokens") or 0),
        cache_creation_input_tokens=int(details.get("cache_write_tokens") or 0),
    )


def _incomplete_reason(response: dict[str, Any]) -> str | None:
    details = response.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    return str(reason) if reason else None


def _strict_compatible(schema: dict[str, Any]) -> bool:
    """True when *schema* already meets OpenAI strict mode as written: a root
    object, every object closed and fully required, only supported keywords."""
    return schema.get("type") == "object" and _strict_node(schema)


def _strict_node(node: object) -> bool:
    if not isinstance(node, dict) or not node.keys() <= _STRICT_KEYWORDS:
        return False
    if node.get("type") != "object" and "properties" not in node:
        return True
    properties = node.get("properties", {})
    return (
        isinstance(properties, dict)
        and node.get("additionalProperties") is False
        and set(node.get("required", [])) == set(properties)
        and all(_strict_node(p) for p in properties.values())
    )


_TOOL_NAME_INVALID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _sanitize_tool_name(name: str) -> str:
    """OpenAI requires tool names to match ``^[a-zA-Z0-9_-]{1,64}$``."""
    return _TOOL_NAME_INVALID_RE.sub("_", name)[:64]


def _wire_chunk(chunk: ToolResultChunk) -> dict[str, Any]:
    match chunk:
        case TextChunk():
            return {"type": "input_text", "text": chunk.text}
        case ImageChunk():
            return {
                "type": "input_image",
                "image_url": f"data:{chunk.media_type};base64,{chunk.data}",
            }
        case _:
            raise ValueError(f"Unknown ToolResultChunk: {type(chunk).__name__}")
