"""Provider ABC and dispatch — concrete providers own auth, retry, and SSE translation."""

from __future__ import annotations

import abc
import contextlib
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from printer.harnesses.custom.types import (
    Message,
    MessageStopEvent,
    ProviderErrorEvent,
    ProviderEvent,
    StreamResetEvent,
    TextDeltaEvent,
    ToolSchema,
    Usage,
    UsageEvent,
)
from printer.support.types import AgentHarnessType

if TYPE_CHECKING:
    from printer.harnesses.custom.openai_auth import OpenAIAuth


class AuthError(RuntimeError):
    """Raised when a provider rejects credentials and refresh failed."""


class ProviderError(RuntimeError):
    """Raised on non-recoverable provider failures (after retries exhausted)."""


@dataclass
class RequestTemplate:
    """Per-run stable state — provider-specific fields. Opaque from the runner."""


def new_cache_key() -> str:
    """A fresh conversation's cache-affinity key."""
    return uuid.uuid4().hex


class Provider[T: RequestTemplate](abc.ABC):
    """Abstract LLM provider — streaming, tool-conversion, costing."""

    harness_type: AgentHarnessType
    model: str
    effort: str
    # Tokens the model's context holds: compaction is measured against it.
    context_window: int
    # Whether runs bill API-key spend rather than a subscription's usage.
    billed: bool = False

    @abc.abstractmethod
    def prepare(
        self,
        *,
        system: str,
        tools: list[ToolSchema],
        native_tools: bool = True,
        cache_key: str | None = None,
    ) -> T:
        """Pre-build per-run wire state (tools, system blocks). Called once per run.

        *native_tools* offers the tools the provider runs itself (web search).
        *cache_key* names the conversation, so a continued one keeps its cache;
        a fresh key when None.
        """
        ...

    @abc.abstractmethod
    def stream(
        self,
        *,
        template: T,
        messages: list[Message],
    ) -> AsyncGenerator[ProviderEvent]:
        """Stream a single assistant turn as ``ProviderEvent``s.

        Implementations MUST emit a terminal ``MessageStopEvent`` or
        ``ProviderErrorEvent`` exactly once. Implementations MUST handle
        retries internally for transient errors (429/5xx/connection drops);
        only surface ``ProviderErrorEvent`` after retries are exhausted.

        Note: declared as a non-async function returning ``AsyncGenerator``
        because async generators have a different mypy signature than
        ``async def``-returning-iterator. Concrete implementations should be
        ``async def`` with ``yield`` statements — the type system treats
        these as compatible, and the generator type is what lets the runner
        ``aclose()`` an abandoned stream on a deadline interrupt.
        """
        ...

    @abc.abstractmethod
    def cost_estimate(self, usage: Usage) -> Decimal | None:
        """Estimated USD cost for the accumulated token usage on this model;
        ``None``, not $0, when the model's pricing isn't known."""
        ...

    @abc.abstractmethod
    async def summarize(
        self,
        *,
        system: str,
        user_text: str,
    ) -> tuple[str, Usage]:
        """Tool-free single-completion call for context compaction.

        Bypasses ``prepare()``/``stream()``. Returns ``(text, usage)``; raises
        ``ProviderError`` on terminal failure.
        """
        ...

    async def aclose(self) -> None:
        """Release provider-held resources (HTTP client, etc). Default: no-op."""
        return


async def drain_text_stream(
    stream: AsyncGenerator[ProviderEvent], *, context: str
) -> tuple[str, Usage]:
    """Drain a tool-free event stream into ``(text, usage)``.

    Accumulates usage across the stream; a ``StreamResetEvent`` (provider
    re-requesting the whole turn) resets both text and usage so the retried
    turn isn't double-counted. Raises ``ProviderError`` — prefixed with
    *context* — on a terminal error event.
    """
    text_parts: list[str] = []
    usage = Usage()
    # Closed on the way out, so the provider settles its request at once.
    async with contextlib.aclosing(stream) as events:
        async for event in events:
            if isinstance(event, StreamResetEvent):
                text_parts.clear()
                usage = Usage()
            elif isinstance(event, TextDeltaEvent):
                text_parts.append(event.delta)
            elif isinstance(event, UsageEvent):
                usage.add(event.usage)
            elif isinstance(event, ProviderErrorEvent):
                raise ProviderError(f"{context} ({event.kind}): {event.message}")
            elif isinstance(event, MessageStopEvent):
                break
    return "".join(text_parts), usage


def make_provider(
    harness_type: AgentHarnessType,
    model: str | None,
    effort: str | None,
    *,
    openai_auth: OpenAIAuth,
    native_web_search: bool = True,
) -> Provider[Any]:
    """The provider for a custom harness type."""
    match harness_type:
        case AgentHarnessType.CUSTOM_OPENAI:
            from printer.harnesses.custom.openai_provider import OpenAIResponsesProvider

            provider: Provider[Any] = OpenAIResponsesProvider(
                model=model, effort=effort, auth=openai_auth, native_web_search=native_web_search
            )
            return provider
        case _:
            msg = f"make_provider only supports custom_openai, got {harness_type}"
            raise ValueError(msg)
