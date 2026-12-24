"""Run-context registry mapping bearer tokens to per-run MCP context."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypedDict

from pydantic import BaseModel

from printer.config import RiskLimits, Settings
from printer.mcp.fetch_cache import FetchCache
from printer.mcp.notices import RunNotices
from printer.support.model_config import RoleConfig, resolved_agent_model
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking._runs import BudgetMetrics

if TYPE_CHECKING:
    from printer.agents.sleep.watcher_spec import WatcherSpec
    from printer.agents.subagents.spec import SubagentSpec
    from printer.core.strategy import Strategy
    from printer.harnesses.base import AgentHarness

MCP_SERVER_NAME = "trading"
"""Canonical MCP server name used in configs, tool prefixes, and auth."""

MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"
"""What the Claude harness prefixes the trading server's tool names with."""

# An allowlist that matches no tool — an empty one would leave every tool visible.
NO_TOOLS: tuple[str, ...] = ("^$",)


class ToolMeta(NamedTuple):
    """Lightweight metadata for a registered MCP tool.

    ``tags`` includes both explicit registration tags and the synthetic
    ``readonly`` tag (added at registration in ``server.py`` for
    non-role-restricted readonly tools — powers broad subagent allowlists).
    ``read_only_hint`` carries the raw annotation, which read-only runs and the
    tool budget key on, role-restricted readonly tools included.
    """

    tags: frozenset[str]
    read_only_hint: bool


@dataclass(frozen=True, slots=True)
class HarnessTask:
    """Background work a harness runs natively — a subagent or background
    command the server-side task registry never sees."""

    task_type: str
    description: str
    started_at: float  # time.monotonic()


@dataclass
class OutputCapture:
    """Per-run handshake between a harness and ``submit_output``: the tool
    writes the first validated report into ``value`` for the harness to read
    end-of-run; the harness keeps ``harness_tasks`` current so the tool can
    count its native background work as in-flight. Lifetime = the owning
    ``AgentRunContext`` registration.
    """

    value: BaseModel | None = None
    # Set once submit_output has refused for in-flight background tasks —
    # the next call proceeds, so the nudge costs at most one extra turn.
    inflight_warned: bool = False
    # Populated by the claude_agent_sdk harness, which gets the CLI's task
    # lifecycle as typed messages.
    harness_tasks: dict[str, HarnessTask] = field(default_factory=dict)


@dataclass
class ToolBudget:
    """Shared tool-usage ledger for a run tree, enforced by ToolBudgetMiddleware.

    One instance is shared by the parent run and every delegate — the subagent
    contexts derived from it via ``replace`` — so extra
    delegates don't create extra budget, which is what makes fan-out
    self-limiting. The delegate ceilings are the other half: delegates stop
    short of the run limits, so the run's own bearer keeps capacity to verify
    and act on what they found. Without them one subagent can spend nearly the
    whole budget, and the main thread then acts with its verification reads
    refused.

    All limits are opt-in; the default instance enforces nothing.
    """

    call_limit: int | None = None
    # Cumulative result-text chars — bounds transcript-paging runs (deep dreams).
    char_limit: int | None = None
    # Ceilings for delegate bearers. None = delegates spend to the run limit.
    delegate_call_limit: int | None = None
    delegate_char_limit: int | None = None
    calls: int = 0
    chars: int = 0
    refusals: int = 0

    @classmethod
    def for_run(
        cls,
        *,
        call_limit: int | None = None,
        char_limit: int | None = None,
        delegate_share: float = 1.0,
    ) -> ToolBudget:
        """Ledger for a run tree, with delegate ceilings at *delegate_share* of
        each limit (1.0 = no reserve). The floor of 1 keeps a tiny budget from
        rounding to zero, which would refuse every delegate call outright."""

        def ceiling(limit: int | None) -> int | None:
            if limit is None or delegate_share >= 1.0:
                return None
            return max(1, int(limit * delegate_share))

        return cls(
            call_limit=call_limit,
            char_limit=char_limit,
            delegate_call_limit=ceiling(call_limit),
            delegate_char_limit=ceiling(char_limit),
        )

    @property
    def enforced(self) -> bool:
        return self.call_limit is not None or self.char_limit is not None

    def limits_for(self, delegated: bool) -> tuple[int | None, int | None]:
        """The ``(calls, chars)`` ceilings binding this bearer kind."""
        if not delegated:
            return self.call_limit, self.char_limit
        return (
            self.call_limit if self.delegate_call_limit is None else self.delegate_call_limit,
            self.char_limit if self.delegate_char_limit is None else self.delegate_char_limit,
        )

    def exhausted_for(self, delegated: bool) -> bool:
        call_limit, char_limit = self.limits_for(delegated)
        return (call_limit is not None and self.calls >= call_limit) or (
            char_limit is not None and self.chars >= char_limit
        )

    def consumed_fraction_for(self, delegated: bool) -> float:
        """Highest consumed fraction across the limits binding this bearer kind
        (0.0 if none)."""
        call_limit, char_limit = self.limits_for(delegated)
        fractions = [
            consumed / limit
            for consumed, limit in ((self.calls, call_limit), (self.chars, char_limit))
            if limit
        ]
        return max(fractions, default=0.0)

    def remaining_for(self, delegated: bool) -> tuple[int | None, int | None]:
        """``(calls, chars)`` left before this bearer kind refuses; ``None``
        where that limit doesn't apply. Never negative — an exhausted ledger
        reads as 0 left, not as overspend."""
        call_limit, char_limit = self.limits_for(delegated)
        return (
            None if call_limit is None else max(0, call_limit - self.calls),
            None if char_limit is None else max(0, char_limit - self.chars),
        )

    @property
    def counted_chars(self) -> int | None:
        """None when no char limit — chars aren't accumulated without one."""
        return self.chars if self.char_limit is not None else None

    def to_metrics(self) -> BudgetMetrics | None:
        """Final-ledger snapshot for persistence; None when nothing was enforced."""
        if not self.enforced:
            return None
        # With no reserve the delegate ceiling is the run limit itself.
        delegate_call_limit, delegate_char_limit = self.limits_for(True)
        return BudgetMetrics(
            calls=self.calls,
            chars=self.counted_chars,
            call_limit=self.call_limit,
            char_limit=self.char_limit,
            delegate_call_limit=delegate_call_limit,
            delegate_char_limit=delegate_char_limit,
            refusals=self.refusals,
            exhausted=self.exhausted_for(True),
        )


@dataclass(frozen=True, slots=True)
class StrategyToolFilters:
    """A strategy's own tool filters, as its YAML sets them."""

    enabled: tuple[str, ...] = ()
    disabled: tuple[str, ...] = ()
    only_these: tuple[str, ...] = ()

    @classmethod
    def of(cls, strategy: Strategy) -> StrategyToolFilters:
        return cls(
            enabled=tuple(strategy.additional_enabled_tools),
            disabled=tuple(strategy.additional_disabled_tools),
            only_these=tuple(strategy.only_these_tools),
        )


@dataclass(frozen=True)
class AgentRunContext:
    """Per-agent-run context registered before each MCP-driven run.

    Built for cycles, watchers, sleep agents (light/deep dream), role calls
    (advisor, optimizer, ops monitor), subagents, and dashboard tool tests —
    anywhere a bearer-token-scoped MCP context is needed.
    """

    cycle_id: str | None
    session_id: str
    strategy_name: str
    read_only: bool
    # Merged onto the global limits on each request; only fields set here replace
    # them (RiskLimits.merge keeps model_fields_set). So it may hold the strategy's
    # raw overrides or, as the main cycle passes, fully resolved limits.
    risk_overrides: RiskLimits
    # Gates the sandboxed-execution builtins (see UNRESTRICTED_ONLY_TAG in auth).
    unrestricted: bool
    capital_allocation: Decimal | None
    harness: AgentHarnessType
    model: str
    effort: str
    # What the strategy enables and disables, which scopes this run's delegates
    # (``resolve_delegate_tools``). Apart from the tool lists below because a
    # role run's allowlist is the role's, not the strategy's. Empty without a YAML.
    strategy_tools: StrategyToolFilters
    market_types: frozenset[MarketType] = frozenset({MarketType.STOCKS})
    additional_enabled_tools: tuple[str, ...] = ()
    additional_disabled_tools: tuple[str, ...] = ()
    only_these_tools: tuple[str, ...] = ()
    role: AgentRole = AgentRole.AGENT
    run_id: str | None = None
    subagent_name: str = ""
    # True for contexts derived from a parent run — subagents and scripted
    # ``run_agent`` children. They spend from the delegate portion of the shared
    # tool budget, leaving the parent's own bearer capacity to act on what they
    # return.
    delegated: bool = False
    subagent_depth: int = 0
    # Strategy notes-budget override; the server resolves it against settings,
    # like risk_overrides.
    max_notes_chars: int | None = None
    # Per-strategy role overrides from the strategy YAML's ``roles:`` block.
    # None for synthetic contexts (ops monitor, test session) that have no YAML.
    strategy_roles: Mapping[str, RoleConfig] | None = None
    # Required by ``submit_output`` (validation + tool visibility). None
    # hides the tool from the catalog via REQUIRES_OUTPUT_MODEL_TAG.
    output_model: type[BaseModel] | None = None
    # Receives the validated value from ``submit_output``. None for contexts
    # that don't route output through it.
    output_capture: OutputCapture | None = None
    # Per-run same-URL fetch-failure counter (url → failures). Lives here — not
    # on the process-global fetch client — so it dies with the run and can't
    # leak across sessions. Contents mutate; the frozen binding doesn't.
    url_failures: dict[str, int] = field(default_factory=dict)
    # Per-run web-fetch revalidation cache + in-flight coalescing. Shared
    # across the run tree the same way (rides onto delegate contexts via
    # ``replace``), so a cycle's subagents revalidate rather than re-download.
    fetch_cache: FetchCache = field(default_factory=FetchCache)
    # Wall-clock point past which the run should stop gathering and finalize.
    # Wrap-up notice delivery is the notice board's job (``notices.py``); rides
    # onto subagent contexts via ``replace`` so a parent's runaway subagents
    # see it too.
    soft_deadline: datetime | None = None
    # "block" makes DeadlineMiddleware refuse non-exempt tools past the
    # deadline so the run must submit (deep dreams — refusal is what
    # demonstrably makes them deliver). "warn" (acting roles) adds no
    # enforcement — trading tools never refuse; the agent just gets the notice.
    deadline_mode: Literal["block", "warn"] = "warn"
    # Shared usage ledger for the run tree, enforced by ToolBudgetMiddleware.
    # Like ``url_failures``, the instance rides onto delegate contexts via
    # ``replace`` — the parent and all its delegates draw on one budget, and
    # ``delegated`` picks which ceiling within it binds.
    tool_budget: ToolBudget = field(default_factory=ToolBudget)
    # The watch a watcher check is judging, so a voluntary advisor consult sees
    # the same criteria and baseline as the automatic pre-wake verification.
    watch: WatcherSpec | None = None


# Wrap-up lead scales with the run budget: ~7 minutes out on a 45-minute cycle,
# 45 seconds out on a 2-minute advisor. The cap is what matters — clamped to
# 300s, a long cycle got its first nudge too late to submit before the kill.
_WARN_LEAD_FRACTION = 0.15
_WARN_LEAD_MIN_S = 45.0
_WARN_LEAD_MAX_S = 900.0


def working_window(timeout_seconds: float) -> float:
    """Seconds of working time in a run with the given hard-timeout budget —
    the timeout minus the wrap-up lead.

    This, not the hard timeout, is the run length the agent is told and the
    point the status line counts down to. The wrap-up notice fires here, so a
    countdown to the kill would put "6m left" next to "deliver now" and invite
    riding the buzzer.
    """
    lead = min(_WARN_LEAD_MAX_S, max(_WARN_LEAD_MIN_S, timeout_seconds * _WARN_LEAD_FRACTION))
    return timeout_seconds - lead


def warn_deadline(timeout_seconds: float) -> datetime:
    """Soft deadline for a warn-mode run with the given hard-timeout budget:
    the wall-clock point where wrap-up notices should begin."""
    return datetime.now(UTC) + timedelta(seconds=working_window(timeout_seconds))


@dataclass(frozen=True, slots=True)
class _RunEntry:
    """Everything registered under one bearer token — one dict entry, so
    deregistration can't half-forget a token."""

    context: AgentRunContext
    allowed_tools: frozenset[str]
    notices: RunNotices


class RunContextRegistry:
    """Maps bearer tokens to per-run context, precomputed visible-tool set,
    and notice board (one ``_RunEntry`` per token).

    Tool visibility is fully determined by the (run_context, settings, catalog)
    triple, all immutable for the context's lifetime, so we resolve it once
    at register time. Runtime auth becomes a name-in-set lookup; the audit
    payload is the same set.
    """

    _EMPTY: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self._by_token: dict[str, _RunEntry] = {}
        self._tool_catalog: dict[str, ToolMeta] = {}
        self._tool_catalog_view: Mapping[str, ToolMeta] = MappingProxyType(self._tool_catalog)

    def set_tool_catalog(self, catalog: dict[str, ToolMeta]) -> None:
        """Store tool metadata for runtime tool resolution."""
        self._tool_catalog = catalog
        self._tool_catalog_view = MappingProxyType(catalog)

    @property
    def tool_catalog(self) -> Mapping[str, ToolMeta]:
        """Read-only view of the tool catalog (for tools that need to walk it)."""
        return self._tool_catalog_view

    def resolve_tools(self, patterns: tuple[str, ...]) -> tuple[str, ...]:
        """Resolve name/tag regex patterns to concrete tool names.

        Uses the same matching semantics as strategy-level tool filters:
        each pattern is a regex tested via ``fullmatch`` against both the tool
        name and its tags.
        """
        from printer.mcp.auth import compile_patterns, matches_any

        compiled = compile_patterns(patterns)
        return tuple(
            name
            for name, meta in sorted(self._tool_catalog.items())
            if matches_any(name, compiled, meta.tags)
        )

    def register(self, run_context: AgentRunContext, settings: Settings) -> str:
        """Register a run context, precompute its visible-tool set, return
        a bearer token."""
        # Lazy import — auth imports run_context; module-level would cycle.
        from printer.mcp.auth import compute_run_context_tools

        token = secrets.token_hex(32)
        self._by_token[token] = _RunEntry(
            context=run_context,
            allowed_tools=frozenset(compute_run_context_tools(self, run_context, settings)),
            notices=RunNotices.for_context(run_context),
        )
        return token

    def __len__(self) -> int:
        """Number of live (registered, not yet deregistered) bearer tokens."""
        return len(self._by_token)

    def lookup(self, token: str) -> AgentRunContext | None:
        """Look up a run context by bearer token."""
        entry = self._by_token.get(token)
        return entry.context if entry is not None else None

    def notices(self, token: str) -> RunNotices | None:
        """The notice board registered for *token*, or None for unknown /
        deregistered tokens (fails closed — no board, no notices)."""
        entry = self._by_token.get(token)
        return entry.notices if entry is not None else None

    def allowed_tools(self, token: str) -> frozenset[str]:
        """Pre-computed visible-tool set for *token*. Empty for unknown tokens
        (fails closed — the runtime auth check returns False on `name in empty`)."""
        entry = self._by_token.get(token)
        return entry.allowed_tools if entry is not None else self._EMPTY

    def deregister(self, token: str) -> None:
        """Remove a run-context token (idempotent). The token's notice board is
        closed as it is dropped — a tool call (or harness) can outlive its run,
        and a stale board reference must go quiet rather than keep delivering."""
        entry = self._by_token.pop(token, None)
        if entry is not None:
            entry.notices.closed = True


# The env var a run's MCP bearer travels in.
MCP_TOKEN_ENV = "PRINTER_MCP_TOKEN"


@dataclass(frozen=True, slots=True)
class McpConfig:
    """HTTP MCP config for the 'trading' server, or empty for a run with no tools.

    Construct via :meth:`for_trading` or :meth:`empty`.
    """

    trading_url: str = ""
    bearer_token: str = ""

    @classmethod
    def for_trading(cls, url: str, bearer_token: str) -> McpConfig:
        """Construct a config pointing at the in-process trading MCP server.

        Both ``url`` and ``bearer_token`` must be non-empty. Callers that
        legitimately have no MCP should use :meth:`empty` explicitly.
        """
        if not url or not bearer_token:
            raise ValueError("McpConfig.for_trading requires non-empty url and bearer_token")
        return cls(trading_url=url, bearer_token=bearer_token)

    @classmethod
    def empty(cls) -> McpConfig:
        """No MCP — for a run given no tools."""
        return cls()

    @property
    def is_empty(self) -> bool:
        return not self.trading_url

    def servers_dict(self, *, bearer_from_env: bool = False) -> dict[str, dict[str, Any]]:
        """``{name -> {type, url, headers}}`` — codex TOML, SDK options, SDK subagent blocks.

        ``bearer_from_env`` names ``${PRINTER_MCP_TOKEN}`` in place of the token, for a
        CLI that expands it from its own env (``env_vars``), so it never sits on argv."""
        if self.is_empty:
            return {}
        token = f"${{{MCP_TOKEN_ENV}}}" if bearer_from_env else self.bearer_token
        return {
            MCP_SERVER_NAME: {
                "type": "http",
                "url": self.trading_url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }

    def env_vars(self) -> dict[str, str]:
        """``PRINTER_MCP_URL`` / ``PRINTER_MCP_TOKEN`` for unrestricted-mode agent scripts.

        On CLI harnesses this puts the run's bearer in the harness process env,
        where subagents' native shells can also read it — accepted: unrestricted
        mode trusts the sandbox. (The custom harness injects the *calling*
        bearer per tool call instead.)"""
        if self.is_empty:
            return {}
        return {"PRINTER_MCP_URL": self.trading_url, MCP_TOKEN_ENV: self.bearer_token}

    def require_trading(self) -> tuple[str, str]:
        """``(url, bearer)`` for harnesses that connect to the trading server.

        Raises ``ValueError`` if the config is empty — callers wrap into their
        own ``AgentResult(error_type="config")``.
        """
        if self.is_empty:
            raise ValueError("McpConfig has no trading server")
        return self.trading_url, self.bearer_token


@asynccontextmanager
async def registered_token(
    registry: RunContextRegistry,
    run_context: AgentRunContext,
    *,
    settings: Settings,
) -> AsyncIterator[str]:
    """Register a run context, yield its bearer token, and deregister on exit."""
    token = registry.register(run_context, settings)
    try:
        yield token
    finally:
        registry.deregister(token)


@asynccontextmanager
async def registered_run_context(
    registry: RunContextRegistry,
    run_context: AgentRunContext,
    mcp_http_url: str,
    *,
    settings: Settings,
) -> AsyncIterator[tuple[str, McpConfig]]:
    """Register a run context, yield (token, mcp_config), and deregister on exit."""
    async with registered_token(registry, run_context, settings=settings) as token:
        yield token, McpConfig.for_trading(mcp_http_url, token)


def build_role_call_context(
    *,
    cycle_id: str | None,
    session_id: str,
    role: AgentRole,
    harness_inst: AgentHarness,
    only_these_tools: tuple[str, ...] = (),
    strategy_name: str = "",
    market_types: frozenset[MarketType] = frozenset(),
) -> AgentRunContext:
    """Build a read-only ``AgentRunContext`` for a role side-call (advisor,
    optimizer, ops monitor), allowlisted to *only_these_tools*. ``run_id``,
    ``output_model``, and ``output_capture`` are overlaid by ``run_role_agent``.

    ``market_types`` defaults to empty (market-less); pass the parent's markets
    when the role needs read-only market-data tools (e.g. the advisor verifying
    a price), since market-tagged tools are filtered to the context's markets.

    ``cycle_id`` is ``None`` for non-cycle runs (e.g. the ops monitor, which is
    keyed by ``run_id`` instead — see migration m0052)."""
    return AgentRunContext(
        cycle_id=cycle_id,
        session_id=session_id,
        strategy_name=strategy_name,
        read_only=True,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=None,
        market_types=market_types,
        only_these_tools=only_these_tools,
        role=role,
        harness=harness_inst.harness_type,
        model=harness_inst.model,
        effort=harness_inst.effort,
        strategy_tools=StrategyToolFilters(),
    )


class StrategyRunFields(TypedDict):
    strategy_name: str
    capital_allocation: Decimal | None
    market_types: frozenset[MarketType]
    additional_enabled_tools: tuple[str, ...]
    additional_disabled_tools: tuple[str, ...]
    only_these_tools: tuple[str, ...]
    strategy_roles: Mapping[str, RoleConfig] | None
    strategy_tools: StrategyToolFilters
    max_notes_chars: int | None


def strategy_run_fields(strategy: Strategy) -> StrategyRunFields:
    """The ``AgentRunContext`` fields a strategy's YAML decides, for a run acting
    on its behalf; spread them into the constructor."""
    return StrategyRunFields(
        strategy_name=strategy.name,
        capital_allocation=strategy.capital_allocation,
        market_types=strategy.market_types,
        additional_enabled_tools=tuple(strategy.additional_enabled_tools),
        additional_disabled_tools=tuple(strategy.additional_disabled_tools),
        only_these_tools=tuple(strategy.only_these_tools),
        strategy_roles=strategy.roles,
        strategy_tools=StrategyToolFilters.of(strategy),
        max_notes_chars=strategy.max_notes_chars,
    )


def build_watcher_context(
    *,
    cycle_id: str,
    session_id: str,
    strategy: Strategy,
    risk_overrides: RiskLimits,
    harness_inst: AgentHarness,
) -> AgentRunContext:
    """The base run context for a sleep's watcher checks; each check derives its
    own via dataclasses.replace with run_id set.

    Deliberately NOT build_sleep_agent_context: watchers act on the strategy's
    behalf, so they inherit its tool customizations and capital allocation;
    dream agents get a curated fixed tool set and no capital.
    """
    return AgentRunContext(
        **strategy_run_fields(strategy),
        cycle_id=cycle_id,
        session_id=session_id,
        read_only=True,
        risk_overrides=risk_overrides,
        unrestricted=False,
        role=AgentRole.WATCHER,
        harness=harness_inst.harness_type,
        model=harness_inst.model,
        effort=harness_inst.effort,
    )


def build_sleep_agent_context(
    *,
    cycle_id: str,
    session_id: str,
    strategy: Strategy,
    risk_overrides: RiskLimits,
    harness_inst: AgentHarness,
    only_these_tools: tuple[str, ...],
    delegate_share: float,
    role: AgentRole = AgentRole.DREAMER,
    run_id: str | None = None,
    soft_deadline: datetime | None = None,
    deadline_mode: Literal["block", "warn"] = "warn",
    read_budget_chars: int | None = None,
) -> AgentRunContext:
    """Build a read-only ``AgentRunContext`` for sleep-phase agents (scoped to a
    fixed tool set). Shared by dream screen, deep dreamer, and light dream.

    ``soft_deadline`` is the wall-clock point past which the run must wrap up,
    enforced per ``deadline_mode`` — deep dreams pass "block" so gathering
    tools refuse and the review gets submitted in time. ``read_budget_chars``
    caps cumulative result chars the same way (deep dreams — bounds transcript
    paging, which time alone doesn't), with ``delegate_share`` reserving the
    tail of it for the agent's own reads. ``delegate_share`` is required rather
    than defaulted: a caller that forgets it would silently hand its subagents
    the whole budget.
    """
    return AgentRunContext(
        cycle_id=cycle_id,
        session_id=session_id,
        strategy_name=strategy.name,
        read_only=True,
        risk_overrides=risk_overrides,
        unrestricted=False,
        capital_allocation=None,
        market_types=strategy.market_types,
        only_these_tools=only_these_tools,
        role=role,
        harness=harness_inst.harness_type,
        model=harness_inst.model,
        effort=harness_inst.effort,
        run_id=run_id,
        strategy_roles=strategy.roles,
        strategy_tools=StrategyToolFilters.of(strategy),
        max_notes_chars=strategy.max_notes_chars,
        soft_deadline=soft_deadline,
        deadline_mode=deadline_mode,
        tool_budget=ToolBudget.for_run(char_limit=read_budget_chars, delegate_share=delegate_share),
    )


def build_hook_context(
    strategy: Strategy,
    *,
    session_id: str,
    settings: Settings,
    run_id: str,
    role: AgentRole = AgentRole.HOOK,
    tool_budget: ToolBudget | None = None,
) -> AgentRunContext:
    """Build the read-only identity for a workspace script the agent wrote: the
    cycle-start hook, or (*role* WATCH_SCRIPT) the watch script its sleep runs.

    ``harness=SCRIPTED`` because the consumer is code, not an LLM — notice
    blocks stay out of tool results (see ``RunNotices.for_context``). Being
    read-only also hides the LLM spawner (run_agent), which isn't a read-only
    tool. ``cycle_id`` is None: the hook runs before its cycle row exists, and
    a watch script's calls stay off the cycle it sleeps after.

    The role keys tool visibility (``hidden_for_roles``), deliberately letting
    these scripts read running memory, unlike the main agent; *run_id* is the
    run's ``agent_runs`` row, so its calls persist attributably. No
    *tool_budget* leaves the run uncounted.
    """
    return AgentRunContext(
        **strategy_run_fields(strategy),
        cycle_id=None,
        session_id=session_id,
        read_only=True,
        risk_overrides=strategy.risk or RiskLimits(),
        unrestricted=False,
        role=role,
        run_id=run_id,
        harness=AgentHarnessType.SCRIPTED,
        model=resolved_agent_model(strategy.model, strategy.harness, settings.models),
        effort="low",
        tool_budget=ToolBudget() if tool_budget is None else tool_budget,
    )


def resolve_subagent_contexts(
    registry: RunContextRegistry,
    parent_context: AgentRunContext,
    subagents: Sequence[SubagentSpec],
    *,
    settings: Settings,
) -> tuple[list[SubagentSpec], list[str]]:
    """Register a dedicated ``AgentRunContext`` per subagent with ``only_these_tools``.

    Returns ``(resolved_subagents, subagent_tokens)`` — the caller must
    deregister *subagent_tokens* when done.
    """
    from printer.mcp.auth import (  # lazy: cycle (see register)
        UNRESTRICTED_ONLY_TAG,
        compute_run_context_tools,
        resolve_delegate_tools,
    )
    from printer.mcp.tools.meta.background_tasks import (  # lazy: same cycle via auth
        ensure_task_tools_allowed,
    )

    if not subagents:
        return [], []
    tokens: list[str] = []
    all_parent_tools = registry.resolve_tools((".*",))
    # The parent's *visible* set, not the whole catalog — a wildcard
    # allowlist would leak role-gated tools the parent can't see.
    parent_visible = tuple(compute_run_context_tools(registry, parent_context, settings))
    # Execution builtins follow the parent whatever the spec's allowlist
    # (see UNRESTRICTED_ONLY_TAG).
    parent_exec = tuple(
        t for t in parent_visible if UNRESTRICTED_ONLY_TAG in registry.tool_catalog[t].tags
    )
    resolved: list[SubagentSpec] = []

    for s in subagents:
        if s.inherit_parent_tools and s.only_these_tools:
            raise ValueError(
                f"Subagent '{s.name}' sets both inherit_parent_tools and "
                "only_these_tools — pick one."
            )
        if s.inherit_parent_tools:
            tools = parent_visible
        elif s.only_these_tools:
            tools = (
                *resolve_delegate_tools(registry, s.only_these_tools, parent_context, settings),
                *parent_exec,
            )
        else:
            # An empty filter would inherit the parent's full read-write toolset
            # (including trade tools). Refuse rather than silently arming a
            # subagent — every spec must declare its scope.
            raise ValueError(
                f"Subagent '{s.name}' has empty only_these_tools; set an explicit "
                f'allowlist (e.g. ("readonly",)) or inherit_parent_tools=True.'
            )
        ctx_only_these = tools or NO_TOOLS
        # Clear output_model so submit_output is hidden — subagents don't
        # submit the cycle report. Clear capture too so nothing can write.
        # read_only=True gates broker/state writes on top of the allowlist
        # (execution builtins follow the unrestricted axis — see
        # UNRESTRICTED_ONLY_TAG).
        sub_context = replace(
            parent_context,
            only_these_tools=ctx_only_these,
            additional_enabled_tools=(),
            additional_disabled_tools=(),
            subagent_name=s.name,
            delegated=True,
            output_model=None,
            output_capture=None,
            read_only=True,
        )
        # Custom-harness children can themselves spawn nested background
        # subagents, so they need the collection tools too. The grant is
        # per-bearer and depth-blind: at max depth the runner hides the spawn
        # synthetic, but this token's allowlist is shared across depths.
        sub_context = ensure_task_tools_allowed(sub_context, has_subagents=True)
        tok = registry.register(sub_context, settings)
        tokens.append(tok)
        resolved.append(
            replace(
                s,
                mcp_token=tok,
                parent_tool_names=all_parent_tools,
            )
        )

    return resolved, tokens


@asynccontextmanager
async def prepared_subagents(
    registry: RunContextRegistry,
    parent_context: AgentRunContext,
    subagents: Sequence[SubagentSpec],
    *,
    settings: Settings,
    confined_shell: bool,
    extra_context: str | None = None,
    now: datetime | None = None,
) -> AsyncIterator[list[SubagentSpec]]:
    """Resolve subagent MCP run contexts, inject runtime context, and clean up.
    The subagents are told the date is *now*: the real clock unless given.

    Combines :func:`resolve_subagent_contexts` with
    :func:`~printer.agents.subagents.effective.contextualize_subagents` and automatic token
    deregistration.  Use as::

        async with prepared_subagents(registry, run_context, subagents, ...) as ready:
            await harness.run(..., subagents=ready)
    """
    from printer.agents.subagents.effective import contextualize_subagents

    resolved, tokens = resolve_subagent_contexts(
        registry, parent_context, subagents, settings=settings
    )
    resolved = contextualize_subagents(
        resolved,
        now or datetime.now(UTC),
        confined_shell=confined_shell,
        extra_context=extra_context,
    )
    try:
        yield resolved
    finally:
        for t in tokens:
            registry.deregister(t)
