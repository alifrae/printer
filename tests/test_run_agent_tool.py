"""Tests for the run_agent MCP tool — gating + privilege handling.

End-to-end execution (CustomHarness spawn) is not exercised here since it requires
real provider credentials. We test the input validation, depth-limit, tool-list
intersection, and gate behavior — the high-leverage failure modes.
"""

from __future__ import annotations

import dataclasses
import json
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastmcp.exceptions import ToolError

from printer.config import RiskLimits, Settings
from printer.harnesses.claude_agent_sdk import ClaudeAgentSdkHarness
from printer.mcp.auth import SCRIPTED_ONLY_TAG, can_run_context_call, get_tool_spec
from printer.mcp.run_context import AgentRunContext, RunContextRegistry, StrategyToolFilters
from printer.mcp.tools.meta.scripted import RunAgentResult, run_agent
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.types import AgentHarnessType, AgentRole, MarketType
from printer.tracking.models import AgentRunStatus
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth, make_result_message, patch_sdk_client
from tests.helpers import seed_registry_token


class _FakeHarness:
    """Harness stand-in for run_agent tests."""

    def __init__(self, model: str = "opus", run_result: Any | None = None) -> None:
        self.harness_type = AgentHarnessType.SCRIPTED
        self.model = model
        self.effort = "medium"
        self.credentials = None  # takes no sign-in
        self._result = run_result or MagicMock(
            output="response",
            success=True,
            error="",
            structured_output=None,
            metadata={},
        )
        self.run_kwargs: dict[str, Any] = {}

    async def run(self, *_a: Any, **kw: Any) -> Any:
        self.run_kwargs.update(kw)
        return self._result


def _make_session(
    *,
    harness: AgentHarnessType = AgentHarnessType.SCRIPTED,
    only_these_tools: tuple[str, ...] = (),
    additional_enabled_tools: tuple[str, ...] = (),
    subagent_depth: int = 0,
    read_only: bool = False,
) -> AgentRunContext:
    return AgentRunContext(
        cycle_id="cycle-1",
        session_id="sess-1",
        strategy_name="test-script",
        read_only=read_only,
        risk_overrides=RiskLimits(),
        unrestricted=False,
        capital_allocation=Decimal("1000"),
        harness=harness,
        model="scripted",
        effort="n/a",
        market_types=frozenset({MarketType.PREDICTION}),
        only_these_tools=only_these_tools,
        additional_enabled_tools=additional_enabled_tools,
        role=AgentRole.AGENT,
        subagent_depth=subagent_depth,
        strategy_tools=StrategyToolFilters(),
    )


def _ctx_with_session(
    session: AgentRunContext,
    *,
    tracker: TrackingStore,
    harness: _FakeHarness | ClaudeAgentSdkHarness | None = None,
    tool_catalog: dict[str, Any] | None = None,
) -> MagicMock:
    """Build a mock fastmcp Context with a real TrackingStore + session registry."""
    from printer.mcp.run_context import ToolMeta

    registry = RunContextRegistry()
    seed_registry_token(registry, "fake-token", session)
    if tool_catalog is None:
        # Default catalog used by tools-list tests; tests that exercise specific names extend it.
        tool_catalog = {
            "get_market": ToolMeta(tags=frozenset(), read_only_hint=False),
            "place_prediction_order": ToolMeta(tags=frozenset(), read_only_hint=False),
        }
    registry.set_tool_catalog(tool_catalog)
    lifespan = MagicMock()
    lifespan.registry = registry
    lifespan.settings = Settings()
    lifespan.credentials = {}
    lifespan.openai_auth = FakeOpenAIAuth()
    lifespan.tracker = tracker
    lifespan.background_tasks = MagicMock()
    lifespan.mcp_http_url = "http://localhost:8765/mcp/"
    lifespan.get_harness = MagicMock(return_value=harness or _FakeHarness())
    ctx = MagicMock()
    ctx.lifespan_context = lifespan
    return ctx


def _capture_child_sessions(ctx: MagicMock) -> list[AgentRunContext]:
    """Record each run context the tool registers for its child agent."""
    captured: list[AgentRunContext] = []
    real_register = ctx.lifespan_context.registry.register

    def capture_register(sess: AgentRunContext, settings: Any) -> str:
        captured.append(sess)
        return real_register(sess, settings)

    ctx.lifespan_context.registry.register = capture_register
    return captured


def test_tool_carries_scripted_only_tag() -> None:
    spec = get_tool_spec(run_agent)
    assert SCRIPTED_ONLY_TAG in spec.tags


@pytest.mark.asyncio
async def test_rejects_when_session_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = MagicMock()
    ctx.lifespan_context = MagicMock()
    ctx.lifespan_context.registry = RunContextRegistry()
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: None,
    )
    with pytest.raises(ToolError, match="missing or invalid session context"):
        await run_agent(prompt="hi", ctx=ctx)


@pytest.mark.asyncio
async def test_rejects_when_already_nested(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session(subagent_depth=1)
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="already nested at depth"):
        await run_agent(prompt="hi", ctx=ctx)


@pytest.mark.asyncio
async def test_rejects_empty_model(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="non-empty string"):
        await run_agent(prompt="hi", ctx=ctx, model="   ")


@pytest.mark.asyncio
async def test_spawns_agent_run_with_script_agent_role(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Sub-agent must be tagged SCRIPT_AGENT in the agent_runs DB row — distinguishable
    from the parent cycle's AGENT row when filtering by role."""
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)
    rows = await tracking_store.list_agent_runs(agent_types=[AgentRole.SCRIPT_AGENT])
    assert any(r["agent_type"] == AgentRole.SCRIPT_AGENT.value for r in rows), (
        "expected a SCRIPT_AGENT agent_runs row"
    )


@pytest.mark.asyncio
async def test_script_agent_row_links_to_parent_via_parent_run_id(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """parent_run_id on the SCRIPT_AGENT row points back at the cycle that spawned it."""
    session = dataclasses.replace(_make_session(), run_id="parent-cycle-xyz")
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)
    rows = await tracking_store.list_agent_runs(agent_types=[AgentRole.SCRIPT_AGENT])
    assert rows, "expected a SCRIPT_AGENT agent_runs row"
    assert rows[0]["parent_run_id"] == "parent-cycle-xyz"


@pytest.mark.asyncio
async def test_strips_run_agent_from_child_tool_list(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    from printer.mcp.run_context import ToolMeta

    session = _make_session(only_these_tools=("run_agent", "get_market"))
    ctx = _ctx_with_session(
        session,
        tracker=tracking_store,
        tool_catalog={
            "get_market": ToolMeta(tags=frozenset(), read_only_hint=False),
            "run_agent": ToolMeta(tags=frozenset(), read_only_hint=False),
        },
    )
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    captured_session = _capture_child_sessions(ctx)

    result = await run_agent(
        prompt="hi",
        ctx=ctx,
        tools=["run_agent", "get_market"],
    )
    assert isinstance(result, RunAgentResult)
    assert captured_session, "expected the registry to receive the child session"
    child = captured_session[0]
    # run_agent is stripped, get_market is preserved
    assert "run_agent" not in child.only_these_tools
    assert "get_market" in child.only_these_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [[], ["run_agent"]])
@pytest.mark.parametrize("output_schema", [None, {"type": "object", "properties": {}}])
async def test_empty_tool_list_grants_no_tools(
    monkeypatch: pytest.MonkeyPatch,
    tracking_store: TrackingStore,
    tools: list[str],
    output_schema: dict[str, Any] | None,
) -> None:
    """An empty grant gives the child none of the script's tools — it must not fall
    open to every tool.

    ``submit_output`` stays callable when an output schema needs it.
    """
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    captured_session = _capture_child_sessions(ctx)

    await run_agent(prompt="hi", ctx=ctx, tools=tools, output_schema=output_schema)

    child = captured_session[0]
    settings = ctx.lifespan_context.settings

    def can_call(name: str) -> bool:
        return can_run_context_call(
            child, settings, tool_name=name, tool_tags=frozenset(), read_only_hint=False
        )

    assert not can_call("get_market")
    assert not can_call("place_prediction_order")
    assert can_call(SUBMIT_FN_NAME) is (output_schema is not None)


@pytest.mark.asyncio
async def test_rejects_tools_outside_parent_allowance(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    # Parent only allows get_market; sub-agent asks for place_prediction_order.
    session = _make_session(only_these_tools=("get_market",))
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="not allowed by parent"):
        await run_agent(
            prompt="hi",
            ctx=ctx,
            tools=["place_prediction_order"],
        )


@pytest.mark.asyncio
async def test_rejects_market_mismatched_tool(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """A STOCKS-only parent asking for a crypto-tagged tool must fail loudly at
    _resolve_permitted_tools (not silently strip at runtime via the precomputed
    allowlist). Pins the run_context_can_see_tool consolidation."""
    from printer.mcp.run_context import ToolMeta

    session = _make_session()
    # Override market_types to stocks-only (default is PREDICTION).
    session = dataclasses.replace(session, market_types=frozenset({MarketType.STOCKS}))
    ctx = _ctx_with_session(
        session,
        tracker=tracking_store,
        tool_catalog={
            "get_stock_quote": ToolMeta(tags=frozenset({"stocks"}), read_only_hint=True),
            "place_crypto_order": ToolMeta(tags=frozenset({"crypto"}), read_only_hint=False),
        },
    )
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="not allowed by parent"):
        await run_agent(
            prompt="hi",
            ctx=ctx,
            tools=["place_crypto_order"],
        )


@pytest.mark.asyncio
async def test_child_session_increments_subagent_depth(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session(subagent_depth=0)
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )

    captured: list[AgentRunContext] = []
    real_register = ctx.lifespan_context.registry.register

    def capture(sess: AgentRunContext, settings: Any) -> str:
        captured.append(sess)
        return real_register(sess, settings)

    ctx.lifespan_context.registry.register = capture  # type: ignore[method-assign]
    await run_agent(prompt="hi", ctx=ctx)
    assert captured[0].subagent_depth == 1
    assert captured[0].subagent_name.startswith("run_agent[")
    assert captured[0].session_id == session.session_id
    assert captured[0].cycle_id == session.cycle_id
    assert captured[0].risk_overrides == session.risk_overrides
    assert captured[0].capital_allocation == session.capital_allocation
    # The scripted parent is exempt from the tool budget, but this child runs on
    # an LLM harness and spends from the delegate share of the shared ledger.
    assert captured[0].delegated


@pytest.mark.asyncio
async def test_child_context_names_the_harness_model_and_effort_it_runs_on(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Not the scripted parent's "n/a" effort, which an LLM harness rejects."""
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    captured = _capture_child_sessions(ctx)

    await run_agent(prompt="hi", ctx=ctx)

    harness_type, model, effort = ctx.lifespan_context.get_harness.call_args.args
    [child] = captured
    assert (child.harness, child.model, child.effort) == (harness_type, model, effort)


@pytest.mark.asyncio
async def test_token_cleaned_up_after_success(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    registry = ctx.lifespan_context.registry
    initial_count = len(registry)
    await run_agent(prompt="hi", ctx=ctx)
    assert len(registry) == initial_count


@pytest.mark.asyncio
async def test_token_cleaned_up_after_exception(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """RuntimeError from the harness is in EXPECTED_AGENT_ERRORS — run_role_agent
    catches it, returns success=False, and the session token still cleans up."""
    session = _make_session()

    class _ExplodingHarness:
        harness_type = AgentHarnessType.SCRIPTED
        model = "opus"
        effort = "medium"

        async def run(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("harness exploded")

    ctx = _ctx_with_session(session, tracker=tracking_store, harness=_ExplodingHarness())  # type: ignore[arg-type]
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )

    registry = ctx.lifespan_context.registry
    initial = len(registry)
    result = await run_agent(prompt="hi", ctx=ctx)
    assert isinstance(result, RunAgentResult)
    assert result.success is False
    assert "harness exploded" in result.error
    assert len(registry) == initial

    # The SCRIPT_AGENT run row must reflect the failure and persist the
    # RunAgentResult envelope so /runs/{id} shows what went wrong.
    rows = await tracking_store.list_agent_runs(session_id=session.session_id)
    script_runs = [r for r in rows if r["agent_type"] == AgentRole.SCRIPT_AGENT.value]
    assert len(script_runs) == 1
    run_row = script_runs[0]
    assert run_row["status"] == AgentRunStatus.FAILED.value
    result_json = run_row["result_json"]
    assert result_json is not None
    persisted = json.loads(result_json)
    assert persisted["success"] is False
    assert "harness exploded" in persisted["error"]


@pytest.mark.asyncio
async def test_output_schema_passes_built_model_to_harness(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    from pydantic import BaseModel

    session = _make_session()
    schema = {
        "type": "object",
        "properties": {"probability": {"type": "number"}},
        "required": ["probability"],
    }

    # Build the harness, then capture the output_model the tool passes in.
    fake = _FakeHarness()

    async def _run(*_a: Any, **kw: Any) -> Any:
        fake.run_kwargs.update(kw)
        output_model = kw.get("output_model")
        assert output_model is not None
        return MagicMock(
            output="0.42",
            success=True,
            error="",
            structured_output=output_model.model_validate({"probability": 0.42}),
            metadata={},
        )

    fake.run = _run  # type: ignore[method-assign]
    ctx = _ctx_with_session(session, tracker=tracking_store, harness=fake)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )

    result = await run_agent(
        prompt="estimate",
        ctx=ctx,
        output_schema=schema,
    )
    assert isinstance(result, RunAgentResult)
    assert result.structured == {"probability": 0.42}
    assert "output_model" in fake.run_kwargs
    assert issubclass(fake.run_kwargs["output_model"], BaseModel)


@pytest.mark.asyncio
async def test_no_output_schema_leaves_structured_none(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session()
    fake = _FakeHarness(
        run_result=MagicMock(
            output="plain text",
            success=True,
            error="",
            structured_output=None,
            metadata={},
        )
    )
    ctx = _ctx_with_session(session, tracker=tracking_store, harness=fake)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    result = await run_agent(prompt="x", ctx=ctx)
    assert result.structured is None
    assert result.output_text == "plain text"
    assert fake.run_kwargs.get("output_model") is None


@pytest.mark.asyncio
async def test_no_output_schema_runs_raw_text_on_the_sdk_harness(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Without a schema the SDK harness asks the CLI for plain text: no output
    format, no submit_output instructions, nothing borrowed from CycleReport."""
    seen: list[Any] = []

    async def answer(prompt: str, options: Any) -> Any:
        seen.append(options)
        yield make_result_message("0.42")

    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store, harness=ClaudeAgentSdkHarness())
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with patch_sdk_client(answer):
        result = await run_agent(prompt="estimate", ctx=ctx, system_prompt="Be brief.")

    assert result.output_text == "0.42"
    assert result.structured is None
    [options] = seen
    assert options.output_format is None
    assert options.system_prompt == "Be brief."


@pytest.mark.asyncio
async def test_subagent_harness_defaults_to_claude_agent_sdk(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """When settings.models.agent.harness is unset and nothing is signed in for
    certain, run_agent defaults to CLAUDE_AGENT_SDK, as a run from source may sign in
    through Claude Code's own login."""
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)
    call_args = ctx.lifespan_context.get_harness.call_args
    assert call_args.args[0] == AgentHarnessType.CLAUDE_AGENT_SDK


@pytest.mark.asyncio
async def test_subagent_harness_honors_settings_override(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """settings.models.agent.harness wins over the CLAUDE_AGENT_SDK default."""
    from printer.support.model_config import RoleConfig, RoleDefaults

    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    ctx.lifespan_context.settings = ctx.lifespan_context.settings.model_copy(
        update={
            "models": RoleDefaults(agent=RoleConfig(harness=AgentHarnessType.CODEX)),
        }
    )
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)
    call_args = ctx.lifespan_context.get_harness.call_args
    assert call_args.args[0] == AgentHarnessType.CODEX


@pytest.mark.parametrize(
    ("claude", "harness"),
    [
        # A Claude sign-in given to Printer: the run is on Claude.
        (True, AgentHarnessType.CLAUDE_AGENT_SDK),
        (False, AgentHarnessType.CUSTOM_OPENAI),
    ],
    ids=["claude-and-chatgpt", "chatgpt-only"],
)
@pytest.mark.asyncio
async def test_with_no_harness_setting_the_child_runs_on_a_signed_in_one(
    monkeypatch: pytest.MonkeyPatch,
    tracking_store: TrackingStore,
    claude: bool,
    harness: AgentHarnessType,
) -> None:
    """A script has no model harness to follow: its child takes the one a run no
    strategy decides takes."""
    from printer.harnesses.custom.openai_auth import AuthStatus
    from printer.support.credentials import Credential, Credentials

    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    ctx.lifespan_context.openai_auth.state = AuthStatus("ChatGPT plan", "available", "")
    if claude:
        credentials = Credentials(Credential(token="sk-ant-a", label="a"))
        ctx.lifespan_context.credentials = {AgentHarnessType.CLAUDE_AGENT_SDK: credentials}
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)
    assert ctx.lifespan_context.get_harness.call_args.args[0] is harness


@pytest.mark.asyncio
async def test_rejects_non_object_output_schema(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="top-level type='object'"):
        await run_agent(prompt="x", ctx=ctx, output_schema={"type": "string"})


@pytest.mark.asyncio
async def test_rejects_unknown_tool_name(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Unknown tool names should raise ToolError, not silently land in only_these_tools."""
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    with pytest.raises(ToolError, match="unknown tools"):
        await run_agent(prompt="hi", ctx=ctx, tools=["nonexistent_tool"])


@pytest.mark.asyncio
async def test_rejects_malformed_output_schema(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Schema with type=object but otherwise malformed body must surface as ToolError."""
    session = _make_session()
    ctx = _ctx_with_session(session, tracker=tracking_store)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    bad_schema: dict[str, Any] = {"type": "object", "properties": "not a valid properties value"}
    with pytest.raises(ToolError, match="not a valid JSON Schema"):
        await run_agent(prompt="x", ctx=ctx, output_schema=bad_schema)


@pytest.mark.asyncio
async def test_persists_token_metrics_from_harness_metadata(
    monkeypatch: pytest.MonkeyPatch, tracking_store: TrackingStore
) -> None:
    """Harness metadata (input/output tokens, cost_usd) must land on the agent_runs row."""
    session = _make_session()
    fake = _FakeHarness(
        run_result=MagicMock(
            output="ok",
            success=True,
            error="",
            structured_output=None,
            metadata={
                "input_tokens": "1234",
                "output_tokens": "56",
                "cost_usd": "0.0789",
            },
        )
    )
    ctx = _ctx_with_session(session, tracker=tracking_store, harness=fake)
    monkeypatch.setattr(
        "printer.mcp.tools.meta.scripted.resolve_run_context_from_request",
        lambda _r: session,
    )
    await run_agent(prompt="hi", ctx=ctx)

    rows = await tracking_store.list_agent_runs(
        agent_types=[AgentRole.SCRIPT_AGENT], session_id=session.session_id
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["input_tokens"] == 1234
    assert row["output_tokens"] == 56
    cost = row["cost_usd"]
    assert cost is not None and Decimal(cost) == Decimal("0.0789")
