"""Tests for ``ToolBudgetMiddleware`` — shared per-run budgets: accounting, refusals.

The staged capacity *notices* are policy on the notice board — see
``test_notices.py`` and ``test_notice_middleware.py`` (which also covers the
composed Notice→ToolBudget chain).
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
from fastmcp.exceptions import ToolError

from printer.config import Settings
from printer.core.cycle import _build_run_context, cycle_budgets
from printer.mcp.errors import RefusedToolError
from printer.mcp.middleware.tool_budget import ToolBudgetMiddleware
from printer.mcp.run_context import (
    AgentRunContext,
    OutputCapture,
    RunContextRegistry,
    ToolBudget,
    ToolMeta,
    build_hook_context,
)
from printer.mcp.tools.meta.structured_output import SUBMIT_FN_NAME
from printer.support.types import AgentHarnessType, AgentRole
from tests.helpers import (
    RecordingCallNext,
    call_ctx,
    fake_request,
    harness_mock,
    make_run_context,
    make_settings,
    make_strategy,
    tool_result,
)

_CATALOG = {
    "fetch_webpage": ToolMeta(tags=frozenset({"readonly"}), read_only_hint=True),
    "get_stock_news": ToolMeta(tags=frozenset({"readonly"}), read_only_hint=True),
    # Own-state reads carry the core tag — exempt for acting roles, not reviews.
    "get_positions": ToolMeta(tags=frozenset({"core", "readonly"}), read_only_hint=True),
    "get_notes": ToolMeta(tags=frozenset({"core", "readonly"}), read_only_hint=True),
    "task_status": ToolMeta(tags=frozenset({"background_tasks"}), read_only_hint=True),
    "place_stock_order": ToolMeta(tags=frozenset(), read_only_hint=False),
    "save_note": ToolMeta(tags=frozenset({"core"}), read_only_hint=False),
}


def _setup(context: AgentRunContext) -> tuple[ToolBudgetMiddleware, RunContextRegistry, str]:
    registry = RunContextRegistry()
    registry.set_tool_catalog(dict(_CATALOG))
    token = registry.register(context, Settings())
    return ToolBudgetMiddleware(registry), registry, token


# ── pass-through paths ───────────────────────────────────────────────────────


async def test_unenforced_budget_passes_through_untouched() -> None:
    ctx = make_run_context()
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)

    assert call_next.calls == 1
    assert ctx.tool_budget.calls == 0  # nothing counted when unenforced
    assert len(out.content) == 1


async def test_scripted_cycles_and_the_hook_stay_uncounted() -> None:
    """A scripted strategy's cycle, under a 3-call limit, and the cycle-start hook
    run on inert ledgers: nothing counts or refuses their calls."""
    strategy = make_strategy(
        harness="scripted",
        script_class="printer.scripted.dollar_cost_average:DollarCostAverage",
        config={"symbol": "SPY", "amount": 100, "interval_days": 7},
    )
    settings = make_settings(max_mcp_calls_per_cycle=3)
    cycle = _build_run_context(
        "c1",
        "s1",
        strategy,
        settings,
        harness_mock(AgentHarnessType.SCRIPTED),
        settings.risk,
        cycle_budgets(strategy, settings),
        output_capture=OutputCapture(),
        has_subagents=False,
    )
    hook = build_hook_context(make_strategy(), session_id="s1", settings=settings, run_id="h1")
    for ctx in (cycle, hook):
        middleware, _, token = _setup(ctx)
        call_next = RecordingCallNext(tool_result())
        with patch(
            "printer.mcp.auth.get_http_request", return_value=fake_request(token, script=True)
        ):
            for _ in range(70):
                await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
        assert call_next.calls == 70
        assert ctx.tool_budget.to_metrics() is None


async def test_call_budget_skips_char_accounting() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=100))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result("x" * 30))

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        out = await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)

    assert ctx.tool_budget.calls == 1
    assert ctx.tool_budget.chars == 0  # no char limit → no char accounting
    assert len(out.content) == 1


async def test_submit_output_counts_toward_budget() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=6))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx(SUBMIT_FN_NAME), call_next)

    assert call_next.calls == 1
    assert ctx.tool_budget.calls == 7


# ── refusals ─────────────────────────────────────────────────────────────────


async def test_exhausted_refuses_research_tool() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)),
        pytest.raises(RefusedToolError, match="deliver your final output now"),
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)

    assert call_next.calls == 0
    assert ctx.tool_budget.calls == 10  # refusals never consume budget
    assert ctx.tool_budget.refusals == 1


async def test_refusals_escalate() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        with pytest.raises(ToolError):
            await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
        with pytest.raises(ToolError, match="Refusal 2"):
            await middleware.on_call_tool(call_ctx("get_stock_news"), call_next)


async def test_refusal_escalation_counts_per_bearer() -> None:
    """A subagent's first refusal reads as its first, not as the tree's Nth —
    prod: a challenger's opening call came back "Refusal 6 … finalize now"."""
    parent = _reserved(10)
    middleware, registry, parent_token = _setup(parent)
    child_token = registry.register(replace(parent, delegated=True), Settings())
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(parent_token)):
        for _ in range(2):
            with pytest.raises(ToolError):
                await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(child_token)),
        pytest.raises(ToolError) as excinfo,
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)

    assert "Refusal" not in str(excinfo.value)
    assert parent.tool_budget.refusals == 3  # the ledger still counts the tree


async def test_script_refusal_is_plain_and_never_escalates() -> None:
    """A script's refusal is read by code: a plain cause, no finalize escalation —
    while the agent's own refusals still count its scripts' refusals."""
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())
    script_request = fake_request(token, script=True)

    with patch("printer.mcp.auth.get_http_request", return_value=script_request):
        for _ in range(2):
            with pytest.raises(ToolError) as exc_info:
                await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
            assert str(exc_info.value) == "Refused: this run's tool-call limit is reached."

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)),
        pytest.raises(ToolError, match="Refusal 3"),
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)


async def test_char_budget_refuses_after_reads_exceed_it() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(char_limit=100), role=AgentRole.DREAMER)
    middleware, _, token = _setup(ctx)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(
            call_ctx("fetch_webpage"), RecordingCallNext(tool_result("x" * 150))
        )
        with pytest.raises(ToolError):
            await middleware.on_call_tool(
                call_ctx("fetch_webpage"), RecordingCallNext(tool_result())
            )

    assert ctx.tool_budget.chars == 150


@pytest.mark.parametrize("tool_name", ["place_stock_order", "save_note"])
async def test_write_tools_never_refused(tool_name: str) -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx(tool_name), call_next)

    assert call_next.calls == 1
    assert ctx.tool_budget.calls == 11


@pytest.mark.parametrize("tool_name", [SUBMIT_FN_NAME, "get_positions", "task_status"])
async def test_acting_role_keeps_state_reads_when_exhausted(tool_name: str) -> None:
    """Submit, core-tagged own-state reads, and task collection stay callable."""
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx(tool_name), call_next)

    assert call_next.calls == 1


async def test_dreamer_state_reads_refuse_but_finalize_path_survives() -> None:
    """For review roles, core reads count against the read budget and refuse
    past it — they are the payloads the budget bounds. Only the finalize path
    (submit + prior reviews) survives."""
    ctx = make_run_context(
        tool_budget=ToolBudget(char_limit=100, chars=150), role=AgentRole.DREAMER
    )
    middleware, _, token = _setup(ctx)

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        with pytest.raises(ToolError):
            await middleware.on_call_tool(call_ctx("get_notes"), RecordingCallNext(tool_result()))
        out = await middleware.on_call_tool(
            call_ctx("get_previous_reviews"), RecordingCallNext(tool_result())
        )
    assert out is not None


async def test_exhausted_dreamer_keeps_task_collection() -> None:
    """An exhausted dreamer can still collect already-launched background work
    — refusing task_status would strand paid-for delegate reports and leave
    busy-waiting as the only wait."""
    ctx = make_run_context(
        tool_budget=ToolBudget(char_limit=100, chars=150), role=AgentRole.DREAMER
    )
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx("task_status"), call_next)

    assert call_next.calls == 1


async def test_unknown_tool_passes_when_exhausted() -> None:
    ctx = make_run_context(tool_budget=ToolBudget(call_limit=10, calls=10))
    middleware, _, token = _setup(ctx)
    call_next = RecordingCallNext(tool_result())

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)):
        await middleware.on_call_tool(call_ctx("not_in_catalog"), call_next)

    assert call_next.calls == 1


# ── shared ledger across the run tree ────────────────────────────────────────


async def test_subagent_context_shares_parent_ledger() -> None:
    parent = make_run_context(tool_budget=ToolBudget(call_limit=10))
    middleware, registry, parent_token = _setup(parent)
    child = replace(parent, subagent_name="researcher")
    child_token = registry.register(child, Settings())
    assert child.tool_budget is parent.tool_budget

    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(child_token)):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), RecordingCallNext(tool_result()))
    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(parent_token)):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), RecordingCallNext(tool_result()))

    assert parent.tool_budget.calls == 2


# ── the parent's reserve ─────────────────────────────────────────────────────


def _reserved(calls: int) -> AgentRunContext:
    """A run whose delegates stop at 8 of its 10 calls, *calls* already spent."""
    budget = ToolBudget.for_run(call_limit=10, delegate_share=0.8)
    budget.calls = calls
    return make_run_context(tool_budget=budget)


async def test_delegate_refuses_at_the_reserve_while_the_parent_keeps_going() -> None:
    """The prod failure this exists for: a subagent spent the tree's budget and
    the parent's pre-trade verification reads were refused behind it."""
    parent = _reserved(8)
    middleware, registry, parent_token = _setup(parent)
    child_token = registry.register(replace(parent, delegated=True), Settings())

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(child_token)),
        pytest.raises(ToolError),
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), RecordingCallNext(tool_result()))

    call_next = RecordingCallNext(tool_result())
    with patch("printer.mcp.auth.get_http_request", return_value=fake_request(parent_token)):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), call_next)
    assert call_next.calls == 1


async def test_delegate_refusal_asks_for_coverage_not_finalization() -> None:
    # The caller still has capacity, so "capacity for this run is spent" would
    # be wrong; what it needs from the child is what the scan missed.
    parent = _reserved(8)
    middleware, registry, _ = _setup(parent)
    child_token = registry.register(replace(parent, delegated=True), Settings())

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(child_token)),
        pytest.raises(ToolError) as excinfo,
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), RecordingCallNext(tool_result()))

    assert "what your scan covered and what it didn't" in str(excinfo.value)


async def test_parent_refuses_only_at_the_full_limit() -> None:
    parent = _reserved(10)
    middleware, _, token = _setup(parent)

    with (
        patch("printer.mcp.auth.get_http_request", return_value=fake_request(token)),
        pytest.raises(ToolError) as excinfo,
    ):
        await middleware.on_call_tool(call_ctx("fetch_webpage"), RecordingCallNext(tool_result()))

    assert "Research capacity for this run is spent" in str(excinfo.value)
