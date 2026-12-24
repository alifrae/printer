"""Per-run tool-usage budget enforcement.

A run tree — the cycle agent plus every subagent spawned from it — shares one
``ToolBudget`` ledger (the instance rides onto delegate contexts via
``replace``). Enforcing at the shared ledger is what bounds fan-out: extra
subagents don't create extra budget. Delegates additionally stop at a lower
ceiling (``ToolBudget.limits_for``), so the last slice is reachable only by
the run's own bearer — without it, one subagent spending the tree's whole
budget leaves the agent unable to verify the trade it was researching, and
free to place an order on reads that were refused. Kept at the MCP layer so
it binds on every harness — prompt-level restraint does not bound a runaway
run (one kept fanning out after the prompt cuts that targeted it). Residual:
spawning itself and harness builtins (Bash, web search) never reach the MCP
server, so past exhaustion they are bounded only indirectly — starved
subagents return quickly, and the wall clock still applies.

This middleware is the accounting + enforcement half: it counts calls and
result chars into the ledger and refuses gathering tools past a limit. The
staged capacity *notices* (60%, 85%, exhaustion) are policy on the notice
board (``notices.py``), delivered per bearer by whichever carrier drains it —
each agent in the run tree hears each stage once. What still passes past a
limit depends on the run: acting roles keep write tools (orders, notes) and
own-state reads (the ``core`` tag), so a run can always act on its decisions
and deliver its output; review roles keep only the finalize path, since state
reads are exactly what their read budget bounds. Background-task collection
passes for every role — already-launched work was bounded by the delegate
ceiling, and ``task_status(wait_seconds=N)`` is the only zero-turn way to
wait for it.

A run with no limit set passes untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mcp.types as mt
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from printer.mcp.auth import CORE_TAG, bearer_token_from_request, request_from_script
from printer.mcp.middleware.refusal import ALWAYS_CALLABLE, refuse_tool_call
from printer.mcp.tools.meta.background_tasks import BACKGROUND_TASK_TOOL_NAMES
from printer.support.types import AgentRole

if TYPE_CHECKING:
    from fastmcp.tools.base import ToolResult

    from printer.mcp.errors import RefusedToolError
    from printer.mcp.notices import RunNotices
    from printer.mcp.run_context import AgentRunContext, RunContextRegistry


# Never refused by the budget, any role: the finalize path plus collecting
# already-launched background work. The deadline gate deliberately does NOT
# exempt task collection — time bound beats waiting on a straggler delegate.
_BUDGET_EXEMPT = ALWAYS_CALLABLE | frozenset(BACKGROUND_TASK_TOOL_NAMES)

_REFUSAL_TEXT = (
    "Research capacity for this run is spent — further gathering, including web "
    "search, won't change the outcome. Synthesize what you already have, take "
    "the actions you've decided on, and deliver your final output now."
)

# Delegates hit their ceiling while the caller still has capacity, so the text
# above would be wrong for them. The coverage clause is what keeps a truncated
# scan from reading to the caller as an empty result.
_DELEGATE_REFUSAL_TEXT = (
    "Your share of this run's research capacity is spent. Report what you have, "
    "and say what your scan covered and what it didn't."
)


_SCRIPT_REFUSAL_TEXT = "Refused: this run's tool-call limit is reached."


class ToolBudgetMiddleware(Middleware):
    """Enforces the shared per-run tool budget: ledger accounting and refusals."""

    def __init__(self, registry: RunContextRegistry) -> None:
        self._registry = registry

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        if (token := bearer_token_from_request()) is None:
            return await call_next(context)
        run_context = self._registry.lookup(token)
        board = self._registry.notices(token)
        if run_context is None or board is None or not run_context.tool_budget.enforced:
            return await call_next(context)

        budget = run_context.tool_budget
        if budget.exhausted_for(run_context.delegated) and self._refusable(
            context.message.name, run_context
        ):
            raise self._refusal(run_context, board, context.message)

        budget.calls += 1
        result = await call_next(context)
        if budget.char_limit is not None:
            budget.chars += sum(
                len(block.text) for block in result.content if isinstance(block, mt.TextContent)
            )
        return result

    def _refusable(self, tool_name: str, run_context: AgentRunContext) -> bool:
        """Only read-only gathering tools refuse. The finalize path and
        background-task collection always pass — collecting already-launched
        work whose reads the delegate ceiling already bounded, and the only
        zero-turn way to wait for it. Acting roles additionally keep writes
        and own-state reads (``core``-tagged) — review roles and watch
        scripts don't, since state reads are what their budget bounds."""
        if tool_name in _BUDGET_EXEMPT:
            return False
        meta = self._registry.tool_catalog.get(tool_name)
        if meta is None or not meta.read_only_hint:
            return False
        if run_context.role in (AgentRole.DREAMER, AgentRole.WATCH_SCRIPT):
            return True
        return CORE_TAG not in meta.tags

    def _refusal(
        self, run_context: AgentRunContext, board: RunNotices, message: mt.CallToolRequestParams
    ) -> RefusedToolError:
        budget = run_context.tool_budget
        budget.refusals += 1
        if request_from_script():
            # Code reads this, not the agent: a plain cause.
            text = _SCRIPT_REFUSAL_TEXT
        elif run_context.delegated:
            text = _DELEGATE_REFUSAL_TEXT
        else:
            text = _REFUSAL_TEXT
        return refuse_tool_call(
            run_context,
            board,
            message,
            text,
            log_event="budget_refused_tool",
            calls=budget.calls,
            chars=budget.counted_chars,
            subagent_name=run_context.subagent_name or None,
        )
