"""Agent runs mixin — unified header table for all agent runs.

`agent_runs` holds a common row per run across every agent type: main cycle,
watcher check, deep dream, dream screen, light dream, ops monitor. Domain
tables (cycles, dreams, etc.) carry type-specific extras; `agent_runs` holds
the shape the `/runs` dashboard needs.

Writers are ``create_cycle`` and the helpers below — no direct INSERTs
elsewhere.

For new agent types with a streaming lifecycle (start → run → complete),
use the ``agent_run()`` async context manager: it owns the agent_runs
INSERT/UPDATE, the EventWriter, and status/duration handling. Domain
extension columns are written separately inside the `async with`.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import astuple, dataclass, fields
from datetime import datetime
from decimal import Decimal

import aiosqlite
import structlog

from printer.support.types import AgentRole
from printer.support.utils import ZERO, generate_id
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_agent_run
from printer.tracking._helpers import _build_filter, _now, _now_iso, _opt_str, _ts
from printer.tracking.events import EventWriter
from printer.tracking.models import AgentRunRow, AgentRunStatus, RunModel, RunStatus

logger = structlog.get_logger()


@dataclass(frozen=True, slots=True)
class TokenMetrics:
    """Token / cost numbers parsed from a harness ``AgentResult.metadata`` dict.

    Every harness stringifies its metadata; this is the one place that parses
    them back into typed values. All fields are optional — harnesses that
    don't compute a given metric just leave it unset.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    peak_context_tokens: int | None = None
    cost_usd: Decimal | None = None
    # The cost is billed API-key spend; None when it is a list-price estimate.
    billed: bool | None = None

    @classmethod
    def from_metadata(cls, metadata: dict[str, str] | None) -> TokenMetrics | None:
        """Parse harness metadata into TokenMetrics. Returns None when no token or
        cost field is present — missing/empty input, or failure metadata with only
        model/duration keys. A malformed value is logged at error and left out.

        Returning None instead of an all-None instance lets callers assign
        unconditionally and treat None as "no data" without probing fields.
        """
        if not metadata:
            return None
        parsed = cls(
            input_tokens=_parse_metric(metadata, "input_tokens", int),
            output_tokens=_parse_metric(metadata, "output_tokens", int),
            cache_read_input_tokens=_parse_metric(metadata, "cache_read_input_tokens", int),
            cache_creation_input_tokens=_parse_metric(metadata, "cache_creation_input_tokens", int),
            peak_context_tokens=_parse_metric(metadata, "peak_context_tokens", int),
            cost_usd=_parse_metric(metadata, "cost_usd", Decimal),
            billed=True if metadata.get("billed") == "true" else None,
        )
        return None if parsed == cls() else parsed


@dataclass(frozen=True, slots=True)
class BudgetMetrics:
    """Final tool-budget ledger of a run tree, persisted on its root run's row.

    Only the bearer that owns the shared ledger records it — delegate rows
    would double-count the same tree. The limits ride along so the counts stay
    interpretable after per-strategy overrides or config changes move them.
    ``exhausted``: the delegate ceiling (never above the run limit) was reached.
    Each field persists as the ``budget_``-prefixed agent_runs column.
    """

    calls: int
    chars: int | None
    call_limit: int | None
    char_limit: int | None
    delegate_call_limit: int | None
    delegate_char_limit: int | None
    refusals: int
    exhausted: bool


_BUDGET_COLUMNS = tuple(f"budget_{field.name}" for field in fields(BudgetMetrics))
_BUDGET_COALESCE_SQL = ", ".join(f"{c} = COALESCE(?, {c})" for c in _BUDGET_COLUMNS)


def _budget_params(budget: BudgetMetrics | None) -> tuple[object, ...]:
    """Bind values for ``_BUDGET_COLUMNS``, in order."""
    return (None,) * len(_BUDGET_COLUMNS) if budget is None else astuple(budget)


def _parse_metric[T](metadata: dict[str, str], key: str, parse: Callable[[str], T]) -> T | None:
    raw = metadata.get(key)
    if not raw:
        return None
    try:
        return parse(raw)
    except ValueError, ArithmeticError:
        # Every harness writes these from typed values, so this is a writer bug: loud,
        # but raising would fail the finished run whose usage this records.
        logger.error("token_metrics_malformed", field=key, value=raw)
        return None


def _sum_costs(rows: Iterable[aiosqlite.Row]) -> Decimal:
    """Exact Decimal total of the rows' ``cost_usd`` strings."""
    return sum((Decimal(r["cost_usd"]) for r in rows), ZERO)


# Each column named for a run or cycle id, and the id of each table a view
# joins to agent_runs, is a child or a link; tests/test_tracking.py holds the
# two lists to the schema. A child row belongs to that run and goes with it,
# in this order: snapshots before cycles and findings before ops_runs
# (enforced foreign keys).
RUN_CHILD_COLUMNS: tuple[tuple[str, str], ...] = (
    ("tool_calls", "run_id"),
    # Calls from before run ids carry only a cycle_id; hook calls only a run_id.
    ("tool_calls", "cycle_id"),
    ("cycle_events", "run_id"),
    ("portfolio_snapshots", "cycle_id"),
    ("ops_findings", "ops_run_id"),
    # Each run type's extension row, keyed by the run's own id.
    ("cycles", "id"),
    ("dreams", "id"),
    ("dream_screens", "id"),
    ("running_memory_history", "id"),
    ("watcher_checks", "id"),
    ("ops_runs", "id"),
)

# A link row points at a run but belongs to something else (its session, order,
# watcher or dream), so it outlives the run until its owner goes. So do
# history-search rows, though their run-holding ref column escapes the name check.
RUN_LINK_COLUMNS: frozenset[tuple[str, str]] = frozenset(
    {
        ("agent_feedback", "cycle_id"),
        ("agent_runs", "cycle_id"),
        ("agent_runs", "parent_run_id"),
        ("dreams", "delivered_cycle_id"),
        ("operator_messages", "acknowledged_cycle_id"),
        ("orders", "cycle_id"),
        ("order_versions", "cycle_id"),
        ("watchers", "cycle_id"),
        ("watchers", "optimizer_run_id"),
    }
)


@dataclass
class AgentRunHandle:
    """Handle yielded by ``RunsMixin.agent_run()``.

    Callers use ``.id`` for the run_id (e.g. to pass to MCP run context
    registration or ``log_tool_call``) and ``.writer`` as the ``EventSink``
    for the harness.  Set ``.result_json`` before exit to persist the
    agent's structured output; set ``.status`` to override the default
    ``"completed"`` status. Set ``.token_metrics`` to persist token / cost
    numbers extracted from the harness metadata, and ``.budget_metrics`` to
    persist the run tree's final tool-budget ledger.
    """

    id: str
    writer: EventWriter
    status: RunStatus = AgentRunStatus.COMPLETED
    result_json: str | None = None
    token_metrics: TokenMetrics | None = None
    budget_metrics: BudgetMetrics | None = None
    # Failure cause, persisted so roles without a domain table keep theirs.
    error: str | None = None


class RunsMixin(TrackingStoreBase):
    """Unified agent-run persistence and queries."""

    async def start_agent_run(
        self,
        *,
        run_id: str,
        agent_type: AgentRole,
        session_id: str | None,
        cycle_id: str | None,
        started_at: datetime,
        prompt: str = "",
        status: RunStatus = AgentRunStatus.RUNNING,
        parent_run_id: str | None = None,
        run_model: RunModel | None = None,
    ) -> None:
        """Insert a new agent_runs row at run start."""
        await self._write(
            "INSERT INTO agent_runs "
            "(id, agent_type, session_id, cycle_id, started_at, status, "
            "prompt, parent_run_id, created_at, build_sha, harness, model, effort) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                agent_type.value,
                session_id,
                cycle_id,
                _ts(started_at),
                status,
                prompt,
                parent_run_id,
                _now_iso(),
                self._build_sha,
                *(run_model or (None, None, None)),
            ),
        )

    async def complete_agent_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        ended_at: datetime,
        duration_ms: int | None = None,
        prompt: str | None = None,
        result_json: str | None = None,
        token_metrics: TokenMetrics | None = None,
        budget: BudgetMetrics | None = None,
        error: str | None = None,
    ) -> None:
        """Mark an agent_runs row as finished.

        Computes duration_ms from ``started_at`` when not provided.  *prompt*,
        *result_json*, and the *token_metrics* / *budget* fields are only
        overwritten when the caller passes a non-None value (COALESCE
        preserves any earlier value otherwise). Once called, the row lands
        even if the caller is then cancelled — unless it joins the caller's
        own open transaction, whose outcome decides.
        """
        tm = token_metrics or TokenMetrics()
        ended = _ts(ended_at)
        await self._write_detached(
            "UPDATE agent_runs SET ended_at = ?, status = ?, "
            "duration_ms = COALESCE("
            "  ?, CAST((julianday(?) - julianday(started_at)) * 86400000 AS INTEGER)"
            "), "
            "prompt = COALESCE(?, prompt), "
            "result_json = COALESCE(?, result_json), "
            "input_tokens = COALESCE(?, input_tokens), "
            "output_tokens = COALESCE(?, output_tokens), "
            "cache_read_input_tokens = COALESCE(?, cache_read_input_tokens), "
            "cache_creation_input_tokens = COALESCE(?, cache_creation_input_tokens), "
            "peak_context_tokens = COALESCE(?, peak_context_tokens), "
            "cost_usd = COALESCE(?, cost_usd), "
            "billed = COALESCE(?, billed), "
            f"{_BUDGET_COALESCE_SQL}, "
            "error = COALESCE(?, error) "
            "WHERE id = ?",
            (
                ended,
                status,
                duration_ms,
                ended,
                prompt,
                result_json,
                tm.input_tokens,
                tm.output_tokens,
                tm.cache_read_input_tokens,
                tm.cache_creation_input_tokens,
                tm.peak_context_tokens,
                _opt_str(tm.cost_usd),
                tm.billed,
                *_budget_params(budget),
                error,
                run_id,
            ),
        )

    async def update_agent_run(
        self,
        run_id: str,
        *,
        status: RunStatus | None = None,
        result_json: str | None = None,
        exposed_tools: list[str] | None = None,
        cycle_id: str | None = None,
        budget: BudgetMetrics | None = None,
    ) -> None:
        """Overwrite selected columns on an existing row.

        For domain agents whose outcome has its own semantic vocabulary
        (watcher checks: ``ok``/``triggered``/``error``; dream screens:
        ``approved``/``skipped``), that post-process the structured result
        after :func:`agent_run` exits (e.g. watcher's advisor-override path),
        or that predate their cycle row and link to it afterward (the
        cycle-start hook, via ``cycle_id``). The helper-managed context
        manager only knows ``completed``/``failed``/``cancelled``.  No-op if
        ``run_id`` doesn't match an existing row.
        """
        sets: list[str] = []
        params: list[object] = []
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if result_json is not None:
            sets.append("result_json = ?")
            params.append(result_json)
        if exposed_tools is not None:
            sets.append("exposed_tools = ?")
            params.append(json.dumps(exposed_tools))
        if cycle_id is not None:
            sets.append("cycle_id = ?")
            params.append(cycle_id)
        if budget is not None:
            sets.extend(f"{c} = ?" for c in _BUDGET_COLUMNS)
            params.extend(_budget_params(budget))
        if not sets:
            return
        params.append(run_id)
        await self._write(f"UPDATE agent_runs SET {', '.join(sets)} WHERE id = ?", tuple(params))

    async def _delete_runs(self, where: str, params: tuple[str, ...]) -> int:
        """Delete the agent runs matching *where*, a condition on ``agent_runs``
        bound by *params*, with every row in ``RUN_CHILD_COLUMNS``.

        Selects the runs by subquery, never a bound id list: a long-lived
        session has tens of thousands, past SQLite's variable limit on some
        builds. Returns the number of runs deleted.
        """
        runs = f"(SELECT id FROM agent_runs WHERE {where})"
        async with self._transaction():
            for table, column in RUN_CHILD_COLUMNS:
                await self._conn.execute(f"DELETE FROM {table} WHERE {column} IN {runs}", params)
            cursor = await self._conn.execute(f"DELETE FROM agent_runs WHERE {where}", params)
        return cursor.rowcount

    @asynccontextmanager
    async def agent_run(
        self,
        *,
        agent_type: AgentRole,
        session_id: str | None,
        cycle_id: str | None,
        prompt: str = "",
        run_id: str | None = None,
        parent_run_id: str | None = None,
        run_model: RunModel | None = None,
    ) -> AsyncIterator[AgentRunHandle]:
        """Manage the lifecycle of a streaming agent run.

        On entry: inserts an ``agent_runs`` row with status=running and yields
        an :class:`AgentRunHandle` with the ``run_id`` (caller-supplied or
        freshly generated) and an :class:`EventWriter` bound to it.

        On clean exit: updates the row to ``handle.status`` (default
        ``"completed"``).  On ``CancelledError`` → ``"cancelled"``.  On any
        other exception → ``"failed"`` (and re-raised).

        Pre-allocating ``run_id`` lets callers reference the row from outside
        the context manager (e.g. to write domain-row extras in a finally
        block that runs even when the body of ``async with`` raises and
        cancels before yielding control back).
        """
        if run_id is None:
            run_id = generate_id()
        started_at = _now()
        try:
            await self.start_agent_run(
                run_id=run_id,
                agent_type=agent_type,
                session_id=session_id,
                cycle_id=cycle_id,
                started_at=started_at,
                prompt=prompt,
                parent_run_id=parent_run_id,
                run_model=run_model,
            )
        except asyncio.CancelledError:
            # A cancel on the insert's COMMIT still lands the row; close it if so.
            await self.complete_agent_run(run_id, status=AgentRunStatus.CANCELLED, ended_at=_now())
            raise
        writer = EventWriter(self, run_id, role=agent_type)  # type: ignore[arg-type]
        handle = AgentRunHandle(id=run_id, writer=writer)
        try:
            yield handle
        except asyncio.CancelledError:
            handle.status = AgentRunStatus.CANCELLED
            raise
        except BaseException:
            # Catch BaseException (including SystemExit / KeyboardInterrupt) so
            # the finally-block's UPDATE writes "failed" rather than the default
            # "completed".  Re-raised immediately; nothing is swallowed.
            handle.status = AgentRunStatus.FAILED
            raise
        finally:
            await self.complete_agent_run(
                run_id,
                status=handle.status,
                ended_at=_now(),
                result_json=handle.result_json,
                token_metrics=handle.token_metrics,
                budget=handle.budget_metrics,
                error=handle.error,
            )

    async def get_agent_run(self, run_id: str) -> AgentRunRow | None:
        cursor = await self._conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,))
        row = await cursor.fetchone()
        return row_to_agent_run(row) if row else None

    async def get_latest_child_run(
        self, parent_run_id: str, agent_type: AgentRole
    ) -> AgentRunRow | None:
        """Most recent child agent_run of ``parent_run_id`` with matching type.

        Used by the watcher-check detail page to show the latest advisor
        verdict; generic so other parent → child links (deep dream →
        screening, etc.) can reuse it. Ordering matches
        ``idx_agent_runs_parent`` so SQLite can serve this from the index.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM agent_runs "
            "WHERE parent_run_id = ? AND agent_type = ? "
            "ORDER BY started_at DESC, created_at DESC LIMIT 1",
            (parent_run_id, agent_type.value),
        )
        row = await cursor.fetchone()
        return row_to_agent_run(row) if row else None

    async def list_agent_runs(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        agent_types: list[AgentRole] | None = None,
        session_id: str | None = None,
    ) -> list[AgentRunRow]:
        """List agent runs, newest first. NULL started_at rows sort last."""
        where, params = _build_filter(
            session_id=session_id,
            agent_types=[a.value for a in agent_types] if agent_types else None,
        )
        params.extend([limit, offset])
        cursor = await self._conn.execute(
            f"SELECT * FROM agent_runs {where}"
            "ORDER BY started_at DESC, created_at DESC "
            "LIMIT ? OFFSET ?",
            tuple(params),
        )
        rows = await cursor.fetchall()
        return [row_to_agent_run(r) for r in rows]

    async def list_agent_runs_started(
        self, agent_type: AgentRole, since: datetime, until: datetime
    ) -> list[AgentRunRow]:
        """Runs of *agent_type* started in ``[since, until)``, oldest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM agent_runs WHERE agent_type = ? AND started_at >= ? "
            "AND started_at < ? ORDER BY started_at",
            (agent_type, _ts(since), _ts(until)),
        )
        return [row_to_agent_run(r) for r in await cursor.fetchall()]

    async def count_agent_runs(
        self,
        *,
        agent_types: list[AgentRole] | None = None,
        session_id: str | None = None,
    ) -> int:
        where, params = _build_filter(
            session_id=session_id,
            agent_types=[a.value for a in agent_types] if agent_types else None,
        )
        return await self._count(f"SELECT COUNT(*) FROM agent_runs {where}", tuple(params))

    async def session_cost_totals(self, session_id: str) -> dict[str, int | Decimal]:
        """Aggregate token / cost totals across all agent runs for a session.

        Returned keys: ``input_tokens``, ``output_tokens``, ``cache_read_input_tokens``,
        ``cache_creation_input_tokens``, ``cost_usd``, ``billed_cost_usd`` (the part
        of ``cost_usd`` that is billed API-key spend), ``runs_with_metrics``.

        ``runs_with_metrics`` counts only runs that contributed a non-NULL
        ``cost_usd`` so callers can show "(N of M runs counted)" — scripted
        runs and pre-migration rows stay out of the aggregate.

        Costs are summed in Python with ``Decimal`` to preserve exactness;
        SQLite's SUM would promote to REAL and introduce float drift on the
        cent ($0.15 ≠ 0.05 + 0.05 + 0.05 in IEEE 754).
        """
        token_cursor = await self._conn.execute(
            "SELECT "
            "  COALESCE(SUM(input_tokens), 0) AS input_tokens, "
            "  COALESCE(SUM(output_tokens), 0) AS output_tokens, "
            "  COALESCE(SUM(cache_read_input_tokens), 0) AS cache_read_input_tokens, "
            "  COALESCE(SUM(cache_creation_input_tokens), 0) AS cache_creation_input_tokens "
            "FROM agent_runs WHERE session_id = ?",
            (session_id,),
        )
        token_row = await token_cursor.fetchone()
        if token_row is None:
            raise RuntimeError("aggregate token query returned no row")
        cost_cursor = await self._conn.execute(
            "SELECT cost_usd FROM agent_runs WHERE session_id = ? AND cost_usd IS NOT NULL",
            (session_id,),
        )
        cost_rows = list(await cost_cursor.fetchall())
        # Its own query: the billed-only partial index keeps it off the table rows.
        billed_cursor = await self._conn.execute(
            "SELECT cost_usd FROM agent_runs "
            "WHERE session_id = ? AND billed = 1 AND cost_usd IS NOT NULL",
            (session_id,),
        )
        return {
            "input_tokens": int(token_row["input_tokens"]),
            "output_tokens": int(token_row["output_tokens"]),
            "cache_read_input_tokens": int(token_row["cache_read_input_tokens"]),
            "cache_creation_input_tokens": int(token_row["cache_creation_input_tokens"]),
            "cost_usd": _sum_costs(cost_rows),
            "billed_cost_usd": _sum_costs(await billed_cursor.fetchall()),
            "runs_with_metrics": len(cost_rows),
        }

    async def billed_cost_since(self, since: datetime) -> Decimal:
        """Billed API-key spend across the runs started at or after *since*."""
        cursor = await self._conn.execute(
            "SELECT cost_usd FROM agent_runs "
            "WHERE started_at >= ? AND billed = 1 AND cost_usd IS NOT NULL",
            (_ts(since),),
        )
        return _sum_costs(await cursor.fetchall())
