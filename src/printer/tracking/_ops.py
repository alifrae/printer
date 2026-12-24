"""Ops monitor mixin — CRUD for ops_runs and ops_findings."""

from datetime import datetime
from typing import Any

from printer.support.types import AgentRole
from printer.tracking._converters import row_to_ops_finding, row_to_ops_run
from printer.tracking._helpers import _now_iso, _parse_dt, _ts, outcome_columns
from printer.tracking._runs import RunsMixin
from printer.tracking.models import (
    DEPLOY_CHURN_REASONS,
    AgentRunStatus,
    OperatorOutcome,
    OpsFindingRow,
    OpsRunRow,
    OutcomeCounts,
)


class OpsMixin(RunsMixin):
    """Ops monitor run and finding management."""

    async def save_ops_run_extras(
        self,
        run_id: str,
        *,
        assessment: str | None,
        error: str | None = None,
    ) -> None:
        """Persist ops-specific extension columns for an existing agent_runs row.

        The paired ``agent_runs`` header is managed by ``RunsMixin.agent_run()``
        — this only writes the ``ops_runs`` row.  Insert-or-update so callers
        don't care whether the row already exists.
        """
        await self._write(
            "INSERT INTO ops_runs (id, assessment, error) VALUES (?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET assessment = excluded.assessment, "
            "error = excluded.error",
            (run_id, assessment, error),
        )

    async def get_ops_runs(self, *, limit: int = 20, offset: int = 0) -> list[OpsRunRow]:
        """Get recent ops runs, most recent first."""
        cursor = await self._conn.execute(
            "SELECT * FROM ops_runs_full ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_ops_run(r) for r in rows]

    async def count_ops_runs(self) -> int:
        """Count total ops runs (including in-progress, which have no ops_runs row yet)."""
        return await self._count(
            "SELECT COUNT(*) FROM agent_runs WHERE agent_type = ?",
            (AgentRole.OPS_MONITOR.value,),
        )

    async def get_ops_run(self, run_id: str) -> OpsRunRow | None:
        """Get a single ops run by ID."""
        cursor = await self._conn.execute("SELECT * FROM ops_runs_full WHERE id = ?", (run_id,))
        row = await cursor.fetchone()
        return row_to_ops_run(row) if row else None

    async def get_latest_ops_run_time(self) -> datetime | None:
        """Get the started_at of the most recent *completed* ops run.

        Only completed runs are considered so that a failed/cancelled run
        doesn't shift the review window and skip unreviewed activity.
        """
        cursor = await self._conn.execute(
            "SELECT started_at FROM ops_runs_full "
            "WHERE status = ? ORDER BY created_at DESC LIMIT 1",
            (AgentRunStatus.COMPLETED,),
        )
        row = await cursor.fetchone()
        return _parse_dt(row[0]) if row else None

    async def get_recent_ops_run_attempts(
        self, *, limit: int = 8
    ) -> list[tuple[str, AgentRunStatus]]:
        """Get ``(started_at, status)`` of recent ops runs, newest first, any status.

        The scheduler's clock, distinct from the review window's completed-only
        :meth:`get_latest_ops_run_time`.
        """
        cursor = await self._conn.execute(
            "SELECT started_at, status FROM ops_runs_full ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [(r[0], AgentRunStatus(r[1])) for r in rows]

    # ── Findings ─────────────────────────────────────────────────────────────

    async def create_ops_findings_batch(self, findings: list[dict[str, Any]]) -> None:
        """Insert multiple findings in a batch.

        Each finding dict must include a pre-generated ``id`` key.
        """
        now = _now_iso()
        rows = [
            (
                f["id"],
                f["ops_run_id"],
                f["severity"],
                f["category"],
                f.get("session_id"),
                f.get("strategy_name"),
                f["finding"],
                f.get("recommendation"),
                f.get("evidence"),
                now,
            )
            for f in findings
        ]
        await self._writemany(
            "INSERT INTO ops_findings "
            "(id, ops_run_id, severity, category, session_id, strategy_name, "
            "finding, recommendation, evidence, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    async def get_ops_finding(self, finding_id: str) -> OpsFindingRow | None:
        """Get a single finding by ID (supports prefix match)."""
        row = await self._row_by_id_prefix("ops_findings", finding_id)
        return row_to_ops_finding(row) if row else None

    async def get_ops_findings(
        self,
        *,
        severity: str | None = None,
        since: datetime | None = None,
        open_only: bool = False,
        severity_first: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[OpsFindingRow]:
        """Get recent findings, newest first; ``severity_first`` puts critical ahead of warning.

        ``since`` keeps open ones and those raised or given an outcome at or after it;
        ``open_only`` keeps untriaged ones.
        """
        query = "SELECT * FROM ops_findings"
        clauses: list[str] = []
        params: list[object] = []
        if severity is not None:
            clauses.append("severity = ?")
            params.append(severity)
        if since is not None:
            clauses.append("(outcome IS NULL OR created_at >= ? OR outcome_at >= ?)")
            params.extend([_ts(since)] * 2)
        if open_only:
            clauses.append("outcome IS NULL")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        order = "created_at DESC"
        if severity_first:
            order = "CASE severity WHEN 'critical' THEN 0 ELSE 1 END, " + order
        query += f" ORDER BY {order} LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        cursor = await self._conn.execute(query, params)
        rows = await cursor.fetchall()
        return [row_to_ops_finding(r) for r in rows]

    async def count_ops_findings(self) -> OutcomeCounts:
        """Total findings and how many are still open, in one query."""
        cursor = await self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(outcome IS NULL), 0) FROM ops_findings"
        )
        row = await cursor.fetchone()
        return OutcomeCounts(total=row[0], open=row[1]) if row else OutcomeCounts(0, 0)

    async def set_ops_finding_outcome(
        self,
        finding_id: str,
        outcome: OperatorOutcome | None,
        *,
        note: str | None = None,
    ) -> OpsFindingRow | None:
        """Record the operator's verdict on a finding; ``None`` reopens it.

        Accepts an ID prefix. Returns the updated row, or None when the finding
        doesn't exist (or the prefix is ambiguous).
        """
        existing = await self.get_ops_finding(finding_id)
        if existing is None:
            return None
        await self._write(
            "UPDATE ops_findings SET outcome = ?, outcome_note = ?, outcome_at = ? WHERE id = ?",
            (*outcome_columns(outcome, note), existing["id"]),
        )
        self._log.info(
            "ops_finding_outcome_set",
            finding_id=existing["id"],
            outcome=outcome.value if outcome is not None else "open",
        )
        return await self.get_ops_finding(existing["id"])

    async def cancel_running_ops_runs(self) -> None:
        """Mark any RUNNING ops runs as CANCELLED (e.g. on shutdown)."""
        now = _now_iso()
        async with self._transaction():
            await self._conn.execute(
                "UPDATE ops_runs SET error = ? WHERE id IN "
                "(SELECT id FROM agent_runs WHERE status = ? AND agent_type = ?)",
                ("Shutdown", AgentRunStatus.RUNNING, AgentRole.OPS_MONITOR),
            )
            await self._conn.execute(
                "UPDATE agent_runs SET status = ?, ended_at = ? "
                "WHERE status = ? AND agent_type = ?",
                (
                    AgentRunStatus.CANCELLED,
                    now,
                    AgentRunStatus.RUNNING,
                    AgentRole.OPS_MONITOR,
                ),
            )

    async def get_ops_run_findings(self, ops_run_id: str) -> list[OpsFindingRow]:
        """Get all findings for a specific ops run."""
        cursor = await self._conn.execute(
            "SELECT * FROM ops_findings WHERE ops_run_id = ? ORDER BY created_at",
            (ops_run_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_ops_finding(r) for r in rows]

    async def get_schema_summary(self) -> str:
        """Return a compact schema summary: name(column, column, ...) per line.

        Includes views alongside tables — ``*_full`` views pre-join each domain
        table with ``agent_runs`` — plus a short footer of common query gotchas.
        """
        cursor = await self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "AND name NOT LIKE 'history\\_search\\_%' ESCAPE '\\' "
            "ORDER BY name"
        )
        names = [row[0] for row in await cursor.fetchall()]
        lines: list[str] = []
        for name in names:
            col_cursor = await self._conn.execute(f"PRAGMA table_info({name})")
            cols = [f"{row[1]} {row[2]}".rstrip() for row in await col_cursor.fetchall()]
            lines.append(f"{name}({', '.join(cols)})")
        # Each note ships in the ops prompt every run — add one only for a
        # gotcha wrong queries have actually hit.
        lines.append(
            "\nNotes:\n"
            "- The *_full views add session_id/started_at/ended_at/status to their base "
            "table — prefer them for session, status, or timing.\n"
            "- cycles, agent_runs, and sessions are keyed by `id` (not cycle_id/session_id). "
            "tool_calls has only cycle_id (no session_id); reach session via cycles_full.\n"
            "- sessions end time is `ended_at` (there is no stopped_at). cycles_full has no "
            "duration_ms — compute it from started_at/ended_at; agent_runs and tool_calls "
            "do have duration_ms.\n"
            "- a resumed session's `sessions` row keeps NO trace of the pause — resume clears "
            "ended_at/next_wake_at/restart_requested. A long gap between cycles is therefore "
            "NOT evidence of a missed wake on its own; check session_lifecycle_events for a "
            "stopped/resumed pair covering the gap. Most rows there are ordinary restarts "
            f"(reason IN {tuple(sorted(DEPLOY_CHURN_REASONS))}) — exclude those to see "
            "operator action. On any stopped row, details.restart_requested tells you which "
            "it was: true means a restart was intended (deploy), false means a crash or a "
            "deliberate stop.\n"
            "- tool_calls.subagent_name is '' for main-thread calls, never NULL — filter with "
            "`= ''` / `!= ''`; `IS NULL` matches nothing and returns no rows.\n"
            "- tool_calls rows with refused=1 are designed budget/deadline refusals and "
            "rows with benign=1 are expected domain outcomes (e.g. a position lookup "
            "while flat) — neither is a failure; exclude both "
            "(`refused = 0 AND benign = 0`) from any error-rate query.\n"
            "- tool_calls.from_script = 1 marks a call a workspace script (mcp_tools.py) "
            "made under the agent's own bearer, not the agent's turn — split on it before "
            "reading call volume as the agent's own research.\n"
            "- agent_runs of type hook and watch_script are the agent's own scripts: their "
            "tool_calls carry run_id with cycle_id NULL, and a watch_script run's cycle_id "
            "is the cycle whose sleep ran it.\n"
            "- tool_calls holds MCP tool calls only. Native harness tools (Claude's Bash, "
            "Read, WebSearch and subagent launches; GPT's web_search) appear only as "
            "cycle_events rows with event_type 'tool_call' — count those when comparing "
            "tool use across harnesses (main thread: parent_tool_use_id IS NULL; Claude's "
            "MCP names carry an mcp__<server>__ prefix).\n"
            "- history_search is an FTS5 table — filter with "
            "`WHERE history_search MATCH '\"term\"'`, not LIKE."
        )
        return "\n".join(lines)
