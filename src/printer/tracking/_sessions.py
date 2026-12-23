"""Sessions mixin — session lifecycle, resume, and cleanup."""

import shutil
from dataclasses import dataclass
from datetime import datetime

from printer.support.paths import WORKSPACES_DIR
from printer.support.types import AgentRole, MarketType
from printer.support.utils import generate_id
from printer.tracking._converters import (
    row_to_running_memory_entry,
    row_to_session,
    row_to_session_lifecycle_event,
)
from printer.tracking._helpers import _in_clause, _now, _now_iso, _parse_dt, _ts
from printer.tracking._runs import RunsMixin
from printer.tracking._search import SearchMixin
from printer.tracking.models import (
    DEPLOY_CHURN_REASONS,
    INTERRUPTED_CYCLE_ERROR,
    AgentRunStatus,
    HistorySource,
    LifecycleDetails,
    LifecycleEvent,
    ResumeReason,
    RunningMemoryEntry,
    Session,
    SessionLifecycleEvent,
    SessionStatus,
    StopReason,
)

# Each table with a session id column is a child or a link; tests/test_tracking.py
# holds the two lists to the schema. A child row belongs to the session and goes
# with it. The session's agent_runs rows go too, with their own children.
SESSION_CHILD_TABLES: tuple[str, ...] = (
    "session_positions",
    "fill_events",
    "settlements",
    "position_adjustments",
    "fee_corrections",
    "income_credits",
    "orders",
    "order_versions",
    "session_lifecycle_events",
    "portfolio_snapshots",
    "watchers",
    "notes",
    "notes_history",
    "history_search",
    "history_search_ref",
    "operator_messages",
    "agent_feedback",
)

# A link row names a session but belongs to something else: a finding to its ops run.
SESSION_LINK_TABLES: frozenset[str] = frozenset({"ops_findings"})


@dataclass(frozen=True, slots=True)
class ReapResult:
    """What the boot sweep found."""

    # Sessions, cycles and runs reaped.
    reaped: int
    # Sessions left running or sleeping with no shutdown flag: the process died
    # without a clean shutdown.
    unclean_sessions: int


class SessionsMixin(RunsMixin, SearchMixin):
    """Session CRUD, status transitions, resume logic, and cascade delete."""

    # ── Sessions ────────────────────────────────────────────────────────────

    async def create_session(
        self,
        session_id: str,
        strategy_name: str,
        harness: str,
        model: str,
        market: MarketType | frozenset[MarketType] = MarketType.STOCKS,
    ) -> str:
        """Create a new session record and return its ID."""
        now = _now_iso()
        market_str = (
            ",".join(sorted(m.value for m in market))
            if isinstance(market, frozenset)
            else market.value
        )
        await self._write(
            "INSERT INTO sessions (id, strategy_name, harness, model, "
            "started_at, status, market) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                strategy_name,
                harness,
                model,
                now,
                SessionStatus.RUNNING.value,
                market_str,
            ),
        )
        self._log.info("session_created", session_id=session_id, strategy=strategy_name)
        return session_id

    async def get_session(self, session_id: str) -> Session | None:
        """Get a session by ID."""
        cursor = await self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
        row = await cursor.fetchone()
        if not row:
            return None
        return row_to_session(row)

    async def get_sessions_bulk(self, session_ids: list[str]) -> list[Session]:
        """Get multiple sessions by ID in a single query."""
        if not session_ids:
            return []
        placeholders, params = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT * FROM sessions WHERE id IN ({placeholders})", params
        )
        rows = await cursor.fetchall()
        return [row_to_session(r) for r in rows]

    async def list_sessions(self, limit: int | None = 50, offset: int = 0) -> list[Session]:
        """List sessions, active first, then by most recent cycle within each status group
        (all with ``limit=None``)."""
        cursor = await self._conn.execute(
            "SELECT * FROM sessions "
            "ORDER BY CASE status "
            "WHEN 'running' THEN 0 WHEN 'sleeping' THEN 1 WHEN 'stopping' THEN 2 "
            "ELSE 3 END, "
            "(SELECT MAX(started_at) FROM cycles_full WHERE session_id = sessions.id) "
            "DESC NULLS LAST, "
            "started_at DESC LIMIT ? OFFSET ?",
            (-1 if limit is None else limit, offset),  # SQLite: LIMIT -1 is unbounded
        )
        rows = await cursor.fetchall()
        return [row_to_session(r) for r in rows]

    async def list_live_sessions(self, *, ended_since: datetime) -> list[Session]:
        """Sessions not stopped, plus stopped ones that ended at or after *ended_since*."""
        cursor = await self._conn.execute(
            "SELECT * FROM sessions WHERE status != ? OR ended_at >= ?",
            (SessionStatus.STOPPED.value, _ts(ended_since)),
        )
        return [row_to_session(r) for r in await cursor.fetchall()]

    async def count_sessions(self) -> int:
        """Count total sessions."""
        return await self._count("SELECT COUNT(*) FROM sessions")

    async def get_earliest_session_start(self) -> datetime | None:
        """Start time of the oldest session ever created, or None with no sessions."""
        cursor = await self._conn.execute("SELECT MIN(started_at) FROM sessions")
        row = await cursor.fetchone()
        return _parse_dt(row[0]) if row and row[0] else None

    async def mark_session_running(self, session_id: str) -> None:
        """Set session status to running and clear wake time at cycle start.

        cycle_count is incremented transactionally inside create_cycle.
        """
        await self._write(
            "UPDATE sessions SET status = 'running', next_wake_at = NULL WHERE id = ?",
            (session_id,),
        )

    async def mark_session_sleeping(self, session_id: str) -> None:
        """Set the session's status to sleeping and nothing else."""
        await self._write("UPDATE sessions SET status = 'sleeping' WHERE id = ?", (session_id,))

    async def set_next_wake_at(self, session_id: str, cycle_id: str, wake_at: datetime) -> None:
        """Record next wake time on both the session and the cycle."""
        wake_iso = _ts(wake_at)
        async with self._transaction():
            await self._conn.execute(
                "UPDATE sessions SET next_wake_at = ?, status = 'sleeping' WHERE id = ?",
                (wake_iso, session_id),
            )
            await self._conn.execute(
                "UPDATE cycles SET next_wake_at = ? WHERE id = ?",
                (wake_iso, cycle_id),
            )

    async def set_streak_starts(
        self,
        session_id: str,
        *,
        rate_limited_since: datetime | None,
        failing_since: datetime | None,
        failing_reason: str | None,
    ) -> None:
        """Record when the session's rate-limit and failure streaks began, and the
        failure streak's latest failure; None clears one."""
        await self._write(
            "UPDATE sessions SET rate_limited_since = ?, failing_since = ?, failing_reason = ? "
            "WHERE id = ?",
            (
                _ts(rate_limited_since) if rate_limited_since is not None else None,
                _ts(failing_since) if failing_since is not None else None,
                failing_reason,
                session_id,
            ),
        )

    async def mark_session_stopping(self, session_id: str) -> None:
        """Flag a session as winding down after a stop is signalled.

        Deliberately narrow: a general status setter would be a second door to
        the terminal state, bypassing the lifecycle log that
        :meth:`complete_session` is the sole writer of.
        """
        await self._write(
            "UPDATE sessions SET status = ? WHERE id = ?",
            (SessionStatus.STOPPING.value, session_id),
        )

    async def complete_session(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        reason: StopReason = StopReason.GRACEFUL,
    ) -> None:
        """Mark a session as finished, recording why in the lifecycle log.

        Idempotent: a force-stop runs both the orchestrator's shielded finally
        and the manager's task-done cleanup, and the second call must neither
        push ``ended_at`` forward nor log a transition that didn't happen.
        """
        now = _now_iso()
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT status, restart_requested, cycle_count FROM sessions WHERE id = ?",
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None or row["status"] == SessionStatus.STOPPED.value:
                return
            # Shutdown marks every session for restart before signalling the
            # stop, so the flag separates a deploy from an operator's stop —
            # no signal has to be threaded down from the manager to tell them
            # apart, and the two are worth very different attention.
            if reason is StopReason.GRACEFUL and row["restart_requested"]:
                reason = StopReason.SHUTDOWN
            await self._conn.execute(
                "UPDATE sessions SET ended_at = ?, status = ? WHERE id = ?",
                (now, status.value, session_id),
            )
            await self._append_lifecycle_event(
                session_id,
                reason,
                cycle_count=row["cycle_count"] or 0,
                created_at=now,
                details=LifecycleDetails(restart_requested=bool(row["restart_requested"])),
            )
        self._log.info("session_completed", session_id=session_id, status=status, reason=reason)

    async def _append_lifecycle_event(
        self,
        session_id: str,
        reason: StopReason | ResumeReason,
        *,
        cycle_count: int,
        created_at: str,
        details: LifecycleDetails | None = None,
    ) -> SessionLifecycleEvent:
        """Append one lifecycle row and return it.

        ``event`` is derived from the reason's type so the pair can never be
        written inconsistently.
        """
        event = LifecycleEvent.STOPPED if isinstance(reason, StopReason) else LifecycleEvent.RESUMED
        written = SessionLifecycleEvent(
            id=generate_id(),
            session_id=session_id,
            event=event,
            reason=reason.value,
            cycle_count=cycle_count,
            details=details or LifecycleDetails(),
            created_at=_parse_dt(created_at),
        )
        await self._write(
            "INSERT INTO session_lifecycle_events "
            "(id, session_id, event, reason, cycle_count, details, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                written.id,
                session_id,
                event.value,
                reason.value,
                cycle_count,
                written.details.to_json(),
                created_at,
            ),
        )
        return written

    async def get_session_lifecycle_events(
        self, session_id: str, *, exclude_deploy_churn: bool = False, limit: int = 50
    ) -> list[SessionLifecycleEvent]:
        """Stop/resume history for a session, newest first.

        Returns the whole record by default; hiding is opt-in, so a caller
        asking why a session last stopped can't be silently handed ``[]`` for
        an ordinary deploy.  *exclude_deploy_churn* drops restart stops and
        their auto-resumes — filtered in SQL because it has to happen before
        ``LIMIT``, or a page of churn buries the operator pause behind it.
        """
        query = "SELECT * FROM session_lifecycle_events WHERE session_id = ?"
        params: list[object] = [session_id]
        if exclude_deploy_churn:
            ph, churn = _in_clause(sorted(DEPLOY_CHURN_REASONS))
            query += f" AND reason NOT IN ({ph})"
            params.extend(churn)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self._conn.execute(query, params)
        return [row_to_session_lifecycle_event(row) for row in await cursor.fetchall()]

    async def get_latest_lifecycle_events(
        self, session_ids: list[str]
    ) -> dict[str, SessionLifecycleEvent]:
        """Each session's newest stop/resume record; sessions without one are absent."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            "SELECT e.* FROM sessions s "
            "INNER JOIN session_lifecycle_events e ON e.rowid = ("
            "  SELECT rowid FROM session_lifecycle_events "
            "  WHERE session_id = s.id ORDER BY created_at DESC, rowid DESC LIMIT 1"
            f") WHERE s.id IN ({ph})",
            ids,
        )
        rows = await cursor.fetchall()
        return {row["session_id"]: row_to_session_lifecycle_event(row) for row in rows}

    # ── Running memory ──────────────────────────────────────────────────

    async def get_running_memory(self, session_id: str) -> str | None:
        """Get the current running memory (latest history entry)."""
        cursor = await self._conn.execute(
            "SELECT content FROM running_memory_history_full "
            "WHERE session_id = ? ORDER BY created_at DESC LIMIT 1",
            (session_id,),
        )
        row = await cursor.fetchone()
        return row["content"] if row else None

    async def save_running_memory_content(
        self,
        *,
        run_id: str,
        cycle_number: int,
        content: str,
    ) -> None:
        """Persist light-dream memory content for an existing agent_runs row.

        The paired ``agent_runs`` header row is managed by
        ``RunsMixin.agent_run()`` — this method only writes the
        ``running_memory_history`` extension row keyed on *run_id* and
        indexes the revision for search_history.
        """
        async with self._transaction():
            await self._conn.execute(
                "INSERT INTO running_memory_history (id, cycle_number, content) VALUES (?, ?, ?)",
                (run_id, cycle_number, content),
            )
            await self._history_index_from_run(
                source=HistorySource.RUNNING_MEMORY, run_id=run_id, content=content
            )

    async def get_running_memory_history(
        self, session_id: str, *, limit: int = 20, offset: int = 0
    ) -> list[RunningMemoryEntry]:
        """Get running memory history for a session, newest first."""
        cursor = await self._conn.execute(
            "SELECT id, session_id, cycle_id, cycle_number, content, "
            "duration_ms, created_at, prompt FROM running_memory_history_full "
            "WHERE session_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (session_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_running_memory_entry(r) for r in rows]

    async def count_running_memory_history(self, session_id: str) -> int:
        """Count running memory history entries for a session."""
        return await self._count(
            "SELECT COUNT(*) FROM running_memory_history_full WHERE session_id = ?",
            (session_id,),
        )

    async def get_running_memory_entry(self, entry_id: str) -> RunningMemoryEntry | None:
        """Get a single running memory history entry by ID."""
        cursor = await self._conn.execute(
            "SELECT id, session_id, cycle_id, cycle_number, content, "
            "duration_ms, created_at, prompt FROM running_memory_history_full "
            "WHERE id = ?",
            (entry_id,),
        )
        row = await cursor.fetchone()
        return row_to_running_memory_entry(row) if row else None

    async def get_prev_running_memory_entry(
        self, entry: RunningMemoryEntry
    ) -> RunningMemoryEntry | None:
        """The running memory entry before *entry* in its session, if any."""
        cursor = await self._conn.execute(
            "SELECT id, session_id, cycle_id, cycle_number, content, "
            "duration_ms, created_at, prompt FROM running_memory_history_full "
            "WHERE session_id = ? AND created_at < ? ORDER BY created_at DESC LIMIT 1",
            (entry["session_id"], entry["created_at"]),
        )
        row = await cursor.fetchone()
        return row_to_running_memory_entry(row) if row else None

    async def get_active_session_ids(self) -> list[str]:
        """Return IDs of sessions flagged to auto-resume on startup.

        Read after :meth:`reap_stale_sessions`: graceful shutdown flags the live
        sessions, and the sweep flags the ones a crash left running or sleeping.
        STOPPING sessions without the flag are excluded — the user explicitly
        requested a stop.
        """
        cursor = await self._conn.execute("SELECT id FROM sessions WHERE restart_requested = 1")
        return [row["id"] for row in await cursor.fetchall()]

    async def reap_stale_sessions(self) -> ReapResult:
        """Mark all non-stopped sessions as stopped on startup.

        At startup no in-memory tasks exist, so every non-stopped session is
        orphaned.  Also fails any running cycles belonging to those sessions,
        and sets ``restart_requested`` on the RUNNING/SLEEPING ones it stops, so
        the resume set :meth:`get_active_session_ids` returns survives a death
        before the resume loop. Resuming clears the flag, whether it succeeds
        (:meth:`reopen_session`) or not (:meth:`clear_restart_requested`).

        Reaps ephemeral role-agent workspaces at ``WORKSPACES_DIR / run.id``
        for any non-AGENT ``agent_run`` row left ``running`` — mirrors the
        per-run cleanup in ``role_run.py`` that's skipped on crash. AGENT
        rows are excluded because the AGENT workspace lives at
        ``WORKSPACES_DIR / session_id`` and may be resumed.

        Uses a transaction so session and cycle updates are atomic.
        """
        now_iso = _now_iso()
        async with self._transaction():
            # Captured before the sweep: restart_requested is the one bit that
            # separates a clean deploy from a crash, and the sweep sets it.
            swept = await self._conn.execute(
                "SELECT id, status, restart_requested, cycle_count FROM sessions "
                "WHERE status != 'stopped'"
            )
            swept_rows = await swept.fetchall()
            mid_run = (SessionStatus.RUNNING.value, SessionStatus.SLEEPING.value)
            # Graceful shutdown flags live sessions before stopping them, so an
            # unflagged one means no shutdown ran.
            unclean_sessions = sum(
                1 for r in swept_rows if r["status"] in mid_run and not r["restart_requested"]
            )
            cursor = await self._conn.execute(
                "UPDATE sessions SET status = 'stopped', ended_at = ?, "
                "restart_requested = restart_requested OR status IN (?, ?) "
                "WHERE status != 'stopped'",
                (now_iso, *mid_run),
            )
            for r in swept_rows:
                await self._append_lifecycle_event(
                    r["id"],
                    StopReason.REAPED_ON_BOOT,
                    cycle_count=r["cycle_count"] or 0,
                    created_at=now_iso,
                    details=LifecycleDetails(restart_requested=bool(r["restart_requested"])),
                )
            # cycles.error mirrors agent_runs.status here because the reaper
            # bypasses complete_cycle() (the only path that normally writes it).
            # Run before the status flip so the running predicate still matches.
            await self._conn.execute(
                "UPDATE cycles SET error = ? "
                "WHERE id IN ("
                "SELECT id FROM agent_runs "
                "WHERE status = 'running' AND agent_type = ? "
                "AND session_id IN (SELECT id FROM sessions WHERE status = 'stopped'))",
                (INTERRUPTED_CYCLE_ERROR, AgentRole.AGENT.value),
            )
            cursor2 = await self._conn.execute(
                "UPDATE agent_runs SET status = 'failed', ended_at = ? "
                "WHERE status = 'running' AND agent_type = ? "
                "AND session_id IN (SELECT id FROM sessions WHERE status = 'stopped')",
                (now_iso, AgentRole.AGENT.value),
            )
            stale = await self._conn.execute(
                "SELECT id, agent_type FROM agent_runs "
                "WHERE status = 'running' AND agent_type IN (?, ?)",
                (AgentRole.DREAMER.value, AgentRole.OPS_MONITOR.value),
            )
            stale_by_type: dict[str, list[str]] = {}
            for row in await stale.fetchall():
                stale_by_type.setdefault(row["agent_type"], []).append(row["id"])
            dream_ids = stale_by_type.get(AgentRole.DREAMER.value, [])
            ops_ids = stale_by_type.get(AgentRole.OPS_MONITOR.value, [])
            if dream_ids:
                ph, ids = _in_clause(dream_ids)
                await self._conn.execute(
                    f"UPDATE dreams SET error = 'Stale' WHERE id IN ({ph})", ids
                )
            if ops_ids:
                ph, ids = _in_clause(ops_ids)
                await self._conn.execute(
                    f"UPDATE ops_runs SET error = 'Stale' WHERE id IN ({ph})", ids
                )
            # AGENT runs are skipped — their workspace is keyed by session_id
            # (not agent_run.id) and a session may be resumed.
            ephemeral_runs = await self._conn.execute(
                "SELECT id FROM agent_runs WHERE status = 'running' AND agent_type != ?",
                (AgentRole.AGENT.value,),
            )
            ephemeral_run_ids = [row["id"] for row in await ephemeral_runs.fetchall()]
            # One UPDATE covers every agent_type.
            cursor3 = await self._conn.execute(
                "UPDATE agent_runs SET status = ?, ended_at = ? WHERE status = 'running'",
                (AgentRunStatus.CANCELLED, now_iso),
            )
            reaped = cursor.rowcount + cursor2.rowcount + cursor3.rowcount
        for run_id in ephemeral_run_ids:
            shutil.rmtree(WORKSPACES_DIR / run_id, ignore_errors=True)
        if reaped > 0:
            self._log.info(
                "sessions_reaped",
                count=reaped,
                unclean_sessions=unclean_sessions,
                workspaces_reaped=len(ephemeral_run_ids),
            )
        return ReapResult(reaped=reaped, unclean_sessions=unclean_sessions)

    async def clear_restart_requested(self, session_id: str) -> None:
        """Drop a session's auto-resume flag, so a resume that failed isn't retried every boot."""
        await self._write("UPDATE sessions SET restart_requested = 0 WHERE id = ?", (session_id,))

    async def mark_sessions_for_restart(self, session_ids: list[str]) -> None:
        """Mark sessions for auto-resume on next startup. The flag is independent of
        the session's status, so a stop that follows keeps it."""
        if not session_ids:
            return
        ph, ids = _in_clause(session_ids)
        await self._write(
            f"UPDATE sessions SET restart_requested = 1 WHERE id IN ({ph})",
            ids,
        )
        self._log.info("sessions_marked_for_restart", count=len(session_ids))

    # ── Resume ──────────────────────────────────────────────────────────────

    async def reopen_session(
        self,
        session_id: str,
        *,
        harness: str,
        model: str,
        reason: ResumeReason = ResumeReason.OPERATOR,
    ) -> SessionLifecycleEvent | None:
        """Reopen a stopped session for resumption, returning the resume record.

        Refreshes ``harness``/``model`` from the resolved strategy — config may
        have changed while the session was stopped, and resume is the point
        where new config takes effect.

        The lifecycle row goes in first: the UPDATE below erases ``ended_at``,
        which is the only record of how long the pause was.  That makes this
        the sole owner of the pause measurement — callers read
        ``details["pause_seconds"]`` off the returned row rather than deriving
        it again from a ``Session`` snapshot.
        """
        now = _now_iso()
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT ended_at, cycle_count FROM sessions WHERE id = ? AND status = 'stopped'",
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            details = LifecycleDetails()
            if row["ended_at"]:
                details.pause_seconds = int((_now() - _parse_dt(row["ended_at"])).total_seconds())
            written = await self._append_lifecycle_event(
                session_id,
                reason,
                cycle_count=row["cycle_count"] or 0,
                created_at=now,
                details=details,
            )
            # An operator resume is a deliberate retry: the rate-limit and failure
            # streaks restart rather than counting the time the session sat stopped.
            operator = reason is ResumeReason.OPERATOR
            await self._conn.execute(
                "UPDATE sessions SET ended_at = NULL, status = 'running', "
                "next_wake_at = NULL, restart_requested = 0, harness = ?, model = ?, "
                "rate_limited_since = CASE WHEN ? THEN NULL ELSE rate_limited_since END, "
                "failing_since = CASE WHEN ? THEN NULL ELSE failing_since END, "
                "failing_reason = CASE WHEN ? THEN NULL ELSE failing_reason END "
                "WHERE id = ? AND status = 'stopped'",
                (harness, model, operator, operator, operator, session_id),
            )
        self._log.info(
            "session_reopened", session_id=session_id, harness=harness, model=model, reason=reason
        )
        return written

    # ── Cleanup ─────────────────────────────────────────────────────────────

    async def delete_session(self, session_id: str) -> bool:
        """Delete a stopped session and all related data (manual cascade).

        Uses an explicit transaction so a crash mid-delete cannot leave
        partially deleted children.  Returns True if deleted, False if not
        found or not stopped.
        """
        session = await self.get_session(session_id)
        if session is None or session.status != SessionStatus.STOPPED:
            return False

        # Captured for the deletion log: the session's total_pnl drops out of
        # the NEXT aggregate sentinel snapshot, so the aggregate P&L calendar
        # shows a step of this size on deletion day — this is the operator's
        # reconciliation breadcrumb.
        cursor = await self._conn.execute(
            "SELECT total_pnl FROM portfolio_snapshots WHERE session_id = ? "
            "ORDER BY timestamp DESC LIMIT 1",
            (session_id,),
        )
        last_snap = await cursor.fetchone()
        last_total_pnl = last_snap["total_pnl"] if last_snap else None

        async with self._transaction():
            await self._delete_runs("session_id = ?", (session_id,))
            # Checks before their watchers (enforced foreign key).
            await self._conn.execute(
                "DELETE FROM watcher_checks "
                "WHERE watcher_id IN (SELECT id FROM watchers WHERE session_id = ?)",
                (session_id,),
            )
            for table in SESSION_CHILD_TABLES:
                await self._conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session_id,))
            await self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

        # Cleanup workspace directory (outside transaction — filesystem, not DB)
        workspace = WORKSPACES_DIR / session_id
        if workspace.is_dir():
            shutil.rmtree(workspace, ignore_errors=True)

        self._log.info("session_deleted", session_id=session_id, last_total_pnl=last_total_pnl)
        return True
