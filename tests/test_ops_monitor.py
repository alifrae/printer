"""Tests for the ops monitor — system-level behavior analysis."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import structlog

from printer.agents.background.ops_monitor import (
    PRIOR_FINDINGS_WINDOW,
    OpsFinding,
    OpsReport,
    _build_finding_body,
    _build_overview_body,
    _build_user_prompt,
    _create_ops_harness,
    _format_outcome_summary,
    _format_recurring_issues,
    _format_triaged_findings,
    _send_ops_report_alert,
    has_reviewable_sessions,
    maybe_ops_review,
    ops_harness,
    ops_run_context,
    render_system_prompt,
)
from printer.config import Settings
from printer.core.readiness import SignIn
from printer.harnesses.base import AgentResult
from printer.mcp.run_context import RunContextRegistry
from printer.prompts.template import render
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.model_config import RoleConfig, RoleDefaults
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.types import AgentHarnessType, AgentRole, ToolAccess
from printer.tracking.models import AgentRunStatus, OperatorOutcome, StopReason
from printer.tracking.store import TrackingStore
from tests.agent_fakes import FakeOpenAIAuth
from tests.helpers import (
    complete_seeded_ops_run,
    harness_mock,
    seed_ops_attempt,
    seed_ops_finding,
    seed_ops_run,
    seed_session,
    seed_stopped_session,
)

# ── Model tests ──────────────────────────────────────────────────────────────


class TestOpsModels:
    def test_ops_finding_parse(self) -> None:
        f = OpsFinding(
            severity="critical",
            category="agent_behavior",
            session_id="abc123",
            strategy_name="test-strat",
            finding="Agent repeated same mistake 5 times",
            recommendation="Add note to avoid this pattern",
        )
        assert f.severity == "critical"
        assert f.session_id == "abc123"

    def test_ops_finding_minimal(self) -> None:
        f = OpsFinding(
            severity="warning",
            category="system_health",
            finding="Reconciliation drift detected",
        )
        assert f.session_id is None
        assert f.recommendation is None
        assert f.evidence is None

    def test_ops_finding_with_evidence(self) -> None:
        f = OpsFinding(
            severity="critical",
            category="tool_usage",
            finding="get_quote failing consistently",
            evidence="12 failures in cycles abc1, abc2, abc3 between 02:00-04:00 UTC",
        )
        assert f.evidence is not None
        assert "abc1" in f.evidence

    def test_ops_report_parse(self) -> None:
        report = OpsReport(
            assessment="System healthy, minor issues found",
            findings=[
                OpsFinding(
                    severity="warning",
                    category="trading_anomaly",
                    finding="High error rate on get_quote tool",
                    recommendation="Check Alpaca API status",
                ),
            ],
        )
        assert len(report.findings) == 1
        assert report.findings[0].severity == "warning"

    def test_ops_report_empty_findings(self) -> None:
        report = OpsReport(assessment="Nothing to report")
        assert report.findings == []

    def test_ops_report_from_json(self) -> None:
        raw = (
            '{"assessment": "OK", "findings": ['
            '{"severity": "warning", "category": "system_health", '
            '"finding": "Drift detected", "recommendation": "Investigate"}'
            "]}"
        )
        report = OpsReport.model_validate_json(raw)
        assert report.assessment == "OK"
        assert len(report.findings) == 1

    def test_ops_finding_rejects_info_severity(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            OpsFinding(
                severity="info",  # type: ignore[arg-type]
                category="system_health",
                finding="No longer accepted",
            )


# ── Harness creation ─────────────────────────────────────────────────────────


class TestOpsHarnessCreation:
    def test_its_harness_setting_wins(self) -> None:
        settings = Settings(models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP)))
        signed_in = {AgentHarnessType.CUSTOM_OPENAI: SignIn("ChatGPT plan", confirmed=True)}
        assert ops_harness(settings, signed_in) is AgentHarnessType.NOOP
        harness = _create_ops_harness(settings, AgentHarnessType.NOOP)
        assert (harness.harness_type, harness.model) == (AgentHarnessType.NOOP, "noop")

    @pytest.mark.parametrize(
        ("signed_in", "runs_on"),
        [
            # Claude first.
            (
                AgentHarnessType.CLAUDE_AGENT_SDK,
                (AgentHarnessType.CLAUDE_AGENT_SDK, "claude-opus-5-5", "high"),
            ),
            (
                AgentHarnessType.CUSTOM_OPENAI,
                (AgentHarnessType.CUSTOM_OPENAI, "gpt-6.2-sol", "max"),
            ),
            (None, None),
        ],
        ids=["claude", "custom-openai", "no-sign-in"],
    )
    def test_otherwise_it_runs_on_the_signed_in_harness(
        self, signed_in: AgentHarnessType | None, runs_on: tuple[str, str, str] | None
    ) -> None:
        found = {} if signed_in is None else {signed_in: SignIn("signed in", confirmed=True)}
        harness_type = ops_harness(Settings(), found)
        if runs_on is None:
            assert harness_type is None
            return
        assert harness_type is not None
        harness = _create_ops_harness(Settings(), harness_type, openai_auth=FakeOpenAIAuth())
        assert (harness.harness_type, harness.model, harness.effort) == runs_on

    @pytest.mark.parametrize(
        ("named", "scheduled", "runs_on"),
        [
            (None, False, AgentHarnessType.CLAUDE_AGENT_SDK),
            (None, True, None),
            (AgentHarnessType.CLAUDE_AGENT_SDK, True, AgentHarnessType.CLAUDE_AGENT_SDK),
        ],
        ids=["started-by-hand", "scheduled", "scheduled-on-the-named-harness"],
    )
    def test_a_scheduled_review_takes_the_machines_own_login_only_when_named(
        self,
        named: AgentHarnessType | None,
        scheduled: bool,
        runs_on: AgentHarnessType | None,
    ) -> None:
        """The machine's own Claude Code login is the person's: a review no one started
        runs on it only when MODELS__OPS__HARNESS names Claude."""
        settings = Settings(models=RoleDefaults(ops=RoleConfig(harness=named)))
        machine_login = SignIn(
            "signed in through Claude Code's own login", confirmed=True, machine_login=True
        )
        found = {AgentHarnessType.CLAUDE_AGENT_SDK: machine_login}
        assert ops_harness(settings, found, scheduled=scheduled) is runs_on


class TestOpsTools:
    """The ops monitor reads the database, logs and source on either harness: Claude's
    CLI brings its own read tools (and its shell where the deployment is unrestricted);
    custom_openai's are MCP tools, which its context grants it, its writes never."""

    @pytest.mark.parametrize(
        ("harness", "shell", "tools"),
        [
            (AgentHarnessType.CLAUDE_AGENT_SDK, True, ["query_database", "submit_output"]),
            (
                AgentHarnessType.CUSTOM_OPENAI,
                False,
                ["glob", "grep", "query_database", "read_file", "submit_output", "task_status"],
            ),
            (
                AgentHarnessType.CUSTOM_OPENAI,
                True,
                [
                    "bash",
                    "glob",
                    "grep",
                    "query_database",
                    "read_file",
                    "submit_output",
                    "task_status",
                ],
            ),
        ],
        ids=["claude", "custom-openai", "custom-openai-shell"],
    )
    async def test_its_tools(
        self,
        tracking_store: TrackingStore,
        harness: AgentHarnessType,
        shell: bool,
        tools: list[str],
    ) -> None:
        from printer.mcp.auth import compute_run_context_tools
        from tests.golden_suite import bound_role_context
        from tests.helpers import make_populated_registry

        settings = Settings(unrestricted=shell)
        registry = await make_populated_registry(settings=settings, store=tracking_store)
        agent = _create_ops_harness(settings, harness, openai_auth=FakeOpenAIAuth())
        context = bound_role_context(ops_run_context(agent, shell=shell), OpsReport)
        assert compute_run_context_tools(registry, context, settings) == tools


# ── User prompt ──────────────────────────────────────────────────────────────


class TestUserPrompt:
    async def test_first_run_prompt(self, tracking_store: TrackingStore) -> None:
        prompt = await _build_user_prompt(tracking_store, None)
        assert "first ops review" in prompt.lower()
        assert "(last 24 hours)" in prompt
        assert "No sessions found" in prompt or "Active Sessions" in prompt

    async def test_subsequent_run_prompt(self, tracking_store: TrackingStore) -> None:
        prompt = await _build_user_prompt(tracking_store, datetime(2026, 1, 1, tzinfo=UTC))
        assert "Review activity since last ops review at 2026-01-01T00:00:00+00:00." in prompt


# ── Idle gate ────────────────────────────────────────────────────────────────


class TestHasReviewableSessions:
    """Whether a session was live in the window the next scheduled review covers."""

    async def test_no_sessions(self, tracking_store: TrackingStore) -> None:
        assert not await has_reviewable_sessions(tracking_store)

    async def test_a_sleeping_session(self, tracking_store: TrackingStore) -> None:
        session_id = await seed_session(tracking_store)
        await tracking_store.set_next_wake_at(
            session_id, "cyc", datetime.now(UTC) + timedelta(hours=1)
        )
        assert await has_reviewable_sessions(tracking_store)

    async def test_auto_stopped_after_the_last_completed_review(
        self, tracking_store: TrackingStore
    ) -> None:
        """Every session stopped by the failure policy: the review that finds why runs."""
        await seed_ops_attempt(
            tracking_store, "c1", ago=timedelta(hours=10), status=AgentRunStatus.COMPLETED
        )
        await seed_stopped_session(
            tracking_store, ended_hours_ago=2, reason=StopReason.AUTO_STOP_FAILURES
        )
        assert await has_reviewable_sessions(tracking_store)

    async def test_a_stop_the_last_completed_review_already_covered(
        self, tracking_store: TrackingStore
    ) -> None:
        await seed_stopped_session(tracking_store, ended_hours_ago=10)
        await seed_ops_attempt(
            tracking_store, "c1", ago=timedelta(hours=2), status=AgentRunStatus.COMPLETED
        )
        assert not await has_reviewable_sessions(tracking_store)

    @pytest.mark.parametrize("status", [AgentRunStatus.FAILED, AgentRunStatus.CANCELLED])
    async def test_an_unfinished_review_leaves_the_window_open(
        self, tracking_store: TrackingStore, status: AgentRunStatus
    ) -> None:
        await seed_ops_attempt(
            tracking_store, "c1", ago=timedelta(hours=10), status=AgentRunStatus.COMPLETED
        )
        await seed_stopped_session(tracking_store, ended_hours_ago=5)
        await seed_ops_attempt(tracking_store, "x1", ago=timedelta(hours=1), status=status)
        assert await has_reviewable_sessions(tracking_store)

    @pytest.mark.parametrize(("hours_ago", "reviewable"), [(48, False), (1, True)])
    async def test_before_any_completed_review_the_first_window_applies(
        self, tracking_store: TrackingStore, hours_ago: int, reviewable: bool
    ) -> None:
        await seed_stopped_session(tracking_store, ended_hours_ago=hours_ago)
        assert await has_reviewable_sessions(tracking_store) is reviewable


# ── Alert sending ────────────────────────────────────────────────────────────


class TestAlertSending:
    async def test_findings_report_sends_overview_and_per_finding(self) -> None:
        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        report = OpsReport(
            assessment="Issues found",
            findings=[
                OpsFinding(
                    severity="critical",
                    category="system_health",
                    finding="Database disk full",
                    recommendation="Clean up old data",
                ),
                OpsFinding(
                    severity="warning",
                    category="tool_usage",
                    finding="High error rate on get_quote",
                    recommendation="Check Alpaca status",
                ),
            ],
        )
        await _send_ops_report_alert(
            report=report,
            finding_ids=["fid1", "fid2"],
            status=AgentRunStatus.COMPLETED,
            error=None,
            alert_manager=alert_manager,
            log=structlog.get_logger(),
        )

        # Overview + per-finding messages for both
        assert alert_manager.send.call_count == 3

        # Overview message
        overview = alert_manager.send.call_args_list[0]
        assert overview.args[0] == AlertEvent.OPS_REPORT
        assert "2 findings" in overview.args[1]
        assert overview.kwargs["severity"] == "critical"
        assert overview.kwargs["skip_cooldown"] is True
        assert "Issues found" in overview.args[2]

        # Critical finding message
        finding_call = alert_manager.send.call_args_list[1]
        assert "Critical" in finding_call.args[1]
        assert "Database disk full" in finding_call.args[2]
        assert "fid1" in finding_call.args[2]
        assert finding_call.kwargs["skip_cooldown"] is True

        # Warning finding message
        warning_call = alert_manager.send.call_args_list[2]
        assert "Warning" in warning_call.args[1]
        assert "High error rate" in warning_call.args[2]

    async def test_per_finding_alerts_are_sequential(self) -> None:
        """Per-finding sends run one at a time, not concurrently, to respect rate limits."""
        alert_manager = AlertManager(None)
        in_flight = 0
        max_in_flight = 0

        async def fake_send(*_args: object, **_kwargs: object) -> None:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            # Yield so a parallel scheduler could interleave another send.
            await asyncio.sleep(0)
            in_flight -= 1

        alert_manager.send = AsyncMock(side_effect=fake_send)  # type: ignore[method-assign]

        report = OpsReport(
            assessment="Issues",
            findings=[
                OpsFinding(severity="warning", category="tool_usage", finding=f"f{i}")
                for i in range(4)
            ],
        )
        await _send_ops_report_alert(
            report=report,
            finding_ids=[f"id{i}" for i in range(4)],
            status=AgentRunStatus.COMPLETED,
            error=None,
            alert_manager=alert_manager,
            log=structlog.get_logger(),
        )

        # Overview + 4 findings = 5 calls, never more than one running at once.
        assert alert_manager.send.call_count == 5
        assert max_in_flight == 1

    async def test_finding_alert_budget_drops_tail_without_raising(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Webhook-throttled sends stop at the fan-out budget — findings are
        already persisted, so the tail is dropped, not retried forever."""
        import printer.agents.background.ops_monitor as ops_module

        monkeypatch.setattr(ops_module, "_FINDING_ALERT_BUDGET", 0.05)
        alert_manager = AlertManager(None)

        async def slow_send(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(0.04)

        alert_manager.send = AsyncMock(side_effect=slow_send)  # type: ignore[method-assign]
        report = OpsReport(
            assessment="Issues",
            findings=[
                OpsFinding(severity="warning", category="tool_usage", finding=f"f{i}")
                for i in range(10)
            ],
        )
        await _send_ops_report_alert(
            report=report,
            finding_ids=[f"id{i}" for i in range(10)],
            status=AgentRunStatus.COMPLETED,
            error=None,
            alert_manager=alert_manager,
            log=structlog.get_logger(),
        )
        # Overview + some findings, but nowhere near all 10 — and no raise.
        assert alert_manager.send.call_count < 11

    async def test_all_clear_report(self) -> None:
        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        report = OpsReport(assessment="System healthy", findings=[])
        await _send_ops_report_alert(
            report=report,
            finding_ids=[],
            status=AgentRunStatus.COMPLETED,
            error=None,
            alert_manager=alert_manager,
            log=structlog.get_logger(),
        )
        alert_manager.send.assert_called_once()
        call_args = alert_manager.send.call_args
        assert call_args.args[0] == AlertEvent.OPS_REPORT
        assert "All Clear" in call_args.args[1]
        assert call_args.kwargs["severity"] == "info"
        assert call_args.kwargs["skip_cooldown"] is True
        assert "System healthy" in call_args.args[2]

    async def test_failure_report(self) -> None:
        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        await _send_ops_report_alert(
            report=None,
            finding_ids=[],
            status=AgentRunStatus.FAILED,
            error="API timeout",
            alert_manager=alert_manager,
            log=structlog.get_logger(),
        )
        alert_manager.send.assert_called_once()
        call_args = alert_manager.send.call_args
        assert call_args.args[0] == AlertEvent.OPS_REPORT
        assert "Failed" in call_args.args[1]
        assert "API timeout" in call_args.args[2]
        assert call_args.kwargs["severity"] == "warning"
        assert call_args.kwargs["skip_cooldown"] is True


class TestBuildOverviewBody:
    def test_overview_with_findings(self) -> None:
        findings = [
            OpsFinding(severity="critical", category="agent_behavior", finding="Agent stuck"),
            OpsFinding(severity="warning", category="system_health", finding="Drift detected"),
        ]
        body = _build_overview_body(assessment="Issues", findings=findings)
        assert "Issues" in body
        assert "1 critical" in body
        assert "1 warning" in body
        # Individual findings are NOT in the overview
        assert "Agent stuck" not in body

    def test_no_findings(self) -> None:
        body = _build_overview_body(assessment="All good", findings=[])
        assert body == "All good"

    def test_no_assessment(self) -> None:
        findings = [
            OpsFinding(severity="warning", category="system_health", finding="Issue"),
        ]
        body = _build_overview_body(assessment=None, findings=findings)
        assert "1 warning" in body


class TestBuildFindingBody:
    def test_full_finding(self) -> None:
        finding = OpsFinding(
            severity="critical",
            category="agent_behavior",
            finding="Agent stuck",
            recommendation="Restart",
            evidence="Cycle abc123",
        )
        body = _build_finding_body(finding, "fid1")
        assert "Critical" in body
        assert "agent_behavior" in body
        assert "Agent stuck" in body
        assert "Restart" in body
        assert "Cycle abc123" in body
        assert "fid1" in body

    def test_minimal_finding(self) -> None:
        finding = OpsFinding(
            severity="warning",
            category="system_health",
            finding="High memory",
        )
        body = _build_finding_body(finding, "fid2")
        assert "Warning" in body
        assert "High memory" in body
        assert "fid2" in body
        assert "Evidence" not in body


# ── Tracking mixin ───────────────────────────────────────────────────────────


class TestFormatRecurringIssues:
    def test_empty_returns_placeholder(self) -> None:
        assert _format_recurring_issues([]) == "_No recurring issues from prior reviews._"

    def test_groups_by_category_and_strategy(self) -> None:
        rows = [
            {
                "id": "f1",
                "category": "risk_pattern",
                "strategy_name": "example-crypto-trader",
                "finding": "Orphan BMI order still open",
                "created_at": "2026-04-30T12:00:00",
            },
            {
                "id": "f2",
                "category": "risk_pattern",
                "strategy_name": "example-crypto-trader",
                "finding": "Orphan BMI order still open (day 5)",
                "created_at": "2026-04-25T12:00:00",
            },
            {
                "id": "f3",
                "category": "system_health",
                "strategy_name": None,
                "finding": "Codex harness instability",
                "created_at": "2026-04-29T12:00:00",
            },
        ]
        out = _format_recurring_issues(rows)  # type: ignore[arg-type]
        # Group with 2 occurrences
        assert "[risk_pattern] strategy=example-crypto-trader: 2 findings" in out
        assert "since 2026-04-25" in out
        assert "last 2026-04-30" in out
        # Group with 1 occurrence (singular)
        assert "[system_health] strategy=—: 1 finding " in out
        # Snippet from most recent finding
        assert "Orphan BMI order still open" in out
        # The prior snippet renders too — a correction and the claim it
        # corrects are both visible, and two unrelated findings sharing a
        # (category, strategy) key can't masquerade as one recurrence.
        assert 'prior (2026-04-25): "Orphan BMI order still open (day 5)"' in out


def _triaged_row(
    fid: str,
    outcome: str,
    *,
    note: str | None = None,
    at: str = "2026-09-20T14:05:12+00:00",
    category: str = "system_health",
    strategy: str | None = None,
    finding: str = "Watcher precision is poor",
) -> dict[str, object]:
    return {
        "id": fid,
        "category": category,
        "strategy_name": strategy,
        "finding": finding,
        "created_at": "2026-09-19T00:00:00",
        "outcome": outcome,
        "outcome_note": note,
        "outcome_at": at,
    }


class TestFormatTriagedFindings:
    def test_empty_returns_placeholder(self) -> None:
        assert _format_triaged_findings([]) == "_No triaged findings._"

    def test_resolved_line_has_minute_time_short_id_and_note(self) -> None:
        rows = [_triaged_row("f73099c5abcd", "resolved", note="fixed: reverted, 75267f7")]
        out = _format_triaged_findings(rows)  # type: ignore[arg-type]
        assert out == (
            "  - resolved 2026-09-20 14:05 UTC [system_health] strategy=— (f73099c5): "
            '"Watcher precision is poor" — note: "fixed: reverted, 75267f7"'
        )

    def test_dismissed_label_and_no_note_suffix(self) -> None:
        rows = [_triaged_row("19936c31abcd", "dismissed", strategy="example-prediction-trader")]
        out = _format_triaged_findings(rows)  # type: ignore[arg-type]
        assert out.startswith("  - dismissed (not useful) 2026-09-20 14:05 UTC [system_health]")
        assert "strategy=example-prediction-trader (19936c31)" in out
        assert "note:" not in out

    def test_keeps_input_order_without_cap(self) -> None:
        rows = [_triaged_row(f"f{i:07d}", "dismissed") for i in range(120)]
        out = _format_triaged_findings(rows)  # type: ignore[arg-type]
        lines = out.splitlines()
        assert len(lines) == 120
        assert "(f0000000)" in lines[0]
        assert "(f0000119)" in lines[-1]


class TestFormatOutcomeSummary:
    def test_empty(self) -> None:
        assert _format_outcome_summary([]) == "No open or recent findings from prior reviews."

    def test_counts_each_outcome(self) -> None:
        rows = [
            _triaged_row("a", "resolved"),
            _triaged_row("b", "dismissed"),
            _triaged_row("c", "dismissed"),
            {**_triaged_row("d", "resolved"), "outcome": None},
        ]
        assert _format_outcome_summary(rows) == (  # type: ignore[arg-type]
            "Operator outcomes on 4 findings: 1 resolved, 2 dismissed, 1 open."
        )


class TestOpsTracking:
    async def test_create_and_get_ops_run(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run1", datetime(2026, 1, 1, tzinfo=UTC))
        run = await tracking_store.get_ops_run("run1")
        assert run is not None
        assert run["status"] == AgentRunStatus.RUNNING

    async def test_complete_ops_run(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run2", datetime(2026, 1, 1, tzinfo=UTC))
        await complete_seeded_ops_run(
            tracking_store,
            "run2",
            status=AgentRunStatus.COMPLETED,
            assessment="All good",
            duration_ms=300000,
            prompt="test prompt",
        )
        run = await tracking_store.get_ops_run("run2")
        assert run is not None
        assert run["status"] == AgentRunStatus.COMPLETED
        assert run["assessment"] == "All good"
        assert run["duration_ms"] == 300000
        assert run["prompt"] == "test prompt"

    async def test_get_ops_runs_ordering(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run3", datetime(2026, 1, 1, tzinfo=UTC))
        await seed_ops_run(tracking_store, "run4", datetime(2026, 1, 2, tzinfo=UTC))
        runs = await tracking_store.get_ops_runs(limit=10)
        assert len(runs) >= 2
        # Most recent first
        assert runs[0]["id"] == "run4"

    async def test_in_progress_ops_run_visible(self, tracking_store: TrackingStore) -> None:
        # In production, the ops_runs row is only inserted in the finally block
        # of maybe_ops_review.  While the agent is running, only the agent_runs
        # row exists — the listing view must still surface it.
        await tracking_store.start_agent_run(
            run_id="run-in-progress",
            agent_type=AgentRole.OPS_MONITOR,
            session_id=None,
            cycle_id=None,
            started_at=datetime(2026, 1, 3, tzinfo=UTC),
        )

        runs = await tracking_store.get_ops_runs(limit=10)
        in_progress = next((r for r in runs if r["id"] == "run-in-progress"), None)
        assert in_progress is not None
        assert in_progress["status"] == AgentRunStatus.RUNNING
        assert in_progress["assessment"] is None
        assert in_progress["error"] is None
        assert in_progress["duration_ms"] is None

        assert await tracking_store.count_ops_runs() >= 1

        # Once extras are saved, the same row should still be present.
        await tracking_store.save_ops_run_extras("run-in-progress", assessment="Done", error=None)
        runs = await tracking_store.get_ops_runs(limit=10)
        finished = next((r for r in runs if r["id"] == "run-in-progress"), None)
        assert finished is not None
        assert finished["assessment"] == "Done"

    async def test_latest_ops_run_time(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run5", datetime(2026, 3, 1, tzinfo=UTC))
        # RUNNING runs are excluded — only completed runs count
        latest = await tracking_store.get_latest_ops_run_time()
        assert latest is None

        # After completing, the run should be returned
        await complete_seeded_ops_run(
            tracking_store,
            "run5",
            status=AgentRunStatus.COMPLETED,
            assessment="All good",
            duration_ms=1000,
            prompt="test",
        )
        latest = await tracking_store.get_latest_ops_run_time()
        assert latest == datetime(2026, 3, 1, tzinfo=UTC)

    async def test_recent_ops_run_attempts_include_incomplete_runs(
        self, tracking_store: TrackingStore
    ) -> None:
        """The scheduler's clock counts attempts, not just successes."""
        await seed_ops_run(tracking_store, "attempt1", datetime(2026, 3, 1, tzinfo=UTC))
        await complete_seeded_ops_run(
            tracking_store,
            "attempt1",
            status=AgentRunStatus.COMPLETED,
            assessment="ok",
            duration_ms=1000,
            prompt="test",
        )
        await seed_ops_run(tracking_store, "attempt2", datetime(2026, 3, 1, 12, tzinfo=UTC))
        await tracking_store.cancel_running_ops_runs()

        attempts = await tracking_store.get_recent_ops_run_attempts()
        assert attempts[0] == ("2026-03-01T12:00:00+00:00", AgentRunStatus.CANCELLED)
        assert attempts[1] == ("2026-03-01T00:00:00+00:00", AgentRunStatus.COMPLETED)
        # The review window is unaffected — it still anchors on the completed run.
        assert await tracking_store.get_latest_ops_run_time() == datetime(2026, 3, 1, tzinfo=UTC)

    async def test_cancel_running_ops_runs(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run-cancel", datetime(2026, 1, 1, tzinfo=UTC))
        run = await tracking_store.get_ops_run("run-cancel")
        assert run is not None
        assert run["status"] == AgentRunStatus.RUNNING

        await tracking_store.cancel_running_ops_runs()

        run = await tracking_store.get_ops_run("run-cancel")
        assert run is not None
        assert run["status"] == AgentRunStatus.CANCELLED
        assert run["error"] == "Shutdown"
        assert run["ended_at"] is not None

    async def test_findings_batch_and_query(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run6", datetime(2026, 1, 1, tzinfo=UTC))
        findings = [
            {
                "id": "f1",
                "ops_run_id": "run6",
                "severity": "critical",
                "category": "test",
                "finding": "Test finding 1",
                "recommendation": "Fix it",
                "evidence": "Cycle abc123 failed 3 times in a row",
            },
            {
                "id": "f2",
                "ops_run_id": "run6",
                "severity": "info",
                "category": "test",
                "finding": "Test finding 2",
            },
        ]
        await tracking_store.create_ops_findings_batch(findings)
        result = await tracking_store.get_ops_run_findings("run6")
        assert len(result) == 2
        # Evidence round-trips
        critical = next(f for f in result if f["severity"] == "critical")
        assert critical["evidence"] == "Cycle abc123 failed 3 times in a row"
        info = next(f for f in result if f["severity"] == "info")
        assert info["evidence"] is None

    async def test_get_ops_findings_since_filter(self, tracking_store: TrackingStore) -> None:
        """An open finding is kept whatever its age."""
        await seed_ops_run(tracking_store, "run-since", datetime(2026, 1, 1, tzinfo=UTC))
        await tracking_store.create_ops_findings_batch(
            [
                {
                    "id": "fold",
                    "ops_run_id": "run-since",
                    "severity": "warning",
                    "category": "test",
                    "finding": "Old finding",
                },
                {
                    "id": "fnew",
                    "ops_run_id": "run-since",
                    "severity": "warning",
                    "category": "test",
                    "finding": "New finding",
                },
            ]
        )
        # Backdate one so we have a clear before/after
        await tracking_store._conn.execute(
            "UPDATE ops_findings SET created_at = '2026-02-01T00:00:00' WHERE id = 'fold'"
        )

        rows = await tracking_store.get_ops_findings(since=datetime(2026, 4, 1, tzinfo=UTC))
        ids = {r["id"] for r in rows}
        assert "fnew" in ids
        assert "fold" in ids

    async def test_get_single_finding(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run7", datetime(2026, 1, 1, tzinfo=UTC))
        await tracking_store.create_ops_findings_batch(
            [
                {
                    "id": "find1",
                    "ops_run_id": "run7",
                    "severity": "warning",
                    "category": "tool_usage",
                    "finding": "High error rate",
                    "evidence": "get_quote failed 12 times",
                },
            ]
        )
        result = await tracking_store.get_ops_finding("find1")
        assert result is not None
        assert result["finding"] == "High error rate"
        assert result["evidence"] == "get_quote failed 12 times"

        # Non-existent finding returns None
        assert await tracking_store.get_ops_finding("nonexistent") is None

    async def test_get_finding_by_prefix(self, tracking_store: TrackingStore) -> None:
        await seed_ops_run(tracking_store, "run8", datetime(2026, 1, 1, tzinfo=UTC))
        await tracking_store.create_ops_findings_batch(
            [
                {
                    "id": "abcd1234",
                    "ops_run_id": "run8",
                    "severity": "info",
                    "category": "behavior",
                    "finding": "Unique prefix finding",
                    "evidence": "",
                },
            ]
        )
        # Unique prefix resolves
        result = await tracking_store.get_ops_finding("abcd")
        assert result is not None
        assert result["id"] == "abcd1234"
        # The prefix is literal: LIKE wildcards match nothing
        assert await tracking_store.get_ops_finding("ab_d") is None
        assert await tracking_store.get_ops_finding("%") is None

    async def test_get_finding_ambiguous_prefix_returns_none(
        self, tracking_store: TrackingStore
    ) -> None:
        await seed_ops_run(tracking_store, "run9", datetime(2026, 1, 1, tzinfo=UTC))
        await tracking_store.create_ops_findings_batch(
            [
                {
                    "id": "xyzz1111",
                    "ops_run_id": "run9",
                    "severity": "info",
                    "category": "behavior",
                    "finding": "First",
                    "evidence": "",
                },
                {
                    "id": "xyzz2222",
                    "ops_run_id": "run9",
                    "severity": "info",
                    "category": "behavior",
                    "finding": "Second",
                    "evidence": "",
                },
            ]
        )
        # Ambiguous prefix returns None
        assert await tracking_store.get_ops_finding("xyzz") is None


# ── Integration ──────────────────────────────────────────────────────────────


class TestFindingOutcomeStore:
    async def _seed(self, store: TrackingStore, *ids: str) -> None:
        for fid in ids:
            await seed_ops_finding(store, fid)

    async def test_new_findings_are_open(self, tracking_store: TrackingStore) -> None:
        await self._seed(tracking_store, "abcd1234")
        row = await tracking_store.get_ops_finding("abcd1234")
        assert row is not None
        assert row["outcome"] is None
        assert row["outcome_note"] is None
        assert row["outcome_at"] is None

    async def test_set_resolved_with_note(self, tracking_store: TrackingStore) -> None:
        await self._seed(tracking_store, "abcd1234")
        row = await tracking_store.set_ops_finding_outcome(
            "abcd1234", OperatorOutcome.RESOLVED, note="fixed: x"
        )
        assert row is not None
        assert row["outcome"] == "resolved"
        assert row["outcome_note"] == "fixed: x"
        assert row["outcome_at"] is not None

    async def test_prefix_resolves_and_reopen_clears_everything(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed(tracking_store, "abcd1234")
        await tracking_store.set_ops_finding_outcome(
            "abcd", OperatorOutcome.DISMISSED, note="expected"
        )
        row = await tracking_store.set_ops_finding_outcome("abcd", None, note="ignored")
        assert row is not None
        assert row["outcome"] is None
        assert row["outcome_note"] is None
        assert row["outcome_at"] is None

    async def test_missing_and_ambiguous_prefix_return_none(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed(tracking_store, "abcd1234", "abcd5678")
        assert await tracking_store.set_ops_finding_outcome("zzzz", None) is None
        assert (
            await tracking_store.set_ops_finding_outcome("abcd", OperatorOutcome.RESOLVED) is None
        )
        # No write happened on the ambiguous prefix
        for fid in ("abcd1234", "abcd5678"):
            row = await tracking_store.get_ops_finding(fid)
            assert row is not None and row["outcome"] is None

    async def test_severity_first_puts_critical_ahead_of_newer_warnings(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._seed(tracking_store, "warn0001", "crit0001", "warn0002")
        await tracking_store._conn.execute(
            "UPDATE ops_findings SET severity = 'critical', "
            "created_at = '2026-01-01T00:00:00' WHERE id = 'crit0001'"
        )
        newest_first = await tracking_store.get_ops_findings()
        assert newest_first[-1]["id"] == "crit0001"
        by_severity = await tracking_store.get_ops_findings(severity_first=True)
        assert by_severity[0]["id"] == "crit0001"
        assert [r["id"] for r in by_severity[1:]] == [r["id"] for r in newest_first[:-1]]

    async def test_open_only_filter_and_count(self, tracking_store: TrackingStore) -> None:
        await self._seed(tracking_store, "open0001", "done0001", "done0002")
        await tracking_store.set_ops_finding_outcome("done0001", OperatorOutcome.RESOLVED)
        await tracking_store.set_ops_finding_outcome("done0002", OperatorOutcome.DISMISSED)
        open_rows = await tracking_store.get_ops_findings(open_only=True)
        assert [r["id"] for r in open_rows] == ["open0001"]
        counts = await tracking_store.count_ops_findings()
        assert (counts.total, counts.open) == (3, 1)
        assert len(await tracking_store.get_ops_findings()) == 3


class TestMaybeOpsReview:
    async def test_noop_harness_produces_run(self, tracking_store: TrackingStore) -> None:
        """NoOp harness returns ``None`` for OpsReport — run is recorded as failed."""
        settings = Settings(
            ops_monitor_enabled=True,
            models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP)),
        )
        log = structlog.get_logger()
        alert_manager = AlertManager(None)

        await maybe_ops_review(
            store=tracking_store,
            settings=settings,
            alert_manager=alert_manager,
            run_context_registry=RunContextRegistry(),
            mcp_http_url="http://localhost:8080/mcp",
            harness=AgentHarnessType.NOOP,
            log=log,
        )

        runs = await tracking_store.get_ops_runs(limit=1)
        assert len(runs) == 1
        assert runs[0]["status"] == AgentRunStatus.FAILED

    async def test_mocked_harness_with_findings(self, tracking_store: TrackingStore) -> None:
        """Harness returning valid OpsReport → findings persisted + alerts sent."""
        report = OpsReport(
            assessment="Issues found",
            findings=[
                OpsFinding(
                    severity="critical",
                    category="agent_behavior",
                    finding="Agent stuck in loop",
                    recommendation="Restart session",
                ),
                OpsFinding(
                    severity="warning",
                    category="system_health",
                    finding="Reconciliation drift",
                    recommendation="Investigate",
                ),
            ],
        )

        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(return_value=AgentResult(output="", structured_output=report))

        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            result = await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=alert_manager,
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        # Report returned
        assert result is not None
        assert result.assessment == "Issues found"

        # Run recorded as completed
        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.COMPLETED
        assert runs[0]["assessment"] == "Issues found"

        # Findings persisted
        findings = await tracking_store.get_ops_run_findings(runs[0]["id"])
        assert len(findings) == 2

        # Overview + per-finding messages for both
        assert alert_manager.send.call_count == 3
        assert alert_manager.send.call_args_list[0].args[0] == AlertEvent.OPS_REPORT
        assert alert_manager.send.call_args_list[0].kwargs["severity"] == "critical"

    async def test_harness_failure_records_error(self, tracking_store: TrackingStore) -> None:
        """Harness raising an exception → run recorded as FAILED with error."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(side_effect=RuntimeError("API timeout"))

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            result = await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        assert result is None

        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.FAILED
        assert "API timeout" in (runs[0]["error"] or "")

    async def test_harness_failure_sends_alert(self, tracking_store: TrackingStore) -> None:
        """Harness failure sends an OPS_REPORT webhook alert with failure embed."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(side_effect=RuntimeError("API timeout"))

        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=alert_manager,
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        alert_manager.send.assert_called_once()
        call_args = alert_manager.send.call_args
        assert call_args.args[0] == AlertEvent.OPS_REPORT
        assert "Failed" in call_args.args[1]
        assert "API timeout" in call_args.args[2]

    async def test_cancelled_error_records_cancelled_status(
        self, tracking_store: TrackingStore
    ) -> None:
        """CancelledError during harness.run → run recorded as CANCELLED."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(side_effect=asyncio.CancelledError)

        with (
            patch(
                "printer.agents.background.ops_monitor._create_ops_harness",
                return_value=mock_harness,
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.CANCELLED
        assert runs[0]["error"] == "Cancelled"

    async def test_unexpected_exception_still_alerts_and_records_error(
        self, tracking_store: TrackingStore
    ) -> None:
        """Non-EXPECTED_AGENT_ERRORS bubble past run_role_agent — maybe_ops_review
        must catch them, record the failure, AND still fire the failure alert
        (regression: silent ops failures introduced by the helper refactor)."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(side_effect=ValueError("boom"))

        alert_manager = AlertManager(None)
        alert_manager.send = AsyncMock()  # type: ignore[method-assign]

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=alert_manager,
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.FAILED
        assert runs[0]["error"] == "boom"
        # Failure alert fired (the "Ops Monitor — Failed" path)
        alert_manager.send.assert_awaited_once()
        await_args = alert_manager.send.await_args
        assert await_args is not None
        assert "Failed" in await_args.args[1]

    async def test_no_structured_output(self, tracking_store: TrackingStore) -> None:
        """Harness returning no structured output → FAILED."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(
            return_value=AgentResult(output="some text", structured_output=None)
        )

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            result = await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        assert result is None

        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.FAILED
        assert runs[0]["error"] == "No structured output produced"

    async def test_no_structured_output_uses_result_error(
        self, tracking_store: TrackingStore
    ) -> None:
        """Harness returning no structured output but with error → error from result."""
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(
            return_value=AgentResult(
                output="",
                exit_code=1,
                error="Agent API error (rate_limit): Command failed with exit code 1",
                error_type="rate_limit",
                structured_output=None,
            )
        )

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            result = await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        assert result is None

        runs = await tracking_store.get_ops_runs(limit=1)
        assert runs[0]["status"] == AgentRunStatus.FAILED
        assert "rate_limit" in (runs[0]["error"] or "")

    async def test_with_mcp_session(self, tracking_store: TrackingStore) -> None:
        """When registry/URL provided, ops monitor registers an MCP run context."""
        report = OpsReport(
            assessment="All good",
            findings=[],
        )
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(return_value=AgentResult(output="", structured_output=report))

        registry = RunContextRegistry()

        _rv = mock_harness
        with patch("printer.agents.background.ops_monitor._create_ops_harness", return_value=_rv):
            result = await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=registry,
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        assert result is not None

        # Verify harness.run was called with MCP config and RESTRICTED access
        call_kwargs = mock_harness.run.call_args.kwargs
        assert not call_kwargs["mcp_config"].is_empty
        assert call_kwargs["tool_access"] == ToolAccess.RESTRICTED

        # Session deregistered after run
        assert len(registry) == 0


class TestUserPromptWithData:
    async def test_prompt_includes_sessions(self, tracking_store: TrackingStore) -> None:
        """User prompt includes session details when sessions exist."""
        await tracking_store.create_session("s1", "test-strat", "claude_agent_sdk", "opus")
        prompt = await _build_user_prompt(tracking_store, None)
        assert "test-strat" in prompt
        assert "s1" in prompt

    async def test_prompt_includes_recurring_issues(self, tracking_store: TrackingStore) -> None:
        """User prompt groups recurring issues from the last 30 days."""
        await seed_ops_run(tracking_store, "run-prev", datetime(2026, 1, 1, tzinfo=UTC))
        await tracking_store.create_ops_findings_batch(
            [
                {
                    "id": "fprev1",
                    "ops_run_id": "run-prev",
                    "severity": "warning",
                    "category": "agent_behavior",
                    "strategy_name": "example-crypto-trader",
                    "finding": "Agent stuck in analysis loop",
                },
            ]
        )
        prompt = await _build_user_prompt(tracking_store, datetime(2026, 1, 1, tzinfo=UTC))
        assert "## Prior Findings\n" in prompt
        assert "Operator outcomes on 1 finding: 0 resolved, 0 dismissed, 1 open." in prompt
        assert "### Open" in prompt
        assert "agent_behavior" in prompt
        assert "example-crypto-trader" in prompt
        assert "Agent stuck in analysis loop" in prompt
        assert "_No triaged findings._" in prompt

    async def test_prompt_splits_triaged_from_open(self, tracking_store: TrackingStore) -> None:
        """Triaged findings render one per line with notes; open ones stay grouped."""
        await seed_ops_finding(
            tracking_store,
            "openfind",
            category="tool_usage",
            strategy_name="example-stock-trader",
            finding="Subagent burns the whole cycle budget",
        )
        await seed_ops_finding(
            tracking_store,
            "donefind",
            category="system_health",
            finding="Emitter seq race drops events",
        )
        await tracking_store.set_ops_finding_outcome(
            "donefind", OperatorOutcome.RESOLVED, note="fixed: Lock around emit, 1234abc"
        )
        prompt = await _build_user_prompt(tracking_store, datetime(2026, 1, 1, tzinfo=UTC))
        assert "Operator outcomes on 2 findings: 1 resolved, 0 dismissed, 1 open." in prompt
        open_section = prompt.split("### Open")[1].split("### Triaged")[0]
        triaged_section = prompt.split("### Triaged by the operator")[1].split("---")[0]
        assert "[tool_usage] strategy=example-stock-trader: 1 finding" in open_section
        assert "Emitter seq race" not in open_section
        assert "resolved " in triaged_section
        assert "(donefind)" in triaged_section
        assert 'note: "fixed: Lock around emit, 1234abc"' in triaged_section
        assert "Subagent burns" not in triaged_section


class TestPriorFindingsWindow:
    """Every finding is kept; the prompt carries open ones and those raised or triaged
    within the window."""

    async def test_review_keeps_runs_and_findings_older_than_the_window(
        self, tracking_store: TrackingStore
    ) -> None:
        long_ago = datetime.now(UTC) - PRIOR_FINDINGS_WINDOW * 10
        await seed_ops_run(tracking_store, "old-run", long_ago, status=AgentRunStatus.COMPLETED)
        await seed_ops_finding(tracking_store, "oldfind1", run_id="old-run")
        await tracking_store.set_ops_finding_outcome(
            "oldfind1", OperatorOutcome.RESOLVED, note="fixed: retry on 503"
        )
        await tracking_store._conn.execute(
            "UPDATE agent_runs SET created_at = ? WHERE id = 'old-run'", (long_ago.isoformat(),)
        )
        await tracking_store._conn.execute(
            "UPDATE ops_findings SET created_at = ?, outcome_at = ? WHERE id = 'oldfind1'",
            (long_ago.isoformat(), long_ago.isoformat()),
        )
        await tracking_store.log_tool_call(
            None, "query_database", "{}", 5, role=AgentRole.OPS_MONITOR, run_id="old-run"
        )
        mock_harness = harness_mock(model="test", effort="low")
        mock_harness.run = AsyncMock(
            return_value=AgentResult(output="", structured_output=OpsReport(assessment="ok"))
        )

        with patch(
            "printer.agents.background.ops_monitor._create_ops_harness", return_value=mock_harness
        ):
            await maybe_ops_review(
                store=tracking_store,
                settings=Settings(
                    models=RoleDefaults(ops=RoleConfig(harness=AgentHarnessType.NOOP))
                ),
                alert_manager=AlertManager(None),
                run_context_registry=RunContextRegistry(),
                mcp_http_url="http://localhost:8080/mcp",
                harness=AgentHarnessType.NOOP,
                log=structlog.get_logger(),
            )

        assert await tracking_store.count_ops_runs() == 2
        assert await tracking_store.get_ops_run("old-run") is not None
        (kept,) = await tracking_store.get_ops_run_findings("old-run")
        assert (kept["outcome"], kept["outcome_note"]) == ("resolved", "fixed: retry on 503")
        assert await tracking_store._count(
            "SELECT COUNT(*) FROM tool_calls WHERE run_id = 'old-run'"
        )
        assert "oldfind1" not in mock_harness.run.call_args.kwargs["prompt"]

    async def test_prompt_carries_open_findings_and_those_raised_or_triaged_lately(
        self, tracking_store: TrackingStore
    ) -> None:
        now = datetime.now(UTC)
        inside = (now - PRIOR_FINDINGS_WINDOW + timedelta(days=1)).isoformat()
        outside = (now - PRIOR_FINDINGS_WINDOW - timedelta(days=1)).isoformat()
        rows = {
            "recent01": ("Raised lately, open", None, now.isoformat(), None),
            "oldopen1": ("Raised long ago, open", None, outside, None),
            "olddism1": (
                "Raised long ago, dismissed then",
                OperatorOutcome.DISMISSED,
                outside,
                outside,
            ),
            "lateres1": (
                "Raised long ago, resolved lately",
                OperatorOutcome.RESOLVED,
                outside,
                inside,
            ),
        }
        for fid, (text, outcome, created_at, outcome_at) in rows.items():
            await seed_ops_finding(tracking_store, fid, finding=text)
            if outcome is not None:
                await tracking_store.set_ops_finding_outcome(fid, outcome)
            await tracking_store._conn.execute(
                "UPDATE ops_findings SET created_at = ?, outcome_at = ? WHERE id = ?",
                (created_at, outcome_at, fid),
            )

        prompt = await _build_user_prompt(tracking_store, None)

        assert "### Triaged by the operator (last 30 days)" in prompt
        assert "Operator outcomes on 3 findings: 1 resolved, 0 dismissed, 2 open." in prompt
        assert "Raised lately, open" in prompt
        assert "Raised long ago, open" in prompt
        assert "Raised long ago, resolved lately" in prompt
        assert "Raised long ago, dismissed then" not in prompt
        assert (await tracking_store.count_ops_findings()).total == 4


class TestSchemaInjection:
    async def test_get_schema_summary_includes_tables(self, tracking_store: TrackingStore) -> None:
        schema = await tracking_store.get_schema_summary()
        assert "sessions(" in schema
        assert "cycles(" in schema
        assert "tool_calls(" in schema

    async def test_get_schema_summary_excludes_sqlite_internals(
        self, tracking_store: TrackingStore
    ) -> None:
        schema = await tracking_store.get_schema_summary()
        assert "sqlite_" not in schema

    async def test_get_schema_summary_lists_joined_views(
        self, tracking_store: TrackingStore
    ) -> None:
        """Views must be surfaced so the agent knows the joined shape exists."""
        schema = await tracking_store.get_schema_summary()
        for view in ("cycles_full", "dreams_full", "watcher_checks_full", "ops_runs_full"):
            assert f"{view}(" in schema
        # The joined views should expose the agent_runs header fields.
        cycles_full_line = next(
            line for line in schema.splitlines() if line.startswith("cycles_full(")
        )
        for col in ("status", "started_at", "ended_at", "prompt"):
            assert col in cycles_full_line

    def test_system_prompt_carries_the_schema(self) -> None:
        prompt = render_system_prompt("sessions(id, status)", confined=False)
        assert "sessions(id, status)" in prompt
        assert "READ ONLY" in prompt

    @pytest.mark.parametrize("confined", [True, False])
    def test_system_prompt_states_the_private_tmpdir_only_when_confined(
        self, confined: bool
    ) -> None:
        prompt = render_system_prompt("", confined=confined)
        assert (TMP_GUIDANCE in prompt) is confined
        assert "/logs/printer.log" in prompt

    def test_system_prompt_marks_fetched_content_as_data(self) -> None:
        """The monitor reads DB rows and logs that quote fetched text: the main
        agent's line on outside content applies to it too."""
        prompt = render_system_prompt("", confined=False)
        line = render("partials/untrusted_content.jinja", where=" in the database and logs")
        assert line in prompt


class TestOpsTrackingEdgeCases:
    async def test_empty_findings_batch(self, tracking_store: TrackingStore) -> None:
        """Empty findings list is a no-op (no error)."""
        await tracking_store.create_ops_findings_batch([])
