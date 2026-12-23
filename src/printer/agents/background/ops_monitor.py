"""Ops monitor — system-level behavior analysis agent.

Periodically reviews all sessions' recent activity, analyzes agent thinking
and behavior across sessions, and surfaces findings in the dashboard with
webhook alerts for critical items.

Public API:
    OpsReport        — structured output from the analysis agent
    OpsFinding       — single finding
    maybe_ops_review — entry point: analyze → persist → alert
"""

import asyncio
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import islice
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from structlog.stdlib import BoundLogger

from printer.agents.role_run import RoleRunSpec, RoleTools, run_role_agent
from printer.config import Settings
from printer.core.readiness import SignIn, system_harness
from printer.harnesses.base import AgentHarness
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.mcp.run_context import AgentRunContext, RunContextRegistry, build_role_call_context
from printer.mcp.tools.meta.agent_builtins import READ_TOOL_NAMES, SHELL_TOOL_NAME
from printer.prompts.architecture import ARCHITECTURE, CODE_MAP
from printer.prompts.template import render
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.credentials import HarnessCredentials
from printer.support.model_config import resolve_role
from printer.support.paths import LOG_PATH, PROJECT_ROOT
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.task_registry import BackgroundTaskRegistry
from printer.support.types import AgentHarnessType, AgentRole, ToolAccess
from printer.support.utils import DATETIME_FORMAT_FULL, error_text, generate_id, pluralize
from printer.tracking.models import AgentRunStatus, OperatorOutcome, OpsFindingRow
from printer.tracking.store import TrackingStore

# Session ID for the ops monitor (not a real session — used for workspace isolation)
OPS_SESSION_ID = "__ops_monitor__"

# Timeout for the ops analysis agent (generous — it does a lot of exploration)
_OPS_TIMEOUT = 1800.0


# ── Models ───────────────────────────────────────────────────────────────────


class OpsFinding(BaseModel):
    """Single finding from the ops analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    severity: Literal["critical", "warning"]
    category: Literal[
        "agent_behavior",
        "system_health",
        "tool_usage",
        "risk_pattern",
        "trading_anomaly",
        "configuration",
        "missed_opportunity",
    ]
    session_id: str | None = None
    strategy_name: str | None = None
    finding: str = Field(description="What was observed — specific and actionable")
    recommendation: str | None = Field(default=None, description="What to do about it")
    evidence: str | None = Field(
        default=None,
        description="Supporting details — log excerpts, cycle IDs, SQL results, timestamps",
    )


class OpsReport(BaseModel):
    """Structured output from the ops analysis agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment: str = Field(description="Overall system health summary")
    findings: list[OpsFinding] = Field(default_factory=list)


# ── System prompt ────────────────────────────────────────────────────────────


def render_system_prompt(db_schema: str, *, confined: bool) -> str:
    """The ops agent's system prompt around *db_schema*."""
    return render(
        "ops_system.jinja",
        architecture=ARCHITECTURE,
        code_map=CODE_MAP,
        db_schema=db_schema,
        log_path=str(LOG_PATH),
        project_root=str(PROJECT_ROOT),
        confined=confined,
        tmp_guidance=TMP_GUIDANCE,
    )


# ── Harness creation ─────────────────────────────────────────────────────────


def ops_run_context(harness: AgentHarness, *, shell: bool) -> AgentRunContext:
    """The ops monitor's read-only context: the database, its subagents, and where its
    harness's file tools are MCP tools (custom_openai), those that read, with the shell
    when *shell* (the ``READ_ONLY`` tool access a Claude run keeps Bash under)."""
    context = build_role_call_context(
        cycle_id=None,
        session_id=OPS_SESSION_ID,
        role=AgentRole.OPS_MONITOR,
        harness_inst=harness,
        only_these_tools=("query_database", *READ_TOOL_NAMES, SHELL_TOOL_NAME),
        strategy_name=OPS_SESSION_ID,
    )
    return replace(context, unrestricted=shell)


def ops_harness(
    settings: Settings, signed_in: Mapping[AgentHarnessType, SignIn], *, scheduled: bool = False
) -> AgentHarnessType | None:
    """The harness the ops monitor runs on: ``MODELS__OPS__HARNESS``, else the one
    *signed_in* (``sign_ins``) gives a run no strategy decides; None when neither names
    one, as with no model signed in. A *scheduled* review, which no one started, never
    takes the machine's own Claude Code login."""
    if scheduled:
        signed_in = {h: s for h, s in signed_in.items() if not s.machine_login}
    return settings.models.ops.harness or system_harness(signed_in)


def _create_ops_harness(
    settings: Settings,
    harness: AgentHarnessType,
    *,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    openai_auth: OpenAIAuth | None = None,
) -> AgentHarness:
    """The ops agent's harness on *harness* (``ops_harness``), its model and effort
    resolved as the role's."""
    from printer.harnesses.base import create_harness

    harness_type, model, effort = resolve_role(
        AgentRole.OPS_MONITOR, harness, defaults=settings.models
    )
    return create_harness(
        harness_type,
        model,
        effort,
        background_tasks=background_tasks,
        credentials=credentials,
        native_web_search=settings.native_web_search,
        claude_api_key=settings.anthropic_api_key,
        openai_auth=openai_auth,
    )


# ── Review window ────────────────────────────────────────────────────────────

# What the first review covers, before a completed review anchors the next one.
FIRST_REVIEW_WINDOW = timedelta(hours=24)


async def has_reviewable_sessions(store: TrackingStore) -> bool:
    """Whether any session was live since the last completed review started
    (``FIRST_REVIEW_WINDOW`` back when none has)."""
    last_run_time = await store.get_latest_ops_run_time()
    since = last_run_time or datetime.now(UTC) - FIRST_REVIEW_WINDOW
    return bool(await store.list_live_sessions(ended_since=since))


# ── User prompt ──────────────────────────────────────────────────────────────

# Open findings, and those raised or triaged within this, reach the prompt. All are kept.
PRIOR_FINDINGS_WINDOW = timedelta(days=30)

_MAX_RECURRING_GROUPS = 50
_MAX_PRIOR_FINDINGS = 1000
_SNIPPET_CHARS = 120


def _format_recurring_issues(open_findings: Sequence[OpsFindingRow]) -> str:
    """Roll up open findings into one bullet per (category, strategy_name).

    Relies on ``open_findings`` arriving newest-first so each group's [0] is
    its latest item and [-1] is its oldest. The two newest snippets render so
    a correction and the claim it corrects are both visible — one snippet let
    a group holding two unrelated findings masquerade as a recurrence.
    """
    if not open_findings:
        return "_No recurring issues from prior reviews._"

    groups: dict[tuple[str, str], list[OpsFindingRow]] = defaultdict(list)
    for f in open_findings:
        key = (f["category"], f.get("strategy_name") or "—")
        groups[key].append(f)

    lines: list[str] = []
    for (category, strategy), items in islice(groups.items(), _MAX_RECURRING_GROUPS):
        latest = items[0]
        oldest = items[-1]
        snippet = (latest["finding"] or "")[:_SNIPPET_CHARS]
        lines.append(
            f"  - [{category}] strategy={strategy}: {pluralize(len(items), 'finding')} "
            f'since {oldest["created_at"][:10]}, last {latest["created_at"][:10]} — "{snippet}"'
        )
        if len(items) > 1:
            prior = (items[1]["finding"] or "")[:_SNIPPET_CHARS]
            lines.append(f'    prior ({items[1]["created_at"][:10]}): "{prior}"')
    return "\n".join(lines)


def _format_triaged_findings(triaged: Sequence[OpsFindingRow]) -> str:
    """One line per triaged finding, newest first, with the operator's note verbatim.

    Uncapped (the window bounds it) — the oldest dismissals are the ones still
    suppressing. Minute-precision time: a date can't split pre-fix from post-fix.
    """
    if not triaged:
        return "_No triaged findings._"

    lines: list[str] = []
    for f in triaged:
        outcome = f["outcome"]
        label = "dismissed (not useful)" if outcome == OperatorOutcome.DISMISSED else outcome
        if f["outcome_at"] is None:
            raise ValueError(f"finding {f['id']} has outcome {outcome!r} without outcome_at")
        when = datetime.fromisoformat(f["outcome_at"]).strftime("%Y-%m-%d %H:%M UTC")
        strategy = f.get("strategy_name") or "—"
        snippet = (f["finding"] or "")[:_SNIPPET_CHARS]
        line = (
            f'  - {label} {when} [{f["category"]}] strategy={strategy} ({f["id"][:8]}): "{snippet}"'
        )
        if f["outcome_note"]:
            line += f' — note: "{f["outcome_note"]}"'
        lines.append(line)
    return "\n".join(lines)


def _format_outcome_summary(findings: Sequence[OpsFindingRow]) -> str:
    if not findings:
        return "No open or recent findings from prior reviews."
    counts: Counter[str] = Counter(f["outcome"] or "open" for f in findings)
    return (
        f"Operator outcomes on {pluralize(len(findings), 'finding')}: "
        f"{counts[OperatorOutcome.RESOLVED]} resolved, "
        f"{counts[OperatorOutcome.DISMISSED]} dismissed, {counts['open']} open."
    )


async def _build_user_prompt(
    store: TrackingStore,
    last_run_time: datetime | None,
) -> str:
    """Build the user prompt with session context and review window."""
    now = datetime.now(UTC).strftime(DATETIME_FORMAT_FULL)

    if last_run_time:
        review_window = f"Review activity since last ops review at {last_run_time.isoformat()}."
    else:
        hours = FIRST_REVIEW_WINDOW // timedelta(hours=1)
        review_window = (
            f"This is the first ops review. Review recent activity (last {hours} hours)."
        )

    # The limit is a runaway guard, far above any plausible volume.
    since = datetime.now(UTC) - PRIOR_FINDINGS_WINDOW
    sessions, prior_findings = await asyncio.gather(
        store.list_sessions(limit=50, offset=0),
        store.get_ops_findings(since=since, limit=_MAX_PRIOR_FINDINGS),
    )
    if sessions:
        cycle_counts = await asyncio.gather(*(store.count_cycle_outcomes(s.id) for s in sessions))
        session_lines: list[str] = []
        for s, outcomes in zip(sessions, cycle_counts, strict=True):
            parts = [f"{outcomes.reported} reported"]
            if outcomes.failed:
                parts.append(f"{outcomes.failed} failed")
            if outcomes.rate_limited:
                parts.append(f"{outcomes.rate_limited} rate-limited")
            session_lines.append(
                f"  - {s.strategy_name} ({s.id[:8]}): status={s.status}, "
                f"cycles={', '.join(parts)}, harness={s.harness}"
            )
        sessions_text = "## Sessions\n\n" + "\n".join(session_lines)
    else:
        sessions_text = "No sessions found."

    # Both halves keep the store's newest-first order, which the group rollup relies on.
    open_findings = [f for f in prior_findings if f["outcome"] is None]
    triaged = [f for f in prior_findings if f["outcome"] is not None]

    return render(
        "ops_user.jinja",
        now=now,
        review_window=review_window,
        sessions_text=sessions_text,
        window_days=PRIOR_FINDINGS_WINDOW.days,
        outcome_summary=_format_outcome_summary(prior_findings),
        findings_text=_format_recurring_issues(open_findings),
        triaged_text=_format_triaged_findings(triaged),
    )


# ── Alert helpers ────────────────────────────────────────────────────────────

_SEVERITY_EMOJI = {"critical": "\U0001f534", "warning": "\U0001f7e1"}


def _worst_severity(findings: list[OpsFinding]) -> Literal["critical", "warning"]:
    if any(f.severity == "critical" for f in findings):
        return "critical"
    return "warning"


def _format_severity_counts(findings: list[OpsFinding]) -> str:
    """Format severity counts as e.g. '1 critical, 2 warning'."""
    counts: Counter[str] = Counter(f.severity for f in findings)
    parts = [f"{c} {s}" for s in ("critical", "warning") if (c := counts[s])]
    return ", ".join(parts)


def _build_overview_body(
    *,
    assessment: str | None,
    findings: list[OpsFinding],
) -> str:
    """Build a plain-text overview body: assessment + summary counts."""
    lines: list[str] = []
    if assessment:
        lines.append(assessment)
    if findings:
        lines.append(f"Findings: {_format_severity_counts(findings)}")
    return "\n\n".join(lines)


def _build_finding_body(finding: OpsFinding, finding_id: str) -> str:
    """Build a plain-text alert body for a single finding."""
    emoji = _SEVERITY_EMOJI[finding.severity]
    lines = [f"[{finding_id}] {emoji} {finding.severity.title()} \u00b7 {finding.category}"]
    lines.append(finding.finding)
    if finding.recommendation:
        lines.append(f"\u2192 {finding.recommendation}")
    if finding.evidence:
        lines.append(f"Evidence: {finding.evidence}")
    return "\n\n".join(lines)


# Caps the per-finding alert fan-out — each send retries on webhook 429s,
# so N findings could otherwise stall the ops loop for N retry ladders.
_FINDING_ALERT_BUDGET = 180.0


async def _send_ops_report_alert(
    *,
    report: OpsReport | None,
    finding_ids: list[str],
    status: AgentRunStatus,
    error: str | None,
    alert_manager: AlertManager,
    log: BoundLogger,
) -> None:
    """Send overview + per-finding alerts for an ops run.

    Always sends an overview message. Each finding also gets its own message,
    linked to its dashboard page.
    """
    if status == AgentRunStatus.FAILED:
        await alert_manager.send(
            AlertEvent.OPS_REPORT,
            "Ops Monitor — Failed",
            f"Ops review failed: {error or 'unknown error'}",
            severity="warning",
            skip_cooldown=True,
        )
        return

    if report is None or not report.findings:
        await alert_manager.send(
            AlertEvent.OPS_REPORT,
            "Ops Monitor — All Clear",
            report.assessment if report else "Completed with no findings.",
            severity="info",
            skip_cooldown=True,
        )
        return

    # Overview message
    worst = _worst_severity(report.findings)
    counts = _format_severity_counts(report.findings)
    title = f"Ops Monitor — {pluralize(len(report.findings), 'finding')} ({counts})"

    await alert_manager.send(
        AlertEvent.OPS_REPORT,
        title,
        _build_overview_body(assessment=report.assessment, findings=report.findings),
        severity=worst,
        skip_cooldown=True,
    )

    # Sequential (webhook rate limits), bounded in total — alerts are
    # best-effort; findings are already persisted.
    sent = 0
    try:
        async with asyncio.timeout(_FINDING_ALERT_BUDGET):
            for f, fid in zip(report.findings, finding_ids, strict=True):
                await alert_manager.send(
                    AlertEvent.OPS_REPORT,
                    f"Ops — {f.severity.title()} / {f.category}",
                    _build_finding_body(f, fid),
                    severity=f.severity,
                    skip_cooldown=True,
                    link_path=f"/ops/findings/{fid}",
                )
                sent += 1
    except TimeoutError:
        log.warning(
            "ops_finding_alerts_budget_exhausted",
            sent=sent,
            dropped=len(report.findings) - sent,
        )


# ── Entry point ──────────────────────────────────────────────────────────────


async def maybe_ops_review(
    *,
    store: TrackingStore,
    settings: Settings,
    alert_manager: AlertManager,
    run_context_registry: RunContextRegistry,
    mcp_http_url: str,
    log: BoundLogger,
    harness: AgentHarnessType,
    background_tasks: BackgroundTaskRegistry | None = None,
    credentials: HarnessCredentials | None = None,
    openai_auth: OpenAIAuth | None = None,
) -> OpsReport | None:
    """Run the ops analysis agent on *harness* (``ops_harness``), persist findings, and
    fire alerts.

    Tool access is ``READ_ONLY`` when unrestricted (Bash for scripts) or
    ``RESTRICTED`` otherwise (no Bash).
    """
    db_schema = await store.get_schema_summary()
    system_prompt = render_system_prompt(db_schema, confined=settings.agent_sandbox)

    agent = _create_ops_harness(
        settings,
        harness,
        background_tasks=background_tasks,
        credentials=credentials,
        openai_auth=openai_auth,
    )
    last_run_time = await store.get_latest_ops_run_time()
    user_prompt = await _build_user_prompt(store, last_run_time)
    tool_access = ToolAccess.READ_ONLY if settings.unrestricted else ToolAccess.RESTRICTED

    # Pre-allocated so the helper-created agent_runs row and ops_runs share an
    # id — the run_id is the canonical link for tool_calls.
    ops_run_id = generate_id()

    ops_session = ops_run_context(agent, shell=tool_access is ToolAccess.READ_ONLY)
    report: OpsReport | None = None
    error: str | None = None
    status = AgentRunStatus.FAILED
    try:
        result = await run_role_agent(
            spec=RoleRunSpec(
                role=AgentRole.OPS_MONITOR,
                harness=agent,
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                output_model=OpsReport,
                timeout=_OPS_TIMEOUT,
                tool_access=tool_access,
            ),
            session_id=OPS_SESSION_ID,
            cycle_id=None,
            settings=settings,
            store=store,
            log=log,
            tools=RoleTools(
                registry=run_context_registry,
                mcp_http_url=mcp_http_url,
                run_context=ops_session,
            ),
            extra_subagent_context=f"Database schema:\n{db_schema}",
            run_id=ops_run_id,
        )
        report = result.parsed
        status = AgentRunStatus.COMPLETED if report is not None else AgentRunStatus.FAILED
        error = result.error if report is None else None
        if report is not None:
            log.info(
                "ops_review_completed",
                findings_count=len(report.findings),
                assessment=report.assessment[:200],
            )
    except asyncio.CancelledError:
        status = AgentRunStatus.CANCELLED
        error = "Cancelled"
        raise
    except Exception as e:
        # Non-EXPECTED_AGENT_ERRORS (DB errors, ValidationError, bugs) propagate
        # past run_role_agent's catch.  Mirror the helper's "failed" outcome so
        # we still fall through to the alert + findings blocks below — a broken
        # ops monitor should page, not silently no-op.
        log.error("ops_review_unexpected_error", error=error_text(e), exc_info=True)
        status = AgentRunStatus.FAILED
        error = str(e)
    finally:
        assessment = report.assessment if report is not None else None
        try:
            await store.save_ops_run_extras(ops_run_id, assessment=assessment, error=error)
        except Exception:
            # Logged not raised — letting a persistence error propagate from inside
            # ``finally`` would clobber the original exception (esp. CancelledError),
            # breaking asyncio cancellation semantics.
            log.error("save_ops_run_extras_failed", exc_info=True)
        try:
            # The harness is per-run — release pooled resources (the custom provider's).
            await agent.aclose()
        except Exception:
            log.warning("ops_harness_close_failed", exc_info=True)

    # Persist findings (post-hoc — don't fail the run)
    finding_ids: list[str] = []
    if report is not None and report.findings:
        try:
            finding_rows: list[dict[str, object]] = []
            for f in report.findings:
                fid = generate_id()
                finding_ids.append(fid)
                finding_rows.append(
                    {
                        "id": fid,
                        "ops_run_id": ops_run_id,
                        "severity": f.severity,
                        "category": f.category,
                        "session_id": f.session_id,
                        "strategy_name": f.strategy_name,
                        "finding": f.finding,
                        "recommendation": f.recommendation,
                        "evidence": f.evidence,
                    }
                )
            await store.create_ops_findings_batch(finding_rows)
        except Exception:
            log.warning("ops_findings_persist_failed", exc_info=True)

    # Send overview + per-finding alerts
    try:
        await _send_ops_report_alert(
            report=report,
            finding_ids=finding_ids,
            status=status,
            error=error,
            alert_manager=alert_manager,
            log=log,
        )
    except Exception:
        log.warning("ops_alert_failed", exc_info=True)

    return report
