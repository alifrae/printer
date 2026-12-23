"""Note, running-memory, and operator-feedback tools."""

from typing import Annotated, Literal

import structlog
from fastmcp.exceptions import ToolError
from fastmcp.server.context import Context
from pydantic import Field

from printer.mcp.auth import (
    CORE_TAG,
    LOCAL_DELETE,
    LOCAL_NONIDEMPOTENT,
    LOCAL_READ,
    LOCAL_WRITE,
    tool_spec,
)
from printer.mcp.errors import BenignToolError
from printer.mcp.responses import (
    DeleteStatus,
    FeedbackStatus,
    NoteContent,
    NoteKey,
    NoteList,
    RunningMemoryContent,
    SaveStatus,
)
from printer.mcp.state import BaseServerState, get_state
from printer.support.alerts import AlertEvent
from printer.support.types import AgentRole
from printer.tracking.models import NotesBudgetError

logger = structlog.get_logger()


def note_not_found_message(key: str) -> str:
    """Shared by get_note (raises) and load_state (substring-matches) — keep in sync."""
    return f"Note '{key}' not found. Use {get_notes.__name__} to see which keys exist."


# ── Common Tool Implementations ──────────────────────────────────────────


@tool_spec(LOCAL_WRITE, tags=CORE_TAG)
async def save_note(
    key: Annotated[
        str,
        Field(
            description="Short identifier, e.g. 'AAPL_thesis', 'watchlist', 'market_regime'",
            max_length=200,
        ),
    ],
    content: Annotated[str, Field(description="The note content", max_length=50_000)],
    ctx: Context,
) -> SaveStatus:
    """Save a note that persists across cycles within this session.

    Use to remember trade theses, exit plans, research findings, and market
    observations. Upserts by key — saving with an existing key overwrites it.
    Refused if the total would exceed your notes budget. Returns the total
    and budget in chars.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot save notes")
    budget = state.notes_budget_chars
    try:
        total = await state.tracker.save_note(state.session_id, key, content, budget_chars=budget)
    except NotesBudgetError as e:
        listing = " · ".join(f"{k} {n:,}" for k, n in e.sizes)
        file_hint = (
            " Long reference material belongs in a workspace file with a pointer in notes."
            if state.unrestricted
            else ""
        )
        raise BenignToolError(
            f"Not saved: your notes would total {e.total:,} of {e.budget:,} chars "
            f"(this note: {len(content):,}). Shrink or delete a note, then retry — "
            f"saves that shrink the total always succeed.{file_hint} Notes by size: {listing}"
        ) from None
    return SaveStatus(status="saved", key=key, total_chars=total, budget_chars=budget)


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_notes(ctx: Context) -> NoteList:
    """List all your saved note keys for this session.

    Returns each note's key, size in chars, and last-updated timestamp — no
    content — plus the total against your notes budget. Use get_note to read
    a specific note.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot list notes")
    notes = await state.tracker.get_notes(state.session_id)
    return NoteList(
        notes=[NoteKey(key=n.key, chars=len(n.content), updated_at=n.updated_at) for n in notes],
        total_chars=sum(len(n.content) for n in notes),
        budget_chars=state.notes_budget_chars,
    )


@tool_spec(LOCAL_READ, tags=CORE_TAG)
async def get_note(
    key: Annotated[str, Field(description="The note key to retrieve (from get_notes).")],
    ctx: Context,
) -> NoteContent:
    """Get the full content of a saved note by key. Call get_notes first to see which keys exist."""
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot retrieve note")
    note = await state.tracker.get_note(state.session_id, key)
    if note is None:
        raise BenignToolError(note_not_found_message(key))
    return NoteContent(key=note.key, content=note.content, updated_at=note.updated_at)


@tool_spec(LOCAL_DELETE, tags=CORE_TAG)
async def delete_note(
    key: Annotated[str, Field(description="The note key to delete")],
    ctx: Context,
) -> DeleteStatus:
    """Delete a note by key. Use to clean up stale or outdated notes."""
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot delete notes")
    existed = await state.tracker.delete_note(state.session_id, key)
    return DeleteStatus(status="deleted" if existed else "not_found", key=key)


@tool_spec(
    LOCAL_READ,
    tags=CORE_TAG,
    requires=lambda s: s.light_dream_enabled,
    hidden_for_roles=frozenset({AgentRole.AGENT, AgentRole.LIGHT_DREAMER}),
)
async def get_running_memory(ctx: Context) -> RunningMemoryContent:
    """Get the persistent running memory for this session.

    Running memory is a record of discoveries, market mechanics, and
    accumulated knowledge maintained across your cycles. You cannot edit or delete it.
    """
    state: BaseServerState = get_state(ctx)
    if not state.session_id:
        raise ToolError("No session context — cannot retrieve running memory")
    content = await state.tracker.get_running_memory(state.session_id)
    if content is None:
        return RunningMemoryContent(content="", available=False)
    return RunningMemoryContent(content=content)


@tool_spec(LOCAL_NONIDEMPOTENT, tags=CORE_TAG)
async def send_feedback(
    message: Annotated[
        str, Field(description="What you want to communicate to the operator", max_length=5_000)
    ],
    category: Annotated[
        Literal["issue", "suggestion", "missing_capability", "observation"],
        Field(
            description="issue=broken/blocking, suggestion=improvement idea, "
            "missing_capability=tool/data you wish you had, observation=notable finding"
        ),
    ],
    ctx: Context,
) -> FeedbackStatus:
    """Send feedback to the operator. Use when you encounter problems,
    have suggestions, notice missing capabilities, or want to flag
    something notable. Logged for operator review."""
    state: BaseServerState = get_state(ctx)
    if not state.session_id or not state.strategy_name:
        raise ToolError("No session context — cannot send feedback")
    fb_id = await state.tracker.add_feedback(
        session_id=state.session_id,
        cycle_id=state.cycle_id,
        strategy_name=state.strategy_name,
        category=category,
        message=message,
    )
    severity: Literal["critical", "warning"] = "critical" if category == "issue" else "warning"
    state.alert_manager.send_nowait(
        AlertEvent.AGENT_FEEDBACK,
        f"Agent feedback ({category})",
        f"[{state.strategy_name or 'unknown'}] {message[:500]}\n\n({fb_id[:8]})",
        severity=severity,
        session_id=state.session_id,
        strategy=state.strategy_name,
        link_path=f"/sessions/{state.session_id}#tab-feedback",
    )
    logger.warning(
        "agent_feedback",
        message=message,
        category=category,
        session_id=state.session_id,
        strategy=state.strategy_name,
        cycle_id=state.cycle_id,
    )
    return FeedbackStatus(status="logged", category=category)
