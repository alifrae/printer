"""Watcher schemas — the agent-facing contract for early-wake monitoring.

Split from ``watcher`` (the runtime) so consumers that only need the shapes —
the harness output models, the prompt builder — don't pull in the sleep
coordinator and everything it imports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Seconds between fast-path checks while markets trade. Agent-facing text quotes it.
FAST_PATH_CHECK_SECONDS = 30

# Tool calls a watch-script run may make. Agent-facing text quotes it.
WATCH_SCRIPT_CALL_LIMIT = 20

# WatcherSpec's fields that only a deployment running scripts shows its agents.
WATCH_SCRIPT_FIELDS = ("script", "script_seconds")

# Why a named watch script doesn't run: no code execution here, or a name that
# leaves the workspace.
type ScriptSkip = Literal["no_scripts", "outside_workspace"]


# Nested in CycleReport, so its docstring and field descriptions ship in the
# main agent's report schema.
class WatcherSpec(BaseModel):
    """Conditions to monitor while you sleep; one coming true wakes you early."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(
        description="What to watch for, in natural language. Can be price/level "
        "triggers, one of your resting orders filling (e.g. a stop-loss or "
        "take-profit) or reaching a final status (a cancel completing, a day "
        "order expiring unfilled), news events, macro/geopolitical developments, "
        "or anything checkable via tools (quotes, ticker news, web search). Be "
        "specific — state conditions literally so the check doesn't trigger "
        "ambiguously."
    )
    symbols: list[str] = Field(
        description="Tickers for the watcher to focus on when fetching "
        "quotes/news. Leave empty for news/macro watches not tied to "
        "specific tickers.",
    )
    poll_seconds: int = Field(
        default=1800,
        ge=120,
        le=21600,
        description="Seconds between the judgment checks — news, macro, compound "
        "conditions. Price levels and order fills/status changes named in your prompt "
        f"run on a separate fast path checked about every {FAST_PATH_CHECK_SECONDS}s, so a "
        "longer interval here doesn't slow those down. Levels are compared with the live "
        "quote, not trades: the bid or ask if you name one, otherwise the midpoint (for "
        "stocks outside regular hours, the side that crosses last). A brief move between "
        "checks can be missed. Routine monitoring is well served by 1800-3600; reserve "
        "shorter intervals for a situation developing fast (breaking news, an imminent "
        "catalyst), and use 3600-21600 when conditions change slowly or markets "
        "are closed. Scale with your sleep time — frequent checks on a long "
        "sleep rarely help, and the first check only runs after a full interval, "
        "so an interval longer than your sleep means no judgment checks that "
        "window (the fast path still runs).",
    )
    baseline: str = Field(
        description="Inventory of what you already know right now — list specific "
        "prices, levels, and known headlines/events by name. Source any numbers "
        "from this cycle's tool results, not from memory. The watcher treats "
        "anything not in the baseline as new, so a summarized baseline will "
        "re-trigger on facts you already know.",
    )
    script: str = Field(
        default="",
        description="Workspace Python file run every script_seconds while you sleep. A stdout "
        "line starting `WAKE:` wakes you with that run's output.",
    )
    script_seconds: int = Field(
        default=300, ge=30, le=21600, description="Seconds between script runs."
    )


# The watcher check's structured output. ``triggered`` asks for an early wake
# (verified by the advisor); ``reason`` and ``summary`` reach the next cycle's
# prompt through WatcherTriggerContext.
class WatcherCheckResult(BaseModel):
    """Whether the watched conditions are met right now."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    triggered: bool = Field(
        default=False,
        description="True only when stated conditions are literally met right now, "
        "grounded in tool results. Not for 'close enough' or different conditions.",
    )
    reason: str = Field(
        default="",
        description="What triggered (or why not). Include relevant prices and data.",
    )
    summary: str = Field(
        default="",
        description="Brief snapshot of watched symbols and current state.",
    )
    error: str | None = Field(
        default=None,
        description="Set when the check itself failed (timeout, API error, etc.).",
    )


class WatcherTriggerContext(BaseModel):
    """Injected into the next cycle's prompt when a watcher fires.

    Gives the waking agent full context on *why* it was woken early
    so it can act on the condition immediately.
    """

    model_config = ConfigDict(frozen=True)

    watcher_label: str = Field(description="Truncated watcher prompt (first 100 chars).")
    trigger_reason: str = Field(description="Why the watcher triggered (from WatcherCheckResult).")
    market_summary: str = Field(description="Market snapshot at trigger time.")
    triggered_at: datetime = Field(description="UTC timestamp when the watcher fired.")


class VetoedFire(BaseModel):
    """A watcher-proposed fire the advisor overrode, or dropped because the
    advisor couldn't check it."""

    model_config = ConfigDict(frozen=True)

    proposed: str = Field(description="The watcher's reason for proposing the fire.")
    override: str = Field(
        description="The advisor's reason for overriding it, or why it went unchecked."
    )
    unchecked: bool = Field(
        default=False, description="The advisor couldn't run, so the fire was dropped unchecked."
    )


class AdvisorConsult(BaseModel):
    """A question the watcher put to the advisor on a check that didn't fire."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(description="What the watcher asked.")
    advice: str = Field(description="The advisor's reasoning.")
    at: datetime = Field(description="When the consult completed.")


class WatchScriptSummary(BaseModel):
    """The watch script's part of a no-fire summary.

    Run counts and the last error are read from the stored runs, so they span
    a restart; a run cut short (by the window's end or a restart) counts as
    neither completed nor failed. The last output is held in memory, so after
    a restart it waits for a resumed run to complete.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="The script as the watcher named it.")
    skipped: ScriptSkip | None = Field(
        default=None, description="Why the script never ran: the deployment, or its name."
    )
    completed: int = Field(default=0, description="Runs that exited 0.")
    failed: int = Field(default=0, description="Runs that exited nonzero or timed out.")
    last_error: str | None = Field(default=None, description="The latest failed run's error.")
    last_output: str | None = Field(
        default=None, description="The last completed run's stdout, its final lines."
    )
    last_output_at: datetime | None = Field(
        default=None, description="When the run behind last_output ended."
    )


class WatcherSleepSummary(BaseModel):
    """Returned when a watcher window ended without a trigger.

    Gives the next cycle a factual one-liner about the monitoring period
    so the agent knows watchers were active, without a full market snapshot.
    Carries the failure tally too: a check that never ran observed no market
    state, and a window of those must not read as a quiet window — including
    the zero-attempt case where the window ended before the first check
    came due.

    Counts, duration and consults span every watcher armed for the sleep, so a
    restart mid-sleep doesn't truncate them. Vetoes and the fast path are the
    last watcher's own: they're held in memory.
    """

    model_config = ConfigDict(frozen=True)

    check_count: int = Field(description="Watcher checks attempted, including failures.")
    duration_seconds: int = Field(description="Seconds since the window's first watcher started.")
    symbols: list[str] = Field(description="Symbols that were monitored.")
    error_count: int = Field(default=0, description="Attempted checks that did not complete.")
    poll_seconds: int = Field(
        default=0, description="Requested interval between LLM judgment checks."
    )
    fast_path_watches: list[str] = Field(
        default_factory=list,
        description="Conditions on the fast path, as short "
        "agent-readable phrases (e.g. 'AAPL mid below 210', 'any order fill'). "
        "Price watches name the quote side they read.",
    )
    tier1_covers_prompt: bool = Field(
        default=False,
        description="Fast-path triggers carried every wake condition in the prompt.",
    )
    fast_path_failed: bool = Field(
        default=False,
        description="Fast-path trigger extraction failed for this window — only "
        "judgment checks ran.",
    )
    last_success_at: datetime | None = Field(
        default=None, description="When the most recent completed check finished."
    )
    vetoed_fires: list[VetoedFire] = Field(
        default_factory=list,
        description="Proposed fires the advisor overrode or couldn't check during the window "
        "(oldest first).",
    )
    consults: list[AdvisorConsult] = Field(
        default_factory=list,
        description="Advisor consults on completed checks that didn't fire (oldest first).",
    )
    prompt_watched: bool = Field(
        default=True,
        description="The prompt was watched; False when a script watched alone.",
    )
    script: WatchScriptSummary | None = Field(
        default=None, description="The watch script's runs, when the watcher named one."
    )

    @property
    def never_checked(self) -> bool:
        """The window ended before the first judgment check came due."""
        return self.check_count == 0

    @property
    def no_checks_completed(self) -> bool:
        """Every attempted check failed — the window observed no market state."""
        return self.check_count > 0 and self.error_count >= self.check_count
