"""`printer ctl` — control a running printer instance over HTTP."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn, cast

import httpx
import typer
from pydantic_core import ErrorDetails
from rich.console import Console
from rich.text import Text

from printer.dashboard.formatters import fmt_pnl
from printer.support.paths import ENV_FILE
from printer.support.utils import (
    ensure_utc,
    error_text,
    format_error_details,
    pluralize,
    position_unit_price,
)
from printer.tracking.models import (
    FEEDBACK_QUEUE_CATEGORIES,
    LIVE_SESSION_STATUSES,
    SessionStatus,
)

console = Console()
err_console = Console(stderr=True)

# C0 and C1 control characters but tab and newline: an escape sequence in
# agent or DB text would otherwise drive the operator's terminal.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _literal(value: object, style: str = "") -> Text:
    """*value* as text that prints as written: no markup or emoji, no control
    characters. Hand it to Rich as its own renderable; formatted into a markup
    string it would be parsed again. The style stays off table-cell padding."""
    return Text.styled(_CONTROL_CHARS.sub("", str(value)), style)


# ── ctl subcommand group ────────────────────────────────────────────────────

_DEFAULT_URL = "http://127.0.0.1:8080"

ctl_app = typer.Typer(
    name="ctl",
    help="Control a running printer instance over HTTP.",
    no_args_is_help=True,
)


# Connection config set by the ctl callback (via ctx.obj), read by the API helpers below.
@dataclass(frozen=True)
class CtlConfig:
    url: str
    password: str | None


_LOCAL_URL = "http://127.0.0.1:8081"
_PROD_URL = "http://127.0.0.1:9090"
_ENV_PROD = Path(".env.prod")


@ctl_app.callback()
def _ctl_setup(
    ctx: typer.Context,
    url: Annotated[
        str,
        typer.Option("--url", "-u", help="Dashboard URL", envvar="PRINTER_URL"),
    ] = _DEFAULT_URL,
    password: Annotated[
        str | None,
        typer.Option(
            "--password",
            "-P",
            help="Dashboard password or API token",
            envvar=["PRINTER_API_TOKEN", "PRINTER_PASSWORD"],
        ),
    ] = None,
    dev: Annotated[
        bool,
        typer.Option(
            "--dev", help="Target the local dev instance running from source (localhost:8080)"
        ),
    ] = False,
    local: Annotated[
        bool,
        typer.Option("--local", help="Target the local container (localhost:8081)"),
    ] = False,
    prod: Annotated[
        bool,
        typer.Option("--prod", help="Target the production dashboard, tunnelled to localhost:9090"),
    ] = False,
) -> None:
    """Configure connection to a running printer instance."""
    if sum([dev, local, prod]) > 1:
        console.print("[red]Error:[/red] pass at most one of --dev/--local/--prod.")
        raise typer.Exit(1)

    if prod:
        base_url = _PROD_URL
        env_file = _ENV_PROD
    elif local:
        base_url = _LOCAL_URL
        env_file = ENV_FILE
    elif dev:
        base_url = _DEFAULT_URL
        env_file = ENV_FILE
    else:
        base_url = url.rstrip("/")
        env_file = ENV_FILE

    # If no password from flag or env var, try env file
    if password is None and env_file.exists():
        from dotenv import dotenv_values

        values = dotenv_values(env_file)
        password = values.get("PRINTER_API_TOKEN") or values.get("PRINTER_PASSWORD") or None

    ctx.obj = CtlConfig(url=base_url, password=password)


def _api_headers(cfg: CtlConfig) -> dict[str, str]:
    """Build headers for JSON API requests."""
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if cfg.password:
        headers["Authorization"] = f"Bearer {cfg.password}"
    return headers


def _api_request(
    cfg: CtlConfig,
    method: str,
    path: str,
    *,
    json_body: dict[str, object] | None = None,
    timeout: float = 30.0,
) -> httpx.Response:
    """Make an API request with standard error handling."""
    try:
        resp = httpx.request(
            method,
            f"{cfg.url}{path}",
            headers=_api_headers(cfg),
            json=json_body,
            timeout=timeout,
        )
    except httpx.ConnectError:
        console.print("[red]Error:[/red] Cannot connect to", _literal(cfg.url))
        if cfg.url == _PROD_URL:
            console.print("Open the SSH tunnel to prod's dashboard first")
        elif cfg.url == _LOCAL_URL:
            console.print(
                "Start the local container with [bold]uv run s docker start[/bold]. If it is "
                "already running, [bold]docker compose logs printer[/bold] says why it isn't "
                "answering.",
                soft_wrap=True,
            )
        else:
            console.print(
                "Check that Printer is running from source. For the local container, add "
                "[bold]--local[/bold] right after [bold]ctl[/bold], or use [bold]--prod[/bold] "
                "for a server through its SSH tunnel."
            )
        raise typer.Exit(1) from None
    except httpx.ReadTimeout:
        console.print(
            "[red]Error:[/red] No answer from",
            _literal(cfg.url),
            f"within {timeout:g}s. The server may still be working: check the "
            "session's status before running the command again.",
        )
        raise typer.Exit(1) from None
    except httpx.TransportError as e:
        console.print(
            "[red]Error:[/red] Request to",
            _literal(cfg.url),
            "failed:",
            _literal(error_text(e)),
        )
        raise typer.Exit(1) from None

    if resp.status_code == 401:
        console.print("[red]Error:[/red] Authentication failed. Check --password.")
        raise typer.Exit(1)

    if resp.status_code >= 400:
        try:
            data = resp.json()
            detail = data.get("detail", data.get("error", resp.text))
        except ValueError:
            detail = resp.text
        if isinstance(detail, list):  # a refused request: each field and why, its "body" dropped
            detail = format_error_details(
                [cast(ErrorDetails, {**e, "loc": e["loc"][1:] or e["loc"]}) for e in detail]
            )
        console.print("[red]Error:[/red]", _literal(detail))
        raise typer.Exit(1)

    return resp


_ALL_SESSIONS = 1000
_LIQUIDATE_TIMEOUT = 300.0

_STOPPED = frozenset({SessionStatus.STOPPED})

# A scope lists the statuses a strategy name resolves among, in preference order.
type _Scope = tuple[frozenset[SessionStatus], ...]
_LIVE_ONLY: _Scope = (LIVE_SESSION_STATUSES,)
_STOPPED_ONLY: _Scope = (_STOPPED,)
_PREFER_LIVE: _Scope = (LIVE_SESSION_STATUSES, _STOPPED)
# For commands that move money: a name must identify exactly one session.
_EXACT: _Scope = (frozenset(SessionStatus),)


def _describe_session(s: dict[str, Any]) -> Text:
    started = s["started_at"][:16].replace("T", " ")
    return _literal(f"{s['strategy']} {s['session_id']} ({s['status']}, started {started})")


def _fail_listing(message: str, sessions: list[dict[str, Any]]) -> NoReturn:
    console.print("[red]Error:[/red]", _literal(message))
    for s in sessions:
        console.print(" ", _describe_session(s))
    raise typer.Exit(1)


def _is_full_session_id(target: str) -> bool:
    return len(target) == 12 and all(c in "0123456789abcdef" for c in target)


def _match_session(
    sessions: list[dict[str, Any]], target: str, scope: _Scope
) -> dict[str, Any] | None:
    """Find the one session *target* names, or None to pass it through to the server."""
    by_id = next((s for s in sessions if s["session_id"] == target), None)
    if by_id is not None:
        return by_id
    if len(sessions) >= _ALL_SESSIONS:
        if _is_full_session_id(target):
            return None
        console.print(
            "[red]Error:[/red] Too many sessions to resolve a name or prefix; "
            "pass a full session ID"
        )
        raise typer.Exit(1)

    named = [s for s in sessions if s["strategy"] == target]
    if named:
        for statuses in scope:
            in_scope = [s for s in named if s["status"] in statuses]
            if len(in_scope) == 1:
                return in_scope[0]
            if in_scope:
                _fail_listing(
                    f"'{target}' matches {len(in_scope)} sessions; pass a session ID:", in_scope
                )
        _fail_listing(f"No '{target}' session this command can act on; found:", named)

    by_prefix = [s for s in sessions if s["session_id"].startswith(target)]
    if len(by_prefix) > 1:
        _fail_listing(f"Ambiguous prefix '{target}' matches {len(by_prefix)} sessions:", by_prefix)
    return by_prefix[0] if by_prefix else None


def _resolve_target(cfg: CtlConfig, target: str, scope: _Scope, *, announce: bool = True) -> str:
    """Resolve a session ID, strategy name, or ID prefix to a full session ID.

    A strategy name resolves among the sessions *scope* allows, and must name
    exactly one. With *announce*, prints the resolved session so logs record
    exactly what a state-changing command acted on. Unmatched targets pass
    through unchanged for the server to 404.
    """
    resp = _api_request(cfg, "GET", f"/api/ctl/sessions?limit={_ALL_SESSIONS}", timeout=10.0)
    sessions: list[dict[str, Any]] = resp.json().get("sessions", [])
    session = _match_session(sessions, target, scope)
    if session is None:
        return target
    if announce:
        console.print("→", _describe_session(session))
    return str(session["session_id"])


@ctl_app.command()
def status(ctx: typer.Context) -> None:
    """Show sessions and credential accounts on the running printer instance."""
    cfg: CtlConfig = ctx.obj
    resp = _api_request(cfg, "GET", f"/api/ctl/sessions?limit={_ALL_SESSIONS}")
    sessions: list[dict[str, object]] = resp.json().get("sessions", [])
    _print_sessions(sessions)
    resp = _api_request(cfg, "GET", "/api/ctl/credentials")
    _print_accounts(resp.json().get("providers", []))


_ACCOUNT_STATE_STYLE = {"available": "green", "capped": "yellow", "refused": "red"}


def _print_accounts(providers: list[dict[str, Any]]) -> None:
    from rich.table import Table

    for provider in providers:
        # .get: a server from before the field omits it.
        title = provider.get("title", provider["provider"])
        table = Table(title=_literal(title, "table.title"))
        table.add_column("Account", style="cyan")
        table.add_column("State")
        table.add_column("Detail")
        for account in provider["accounts"]:
            style = _ACCOUNT_STATE_STYLE[account["state"]]
            detail = _literal(account["detail"])
            if account.get("manage_url"):
                detail.append(f" · manage usage: {account['manage_url']}")
            if account["state"] == "refused" and account["refusal_error"]:
                detail.append("\n").append(_literal(account["refusal_error"], "dim"))
            table.add_row(
                _literal(account["label"]), _literal(account["state_label"], style), detail
            )
        console.print(table)


def _print_sessions(sessions: list[dict[str, object]]) -> None:
    if not sessions:
        console.print("[dim]No sessions[/dim]")
        return

    from rich.table import Table

    table = Table(title="Sessions")
    # The short fixed values stay on one line; on a narrow console the name and the
    # markets fold onto more lines instead.
    table.add_column("Strategy", style="cyan", overflow="fold")
    table.add_column("Session ID", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Cycles", justify="right", no_wrap=True)
    table.add_column("Markets", overflow="fold")
    table.add_column("Next Wake", no_wrap=True)

    for s in sessions:
        sid = _literal(str(s.get("session_id", ""))[:12])
        status_val = str(s.get("status", ""))
        style = ""
        if status_val in ("running", "sleeping"):
            style = "green"
        elif status_val == "stopped":
            style = "dim"
        wake_at = s.get("next_wake_at")
        wake = _literal(f"{ensure_utc(str(wake_at)):%b %d %H:%MZ}" if wake_at else "—")
        markets_list = s.get("markets")
        markets_str = ", ".join(markets_list) if isinstance(markets_list, list) else "—"
        table.add_row(
            _literal(s.get("strategy", "—")),
            sid,
            _literal(status_val, style),
            _literal(s.get("cycle_count", 0)),
            _literal(markets_str),
            wake,
        )

    console.print(table)


@ctl_app.command()
def session(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
) -> None:
    """Show detailed info for a session."""
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _PREFER_LIVE, announce=False)
    resp = _api_request(cfg, "GET", f"/api/ctl/sessions/{session_id}")
    data = resp.json()

    from rich.panel import Panel
    from rich.table import Table

    s = data["session"]
    info = Text.assemble(
        _literal(s["strategy"], "bold"),
        _literal(
            f"  ({s['session_id'][:12]})\n"
            f"Status: {s['status']}  |  Cycles: {s['cycle_count']}  |  "
            f"Markets: {', '.join(s['markets'])}\n"
            f"Started: {s['started_at']}"
        ),
    )
    info.append(_literal(f"\nNext wake: {s.get('next_wake_at') or '—'}"))
    # .get: a server from before the field omits it.
    if failing := s.get("failing_since"):
        reason = s.get("failing_reason")
        info.append(_literal(f"\nFailing since {failing}" + (f": {reason}" if reason else "")))
    console.print(Panel(info, title="Session"))

    # P&L
    # Unrealized and total are null while a position has no price.
    pnl = {k: "—" if v is None else f"${v}" for k, v in data["pnl"].items()}
    # A server from before this field sends none; ctl runs one release either side.
    on_open = data["pnl"].get("realized_on_open", "0")
    console.print(
        "\n[bold]P&L:[/bold] ",
        _literal(
            f"Realized: {pnl['realized']}"
            + (f" (incl. ${on_open} on open positions)" if on_open != "0" else "")
            + f"  |  Unrealized: {pnl['unrealized']}  |  Total: {pnl['total']}"
        ),
    )

    # Positions
    positions = data.get("positions", [])
    if positions:
        table = Table(title="Positions")
        table.add_column("Symbol", style="cyan")
        table.add_column("Qty", justify="right")
        table.add_column("Side")
        table.add_column("Avg Entry", justify="right")
        table.add_column("Current", justify="right")
        table.add_column("P&L", justify="right")
        for p in positions:
            position = (
                p["symbol"],
                p["qty"],
                p["side"],
                p["avg_entry_price"],
                p.get("current_price") or "—",
                p.get("unrealized_pnl") or "—",
            )
            table.add_row(*map(_literal, position))
        console.print(table)

    # Recent orders
    orders = data.get("recent_orders", [])
    if orders:
        table = Table(title="Recent Orders")
        table.add_column("Time")
        table.add_column("Symbol", style="cyan")
        table.add_column("Side")
        table.add_column("Qty", justify="right")
        table.add_column("Type")
        table.add_column("Fill", justify="right")
        table.add_column("Status")
        for o in orders:
            order = (
                o["created_at"],
                o["symbol"],
                o["side"],
                o["qty"],
                o.get("order_type") or "—",
                o.get("filled_avg_price") or "—",
                o["status"],
            )
            table.add_row(*map(_literal, order))
        console.print(table)

    # An older server sends no settlements.
    settlements = data.get("settlements", [])
    if settlements:
        table = Table(title="Settlements")
        table.add_column("Time")
        table.add_column("Symbol", style="cyan")
        table.add_column("Qty", justify="right")
        table.add_column("Price", justify="right")
        table.add_column("P&L", justify="right")
        table.add_column("Result")
        table.add_column("Note")
        for s in settlements:
            result = f"closed outside Printer ({s['source']})" if s.get("source") else s["result"]
            row = (
                s["settled_at"],
                s["symbol"],
                s["qty"],
                s["price"],
                s["pnl"],
                result or "—",
                s.get("note") or "",
            )
            table.add_row(*map(_literal, row))
        console.print(table)


@ctl_app.command(name="start")
def start_strategy_remote(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Strategy name to start")],
) -> None:
    """Start a strategy on the running printer instance."""
    cfg: CtlConfig = ctx.obj
    resp = _api_request(cfg, "POST", f"/api/ctl/strategies/{name}/start")
    data = resp.json()
    sid = data["session_id"][:12]
    console.print("[bold green]Started:[/bold green]", _literal(f"{name} → session {sid}"))
    # .get: a server older than this ctl sends none.
    if warning := data.get("warning"):
        console.print("[yellow]Warning:[/yellow]", _literal(warning))


@ctl_app.command()
def stop(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Force-stop immediately without waiting"),
    ] = False,
) -> None:
    """Stop a running session. Use --force to stop immediately."""
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _LIVE_ONLY)
    if force:
        _api_request(cfg, "POST", f"/api/ctl/sessions/{session_id}/force-stop")
        console.print("[bold green]Force stopped[/bold green]")
    else:
        _api_request(cfg, "POST", f"/api/ctl/sessions/{session_id}/stop")
        console.print("[bold green]Stopping:[/bold green] waiting for cycle to finish")


@ctl_app.command(name="stop-all")
def stop_all(
    ctx: typer.Context,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Force-stop all immediately"),
    ] = False,
) -> None:
    """Stop all running sessions."""
    cfg: CtlConfig = ctx.obj
    params = "?force=true" if force else ""
    _api_request(cfg, "POST", f"/api/ctl/sessions/stop-all{params}")
    if force:
        console.print("[bold green]Force stopped all sessions[/bold green]")
    else:
        console.print(
            "[bold green]Stopping all sessions:[/bold green] waiting for cycles to finish"
        )


_DRAIN_POLL_SECONDS = 5.0
# Running from a cycle's start until the session goes to sleep; stopping while a stop
# waits for the cycle to end.
_IN_CYCLE = frozenset({SessionStatus.RUNNING, SessionStatus.STOPPING})


@ctl_app.command()
def drain(
    ctx: typer.Context,
    timeout: Annotated[
        int,
        typer.Option("--timeout", "-t", min=0, max=3600, help="Seconds to wait at most"),
    ] = 1200,
) -> None:
    """Wait for the cycles in flight to finish, so a restart cuts none.

    Exits 0 once no session is in a cycle, or 3 if one still is at --timeout. It holds
    nothing back: a cycle can still start before the restart.
    """
    cfg: CtlConfig = ctx.obj
    deadline = time.monotonic() + timeout
    shown: list[str] = []
    while True:
        resp = _api_request(cfg, "GET", f"/api/ctl/sessions?limit={_ALL_SESSIONS}")
        in_cycle = sorted(
            f"{s['strategy']} ({s['session_id']})"
            for s in resp.json().get("sessions", [])
            if s["status"] in _IN_CYCLE
        )
        if not in_cycle:
            console.print("[bold green]Drained:[/bold green] no cycle in flight")
            return
        names = _literal(", ".join(in_cycle))
        in_flight = f"{pluralize(len(in_cycle), 'cycle')} in flight:"
        if in_cycle != shown:
            console.print(f"Waiting for {in_flight}", names)
            shown = in_cycle
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            console.print(f"[red]Timed out[/red] after {timeout}s with {in_flight}", names)
            raise typer.Exit(3)
        time.sleep(min(_DRAIN_POLL_SECONDS, remaining))


@ctl_app.command()
def wake(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
) -> None:
    """Wake a sleeping session, triggering the next cycle."""
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _LIVE_ONLY)
    _api_request(cfg, "POST", f"/api/ctl/sessions/{session_id}/wake")
    console.print("[bold green]Waking session[/bold green]")


@ctl_app.command()
def resume(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
) -> None:
    """Resume a stopped session."""
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _STOPPED_ONLY)
    resp = _api_request(cfg, "POST", f"/api/ctl/sessions/{session_id}/resume")
    data = resp.json()
    new_sid = data["session_id"][:12]
    console.print("[bold green]Resumed:[/bold green]", _literal(f"session {new_sid}"))


@ctl_app.command()
def liquidate(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip the confirmation prompt"),
    ] = False,
) -> None:
    """Cancel a stopped session's open orders and send an order to close each position.

    Closes may fill late or only in part: outside regular hours, stock and option closes
    wait for the open; a Kalshi close fills what it can at once and leaves the rest held.
    The session stays stopped and resumable.
    """
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _EXACT)
    if not yes and not typer.confirm(
        "Cancel this session's open orders and send an order to close each position?"
        " Closes may fill late or only in part."
    ):
        raise typer.Exit(0)
    # The server keeps closing after a client timeout, so wait long enough that
    # the operator doesn't retry into a liquidation still in flight.
    resp = _api_request(
        cfg, "POST", f"/api/ctl/sessions/{session_id}/liquidate", timeout=_LIQUIDATE_TIMEOUT
    )
    closed = resp.json()["closed"]
    console.print(f"[bold green]Sent {pluralize(closed, 'closing order')}[/bold green]")


@ctl_app.command(name="ops-run")
def ops_run(ctx: typer.Context) -> None:
    """Trigger an ops monitor review (runs in background)."""
    cfg: CtlConfig = ctx.obj
    _api_request(cfg, "POST", "/api/ctl/ops/run")
    console.print("[bold green]Ops review started[/bold green]")


@ctl_app.command()
def msg(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
    message: Annotated[str, typer.Argument(help="Message to send to the agent")],
) -> None:
    """Send a message to a session's agent (delivered next cycle)."""
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _PREFER_LIVE)
    _api_request(
        cfg, "POST", f"/api/ctl/sessions/{session_id}/message", json_body={"message": message}
    )
    console.print("[bold green]Message sent[/bold green]")


@ctl_app.command("adjust-position")
def adjust_position(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
    symbol: Annotated[str, typer.Argument(help="Symbol whose position to adjust")],
    old_rate: Annotated[str, typer.Option("--old-rate", help="Rate pair: qty scales by new/old")],
    new_rate: Annotated[
        str, typer.Option("--new-rate", help="e.g. 2-for-1 split: --old-rate 1 --new-rate 2")
    ],
    note: Annotated[
        str, typer.Option("--note", help="Context recorded in the journal and agent notice")
    ] = "",
) -> None:
    """Rescale a session's position (splits etc.): qty x new/old, avg entry x old/new.

    Journaled like an automatic corporate-action adjustment — the safe
    alternative to editing the database, which would trip the ledger replay
    check. The session's agent receives a system notice next cycle.
    """
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _EXACT)
    resp = _api_request(
        cfg,
        "POST",
        f"/api/ctl/sessions/{session_id}/adjust-position",
        json_body={"symbol": symbol, "old_rate": old_rate, "new_rate": new_rate, "note": note},
    )
    result = resp.json()
    change = (
        f"{result['symbol']}: {result['qty_before']} @ {result['avg_entry_before']} -> "
        f"{result['qty_after']} @ {result['avg_entry_after']}"
    )
    console.print("[bold green]Adjusted[/bold green]", _literal(change))


def _close_preview(
    cfg: CtlConfig, session_id: str, symbol: str, price: str, qty: str | None, fee: str | None
) -> str:
    """What recording the close books, from the position the session holds."""
    data = _api_request(cfg, "GET", f"/api/ctl/sessions/{session_id}").json()
    held_row = next((p for p in data["positions"] if p["symbol"].upper() == symbol.upper()), None)
    if held_row is None:
        msg = f"No open {symbol} position in this session"
        books = [p["symbol"] for p in data["positions"] if p["symbol"].startswith(f"{symbol}:")]
        if books:
            msg += f"; it holds {', '.join(books)}"
        console.print("[red]Error:[/red]", _literal(msg))
        raise typer.Exit(1)
    try:
        held, avg = Decimal(held_row["qty"]), Decimal(held_row["avg_entry_price"])
        closing = abs(held) if qty is None else Decimal(qty)
        charged = Decimal(fee or 0)
        closed = closing if held > 0 else -closing
        pnl = closed * (position_unit_price(held_row["symbol"], Decimal(price)) - avg) - charged
    except InvalidOperation:
        raise typer.BadParameter("--price, --qty and --fee take numbers") from None
    short = " short" if held < 0 else ""
    return (
        f"{closing} of {abs(held)}{short} {held_row['symbol']} closed "
        f"outside Printer at ${price}, fee ${charged}, realizing {fmt_pnl(pnl)['value']}."
    )


@ctl_app.command("record-close")
def record_close(
    ctx: typer.Context,
    target: Annotated[str, typer.Argument(help="Strategy name or session ID (prefix)")],
    symbol: Annotated[str, typer.Argument(help="Symbol of the position closed at the broker")],
    price: Annotated[
        str,
        typer.Option(
            "--price",
            help="Fill price as the broker shows it: per share for an option, the held "
            "contract's price for a prediction contract",
        ),
    ],
    qty: Annotated[
        str | None,
        typer.Option("--qty", help="Quantity closed, when not the whole position"),
    ] = None,
    fee: Annotated[
        str | None,
        typer.Option("--fee", help="What the broker charged for this close, in dollars"),
    ] = None,
    note: Annotated[
        str,
        typer.Option(
            "--note", help="Why, kept with the close and shown beside it (500 characters at most)"
        ),
    ] = "",
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip the confirmation prompt"),
    ] = False,
) -> None:
    """Record that a stopped session's position was closed outside Printer, at the broker.

    Books the close at --price, net of --fee, through the settlement journal, so the
    session's book matches the account and the ledger replay check holds. Nothing is
    sent to the broker. The session's agent is told the position was closed outside
    its orders.
    """
    cfg: CtlConfig = ctx.obj
    session_id = _resolve_target(cfg, target, _EXACT)
    if not yes and not typer.confirm(
        f"{_close_preview(cfg, session_id, symbol, price, qty, fee)}\n"
        "Nothing is sent to the broker, and this can't be undone. Record it?"
    ):
        raise typer.Exit(0)
    body: dict[str, object] = {"symbol": symbol, "price": price}
    if qty is not None:
        body["qty"] = qty
    if fee is not None:
        body["fee"] = fee
    if note:
        body["note"] = note
    resp = _api_request(cfg, "POST", f"/api/ctl/sessions/{session_id}/record-close", json_body=body)
    result = resp.json()
    change = (
        f"{result['symbol']}: {result['qty_closed']} closed at ${result['price']}, "
        f"P&L {fmt_pnl(Decimal(result['pnl']))['value']}; {result['qty_after']} left"
    )
    console.print("[bold green]Recorded[/bold green]", _literal(change))


_SEV_STYLES = {"critical": "bold red", "warning": "yellow"}
_OUTCOME_STYLES = {"resolved": "green", "dismissed": "dim"}


_JsonFlag = Annotated[
    bool, typer.Option("--json", help="Print the full record(s) as JSON, for scripts")
]


def _fetch_page(cfg: CtlConfig, path: str, key: str, limit: int) -> list[dict[str, object]]:
    """GET one page of records; a full page may hide more, so say so on stderr."""
    items: list[dict[str, object]] = _api_request(cfg, "GET", path).json().get(key, [])
    if len(items) >= limit:
        err_console.print(f"[dim]Showing the first {limit}; pass --limit for more[/dim]")
    return items


def _format_outcome(f: dict[str, object]) -> Text:
    """``resolved 09-20`` style cell, or blank for an open finding or feedback item."""
    outcome = str(f.get("outcome") or "")
    if not outcome:
        return Text()
    style = _OUTCOME_STYLES.get(outcome, "dim")
    when = str(f.get("outcome_at") or "")[5:10]
    return _literal(f"{outcome} {when}", style)


@ctl_app.command()
def findings(
    ctx: typer.Context,
    finding_id: Annotated[
        str | None, typer.Argument(help="Finding ID (prefix) for detail view")
    ] = None,
    severity: Annotated[
        str | None, typer.Option(help="Filter by severity (critical/warning)")
    ] = None,
    all_: Annotated[
        bool, typer.Option("--all", help="Include resolved and dismissed findings")
    ] = False,
    limit: Annotated[int, typer.Option(help="Max findings to show")] = 20,
    as_json: _JsonFlag = False,
) -> None:
    """List open ops findings, or show one in detail."""
    cfg: CtlConfig = ctx.obj
    if finding_id is not None:
        _show_finding_detail(cfg, finding_id, as_json=as_json)
        return

    params = f"?limit={limit}"
    if severity:
        params += f"&severity={severity}"
    if not all_:
        params += "&open_only=true"
    items = _fetch_page(cfg, f"/api/ctl/ops/findings{params}", "findings", limit)
    if as_json:
        typer.echo(json.dumps(items, indent=2))
        return

    if not items:
        console.print("[dim]No findings[/dim]" if all_ else "[dim]No open findings[/dim]")
        return

    from rich.table import Table

    table = Table(title="Ops Findings")
    table.add_column("ID")
    table.add_column("Severity")
    table.add_column("Category")
    table.add_column("Strategy")
    table.add_column("Finding")
    if all_:
        table.add_column("Outcome")
    table.add_column("Time", style="dim")

    for f in items:
        sev = str(f.get("severity", ""))
        style = _SEV_STYLES.get(sev, "")
        fid = str(f.get("id", ""))[:8]
        strategy = str(f.get("strategy_name") or "—")
        finding_text = str(f.get("finding", ""))
        if len(finding_text) > 60:
            finding_text = finding_text[:57] + "..."
        created = str(f.get("created_at", ""))[:16]
        cells = [
            _literal(fid),
            _literal(sev, style),
            _literal(f.get("category", "")),
            _literal(strategy),
            _literal(finding_text),
        ]
        if all_:
            cells.append(_format_outcome(f))
        cells.append(_literal(created))
        table.add_row(*cells)

    console.print(table)


def _show_finding_detail(cfg: CtlConfig, finding_id: str, *, as_json: bool = False) -> None:
    """Display full detail for a single finding."""
    resp = _api_request(cfg, "GET", f"/api/ctl/ops/findings/{finding_id}")
    f = resp.json().get("finding", {})
    if as_json:
        typer.echo(json.dumps(f, indent=2))
        return

    from rich.panel import Panel

    sev = f.get("severity", "")
    header = Text.assemble(_literal(sev.upper(), "bold"), " — ", _literal(f.get("category", "")))
    if f.get("strategy_name"):
        header.append(" — ").append(_literal(f["strategy_name"]))

    body = _literal(f.get("finding", ""))
    if f.get("recommendation"):
        rec = _literal(f["recommendation"])
        body.append(Text.assemble("\n\n", ("Recommendation:", "bold"), " ", rec))
    if f.get("evidence"):
        body.append(Text.assemble("\n\n", ("Evidence:", "bold"), "\n", _literal(f["evidence"])))
    body.append(_outcome_detail(f))

    subtitle = _literal(f"ID: {f.get('id', finding_id)[:8]}")
    console.print(Panel(body, title=header, subtitle=subtitle))


def _outcome_detail(f: dict[str, Any]) -> Text:
    """The detail panel's outcome line, or nothing while it's open."""
    if not f.get("outcome"):
        return Text()
    outcome = f"{f['outcome']} ({str(f.get('outcome_at', ''))[:16]})"
    line = Text.assemble("\n\n", ("Outcome:", "bold"), " ", _literal(outcome))
    if f.get("outcome_note"):
        line.append(" — ").append(_literal(f["outcome_note"]))
    return line


class TriageOutcome(StrEnum):
    RESOLVE = "resolve"
    DISMISS = "dismiss"
    REOPEN = "reopen"


def _usage_error(message: str) -> NoReturn:
    console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(1)


def _record_outcome(
    cfg: CtlConfig, path: str, key: str, outcome: TriageOutcome, note: str | None
) -> None:
    """POST a triage verb to an ``.../outcome`` endpoint and print its confirmation."""
    match outcome:
        case TriageOutcome.RESOLVE:
            api_outcome = "resolved"
        case TriageOutcome.DISMISS:
            api_outcome = "dismissed"
        case TriageOutcome.REOPEN:
            if note is not None:
                _usage_error("--note requires resolve or dismiss")
            api_outcome = "open"
        case _:
            raise ValueError(f"Unknown outcome: {outcome!r}")
    body: dict[str, object] = {"outcome": api_outcome, "note": note or ""}
    data = _api_request(cfg, "POST", path, json_body=body).json()
    console.print(_literal(data["label"], "bold green"), _literal(str(data[key]["id"])[:8]))


@ctl_app.command()
def triage(
    ctx: typer.Context,
    finding_id: Annotated[str, typer.Argument(help="Finding ID (prefix)")],
    outcome: Annotated[
        TriageOutcome,
        typer.Argument(
            help="resolve: something was changed; dismiss: not useful or expected; "
            "reopen: clear the outcome"
        ),
    ],
    note: Annotated[
        str | None,
        typer.Option(
            "--note",
            help="One line the ops monitor reads: what changed, or why it's expected "
            "(500 characters max)",
        ),
    ] = None,
) -> None:
    """Record the operator's outcome on an ops finding."""
    path = f"/api/ctl/ops/findings/{finding_id}/outcome"
    _record_outcome(ctx.obj, path, "finding", outcome, note)


_CAT_STYLES = {
    "issue": "bold red",
    "suggestion": "green",
    "missing_capability": "yellow",
    "observation": "dim",
}


@ctl_app.command()
def feedback(
    ctx: typer.Context,
    feedback_id: Annotated[
        str | None,
        typer.Argument(help="Feedback ID (prefix): show it, or record an outcome on it"),
    ] = None,
    outcome: Annotated[
        TriageOutcome | None,
        typer.Argument(
            help="resolve: something was changed; dismiss: not useful, expected or a "
            "duplicate; reopen: clear the outcome"
        ),
    ] = None,
    note: Annotated[
        str | None,
        typer.Option(
            "--note",
            help="One line for your record: what changed, or why it's expected "
            "(500 characters max). The agent never sees it",
        ),
    ] = None,
    category: Annotated[
        str | None,
        typer.Option(help="Filter by category (issue/suggestion/missing_capability/observation)"),
    ] = None,
    strategy: Annotated[
        str | None, typer.Option("--strategy", "-s", help="Filter by strategy")
    ] = None,
    all_: Annotated[
        bool,
        typer.Option("--all", help="Include observations and resolved or dismissed items"),
    ] = False,
    limit: Annotated[int, typer.Option(help="Max items to show")] = 20,
    as_json: _JsonFlag = False,
) -> None:
    """List open agent feedback, show one item, or record an outcome on it.

    Open = issues, missing capabilities and suggestions with no outcome yet;
    observations never wait in the queue.
    """
    cfg: CtlConfig = ctx.obj
    if outcome is not None:
        if as_json:
            _usage_error("--json shows records; record an outcome without it")
        _record_outcome(cfg, f"/api/ctl/feedback/{feedback_id}/outcome", "feedback", outcome, note)
        return
    if note is not None:
        _usage_error("--note requires resolve or dismiss")
    if feedback_id is not None:
        _show_feedback_detail(cfg, feedback_id, as_json=as_json)
        return

    # A category that never queues (observations) lists every item of it.
    open_only = not all_ and (category is None or category in FEEDBACK_QUEUE_CATEGORIES)
    params = f"?limit={limit}"
    if category:
        params += f"&category={category}"
    if strategy:
        params += f"&strategy={strategy}"
    if open_only:
        params += "&open_only=true"
    items = _fetch_page(cfg, f"/api/ctl/feedback{params}", "feedback", limit)
    if as_json:
        typer.echo(json.dumps(items, indent=2))
        return

    if not items:
        console.print("[dim]No open feedback[/dim]" if open_only else "[dim]No feedback[/dim]")
        return

    from rich.table import Table

    table = Table(title="Agent Feedback")
    table.add_column("ID")
    table.add_column("Category")
    table.add_column("Strategy")
    table.add_column("Message")
    if not open_only:
        table.add_column("Outcome")
    table.add_column("Session", style="dim")
    table.add_column("Time", style="dim")

    for f in items:
        cat = str(f.get("category", ""))
        style = _CAT_STYLES.get(cat, "")
        msg = str(f.get("message", ""))
        if len(msg) > 60:
            msg = msg[:57] + "..."
        cells = [
            _literal(str(f.get("id", ""))[:8]),
            _literal(cat, style),
            _literal(f.get("strategy_name") or "—"),
            _literal(msg),
        ]
        if not open_only:
            cells.append(_format_outcome(f))
        cells += [
            _literal(str(f.get("session_id", ""))[:8]),
            _literal(str(f.get("created_at", ""))[:16]),
        ]
        table.add_row(*cells)

    console.print(table)


def _show_feedback_detail(cfg: CtlConfig, feedback_id: str, *, as_json: bool = False) -> None:
    """Display full detail for a single feedback item."""
    resp = _api_request(cfg, "GET", f"/api/ctl/feedback/{feedback_id}")
    f = resp.json().get("feedback", {})
    if as_json:
        typer.echo(json.dumps(f, indent=2))
        return

    from rich.panel import Panel

    cat = f.get("category", "")
    header = _literal(cat.upper(), "bold")
    if f.get("strategy_name"):
        header.append(" — ").append(_literal(f["strategy_name"]))

    body = _literal(f.get("message", ""))
    if f.get("cycle_id"):
        body.append(Text.assemble("\n\n", ("Cycle:", "bold"), " ", _literal(f["cycle_id"][:8])))
    body.append(_outcome_detail(f))

    subtitle = _literal(
        f"ID: {f.get('id', feedback_id)[:8]} · Session: {str(f.get('session_id', ''))[:8]}"
    )
    console.print(Panel(body, title=header, subtitle=subtitle))


# ── Tool testing commands ────────────────────────────────────────────────────


def _parse_arg_value(value: str) -> Any:
    """Parse a CLI arg value — JSON-like values are parsed, else treated as string."""
    try:
        return json.loads(value)
    except ValueError:
        return value


@ctl_app.command()
def tools(
    ctx: typer.Context,
    strategy: Annotated[
        str | None,
        typer.Option("--strategy", "-s", help="Filter by strategy context"),
    ] = None,
) -> None:
    """List available MCP tools."""
    cfg: CtlConfig = ctx.obj
    params = f"?strategy={strategy}" if strategy else ""
    resp = _api_request(cfg, "GET", f"/api/ctl/tools{params}")
    data = resp.json()
    tool_list: list[dict[str, Any]] = data.get("tools", [])

    if not tool_list:
        console.print("[dim]No tools available[/dim]")
        return

    from rich.table import Table

    title = _literal(f"MCP Tools ({strategy})", "table.title") if strategy else "MCP Tools"
    table = Table(title=title)
    table.add_column("Name", style="cyan")
    table.add_column("Description")
    table.add_column("Tags", style="dim")

    for t in tool_list:
        name = t.get("name", "")
        desc = t.get("description", "")
        # Truncate long descriptions
        if len(desc) > 80:
            desc = desc[:77] + "..."
        tags = ", ".join(t.get("tags", []))
        table.add_row(_literal(name), _literal(desc), _literal(tags))

    console.print(table)
    if strategy:
        console.print(_literal(_order_tools_line(tool_list)))


def _acts_on_orders(tool: dict[str, Any]) -> bool:
    # Only the TRADE and CANCEL presets (mcp/auth.py) are neither read-only nor closed-world.
    # A missing hint takes MCP's default, so a tool without annotations counts.
    hints = tool.get("annotations") or {}
    return not hints.get("readOnlyHint", False) and bool(hints.get("openWorldHint", True))


def _order_tools_line(tool_list: list[dict[str, Any]]) -> str:
    """Which of a strategy's tools place, change or cancel an order."""
    names = [t.get("name", "") for t in tool_list if _acts_on_orders(t)]
    if not names:
        return "No tool here places, changes or cancels an order."
    verbs = "places, changes or cancels" if len(names) == 1 else "place, change or cancel"
    return f"{pluralize(len(names), 'tool')} {verbs} orders: {', '.join(names)}."


@ctl_app.command()
def tool(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Tool name to call")],
    arg: Annotated[
        list[str] | None,
        typer.Option("--arg", "-a", help="Tool argument as KEY=VALUE"),
    ] = None,
    strategy: Annotated[
        str | None,
        typer.Option("--strategy", "-s", help="Strategy context for the call"),
    ] = None,
    role: Annotated[
        str | None,
        typer.Option("--role", "-r", help="Session role (e.g. 'watcher' for role-gated tools)"),
    ] = None,
    writable: Annotated[
        bool,
        typer.Option("--writable", "-w", help="Allow write tools (default: read-only)"),
    ] = False,
    timeout: Annotated[
        float,
        typer.Option("--timeout", "-t", help="HTTP timeout in seconds"),
    ] = 120.0,
) -> None:
    """Call an MCP tool. Example: printer ctl tool fetch_webpage --arg url=https://example.com"""
    cfg: CtlConfig = ctx.obj
    # Parse --arg KEY=VALUE pairs
    args: dict[str, Any] = {}
    for a in arg or []:
        if "=" not in a:
            console.print(
                "[red]Error:[/red]", _literal(f"Invalid arg format '{a}' — use KEY=VALUE")
            )
            raise typer.Exit(1)
        key, value = a.split("=", 1)
        args[key] = _parse_arg_value(value)

    body: dict[str, object] = {"args": args, "read_only": not writable, "timeout": timeout}
    if strategy:
        body["strategy"] = strategy
    if role:
        body["role"] = role

    resp = _api_request(
        cfg, "POST", f"/api/ctl/tools/{name}/call", json_body=body, timeout=timeout + 30
    )
    data = resp.json()

    # Pretty-print the result content
    content_blocks = data.get("content", [])
    for block in content_blocks:
        if "text" in block:
            text = block["text"]
            # Try to format as JSON
            try:
                parsed = json.loads(text)
                console.print(_literal(json.dumps(parsed, indent=2)))
            except ValueError:
                console.print(_literal(text))
        else:
            # Non-text blocks (e.g. an image) have no `text` field — describe them
            # so the call doesn't render as empty output.
            kind = block.get("type", "unknown")
            data_b64 = block.get("data") or ""
            size = (len(data_b64) * 3) // 4 if data_b64 else 0
            mime = block.get("mimeType", "")
            detail = f", {mime}" if mime else ""
            console.print(_literal(f"<{kind} content: ~{size:,} bytes{detail}>", "dim"))


@ctl_app.command(name="test-session")
def test_session_cmd(
    ctx: typer.Context,
    strategy: Annotated[
        str | None,
        typer.Option("--strategy", "-s", help="Strategy context"),
    ] = None,
    delete: Annotated[
        bool,
        typer.Option("--delete", "-d", help="Delete the test session"),
    ] = False,
    inspect: Annotated[
        bool,
        typer.Option("--inspect", "-i", help="Launch MCP Inspector in the browser"),
    ] = False,
) -> None:
    """Create a test session for MCP Inspector or other external MCP clients."""
    cfg: CtlConfig = ctx.obj
    if delete:
        _api_request(cfg, "DELETE", "/api/ctl/test-session")
        console.print("[bold green]Test session deleted[/bold green]")
        return

    body: dict[str, object] = {}
    if strategy:
        body["strategy"] = strategy

    resp = _api_request(cfg, "POST", "/api/ctl/test-session", json_body=body)
    data = resp.json()

    console.print("[bold]MCP URL:[/bold] ", _literal(data["mcp_url"]))
    console.print("[bold]Token:[/bold]   ", _literal(data["token"]))
    console.print("[bold]Strategy:[/bold]", _literal(data["strategy"]))

    if inspect:
        _launch_inspector(data["mcp_url"], data["token"])
    else:
        console.print()
        console.print("[dim]Use with MCP Inspector: npx @modelcontextprotocol/inspector[/dim]")
        console.print("[dim]Or re-run with --inspect to launch it automatically.[/dim]")


def _launch_inspector(mcp_url: str, token: str) -> None:
    """Launch MCP Inspector pre-connected to the MCP server."""
    if not shutil.which("npx"):
        console.print("[red]Error:[/red] npx not found — install Node.js to use MCP Inspector")
        raise typer.Exit(1)

    console.print()
    console.print("[bold]Starting MCP Inspector...[/bold]")

    process = subprocess.Popen(
        [
            "npx",
            "@modelcontextprotocol/inspector",
            "--transport",
            "http",
            "--server-url",
            mcp_url,
            "--header",
            f"Authorization: Bearer {token}",
        ],
    )

    console.print("[dim]Press Ctrl+C to stop[/dim]")
    try:
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
