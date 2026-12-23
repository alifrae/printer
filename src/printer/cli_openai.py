"""`printer openai-auth`: Sign in with ChatGPT for this machine or another, import, sign
out, and check the endpoint.

A machine without a browser (a VPS) gets its sign-in down a pipe: it prints its host ID,
this machine signs in for that ID and writes the record to stdout, and the record goes
straight into ``printer openai-auth import`` there. It never touches an environment
variable or a file on this machine.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.markup import escape

from printer.config import OPENAI_API_BASE_URL, Settings
from printer.harnesses.custom.openai_record import (
    HostIdentity,
    SignInRecord,
    default_auth_files,
    load_host,
    save_host_client_id,
)
from printer.harnesses.custom.openai_signin import (
    CONFIRMATION,
    CONSENT_PROMPT,
    SignInError,
    import_record,
    save_signed_in,
    sign_in,
    sign_out,
    stash_client_id,
    stash_host,
)
from printer.support.types import AgentHarnessType, AgentRole

if TYPE_CHECKING:
    from printer.harnesses.custom.openai_auth import OpenAIAuth
    from printer.harnesses.custom.openai_provider import ProbeProvider

openai_auth_app = typer.Typer(
    name="openai-auth",
    help="Sign in with ChatGPT for the custom_openai harness, or check its endpoint",
    no_args_is_help=True,
)

# Everything a person reads goes to stderr, so stdout can carry a record down a pipe.
err = Console(stderr=True)


def _consent() -> float:
    """Ask before the browser opens; the time of a yes, or exit."""
    err.print(CONSENT_PROMPT)
    if not typer.confirm("Allow background use?", default=False, err=True):
        err.print("[yellow]Not signed in: background use wasn't allowed.[/yellow]")
        raise typer.Exit(1)
    return time.time()


def _run_sign_in(
    host_of: Callable[[], HostIdentity], save_client_id: Callable[[str], None]
) -> SignInRecord:
    # Consent first: this host's identity is created on first use.
    consented_at = _consent()
    host = host_of()
    err.print(
        f'Sign in with ChatGPT and approve the app "Printer" for host {host.ext_agent_host_id}.'
    )
    try:
        return asyncio.run(
            sign_in(
                host,
                consented_at=consented_at,
                save_client_id=save_client_id,
                on_url=lambda url: err.print(f"[dim]If the browser doesn't open:[/dim] {url}"),
            )
        )
    except SignInError as e:
        err.print(f"[red]Sign-in failed:[/red] {e}")
        raise typer.Exit(1) from None


def sign_in_here() -> SignInRecord:
    """Sign this machine in and save its record."""
    files = default_auth_files()
    record = _run_sign_in(lambda: load_host(files), lambda cid: save_host_client_id(files, cid))
    save_signed_in(files, record)
    err.print(f"[green]✓[/green] {CONFIRMATION}")
    return record


@openai_auth_app.command("host-id")
def host_id() -> None:
    """Print this machine's host ID and saved client_id (both non-secret) as JSON."""
    host = load_host(default_auth_files())
    typer.echo(
        json.dumps({"ext_agent_host_id": host.ext_agent_host_id, "client_id": host.client_id})
    )


@openai_auth_app.command("sign-in-for")
def sign_in_for(
    host: Annotated[str, typer.Option("--host-id", help="The other machine's host ID")],
    client_id: Annotated[
        str | None,
        typer.Option("--client-id", help="Its registration's client_id, when it has one"),
    ] = None,
) -> None:
    """Sign in for another machine and write its record to stdout, for its import."""
    files = default_auth_files()
    target = HostIdentity(host, client_id) if client_id is not None else stash_host(files, host)
    record = _run_sign_in(lambda: target, lambda cid: stash_client_id(files, host, cid))
    sys.stdout.write(json.dumps(record.to_json()) + "\n")
    sys.stdout.flush()
    err.print(f"[green]✓[/green] Signed in for {host}. {CONFIRMATION}")


@openai_auth_app.command("import")
def import_cmd() -> None:
    """Save a sign-in record read from stdin: one signed in for this machine elsewhere."""
    try:
        import_record(default_auth_files(), sys.stdin.buffer.read())
    except (SignInError, TimeoutError) as e:
        err.print(f"[red]Import refused:[/red] {e}")
        raise typer.Exit(1) from None
    err.print(
        "[green]✓[/green] Imported the ChatGPT sign-in. A running server switches to it, "
        "and proves it with one refresh, the next time it signs a request or shows its status."
    )


@openai_auth_app.command("sign-out")
def sign_out_cmd() -> None:
    """Revoke this machine's ChatGPT sign-in and drop its record; the registration stays."""
    if not _sign_out():
        raise typer.Exit(1)


def _sign_out() -> bool:
    """Sign this machine out, saying how it went; False when the revocation failed."""
    try:
        revoked = asyncio.run(sign_out(default_auth_files()))
    except SignInError as e:
        err.print(f"[red]Sign-out failed:[/red] {e}")
        return False
    err.print("[green]✓[/green] Signed out" if revoked else "[dim]Not signed in[/dim]")
    return True


@openai_auth_app.command("check")
def check_cmd() -> None:
    """Send the custom_openai endpoint each model and effort its runs use, and report how
    it answered; exit 1 unless every one works."""
    from printer.cli_setup import load_settings_or_exit

    settings = load_settings_or_exit("Fix it in .env, then run the check again.")
    if not asyncio.run(check(settings)):
        raise typer.Exit(1)


# ── `printer setup` ─────────────────────────────────────────────────────────


def openai_status(settings: Settings) -> str:
    """One line on how custom_openai runs sign in, for setup's menu and summary."""
    from printer.harnesses.custom.openai_auth import load_openai_auth

    status = load_openai_auth(settings).status()
    return f"{status.label}: {status.detail}"


def _drop_base_url(env_file: str) -> None:
    """Remove CUSTOM_OPENAI__BASE_URL from *env_file* when it's set there."""
    from dotenv import dotenv_values, unset_key

    if "CUSTOM_OPENAI__BASE_URL" in dotenv_values(env_file):
        unset_key(env_file, "CUSTOM_OPENAI__BASE_URL")


def setup_menu(env_file: str) -> None:
    """Choose how the custom_openai harness signs in: this machine's ChatGPT plan, a
    record for another machine, or an endpoint and its key; check it; or sign out."""
    from printer.cli_setup import set_env_key
    from printer.harnesses.custom.openai_auth import load_openai_auth

    first = True
    while True:
        status = load_openai_auth(Settings()).status()
        err.print()
        err.print(f"[bold]custom_openai[/bold]: {status.label}: {status.detail}")
        # Nothing signed in yet: Enter starts the ChatGPT sign-in, once.
        signed_in = status.configured and status.state != "refused"
        default = "1" if first and not signed_in else "6"
        first = False
        choice = typer.prompt(
            "[1] Continue with ChatGPT (this machine)  [2] Continue with ChatGPT for another "
            "machine  [3] Use an API key or another endpoint  [4] Check  [5] Sign out  [6] Done",
            default=default,
            err=True,
        ).strip()
        match choice:
            case "1":
                with contextlib.suppress(typer.Exit):
                    sign_in_here()
                    set_env_key(env_file, "CUSTOM_OPENAI__AUTH_MODE", "chatgpt")
                    # A ChatGPT sign-in works against its own endpoint alone.
                    _drop_base_url(env_file)
                    err.print(
                        "[dim]For Printer in a container, sign in with [2], the container "
                        "being the other machine (docs/operations.md, Signing in with ChatGPT "
                        "on a server): a sign-in from [1] stays on this machine.[/dim]"
                    )
            case "2":
                err.print(
                    "On the other machine, run [bold]printer openai-auth host-id[/bold]. Then, "
                    "here:\n  uv run printer openai-auth sign-in-for --host-id <its id> "
                    "[--client-id <its client_id>] | ssh <machine> printer openai-auth import\n"
                    "The record goes down the pipe and is never saved on this machine. For a "
                    "container, docs/operations.md (Signing in with ChatGPT on a server) has the "
                    "command."
                )
            case "3":
                base_url = (
                    typer.prompt("Responses API base URL", default=OPENAI_API_BASE_URL, err=True)
                    .strip()
                    .rstrip("/")
                )
                openai = base_url == OPENAI_API_BASE_URL
                key = typer.prompt(
                    "OpenAI API key"
                    if openai
                    else "Its API key (any placeholder for a server that doesn't check keys)",
                    hide_input=True,
                    err=True,
                ).strip()
                set_env_key(env_file, "CUSTOM_OPENAI__AUTH_MODE", "api_key")
                set_env_key(env_file, "CUSTOM_OPENAI__API_KEY", key)
                if openai:
                    _drop_base_url(env_file)
                    err.print("[green]✓[/green] custom_openai runs now bill this key")
                else:
                    set_env_key(env_file, "CUSTOM_OPENAI__BASE_URL", base_url)
                    err.print(
                        f"[green]✓[/green] custom_openai runs now go to {base_url}. Its models "
                        'need settings of their own (docs/operations.md, "Other '
                        'OpenAI-compatible endpoints"); then Check.'
                    )
            case "4":
                asyncio.run(check(Settings()))
            case "5":
                _sign_out()
            case _:
                return


async def check(settings: Settings) -> bool:
    """Send each model and effort pair custom_openai runs use (``_pairs``) a run's
    requests on the configured endpoint, a tool call and then the final report, and
    print how it answered; whether every pair works."""
    from printer.harnesses.custom.openai_auth import load_openai_auth
    from printer.harnesses.custom.openai_provider import OpenAIResponsesProvider
    from printer.harnesses.custom.provider import ProviderError
    from printer.support.model_config import DEFAULTS

    auth = load_openai_auth(settings)
    err.print(f"Checking custom_openai at {escape(auth.base_url)} ({auth.status().label})")
    # The model list is the endpoint's, whichever model a provider is built for.
    lister = OpenAIResponsesProvider(auth=auth)
    try:
        pairs = await _pairs(settings, auth)
        catalog: dict[str, list[str] | None] | None = None
        try:
            catalog = await lister.catalog()
        except ProviderError as e:
            err.print(
                f"  [yellow]![/yellow] {escape(str(e))}: no model list to check the names "
                "against. Runs don't read it, so the check goes on."
            )
        if catalog is not None and auth.base_url != OPENAI_API_BASE_URL:
            stale = sorted(
                role.config_key
                for (name, _), roles in pairs.items()
                for role in roles
                if name == DEFAULTS[role][AgentHarnessType.CUSTOM_OPENAI][0] and name not in catalog
            )
            if stale:
                err.print(
                    f"  [yellow]![/yellow] Still on OpenAI's default models, which "
                    f"{escape(auth.base_url)} doesn't list: {', '.join(stale)}. Set "
                    "CUSTOM_OPENAI__MODEL and CUSTOM_OPENAI__EFFORT for every custom_openai "
                    "role, or MODELS__<ROLE>__MODEL and __EFFORT for one. A strategy's model "
                    "or roles block overrides both."
                )
        failed = 0
        for (model, effort), roles in sorted(pairs.items()):
            works, lines = await _probe_pair(settings, auth, catalog, model, effort)
            failed += not works
            mark = "[green]✓[/green]" if works else "[red]✕[/red]"
            keys = ", ".join(sorted(role.config_key for role in roles))
            pair = escape(f"{model} at {effort} ({keys})")
            err.print(f"{mark} {pair}", *map(escape, lines), sep="\n    ")
    except Exception as e:  # a check reports every failure the same way
        err.print(f"[red]✕[/red] Check failed: {escape(str(e))}")
        return False
    finally:
        await lister.aclose()
        await auth.aclose()
    if failed:
        err.print(f"[red]✕[/red] {failed} of {len(pairs)} model and effort pairs failed")
    else:
        err.print(f"[green]✓[/green] Every model and effort pair works ({len(pairs)} checked)")
    return not failed


async def _pairs(settings: Settings, auth: OpenAIAuth) -> dict[tuple[str, str], list[AgentRole]]:
    """Each model and effort pair custom_openai runs use, with the roles on it: each role
    as a custom_openai strategy's session runs it, and the ops monitor on the harness the
    server picks for it."""
    from printer.agents.background.ops_monitor import ops_harness
    from printer.core.readiness import model_sign_ins
    from printer.harnesses.base import load_harness_credentials
    from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin
    from printer.support.model_config import (
        DEFAULTS,
        resolve_model,
        resolve_role,
        resolve_session_role,
    )

    custom = AgentHarnessType.CUSTOM_OPENAI
    model, effort = resolve_model(AgentRole.AGENT, custom, defaults=settings.models)
    runs = {
        role: resolve_session_role(role, custom, defaults=settings.models)
        for role in DEFAULTS.keys() - {AgentRole.AGENT, AgentRole.OPS_MONITOR}
    }
    signed_in = await model_sign_ins(
        settings, load_harness_credentials(settings), auth, ClaudeCodeLogin(), fresh=True
    )
    if (ops := ops_harness(settings, signed_in)) is not None:
        runs[AgentRole.OPS_MONITOR] = resolve_role(
            AgentRole.OPS_MONITOR, ops, defaults=settings.models
        )
    pairs: dict[tuple[str, str], list[AgentRole]] = {(model, effort): [AgentRole.AGENT]}
    for role, (harness, name, wanted) in runs.items():
        if harness is custom:
            pairs.setdefault((name, wanted), []).append(role)
    return pairs


async def _probe_pair(
    settings: Settings,
    auth: OpenAIAuth,
    catalog: dict[str, list[str] | None] | None,
    model: str,
    effort: str,
) -> tuple[bool, list[str]]:
    """Whether a run's requests for *model* at *effort* work, and what came back."""
    from printer.harnesses.custom.openai_provider import ProbeProvider, catalog_gap, wire_effort
    from printer.harnesses.custom.provider import AuthError, ProviderError
    from printer.harnesses.custom.types import ThinkingBlock, Usage

    try:
        provider = ProbeProvider(
            model, effort, auth=auth, native_web_search=settings.native_web_search
        )
    except ValueError as e:  # what a start refuses: an effort it can't send, no window
        return False, [str(e)]
    sent = wire_effort(effort, auth.base_url)
    problem = None if catalog is None else catalog_gap(catalog, model, sent)
    lines = [] if catalog is None else [f"model list: {problem or 'listed'}"]
    try:
        turns = await provider.round_trip()
    except (ProviderError, AuthError) as e:
        problem = _refusal(auth, provider, e)
        lines.append(problem)
    else:
        lines.append("round trip: called the tool, then submitted the report")
        # Absent reasoning says nothing: a turn this easy may not make the model think.
        if sent is None:
            lines.append("reasoning: not asked for (effort none)")
        elif any(isinstance(b, ThinkingBlock) for turn in turns for b in turn.content):
            lines.append("reasoning: came back")
        usages = [u for u in provider.usages if isinstance(u, dict)]
        cached = all("cached_tokens" in (u.get("input_tokens_details") or {}) for u in usages)
        usage = f"reported, {'with' if cached else 'without'} cached-token counts"
        if len(usages) < len(provider.usages):
            usage = "not reported, so runs show no tokens or cost and never compact"
        lines.append(f"usage: {usage}")
    finally:
        await provider.aclose()
    priced = provider.cost_estimate(Usage()) is not None
    lines += [
        f"context window: {provider.context_window:,} tokens",
        f"price: {'known' if priced else 'none known, so its runs show no cost'}",
    ]
    return problem is None, lines


_ENDPOINTS_DOC = 'docs/operations.md, "Other OpenAI-compatible endpoints"'


def _refusal(auth: OpenAIAuth, provider: ProbeProvider, e: Exception) -> str:
    """Why *provider*'s round trip failed: in plain words, with what to do, for the
    answers that have a plain cause."""
    url, error = f"{auth.base_url}/responses", provider.error
    if provider.unreadable:
        return f"{url} {provider.unreadable} ({_ENDPOINTS_DOC})."
    if provider.status == 404 and not error.message:
        return (
            f"{url} answered 404: the endpoint doesn't serve the Responses API, which "
            f"custom_openai needs. A gateway in front of it can ({_ENDPOINTS_DOC})."
        )
    if not error.param:
        return f"round trip: {e}"
    fix = (
        "Every custom_openai request sends it, and no setting leaves it out: a gateway in "
        f"front of the endpoint that drops it can ({_ENDPOINTS_DOC})."
    )
    if error.param == "model":
        fix = "Set a model it serves: CUSTOM_OPENAI__MODEL, or MODELS__<ROLE>__MODEL for one role."
    elif error.param == "reasoning.effort":
        fix = (
            "Set an effort it takes: CUSTOM_OPENAI__EFFORT, or MODELS__<ROLE>__EFFORT for one role."
        )
    elif error.param == "include" or error.param.startswith("reasoning"):
        fix = "Effort none leaves the reasoning fields out, and the model's reasoning with them."
    elif error.param == "tools" and auth.web_search:
        fix = "If it's the hosted web search, CUSTOM_OPENAI__WEB_SEARCH=false leaves it out."
    return f"the endpoint refused {error.param}: {error.message} {fix}"
