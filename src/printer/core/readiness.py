"""Whether this instance can run a strategy: broker credentials, a capital allocation
to trade live, and a sign-in for each model harness it runs on."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from printer.brokers import broker_for_market, unconfigured_broker
from printer.brokers.names import BrokerName
from printer.config import LIVE_ALLOCATION_WARNING, Settings, lacks_live_allocation
from printer.core.strategy import Strategy
from printer.harnesses.custom.openai_auth import OpenAIAuth
from printer.harnesses.custom.openai_provider import resolve_context_window, wire_effort
from printer.support.credentials import HarnessCredentials
from printer.support.model_config import (
    resolve_session_role,
    resolved_agent_effort,
    resolved_agent_model,
)
from printer.support.paths import codex_auth_path
from printer.support.types import AgentHarnessType, AgentRole

if TYPE_CHECKING:
    from printer.harnesses.claude_agent_sdk import ClaudeCodeLogin

#: The harnesses that sign in to a model provider, by the name the operator knows the
#: sign-in by, in the README's order. noop and scripted run no model.
SIGN_IN_LABELS: Mapping[AgentHarnessType, str] = {
    AgentHarnessType.CUSTOM_OPENAI: "OpenAI",
    AgentHarnessType.CLAUDE_AGENT_SDK: "Claude",
    AgentHarnessType.CODEX: "Codex CLI",
}
SIGN_IN_COMMAND = "uv run printer setup"


@dataclass(frozen=True, slots=True)
class SignIn:
    """How a model harness signs in: *detail* as the operator reads it; whether it is
    *confirmed* (a credential this process holds, or a login its CLI vouches for) rather
    than only possible; and whether it is the machine's own Claude Code login
    (*machine_login*), which a run from source falls back on, not one given to Printer."""

    detail: str
    confirmed: bool
    machine_login: bool = False


# The roles a session runs beside its agent, by whether the instance runs them at all.
_SESSION_ROLES: tuple[AgentRole, ...] = (
    AgentRole.WATCHER,
    AgentRole.ADVISOR,
    AgentRole.OPTIMIZER,
    AgentRole.SUMMARIZE,
    AgentRole.WEB_PROBE,
)
_DREAM_ROLES = (AgentRole.DREAMER, AgentRole.DREAMER_SCREEN)


def sign_ins(
    settings: Settings,
    credentials: HarnessCredentials,
    openai_auth: OpenAIAuth,
    *,
    claude_code_login: bool | None,
) -> dict[AgentHarnessType, SignIn]:
    """Each model harness that signs in, or may, with how. A harness missing from the
    result surely can't, and only then is a start refused: one that may sign in a way
    this process can't confirm is never refused. *claude_code_login* is what Claude
    Code's CLI says of its own login (``ClaudeCodeLogin``), None when it gave no answer."""
    found: dict[AgentHarnessType, SignIn] = {}
    if settings.has_anthropic_api_key:
        found[AgentHarnessType.CLAUDE_AGENT_SDK] = SignIn("API key (billed)", confirmed=True)
    elif AgentHarnessType.CLAUDE_AGENT_SDK in credentials:
        found[AgentHarnessType.CLAUDE_AGENT_SDK] = SignIn("subscription sign-in", confirmed=True)
    elif not settings.agent_sandbox and claude_code_login is not False:
        # An unconfined run keeps the operator's HOME, where Claude Code may be logged in.
        found[AgentHarnessType.CLAUDE_AGENT_SDK] = (
            SignIn("signed in through Claude Code's own login", confirmed=True, machine_login=True)
            if claude_code_login
            else SignIn(
                "may be signed in through Claude Code's own login",
                confirmed=False,
                machine_login=True,
            )
        )
    openai = openai_auth.status()
    if openai.configured and openai.state != "refused":
        found[AgentHarnessType.CUSTOM_OPENAI] = SignIn(openai.label, confirmed=True)
    if codex_auth_path().is_file():
        found[AgentHarnessType.CODEX] = SignIn("signed in", confirmed=True)
    return found


def start_refusal(settings: Settings, strategy: Strategy) -> str | None:
    """Why this instance can't run *strategy* (resolved for the trading mode): a market
    whose broker has no credentials, no capital allocation in live mode, or a
    custom_openai run its harness can't start. None when it can."""
    if missing := unconfigured_broker(settings, strategy.market_types):
        spec, market = missing
        keys = " and ".join(spec.env_keys)
        return (
            f"Needs {spec.name.value.title()} credentials for {market.value}: set {keys} in .env."
        )
    if lacks_live_allocation(settings, strategy):
        return LIVE_ALLOCATION_WARNING
    fallback = strategy.on_fallback()
    return _custom_openai_refusal(settings, strategy) or (
        _custom_openai_refusal(settings, fallback) if fallback else None
    )


def _custom_openai_refusal(settings: Settings, strategy: Strategy) -> str | None:
    """Why *strategy*'s agent, or a role its sessions run, can't run on custom_openai: an
    effort the harness can't send, or a model with no known context window. None when
    each can."""
    cfg, models = settings.custom_openai, settings.models
    agent = (
        strategy.harness,
        resolved_agent_model(strategy.model, strategy.harness, models),
        resolved_agent_effort(strategy.effort, strategy.harness, models),
    )
    roles = (
        resolve_session_role(role, strategy.harness, defaults=models, strategy_roles=strategy.roles)
        for role in (*_SESSION_ROLES, *_DREAM_ROLES, AgentRole.LIGHT_DREAMER)
    )
    for harness, model, effort in (agent, *roles):
        if harness is AgentHarnessType.CUSTOM_OPENAI:
            try:
                wire_effort(effort, cfg.base_url)
                resolve_context_window(model, cfg.base_url, cfg.context_window)
            except ValueError as e:
                return str(e)
    return None


def keys_refusal(strategy: Strategy, refused: Mapping[BrokerName, str]) -> str | None:
    """Why a fresh start of *strategy* would fail on its broker's keys: a broker it
    trades on refused them at startup. *refused* holds each such broker's answer, as the
    startup check printed it. None when none did."""
    for market in strategy.market_types:
        if (answer := refused.get(broker_for_market(market).name)) is not None:
            return refused_keys_fix(answer)
    return None


def refused_keys_fix(answer: str) -> str:
    """A broker's refusal of its keys (*answer*, from the startup check) and the fix, as
    one line."""
    return f"{' '.join(answer.splitlines())} Fix them in .env, then restart Printer."


def sign_in_step(settings: Settings, harness: AgentHarnessType) -> str:
    """How to sign *harness* in, as a clause: an API key before a subscription, as the
    README lists them."""
    match harness:
        case AgentHarnessType.CLAUDE_AGENT_SDK:
            # Its token or API key is read from .env at boot.
            return (
                f"set ANTHROPIC_API_KEY in .env, or run {SIGN_IN_COMMAND} for a Claude "
                "subscription, then restart Printer."
            )
        case AgentHarnessType.CODEX:
            # Each run copies auth.json; in the container it comes from .env at boot.
            restart = ", then restart Printer" if settings.agent_sandbox else ""
            return f"run {SIGN_IN_COMMAND}{restart}."
        case AgentHarnessType.CUSTOM_OPENAI:
            # The sign-in record is re-read when it changes. Setup's ChatGPT sign-in
            # stays on the machine it runs on, never reaching a container.
            if settings.agent_sandbox:
                return "follow docs/operations.md, Sign-ins in the container."
            return (
                f"run {SIGN_IN_COMMAND} (on a server, see docs/operations.md, Signing in "
                "with ChatGPT on a server)."
            )
        case _:
            raise ValueError(f"No sign-in step for {harness}")


def sign_in_refusal(
    settings: Settings, strategy: Strategy, signed_in: Collection[AgentHarnessType]
) -> str | None:
    """Why a fresh start of *strategy* would fail its first cycle: its agent's harness
    has no sign-in among *signed_in*. None when it has one (or may), or runs no model."""
    harness = strategy.harness
    if harness not in SIGN_IN_LABELS or harness in signed_in:
        return None
    step = sign_in_step(settings, harness)
    return f"Needs a sign-in for {SIGN_IN_LABELS[harness]} ({harness}): {step}"


def unsigned_roles(
    settings: Settings, strategy: Strategy, signed_in: Collection[AgentHarnessType]
) -> dict[AgentHarnessType, list[str]]:
    """The roles *strategy*'s sessions run (those this instance has switched on), and its
    fallback, whose harness has no sign-in among *signed_in*, by that harness, as their
    config names."""
    roles = list(_SESSION_ROLES)
    if settings.dreamer_enabled:
        roles += _DREAM_ROLES
    if settings.light_dream_enabled:
        roles.append(AgentRole.LIGHT_DREAMER)
    unsigned: dict[AgentHarnessType, list[str]] = {}
    for role in roles:
        harness, _, _ = resolve_session_role(
            role, strategy.harness, defaults=settings.models, strategy_roles=strategy.roles
        )
        if harness in SIGN_IN_LABELS and harness not in signed_in:
            unsigned.setdefault(harness, []).append(role.config_key)
    if strategy.fallback and strategy.fallback.harness not in signed_in:
        unsigned.setdefault(strategy.fallback.harness, []).append("fallback")
    return unsigned


async def model_sign_ins(
    settings: Settings,
    credentials: HarnessCredentials,
    openai_auth: OpenAIAuth,
    claude_code: ClaudeCodeLogin,
    *,
    fresh: bool,
) -> dict[AgentHarnessType, SignIn]:
    """``sign_ins``, asking Claude Code's CLI about its own login only when that login is
    what Claude falls back on (unconfined, with no token or key): afresh when *fresh*,
    as a refusal needs, else as cached."""
    found = sign_ins(settings, credentials, openai_auth, claude_code_login=None)
    claude = found.get(AgentHarnessType.CLAUDE_AGENT_SDK)
    if claude is None or claude.confirmed:
        return found
    answer = await claude_code.signed_in(fresh=fresh)
    return sign_ins(settings, credentials, openai_auth, claude_code_login=answer)


# Claude first.
_SYSTEM_HARNESS_ORDER = (
    AgentHarnessType.CLAUDE_AGENT_SDK,
    AgentHarnessType.CUSTOM_OPENAI,
    AgentHarnessType.CODEX,
)


def system_harness(found: Mapping[AgentHarnessType, SignIn]) -> AgentHarnessType | None:
    """The harness a run no strategy decides takes (the ops monitor, a tool test), from
    *found* (``sign_ins``): the first sign-in given to Printer, in the order Claude,
    custom_openai, codex; else the machine's own Claude Code login, once its CLI vouches
    for it; None with neither."""
    certain = [h for h in _SYSTEM_HARNESS_ORDER if h in found and found[h].confirmed]
    given = [h for h in certain if not found[h].machine_login]
    return next(iter(given or certain), None)
