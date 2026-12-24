"""The system prompt: the strategy's mandate, the limits and budgets it runs
under, and the active brokers' market rules."""

import platform
from dataclasses import dataclass
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from printer.agents.sleep.watcher_spec import WATCH_SCRIPT_CALL_LIMIT
from printer.config import RiskLimits
from printer.prompts.template import render
from printer.support.sandbox import TMP_GUIDANCE
from printer.support.types import MarketType
from printer.support.utils import dec_str, floor_dollars, pluralize

# Cycle-start hook stdout cap — cycle_hook truncates to it, system rules state it.
HOOK_OUTPUT_MAX_CHARS = 16_000


def _format_risk_limits(
    risk: RiskLimits,
    *,
    pct_sources: dict[str, Decimal] | None = None,
    restricted_symbols: list[str] | None = None,
    stocks_market: bool = False,
) -> str:
    """Format risk limits into a compact prompt section.

    ``stocks_market`` gates the shorting-policy line — the negative case is
    stated too, so a stock strategy without ``allow_short`` isn't left to
    misread a sell-to-open rejection as a platform limitation.
    """

    def _pct(field: str) -> str:
        if pct_sources and field in pct_sources:
            return f" ({dec_str(pct_sources[field])}% of equity)"
        return ""

    lines = [
        f"- Blocked symbols: {', '.join(risk.blocked_symbols) if risk.blocked_symbols else 'none'}",
        f"- Allowed symbols: {', '.join(risk.allowed_symbols) if risk.allowed_symbols else 'any'}",
    ]
    if restricted_symbols:
        lines.insert(
            0,
            f"- Restricted symbols (never tradable — no buys, no sells, "
            f"including their options): {', '.join(restricted_symbols)}",
        )
    if risk.allowed_series:
        lines.append(f"- Allowed prediction series: {', '.join(risk.allowed_series)}")
    if risk.blocked_series:
        lines.append(f"- Blocked prediction series: {', '.join(risk.blocked_series)}")
    if risk.max_order_value is not None:
        lines.append(
            f"- Max order value: {floor_dollars(risk.max_order_value)}{_pct('max_order_value')}"
        )
    if risk.max_position_value is not None:
        lines.append(
            f"- Max position value: {floor_dollars(risk.max_position_value)}"
            f"{_pct('max_position_value')}"
        )
    if risk.max_exposure is not None:
        lines.append(
            f"- Max total exposure: {floor_dollars(risk.max_exposure)}{_pct('max_exposure')}"
        )
    if risk.max_event_exposure is not None:
        lines.append(
            "- Max exposure per event (all its markets combined): "
            f"{floor_dollars(risk.max_event_exposure)}{_pct('max_event_exposure')}"
        )
    if risk.max_positions is not None:
        lines.append(f"- Max positions: {risk.max_positions}")
    if risk.max_loss is not None:
        lines.append(f"- Max session loss: {floor_dollars(risk.max_loss)}{_pct('max_loss')}")
    min_dte, max_dte = risk.min_dte_days, risk.max_dte_days
    if min_dte is not None and max_dte is not None:
        lines.append(f"- Option DTE range: {min_dte} to {pluralize(max_dte, 'day')}")
    elif max_dte is not None:
        lines.append(f"- Option DTE: at most {pluralize(max_dte, 'day')}")
    elif min_dte is not None:
        lines.append(f"- Option DTE: at least {pluralize(min_dte, 'day')}")
    if risk.allow_short:
        lines.append(
            "- Short selling enabled (stocks): a sell with no shares held opens a short "
            "(whole shares only). To flip long to short or short to long, close first, then "
            "open the other side in a second order"
        )
    elif stocks_market:
        lines.append(
            "- Short selling: not enabled for this strategy — sells are limited to shares you hold"
        )
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _MarketPromptConfig:
    role: str
    live_state: str
    tool_summary: str  # market-specific tool surface, broker-agnostic
    rules_header: str


# Market-level prompt shape.  Broker-specific fee/quirk content (the ``rules``
# body) is sourced dynamically from ``broker.agent_notes(market)`` at build
# time so swapping brokers automatically updates what the agent reads.
_MARKET_PROMPTS: dict[MarketType, _MarketPromptConfig] = {
    MarketType.CRYPTO: _MarketPromptConfig(
        role="crypto trading agent",
        live_state="positions, orders, account",
        tool_summary=(
            "crypto trading tools (orders, positions, quotes,"
            " bars, snapshots, technicals, news, notes)"
        ),
        rules_header="Crypto Trading Rules",
    ),
    MarketType.PREDICTION: _MarketPromptConfig(
        role="prediction market trading agent",
        live_state="positions, orders, account",
        tool_summary=(
            "prediction market tools (events, markets, orderbooks, orders, positions, notes)"
        ),
        rules_header="Prediction Market Rules",
    ),
    MarketType.STOCKS: _MarketPromptConfig(
        role="trading agent",
        live_state="positions, orders, account, market clock",
        tool_summary=(
            "stock trading tools (orders, positions, quotes, bars, snapshots, news, movers, notes)"
        ),
        rules_header="Rules",
    ),
    MarketType.OPTIONS: _MarketPromptConfig(
        role="options trading agent",
        live_state="positions, orders, account, market clock",
        tool_summary=(
            "options trading tools (chain, snapshot, bars, position, place/replace/close orders, "
            "notes)"
        ),
        rules_header="Options Trading Rules",
    ),
}


def _market_rules(market: MarketType) -> str:
    """Pull the active broker's per-market annex text via the registry.

    No broker instance is built — ``agent_notes`` is a pure staticmethod
    lookup on the adapter class, wired into ``BrokerSpec.agent_notes``.
    """
    from printer.brokers import broker_for_market

    spec = broker_for_market(market)
    return spec.agent_notes(market) or ""


def market_mechanics_text(markets: frozenset[MarketType]) -> str:
    """The broker mechanics annex(es) for *markets*, as one text block.

    The same ground truth the trading agent gets in its system rules — used by
    the light dreamer to check memory claims against platform mechanics.
    """
    return _composite_market_config(markets).rules


@dataclass(frozen=True, slots=True)
class _ResolvedMarketConfig:
    role: str
    live_state: str
    tool_summary: str
    rules_header: str
    rules: str


def _composite_market_config(
    markets: frozenset[MarketType],
) -> _ResolvedMarketConfig:
    """Build a composite resolved prompt config from one or more market types."""
    cfgs = sorted(markets)
    configs_and_rules = [(_MARKET_PROMPTS[m], _market_rules(m)) for m in cfgs]

    if len(configs_and_rules) == 1:
        cfg, rules = configs_and_rules[0]
        return _ResolvedMarketConfig(
            role=cfg.role,
            live_state=cfg.live_state,
            tool_summary=cfg.tool_summary,
            rules_header=cfg.rules_header,
            rules=rules,
        )

    # Deduplicate live state items preserving order
    live_items: dict[str, None] = {}
    for cfg, _ in configs_and_rules:
        for item in cfg.live_state.split(", "):
            live_items[item] = None

    return _ResolvedMarketConfig(
        role="multi-market trading agent",
        live_state=", ".join(live_items),
        tool_summary=" and ".join(cfg.tool_summary for cfg, _ in configs_and_rules),
        rules_header="Market Rules",
        rules="\n\n".join(f"### {cfg.rules_header}\n{rules}" for cfg, rules in configs_and_rules),
    )


class SystemRulesParams(BaseModel):
    """Every input the system rules render from.

    ``working_minutes`` and ``call_budget`` are stated only when they apply
    (0/None omits them), so a run with no ceiling is never told it has one.
    ``running_memory`` (the light dream is off), ``web_search`` (the run's
    harness gets none) and ``save_notes`` (an observe-only strategy) are False
    when the run lacks them, so the agent isn't told of what it doesn't have.
    """

    model_config = ConfigDict(frozen=True)

    strategy_text: str
    risk_limits: RiskLimits
    notes_budget: int
    markets: frozenset[MarketType] = frozenset({MarketType.STOCKS})
    pct_sources: dict[str, Decimal] | None = None
    restricted_symbols: list[str] | None = None
    unrestricted: bool = False
    confined: bool = False
    workspace_path: str = ""
    python_version: str = Field(default_factory=platform.python_version)
    working_minutes: int = 0
    call_budget: int | None = None
    running_memory: bool = True
    web_search: bool = True
    save_notes: bool = True


def build_system_rules(params: SystemRulesParams) -> str:
    """Build the cycle's system rules: strategy, risk limits and per-market rules.

    Goes into the system prompt for stronger instruction following. Percentage
    risk limits resolve against the current account, so the text can change
    between cycles.

    Per-market ``rules`` content is sourced from the broker registry via
    ``BrokerSpec.agent_notes`` — swapping a broker auto-updates the text.
    """
    cfg = _composite_market_config(params.markets)
    return render(
        "system_rules.jinja",
        role=cfg.role,
        strategy_text=params.strategy_text.rstrip(),
        risk_limits=_format_risk_limits(
            params.risk_limits,
            pct_sources=params.pct_sources,
            restricted_symbols=params.restricted_symbols,
            stocks_market=MarketType.STOCKS in params.markets,
        ),
        live_state=cfg.live_state,
        tool_summary=cfg.tool_summary,
        unrestricted=params.unrestricted,
        confined=params.confined,
        tmp_guidance=TMP_GUIDANCE,
        workspace_path=params.workspace_path,
        python_version=params.python_version,
        rules_header=cfg.rules_header,
        rules=cfg.rules,
        working_minutes=params.working_minutes,
        call_budget=params.call_budget,
        notes_budget=params.notes_budget,
        running_memory=params.running_memory,
        hook_output_chars=HOOK_OUTPUT_MAX_CHARS,
        watch_script_calls=WATCH_SCRIPT_CALL_LIMIT,
        web_search=params.web_search,
        save_notes=params.save_notes,
    )
