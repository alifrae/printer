"""Application configuration via pydantic-settings."""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping, MutableMapping
from decimal import Decimal
from enum import StrEnum
from functools import cache
from typing import TYPE_CHECKING, get_args
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticUseDefault
from pydantic_settings import BaseSettings, SettingsConfigDict

from printer.support import paths
from printer.support.backup import KEEP_LAST
from printer.support.model_config import RoleDefaults
from printer.support.telegram import telegram_params
from printer.support.types import AgentHarnessType, MarketType, TradingMode
from printer.support.utils import (
    is_options_symbol,
    symbol_list_key,
    symbol_list_keys,
    validate_regex_patterns,
)

if TYPE_CHECKING:
    from printer.core.strategy import Strategy


# The tag on MCP tools that read the live web or social feeds.
RESEARCH_TOOL_TAG = "research"

_RISK_PCT_PAIRS: list[tuple[str, str]] = [
    ("max_position_value", "max_position_value_pct"),
    ("max_order_value", "max_order_value_pct"),
    ("max_exposure", "max_exposure_pct"),
    ("max_loss", "max_loss_pct"),
    ("max_event_exposure", "max_event_exposure_pct"),
]


# Placeholders from .env.example — users who copy-paste the template and
# haven't filled in real credentials shouldn't register as "configured".
_PLACEHOLDER_SECRETS: frozenset[str] = frozenset(
    {
        "your_api_key_here",
        "your_secret_key_here",
        "your_kalshi_key_id_here",
        "your_kalshi_private_key_here",
        "your_fmp_api_key_here",
        "your_fred_api_key_here",
        "your_semantic_scholar_key_here",
    }
)


def _is_real_secret(value: SecretStr) -> bool:
    """True when *value* is non-empty and not a known .env.example placeholder."""
    raw = value.get_secret_value()
    return bool(raw) and raw not in _PLACEHOLDER_SECRETS


def _reject_occ_symbols(field_name: str, values: list[str]) -> None:
    """Raise when a symbol list contains OCC option symbols — lists match by underlying."""
    occs = [s for s in values if is_options_symbol(s.upper())]
    if occs:
        msg = (
            f"{field_name} contains OCC option symbol(s) {occs} — use the "
            "underlying ticker instead (e.g. 'SPY' covers all SPY options)"
        )
        raise ValueError(msg)


class RiskLimits(BaseModel):
    """Risk guardrails — symbol gating, position limits, and exposure caps."""

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    blocked_symbols: list[str] = []
    """Symbols it may not trade; a symbol covers its options."""
    allowed_symbols: list[str] = []
    """When set, the only symbols it may trade."""

    # Prediction-market series gating: one series spawns many short-lived markets, so
    # allow/block by series rather than by individual market ticker.
    blocked_series: list[str] = []
    """Prediction only: series tickers it may not trade."""
    allowed_series: list[str] = []
    """Prediction only: when set, the only series it may trade."""

    max_position_value: Decimal | None = None
    """Dollars in any one position. Option legs on one underlying are one position, at their
    max loss."""
    max_order_value: Decimal | None = None
    """Dollars in one order."""
    max_exposure: Decimal | None = None
    """Dollars invested in all. Option legs on one underlying and expiry count together at
    their max loss, the figure their spread order reserves while it works."""
    max_positions: int | None = None
    """Positions open at once. Each option leg counts as one."""
    max_loss: Decimal | None = None
    """Realized loss, in dollars, that halts new entries; exits still go through."""
    max_drawdown: Decimal | None = None
    """Peak-to-trough equity decline, as a ratio (`0.20` is 20%), that halts new
    entries; exits still go through."""
    max_event_exposure: Decimal | None = None
    """Prediction only: dollars across the markets of one event."""

    min_dte_days: int | None = None
    """Options only: fewest days to expiry an option order's contract may have."""
    max_dte_days: int | None = None
    """Options only: most days to expiry an option order's contract may have."""

    allow_short: bool = False
    """Stocks only: allow sell-to-open shorts, which need a margin account. A short counts
    toward the value limits and holds a position slot from when its sell to open is
    placed. The halts block new shorts too."""

    # Percentage-of-equity limits (resolved to absolute values at cycle start). Can
    # coexist with the absolute counterpart — the stricter value wins.
    max_position_value_pct: Decimal | None = None
    """`max_position_value` as a percentage of capital."""
    max_order_value_pct: Decimal | None = None
    """`max_order_value` as a percentage of capital."""
    max_exposure_pct: Decimal | None = None
    """`max_exposure` as a percentage of capital."""
    max_loss_pct: Decimal | None = None
    """`max_loss` as a percentage of capital."""
    max_event_exposure_pct: Decimal | None = None
    """`max_event_exposure` as a percentage of capital."""

    @model_validator(mode="after")
    def _validate(self) -> RiskLimits:
        _reject_occ_symbols("allowed_symbols", self.allowed_symbols)
        _reject_occ_symbols("blocked_symbols", self.blocked_symbols)
        overlap = symbol_list_keys(self.blocked_symbols) & symbol_list_keys(self.allowed_symbols)
        if overlap:
            msg = f"Symbols in both blocked and allowed lists: {sorted(overlap)}"
            raise ValueError(msg)
        series_overlap = {s.upper() for s in self.blocked_series} & {
            s.upper() for s in self.allowed_series
        }
        if series_overlap:
            msg = f"Series in both blocked and allowed lists: {sorted(series_overlap)}"
            raise ValueError(msg)
        data = self.model_dump()
        for abs_field, pct_field in _RISK_PCT_PAIRS:
            val = data[pct_field]
            if val is not None and (val <= 0 or val > 100):
                msg = f"{pct_field} must be in (0, 100], got {val}"
                raise ValueError(msg)
            abs_val = data[abs_field]
            if abs_val is not None and abs_val < 0:
                msg = f"{abs_field} must be >= 0, got {abs_val}"
                raise ValueError(msg)
        if self.max_positions is not None and self.max_positions < 0:
            msg = f"max_positions must be >= 0, got {self.max_positions}"
            raise ValueError(msg)
        if self.max_drawdown is not None and (self.max_drawdown <= 0 or self.max_drawdown > 1):
            msg = f"max_drawdown must be in (0, 1], got {self.max_drawdown}"
            raise ValueError(msg)
        if self.min_dte_days is not None and self.min_dte_days < 0:
            raise ValueError(f"min_dte_days must be >= 0, got {self.min_dte_days}")
        if self.max_dte_days is not None and self.max_dte_days < 0:
            raise ValueError(f"max_dte_days must be >= 0, got {self.max_dte_days}")
        if (
            self.min_dte_days is not None
            and self.max_dte_days is not None
            and self.min_dte_days > self.max_dte_days
        ):
            raise ValueError(
                f"min_dte_days ({self.min_dte_days}) > max_dte_days ({self.max_dte_days})"
            )
        return self

    def max_loss_breached(self, realized_pnl: Decimal) -> bool:
        """True when realized losses have reached the max_loss circuit breaker."""
        return (
            self.max_loss is not None
            and realized_pnl < Decimal(0)
            and abs(realized_pnl) >= self.max_loss
        )

    def max_drawdown_breached(self, current_drawdown: Decimal) -> bool:
        """True when drawdown has reached the max_drawdown circuit breaker."""
        return self.max_drawdown is not None and current_drawdown >= self.max_drawdown

    def merge(self, overrides: RiskLimits) -> RiskLimits:
        """Merge strategy overrides into these limits.

        Only explicitly-set fields from *overrides* replace values in self.
        Uses exclude_unset so a strategy can override a global limit to None
        (no limit) by explicitly setting the field.

        Validates the merged values so a cross-field-invalid combination — e.g. a
        global ``max_dte_days`` merged with a strategy ``min_dte_days`` that
        inverts the range — fails loudly here instead of silently rejecting every
        matching order at runtime.

        Returns the ``model_copy`` (not the validated dump) so ``model_fields_set``
        stays accurate: a later ``merge`` of this result with ``exclude_unset``
        must not treat every field as set and wipe limits it never restated.
        """
        merged = self.model_copy(update=overrides.model_dump(exclude_unset=True))
        RiskLimits.model_validate(merged.model_dump())  # raise on invalid combos
        return merged

    def has_percentage_limits(self) -> bool:
        """Return True if any percentage-based limit is set."""
        data = self.model_dump()
        return any(data[pct] is not None for _, pct in _RISK_PCT_PAIRS)

    def resolve_percentages(
        self, portfolio_value: Decimal
    ) -> tuple[RiskLimits, dict[str, Decimal]]:
        """Convert percentage limits to absolute values using *portfolio_value*.

        When both absolute and percentage are set for the same limit,
        the stricter (smaller) value wins.  Percentage fields are cleared
        in the returned copy.

        Returns ``(limits, sources)``, where *sources* maps each limit a percentage
        set (a tie counts) to that percentage. With no percentage limits set,
        *self* unchanged and an empty map.
        """
        data = self.model_dump()
        if not any(data[pct] is not None for _, pct in _RISK_PCT_PAIRS):
            return self, {}
        if portfolio_value <= 0:
            msg = (
                f"Cannot resolve percentage risk limits — "
                f"portfolio value is {portfolio_value} (must be positive)"
            )
            raise ValueError(msg)

        updates: dict[str, Decimal | None] = {}
        sources: dict[str, Decimal] = {}
        hundred = Decimal("100")
        for abs_field, pct_field in _RISK_PCT_PAIRS:
            pct_val: Decimal | None = data[pct_field]
            if pct_val is None:
                continue
            resolved = (pct_val / hundred) * portfolio_value
            abs_val: Decimal | None = data[abs_field]
            if abs_val is None or resolved <= abs_val:
                updates[abs_field] = resolved
                sources[abs_field] = pct_val
            updates[pct_field] = None
        return self.model_copy(update=updates), sources

    def with_capital_backstop(
        self, capital_allocation: Decimal | None, realized_pnl: Decimal
    ) -> RiskLimits:
        """Default max_exposure to the strategy's deployable capital budget.

        When no explicit exposure limit (absolute or percentage) is set and a
        capital allocation is configured, cap total invested capital at
        ``capital_allocation + realized_pnl`` — the same budget that gates buying
        power. An explicit max_exposure / max_exposure_pct opts out. Returns self
        unchanged when no allocation is configured or a limit is already set.
        """
        if (
            capital_allocation is None
            or self.max_exposure is not None
            or self.max_exposure_pct is not None
        ):
            return self
        budget = max(capital_allocation + realized_pnl, Decimal(0))
        return self.model_copy(update={"max_exposure": budget})


# RiskLimits fields that gate only one market type's orders — Strategy
# validation rejects them at load when that market isn't declared.
MARKET_SCOPED_LIMITS: dict[str, MarketType] = {
    "min_dte_days": MarketType.OPTIONS,
    "max_dte_days": MarketType.OPTIONS,
    "allowed_series": MarketType.PREDICTION,
    "blocked_series": MarketType.PREDICTION,
    "max_event_exposure": MarketType.PREDICTION,
    "max_event_exposure_pct": MarketType.PREDICTION,
    "allow_short": MarketType.STOCKS,
}
if _unknown_scoped := MARKET_SCOPED_LIMITS.keys() - RiskLimits.model_fields.keys():
    _msg = f"MARKET_SCOPED_LIMITS names unknown RiskLimits fields: {sorted(_unknown_scoped)}"
    raise ValueError(_msg)


def out_of_market_limits(limits: RiskLimits, markets: Collection[MarketType]) -> dict[str, object]:
    """``{field: default}`` for each market-scoped limit *limits* sets for a market
    outside *markets*, in ``MARKET_SCOPED_LIMITS`` order. A limit at its default
    counts as unset."""
    data = limits.model_dump()
    out: dict[str, object] = {}
    for field, market in MARKET_SCOPED_LIMITS.items():
        default = RiskLimits.model_fields[field].get_default(call_default_factory=True)
        if market not in markets and data[field] != default:
            out[field] = default
    return out


class PortfolioRiskLimits(BaseModel):
    """Account-wide risk limits — global only, never merged per-strategy.

    The drawdown/concentration limits are rare, extreme-case circuit breakers
    across every session sharing one broker account (sessions are otherwise
    isolated): off by default, they block new entries and always allow
    risk-reducing orders. ``restricted_symbols`` is different: a compliance hard
    block in both directions (sells too).
    """

    model_config = ConfigDict(extra="forbid")

    # Set with PORTFOLIO_RISK__RESTRICTED_SYMBOLS (JSON list form).
    restricted_symbols: list[str] = []

    # Peak-to-trough decline across all sessions combined (ratio, e.g. 0.20 = 20%).
    # Applies to every market type — it's a pure dollar figure.
    max_account_drawdown: Decimal | None = None
    # Max aggregate $ notional in one underlying, summed across all spot-market
    # (stocks/crypto) sessions. Options and prediction markets are exempt: option
    # premiums are heterogeneous per contract, and prediction concentration is
    # capped per event *within each session* by max_event_exposure — running
    # multiple prediction sessions multiplies that cap (known limitation).
    max_symbol_exposure: Decimal | None = None
    # Same cap as a fraction of total account equity (stricter of the two wins).
    max_symbol_exposure_pct: Decimal | None = None
    # Max $ held or on order across every session, at cost (option spreads at max loss),
    # whatever the broker account's balance. While set, no session may open a short.
    max_total_exposure: Decimal | None = None

    @model_validator(mode="after")
    def _validate(self) -> PortfolioRiskLimits:
        self.restricted_symbols = [s.upper() for s in self.restricted_symbols]
        _reject_occ_symbols("restricted_symbols", self.restricted_symbols)
        if self.max_account_drawdown is not None and (
            self.max_account_drawdown <= 0 or self.max_account_drawdown > 1
        ):
            msg = f"max_account_drawdown must be in (0, 1], got {self.max_account_drawdown}"
            raise ValueError(msg)
        if self.max_total_exposure is not None and self.max_total_exposure <= 0:
            msg = f"max_total_exposure must be positive, got {self.max_total_exposure}"
            raise ValueError(msg)
        if self.max_symbol_exposure is not None and self.max_symbol_exposure <= 0:
            msg = f"max_symbol_exposure must be positive, got {self.max_symbol_exposure}"
            raise ValueError(msg)
        if self.max_symbol_exposure_pct is not None and (
            self.max_symbol_exposure_pct <= 0 or self.max_symbol_exposure_pct > 100
        ):
            msg = f"max_symbol_exposure_pct must be in (0, 100], got {self.max_symbol_exposure_pct}"
            raise ValueError(msg)
        return self

    def is_restricted(self, symbol: str) -> bool:
        """True when *symbol* (or its option underlying) is on the restricted list."""
        return symbol_list_key(symbol) in symbol_list_keys(self.restricted_symbols)

    def is_active(self) -> bool:
        """True when any dynamic account-wide limit is configured — gates the
        account order lock and cross-session queries. The static
        ``restricted_symbols`` check needs neither."""
        return (
            self.max_account_drawdown is not None
            or self.max_symbol_exposure is not None
            or self.max_symbol_exposure_pct is not None
            or self.max_total_exposure is not None
        )

    @property
    def symbol_exposure_configured(self) -> bool:
        """True when either symbol-concentration form (absolute or pct) is set."""
        return self.max_symbol_exposure is not None or self.max_symbol_exposure_pct is not None

    def account_drawdown_breached(self, current_drawdown: Decimal) -> bool:
        """True when account-wide drawdown has reached the backstop."""
        return (
            self.max_account_drawdown is not None and current_drawdown >= self.max_account_drawdown
        )

    def resolved_symbol_cap(self, account_equity: Decimal) -> Decimal | None:
        """Effective per-underlying $ cap, resolving pct against equity (stricter wins).

        Returns None when no symbol-concentration limit is configured. The pct
        form contributes only when *account_equity* is positive.
        """
        caps: list[Decimal] = []
        if self.max_symbol_exposure is not None:
            caps.append(self.max_symbol_exposure)
        if self.max_symbol_exposure_pct is not None and account_equity > 0:
            caps.append((self.max_symbol_exposure_pct / Decimal("100")) * account_equity)
        return min(caps) if caps else None


class ScheduleConfig(BaseModel):
    """Last-resort scheduling fallback. Only used if both the agent and
    strategy provide no interval — typically indicates a bug or
    misconfigured strategy."""

    default_interval_seconds: int = Field(default=900, gt=0)


def _blank_is_unset(v: object) -> object:
    """A blank value counts as unset: the field keeps its default."""
    if isinstance(v, str) and not v.strip():
        raise PydanticUseDefault
    return v


# The Responses API endpoint a ChatGPT sign-in is issued for (its OAuth ``resource``).
OPENAI_API_BASE_URL = "https://api.openai.com/v1"


class OpenAIAuthMode(StrEnum):
    """How the custom_openai harness signs its requests."""

    # A ChatGPT plan sign-in, renewed in the server process; usage counts toward the plan.
    CHATGPT = "chatgpt"
    # An API key: billed spend, against any endpoint that implements the Responses API.
    API_KEY = "api_key"


class CustomOpenAISettings(BaseModel):
    """The custom_openai harness's endpoint and login (``CUSTOM_OPENAI__*``). Printer
    never reads ``OPENAI_API_KEY``, so a stray one can't move runs onto billed spend."""

    # As Settings, for a direct construction (the evals validate a key this way).
    model_config = ConfigDict(hide_input_in_errors=True)

    auth_mode: OpenAIAuthMode = OpenAIAuthMode.CHATGPT
    api_key: SecretStr | None = None
    base_url: str = OPENAI_API_BASE_URL
    # The provider's hosted web search (offers_web_search resolves an unset one); off
    # also when the research tools are blocked.
    web_search: bool | None = None
    # Tokens: the context window of every custom_openai model; unset, the built-in table's.
    context_window: int | None = Field(default=None, gt=0)
    # The model and effort of every custom_openai role that names none of its own.
    model: str | None = None
    effort: str | None = None

    _blank_is_unset = field_validator("*", mode="before")(_blank_is_unset)

    @property
    def offers_web_search(self) -> bool:
        """Whether runs get the hosted web search: as set, else only on OpenAI's
        endpoint, since it is an OpenAI feature."""
        if self.web_search is not None:
            return self.web_search
        return self.base_url == OPENAI_API_BASE_URL

    @field_validator("base_url")
    @classmethod
    def _http_url(cls, v: str) -> str:
        parts = urlsplit(v.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"CUSTOM_OPENAI__BASE_URL must be an http(s) URL, got {v!r}")
        return v.strip().rstrip("/")

    @model_validator(mode="after")
    def _mode_fits(self) -> CustomOpenAISettings:
        match self.auth_mode:
            case OpenAIAuthMode.API_KEY:
                if self.api_key is None:
                    raise ValueError(
                        "CUSTOM_OPENAI__API_KEY is required with CUSTOM_OPENAI__AUTH_MODE=api_key"
                    )
            case OpenAIAuthMode.CHATGPT:
                # A ChatGPT sign-in is issued for one endpoint, so only the default fits.
                if self.base_url != OPENAI_API_BASE_URL:
                    raise ValueError(
                        "CUSTOM_OPENAI__BASE_URL applies to CUSTOM_OPENAI__AUTH_MODE=api_key "
                        f"only: a ChatGPT sign-in works against {OPENAI_API_BASE_URL} alone"
                    )
            case _:
                raise ValueError(f"Unknown auth mode: {self.auth_mode!r}")
        return self


class Settings(BaseSettings):
    """Root settings — loaded from env vars and .env file.

    Nested models (risk, portfolio_risk, models, schedule) use a
    double-underscore env delimiter — ``RISK__MAX_ORDER_VALUE``,
    ``MODELS__WATCHER__MODEL`` — because nested field names themselves
    contain single underscores.
    """

    model_config = SettingsConfigDict(
        env_file=paths.ENV_FILE,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        # A validation error would otherwise quote the input, secrets included.
        hide_input_in_errors=True,
    )

    # Commit the running image was built from — set by the Docker build, empty
    # outside a container. Logged at startup so restarts are attributable.
    build_sha: str = ""

    # Alpaca credentials
    alpaca_api_key: SecretStr = SecretStr("")
    alpaca_secret_key: SecretStr = SecretStr("")

    # Kalshi credentials
    kalshi_api_key_id: SecretStr = SecretStr("")
    kalshi_private_key: SecretStr = SecretStr("")

    # FMP API key (optional — enables fundamental data tools)
    fmp_api_key: SecretStr = SecretStr("")

    # FRED API key (optional — enables Macro Backdrop in cycle prompt)
    fred_api_key: SecretStr = SecretStr("")

    # Semantic Scholar API key (required to enable the search_papers tool)
    semantic_scholar_api_key: SecretStr = SecretStr("")

    # Reddit API credentials (optional — improves rate limits for research tools)
    reddit_client_id: SecretStr = SecretStr("")
    reddit_client_secret: SecretStr = SecretStr("")

    # A proxy (optional) the Truth Social client sends its requests through, its image
    # downloads included. Format: http://user:pass@host:port or socks5://user:pass@host:port.
    # SecretStr: the URL embeds user:pass credentials.
    truth_social_proxy_url: SecretStr | None = None

    # Trading mode
    trading_mode: TradingMode = TradingMode.PAPER

    # Risk limits (populated via RISK__ prefix through nesting)
    risk: RiskLimits = RiskLimits()

    # Account-wide risk backstop across all sessions (populated via
    # PORTFOLIO_RISK__ prefix). Global only — strategies cannot override it.
    portfolio_risk: PortfolioRiskLimits = PortfolioRiskLimits()

    # Anthropic API key. Its presence is the switch: set, every Claude Agent SDK
    # run bills it instead of the subscription sign-in, which goes unused.
    anthropic_api_key: SecretStr | None = None

    # Billed API-key spend per UTC day, Claude's and custom_openai's together, past which
    # one alert fires that day.
    daily_api_spend_alert_usd: Decimal | None = Field(default=None, gt=0)

    _blank_key_is_unset = field_validator("anthropic_api_key", mode="before")(_blank_is_unset)

    # The custom_openai harness's login and endpoint (CUSTOM_OPENAI__AUTH_MODE, …).
    custom_openai: CustomOpenAISettings = CustomOpenAISettings()

    # The dashboard login: a plaintext password or a pbkdf2:... hash.
    printer_password: SecretStr = SecretStr("")
    # What `printer ctl` and scripts send as a bearer; unset, they send the password hash.
    printer_api_token: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def _api_token_usable(self) -> Settings:
        # The token skips the login limiter, so a guessable one could be tried at full speed.
        token = self.printer_api_token.get_secret_value()
        if token and (len(token) < 32 or token != token.strip()):
            raise ValueError(
                "PRINTER_API_TOKEN must be a long random value: at least 32 characters, "
                "with no spaces around it. Delete the line and run `printer setup`, which "
                "offers a new one."
            )
        if token and not self.has_password:
            raise ValueError(
                "PRINTER_API_TOKEN is set without PRINTER_PASSWORD, and a token works only "
                "beside a dashboard password. Set a password with `printer setup`, or delete "
                "the token line."
            )
        return self

    # Agent tool access — when True agents get Bash, file writes, etc.
    unrestricted: bool = False

    # Private, so no env var or .env line sets it: only enable_agent_sandbox() does.
    _agent_sandbox: bool = PrivateAttr(default=False)

    @property
    def agent_sandbox(self) -> bool:
        """Whether agent and parser spawns run Landlock-confined: true only in the container."""
        return self._agent_sandbox

    def enable_agent_sandbox(self) -> None:
        """Confine every agent and parser spawn from here on; nothing turns it off."""
        self._agent_sandbox = True

    # Webhook URL for operational alerts (circuit breakers, crashes, drift).
    # Supports Slack, Discord, ntfy, Telegram, or any generic webhook endpoint.
    # SecretStr: webhook URLs are bearer credentials for the channel.
    alert_webhook_url: SecretStr | None = None

    @field_validator("alert_webhook_url")
    @classmethod
    def _webhook_shape(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None:
            telegram_params(v.get_secret_value())
        return v

    # Also post each session's order fills to the webhook, a few seconds' worth per message.
    alert_on_fills: bool = False

    # Public base URL of this dashboard (e.g. its HTTPS URL on a private network).
    # When set, alerts link into the dashboard: the finding page for ops findings,
    # the session page for session-scoped alerts.
    alert_dashboard_url: str | None = None

    # MCP tool soft blocklist — disabled by default, strategies can re-enable
    # via their additional_enabled_tools or only_these_tools. Patterns are
    # regexes tested via re.fullmatch against both tool names and tags.
    # e.g. DEFAULT_DISABLED_TOOLS=["send_feedback"]
    # `get_truth_social_posts` is niche (political-feed monitoring) and only
    # relevant to strategies that explicitly opt in.
    default_disabled_tools: list[str] = Field(default_factory=lambda: ["get_truth_social_posts"])

    # MCP tool hard blocklist — regex patterns (re.fullmatch) tested against
    # both tool names and tags. Strategies can never re-enable tools blocked here.
    disabled_tools: list[str] = Field(default_factory=list)

    @property
    def native_web_search(self) -> bool:
        """Whether harnesses keep their provider's built-in web search: it goes
        with the web research tools, off when the hard blocklist blocks their tag."""
        return not any(re.fullmatch(p, RESEARCH_TOOL_TAG) for p in self.disabled_tools)

    def web_search_for(self, harness: AgentHarnessType) -> bool:
        """Whether a run on *harness* gets its provider's hosted web search: the
        research tools' switch, and on custom_openai also its endpoint's offer."""
        if harness is AgentHarnessType.CUSTOM_OPENAI:
            return self.native_web_search and self.custom_openai.offers_web_search
        return self.native_web_search

    # Subagent soft blocklist — disabled by default, strategies can re-enable
    # via their additional_enabled_subagents or only_these_subagents.
    default_disabled_subagents: list[str] = Field(default_factory=list)

    # Subagent hard blocklist — regex patterns (re.fullmatch). Strategies can
    # never re-enable subagents blocked here.
    disabled_subagents: list[str] = Field(default_factory=list)

    @field_validator(
        "default_disabled_tools",
        "disabled_tools",
        "default_disabled_subagents",
        "disabled_subagents",
    )
    @classmethod
    def _validate_regex_patterns(cls, v: list[str]) -> list[str]:
        return validate_regex_patterns(v)

    dreamer_enabled: bool = True
    light_dream_enabled: bool = True

    # Per-role model defaults — override hardcoded values via env vars.
    # e.g. MODELS__WATCHER__MODEL=haiku, MODELS__OPS__HARNESS=codex
    models: RoleDefaults = RoleDefaults()

    @model_validator(mode="after")
    def _custom_openai_role_default(self) -> Settings:
        cfg = self.custom_openai
        self.models = self.models.with_custom_openai(cfg.model, cfg.effort)
        return self

    # Ops monitor — periodic system-level behavior analysis
    ops_monitor_enabled: bool = True
    ops_monitor_interval_hours: float = Field(default=24, gt=0)

    # SQLite backup loop — compressed online backups to <state_dir>/backups,
    # keeping the N most recent files
    db_backup_interval_hours: float = Field(default=24, gt=0)
    db_backup_keep_last: int = Field(default=KEEP_LAST, ge=1)

    # Auto-stop sessions after N failures in a row, not counting provider errors
    # (0 = disabled)
    max_consecutive_failures: int = 10

    # Auto-stop a session rate-limited without a report for this long (0 = disabled).
    # A day past the longest subscription usage window (weekly), so a cap that
    # lifts on its own never trips it — only a usage condition that never lifts.
    max_rate_limited_hours: float = Field(default=192, ge=0)

    # Auto-stop a session that has kept failing without a report for this long
    # (0 = disabled). Provider errors don't count toward max_consecutive_failures,
    # so this is what bounds an outage — or a failure mislabelled as one.
    max_failing_hours: float = Field(default=24, ge=0)

    # Scheduling
    schedule: ScheduleConfig = ScheduleConfig()

    # Agent timeout — max time for a single agent cycle (safety net)
    agent_timeout_seconds: int = Field(default=2700, gt=0)

    # Per-cycle MCP tool-call budget, shared by the agent and all its subagents
    # (0 = disabled; scripted strategies are exempt). Capacity notices are
    # delivered at 60%, 85%, and exhaustion; past the limit, read-only
    # research tools refuse while trading, notes, own-state reads, and output
    # tools stay available. Strategies can raise or lower it (never disable —
    # that's global-only). The mechanical bound wall-clock can't provide:
    # concurrent subagents pack unbounded burn into a fixed timeout.
    max_mcp_calls_per_cycle: int = Field(default=400, ge=0)

    # Share of the cycle budget that subagents may spend.
    # The remainder is reachable only by the agent's own bearer, so a runaway
    # delegate can't leave it without capacity to verify and act on what came
    # back. 1.0 disables the reserve.
    subagent_call_share: float = Field(default=0.75, ge=0.1, le=1.0)

    # Deep-dream cumulative gathering budget in result chars (0 = disabled).
    # Bounds transcript paging — a dream that reads fast enough otherwise
    # ingests tens of millions of tokens inside its time budget. Subagents stop
    # at 90% of it; sized so validation still fits.
    dream_read_budget_chars: int = Field(default=1_250_000, ge=0)

    # Notes budget in content chars. The agent's notes always render in full;
    # save_note refuses a write that would push the total past this (shrinking
    # writes and deletes always succeed), so the bound is enforced where the
    # agent can react. Notes tokenize at ~3 chars/token. Strategies can raise
    # or lower it — small-context models want it lower.
    max_notes_chars: int = Field(default=40_000, gt=0)

    @property
    def has_alpaca(self) -> bool:
        return _is_real_secret(self.alpaca_api_key) and _is_real_secret(self.alpaca_secret_key)

    @property
    def has_kalshi(self) -> bool:
        return _is_real_secret(self.kalshi_api_key_id) and _is_real_secret(self.kalshi_private_key)

    @property
    def has_fmp(self) -> bool:
        return _is_real_secret(self.fmp_api_key)

    @property
    def has_fred(self) -> bool:
        return _is_real_secret(self.fred_api_key)

    @property
    def has_semantic_scholar(self) -> bool:
        return _is_real_secret(self.semantic_scholar_api_key)

    @property
    def has_reddit(self) -> bool:
        return _is_real_secret(self.reddit_client_id) and _is_real_secret(self.reddit_client_secret)

    @property
    def has_anthropic_api_key(self) -> bool:
        """Claude runs bill the API key instead of the subscription sign-in."""
        return self.anthropic_api_key is not None

    @property
    def is_paper(self) -> bool:
        return self.trading_mode == TradingMode.PAPER

    @property
    def has_password(self) -> bool:
        return bool(self.printer_password.get_secret_value())

    @property
    def truth_social_proxy(self) -> str | None:
        """The Truth Social proxy as a plain URL; None when unset."""
        if self.truth_social_proxy_url is None:
            return None
        return self.truth_social_proxy_url.get_secret_value()


def _collect_secret_field_env_names(
    model_cls: type[BaseModel], prefix: str, keys: set[str]
) -> None:
    """Walk ``model_cls`` (recursing into nested models) collecting the env
    names of ``SecretStr`` fields. Nested fields resolve to their
    ``env_nested_delimiter``-joined name (``MODELS__AGENT__API_KEY`` style).
    """
    for name, field in model_cls.model_fields.items():
        annotation = field.annotation
        candidates = (annotation, *get_args(annotation))
        if SecretStr in candidates:
            keys.add(f"{prefix}{name}".upper())
        for candidate in candidates:
            if isinstance(candidate, type) and issubclass(candidate, BaseModel):
                _collect_secret_field_env_names(candidate, f"{prefix}{name}__", keys)


@cache
def secret_env_keys() -> frozenset[str]:
    """Environment variable names of every ``SecretStr`` field on ``Settings``,
    including fields on nested settings models.

    The agent-subprocess env denylist derives from this, so typing a new
    credential as ``SecretStr`` (the house convention) keeps it out of agent
    environments with no list to maintain.
    """
    keys: set[str] = set()
    _collect_secret_field_env_names(Settings, "", keys)
    return frozenset(keys)


# Secret env-var prefixes: the Claude sign-in (CLAUDE_CODE_OAUTH_TOKEN, and any
# CLAUDE_CODE_OAUTH_TOKEN_* variable: the Claude CLI also takes one from
# CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR) and its label, read into Credentials before
# the seal and injected into each Claude run; and the PRINTER_CODEX_* vars: the codex
# CLI's auth blob, read by the parent process only.
_SECRET_ENV_PREFIXES = (
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_LABEL",
    "PRINTER_CODEX_",
)

# Secrets outside Settings that agents must not see, none of which Printer reads: a
# stray OPENAI_API_KEY, and sign-ins the Claude and Codex CLIs would take from their
# environment. Everything else derives from Settings' SecretStr fields via
# secret_env_keys().
_EXTRA_SECRET_ENV = frozenset(
    {"OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN"}
)


def _secret_env_names(env: Mapping[str, str]) -> list[str]:
    """Keys in ``env`` holding secrets the agent subprocess must not see.

    Matches case-insensitively — pydantic-settings loads env vars regardless
    of case, so a lowercase-exported secret is live in Settings and must be
    stripped just the same.
    """
    denylist = secret_env_keys() | _EXTRA_SECRET_ENV
    return [k for k in env if k.upper() in denylist or k.upper().startswith(_SECRET_ENV_PREFIXES)]


def sanitize_agent_env(env: MutableMapping[str, str]) -> None:
    """Strip secrets from an agent subprocess env, in place.

    The agent runs UNRESTRICTED (Bash) in Docker — anything left here is
    readable from its shell. Strips broker/API credentials (every Settings
    ``SecretStr`` field), harness-owned auth vars, and the Claude sign-in, which a
    Claude run gets injected instead.
    """
    for key in _secret_env_names(env):
        del env[key]


def merged_env() -> dict[str, str]:
    """``.env`` merged under ``os.environ`` (os wins). pydantic-settings reads
    ``.env`` into ``Settings`` without exporting it, so a bare ``os.environ``
    read misses values written only there."""
    from dotenv import dotenv_values

    from_file = dotenv_values(paths.ENV_FILE)
    merged: dict[str, str] = {k: v for k, v in from_file.items() if v is not None}
    merged.update(os.environ)
    return merged


def blanked_secret_env() -> dict[str, str]:
    """Empty-string overlays neutralizing inherited secrets.

    For the SDK transport, which force-inherits the full ``os.environ`` —
    deletion is impossible, so the overlay blanks the same set that
    ``sanitize_agent_env`` strips.
    """
    return dict.fromkeys(_secret_env_names(os.environ), "")


def sanitized_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """``os.environ`` + ``extra``, stripped of every secret for a subprocess that isn't a
    Claude agent."""
    env = {**os.environ, **(extra or {})}
    sanitize_agent_env(env)
    return env


def effective_risk_limits(settings: Settings, strategy: Strategy) -> RiskLimits:
    """Global limits merged with the strategy's overrides, holding only the
    market-scoped limits for markets the strategy trades."""
    merged = settings.risk.merge(strategy.risk) if strategy.risk else settings.risk
    # Only a set value resets, and it is already in model_fields_set, so a later
    # merge(exclude_unset) sees the same fields as set.
    resets = out_of_market_limits(merged, strategy.markets)
    return merged.model_copy(update=resets) if resets else merged


# The RiskLimits fields that bound how much a session can buy, hold or lose; symbol
# lists, allow_short and the DTE window don't.
_SIZE_LIMITS = ("max_positions", "max_drawdown", *(f for pair in _RISK_PCT_PAIRS for f in pair))

UNBOUNDED_WARNING = "No capital allocation or risk limits: bounded only by the broker account."


def bounded_only_by_account(settings: Settings, strategy: Strategy) -> bool:
    """True when nothing but the broker account bounds what *strategy* (resolved for
    the trading mode) can buy or lose: no capital allocation, no size or loss limit in
    its effective risk limits, and no account-wide breaker."""
    if strategy.capital_allocation is not None or settings.portfolio_risk.is_active():
        return False
    limits = effective_risk_limits(settings, strategy).model_dump()
    return all(limits[field] is None for field in _SIZE_LIMITS)


LIVE_ALLOCATION_WARNING = (
    "Live trading needs a capital allocation: set capital_allocation in the strategy "
    "file, or overrides.live.capital_allocation. Strategy files are cached on first read, "
    "so restart Printer after the edit (in Docker, rebuild the image)."
)


def lacks_live_allocation(settings: Settings, strategy: Strategy) -> bool:
    """True when the instance trades live and *strategy* (resolved for the trading
    mode) has no capital allocation."""
    return not settings.is_paper and strategy.capital_allocation is None


def start_warning(settings: Settings, strategy: Strategy) -> str | None:
    """What to tell the operator about starting *strategy* (resolved for the trading
    mode): that live trading refuses it without a capital allocation, or that nothing
    but the broker account bounds it. None when neither applies."""
    if lacks_live_allocation(settings, strategy):
        return LIVE_ALLOCATION_WARNING
    return UNBOUNDED_WARNING if bounded_only_by_account(settings, strategy) else None


def effective_notes_budget(settings: Settings, strategy_override: int | None) -> int:
    """Notes budget in content chars: the strategy's ``max_notes_chars`` wins;
    falls back to env. Takes the bare override so the MCP server, which holds
    only the run context, resolves it the same way the orchestrator does."""
    return strategy_override or settings.max_notes_chars
