"""Load and validate strategy YAML configs."""

from __future__ import annotations

import difflib
import functools
import importlib
import inspect
import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

import structlog
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from printer.brokers import broker_for_market, classify_symbol
from printer.config import (
    MARKET_SCOPED_LIMITS,
    RiskLimits,
    out_of_market_limits,
)
from printer.scripted.base import script_config_type
from printer.support.model_config import (
    ROLE_KEYS,
    STRATEGY_DISALLOWED,
    RoleConfig,
    RoleDefaults,
    check_effort,
    resolved_agent_model,
)
from printer.support.paths import PROJECT_ROOT
from printer.support.types import (
    AgentHarnessType,
    MarketType,
    TradingMode,
)
from printer.support.utils import error_text

logger = structlog.get_logger()


class StrategyOverrides(BaseModel):
    """Per-environment overrides for strategy fields.

    Only fields that legitimately vary between paper and live belong here.
    All fields are optional — only explicitly-set values replace the base.
    """

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    capital_allocation: Decimal | None = None
    """Replaces the strategy's `capital_allocation` in this mode."""
    risk: RiskLimits | None = None
    """Merged over the strategy's own `risk` in this mode, field by field."""


class FallbackConfig(BaseModel):
    """What a strategy runs on while its own provider is at a usage limit."""

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    harness: AgentHarnessType
    """Runtime for the cycle: one that runs a model, other than the strategy's own."""
    model: str = ""
    """Model id for the trading agent. Unset: as for the strategy's own `model`."""
    effort: str | None = None
    """Thinking level for the trading agent. Unset: as for the strategy's own `effort`."""
    roles: dict[str, RoleConfig] | None = None
    """Harness, model or effort for the supporting roles, by role, in place of the
    strategy's own `roles`."""


class Strategy(BaseModel):
    """A trading strategy loaded from YAML."""

    # Field docstrings are the strategy-file reference: docs/strategies.md is built from them.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    name: str
    """Must match the file's name: a session finds its strategy again by it. Letters,
    digits, `-` and `_`, starting with a letter or digit."""
    description: str = ""
    """One line for the dashboard's start dialog."""
    markets: list[MarketType] = [MarketType.STOCKS]
    """Markets it trades, all at one broker (Alpaca: `stocks`, `options`, `crypto`;
    Kalshi: `prediction`). `options` needs `stocks` too."""
    harness: AgentHarnessType
    """Runtime that drives each cycle. `scripted` runs `script_class` instead of a model;
    `noop` runs the loop with no agent."""
    model: str = ""
    """Model id for the trading agent, such as `claude-opus-5-5`. Unset:
    `MODELS__AGENT__MODEL`, else the harness's default."""
    effort: str | None = None
    """Thinking level for the trading agent, such as `medium`, `high` or `max`. Unset:
    `MODELS__AGENT__EFFORT`, else the harness's default."""
    strategy: str = ""
    """The mandate in plain language, in the agent's prompt every cycle. Required for
    every harness but `scripted`."""
    script_class: str | None = None
    """`scripted` only, and required there: the class to run, as `module.path:ClassName`,
    with an async `cycle` method."""
    config: dict[str, Any] | None = None
    """`scripted` only: passed to the script class, and checked against its config model
    when it declares one."""
    capital_allocation: Decimal | None = None
    """Dollars the session trades with. Its buying power and percentage limits are
    measured against this plus realized P&L, which also caps its exposure when no
    exposure limit is set. Required to trade live, here or in `overrides.live`. Unset
    (paper only): the whole broker account."""
    risk: RiskLimits | None = None
    """Risk limits, each replacing the global `RISK__*` one of the same name."""
    default_interval_seconds: int | None = Field(default=None, gt=0)
    """Seconds to sleep after a cycle whose report sets none. A failed cycle backs off
    from 60 seconds, doubling, up to this. Unset: `SCHEDULE__DEFAULT_INTERVAL_SECONDS`."""
    agent_timeout_seconds: int | None = Field(default=None, gt=0)
    """Wall-clock limit on one cycle, in seconds. Unset: `AGENT_TIMEOUT_SECONDS`."""
    max_mcp_calls_per_cycle: int | None = Field(default=None, gt=0)
    """Tool calls one cycle may make, the agent and its subagents together. Past it,
    research tools refuse; trading, notes and the report still work. Raises or
    lowers `MAX_MCP_CALLS_PER_CYCLE`, which alone can turn the budget off."""
    max_notes_chars: int | None = Field(default=None, gt=0)
    """Characters the agent's notes may hold in all; raises or lowers `MAX_NOTES_CHARS`.
    Lower it for a model with a small context window."""
    benchmark: str | None = Field(default=None, min_length=1)
    """Symbol the session's returns are measured against: an upper-case stock or crypto
    symbol in its markets. Unset: the broker's default index for its markets."""
    additional_enabled_tools: list[str] = Field(default_factory=list)
    """Tools to add, as regex patterns matched whole against tool names and tags. Brings
    back tools `DEFAULT_DISABLED_TOOLS` turns off (such as `get_truth_social_posts`),
    never those `DISABLED_TOOLS` blocks, and adds tools kept for another role (such as
    the ops monitor's `query_database`). The tool lists cover Printer's tools, not a
    harness's own web search."""
    additional_disabled_tools: list[str] = Field(default_factory=list)
    """Tools to remove, as patterns; this wins over every other list."""
    only_these_tools: list[str] = Field(default_factory=list)
    """When set, the agent gets only the tools these patterns or
    `additional_enabled_tools` match."""
    additional_enabled_subagents: list[str] = Field(default_factory=list)
    """Subagents to add, as patterns; brings back those `DEFAULT_DISABLED_SUBAGENTS`
    turns off."""
    additional_disabled_subagents: list[str] = Field(default_factory=list)
    """Subagents to remove, as patterns; this wins over every other list."""
    only_these_subagents: list[str] = Field(default_factory=list)
    """When set, the agent gets only the subagents these patterns or
    `additional_enabled_subagents` match."""
    roles: dict[str, RoleConfig] | None = None
    """Harness, model or effort for the supporting roles, by role."""
    fallback: FallbackConfig | None = None
    """What runs a cycle again when the strategy's own provider refuses it at a usage
    limit, the supporting roles until the next cycle included. Every cycle tries the
    strategy's own provider first. Unset: the session waits for the limit to lift."""
    test: bool = False
    """A test strategy: hidden in the start dialog until Show test is on, and its agent
    runs read-only, with no tool that places orders or saves notes (with `UNRESTRICTED`
    on, it keeps code execution)."""
    overrides: dict[TradingMode, StrategyOverrides] | None = None
    """Values that apply only when the instance runs in that trading mode."""

    _resolved_script_class: type | None = PrivateAttr(default=None)

    @property
    def resolved_script_class(self) -> type | None:
        """Imported Script class for SCRIPTED harnesses; None otherwise."""
        return self._resolved_script_class

    @model_validator(mode="after")
    def _validate_scripted_harness(self) -> Strategy:
        """Enforce SCRIPTED-vs-LLM field shape; eagerly import the script class."""
        if self.harness == AgentHarnessType.SCRIPTED:
            if not self.script_class:
                msg = "scripted harness requires 'script_class' (e.g. 'printer.scripted.foo:Bar')"
                raise ValueError(msg)
            if self.roles:
                for role_key, role_cfg in self.roles.items():
                    if role_cfg.harness == AgentHarnessType.SCRIPTED:
                        msg = (
                            f"roles.{role_key}.harness cannot be 'scripted' — "
                            "RoleConfig has no script_class field"
                        )
                        raise ValueError(msg)
            self._resolved_script_class = _resolve_script_class(self.script_class)
            _validate_script_config(
                self._resolved_script_class, self.script_class, self.config or {}
            )
        else:
            if not self.strategy:
                msg = f"harness '{self.harness}' requires a non-empty 'strategy' field"
                raise ValueError(msg)
            if self.script_class is not None:
                msg = "'script_class' is only valid for harness: scripted"
                raise ValueError(msg)
            if self.config is not None:
                msg = "'config' is only valid for harness: scripted"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _effort_fits_harness(self) -> Strategy:
        if self.effort is not None:
            check_effort(self.harness, self.effort, where="strategy effort")
        return self

    def on_fallback(self) -> Strategy | None:
        """This strategy as its `fallback` runs it; None when it has none."""
        if self.fallback is None:
            return None
        own = {"fallback", *FallbackConfig.model_fields}
        fields = {k: getattr(self, k) for k in self.model_fields_set - own}
        return Strategy(**fields, **dict(self.fallback))

    @model_validator(mode="after")
    def _validate_fallback(self) -> Strategy:
        if self.fallback is not None:
            pair = {self.harness, self.fallback.harness}
            if len(pair) == 1 or pair & {AgentHarnessType.SCRIPTED, AgentHarnessType.NOOP}:
                msg = (
                    f"fallback needs two different harnesses that run a model, not "
                    f"'{self.harness}' falling back to '{self.fallback.harness}'"
                )
                raise ValueError(msg)
            self.on_fallback()  # its model, effort and roles must fit its harness
        return self

    @model_validator(mode="after")
    def _validate_market_scoped_limits(self) -> Strategy:
        """Reject risk limits that could never apply to this strategy's markets.

        A market-scoped limit (e.g. max_dte_days gates options orders only) set
        on a strategy that doesn't trade that market would be silently inert —
        worse than absent, because the operator believes protection exists.
        """
        blocks: list[tuple[str, RiskLimits | None]] = [("risk", self.risk)]
        for mode, ov in (self.overrides or {}).items():
            blocks.append((f"overrides.{mode.value}.risk", ov.risk))
        for where, limits in blocks:
            if limits is None:
                continue
            # A limit set back to its default passes: an explicit clear is inert but
            # honest, and the only way an `extends` variant that narrows `markets:`
            # can drop an inherited limit (_deep_merge has no key-deletion syntax).
            for field_name in out_of_market_limits(limits, self.markets):
                msg = (
                    f"{where}.{field_name} only applies to "
                    f"{MARKET_SCOPED_LIMITS[field_name].value} orders, but markets is "
                    f"{[m.value for m in self.markets]} — the limit would never be "
                    f"enforced. Remove it or declare the market it governs."
                )
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_benchmark(self) -> Strategy:
        """Reject a benchmark outside the strategy's stock/crypto markets (typo guard).

        The stored ``benchmark_symbol`` must equal the symbol quoted, so a
        lowercase value is refused rather than normalized.  A real-looking but
        nonexistent ticker can't be caught offline — its snapshots carry no price.
        """
        if self.benchmark is None:
            return self
        if self.benchmark != self.benchmark.upper():
            msg = f"benchmark {self.benchmark!r} must be uppercase ({self.benchmark.upper()!r})"
            raise ValueError(msg)
        market = classify_symbol(self.benchmark)
        if market not in (MarketType.STOCKS, MarketType.CRYPTO) or market not in self.markets:
            msg = (
                f"benchmark {self.benchmark!r} must be a stock or crypto symbol in this "
                f"strategy's markets {[m.value for m in self.markets]}"
            )
            raise ValueError(msg)
        return self

    @field_validator("roles")
    @classmethod
    def _validate_roles(cls, v: dict[str, RoleConfig] | None) -> dict[str, RoleConfig] | None:
        if v is None:
            return None
        unknown = set(v) - ROLE_KEYS
        if unknown:
            msg = f"Unknown role keys: {sorted(unknown)} (valid: {sorted(ROLE_KEYS)})"
            raise ValueError(msg)
        bad = set(v) & STRATEGY_DISALLOWED
        if bad:
            msg = f"roles cannot override {sorted(bad)} — use top-level fields or settings"
            raise ValueError(msg)
        return v

    @field_validator(
        "additional_enabled_tools",
        "additional_disabled_tools",
        "only_these_tools",
        "additional_enabled_subagents",
        "additional_disabled_subagents",
        "only_these_subagents",
    )
    @classmethod
    def _validate_regex_patterns(cls, v: list[str]) -> list[str]:
        from printer.support.utils import validate_regex_patterns

        return validate_regex_patterns(v)

    @field_validator("markets")
    @classmethod
    def _validate_markets(cls, v: list[MarketType]) -> list[MarketType]:
        if not v:
            msg = "At least one market type is required"
            raise ValueError(msg)
        if len(v) != len(set(v)):
            msg = f"Duplicate market types: {v}"
            raise ValueError(msg)
        # Options strategies need stocks alongside: the option chain's spot price and
        # the market clock are read through the stocks market.  Require explicitly.
        if MarketType.OPTIONS in v and MarketType.STOCKS not in v:
            msg = (
                "Options strategies must also enable stocks "
                "(markets: [stocks, options]) — needed for the underlying's quotes "
                "and the market clock"
            )
            raise ValueError(msg)
        # A strategy's markets must all map to the same broker — separate
        # brokers mean separate accounts with independent capital, which a
        # single strategy can't reason about coherently.
        brokers = {broker_for_market(mt).name for mt in v}
        if len(brokers) > 1:
            per_broker = {
                bn.value: sorted(mt.value for mt in v if broker_for_market(mt).name == bn)
                for bn in brokers
            }
            msg = (
                f"Markets span multiple brokers ({per_broker}); a strategy must "
                "stay within one broker because each broker has its own account "
                "and capital"
            )
            raise ValueError(msg)
        return v

    @property
    def market_types(self) -> frozenset[MarketType]:
        """All enabled market types for this strategy."""
        return frozenset(self.markets)

    def resolve(self, trading_mode: TradingMode) -> Strategy:
        """Apply environment-specific overrides and return a resolved copy.

        Only explicitly-set fields from the matching override replace base values.
        Risk overrides merge with the base risk (not replace).
        The returned copy has ``overrides=None``.
        """
        if not self.overrides or trading_mode not in self.overrides:
            return self.model_copy(update={"overrides": None})

        env = self.overrides[trading_mode]
        updates: dict[str, Any] = {"overrides": None}
        if "capital_allocation" in env.model_fields_set:
            updates["capital_allocation"] = env.capital_allocation
        if env.risk is not None:
            updates["risk"] = (self.risk or RiskLimits()).merge(env.risk)
        elif "risk" in env.model_fields_set:
            updates["risk"] = None

        resolved = self.model_copy(update=updates)
        logger.debug(
            "strategy_overrides_applied",
            strategy=self.name,
            trading_mode=trading_mode.value,
        )
        return resolved


def _validate_script_config(script_class: type, path: str, config: dict[str, Any]) -> None:
    """Validate config against the script's ``__init__`` annotation if Pydantic-typed."""
    config_model = script_config_type(script_class)
    if config_model is None:
        return
    try:
        config_model.model_validate(config)
    except ValidationError as e:
        msg = f"script config invalid for {path}: {e}"
        raise ValueError(msg) from e


def _resolve_script_class(path: str) -> type:
    """Import and validate a Script class from a ``module.path:ClassName`` spec."""
    module_path, _, class_name = path.partition(":")
    if not (module_path and class_name):
        msg = f"script_class must be 'module.path:ClassName', got {path!r}"
        raise ValueError(msg)
    try:
        module = importlib.import_module(module_path)
    except Exception as e:
        # Catch broadly: SyntaxError/etc. would otherwise crash strategy_catalog.
        msg = f"script_class module '{module_path}' could not be imported: {e}"
        raise ValueError(msg) from e
    cls = getattr(module, class_name, None)
    if cls is None:
        msg = f"script_class '{class_name}' not found in module '{module_path}'"
        raise ValueError(msg)
    if not inspect.isclass(cls):
        msg = f"script_class '{path}' must be a class, got {type(cls).__name__}"
        raise ValueError(msg)
    cycle_method = getattr(cls, "cycle", None)
    if cycle_method is None or not inspect.iscoroutinefunction(cycle_method):
        msg = f"script_class '{path}' must define an async 'cycle' method"
        raise ValueError(msg)
    return cls


_STRATEGY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


_NAME_RULE = "name starts with a letter or digit and has only letters, digits, '-' and '_'."


class InvalidStrategyNameError(ValueError):
    """A strategy name with a character other than letters, digits, '-' and '_'."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Invalid strategy name: {name!r}. A {_NAME_RULE}")


class StrategyFileError(ValueError):
    """A strategy file that's there but doesn't load: its YAML, its shape, a name that
    differs from its filename, the strategy it extends, or fields the schema refuses.
    *reason* says what, without a path."""

    def __init__(self, file: str, reason: str) -> None:
        super().__init__(f"Strategy file '{file}' {reason}")
        self.reason = reason


class StrategyNotFoundError(FileNotFoundError):
    """No file for the strategy asked for."""

    def __init__(self, name: str, available: Sequence[str]) -> None:
        super().__init__(f"Strategy '{name}' not found. Available: {list(available)}")


def _strategies_dir() -> Path:
    """The project's strategies/ directory."""
    return PROJECT_ROOT / "strategies"


def resolve_strategy_path(name: str, strategies_dir: Path | None = None) -> Path:
    """Find the YAML file named exactly *name*, case included, searched recursively
    under *strategies_dir* (the project's strategies/ by default).

    Raises StrategyNotFoundError if no matching file exists, InvalidStrategyNameError if
    the name has a character other than letters, digits, '-' and '_', and ValueError if
    two YAMLs share the basename.
    """
    # A name is a path segment, a URL segment and a glob pattern here: these characters
    # are literal in all three, so no name reaches outside the directory or matches
    # another strategy's file.
    if not _STRATEGY_NAME.fullmatch(name):
        raise InvalidStrategyNameError(name)

    if strategies_dir is None:
        strategies_dir = _strategies_dir()
    matches: list[Path] = []
    for ext in ("yml", "yaml"):
        # Case-sensitive everywhere: on macOS's filesystem NOOP would find noop.yml.
        found = strategies_dir.rglob(f"{name}.{ext}", case_sensitive=True)
        matches.extend(path for path in found if path.stem == name)

    if len(matches) > 1:
        rels = sorted(str(m.relative_to(strategies_dir)) for m in matches)
        msg = f"Strategy '{name}' is ambiguous — found in: {rels}"
        raise ValueError(msg)
    if matches:
        return matches[0]

    raise StrategyNotFoundError(name, sorted({p.stem for p in strategies_dir.rglob("*.y*ml")}))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge ``override`` onto ``base``, recursing into nested mappings.

    Nested dicts merge key-by-key (so a variant's ``risk:`` adds to the base's
    instead of replacing it); scalars and lists from ``override`` win outright.
    Mirrors how ``Strategy.resolve`` field-merges risk overrides.
    """
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _yaml_problem(error: yaml.YAMLError) -> str:
    """What's wrong with a strategy file's YAML, on one line: PyYAML's own text runs to
    several, with a snippet of the file."""
    if not isinstance(error, yaml.MarkedYAMLError) or error.problem_mark is None:
        return f"has invalid YAML: {str(error).splitlines()[0]}"
    problem_at, context_at = error.problem_mark, error.context_mark
    text = f"has invalid YAML at {_line_and_column(problem_at)}: {error.problem}"
    # Where it started, such as a quote never closed, when that's another line.
    if context_at is not None and context_at.line != problem_at.line:
        text += f" ({error.context} at {_line_and_column(context_at)})"
    return text


def _line_and_column(mark: yaml.Mark) -> str:
    return f"line {mark.line + 1}, column {mark.column + 1}"


def _schema_problem(error: ValidationError) -> str:
    """What the strategy schema refuses in a file, a clause per field: pydantic's own
    text runs to several lines a field, with a link."""
    problems = []
    for detail in error.errors(include_url=False, include_input=False):
        field = ".".join(str(part) for part in detail["loc"])
        message = detail["msg"].removeprefix("Value error, ")
        if detail["type"] == "extra_forbidden":
            problem = f"sets {field}, but the strategy schema has no such field"
            # A guess only at the top level, whose field names are at hand.
            if len(detail["loc"]) == 1 and (
                close := difflib.get_close_matches(field, [*Strategy.model_fields, "extends"], 1)
            ):
                problem += f" (did you mean {close[0]}?)"
        elif detail["type"] == "missing":
            problem = f"has no {field}, which is required"
        elif field:
            problem = f"has an invalid {field}: {message}"
        else:
            problem = f"is invalid: {message}"
        problems.append(problem)
    return "; ".join(problems)


# `extends` is a load-time directive (deep-merged below), not a Strategy field — a
# variant typically sets only its own name/harness/model and inherits the rest of
# the base. Nested mappings (e.g. `risk:`) merge key-by-key, so a variant can
# override one risk limit without dropping the base's others.
def _load_raw_strategy(
    name: str, strategies_dir: Path | None = None, _seen: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Read a strategy's YAML mapping, resolving an optional ``extends:`` base.

    Child values override the base; nested mappings merge key-by-key. Raises
    StrategyFileError when the file, or a strategy it extends, doesn't load.
    """
    strategies_dir = strategies_dir or _strategies_dir()
    path = resolve_strategy_path(name, strategies_dir)
    file = str(path.relative_to(strategies_dir))

    try:
        # Read from a string, PyYAML's errors name no file.
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise StrategyFileError(file, _yaml_problem(e)) from e

    if not isinstance(data, dict):
        problem = f"is empty or invalid (expected YAML mapping, got {type(data).__name__})"
        raise StrategyFileError(file, problem)

    # A session starts from the file but is stored, and resumed, by its 'name':
    # a copy that kept the original's would resume on the original's file.
    if (found := data.get("name")) != path.stem:
        has = "has no name" if found is None else f"has name {found!r}"
        problem = (
            f"{has}, but a strategy's name must match its filename. "
            f"Set its name line to: name: {path.stem}"
        )
        raise StrategyFileError(file, problem)

    base_name = data.pop("extends", None)
    if base_name is None:
        return data
    if not isinstance(base_name, str):
        msg = (
            f"strategy '{name}': 'extends' must be a strategy name, got {type(base_name).__name__}"
        )
        raise ValueError(msg)
    seen = _seen | {name}
    if base_name in seen:
        msg = f"circular 'extends' chain involving {name!r}"
        raise ValueError(msg)

    # A base's failure is this file's, in its words: down a chain, each level wraps the next.
    try:
        base = _load_raw_strategy(base_name, strategies_dir, seen)
    except StrategyNotFoundError:
        raise StrategyFileError(file, f"extends '{base_name}', which wasn't found") from None
    except InvalidStrategyNameError:
        reason = f"extends '{base_name}', which isn't a valid strategy name: a {_NAME_RULE}"
        raise StrategyFileError(file, reason) from None
    except StrategyFileError as base_error:
        raise StrategyFileError(file, f"extends '{base_name}', which {base_error.reason}") from None
    return _deep_merge(base, data)


# Cached for process lifetime so YAML/schema refactors don't break running sessions.
@functools.cache
def load_strategy(
    name: str, trading_mode: TradingMode | None = None, *, strategies_dir: Path | None = None
) -> Strategy:
    """Load a strategy by name from *strategies_dir* (the project's strategies/
    by default).

    If *trading_mode* is provided, environment-specific overrides are applied. Raises
    StrategyFileError when the file doesn't load, its fields included.
    """
    data = _load_raw_strategy(name, strategies_dir)
    try:
        strategy = Strategy(**data)
        if trading_mode is not None:
            strategy = strategy.resolve(trading_mode)
    except ValidationError as e:
        path = resolve_strategy_path(name, strategies_dir)
        file = str(path.relative_to(strategies_dir or _strategies_dir()))
        raise StrategyFileError(file, _schema_problem(e)) from e
    return strategy


def list_strategies() -> list[str]:
    """List available strategy names (deduplicated across market subdirs)."""
    strategies_dir = _strategies_dir()
    if not strategies_dir.exists():
        return []
    return sorted({p.stem for p in strategies_dir.rglob("*.y*ml")})


class SkippedStrategy(NamedTuple):
    """A strategy file the catalog can't load: its path under the strategies
    directory, and why, without a path."""

    file: str
    reason: str


class StrategyCatalog(NamedTuple):
    """Every strategy file: those that load, and those that don't with the reason."""

    strategies: list[Strategy]
    skipped: list[SkippedStrategy]


def strategy_catalog(
    trading_mode: TradingMode | None = None,
    *,
    models: RoleDefaults | None = None,
) -> StrategyCatalog:
    """Load every strategy file, with full metadata.

    Strategies that omit ``model:`` are returned with it resolved against
    *models* (the global role defaults) — the model a session would actually
    start with.

    A file that fails to load (malformed YAML, an invalid name, validation errors)
    is skipped with its reason, and logged, instead of failing the whole catalog.
    """
    root = _strategies_dir()
    files = [p for p in root.rglob("*.y*ml") if p.suffix in (".yml", ".yaml")]
    catalog = StrategyCatalog([], [])
    for path in sorted(files, key=lambda p: (p.stem, str(p))):
        try:
            strategy = load_strategy(path.stem, trading_mode=trading_mode)
        except (StrategyNotFoundError, ValueError) as e:
            logger.warning("failed_to_load_strategy", strategy_name=path.stem, error=error_text(e))
            file = str(path.relative_to(root))
            reason = f"It {e.reason}" if isinstance(e, StrategyFileError) else str(e)
            catalog.skipped.append(SkippedStrategy(file, reason))
            continue
        if not strategy.model:
            resolved = resolved_agent_model(strategy.model, strategy.harness, models)
            strategy = strategy.model_copy(update={"model": resolved})
        catalog.strategies.append(strategy)
    return catalog
