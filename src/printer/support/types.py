"""Shared enums — separate file to avoid circular imports."""

from enum import StrEnum


class AgentHarnessType(StrEnum):
    CLAUDE_AGENT_SDK = "claude_agent_sdk"
    CODEX = "codex"
    NOOP = "noop"
    CUSTOM_OPENAI = "custom_openai"
    SCRIPTED = "scripted"

    @property
    def is_custom(self) -> bool:
        return self is AgentHarnessType.CUSTOM_OPENAI

    @property
    def spawns_subprocess(self) -> bool:
        """True when a run costs an OS process — a CLI at a few hundred MB.

        The custom harness drives its own loop over HTTP and noop/scripted make
        no model call, so none of those needs a process slot.
        """
        return self in (AgentHarnessType.CLAUDE_AGENT_SDK, AgentHarnessType.CODEX)

    @property
    def needs_output_model(self) -> bool:
        """True for harnesses that route structured output via the
        ``submit_output`` MCP tool rather than a native enforced-schema channel.

        The SDK goes through the tool instead of the native ``output_format``
        channel, which is prone to the tool-call XML leak, and re-prompts in its
        read loop until the agent submits. The custom harness drives its own
        loop, so it reads the validated value back from the in-process
        ``OutputCapture`` slot the tool writes. Both register an MCP session for
        ``submit_output`` even when the agent needs no other tools (watcher
        optimizer/advisor)."""
        return self in (AgentHarnessType.CLAUDE_AGENT_SDK, AgentHarnessType.CUSTOM_OPENAI)


class TradingMode(StrEnum):
    PAPER = "paper"
    LIVE = "live"


class AgentRole(StrEnum):
    AGENT = "agent"
    SCRIPT_AGENT = "script_agent"
    HOOK = "hook"
    WATCH_SCRIPT = "watch_script"
    WATCHER = "watcher"
    ADVISOR = "advisor"
    OPTIMIZER = "optimizer"
    DREAMER = "dreamer"
    DREAMER_SCREEN = "dreamer_screen"
    LIGHT_DREAMER = "light_dreamer"
    OPS_MONITOR = "ops_monitor"
    SUMMARIZE = "summarize"
    WEB_PROBE = "webprobe"

    @property
    def config_key(self) -> str:
        """The role's name in model config: a strategy's ``roles:`` key and the
        ``MODELS__<KEY>__*`` env vars. Only roles with model config have one."""
        return _ROLE_CONFIG_KEYS[self]

    @property
    def acts_on_current_time(self) -> bool:
        """True for roles that act on wall-clock-now — the trading agent and its
        early-wake watcher. Review/background roles (advisor, optimizer, dreamers, ops
        monitor) work over historical cycles or system state, where the live time is noise."""
        return self in (AgentRole.AGENT, AgentRole.WATCHER)


# Each configurable role's config name, which users write, so it stays short.
_ROLE_CONFIG_KEYS: dict[AgentRole, str] = {
    AgentRole.AGENT: "agent",
    AgentRole.WATCHER: "watcher",
    AgentRole.ADVISOR: "advisor",
    AgentRole.OPTIMIZER: "optimizer",
    AgentRole.DREAMER: "dreamer",
    AgentRole.DREAMER_SCREEN: "screen",
    AgentRole.LIGHT_DREAMER: "light",
    AgentRole.OPS_MONITOR: "ops",
    AgentRole.SUMMARIZE: "summarize",
    AgentRole.WEB_PROBE: "webprobe",
}


AGENT_ROLE_VALUES: frozenset[str] = frozenset(r.value for r in AgentRole)


class AgentErrorType(StrEnum):
    """The ``AgentResult.error_type`` values Printer assigns. A provider's own
    error kind can also pass through as one."""

    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    TRANSIENT = "transient"
    TIMEOUT = "timeout"
    MISSING_OUTPUT = "missing_output"
    STALL = "stall"
    REFUSAL = "refusal"
    OUTPUT_TRUNCATED = "output_truncated"
    MAX_TURNS = "max_turns"
    CONFIG = "config"
    SETUP = "setup"
    RUNNER = "runner"
    UNHANDLED = "unhandled"


class ToolAccess(StrEnum):
    """Controls which native tools the agent harness provides.

    RESTRICTED  — No shell or file writes (no Bash, Write, Edit). Default for most agents.
    UNRESTRICTED — Full native tool access.
    READ_ONLY   — Native tools minus file writes. Used by analysis agents like
                  the ops monitor.
    """

    RESTRICTED = "restricted"
    UNRESTRICTED = "unrestricted"
    READ_ONLY = "read_only"


class MarketType(StrEnum):
    STOCKS = "stocks"
    CRYPTO = "crypto"
    OPTIONS = "options"
    PREDICTION = "prediction"

    @property
    def is_always_on(self) -> bool:
        """True for markets without trading hours (crypto, prediction markets)."""
        return self in (MarketType.CRYPTO, MarketType.PREDICTION)

    @property
    def is_spot(self) -> bool:
        """True for fungible-unit spot markets (stocks/crypto) where a per-symbol
        notional is well-defined — one unit at one price."""
        return self in (MarketType.STOCKS, MarketType.CRYPTO)


class OptionType(StrEnum):
    CALL = "call"
    PUT = "put"


class FeedSource(StrEnum):
    """External content feeds the Tier-1 watcher can poll.

    Source of truth for ``FeedPollTrigger.feed`` and the ``FEED_POLLERS``
    registry keys — extending either without updating this enum is a
    type error.
    """

    TRUTH_SOCIAL = "truth_social"
    ALPACA_NEWS = "alpaca_news"
    KALSHI_RESOLUTION = "kalshi_resolution"
