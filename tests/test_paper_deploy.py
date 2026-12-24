"""The paper deployment's start guard and its experiment strategies."""

import importlib.util
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import pytest

from printer.core.strategy import load_strategy
from printer.mcp.auth import CANCEL, TRADE, filter_by_name, get_tool_spec
from printer.mcp.server import ALL_TOOLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAFE_ENV = {"TRADING_MODE": "paper", "PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE": "2141.40"}


def _guard() -> ModuleType:
    path = PROJECT_ROOT / "deploy" / "paper" / "paper-only-entrypoint.py"
    spec = importlib.util.spec_from_file_location("paper_only_entrypoint", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_guard_accepts_a_capped_paper_subscription_env() -> None:
    env = SAFE_ENV | {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-x", "ANTHROPIC_API_KEY": ""}
    assert _guard().refusal(env) is None


@pytest.mark.parametrize(
    "change",
    [
        {"TRADING_MODE": "live"},
        {"TRADING_MODE": ""},
        {"ANTHROPIC_API_KEY": "sk-ant-api"},
        {"OPENAI_API_KEY": "sk-x"},
        {"CUSTOM_OPENAI__AUTH_MODE": "api_key"},
        {"CUSTOM_OPENAI__API_KEY": "sk-x"},
        {"PORTFOLIO_RISK": "{}"},
        {"PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE": ""},
        {"PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE": "5000"},
        {"PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE": "NaN"},
    ],
)
def test_guard_refuses(change: dict[str, str]) -> None:
    assert _guard().refusal(SAFE_ENV | change) is not None


@pytest.mark.parametrize("name", ["research-desk", "research-desk-chatgpt", "news-forecast-v2"])
def test_research_sessions_get_no_order_tool(name: str) -> None:
    strategy = load_strategy(name)
    order_tools = [
        fn.__name__ for fn in ALL_TOOLS if get_tool_spec(fn).annotations in (TRADE, CANCEL)
    ]
    assert order_tools
    visible = filter_by_name(
        order_tools,
        env_default_disabled=[],
        env_disabled=[],
        additional_enabled=strategy.additional_enabled_tools,
        additional_disabled=strategy.additional_disabled_tools,
        only_these=strategy.only_these_tools,
    )
    assert visible == []
    assert strategy.risk is not None
    assert strategy.risk.max_exposure == Decimal(0)


@pytest.mark.parametrize("name", ["paper-etf", "paper-etf-chatgpt"])
def test_paper_sessions_stay_long_only_within_the_capital(name: str) -> None:
    strategy = load_strategy(name)
    assert strategy.capital_allocation == Decimal("2141.40")
    assert strategy.risk is not None
    assert strategy.risk.max_exposure == Decimal("2141.40")
    assert not strategy.risk.allow_short
