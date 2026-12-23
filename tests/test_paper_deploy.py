"""The paper deployment's start guard and its experiment strategies."""

import importlib.util
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from printer.core.strategy import load_strategy
from printer.mcp.auth import CANCEL, TRADE, filter_by_name, get_tool_spec
from printer.mcp.server import ALL_TOOLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAFE_ENV = {"TRADING_MODE": "paper", "PORTFOLIO_RISK__MAX_TOTAL_EXPOSURE": "2141.40"}


def _load(filename: str) -> ModuleType:
    path = PROJECT_ROOT / "deploy" / "paper" / filename
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _guard() -> ModuleType:
    return _load("paper-only-entrypoint.py")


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


@pytest.mark.parametrize("name", ["research-desk", "research-desk-chatgpt", "news-forecast"])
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


def _bars(closes: dict[str, list[float]], volume: float = 1e6) -> tuple[list[str], dict[str, Any]]:
    """Weekday bars from 2026-06-01, each opening at the close before."""
    weekdays = (date(2026, 6, 1) + timedelta(days=i) for i in range(90))
    days = [str(d) for d in weekdays if d.weekday() < 5][: len(closes["SPY"])]
    bars = {
        symbol: {
            day: {key: [series[max(0, i - 1)], series[i], volume] for key in ("raw", "all")}
            for i, day in enumerate(days)
        }
        for symbol, series in closes.items()
    }
    return days, bars


def test_forecasts_parse_and_keep_their_first_version() -> None:
    scorer = _load("score-forecasts.py")
    content = "AAA | 70 | up\n- BBB | 35% | down\nAAA | 20 | again\nCCC | 50 | none\nnoise"
    assert scorer.parse(content) == [("AAA", 70), ("BBB", 35)]
    rows = [
        ["s-forecast-1", "edited", "2026-07-01T14:00:00+00:00"],
        ["s-forecast-1", "first", "2026-07-01T12:00:00+00:00"],
    ]
    assert scorer.first_versions(rows) == [(datetime(2026, 7, 1, 12, tzinfo=UTC), "first")]


def test_forecasts_score_from_the_next_open_to_the_fifth_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scorer = _load("score-forecasts.py")
    monkeypatch.setattr(scorer, "FIRST_DAY", "2026-01-01")
    up, down = [100.0] * 25 + [104.0] * 10, [100.0] * 25 + [97.0] * 10
    days, bars = _bars({"SPY": [100.0] * 35, "UP": up, "DOWN": down, "CHEAP": [5.0] * 35})
    content = "UP | 80 | x\nDOWN | 30 | x\nCHEAP | 60 | x\nGONE | 60 | x"
    # 13:29 UTC is a minute before the open in New York's summer, 13:31 a minute after it.
    before = datetime.fromisoformat(f"{days[21]}T13:29:00+00:00")
    result = scorer.score([(before, content)], bars, "2027-01-01")
    assert result["skipped"] == 2
    assert [(x["day"], x["symbol"]) for x in result["done"]] == [
        (days[21], "UP"),
        (days[21], "DOWN"),
    ]
    assert [round(x["gross"], 6) for x in result["done"]] == [0.04, 0.03]
    after = scorer.score([(before + timedelta(minutes=2), content)], bars, "2027-01-01")
    assert after["done"][0]["day"] == days[22]
    monkeypatch.setattr(scorer, "FIRST_DAY", days[22])
    assert scorer.score([(before, content)], bars, "2027-01-01")["done"] == []
    monkeypatch.setattr(scorer, "FIRST_DAY", "2026-01-01")
    # The fifth session must have closed: on that day itself the forecast still runs.
    assert scorer.score([(before, content)], bars, days[25])["waiting"] == 4


def test_forecast_verdict_follows_the_fixed_rules() -> None:
    verdict = _load("score-forecasts.py").verdict
    assert verdict(39, 0.01, 0.01, 9.0, 0.01).startswith("too early")
    assert verdict(40, -0.001, -0.003, -1.0, 0.01) == "DROP"
    assert verdict(40, 0.01, 0.008, 3.1, 0.01) == "EDGE"
    assert verdict(60, 0.01, 0.008, 2.5, 0.01).startswith("continue")
    assert verdict(130, 0.01, 0.008, 2.5, 0.01) == "EDGE"
    assert verdict(130, 0.01, 0.008, 2.5, -0.01) == "DROP"
    assert verdict(130, 0.01, 0.008, 1.9, 0.01) == "DROP"


def test_forecast_scorer_prints_its_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scorer = _load("score-forecasts.py")
    monkeypatch.setattr(scorer, "FIRST_DAY", "2026-01-01")
    days, bars = _bars({"SPY": [100.0] * 35, "UP": [100.0] * 25 + [104.0] * 10})
    note = ["s-forecast-1", "UP | 80 | x", f"{days[21]}T12:00:00+00:00"]
    monkeypatch.setattr(scorer, "inside", lambda user, *_: [note] if user == "printer" else bars)
    scorer.main()
    out = capsys.readouterr().out
    assert "1 finished predictions on 1 days; 0 still running, 0 skipped" in out
    assert "mean after costs:         +3.80%" in out
    monkeypatch.setattr(scorer, "inside", lambda *_: [])
    scorer.main()
    assert capsys.readouterr().out == "No forecasts saved yet.\n"
