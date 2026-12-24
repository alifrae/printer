"""Tests for the example NewsCheckedBuy script."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from printer.core.strategy import load_strategy
from printer.mcp.tools.notes import note_not_found_message
from printer.scripted.news_checked_buy import NewsCheck, NewsCheckedBuy, NewsCheckedBuyConfig
from printer.tracking.models import SCRIPT_STATE_KEY_PREFIX
from tests.helpers import FakeScriptMCP, FakeToolResult, script_context

_KEY = f"{SCRIPT_STATE_KEY_PREFIX}last_check"
_CONFIG = NewsCheckedBuyConfig(
    symbol="MSFT", amount=Decimal("100"), interval_days=7, skip_if="the company cut its dividend"
)


def _answer(structured: dict[str, Any] | None) -> dict[str, Any]:
    """A run_agent result: *structured* is None when the answer failed its schema."""
    return {
        "output_text": "",
        "structured": structured,
        "model": "test-model",
        "duration_ms": 1,
        "success": structured is not None,
        "error": "" if structured is not None else "No structured output produced",
    }


_GO = _answer({"skip": False, "reason": "No item reports a dividend cut."})
_SKIP = _answer({"skip": True, "reason": "The board cut the dividend."})
_INVALID = _answer(None)
_FAILED = FakeToolResult(text="run_agent needs a model sign-in", is_error=True)


def _mcp(
    run_agent: Any, *, last_check: datetime | None = None, is_open: bool = True
) -> FakeScriptMCP:
    mcp = FakeScriptMCP()
    if last_check is None:
        mcp.on("get_note", FakeToolResult(text=note_not_found_message(_KEY), is_error=True))
    else:
        mcp.on("get_note", {"key": _KEY, "content": json.dumps(last_check.isoformat())})
    now = datetime.now(UTC)
    mcp.on(
        "get_trading_clock",
        {
            "timestamp": now.isoformat(),
            "is_open": is_open,
            "next_open": (now + timedelta(hours=3)).isoformat(),
            "next_close": (now + timedelta(hours=5)).isoformat(),
        },
    )
    article = {
        "id": 1,
        "headline": "Board declares quarterly dividend",
        "source": "test",
        "summary": "Unchanged at $0.83 a share.",
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }
    mcp.on("get_stock_news", {"articles": [article]})
    mcp.on("run_agent", run_agent)
    mcp.on("save_note", {"status": "saved"})
    mcp.on(
        "place_stock_order",
        {
            "id": "ord-1",
            "symbol": "MSFT",
            "notional": "100",
            "filled_qty": "0",
            "side": "buy",
            "order_type": "market",
            "time_in_force": "day",
            "status": "accepted",
        },
    )
    return mcp


def _tools(mcp: FakeScriptMCP) -> list[str]:
    return [name for name, _ in mcp.calls]


def test_example_strategy_config_loads() -> None:
    strategy = load_strategy("example-news-checked-buy")
    assert strategy.resolved_script_class is NewsCheckedBuy
    assert strategy.config is not None
    assert strategy.config["interval_days"] == 7


async def test_asks_one_question_about_the_news_with_no_tools() -> None:
    mcp = _mcp(_GO)
    await NewsCheckedBuy(_CONFIG).cycle(script_context(mcp))

    calls = dict(mcp.calls)
    news = calls["get_stock_news"]
    assert (news["symbols"], news["limit"]) == ("MSFT", 50)
    since = datetime.now(UTC) - datetime.fromisoformat(news["start"])
    assert since == pytest.approx(timedelta(days=7), abs=timedelta(minutes=1))
    ask = calls["run_agent"]
    assert ask["tools"] == []
    assert ask["timeout_seconds"] == 60
    assert ask["output_schema"] == NewsCheck.model_json_schema()
    assert "Board declares quarterly dividend: Unchanged at $0.83 a share." in ask["prompt"]
    assert "Does any item report that the company cut its dividend?" in ask["prompt"]


@pytest.mark.parametrize(
    ("answer", "buys", "says"),
    [
        (_GO, True, "No item reports a dividend cut."),
        (_SKIP, False, "Skipped this MSFT buy: The board cut the dividend."),
        (_FAILED, True, "The news check got no answer."),
        (_INVALID, True, "The news check got no answer."),
    ],
    ids=["model-says-go", "model-says-skip", "call-fails", "answer-invalid"],
)
async def test_the_answer_decides_the_buy(answer: Any, buys: bool, says: str) -> None:
    mcp = _mcp(answer)
    report = await NewsCheckedBuy(_CONFIG).cycle(script_context(mcp))

    asked = ["get_note", "get_trading_clock", "get_stock_news", "run_agent", "save_note"]
    assert _tools(mcp) == asked + (["place_stock_order"] if buys else [])
    if buys:
        assert mcp.calls[-1][1] == {"symbol": "MSFT", "notional": 100.0, "side": "buy"}
        assert report.summary.startswith("Placed a $100 MSFT buy: order ord-1. ")
    checked = datetime.fromisoformat(json.loads(mcp.calls[4][1]["content"]))
    assert datetime.now(UTC) - checked < timedelta(minutes=1)
    assert datetime.fromisoformat(report.wake_at) == checked + timedelta(days=7)
    assert says in report.summary


async def test_waits_out_the_interval_without_asking() -> None:
    last_check = datetime.now(UTC) - timedelta(days=2)
    mcp = _mcp(_GO, last_check=last_check)
    report = await NewsCheckedBuy(_CONFIG).cycle(script_context(mcp))

    assert _tools(mcp) == ["get_note"]
    assert datetime.fromisoformat(report.wake_at) == last_check + timedelta(days=7)


async def test_due_check_waits_for_the_open() -> None:
    mcp = _mcp(_GO, last_check=datetime.now(UTC) - timedelta(days=8), is_open=False)
    report = await NewsCheckedBuy(_CONFIG).cycle(script_context(mcp))

    assert _tools(mcp) == ["get_note", "get_trading_clock"]
    next_open = datetime.fromisoformat(report.wake_at)
    assert next_open - datetime.now(UTC) == pytest.approx(
        timedelta(hours=3), abs=timedelta(seconds=5)
    )
