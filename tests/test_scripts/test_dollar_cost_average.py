"""Tests for the example DollarCostAverage script."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from printer.core.strategy import load_strategy
from printer.mcp.tools.notes import note_not_found_message
from printer.scripted.dollar_cost_average import DollarCostAverage, DollarCostAverageConfig
from printer.tracking.models import SCRIPT_STATE_KEY_PREFIX
from tests.helpers import FakeScriptMCP, FakeToolResult, script_context

_KEY = f"{SCRIPT_STATE_KEY_PREFIX}last_buy"
_CONFIG = DollarCostAverageConfig(symbol="SPY", amount=Decimal("100"), interval_days=1)


def _mcp(*, last_buy: datetime | None, is_open: bool = True) -> FakeScriptMCP:
    mcp = FakeScriptMCP()
    if last_buy is None:
        mcp.on("get_note", FakeToolResult(text=note_not_found_message(_KEY), is_error=True))
    else:
        mcp.on("get_note", {"key": _KEY, "content": json.dumps(last_buy.isoformat())})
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
    mcp.on(
        "place_stock_order",
        {
            "id": "ord-1",
            "symbol": "SPY",
            "notional": "100",
            "filled_qty": "0",
            "side": "buy",
            "order_type": "market",
            "time_in_force": "day",
            "status": "accepted",
        },
    )
    mcp.on("save_note", {"status": "saved"})
    return mcp


def _tools(mcp: FakeScriptMCP) -> list[str]:
    return [name for name, _ in mcp.calls]


def test_example_strategy_config_loads() -> None:
    strategy = load_strategy("example-dollar-cost-average")
    assert strategy.resolved_script_class is DollarCostAverage
    assert strategy.config == {"symbol": "SPY", "amount": 100, "interval_days": 7}


async def test_first_cycle_buys_and_records_the_buy() -> None:
    mcp = _mcp(last_buy=None)
    report = await DollarCostAverage(_CONFIG).cycle(script_context(mcp))

    assert _tools(mcp) == ["get_note", "get_trading_clock", "save_note", "place_stock_order"]
    assert mcp.calls[3][1] == {"symbol": "SPY", "notional": 100.0, "side": "buy"}
    bought = datetime.fromisoformat(json.loads(mcp.calls[2][1]["content"]))
    assert datetime.now(UTC) - bought < timedelta(minutes=1)
    assert datetime.fromisoformat(report.wake_at) == bought + timedelta(days=1)
    assert report.summary == "Placed a $100 SPY buy: order ord-1."


async def test_waits_out_the_interval_without_trading() -> None:
    last_buy = datetime.now(UTC) - timedelta(hours=6)
    mcp = _mcp(last_buy=last_buy)
    report = await DollarCostAverage(_CONFIG).cycle(script_context(mcp))

    assert _tools(mcp) == ["get_note"]
    assert datetime.fromisoformat(report.wake_at) == last_buy + timedelta(days=1)


async def test_due_buy_waits_for_the_open() -> None:
    mcp = _mcp(last_buy=datetime.now(UTC) - timedelta(days=2), is_open=False)
    report = await DollarCostAverage(_CONFIG).cycle(script_context(mcp))

    assert _tools(mcp) == ["get_note", "get_trading_clock"]
    next_open = datetime.fromisoformat(report.wake_at)
    assert next_open - datetime.now(UTC) == pytest.approx(
        timedelta(hours=3), abs=timedelta(seconds=5)
    )
