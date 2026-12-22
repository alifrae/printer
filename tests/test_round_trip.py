from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from printer.core.strategy import load_strategy
from printer.mcp.responses import OrderSummary
from printer.scripted.round_trip import RoundTrip, RoundTripConfig

ROOT = Path(__file__).parents[1]
LONG_AGO = datetime.now(UTC) - timedelta(hours=1)


def _order(
    order_id: str,
    side: str,
    order_type: str,
    status: str,
    *,
    filled: str = "0",
    created: datetime = LONG_AGO,
) -> OrderSummary:
    return OrderSummary(
        order_id=order_id,
        client_order_id=order_id,
        symbol="SPY",
        side=side,
        order_type=order_type,
        qty=Decimal(1),
        filled_qty=Decimal(filled),
        status=status,
        created_at=created.isoformat(),
        updated_at=created.isoformat(),
    )


PROBE = _order("probe", "buy", "limit", "canceled")
ENTRY = _order("entry", "buy", "market", "filled", filled="0.27")


def _context(
    orders: list[OrderSummary],
    *,
    held: bool = False,
    closes: tuple[int, ...] = (700, 701),
    market_open: bool = True,
) -> MagicMock:
    tools = AsyncMock()
    tools.get_orders.return_value = SimpleNamespace(orders=orders)
    tools.get_positions.return_value = SimpleNamespace(
        positions=[SimpleNamespace(symbol="SPY")] if held else []
    )
    tools.get_trading_clock.return_value = SimpleNamespace(
        is_open=market_open, next_open=datetime.now(UTC) + timedelta(hours=1)
    )
    tools.get_stock_bars.return_value = SimpleNamespace(
        bars=[SimpleNamespace(close=Decimal(c)) for c in closes]
    )
    tools.place_stock_order.return_value = SimpleNamespace(id="new")
    tools.close_stock_position.return_value = SimpleNamespace(order=SimpleNamespace(id="sell"))
    tools.get_portfolio.return_value = SimpleNamespace(
        account=SimpleNamespace(realized_pnl=Decimal("1.0707"), equity=Decimal("2142.4707"))
    )
    ctx = MagicMock()
    ctx.tools = tools
    return ctx


def _script() -> RoundTrip:
    return RoundTrip(
        RoundTripConfig(symbol="SPY", notional=Decimal(200), eur_usd=Decimal("1.0707"), sma_bars=2)
    )


def _order_calls(ctx: MagicMock) -> int:
    return int(ctx.tools.place_stock_order.await_count + ctx.tools.close_stock_position.await_count)


async def test_first_cycle_places_a_far_limit_order() -> None:
    ctx = _context([])
    await _script().cycle(ctx)
    ctx.tools.place_stock_order.assert_awaited_once_with(
        symbol="SPY", qty=1, side="buy", order_type="limit", limit_price=350.5
    )


async def test_resting_probe_is_canceled_not_repeated() -> None:
    ctx = _context([_order("probe", "buy", "limit", "accepted")])
    await _script().cycle(ctx)
    ctx.tools.cancel_order.assert_awaited_once_with(order_id="probe")
    assert _order_calls(ctx) == 0


async def test_signal_places_one_market_buy() -> None:
    ctx = _context([PROBE])
    await _script().cycle(ctx)
    assert ctx.tools.place_stock_order.await_args.kwargs["notional"] == 200.0


@pytest.mark.parametrize(
    ("closes", "market_open"), [((701, 700), True), ((700, 701), False), ((700,), True)]
)
async def test_no_buy_without_signal_market_or_bars(
    closes: tuple[int, ...], market_open: bool
) -> None:
    ctx = _context([PROBE], closes=closes, market_open=market_open)
    await _script().cycle(ctx)
    assert _order_calls(ctx) == 0


@pytest.mark.parametrize(
    ("orders", "held"),
    [
        ([PROBE, _order("entry", "buy", "market", "pending_new")], False),
        ([PROBE, ENTRY], False),
        ([PROBE, ENTRY, _order("sell", "sell", "market", "new")], True),
        (
            [
                PROBE,
                _order(
                    "entry", "buy", "market", "filled", filled="0.27", created=datetime.now(UTC)
                ),
            ],
            True,
        ),
    ],
)
async def test_waits_without_ordering(orders: list[OrderSummary], held: bool) -> None:
    ctx = _context(orders, held=held)
    await _script().cycle(ctx)
    assert _order_calls(ctx) == 0


async def test_closes_after_the_hold() -> None:
    ctx = _context([PROBE, ENTRY], held=True)
    await _script().cycle(ctx)
    ctx.tools.close_stock_position.assert_awaited_once_with(symbol="SPY")


async def test_reports_in_eur_and_stays_done() -> None:
    sell = _order("sell", "sell", "market", "filled", filled="0.27")
    ctx = _context([PROBE, ENTRY, sell])
    report = await _script().cycle(ctx)
    assert "Realized P&L €1.0000" in report.summary
    assert _order_calls(ctx) == 0


async def test_unfilled_entry_halts() -> None:
    ctx = _context([PROBE, _order("entry", "buy", "market", "rejected")])
    report = await _script().cycle(ctx)
    assert report.summary.startswith("HALTED")
    assert _order_calls(ctx) == 0


def test_strategy_file_loads() -> None:
    strategy = load_strategy("paper-round-trip", strategies_dir=ROOT / "strategies")
    assert strategy.capital_allocation == Decimal("2141.40")
    assert not strategy.test
