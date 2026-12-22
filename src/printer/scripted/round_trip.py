"""One paper round trip that checks a deployment: cancel a resting limit order, buy
on a signal, hold, close, and report the P&L in EUR.

Each cycle reads the session's own orders to decide the next step, so a restart
continues where it left off without repeating an order.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal

from pydantic import BaseModel, ConfigDict, Field

from printer.harnesses.models import CycleReport
from printer.mcp.responses import OrderSummary
from printer.scripted.base import Script, ScriptContext
from printer.support.utils import ensure_utc
from printer.trading.models import TERMINAL_ORDER_STATUSES


class RoundTripConfig(BaseModel):
    """Typed config for :class:`RoundTrip`."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    notional: Decimal = Field(gt=0)
    eur_usd: Decimal = Field(gt=0)
    sma_bars: int = Field(default=20, ge=2, le=200)
    hold_minutes: float = Field(default=15, ge=0)
    poll_seconds: float = Field(default=60, gt=0, le=3600)


class RoundTrip(Script):
    """Buy ``notional`` dollars of ``symbol`` once the last one-minute close is at or
    above its ``sma_bars`` average, and close after ``hold_minutes``."""

    def __init__(self, config: RoundTripConfig) -> None:
        self.cfg = config

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        page = await ctx.tools.get_orders(limit=200)
        orders = sorted(page.orders, key=lambda o: o.created_at)
        probe = next((o for o in orders if o.side == "buy" and o.order_type == "limit"), None)
        entry = next((o for o in orders if o.side == "buy" and o.order_type == "market"), None)

        if probe is None:
            return await self._place_probe(ctx)
        if probe.status not in TERMINAL_ORDER_STATUSES:
            await ctx.tools.cancel_order(order_id=probe.order_id)
            return self._poll(f"Cancel requested for limit order {probe.order_id}.")
        if probe.status != "canceled":
            return _halt(f"The limit probe ended {probe.status}, not canceled.")
        if entry is None:
            return await self._enter(ctx)
        return await self._exit(ctx, entry, [o for o in orders if o.side == "sell"])

    async def _place_probe(self, ctx: ScriptContext) -> CycleReport:
        bars = await ctx.tools.get_stock_bars(symbol=self.cfg.symbol, timeframe="1Day", limit=1)
        price = (bars.bars[-1].close / 2).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        order = await ctx.tools.place_stock_order(
            symbol=self.cfg.symbol, qty=1, side="buy", order_type="limit", limit_price=float(price)
        )
        return self._poll(f"Placed resting limit buy {order.id} at ${price} to test cancellation.")

    async def _enter(self, ctx: ScriptContext) -> CycleReport:
        clock = await ctx.tools.get_trading_clock()
        if not clock.is_open:
            return CycleReport(
                summary="Limit order canceled. Market closed; the entry waits for the open.",
                wake_at=clock.next_open.isoformat(),
            )
        bars = await ctx.tools.get_stock_bars(
            symbol=self.cfg.symbol, timeframe="1Min", limit=self.cfg.sma_bars
        )
        closes = [bar.close for bar in bars.bars]
        if len(closes) < self.cfg.sma_bars:
            return self._poll(f"Only {len(closes)} one-minute bars; waiting for more.")
        average = sum(closes, Decimal(0)) / len(closes)
        signal = f"close ${closes[-1]} vs {len(closes)}-bar average ${average:.2f}"
        if closes[-1] < average:
            return self._poll(f"No entry signal: {signal}.")
        order = await ctx.tools.place_stock_order(
            symbol=self.cfg.symbol,
            notional=float(self.cfg.notional),
            side="buy",
            thesis=f"Entry signal: {signal}",
        )
        return self._poll(f"Entry signal: {signal}. Placed market buy {order.id}.")

    async def _exit(
        self, ctx: ScriptContext, entry: OrderSummary, sells: list[OrderSummary]
    ) -> CycleReport:
        working = [o for o in (entry, *sells) if o.status not in TERMINAL_ORDER_STATUSES]
        if working:
            return self._poll(f"Waiting on {working[0].side} order {working[0].order_id}.")
        positions = (await ctx.tools.get_positions()).positions
        if not any(p.symbol == self.cfg.symbol for p in positions):
            if any(o.filled_qty > 0 for o in sells):
                return await self._report(ctx)
            if entry.filled_qty > 0:
                return self._poll("Entry filled; waiting for the position to be booked.")
            return _halt(f"The entry ended {entry.status} with nothing filled.")
        due = ensure_utc(entry.created_at) + timedelta(minutes=self.cfg.hold_minutes)
        if datetime.now(UTC) < due:
            return self._poll(f"Holding {self.cfg.symbol} until {due:%Y-%m-%d %H:%M} UTC.")
        clock = await ctx.tools.get_trading_clock()
        if not clock.is_open:
            return CycleReport(
                summary="Market closed; the exit waits for the open.",
                wake_at=clock.next_open.isoformat(),
            )
        closed = await ctx.tools.close_stock_position(symbol=self.cfg.symbol)
        return self._poll(f"Hold time reached. Placed closing sell {closed.order.id}.")

    async def _report(self, ctx: ScriptContext) -> CycleReport:
        account = (await ctx.tools.get_portfolio()).account
        rate = self.cfg.eur_usd
        # Equity is unknown while a held position has no quote.
        equity = "unknown" if account.equity is None else f"€{account.equity / rate:.2f}"
        return CycleReport(
            summary=f"Round trip complete. Realized P&L €{account.realized_pnl / rate:.4f} "
            f"(${account.realized_pnl}), equity {equity}, "
            f"at the fixed rate 1 EUR = {rate} USD.",
            wait_seconds=86400,
        )

    def _poll(self, summary: str) -> CycleReport:
        return CycleReport(summary=summary, wait_seconds=self.cfg.poll_seconds)


def _halt(reason: str) -> CycleReport:
    return CycleReport(summary=f"HALTED, no further orders: {reason}", wait_seconds=86400)
