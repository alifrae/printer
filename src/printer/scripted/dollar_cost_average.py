"""Dollar-cost averaging: buy a fixed dollar amount of one symbol on a fixed schedule.

An example scripted strategy: typed tool calls, state kept across cycles, and a
report that sets the next wake.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from printer.harnesses.models import CycleReport
from printer.scripted.base import Script, ScriptContext
from printer.support.utils import ensure_utc


class DollarCostAverageConfig(BaseModel):
    """Typed config for :class:`DollarCostAverage`."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    amount: Decimal = Field(gt=0)
    interval_days: float = Field(gt=0)


class DollarCostAverage(Script):
    """Buy ``amount`` dollars of ``symbol`` every ``interval_days``, at the next
    regular-session open when a buy comes due while the market is closed."""

    def __init__(self, config: DollarCostAverageConfig) -> None:
        self.cfg = config

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        now = datetime.now(UTC)
        last_buy = await ctx.load_state("last_buy")
        if last_buy is not None:
            due = ensure_utc(last_buy) + timedelta(days=self.cfg.interval_days)
            if now < due:
                return _wake_at(due, f"Next {self.cfg.symbol} buy is due {due:%Y-%m-%d %H:%M} UTC.")

        clock = await ctx.tools.get_trading_clock()
        if not clock.is_open:
            return _wake_at(clock.next_open, "Market closed; the buy waits for the open.")

        # Recorded first: a failure after the broker took the order must not buy again.
        await ctx.save_state("last_buy", now.isoformat())
        order = await ctx.tools.place_stock_order(
            symbol=self.cfg.symbol, notional=float(self.cfg.amount), side="buy"
        )
        due = now + timedelta(days=self.cfg.interval_days)
        return CycleReport(
            summary=f"Placed a ${self.cfg.amount} {self.cfg.symbol} buy: order {order.id}.",
            next_cycle_plan=f"Next buy is due {due:%Y-%m-%d %H:%M} UTC.",
            wake_at=due.isoformat(),
        )


def _wake_at(target: datetime, plan: str) -> CycleReport:
    return CycleReport(
        summary="No buy this cycle.", next_cycle_plan=plan, wake_at=target.isoformat()
    )
