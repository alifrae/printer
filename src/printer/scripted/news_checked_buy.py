"""A scheduled buy that a model can veto: deterministic code around one model call.

An example scripted strategy that hands one judgment to a model with ``run_agent``.
The code decides when to ask, what the model reads and what each answer does; the
model reads the period's news and answers one question in a fixed format.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from printer.harnesses.models import CycleReport
from printer.scripted.base import Script, ScriptContext
from printer.support.utils import ensure_utc


class NewsCheckedBuyConfig(BaseModel):
    """Typed config for :class:`NewsCheckedBuy`."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    amount: Decimal = Field(gt=0)
    interval_days: float = Field(gt=0)
    skip_if: str = Field(min_length=1)


# Sent to the model as the answer's JSON Schema, then used to read the answer back.
class NewsCheck(BaseModel):
    """Whether the news reports the condition."""

    model_config = ConfigDict(extra="forbid")

    skip: bool = Field(description="True only when an item clearly reports the condition.")
    reason: str = Field(description="One sentence: the item that does, or why none does.")


class NewsCheckedBuy(Script):
    """Buy ``amount`` dollars of ``symbol`` every ``interval_days`` unless a model finds,
    in the symbol's news from the last ``interval_days``, that ``skip_if`` happened. A
    failed, late or malformed answer buys: only a clear yes skips."""

    def __init__(self, config: NewsCheckedBuyConfig) -> None:
        self.cfg = config

    async def cycle(self, ctx: ScriptContext) -> CycleReport:
        now = datetime.now(UTC)
        last_check = await ctx.load_state("last_check")
        if last_check is not None:
            due = ensure_utc(last_check) + timedelta(days=self.cfg.interval_days)
            if now < due:
                return _report("No check this cycle.", due)

        clock = await ctx.tools.get_trading_clock()
        if not clock.is_open:
            return _report("Market closed; the check waits for the open.", clock.next_open)

        check = await self._check_news(ctx, since=now - timedelta(days=self.cfg.interval_days))
        # Recorded before the order: a failure after the broker took it must not buy again.
        await ctx.save_state("last_check", now.isoformat())
        due = now + timedelta(days=self.cfg.interval_days)
        if check is not None and check.skip:
            return _report(f"Skipped this {self.cfg.symbol} buy: {check.reason}", due)

        order = await ctx.tools.place_stock_order(
            symbol=self.cfg.symbol, notional=float(self.cfg.amount), side="buy"
        )
        why = check.reason if check is not None else "The news check got no answer."
        return _report(
            f"Bought ${self.cfg.amount} of {self.cfg.symbol}: order {order.id}, "
            f"{order.status}. {why}",
            due,
        )

    async def _check_news(self, ctx: ScriptContext, since: datetime) -> NewsCheck | None:
        news = await ctx.tools.get_stock_news(
            symbols=self.cfg.symbol, start=since.isoformat(), limit=50
        )
        items = "\n".join(
            f"- {a.created_at:%Y-%m-%d} {a.headline}: {a.summary}" for a in news.articles
        )
        result = await ctx.tools.try_run_agent(
            prompt=f"News about {self.cfg.symbol} since {since:%Y-%m-%d}:\n{items or '(none)'}"
            f"\n\nDoes any item report that {self.cfg.skip_if}? Answer from these items only.",
            tools=[],
            timeout_seconds=60,
            output_schema=NewsCheck.model_json_schema(),
        )
        if result is None or result.structured is None:
            return None
        return NewsCheck.model_validate(result.structured)


def _report(summary: str, wake: datetime) -> CycleReport:
    return CycleReport(
        summary=summary,
        next_cycle_plan=f"Next check is due {wake:%Y-%m-%d %H:%M} UTC.",
        wake_at=wake.isoformat(),
    )
