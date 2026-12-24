"""Representative cycle-prompt inputs for the prompt snapshot suite.

Each fixture is a full set of ``build_cycle_prompt`` arguments for one kind of
cycle — the states whose rendering an agent-visible change could shift. Values
are fixed so the rendered prompt is byte-stable under a pinned clock.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from printer.agents.sleep.watcher_spec import (
    AdvisorConsult,
    VetoedFire,
    WatcherSleepSummary,
    WatcherSpec,
    WatcherTriggerContext,
    WatchScriptSummary,
)
from printer.config import RiskLimits
from printer.harnesses.models import CycleReport
from printer.prompts.builder import (
    BookRisk,
    CycleArrival,
    LiveCycleState,
    MarketOverview,
    MemoryContext,
    PositionSleepSummary,
    PromptSection,
    SleepWindowContext,
    UnfinishedAttempts,
    UniverseEnrichment,
    UpcomingCatalysts,
)
from printer.tracking.models import AgentNote, FillEvent, MessageSource, OperatorMessage, OrderLog
from printer.trading.fundamentals import EarningsEvent, EconomicEvent
from printer.trading.macro import (
    DailyIndicator,
    FedFundsLevel,
    MacroSnapshot,
    MonthlyIndicator,
    WeeklyIndicator,
    YoyIndicator,
)
from printer.trading.market_structure import SymbolTechSnapshot
from printer.trading.models import (
    ActiveStock,
    Bar,
    MarketClock,
    MarketMover,
    MarketSession,
    MarketSnapshot,
    NewsArticle,
    OptionSnapshot,
    OptionType,
    OrderSide,
    Position,
    StrategyAccount,
    build_strategy_account,
    enrich_position,
)
from printer.trading.prediction import ContractSide, vbook_symbol
from printer.trading.technicals import BollingerBands, TechnicalSnapshot
from printer.trading.world_news import WorldHeadline

# A Tuesday mid-session: 11:30 ET.
NOW = datetime(2026, 9, 22, 15, 30, tzinfo=UTC)
SESSION_ID = "sess0fixture"


@dataclass(frozen=True)
class CycleFixture:
    name: str
    live: LiveCycleState
    kwargs: dict[str, Any] = field(default_factory=dict)
    performance_context: str = ""


def _d(value: str) -> Decimal:
    return Decimal(value)


# What a cycle passes for a session with no risk limits, on the default notes budget.
_NO_LIMITS = BookRisk(risk_limits=RiskLimits())
_MEMORY = MemoryContext(notes_budget_chars=40_000)


def _bar(symbol: str, close: str, *, days_ago: int = 0, open_: str | None = None) -> Bar:
    c = _d(close)
    o = _d(open_) if open_ is not None else c * _d("0.99")
    return Bar(
        symbol=symbol,
        timestamp=NOW.replace(hour=4, minute=0) - timedelta(days=days_ago),
        open=o,
        high=max(o, c) * _d("1.01"),
        low=min(o, c) * _d("0.99"),
        close=c,
        volume=_d("1250000"),
    )


def _snapshot(symbol: str, price: str, prev_close: str) -> MarketSnapshot:
    p = _d(price)
    return MarketSnapshot(
        symbol=symbol,
        latest_trade_price=p,
        latest_trade_timestamp=NOW - timedelta(seconds=20),
        bid_price=p - _d("0.02"),
        ask_price=p + _d("0.02"),
        latest_quote_timestamp=NOW - timedelta(seconds=5),
        daily_bar=_bar(symbol, price),
        previous_daily_bar=_bar(symbol, prev_close, days_ago=1),
    )


def _tech(symbol: str, price: float) -> SymbolTechSnapshot:
    def snap(tf: str, rsi: float, **mas: float | None) -> TechnicalSnapshot:
        return TechnicalSnapshot(
            symbol=symbol,
            timeframe=tf,
            price=Decimal(str(price)),
            sma_20=mas.get("sma_20"),
            sma_50=mas.get("sma_50"),
            sma_200=mas.get("sma_200"),
            ema_9=mas.get("ema_9"),
            ema_21=mas.get("ema_21"),
            rsi_14=rsi,
            macd_result=None,
            bbands=BollingerBands(upper=price * 1.03, middle=price, lower=price * 0.97)
            if tf == "1Hour"
            else None,
            atr_14=price * 0.02 if tf == "1Day" else None,
            avg_volume_20=None,
        )

    return SymbolTechSnapshot(
        symbol=symbol,
        price=Decimal(str(price)),
        fetched_at=NOW - timedelta(minutes=2),
        change_1d=0.004,
        change_1w=-0.018,
        change_1m=0.031,
        change_3m=0.12,
        high_52w=Decimal(str(round(price * 1.2, 2))),
        low_52w=Decimal(str(round(price * 0.7, 2))),
        rvol=1.3,
        tech_1h=snap("1Hour", 55.0, ema_21=price * 0.998),
        tech_1d=snap(
            "1Day",
            48.0,
            sma_20=price * 0.99,
            sma_50=price * 1.01,
            sma_200=price * 0.92,
            ema_9=price * 0.995,
            ema_21=price * 1.002,
        ),
        tech_1w=snap("1Week", 61.0, sma_20=price * 0.95),
    )


def _position(
    symbol: str,
    qty: str,
    entry: str,
    price: str | None,
    *,
    realized: str = "0",
    opened_days_ago: int = 6,
    **extra: Any,
) -> Position:
    q, e = _d(qty), _d(entry)
    position = Position(
        symbol=symbol,
        qty=q,
        side=OrderSide.BUY,
        avg_entry_price=e,
        cost_basis=q * e,
        realized_pnl=_d(realized),
        opened_at=NOW - timedelta(days=opened_days_ago),
        **extra,
    )
    return position if price is None else enrich_position(position, _d(price))


def _account(
    positions: list[Position], *, allocation: str = "10000", realized: str = "0"
) -> StrategyAccount:
    return build_strategy_account("fixture", positions, _d(realized), _d(allocation))


def _order(
    order_id: str,
    symbol: str,
    side: OrderSide,
    qty: str,
    *,
    status: str = "filled",
    order_type: str = "limit",
    limit: str | None = "100",
    filled_price: str | None = None,
    hours_ago: float = 3,
    thesis: str | None = None,
    invalidation: str | None = None,
) -> OrderLog:
    created = NOW - timedelta(hours=hours_ago)
    filled = status == "filled"
    return OrderLog(
        order_id=order_id,
        session_id=SESSION_ID,
        strategy_name="fixture",
        cycle_id="cyc_prev",
        symbol=symbol,
        side=side,
        qty=_d(qty),
        filled_qty=_d(qty if filled else "0"),
        filled_avg_price=_d(filled_price or limit or "100") if filled else None,
        status=status,
        created_at=created,
        updated_at=created + timedelta(minutes=2),
        order_type=order_type,
        limit_price=_d(limit) if limit is not None else None,
        time_in_force="day",
        thesis=thesis,
        invalidation=invalidation,
        filled_at=created + timedelta(minutes=2) if filled else None,
    )


def _clock(*, is_open: bool = True) -> MarketClock:
    return MarketClock(
        timestamp=NOW,
        is_open=is_open,
        next_open=datetime(2026, 9, 23, 13, 30, tzinfo=UTC),
        next_close=datetime(2026, 9, 22, 20, 0, tzinfo=UTC),
        session=MarketSession.REGULAR if is_open else MarketSession.CLOSED,
    )


def _notes() -> list[AgentNote]:
    return [
        AgentNote(
            session_id=SESSION_ID,
            key="thesis",
            content="Core AI book: NVDA, MSFT, AVGO. Add on pullbacks to the 20-day.",
            updated_at=NOW - timedelta(days=2),
        ),
        AgentNote(
            session_id=SESSION_ID,
            key="plan",
            content="Build to 70% invested over four weekly tranches; next tranche Thursday.",
            updated_at=NOW - timedelta(hours=20),
        ),
    ]


def _macro() -> MacroSnapshot:
    return MacroSnapshot(
        fetched_at=NOW - timedelta(hours=1),
        fed_funds=FedFundsLevel(
            value=_d("4.25"), last_change_date=datetime(2026, 7, 29, tzinfo=UTC)
        ),
        yield_2y=DailyIndicator(
            value=_d("3.92"), as_of=NOW - timedelta(days=1), value_1w_ago=_d("3.88")
        ),
        yield_10y=DailyIndicator(
            value=_d("4.21"),
            as_of=NOW - timedelta(days=1),
            value_1w_ago=_d("4.15"),
            value_1m_ago=_d("4.30"),
        ),
        spread_2s10s=DailyIndicator(value=_d("0.29"), as_of=NOW - timedelta(days=1)),
        vix=DailyIndicator(
            value=_d("17.4"), as_of=NOW - timedelta(days=1), value_1w_ago=_d("15.9")
        ),
        hy_oas=DailyIndicator(value=_d("3.10"), as_of=NOW - timedelta(days=1)),
        cpi_yoy=YoyIndicator(
            value=_d("2.9"), period=datetime(2026, 8, 1, tzinfo=UTC), prior_value=_d("3.0")
        ),
        unemployment=MonthlyIndicator(
            value=_d("4.3"), period=datetime(2026, 8, 1, tzinfo=UTC), prior_value=_d("4.2")
        ),
        jobless_claims=WeeklyIndicator(
            value=_d("228000"),
            period=datetime(2026, 9, 13, tzinfo=UTC),
            avg_4w=_d("231000"),
            prior_value=_d("233000"),
        ),
        oil_wti=DailyIndicator(value=_d("71.20"), as_of=NOW - timedelta(days=1)),
    )


def _overview() -> MarketOverview:
    return MarketOverview(
        index_snapshots=[
            _snapshot("SPY", "662.40", "659.10"),
            _snapshot("QQQ", "598.75", "592.30"),
        ],
        cross_asset_snapshots=[
            _snapshot("GLD", "338.10", "340.00"),
            _snapshot("UUP", "27.05", "27.00"),
        ],
        gainers=[
            MarketMover(
                symbol="SMCI", percent_change=_d("8.4"), change=_d("3.71"), price=_d("47.90")
            )
        ],
        losers=[
            MarketMover(
                symbol="NKE", percent_change=_d("-6.2"), change=_d("-5.10"), price=_d("77.15")
            )
        ],
        most_active=[ActiveStock(symbol="NVDA", volume=_d("210000000"), trade_count=1800000)],
    )


def _catalysts() -> UpcomingCatalysts:
    return UpcomingCatalysts(
        earnings=[
            EarningsEvent(
                date="2026-09-23",
                symbol="MU",
                eps_estimated=_d("2.85"),
                revenue_estimated=_d("11200000000"),
            )
        ],
        economic=[
            EconomicEvent(
                date="2026-09-24 12:30:00",
                country="US",
                event="GDP Growth Rate QoQ Final",
                previous=_d("3.3"),
                estimate=_d("3.1"),
                currency="USD",
                impact="High",
                unit="%",
            )
        ],
    )


def _news(symbol: str, headline: str, hours_ago: float) -> NewsArticle:
    at = NOW - timedelta(hours=hours_ago)
    return NewsArticle(
        id=int(hours_ago * 1000) + len(symbol),
        headline=headline,
        source="benzinga",
        summary="",
        created_at=at,
        updated_at=at,
        symbols=[symbol],
    )


def _sleep_window() -> SleepWindowContext:
    return SleepWindowContext(
        sleep_started_at=NOW - timedelta(hours=18),
        sleep_ended_at=NOW,
        sleep_duration_seconds=18 * 3600,
        capped=False,
        position_summaries=[
            PositionSleepSummary(
                symbol="NVDA",
                sleep_open=_d("176.10"),
                sleep_close=_d("179.40"),
                sleep_high=_d("180.20"),
                sleep_low=_d("175.60"),
                change=_d("0.0187"),
                volume=_d("95000000"),
            )
        ],
        index_summary=PositionSleepSummary(
            symbol="SPY",
            sleep_open=_d("659.10"),
            sleep_close=_d("662.40"),
            sleep_high=_d("663.00"),
            sleep_low=_d("657.90"),
            change=_d("0.0050"),
            volume=_d("41000000"),
        ),
        news_headlines=["NVDA: Nvidia unveils next-gen networking silicon"],
    )


def _previous_report() -> CycleReport:
    return CycleReport(
        summary="Added the second NVDA tranche on the pullback to the 20-day; held MSFT.",
        next_cycle_plan="Check fills, review AVGO into Thursday, keep 30% cash for the tranche.",
        wait_seconds=3600,
    )


def _stocks_full() -> CycleFixture:
    positions = [
        _position("NVDA", "20", "172.50", "179.40"),
        _position("MSFT", "8", "498.00", "491.20", opened_days_ago=14),
    ]
    live = LiveCycleState(
        account=_account(positions, realized="-42.18"),
        market_clock=_clock(),
        positions=positions,
        open_orders=[
            _order("o_open", "AVGO", OrderSide.BUY, "5", status="new", limit="330.00", hours_ago=1)
        ],
        notes=_notes(),
        previous_orders=[
            _order("o_prev", "NVDA", OrderSide.BUY, "10", limit="173.00", thesis="Second tranche")
        ],
        previous_report_at=NOW - timedelta(hours=18),
        session_orders=[
            _order("o_first", "NVDA", OrderSide.BUY, "10", limit="172.00", hours_ago=96),
            _order(
                "o_prev",
                "NVDA",
                OrderSide.BUY,
                "10",
                limit="173.00",
                invalidation="Daily close under the 50-day, or data-center guide cut",
            ),
            _order("o_msft", "MSFT", OrderSide.BUY, "8", limit="498.00", hours_ago=330),
        ],
        recent_fills=[
            FillEvent(
                id="f1",
                session_id=SESSION_ID,
                order_id="o_prev",
                symbol="NVDA",
                side=OrderSide.BUY,
                fill_qty=_d("10"),
                fill_price=_d("173.00"),
                total_filled_qty=_d("10"),
                total_qty=_d("10"),
                order_type="limit",
                limit_price=_d("173.00"),
                timestamp=NOW - timedelta(hours=17),
            )
        ],
        sleep_context=_sleep_window(),
        market_overview=_overview(),
        catalysts=_catalysts(),
        macro_snapshot=_macro(),
        world_headlines=[
            WorldHeadline(
                published_at=NOW - timedelta(hours=3),
                title="Fed officials signal patience on further cuts",
            ),
            WorldHeadline(
                published_at=NOW - timedelta(hours=7), title="Oil slips as OPEC+ weighs output hike"
            ),
        ],
        symbol_tech={
            "SPY": _tech("SPY", 662.40),
            "NVDA": _tech("NVDA", 179.40),
            "MSFT": _tech("MSFT", 491.20),
        },
        universe_enrichment=UniverseEnrichment(
            snapshots=[_snapshot("AVGO", "331.80", "328.40")],
            news=[_news("AVGO", "Broadcom lands new hyperscaler custom-chip order", 4)],
        ),
        operator_messages=[
            OperatorMessage(
                id="m1",
                session_id=SESSION_ID,
                message="Keep the core book; no need to trim into strength.",
                created_at=NOW - timedelta(hours=5),
            ),
            OperatorMessage(
                id="m2",
                session_id=SESSION_ID,
                message="A stock split for AVGO was applied to your book overnight.",
                created_at=NOW - timedelta(hours=9),
                source=MessageSource.SYSTEM,
            ),
        ],
    )
    return CycleFixture(
        name="stocks_full",
        live=live,
        performance_context=(
            "Round trips: 6 (4 wins, 2 losses) · Avg P&L/Trade: +$18.40\n"
            "Last 30 days: -$12.10 across 3 round trips"
        ),
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=57,
                session_started_at=NOW - timedelta(days=16),
            ),
            "risk": BookRisk(
                pending_sells_by_symbol={"MSFT": _d("2")},
                risk_limits=RiskLimits(
                    max_position_value=_d("4000"), max_exposure=_d("9000"), max_positions=6
                ),
                current_drawdown=_d("0.021"),
            ),
            "memory": MemoryContext(
                dream_journal=(
                    "Review (Sep 20): entries into strength lost money; "
                    "stage core adds on pullbacks."
                ),
                running_memory=(
                    "- Alpaca DAY limit orders expire at the close.\n- NVDA reacts to MU earnings."
                ),
                notes_budget_chars=40_000,
            ),
            "hook_output": "screen: 3 names within 2% of the 20-day (AVGO, AMD, MRVL)",
        },
    )


def _crypto() -> CycleFixture:
    positions = [
        _position("BTC/USD", "0.042718", "108250.00", "112400.00"),
        _position("ETH/USD", "1.25", "4210.00", "4105.50"),
    ]
    live = LiveCycleState(
        account=_account(positions, allocation="15000", realized="210.55"),
        market_clock=None,
        positions=positions,
        open_orders=[],
        notes=_notes()[:1],
        previous_report_at=NOW - timedelta(hours=2),
        session_orders=[],
        market_overview=MarketOverview(
            index_snapshots=[],
            cross_asset_snapshots=[
                _snapshot("BTC/USD", "112400.00", "110900.00"),
                _snapshot("ETH/USD", "4105.50", "4150.00"),
            ],
            gainers=[],
            losers=[],
            most_active=[],
        ),
        macro_snapshot=_macro(),
        world_headlines=[],
        symbol_tech={"BTC/USD": _tech("BTC/USD", 112400.0)},
    )
    return CycleFixture(
        name="crypto",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=212,
                session_started_at=NOW - timedelta(days=40),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _prediction() -> CycleFixture:
    positions = [
        _position(
            vbook_symbol("KXFEDDECISION-26OCT-H0", ContractSide.YES),
            "40",
            "0.62",
            "0.71",
            opened_days_ago=3,
            close_time=datetime(2026, 10, 28, 18, 0, tzinfo=UTC),
            expected_expiration_time=datetime(2026, 10, 28, 19, 0, tzinfo=UTC),
            can_close_early=True,
        )
    ]
    live = LiveCycleState(
        account=_account(positions, allocation="6090", realized="277.10"),
        market_clock=None,
        positions=positions,
        open_orders=[
            _order(
                "k1",
                vbook_symbol("KXCPI-26SEP-T3.0", ContractSide.YES),
                OrderSide.BUY,
                "25",
                status="resting",
                limit="0.44",
                hours_ago=2,
            )
        ],
        notes=[
            AgentNote(
                session_id=SESSION_ID,
                key="calibration",
                content="Fed hold priced at 71c; my estimate 78%.",
                updated_at=NOW - timedelta(days=1),
            )
        ],
        previous_report_at=NOW - timedelta(hours=1),
        session_orders=[],
    )
    return CycleFixture(
        name="prediction",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=571,
                session_started_at=NOW - timedelta(days=120),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _options() -> CycleFixture:
    occ = "SPY261016C00670000"
    positions = [_position(occ, "2", "840", "915", opened_days_ago=2)]
    live = LiveCycleState(
        account=_account(positions, allocation="5000"),
        market_clock=_clock(),
        positions=positions,
        open_orders=[],
        notes=[],
        session_orders=[],
        market_overview=_overview(),
        symbol_tech={"SPY": _tech("SPY", 662.40)},
        option_greeks={
            occ: OptionSnapshot(
                symbol=occ,
                underlying="SPY",
                expiry=date(2026, 10, 16),
                option_type=OptionType.CALL,
                strike=_d("670"),
                implied_volatility=_d("0.162"),
                delta=_d("0.41"),
                gamma=_d("0.012"),
                theta=_d("-0.31"),
                vega=_d("0.84"),
                bid_price=_d("9.10"),
                ask_price=_d("9.20"),
            )
        },
    )
    return CycleFixture(
        name="options",
        live=live,
        kwargs={
            "arrival": CycleArrival(cycle_number=9, session_started_at=NOW - timedelta(days=4)),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _new_session() -> CycleFixture:
    live = LiveCycleState(
        account=_account([]),
        market_clock=_clock(),
        positions=[],
        open_orders=[],
        notes=[],
        session_orders=[],
        market_overview=_overview(),
        catalysts=_catalysts(),
        macro_snapshot=_macro(),
        world_headlines=[],
    )
    return CycleFixture(
        name="new_session",
        live=live,
        kwargs={
            "arrival": CycleArrival(cycle_number=1, session_started_at=NOW - timedelta(minutes=1)),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _failed_sections() -> CycleFixture:
    # AMD's quote failed.
    positions = [
        _position("NVDA", "20", "172.50", "179.40"),
        _position("AMD", "15", "160.00", None),
    ]
    live = LiveCycleState(
        account=_account(positions),
        market_clock=None,
        positions=positions,
        open_orders=None,
        notes=_notes(),
        session_orders=None,
        recent_fills=[],
        unavailable_sections=frozenset(
            {
                PromptSection.SLEEP_WINDOW,
                PromptSection.MARKET_OVERVIEW,
                PromptSection.MACRO,
                PromptSection.HEADLINES,
                PromptSection.CATALYSTS,
            }
        ),
    )
    return CycleFixture(
        name="failed_sections",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                cycle_number=58,
                session_started_at=NOW - timedelta(days=16),
                unfinished=UnfinishedAttempts(
                    acted=2,
                    own_cause="timeout",
                    latest_acted_at=NOW - timedelta(minutes=50),
                    due_at=NOW - timedelta(hours=2),
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _late_start() -> CycleFixture:
    """Attempts rejected before any tool call, the last two hours past due: the
    sleep window runs from the report, beside the Late Start line."""
    positions = [_position("NVDA", "20", "172.50", "179.40")]
    report_at = NOW - timedelta(hours=3)
    live = LiveCycleState(
        account=_account(positions),
        market_clock=_clock(),
        positions=positions,
        open_orders=[],
        notes=_notes(),
        previous_report_at=report_at,
        session_orders=[],
        sleep_context=replace(
            _sleep_window(), sleep_started_at=report_at, sleep_duration_seconds=3 * 3600
        ),
        symbol_tech={"NVDA": _tech("NVDA", 179.40)},
    )
    return CycleFixture(
        name="late_start",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=61,
                session_started_at=NOW - timedelta(days=17),
                unfinished=UnfinishedAttempts(
                    acted=0,
                    own_cause=None,
                    latest_acted_at=None,
                    due_at=NOW - timedelta(hours=2),
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _partial_section(
    name: str,
    *,
    sleep_context: SleepWindowContext | None = None,
    catalysts: UpcomingCatalysts | None = None,
    unavailable_sections: frozenset[PromptSection] = frozenset(),
) -> CycleFixture:
    """A section whose fetch failed in part or whole, with little else around it."""
    positions = [_position("NVDA", "20", "172.50", "179.40")]
    live = LiveCycleState(
        account=_account(positions),
        positions=positions,
        open_orders=[],
        notes=[],
        session_orders=[],
        sleep_context=sleep_context,
        catalysts=catalysts,
        unavailable_sections=unavailable_sections,
    )
    return CycleFixture(
        name=name,
        live=live,
        kwargs={
            "arrival": CycleArrival(cycle_number=14, session_started_at=NOW - timedelta(days=3)),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _sleep_prices_unavailable() -> CycleFixture:
    """Every price fetch failed; the news that came back still shows."""
    return _partial_section(
        "sleep_prices_unavailable",
        sleep_context=replace(
            _sleep_window(), position_summaries=[], index_summary=None, prices_unavailable=True
        ),
    )


def _sleep_news_unavailable() -> CycleFixture:
    """Every news fetch failed; the moves still show."""
    return _partial_section(
        "sleep_news_unavailable",
        sleep_context=replace(_sleep_window(), news_headlines=[], news_unavailable=True),
    )


def _earnings_unavailable() -> CycleFixture:
    """The earnings calendar failed; the economic calendar still shows."""
    return _partial_section(
        "earnings_unavailable",
        catalysts=replace(_catalysts(), earnings=[], earnings_unavailable=True),
    )


def _universe_unavailable() -> CycleFixture:
    """The universe fetch failed: its section says so after the catalysts."""
    return _partial_section(
        "universe_unavailable",
        catalysts=_catalysts(),
        unavailable_sections=frozenset({PromptSection.UNIVERSE}),
    )


def _watcher_wake() -> CycleFixture:
    positions = [_position("NVDA", "20", "172.50", "168.10")]
    live = LiveCycleState(
        account=_account(positions),
        market_clock=_clock(),
        positions=positions,
        open_orders=[],
        notes=_notes(),
        previous_report_at=NOW - timedelta(minutes=40),
        session_orders=[],
        symbol_tech={"NVDA": _tech("NVDA", 168.10)},
    )
    return CycleFixture(
        name="watcher_wake",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=CycleReport(
                    summary="Holding NVDA through the print.",
                    next_cycle_plan="Wake on a break of 170.",
                    wait_seconds=7200,
                    watcher=WatcherSpec(
                        prompt="Wake if NVDA trades below 170",
                        symbols=["NVDA"],
                        baseline="NVDA 179.40",
                    ),
                ),
                cycle_number=59,
                session_started_at=NOW - timedelta(days=16),
                trigger_context=WatcherTriggerContext(
                    watcher_label="Wake if NVDA trades below 170",
                    trigger_reason="NVDA printed 168.10, below the 170 level.",
                    market_summary="NVDA 168.10 (-6.3% on the day), SPY 655.20",
                    triggered_at=NOW - timedelta(minutes=1),
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _resumed_quiet() -> CycleFixture:
    positions = [_position("MSFT", "8", "498.00", "491.20", opened_days_ago=14)]
    live = LiveCycleState(
        account=_account(positions),
        market_clock=_clock(is_open=False),
        positions=positions,
        open_orders=[],
        notes=_notes(),
        previous_report_at=NOW - timedelta(days=3),
        session_orders=[],
    )
    return CycleFixture(
        name="resumed_quiet",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=88,
                session_started_at=NOW - timedelta(days=30),
                resume_pause_seconds=3 * 24 * 3600,
                watcher_summary=WatcherSleepSummary(
                    check_count=12,
                    duration_seconds=7200,
                    symbols=["MSFT"],
                    error_count=1,
                    poll_seconds=600,
                    fast_path_watches=["MSFT mid below 480 (regular hours)", "any order fill"],
                    vetoed_fires=[
                        VetoedFire(
                            proposed="MSFT dipped 1%", override="Noise inside the day's range"
                        ),
                        VetoedFire(
                            proposed="Microsoft announces Azure price cuts",
                            override="Advisor unavailable — dropped without a check.",
                            unchecked=True,
                        ),
                    ],
                    consults=[
                        AdvisorConsult(
                            question="Does a single-source report of an Azure capacity pause"
                            " count as a capex cut?",
                            advice="One region, one source; not a capex cut. MSFT is flat.",
                            at=NOW - timedelta(hours=1, minutes=25),
                        )
                    ],
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _script_watch_report() -> CycleReport:
    return CycleReport(
        summary="Flat; waiting for SPY to close a 5-minute bar above 600.",
        next_cycle_plan="Buy the breakout if the close holds.",
        wait_seconds=10800,
        watcher=WatcherSpec(
            prompt="", symbols=[], baseline="", script="watch.py", script_seconds=60
        ),
    )


def _script_wake() -> CycleFixture:
    live = LiveCycleState(
        account=_account([]),
        market_clock=_clock(),
        positions=[],
        open_orders=[],
        notes=_notes(),
        previous_report_at=NOW - timedelta(minutes=25),
        session_orders=[],
    )
    return CycleFixture(
        name="script_wake",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_script_watch_report(),
                cycle_number=61,
                session_started_at=NOW - timedelta(days=16),
                trigger_context=WatcherTriggerContext(
                    watcher_label="watch.py",
                    trigger_reason="`watch.py` printed: WAKE: SPY 15:25 bar closed 601.20,"
                    " above 600",
                    market_summary="SPY 5m closes: 15:15 599.10, 15:20 599.80, 15:25 601.20\n"
                    "WAKE: SPY 15:25 bar closed 601.20, above 600",
                    triggered_at=NOW - timedelta(minutes=1),
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _script_quiet() -> CycleFixture:
    live = LiveCycleState(
        account=_account([]),
        market_clock=_clock(),
        positions=[],
        open_orders=[],
        notes=_notes(),
        previous_report_at=NOW - timedelta(hours=3),
        session_orders=[],
    )
    return CycleFixture(
        name="script_quiet",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_script_watch_report(),
                cycle_number=62,
                session_started_at=NOW - timedelta(days=16),
                watcher_summary=WatcherSleepSummary(
                    check_count=0,
                    duration_seconds=10800,
                    symbols=[],
                    prompt_watched=False,
                    script=WatchScriptSummary(
                        name="watch.py",
                        completed=145,
                        failed=2,
                        last_error="exited 1\nKeyError: 'bars'",
                        last_output="SPY 5m closes: 15:15 598.40, 15:20 598.90, 15:25 599.10\n"
                        "no close above 600",
                        last_output_at=NOW - timedelta(minutes=1),
                    ),
                ),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


def _held_restricted() -> CycleFixture:
    positions = [
        _position("ACME", "6", "231.00", "224.80"),
        _position("NVDA", "10", "172.50", "179.40"),
    ]
    live = LiveCycleState(
        account=_account(positions),
        market_clock=_clock(),
        positions=positions,
        open_orders=[],
        notes=[],
        session_orders=[],
    )
    return CycleFixture(
        name="held_restricted",
        live=live,
        kwargs={
            "arrival": CycleArrival(cycle_number=12, session_started_at=NOW - timedelta(days=2)),
            "risk": BookRisk(held_restricted=["ACME"], risk_limits=RiskLimits(max_positions=4)),
            "memory": _MEMORY,
        },
    )


def _multi_market() -> CycleFixture:
    positions = [
        _position("NVDA", "20", "172.50", "179.40"),
        _position("BTC/USD", "0.042718", "108250.00", "112400.00"),
    ]
    live = LiveCycleState(
        account=_account(positions, allocation="25000"),
        market_clock=_clock(),
        positions=positions,
        open_orders=[],
        notes=_notes(),
        session_orders=[],
        market_overview=_overview(),
        macro_snapshot=_macro(),
        symbol_tech={"NVDA": _tech("NVDA", 179.40), "BTC/USD": _tech("BTC/USD", 112400.0)},
    )
    return CycleFixture(
        name="multi_market",
        live=live,
        kwargs={
            "arrival": CycleArrival(
                previous_report=_previous_report(),
                cycle_number=30,
                session_started_at=NOW - timedelta(days=8),
            ),
            "risk": _NO_LIMITS,
            "memory": _MEMORY,
        },
    )


CYCLE_FIXTURES: tuple[Callable[[], CycleFixture], ...] = (
    _stocks_full,
    _crypto,
    _prediction,
    _options,
    _new_session,
    _failed_sections,
    _sleep_prices_unavailable,
    _sleep_news_unavailable,
    _earnings_unavailable,
    _universe_unavailable,
    _late_start,
    _watcher_wake,
    _resumed_quiet,
    _script_wake,
    _script_quiet,
    _held_restricted,
    _multi_market,
)
