"""Metrics computation tests."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from printer.core.trade_replay import TradeJournal, replay_trades
from printer.tracking.metrics import (
    RoundTrip,
    compute_alpha,
    compute_portfolio_metrics,
    expectancy,
    fee_summary,
    format_alpha,
    format_recent_performance,
    max_drawdown,
    profit_factor,
    session_total_pnl,
    symbol_attribution,
    win_loss_profile,
    win_rate,
)
from printer.tracking.models import (
    FillEvent,
    OrderFee,
    OrderLog,
    PortfolioSnapshot,
    SettlementRecord,
)


def _make_order(
    symbol: str = "AAPL",
    side: str = "buy",
    qty: str = "10",
    filled_qty: str | None = None,
    filled_avg_price: str | None = None,
    status: str = "submitted",
    trade_id: str = "t1",
    offset_minutes: int = 0,
    total_fees: str = "0",
    session_id: str = "",
    spread_group_id: str | None = None,
) -> OrderLog:
    # Default filled_qty to qty for filled orders (matches real broker behavior)
    effective_filled_qty = Decimal("0")
    if filled_qty is not None:
        effective_filled_qty = Decimal(filled_qty)
    elif status == "filled" and filled_avg_price is not None:
        effective_filled_qty = Decimal(qty)
    return OrderLog(
        order_id=trade_id,
        cycle_id="r1",
        session_id=session_id,
        symbol=symbol,
        side=side,
        qty=Decimal(qty),
        filled_qty=effective_filled_qty,
        order_type="market",
        filled_avg_price=Decimal(filled_avg_price) if filled_avg_price else None,
        status=status,
        created_at=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=offset_minutes),
        total_fees=Decimal(total_fees),
        spread_group_id=spread_group_id,
    )


def _journal(*orders: OrderLog, settlements: tuple[SettlementRecord, ...] = ()) -> TradeJournal:
    """A journal booking one fill per filled order, at its fill (else placement)
    time; same-time fills apply in argument order, as rowid orders them."""
    fills = [
        FillEvent(
            id=f"fill-{o.order_id}",
            session_id=o.session_id,
            order_id=o.order_id,
            symbol=o.symbol,
            side=o.side,
            fill_qty=o.filled_qty,
            fill_price=o.filled_avg_price,
            total_filled_qty=o.filled_qty,
            total_qty=o.qty,
            timestamp=o.filled_at or o.created_at,
            fee=o.total_fees,
            fee_in_base=Decimal(0),
        )
        for o in orders
        if o.filled_qty and o.filled_avg_price is not None
    ]
    newest_first = sorted(orders, key=lambda o: o.created_at, reverse=True)
    return TradeJournal(newest_first, fills, list(settlements), [])


def _trips(*orders: OrderLog, settlements: tuple[SettlementRecord, ...] = ()) -> list[RoundTrip]:
    return replay_trades(_journal(*orders, settlements=settlements)).round_trips


def _actions(*orders: OrderLog) -> dict[str, str]:
    return replay_trades(_journal(*orders)).actions


def _snap(
    equity: Decimal,
    offset_hours: int = 0,
    total_pnl: Decimal = Decimal("0"),
    capital_allocation: Decimal | None = None,
    benchmark_symbol: str | None = None,
    benchmark_price: Decimal | None = None,
) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        id=f"s{offset_hours}",
        cycle_id="r1",
        timestamp=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=offset_hours),
        equity=equity,
        buying_power=Decimal("50000"),
        cash=Decimal("50000"),
        total_pnl=total_pnl,
        capital_allocation=capital_allocation,
        benchmark_symbol=benchmark_symbol,
        benchmark_price=benchmark_price,
    )


def _spy_path(*prices: str) -> list[PortfolioSnapshot]:
    """Hourly snapshots of a $10k book with no P&L while SPY trades at ``prices``."""
    return [
        _snap(
            Decimal("10000"),
            hour,
            capital_allocation=Decimal("10000"),
            benchmark_symbol="SPY",
            benchmark_price=Decimal(price),
        )
        for hour, price in enumerate(prices)
    ]


def _benchmark_return(snaps: list[PortfolioSnapshot]) -> Decimal:
    alpha = compute_alpha(snaps)
    assert alpha is not None
    return alpha.benchmark_return


class TestPortfolioMetrics:
    def test_empty_snapshots(self) -> None:
        m = compute_portfolio_metrics([])
        assert m.total_pnl == Decimal("0")

    def test_pnl_gain(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("101000"), 1, total_pnl=Decimal("1000")),
            _snap(Decimal("102500"), 2, total_pnl=Decimal("2500")),
        ]
        m = compute_portfolio_metrics(snaps)
        assert m.total_pnl == Decimal("2500")

    def test_pnl_drawdown(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("102000"), 1, total_pnl=Decimal("2000")),
            _snap(Decimal("99000"), 2, total_pnl=Decimal("-1000")),
            _snap(Decimal("101000"), 3, total_pnl=Decimal("1000")),
        ]
        m = compute_portfolio_metrics(snaps)
        assert m.total_pnl == Decimal("1000")

    def test_single_snapshot(self) -> None:
        m = compute_portfolio_metrics([_snap(Decimal("100000"))])
        assert m.total_pnl == Decimal("0")

    def test_flat_pnl(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0),
            _snap(Decimal("100000"), 1),
            _snap(Decimal("100000"), 2),
        ]
        m = compute_portfolio_metrics(snaps)
        assert m.total_pnl == Decimal("0")

    def test_baseline_anchors_pnl_to_session_start(self) -> None:
        """A capped window that lost the session start must not shrink P&L.

        Mirrors the prod bug: 10k+ snapshots, window holds only the newest N
        whose first row already carries most of the session's P&L.
        """
        window = [
            _snap(Decimal("10733"), 100, total_pnl=Decimal("733")),
            _snap(Decimal("10803"), 101, total_pnl=Decimal("803")),
        ]
        baseline = _snap(Decimal("10000"), 0, total_pnl=Decimal("0"))
        m = compute_portfolio_metrics(window, baseline=baseline)
        assert m.total_pnl == Decimal("803")
        # Without the baseline it degrades to the windowed delta.
        assert compute_portfolio_metrics(window).total_pnl == Decimal("70")

    def test_baseline_noop_when_window_reaches_session_start(self) -> None:
        snaps = [
            _snap(Decimal("10000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("10500"), 1, total_pnl=Decimal("500")),
        ]
        m = compute_portfolio_metrics(snaps, baseline=snaps[0])
        assert m.total_pnl == Decimal("500")

    def test_capital_addition_not_reported_as_pnl(self) -> None:
        """Bumping capital_allocation mid-session must not show up as gain."""
        snaps = [
            _snap(Decimal("10000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("10500"), 1, total_pnl=Decimal("500")),
            # User adds $10k: equity jumps 10500 → 20500 but PnL unchanged.
            _snap(Decimal("20500"), 2, total_pnl=Decimal("500")),
        ]
        m = compute_portfolio_metrics(snaps)
        assert m.total_pnl == Decimal("500")
        # Return base = current capital (post-add) = 20500 - 500 = 20000 → 2.5%.
        assert m.total_return == Decimal("0.025")

    def test_capital_addition_after_loss(self) -> None:
        """Capital injection after a loss preserves the negative PnL signal."""
        snaps = [
            _snap(Decimal("10000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("9000"), 1, total_pnl=Decimal("-1000")),
            _snap(Decimal("19000"), 2, total_pnl=Decimal("-1000")),
        ]
        m = compute_portfolio_metrics(snaps)
        assert m.total_pnl == Decimal("-1000")


class TestComputeAlpha:
    def test_no_snapshots_returns_none(self) -> None:
        assert compute_alpha([]) is None

    def test_single_snapshot_returns_none(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, benchmark_symbol="SPY", benchmark_price=Decimal("500"))
        ]
        assert compute_alpha(snaps) is None

    def test_no_benchmark_data_returns_none(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("101000"), 1, total_pnl=Decimal("1000")),
        ]
        assert compute_alpha(snaps) is None

    def test_an_unpriced_tail_leaves_alpha_unchanged(self) -> None:
        """A stopped flat book's later snapshot (here carrying a dividend credit)
        records its benchmark unpriced, so the alpha run ends where exposure did."""
        run = [
            _snap(Decimal("10000"), 0, Decimal("0"), Decimal("10000"), "SPY", Decimal("500")),
            _snap(Decimal("10200"), 1, Decimal("200"), Decimal("10000"), "SPY", Decimal("505")),
        ]
        credited = _snap(Decimal("10205"), 900, Decimal("205"), Decimal("10000"), "SPY", None)
        assert compute_alpha([*run, credited]) == compute_alpha(run)

    def test_positive_alpha(self) -> None:
        # Strategy +2%, SPY +1% → alpha = +1%
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10200"),
                1,
                total_pnl=Decimal("200"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("505"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert alpha.benchmark_symbol == "SPY"
        assert alpha.strategy_return == Decimal("0.02")
        assert alpha.benchmark_return == Decimal("0.01")
        assert alpha.alpha == Decimal("0.01")
        assert alpha.window_start == snaps[0].timestamp
        line = format_alpha(alpha)
        assert "Alpha vs SPY: +1.0%" in line
        assert "you +2.0%" in line
        assert f"since {snaps[0].timestamp.date().isoformat()}" in line

    def test_implausible_benchmark_segment_skipped(self) -> None:
        # A stored half-price print (one-sided-quote artifact) recovering to the
        # real price must not register as a +100% benchmark move.
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10000"),
                1,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("250"),  # halved artifact
            ),
            _snap(
                Decimal("10000"),
                2,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("505"),  # recovery
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        # Both defective segments (halving, then 2.02x) skipped; the curve
        # stays flat rather than swinging -50% then +100%.
        assert alpha.benchmark_return == Decimal("0")

    def test_negative_alpha(self) -> None:
        # Strategy -1%, SPY +1% → alpha = -2%
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("9900"),
                1,
                total_pnl=Decimal("-100"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("505"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert alpha.alpha == Decimal("-0.02")

    def test_capital_add_safe(self) -> None:
        # Capital injected mid-window must not show as alpha — no price move, no PnL.
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            # +$5k capital added, no actual PnL, benchmark also unchanged.
            _snap(
                Decimal("15000"),
                1,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert alpha.strategy_return == Decimal("0")
        assert alpha.benchmark_return == Decimal("0")
        assert alpha.alpha == Decimal("0")

    def test_symbol_change_keeps_latest_contiguous(self) -> None:
        # Older snapshots used QQQ; latest two use SPY → alpha computed on SPY only.
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                benchmark_symbol="QQQ",
                benchmark_price=Decimal("400"),
            ),
            _snap(
                Decimal("10100"),
                1,
                total_pnl=Decimal("100"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10200"),
                2,
                total_pnl=Decimal("200"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("510"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert alpha.benchmark_symbol == "SPY"
        # Strategy: (200-100)/(10100-100) = 100/10000 = 1%
        assert alpha.strategy_return == Decimal("0.01")
        # Benchmark: (510-500)/500 = 2%
        assert alpha.benchmark_return == Decimal("0.02")
        assert alpha.alpha == Decimal("-0.01")

    def test_benchmark_buys_on_capital_add(self) -> None:
        # $10k base makes $300 (SPY +10%), then +$10k injected (SPY flat), then $20k
        # base makes $400 (SPY +10%). The benchmark's $10k gains $1k on the first move,
        # the add buys $10k more, and its $21k rides the second.
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                capital_allocation=Decimal("10000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10300"),
                1,
                total_pnl=Decimal("300"),
                capital_allocation=Decimal("10000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("550"),
            ),
            # Capital add: +$10k. No new trading yet; SPY unchanged.
            _snap(
                Decimal("20300"),
                2,
                total_pnl=Decimal("300"),
                capital_allocation=Decimal("20000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("550"),
            ),
            # Strategy now runs $20k base; gains another $400.
            _snap(
                Decimal("20700"),
                3,
                total_pnl=Decimal("700"),
                capital_allocation=Decimal("20000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("605"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        # Strategy: $700 net over current $20k base = 3.5%.
        assert alpha.strategy_return == Decimal("0.035")
        assert (
            alpha.benchmark_return
            == (10000 * Decimal("0.10") + (20000 + 1000) * Decimal("0.10")) / 20000
        )
        assert alpha.alpha == Decimal("0.035") - Decimal("0.155")

    def test_benchmark_sells_on_withdrawal(self) -> None:
        # $10k base makes $1000 (SPY +4%), withdraw $5k (SPY flat), then loses $250 on
        # $5k (SPY +10%). The benchmark's $10k gains $400 on the first move, the
        # withdrawal sells $5k, and its $5.4k rides the last.
        snaps = [
            _snap(
                Decimal("10000"),
                0,
                total_pnl=Decimal("0"),
                capital_allocation=Decimal("10000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("11000"),
                1,
                total_pnl=Decimal("1000"),
                capital_allocation=Decimal("10000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("520"),
            ),
            # Withdraw $5k. Capital base drops to $5k; no new trading yet.
            _snap(
                Decimal("6000"),
                2,
                total_pnl=Decimal("1000"),
                capital_allocation=Decimal("5000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("520"),
            ),
            _snap(
                Decimal("5750"),
                3,
                total_pnl=Decimal("750"),
                capital_allocation=Decimal("5000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("572"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        # Strategy: $750 net over current $5k base = 15%.
        assert alpha.strategy_return == Decimal("0.15")
        assert (
            alpha.benchmark_return
            == (10000 * Decimal("0.04") + (5000 + 400) * Decimal("0.10")) / 5000
        )
        assert alpha.alpha == Decimal("0.15") - Decimal("0.188")

    def test_benchmark_path_back_to_its_start_returns_zero(self) -> None:
        assert _benchmark_return(_spy_path("100", "125", "100")) == 0

    def test_benchmark_return_is_the_same_at_any_snapshot_cadence(self) -> None:
        dense = _spy_path("100", "120", "90", "108", "135", "121")
        sparse = [dense[0], dense[2], dense[5]]
        ends = [dense[0], dense[5]]
        assert [_benchmark_return(run) for run in (dense, sparse, ends)] == [Decimal("0.21")] * 3

    def test_skipped_benchmark_segment_carries_the_holding(self) -> None:
        assert (
            _benchmark_return(_spy_path("100", "110", "55", "60.5"))
            == (10000 * Decimal("0.10") + 11000 * Decimal("0.10")) / 10000
        )

    def test_withdrawal_beyond_the_benchmark_value_empties_it(self) -> None:
        steps = [("10000", "100"), ("10000", "80"), ("1000", "80"), ("1000", "100")]
        snaps = [
            _snap(
                Decimal(capital),
                hour,
                capital_allocation=Decimal(capital),
                benchmark_symbol="SPY",
                benchmark_price=Decimal(price),
            )
            for hour, (capital, price) in enumerate(steps)
        ]
        assert _benchmark_return(snaps) == 10000 * Decimal("-0.20") / 1000

    def test_benchmark_restarts_where_an_allocation_is_set(self) -> None:
        def path(*allocations: Decimal | None) -> list[PortfolioSnapshot]:
            return [
                _snap(
                    Decimal("100000"),
                    hour,
                    capital_allocation=allocation,
                    benchmark_symbol="SPY",
                    benchmark_price=Decimal(price),
                )
                for hour, (allocation, price) in enumerate(
                    zip(allocations, ["100", "110", "110", "121"], strict=True)
                )
            ]

        flipped = path(None, None, Decimal("10000"), Decimal("10000"))
        alpha = compute_alpha(flipped)
        assert alpha is not None
        assert alpha.window_start == flipped[2].timestamp
        assert alpha.benchmark_return == Decimal("0.10")
        steady = path(*[Decimal("10000")] * 4)
        assert _benchmark_return(steady) == Decimal("0.21")

    def test_alpha_negative_after_seed_then_funding(self) -> None:
        # Regression: a tiny seed that earns a few dollars (a big % of the seed), then a
        # large funding, then a loss on the big base. Money-weighting must not let the
        # seed-era gain inflate alpha to positive when the funded book is down vs an up
        # benchmark.
        snaps = [
            _snap(
                Decimal("400"),
                0,
                total_pnl=Decimal("0"),
                capital_allocation=Decimal("400"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            # +$20 on the $400 seed (+5% of seed) while SPY barely moves.
            _snap(
                Decimal("420"),
                1,
                total_pnl=Decimal("20"),
                capital_allocation=Decimal("400"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("501"),
            ),
            # Funded to $8k; SPY unchanged at the moment of injection.
            _snap(
                Decimal("8020"),
                2,
                total_pnl=Decimal("20"),
                capital_allocation=Decimal("8000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("501"),
            ),
            # Loses on the $8k book while SPY rises 2%.
            _snap(
                Decimal("7920"),
                3,
                total_pnl=Decimal("-80"),
                capital_allocation=Decimal("8000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("511.02"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        # Strategy is down on the funded book; SPY is up → alpha must be negative.
        assert alpha.strategy_return < Decimal("0")
        assert alpha.benchmark_return > Decimal("0")
        assert alpha.alpha < Decimal("0")

    def test_uses_capital_allocation_over_equity_fallback(self) -> None:
        # When capital_allocation is set, it wins over equity - total_pnl.
        snaps = [
            _snap(
                Decimal("10000"),  # equity reflects mid-cycle state
                0,
                total_pnl=Decimal("0"),
                capital_allocation=Decimal("8000"),  # virtual base differs
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10160"),
                1,
                total_pnl=Decimal("160"),
                capital_allocation=Decimal("8000"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("505"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        # Strategy: 160 / 8000 = 2% (uses capital_allocation, not 10000).
        assert alpha.strategy_return == Decimal("0.02")
        assert alpha.benchmark_return == Decimal("0.01")

    def test_skips_snapshots_missing_price(self) -> None:
        # Pre-feature snapshot has no benchmark_price; alpha computed from later pair.
        snaps = [
            _snap(Decimal("10000"), 0, total_pnl=Decimal("0")),
            _snap(
                Decimal("10000"),
                1,
                total_pnl=Decimal("0"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("500"),
            ),
            _snap(
                Decimal("10100"),
                2,
                total_pnl=Decimal("100"),
                benchmark_symbol="SPY",
                benchmark_price=Decimal("505"),
            ),
        ]
        alpha = compute_alpha(snaps)
        assert alpha is not None
        assert alpha.strategy_return == Decimal("0.01")
        assert alpha.benchmark_return == Decimal("0.01")
        assert alpha.alpha == Decimal("0")


class TestMatchRoundTrips:
    def test_basic_long(self) -> None:
        """Buy then sell → one round trip."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].symbol == "AAPL"
        assert rts[0].qty == Decimal("100")
        assert rts[0].entry_price == Decimal("50")
        assert rts[0].exit_price == Decimal("55")
        assert rts[0].pnl == Decimal("500")
        assert rts[0].entry_order_id == "t1"
        assert rts[0].exit_order_id == "t2"
        assert rts[0].direction == "long"

    def test_spread_legs_merge_into_one_net_trip(self) -> None:
        """A 2-leg debit spread closed leg-by-leg is ONE trade, not a win + a loss."""
        orders = [
            _make_order(
                symbol="QQQ250620P00480000",
                side="buy",
                qty="1",
                filled_avg_price="2.40",
                status="filled",
                trade_id="long-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            _make_order(
                symbol="QQQ250620P00475000",
                side="sell",
                qty="1",
                filled_avg_price="1.90",
                status="filled",
                trade_id="short-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            # Exits are placed leg-by-leg with no spread_group_id.
            _make_order(
                symbol="QQQ250620P00480000",
                side="sell",
                qty="1",
                filled_avg_price="2.85",
                status="filled",
                trade_id="close-long",
                offset_minutes=60,
            ),
            _make_order(
                symbol="QQQ250620P00475000",
                side="buy",
                qty="1",
                filled_avg_price="1.60",
                status="filled",
                trade_id="close-short",
                offset_minutes=61,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        rt = rts[0]
        assert rt.direction == "spread"
        assert rt.symbol == "QQQ spread (2 legs)"
        # Long leg +0.45, short leg +0.30 → one net winner.
        assert rt.pnl == Decimal("0.75")
        # Net premium: debit positive (2.40 - 1.90 paid at entry).
        assert rt.entry_price == Decimal("0.50")
        assert rt.exit_price == Decimal("1.25")

    def test_spread_leg_closed_in_partial_fills_not_double_counted(self) -> None:
        """A leg closed across two fills contributes its premium once, qty-weighted."""
        orders = [
            _make_order(
                symbol="QQQ250620P00480000",
                side="buy",
                qty="2",
                filled_avg_price="1.00",
                status="filled",
                trade_id="long-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            _make_order(
                symbol="QQQ250620P00475000",
                side="sell",
                qty="2",
                filled_avg_price="0.50",
                status="filled",
                trade_id="short-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            _make_order(
                symbol="QQQ250620P00480000",
                side="sell",
                qty="1",
                filled_avg_price="1.20",
                status="filled",
                trade_id="close-long-1",
                offset_minutes=60,
            ),
            _make_order(
                symbol="QQQ250620P00480000",
                side="sell",
                qty="1",
                filled_avg_price="1.20",
                status="filled",
                trade_id="close-long-2",
                offset_minutes=61,
            ),
            _make_order(
                symbol="QQQ250620P00475000",
                side="buy",
                qty="2",
                filled_avg_price="0.40",
                status="filled",
                trade_id="close-short",
                offset_minutes=62,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        rt = rts[0]
        # Net debit 0.50/unit, not 1.50 (long leg's two trips must not double-count).
        assert rt.entry_price == Decimal("0.50")
        assert rt.exit_price == Decimal("0.80")
        assert rt.qty == Decimal("2")
        assert rt.pnl == Decimal("0.60")

    def test_spread_with_one_leg_closed_passes_through(self) -> None:
        """Only one leg realized → its trip survives unmerged (net-so-far)."""
        orders = [
            _make_order(
                symbol="QQQ250620P00480000",
                side="buy",
                qty="1",
                filled_avg_price="2.40",
                status="filled",
                trade_id="long-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            _make_order(
                symbol="QQQ250620P00475000",
                side="sell",
                qty="1",
                filled_avg_price="1.90",
                status="filled",
                trade_id="short-leg",
                offset_minutes=0,
                spread_group_id="sg1",
            ),
            _make_order(
                symbol="QQQ250620P00480000",
                side="sell",
                qty="1",
                filled_avg_price="2.85",
                status="filled",
                trade_id="close-long",
                offset_minutes=60,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].direction == "long"
        assert rts[0].pnl == Decimal("0.45")

    def test_partial_exits(self) -> None:
        """Buy 100, sell 60, sell 40 → two round trips."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="60",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="sell",
                qty="40",
                filled_avg_price="52",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 2
        assert rts[0].pnl == Decimal("60") * Decimal("5")  # 60 * (55-50) = 300
        assert rts[1].pnl == Decimal("40") * Decimal("2")  # 40 * (52-50) = 80

    def test_multiple_entries_fifo(self) -> None:
        """Buy 50@100, Buy 50@110, Sell 100@115 → FIFO matches first buy first."""
        orders = [
            _make_order(
                side="buy",
                qty="50",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="50",
                filled_avg_price="110",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="115",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 2
        assert rts[0].pnl == Decimal("50") * Decimal("15")  # 50 * (115-100) = 750
        assert rts[1].pnl == Decimal("50") * Decimal("5")  # 50 * (115-110) = 250

    def test_short_round_trip(self) -> None:
        """Sell first (short), then buy to cover."""
        orders = [
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].pnl == Decimal("500")  # 100 * (55-50)
        assert rts[0].entry_order_id == "t1"
        assert rts[0].exit_order_id == "t2"
        assert rts[0].direction == "short"

    def test_no_sells_no_round_trips(self) -> None:
        orders = [
            _make_order(
                side="buy", qty="100", filled_avg_price="50", status="filled", trade_id="t1"
            ),
        ]
        assert _trips(*orders) == []

    def test_unfilled_orders_ignored(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="submitted",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        # Buy is not filled, so no round trips (sell goes to short queue, unmatched)
        assert _trips(*orders) == []

    def test_multiple_symbols(self) -> None:
        orders = [
            _make_order(
                symbol="AAPL",
                side="buy",
                qty="10",
                filled_avg_price="150",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                symbol="GOOG",
                side="buy",
                qty="5",
                filled_avg_price="100",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                symbol="AAPL",
                side="sell",
                qty="10",
                filled_avg_price="160",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
            _make_order(
                symbol="GOOG",
                side="sell",
                qty="5",
                filled_avg_price="95",
                status="filled",
                trade_id="t4",
                offset_minutes=3,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 2
        aapl = next(r for r in rts if r.symbol == "AAPL")
        goog = next(r for r in rts if r.symbol == "GOOG")
        assert aapl.pnl == Decimal("100")  # 10 * (160-150)
        assert goog.pnl == Decimal("-25")  # 5 * (95-100)

    def test_partial_short_close(self) -> None:
        """Sell 100, buy 60 → one round trip, 40 remains in short queue."""
        orders = [
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="60",
                filled_avg_price="50",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].qty == Decimal("60")
        assert rts[0].pnl == Decimal("300")  # 60 * (55-50)

    def test_order_without_journaled_fill_opens_nothing(self) -> None:
        """A filled order with no fill in the journal never pairs."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price=None,
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        # The buy never filled in the journal; the sell opens a short, unmatched
        assert _trips(*orders) == []

    def test_partially_filled_then_canceled(self) -> None:
        """A buy order partially filled (30 of 100) then canceled is included."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_qty="30",
                filled_avg_price="50",
                status="canceled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="30",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].qty == Decimal("30")
        assert rts[0].pnl == Decimal("150")  # 30 * (55-50)

    def test_empty(self) -> None:
        assert _trips() == []


class TestRoundTripFees:
    def test_long_round_trip_net_of_fees(self) -> None:
        """Both legs' fees are subtracted from the round trip P&L."""
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
                total_fees="1.50",
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
                total_fees="1.60",
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        # gross 10*(55-50)=50, minus 1.50 + 1.60 fees
        assert rts[0].pnl == Decimal("46.90")

    def test_short_round_trip_net_of_fees(self) -> None:
        orders = [
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
                total_fees="1.10",
            ),
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
                total_fees="0.90",
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        # gross 10*(55-50)=50, minus 1.10 + 0.90 fees
        assert rts[0].pnl == Decimal("48.00")

    def test_no_fees_unchanged(self) -> None:
        """Orders without fees behave exactly as before (gross == net)."""
        orders = [
            _make_order(
                side="buy", qty="10", filled_avg_price="50", status="filled", trade_id="t1"
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert rts[0].pnl == Decimal("50")  # 10 * (55-50), no fee

    def test_partial_match_allocates_fee_proportionally(self) -> None:
        """A buy of 100 (fee 10) matched against a sell of 40 carries only 40% of its fee."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
                total_fees="10.00",
            ),
            _make_order(
                side="sell",
                qty="40",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
                total_fees="4.00",
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        # gross 40*(55-50)=200, minus buy share 10*(40/100)=4, minus sell fee 4
        assert rts[0].pnl == Decimal("192.00")

    def test_win_rate_flips_when_fees_make_trade_a_net_loss(self) -> None:
        """A gross-positive trade that's net-negative after fees counts as a loss."""
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50.00",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
                total_fees="3.00",
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="50.20",  # gross +2.00
                status="filled",
                trade_id="t2",
                offset_minutes=1,
                total_fees="3.00",  # fees 6.00 > gross 2.00 -> net -4.00
            ),
        ]
        rts = _trips(*orders)
        assert rts[0].pnl == Decimal("-4.000")
        assert win_rate(rts) == Decimal("0.0000")


class TestWinRate:
    def test_mixed(self) -> None:
        rts = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="45",
                status="filled",
                trade_id="t4",
                offset_minutes=3,
            ),
        ]
        round_trips = _trips(*rts)
        assert len(round_trips) == 2
        wr = win_rate(round_trips)
        assert wr == Decimal("0.5000")

    def test_empty(self) -> None:
        assert win_rate([]) is None


class TestProfitFactor:
    def test_mixed(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="120",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="90",
                status="filled",
                trade_id="t4",
                offset_minutes=3,
            ),
        ]
        rts = _trips(*orders)
        # Profit: 200, Loss: 100 → PF = 2.0
        pf = profit_factor(rts)
        assert pf == Decimal("2.00")

    def test_no_losses(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="110",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        rts = _trips(*orders)
        assert profit_factor(rts) is None  # No losses → undefined

    def test_empty(self) -> None:
        assert profit_factor([]) is None


class TestExpectancy:
    def test_mixed(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="120",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="90",
                status="filled",
                trade_id="t4",
                offset_minutes=3,
            ),
        ]
        rts = _trips(*orders)
        # (200 + -100) / 2 = 50
        exp = expectancy(rts)
        assert exp == Decimal("50.00")

    def test_empty(self) -> None:
        assert expectancy([]) is None


def _make_settlement(
    symbol: str = "TICKER:yes",
    qty: str = "10",
    avg_entry_price: str = "0.50",
    settlement_price: str = "1.00",
    offset_minutes: int = 0,
) -> SettlementRecord:
    return SettlementRecord(
        id=f"s-{offset_minutes}",
        session_id="sess-1",
        symbol=symbol,
        qty=Decimal(qty),
        avg_entry_price=Decimal(avg_entry_price),
        settlement_price=Decimal(settlement_price),
        pnl=Decimal(qty) * (Decimal(settlement_price) - Decimal(avg_entry_price)),
        settled_at=datetime(2025, 1, 1, tzinfo=UTC) + timedelta(minutes=offset_minutes),
    )


def _kalshi_buy(
    symbol: str = "TICKER:yes",
    qty: str = "10",
    price: str = "0.50",
    trade_id: str = "k1",
    total_fees: str = "0",
    offset_minutes: int = 0,
) -> OrderLog:
    return _make_order(
        symbol=symbol,
        qty=qty,
        filled_avg_price=price,
        status="filled",
        trade_id=trade_id,
        total_fees=total_fees,
        offset_minutes=offset_minutes,
    )


class TestSettlementRoundTrips:
    def test_basic_settlement(self) -> None:
        """A settlement closes the entry's lot at the settlement price."""
        rts = _trips(_kalshi_buy(), settlements=(_make_settlement(offset_minutes=5),))
        assert len(rts) == 1
        rt = rts[0]
        assert rt.symbol == "TICKER:yes"
        assert rt.qty == Decimal("10")
        assert rt.entry_price == Decimal("0.50")
        assert rt.exit_price == Decimal("1.00")
        assert rt.pnl == Decimal("5.00")  # 10 * (1.00 - 0.50)
        assert rt.entry_order_id == "k1"
        assert rt.settled
        assert rt.exit_order_id is None

    def test_settlement_loss(self) -> None:
        """NO contract bought, market settles YES → loss."""
        settle = _make_settlement(
            symbol="TICKER:no", qty="5", avg_entry_price="0.40", settlement_price="0.00"
        )
        rts = _trips(
            _kalshi_buy(symbol="TICKER:no", qty="5", price="0.40", offset_minutes=-1),
            settlements=(settle,),
        )
        assert rts[0].pnl == Decimal("-2.00")  # 5 * (0.00 - 0.40)

    def test_void_settlement(self) -> None:
        """Void market: settlement_price == avg_entry → zero P&L."""
        settle = _make_settlement(avg_entry_price="0.60", settlement_price="0.60", offset_minutes=5)
        rts = _trips(_kalshi_buy(price="0.60"), settlements=(settle,))
        assert rts[0].pnl == Decimal("0.00")

    def test_settlement_net_of_entry_fees(self) -> None:
        settle = _make_settlement(offset_minutes=5)
        rts = _trips(_kalshi_buy(total_fees="0.35"), settlements=(settle,))
        assert rts[0].pnl == Decimal("4.65")

    def test_settlement_with_no_open_lot_yields_nothing(self) -> None:
        assert _trips(settlements=(_make_settlement(),)) == []

    def test_closed_at_from_settled_at(self) -> None:
        """closed_at on the RoundTrip comes from settled_at."""
        rts = _trips(_kalshi_buy(), settlements=(_make_settlement(offset_minutes=42),))
        assert rts[0].closed_at == datetime(2025, 1, 1, minute=42, tzinfo=UTC)


class TestMixedSources:
    def test_combines_orders_and_settlements(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="110",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _kalshi_buy(qty="5", offset_minutes=2),
        ]
        settle = _make_settlement(qty="5", offset_minutes=10)
        rts = _trips(*orders, settlements=(settle,))
        assert len(rts) == 2  # 1 traded out + 1 settled
        assert [rt.settled for rt in rts] == [False, True]

    def test_metrics_over_mixed_sources(self) -> None:
        """Win rate, profit factor, expectancy work across both sources."""
        orders = [
            # Winning stock trade: +200
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="120",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
            # Losing prediction: -2.00
            _kalshi_buy(symbol="TICKER:no", qty="5", price="0.40", offset_minutes=2),
        ]
        settle = _make_settlement(
            symbol="TICKER:no",
            qty="5",
            avg_entry_price="0.40",
            settlement_price="0.00",
            offset_minutes=10,
        )
        rts = _trips(*orders, settlements=(settle,))
        assert len(rts) == 2

        wr = win_rate(rts)
        assert wr == Decimal("0.5000")  # 1 win, 1 loss

        pf = profit_factor(rts)
        assert pf == Decimal("100.00")  # 200 / 2.00

        exp = expectancy(rts)
        assert exp == Decimal("99.00")  # (200 + -2) / 2

    def test_empty(self) -> None:
        assert _trips() == []


class TestRoundTripClosedAt:
    def test_order_based_closed_at(self) -> None:
        """Order-based round trips close at the exit's fill."""
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="100",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="110",
                status="filled",
                trade_id="t2",
                offset_minutes=5,
            ),
        ]
        rts = _trips(*orders)
        assert len(rts) == 1
        assert rts[0].closed_at == datetime(2025, 1, 1, minute=5, tzinfo=UTC)

    def test_exit_fill_time_wins_over_placement(self) -> None:
        """A bracket exit leg is placed at entry but fills later — close at the fill."""
        filled = datetime(2025, 1, 9, tzinfo=UTC)
        orders = [
            _make_order(side="buy", filled_avg_price="100", status="filled", trade_id="t1"),
            _make_order(
                side="sell",
                filled_avg_price="110",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ).model_copy(update={"filled_at": filled}),
        ]
        [rt] = _trips(*orders)
        assert rt.closed_at == filled


class TestFormatRecentPerformance:
    def test_with_trips(self) -> None:
        line = format_recent_performance(30, Decimal("152.3"), [_trip(pnl="20"), _trip(pnl="-5")])
        assert line == (
            "Last 30 days — P&L: $+152.30 | Win Rate: 50% (2 round trips) | Avg P&L/Trade: $+7.50"
        )

    def test_no_trips(self) -> None:
        assert (
            format_recent_performance(30, Decimal("-88"), [])
            == "Last 30 days — P&L: $-88.00 | no closed trades"
        )

    def test_single_losing_trip(self) -> None:
        line = format_recent_performance(30, Decimal("-12.1"), [_trip(pnl="-12.1")])
        assert "Win Rate: 0% (1 round trip)" in line
        assert "Avg P&L/Trade: $-12.10" in line


class TestClassifyOrderActions:
    def test_long_open_and_close(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        assert _actions(*orders) == {"t1": "buy", "t2": "sell"}

    def test_short_open_and_cover(self) -> None:
        """Sell from flat opens a short; buying it back covers."""
        orders = [
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        assert _actions(*orders) == {"t1": "short", "t2": "cover"}

    def test_sell_within_long_is_not_short(self) -> None:
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="60",
                filled_avg_price="55",
                status="filled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        assert _actions(*orders)["t2"] == "sell"

    def test_zero_cross_sell_labeled_by_dominant(self) -> None:
        """A sell crossing through zero takes the majority portion's label."""
        short_dom = [  # buy 10, sell 30 -> close 10 + open 20 short -> short dominant
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="b",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="30",
                filled_avg_price="55",
                status="filled",
                trade_id="s",
                offset_minutes=1,
            ),
        ]
        assert _actions(*short_dom)["s"] == "short"
        sell_dom = [  # buy 10, sell 15 -> close 10 + open 5 short -> long-close dominant
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="b",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="15",
                filled_avg_price="55",
                status="filled",
                trade_id="s",
                offset_minutes=1,
            ),
        ]
        assert _actions(*sell_dom)["s"] == "sell"

    def test_zero_cross_buy_labeled_by_dominant(self) -> None:
        cover_dom = [  # short 10, buy 15 -> cover 10 + open 5 long -> cover dominant
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="s",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="15",
                filled_avg_price="50",
                status="filled",
                trade_id="b",
                offset_minutes=1,
            ),
        ]
        assert _actions(*cover_dom)["b"] == "cover"
        buy_dom = [  # short 10, buy 30 -> cover 10 + open 20 long -> buy dominant
            _make_order(
                side="sell",
                qty="10",
                filled_avg_price="55",
                status="filled",
                trade_id="s",
                offset_minutes=0,
            ),
            _make_order(
                side="buy",
                qty="30",
                filled_avg_price="50",
                status="filled",
                trade_id="b",
                offset_minutes=1,
            ),
        ]
        assert _actions(*buy_dom)["b"] == "buy"

    def test_non_equity_symbols_excluded(self) -> None:
        """Crypto/options/prediction can't short — their orders aren't classified."""
        orders = [
            _make_order(
                symbol="BTC/USD",
                side="sell",
                qty="1",
                filled_avg_price="50000",
                status="filled",
                trade_id="crypto",
                offset_minutes=0,
            ),
            _make_order(
                symbol="SPY250117C00600000",
                side="sell",
                qty="1",
                filled_avg_price="5",
                status="filled",
                trade_id="opt",
                offset_minutes=1,
            ),
            _make_order(
                symbol="KXTEST:yes",
                side="sell",
                qty="100",
                filled_avg_price="0.5",
                status="filled",
                trade_id="pred",
                offset_minutes=2,
            ),
        ]
        assert _actions(*orders) == {}

    def test_unfilled_order_does_not_advance_position(self) -> None:
        """A canceled sell (zero realized effect) reads as its plain side and leaves pos intact."""
        orders = [
            _make_order(
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_qty="0",
                status="canceled",
                trade_id="t2",
                offset_minutes=1,
            ),
            _make_order(
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="t3",
                offset_minutes=2,
            ),
        ]
        actions = _actions(*orders)
        # Had the canceled order advanced the position to flat, t3 would read "short".
        assert actions["t2"] == "sell"
        assert actions["t3"] == "sell"

    def test_partial_fill_closing_long_is_not_short(self) -> None:
        """A big sell that only fills enough to flatten a long reads 'sell', not 'short'.

        Labelling by intent (full qty) would wrongly call this a short; labelling by the
        realized (filled) effect keeps it a plain long-close.
        """
        orders = [
            _make_order(
                side="buy",
                qty="10",
                filled_avg_price="50",
                status="filled",
                trade_id="t1",
                offset_minutes=0,
            ),
            # Sell 100 limit, only 10 fill (exactly closing the +10 long), rest canceled.
            _make_order(
                side="sell",
                qty="100",
                filled_qty="10",
                filled_avg_price="55",
                status="canceled",
                trade_id="t2",
                offset_minutes=1,
            ),
        ]
        assert _actions(*orders)["t2"] == "sell"

    def test_partial_fill_opening_short_is_short(self) -> None:
        """A sell that partially fills from flat genuinely opens a short."""
        orders = [
            _make_order(
                side="sell",
                qty="100",
                filled_qty="40",
                filled_avg_price="55",
                status="partially_filled",
                trade_id="t1",
                offset_minutes=0,
            ),
        ]
        assert _actions(*orders)["t1"] == "short"

    def test_symbols_isolated(self) -> None:
        """A long in one symbol doesn't bleed into another's position."""
        orders = [
            _make_order(
                symbol="AAPL",
                side="buy",
                qty="100",
                filled_avg_price="50",
                status="filled",
                trade_id="a1",
                offset_minutes=0,
            ),
            _make_order(
                symbol="MSFT",
                side="sell",
                qty="100",
                filled_avg_price="55",
                status="filled",
                trade_id="m1",
                offset_minutes=1,
            ),
        ]
        actions = _actions(*orders)
        assert actions["a1"] == "buy"
        assert actions["m1"] == "short"  # flat in MSFT, not a close of the AAPL long

    def test_same_timestamp_follows_journal_order(self) -> None:
        """Same-instant fills apply in journal order, whatever the order ids."""
        sell = _make_order(
            side="sell", qty="100", filled_avg_price="55", status="filled", trade_id="z"
        )
        buy = _make_order(
            side="buy", qty="100", filled_avg_price="50", status="filled", trade_id="a"
        )
        assert _actions(sell, buy) == {"z": "short", "a": "cover"}
        assert _actions(buy, sell) == {"a": "buy", "z": "sell"}


def _trip(symbol: str = "AAPL", pnl: str = "10") -> RoundTrip:
    return RoundTrip(
        symbol=symbol,
        qty=Decimal("1"),
        entry_price=Decimal("100"),
        exit_price=Decimal("100") + Decimal(pnl),
        pnl=Decimal(pnl),
        closed_at=datetime(2025, 1, 1, tzinfo=UTC),
        entry_order_id="entry",
        exit_order_id="exit",
    )


class TestWinLossProfile:
    def test_empty_returns_none(self) -> None:
        assert win_loss_profile([]) is None

    def test_averages_and_largest_loss(self) -> None:
        rts = [_trip(pnl="30"), _trip(pnl="10"), _trip(pnl="-5"), _trip(pnl="-15")]
        profile = win_loss_profile(rts)
        assert profile is not None
        assert profile.avg_win == Decimal("20.00")
        assert profile.avg_loss == Decimal("10.00")
        assert profile.payoff_ratio == Decimal("2.00")
        assert profile.largest_loss == Decimal("-15.00")

    def test_no_losses_yields_no_payoff(self) -> None:
        profile = win_loss_profile([_trip(pnl="10")])
        assert profile is not None
        assert profile.payoff_ratio is None
        assert profile.largest_loss == Decimal("0")


class TestFeeSummary:
    def test_totals_and_drag(self) -> None:
        orders = [
            OrderFee("o1", "AAPL", Decimal("2"), None),
            OrderFee("o2", "AAPL", Decimal("3"), None),
        ]
        # Net realized 95 → gross 100 → 5% drag.
        fees = fee_summary(orders, [_trip(pnl="95")])
        assert fees.total_fees == Decimal("5.00")
        assert fees.drag_pct == Decimal("5.0")

    def test_no_drag_when_gross_nonpositive(self) -> None:
        fees = fee_summary([OrderFee("o1", "AAPL", Decimal("2"), None)], [_trip(pnl="-50")])
        assert fees.total_fees == Decimal("2.00")
        assert fees.drag_pct is None

    def test_a_replacement_counts_fees_past_those_it_opened_with(self) -> None:
        """The $0.25 it opened with are the replaced order's own."""
        orders = [
            OrderFee("s", "AAPL", Decimal("0.25"), None),
            OrderFee("s2", "AAPL", Decimal("0.62"), None, opening_fees=Decimal("0.25")),
        ]
        assert fee_summary(orders, []).total_fees == Decimal("0.62")


class TestSymbolAttribution:
    def test_sorted_by_magnitude_with_win_rates(self) -> None:
        rts = [
            _trip("AAPL", "10"),
            _trip("AAPL", "-30"),
            _trip("NVDA", "5"),
            _trip("NVDA", "5"),
        ]
        rows = symbol_attribution(rts)
        assert [r.symbol for r in rows] == ["AAPL", "NVDA"]
        aapl, nvda = rows
        assert aapl.pnl == Decimal("-20.00")
        assert aapl.trips == 2
        assert aapl.win_rate == Decimal("0.5")
        assert nvda.pnl == Decimal("10.00")
        assert nvda.win_rate == Decimal("1")


class TestMaxDrawdown:
    def test_deepest_decline_selected(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("110000"), 1, total_pnl=Decimal("10000")),
            _snap(Decimal("104000"), 2, total_pnl=Decimal("4000")),  # -6000 from peak
            _snap(Decimal("112000"), 3, total_pnl=Decimal("12000")),  # new peak
            _snap(Decimal("102000"), 4, total_pnl=Decimal("2000")),  # -10000 from peak
        ]
        dd = max_drawdown(snaps)
        assert dd is not None
        assert dd.drawdown == Decimal("10000.00")
        assert dd.peak_at == snaps[3].timestamp
        assert dd.trough_at == snaps[4].timestamp
        # 10000 / (trough capital 100000 + peak 12000) ≈ 8.9%
        assert dd.drawdown_pct == Decimal("8.9")

    def test_pct_restates_peak_at_trough_capital(self) -> None:
        """Capital added between peak and trough widens the base, matching the breaker."""
        snaps = [
            _snap(Decimal("10000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("10500"), 1, total_pnl=Decimal("500")),
            _snap(Decimal("19000"), 2, total_pnl=Decimal("-1000")),  # $10k added
        ]
        dd = max_drawdown(snaps)
        assert dd is not None
        # 1500 / (trough capital 20000 + peak 500)
        assert dd.drawdown_pct == Decimal("7.3")

    def test_monotonic_gains_return_none(self) -> None:
        snaps = [
            _snap(Decimal("100000"), 0, total_pnl=Decimal("0")),
            _snap(Decimal("101000"), 1, total_pnl=Decimal("1000")),
        ]
        assert max_drawdown(snaps) is None

    def test_fewer_than_two_snapshots_returns_none(self) -> None:
        assert max_drawdown([]) is None
        assert max_drawdown([_snap(Decimal("100000"), 0)]) is None


class TestSessionTotalPnl:
    _latest = _snap(Decimal("100120"), 16, total_pnl=Decimal("120"))

    def test_live_cumulative_when_priced(self) -> None:
        assert session_total_pnl(self._latest, Decimal("150")) == Decimal("150")

    def test_latest_snapshot_counts_from_zero(self) -> None:
        """Zero at birth, not the first snapshot's P&L, which a fill can precede."""
        assert session_total_pnl(self._latest, None) == Decimal("120")

    def test_no_snapshot_or_live_is_zero(self) -> None:
        assert session_total_pnl(None, None) == Decimal("0")
