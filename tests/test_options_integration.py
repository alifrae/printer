"""Integration tests for options trading wiring.

The CRITICAL test in this module is ``test_reconciliation_fill_applies_multiplier``:
v2 of the plan missed several record_fill call sites in the reconciliation paths,
which would have stored options fills in per-share dollars instead of premium
notional. This test catches that regression class.

Other coverage:
- Strategy YAML loads correctly for [options] and [stocks, options], rejects
  cross-broker [events, options].
- Direct vbook.record_fill multiplies for OCC symbols and leaves stocks alone.
- Snapshot parsing builds OptionSnapshot with Greeks/IV.
- Chain endpoint URL/params construction.
- build_system_rules renders for [options] (regression: missing _MARKET_PROMPTS entry).
- Premium-notional risk-check at the place_order_impl boundary.
- Long-only invariant: sell-to-open on options is rejected by existing risk.
- Adjusted-contract OCC symbols (e.g. AAPL7250117C00160000) parse correctly.
- Drift alert aggregation: N persistent drifts produce one alert.
- Mixed-market enrich filtering through OptionsServerState.
- Chain response embeds underlying spot price.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from printer.brokers.alpaca.data_common import parse_option_snapshot
from printer.brokers.alpaca.options_market_data import OptionsMarketDataClient
from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.strategy import Strategy
from printer.core.virtual_book import VirtualBook
from printer.prompts.system_rules import SystemRulesParams, build_system_rules
from printer.support.alerts import AlertEvent, AlertManager
from printer.support.types import AgentHarnessType, MarketType
from printer.support.utils import is_options_symbol, parse_occ
from printer.tracking.store import TrackingStore
from printer.trading.models import OptionSnapshot, OrderSide
from tests.helpers import NOTES_BUDGET, make_base_state_kwargs, make_ctx, make_settings

if TYPE_CHECKING:
    from printer.core.risk import RiskManager
    from printer.trading.models import Position

# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def vbook(tracking_store: TrackingStore) -> VirtualBook:
    return VirtualBook(tracking_store)


@pytest.fixture
async def options_md_client() -> AsyncIterator[OptionsMarketDataClient]:
    client = OptionsMarketDataClient(make_settings())
    try:
        yield client
    finally:
        await client.close()


# ── Strategy YAML ────────────────────────────────────────────────────────


class TestStrategyYaml:
    def test_options_without_stocks_rejected(self) -> None:
        # Options strategies must enable stocks alongside, for the underlying's quotes
        # and the market clock.
        with pytest.raises(ValidationError, match="must also enable stocks"):
            Strategy(
                name="opts",
                harness=AgentHarnessType.NOOP,
                markets=[MarketType.OPTIONS],
                strategy="long-only options",
            )

    def test_stocks_and_options_allowed(self) -> None:
        # Same broker (Alpaca), so the cross-broker check should pass.
        s = Strategy(
            name="mixed",
            harness=AgentHarnessType.NOOP,
            markets=[MarketType.STOCKS, MarketType.OPTIONS],
            strategy="trade both",
        )
        assert MarketType.STOCKS in s.market_types
        assert MarketType.OPTIONS in s.market_types

    def test_prediction_and_options_rejected(self) -> None:
        # Cross-broker (Kalshi vs Alpaca) — must raise.  Includes stocks so the
        # options-requires-stocks check passes and the cross-broker check fires.
        with pytest.raises(ValidationError, match="Markets span multiple brokers"):
            Strategy(
                name="bad",
                harness=AgentHarnessType.NOOP,
                markets=[MarketType.PREDICTION, MarketType.STOCKS, MarketType.OPTIONS],
                strategy="cross-broker",
            )

    def test_occ_in_allowed_symbols_rejected(self) -> None:
        # OCC strings in allowed_symbols/blocked_symbols silently never match
        # because RiskManager resolves OCC → underlying before allowlist lookup.
        # Reject at load with guidance.
        with pytest.raises(ValidationError, match="OCC option symbol"):
            Strategy(
                name="bad",
                harness=AgentHarnessType.NOOP,
                markets=[MarketType.STOCKS, MarketType.OPTIONS],
                strategy="bad allowlist",
                risk=RiskLimits(allowed_symbols=["SPY250127C00608000"]),
            )

    def test_occ_in_blocked_symbols_rejected(self) -> None:
        with pytest.raises(ValidationError, match="OCC option symbol"):
            Strategy(
                name="bad",
                harness=AgentHarnessType.NOOP,
                markets=[MarketType.STOCKS, MarketType.OPTIONS],
                strategy="bad blocklist",
                risk=RiskLimits(blocked_symbols=["AAPL241115P00187500"]),
            )

    def test_lowercase_occ_in_allowed_symbols_rejected(self) -> None:
        # Validator must catch the lowercase form too — RiskManager upper-cases
        # list members, so a lowercase OCC would otherwise slip through both
        # the validator AND the underlying-resolution check, never matching.
        with pytest.raises(ValidationError, match="OCC option symbol"):
            Strategy(
                name="bad",
                harness=AgentHarnessType.NOOP,
                markets=[MarketType.STOCKS, MarketType.OPTIONS],
                strategy="lowercase OCC",
                risk=RiskLimits(allowed_symbols=["spy250127c00608000"]),
            )


# ── Direct vbook fill multiplier ─────────────────────────────────────────


class TestVbookOptionsMultiplier:
    """Direct test of the vbook.record_fill multiplier wrap.

    This is the test that fails if anyone breaks the centralized multiplier
    in vbook.record_fill — every record_fill caller (place_order, cancel,
    and the 3 reconciliation paths) flows through the same internal wrap.
    """

    async def test_options_fill_records_premium_notional(self, vbook: VirtualBook) -> None:
        # Set up a buy order for 1 SPY call.
        occ = "SPY250127C00608000"
        await vbook.record_order(
            "ord-opt", "ptr-x-1", "sess-1", "strat1", occ, OrderSide.BUY, Decimal("1")
        )
        # Broker reports per-share premium of $1.50 — should land in vbook as $150.
        await vbook.record_fill("ord-opt", Decimal("1"), Decimal("1.50"))
        pos = await vbook.get_position("sess-1", occ)
        assert pos is not None
        assert pos.qty == Decimal("1")
        assert pos.avg_entry_price == Decimal("150")  # multiplier applied
        assert pos.cost_basis == Decimal("150")

    async def test_stock_fill_unchanged(self, vbook: VirtualBook) -> None:
        # Sanity check the inverse — stocks should NOT be multiplied.
        await vbook.record_order(
            "ord-stk", "ptr-x-2", "sess-1", "strat1", "AAPL", OrderSide.BUY, Decimal("10")
        )
        await vbook.record_fill("ord-stk", Decimal("10"), Decimal("180.50"))
        pos = await vbook.get_position("sess-1", "AAPL")
        assert pos is not None
        assert pos.qty == Decimal("10")
        assert pos.avg_entry_price == Decimal("180.50")
        assert pos.cost_basis == Decimal("1805.00")

    async def test_crypto_fill_unchanged(self, vbook: VirtualBook) -> None:
        await vbook.record_order(
            "ord-crypto",
            "ptr-x-3",
            "sess-1",
            "strat1",
            "BTC/USD",
            OrderSide.BUY,
            Decimal("0.5"),
        )
        await vbook.record_fill("ord-crypto", Decimal("0.5"), Decimal("50000"))
        pos = await vbook.get_position("sess-1", "BTC/USD")
        assert pos is not None
        assert pos.avg_entry_price == Decimal("50000")  # unchanged

    async def test_reconciliation_fill_applies_multiplier(self, vbook: VirtualBook) -> None:
        """CRITICAL: the same multiplier must apply to reconciliation fills.

        v2 of the plan only multiplied at place_order_impl, missing the
        three reconciliation-path callers in vbook.py. With the v3 fix
        (multiplier inside vbook.record_fill), reconciliation fills get the
        same treatment automatically.

        Simulates the path: vbook has a submitted options order that the
        agent's place_order_impl never saw the fill for (e.g. transient
        crash). Reconciliation later picks it up and calls vbook.record_fill
        with the broker's per-share price. The multiplier must apply.
        """
        occ = "AAPL241115P00187500"
        # Submit-time recording (no fill yet).
        await vbook.record_order(
            "ord-recon",
            "ptr-x-4",
            "sess-1",
            "strat1",
            occ,
            OrderSide.BUY,
            Decimal("2"),
        )
        # Reconciliation discovers the fill later, calls record_fill DIRECTLY
        # (mimicking reconcile_pending_orders / verify_replaced_order_fills /
        # reconcile_orphaned_orders) with the raw broker per-share price.
        await vbook.record_fill("ord-recon", Decimal("2"), Decimal("0.75"))
        pos = await vbook.get_position("sess-1", occ)
        assert pos is not None
        assert pos.qty == Decimal("2")
        # 0.75 * 100 = 75 per contract; cost_basis = 2 * 75 = 150.
        assert pos.avg_entry_price == Decimal("75")
        assert pos.cost_basis == Decimal("150")


# ── Options snapshot parsing ─────────────────────────────────────────────


class TestParseOptionSnapshot:
    def test_full_snapshot_with_greeks(self) -> None:
        # Realistic Alpaca chain-snapshot payload shape.
        data: dict[str, Any] = {
            "latestTrade": {
                "p": "1.55",
                "s": "10",
                "t": "2025-01-15T15:30:00Z",
            },
            "latestQuote": {
                "bp": "1.50",
                "ap": "1.60",
                "bs": "20",
                "as": "30",
                "t": "2025-01-15T15:30:01Z",
            },
            "impliedVolatility": "0.18",
            "greeks": {
                "delta": "0.45",
                "gamma": "0.012",
                "theta": "-0.08",
                "vega": "0.21",
            },
        }
        snap = parse_option_snapshot("SPY250127C00608000", data)
        assert isinstance(snap, OptionSnapshot)
        assert snap.symbol == "SPY250127C00608000"
        assert snap.underlying == "SPY"
        assert snap.option_type == "call"
        assert snap.strike == Decimal("608")
        assert snap.bid_price == Decimal("1.50")
        assert snap.ask_price == Decimal("1.60")
        assert snap.latest_trade_price == Decimal("1.55")
        assert snap.delta == Decimal("0.45")
        assert snap.gamma == Decimal("0.012")
        assert snap.theta == Decimal("-0.08")
        assert snap.vega == Decimal("0.21")
        assert snap.implied_volatility == Decimal("0.18")

    def test_snapshot_without_greeks(self) -> None:
        # The latest-quotes endpoint returns just bid/ask — no Greeks.
        data: dict[str, Any] = {
            "latestQuote": {
                "bp": "1.50",
                "ap": "1.60",
                "bs": "20",
                "as": "30",
                "t": "2025-01-15T15:30:01Z",
            },
        }
        snap = parse_option_snapshot("AAPL241115P00187500", data)
        assert snap.bid_price == Decimal("1.50")
        assert snap.delta is None
        assert snap.implied_volatility is None
        # Parsed contract metadata always present.
        assert snap.underlying == "AAPL"
        assert snap.strike == Decimal("187.5")
        assert snap.option_type == "put"

    def test_sparse_payload_returns_only_parsed_fields(self) -> None:
        # Empty payload — every quote/trade/Greek field absent.  The parser
        # should still populate the OCC-derived fields and leave the rest None.
        snap = parse_option_snapshot("SPY250127C00608000", {})
        assert snap.symbol == "SPY250127C00608000"
        assert snap.underlying == "SPY"
        assert snap.bid_price is None
        assert snap.ask_price is None
        assert snap.latest_trade_price is None
        assert snap.delta is None
        assert snap.implied_volatility is None


# ── OptionsMarketDataClient HTTP shape ──────────────────────────────────


class TestOptionsMarketDataClient:
    async def test_get_chain_url_and_params(
        self, options_md_client: OptionsMarketDataClient
    ) -> None:
        """Verify the chain endpoint is called with the right URL + filter params."""
        mock_get = AsyncMock(return_value={"snapshots": {}})
        # Patch the internal _get to capture the call.
        options_md_client._get = mock_get  # type: ignore[method-assign]

        await options_md_client.get_chain(
            "SPY",
            expiration_date="2025-01-27",
            option_type="call",
            strike_min=Decimal("600"),
            strike_max=Decimal("620"),
            limit=50,
        )
        mock_get.assert_awaited_once()
        path, kwargs = mock_get.call_args.args[0], mock_get.call_args.kwargs
        # Per-underlying chain endpoint.
        assert path == "/v1beta1/options/snapshots/SPY"
        params = kwargs["params"]
        assert params["expiration_date"] == "2025-01-27"
        assert params["type"] == "call"
        assert params["strike_price_gte"] == "600"
        assert params["strike_price_lte"] == "620"
        assert params["limit"] == 50

    async def test_get_chain_omits_unset_filters(
        self, options_md_client: OptionsMarketDataClient
    ) -> None:
        """Without filters, only ``limit`` reaches the chain endpoint — no None keys leak."""
        mock_get = AsyncMock(return_value={"snapshots": {}})
        options_md_client._get = mock_get  # type: ignore[method-assign]

        await options_md_client.get_chain("SPY")
        params = mock_get.call_args.kwargs["params"]
        assert params == {"limit": 100}

    async def test_get_chain_returns_option_snapshots(
        self, options_md_client: OptionsMarketDataClient
    ) -> None:
        # Two contracts, one with Greeks, one without — both should parse.
        mock_get = AsyncMock(
            return_value={
                "snapshots": {
                    "SPY250127C00608000": {
                        "latestQuote": {
                            "bp": "1.50",
                            "ap": "1.60",
                            "bs": "20",
                            "as": "30",
                            "t": "2025-01-15T15:30:01Z",
                        },
                        "impliedVolatility": "0.18",
                        "greeks": {"delta": "0.45"},
                    },
                    "SPY250127C00610000": {
                        "latestQuote": {
                            "bp": "1.20",
                            "ap": "1.30",
                            "bs": "10",
                            "as": "10",
                            "t": "2025-01-15T15:30:01Z",
                        },
                    },
                }
            }
        )
        options_md_client._get = mock_get  # type: ignore[method-assign]
        chain = await options_md_client.get_chain("SPY")
        assert len(chain) == 2
        assert all(isinstance(c, OptionSnapshot) for c in chain)
        assert chain[0].underlying == "SPY"
        assert chain[0].strike in {Decimal("608"), Decimal("610")}


# ── Tool gating ──────────────────────────────────────────────────────────


class TestToolModuleStructure:
    def test_options_tools_export(self) -> None:
        from printer.mcp.tools.market.options import OPTIONS_TOOLS

        names = {fn.__name__ for fn in OPTIONS_TOOLS}
        assert names == {
            "place_option_order",
            "place_option_spread",
            "replace_option_order",
            "close_option_position",
            "get_option_position",
            "get_option_chain",
            "get_option_snapshot",
            "get_option_bars",
        }

    def test_all_options_tools_tagged_with_options_market(self) -> None:
        from printer.mcp.auth import get_tool_spec
        from printer.mcp.tools.market.options import OPTIONS_TOOLS

        for fn in OPTIONS_TOOLS:
            spec = get_tool_spec(fn)
            assert spec.market == MarketType.OPTIONS, (
                f"Tool {fn.__name__} should be market-tagged OPTIONS, got {spec.market}"
            )


# ── T1: build_system_rules with OPTIONS ───────────────────────────────────


class TestSystemRulesForOptions:
    def test_renders_for_options_only(self) -> None:
        """Regression: _MARKET_PROMPTS missing OPTIONS would KeyError every cycle."""
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="long-only options strategy",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.OPTIONS}),
            )
        )
        assert "options" in rules.lower()
        assert "long-only options strategy" in rules

    def test_renders_for_stocks_and_options(self) -> None:
        """Mixed-market strategy combines both rule sets."""
        rules = build_system_rules(
            SystemRulesParams(
                notes_budget=NOTES_BUDGET,
                strategy_text="mixed strategy",
                risk_limits=RiskLimits(),
                markets=frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
            )
        )
        assert "options" in rules.lower()
        assert "stock" in rules.lower()


# ── T4: Adjusted-contract OCC parsing ─────────────────────────────────────


class TestAdjustedOcc:
    def test_adjusted_root_with_digit_parses(self) -> None:
        """Post-split adjusted contracts (root with trailing digit) must parse.

        AAPL7250117C00160000 = AAPL7 root, 2025-01-17, Call, $160 strike.
        """
        assert is_options_symbol("AAPL7250117C00160000")
        underlying, _expiry, opt_type, strike = parse_occ("AAPL7250117C00160000")
        assert underlying == "AAPL7"
        assert opt_type == "call"
        assert strike == Decimal("160")

    def test_adjusted_root_classifies_as_options(self) -> None:
        from printer.brokers import classify_symbol

        assert classify_symbol("AAPL7250117C00160000") == MarketType.OPTIONS


# ── T5: Drift alert aggregation ───────────────────────────────────────────


@pytest.mark.usefixtures("drift_clock")
class TestDriftAlertAggregation:
    """Drives the real ``_reconcile_alpaca_drift`` to verify per-symbol drift
    alerts are aggregated into a single ``send_nowait`` call.

    Without aggregation, the alert manager's per-(event,session_id) cooldown
    would collapse all but the first drift alert in a cycle.
    """

    async def test_real_reconcile_drift_aggregates_options_alerts(self, vbook: VirtualBook) -> None:
        import structlog

        from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift
        from printer.config import Settings
        from printer.trading.models import BrokerPosition, OrderSide

        # Two OCC contracts the broker reports holding, but the vbook has
        # zero positions for both — drift = +1 each.
        broker_positions = [
            BrokerPosition(
                symbol="SPY250127C00608000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                market_value=Decimal("150"),
                cost_basis=Decimal("150"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("1.50"),
                avg_entry_price=Decimal("1.50"),
            ),
            BrokerPosition(
                symbol="QQQ250127P00400000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                market_value=Decimal("75"),
                cost_basis=Decimal("75"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("0.75"),
                avg_entry_price=Decimal("0.75"),
            ),
        ]

        broker = MagicMock()
        broker.get_positions = AsyncMock(return_value=broker_positions)

        # Seed previous-drift state first seen long ago, so this pass finds
        # the same drift still held (== persistent).
        long_ago = datetime(2026, 1, 1, tzinfo=UTC)
        vbook._previous_drifts["alpaca"] = {
            "SPY250127C00608000": (Decimal("1"), long_ago),
            "QQQ250127P00400000": (Decimal("1"), long_ago),
        }
        # vbook.reconcile builds drifts from broker_positions vs vbook positions:
        # with vbook empty + broker qty=1, drift=+1 each, virtual_sum_qty=ZERO —
        # both conditions for track_persistent_drifts to treat them as persistent.

        manager = MagicMock(spec=AlertManager)
        settings = MagicMock(spec=Settings)
        log = structlog.get_logger().bind(component="test")

        await _reconcile_alpaca_drift(
            vbook,
            broker,
            settings,
            log,
            alert_manager=manager,
        )

        # Exactly one alert call, body contains both OCC symbols, title shows count.
        assert manager.send_nowait.call_count == 1
        call = manager.send_nowait.call_args
        assert call.args[0] == AlertEvent.POSITION_DRIFT_DETECTED
        assert "2 symbol" in call.args[1]  # title shows count
        body = call.args[2]
        assert "SPY250127C00608000" in body
        assert "QQQ250127P00400000" in body

    async def test_persistent_drift_alerts_without_log_spam(self, vbook: VirtualBook) -> None:
        """Persistent drift alerts every pass (AlertManager cooldown throttles
        delivery) and the phase emits no per-pass drift warning of its own —
        vbook.reconcile's deduped position_drift log is the only log source."""
        from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift
        from printer.config import Settings
        from printer.trading.models import BrokerPosition, OrderSide

        broker_positions = [
            BrokerPosition(
                symbol="SPY250127C00608000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                market_value=Decimal("150"),
                cost_basis=Decimal("150"),
                unrealized_pnl=Decimal("0"),
                current_price=Decimal("1.50"),
                avg_entry_price=Decimal("1.50"),
            ),
        ]
        broker = MagicMock()
        broker.get_positions = AsyncMock(return_value=broker_positions)
        vbook._previous_drifts["alpaca"] = {
            "SPY250127C00608000": (Decimal("1"), datetime(2026, 1, 1, tzinfo=UTC))
        }

        settings = MagicMock(spec=Settings)

        warned: list[str] = []
        log = MagicMock()
        log.warning.side_effect = lambda event, **_kw: warned.append(event)

        manager = MagicMock(spec=AlertManager)
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        assert manager.send_nowait.call_count == 1
        assert manager.send_nowait.call_args.args[0] == AlertEvent.POSITION_DRIFT_DETECTED
        # The old per-pass warnings are gone from this layer entirely.
        assert "position_drift_detected" not in warned
        assert "options_drift_persistent" not in warned

        # Still-persistent drift alerts again next pass (cooldown throttles).
        await _reconcile_alpaca_drift(vbook, broker, settings, log, alert_manager=manager)
        assert manager.send_nowait.call_count == 2


# ── T2: Premium-notional risk check at place_order_impl boundary ──────────


class TestPremiumNotionalRiskCheck:
    """Verifies the position_unit_price wrap in place_order_impl multiplies the
    price estimate by 100 for options before the risk check runs.

    Tests the math directly: build an OrderRequest, run RiskManager.check_order
    with a price already multiplied by position_unit_price, and verify the
    rejection threshold matches the multiplied notional.
    """

    def test_max_order_value_uses_premium_notional(self) -> None:
        from printer.core.risk import RejectionKind, RiskManager
        from printer.trading.models import OrderRequest, OrderSide

        limits = RiskLimits(max_order_value=Decimal("500"))
        risk = RiskManager(limits, PortfolioRiskLimits())
        # 4 contracts at $1.50 per-share quote: RiskManager applies the 100x
        # multiplier internally → $600 premium notional > $500 cap → rejection.
        order = OrderRequest(
            symbol="SPY250127C00608000",
            qty=Decimal("4"),
            side=OrderSide.BUY,
        )
        result = risk.check_order(order, virtual_positions=[], quote=Decimal("1.50"))
        assert not result.passed
        assert result.rejection_kind == RejectionKind.MAX_ORDER_VALUE

    def test_max_order_value_two_contracts_passes(self) -> None:
        from printer.core.risk import RiskManager
        from printer.trading.models import OrderRequest, OrderSide

        limits = RiskLimits(max_order_value=Decimal("500"))
        risk = RiskManager(limits, PortfolioRiskLimits())
        # 2 * $150 = $300 ≤ $500 cap (multiplier applied inside check_order).
        order = OrderRequest(
            symbol="SPY250127C00608000",
            qty=Decimal("2"),
            side=OrderSide.BUY,
        )
        result = risk.check_order(order, virtual_positions=[], quote=Decimal("1.50"))
        assert result.passed

    def test_limit_price_fallback_also_multiplied(self) -> None:
        """With no quote, RiskManager values a buy limit at order.limit_price
        and must apply the multiplier there too (locks the centralization)."""
        from printer.core.risk import RejectionKind, RiskManager
        from printer.trading.models import OrderRequest, OrderSide, OrderType

        limits = RiskLimits(max_order_value=Decimal("500"))
        risk = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(
            symbol="SPY250127C00608000",
            qty=Decimal("4"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.50"),  # per-share — must be multiplied to $600 notional
        )
        result = risk.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind == RejectionKind.MAX_ORDER_VALUE

    async def test_end_to_end_place_order_impl_rejects_oversized_options(
        self, vbook: VirtualBook
    ) -> None:
        """E2E: the order path values an option at its contract premium. Without
        the 100x multiplier the risk check would see $1.50 and the order would
        pass instead of rejecting."""
        from printer.config import RiskLimits
        from printer.core.risk import RiskManager
        from printer.mcp.state import OptionsServerState
        from printer.mcp.tools.market.execution import place_order_impl
        from printer.support.alerts import NOOP_ALERTS
        from printer.trading.models import (
            Order,
            OrderStatus,
            OrderType,
            Quote,
            TimeInForce,
        )

        # 4 contracts at $1.50 quote -> $600 premium notional > $500 cap.
        occ = "SPY250127C00608000"
        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = lambda **_: Decimal("0")
        # If the bug returns (multiplier dropped), this submit would be reached
        # with a $300 risk-check value (4 * 1.50, no multiplier) and pass.
        broker.submit_order = AsyncMock(
            return_value=Order(
                id="ord-bug-canary",
                symbol=occ,
                qty=Decimal("4"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.NEW,
                limit_price=Decimal("1.50"),
            )
        )

        market_data = MagicMock()
        market_data.get_latest_quote = AsyncMock(
            return_value=Quote(
                symbol=occ,
                bid_price=Decimal("1.49"),
                ask_price=Decimal("1.51"),
                bid_size=Decimal("10"),
                ask_size=Decimal("10"),
            )
        )

        tracker = MagicMock()
        # collect_risk_context + log_risk_rejection await tracker methods.
        tracker.get_session_realized_pnl = AsyncMock(return_value=Decimal("0"))
        tracker.get_pending_buy_notional_by_symbol = AsyncMock(return_value={})
        tracker.get_current_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.get_account_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.log_tool_call = AsyncMock(return_value=None)

        state = OptionsServerState(
            settings=make_settings(),
            risk=RiskManager(RiskLimits(max_order_value=Decimal("500")), PortfolioRiskLimits()),
            tracker=tracker,
            virtual_book=vbook,
            alert_manager=NOOP_ALERTS,
            cycle_id="c1",
            session_id="sess-e2e",
            strategy_name="opts",
            read_only=False,
            capital_allocation=None,
            role=None,
            run_id=None,
            subagent_name="",
            unrestricted=False,
            notes_budget_chars=40_000,
            broker=broker,
            market_data=market_data,
            market=MarketType.OPTIONS,
            default_time_in_force=TimeInForce.DAY,
        )

        ctx = MagicMock()
        ctx.lifespan_context = state

        from fastmcp.exceptions import ToolError

        with pytest.raises(ToolError, match=r"Risk check failed.*max_order_value|MAX_ORDER_VALUE"):
            await place_order_impl(
                ctx,
                symbol=occ,
                qty=4,
                side="buy",
                order_type="limit",
                limit_price=1.50,
                market=MarketType.OPTIONS,
            )
        # Risk check fails BEFORE the broker submit.
        broker.submit_order.assert_not_called()

    async def test_option_market_buy_reserves_per_contract(
        self, tracking_store: TrackingStore
    ) -> None:
        """An unfilled option market buy reserves at the contract price its
        check used (the mid x100, applied once) until its fill is booked."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.state import OptionsServerState
        from printer.mcp.tools.market.execution import place_order_impl
        from printer.trading.models import Order, OrderStatus, OrderType, Quote, TimeInForce

        occ = "SPY250127C00608000"
        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = lambda **_: Decimal("0")
        broker.submit_order = AsyncMock(
            return_value=Order(
                id="ord-opt-1",
                symbol=occ,
                qty=Decimal("2"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.ACCEPTED,
            )
        )
        market_data = MagicMock()
        market_data.get_latest_quote = AsyncMock(
            return_value=Quote(
                symbol=occ,
                bid_price=Decimal("1.49"),
                ask_price=Decimal("1.51"),
                bid_size=Decimal("10"),
                ask_size=Decimal("10"),
            )
        )
        base = await make_base_state_kwargs(
            tracking_store,
            RiskLimits(max_exposure=Decimal("500")),
            cycle_id=None,
            session_id="sess-opt",
            capital_allocation=None,
        )
        state = OptionsServerState(
            **base,
            broker=broker,
            market_data=market_data,
            market=MarketType.OPTIONS,
            default_time_in_force=TimeInForce.DAY,
        )

        async def buy() -> None:
            await place_order_impl(
                make_ctx(state), symbol=occ, qty=2, side="buy", market=MarketType.OPTIONS
            )

        await buy()
        # 2 contracts x $1.51 ask x 100 = $302.
        assert await tracking_store.get_pending_buy_notional_by_symbol("sess-opt") == {
            occ: Decimal("302.00")
        }
        with pytest.raises(ToolError, match="reserved by your unfilled buy orders"):
            await buy()
        broker.submit_order.assert_awaited_once()

    async def test_replace_with_no_limit_override_doesnt_double_multiply(
        self, vbook: VirtualBook
    ) -> None:
        """Regression: ``replace_order_impl`` must reverse the per-position-unit
        multiplier when sourcing limit_price from OrderLog.

        OrderLog stores limit_price as premium notional (post-multiplier).
        Without share_price() reversal, an unmodified replace would feed the
        already-multiplied value into RiskManager, which multiplies again →
        100x over-statement → spurious MAX_ORDER_VALUE rejection on the
        primary "chase the spread" UX.
        """
        from printer.config import RiskLimits
        from printer.core.risk import RiskManager
        from printer.mcp.state import OptionsServerState
        from printer.mcp.tools.market.execution import replace_order_impl
        from printer.support.alerts import NOOP_ALERTS
        from printer.trading.models import (
            Order,
            OrderSide,
            OrderStatus,
            OrderType,
            TimeInForce,
        )

        # 1 contract @ $5/share = $500 premium notional == cap.
        occ = "SPY250127C00608000"
        session_id = "sess-replace"
        client_order_id = vbook.generate_client_order_id(session_id)
        await vbook.record_order(
            order_id="ord-original",
            client_order_id=client_order_id,
            session_id=session_id,
            strategy_name="opts",
            symbol=occ,
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("500"),  # premium notional, exactly what place_order_impl stores
            cycle_id="c1",
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = lambda **_: Decimal("0")
        broker.replace_order = AsyncMock(
            return_value=Order(
                id="ord-replaced",
                symbol=occ,
                qty=Decimal("1"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.NEW,
                limit_price=Decimal("5"),  # broker per-share quote
            )
        )

        market_data = MagicMock()

        tracker = MagicMock()
        # replace_order_impl reads the original via tracker.match_session_orders;
        # delegate to the real vbook so the row we just inserted is visible.
        tracker.match_session_orders = vbook._store.match_session_orders
        tracker.get_session_realized_pnl = AsyncMock(return_value=Decimal("0"))
        tracker.get_pending_buy_notional_by_symbol = AsyncMock(return_value={})
        tracker.get_current_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.get_account_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.log_tool_call = AsyncMock(return_value=None)

        state = OptionsServerState(
            settings=make_settings(),
            risk=RiskManager(RiskLimits(max_order_value=Decimal("500")), PortfolioRiskLimits()),
            tracker=tracker,
            virtual_book=vbook,
            alert_manager=NOOP_ALERTS,
            cycle_id="c1",
            session_id=session_id,
            strategy_name="opts",
            read_only=False,
            capital_allocation=None,
            role=None,
            run_id=None,
            subagent_name="",
            unrestricted=False,
            notes_budget_chars=40_000,
            broker=broker,
            market_data=market_data,
            market=MarketType.OPTIONS,
            default_time_in_force=TimeInForce.DAY,
        )

        ctx = MagicMock()
        ctx.lifespan_context = state

        # Replace with no limit_price override — eff_limit must reverse-scale.
        # Pre-fix: risk would see $500 → 100x → $50,000 → MAX_ORDER_VALUE rejection.
        # Post-fix: risk sees $5 → 100x → $500 → at cap, passes.
        result = await replace_order_impl(
            ctx,
            order_id="ord-original",
            qty=1,
            market=MarketType.OPTIONS,
        )
        assert result.id == "ord-replaced"
        broker.replace_order.assert_awaited_once()

    async def test_replace_with_new_limit_price_applies_multiplier_for_risk(
        self, vbook: VirtualBook
    ) -> None:
        """Regression: when the agent supplies a new limit_price during replace,
        RiskManager must see it multiplied (per-share x 100) so value caps
        evaluate against premium notional, not the raw broker quote."""
        from fastmcp.exceptions import ToolError

        from printer.config import RiskLimits
        from printer.core.risk import RiskManager
        from printer.mcp.state import OptionsServerState
        from printer.mcp.tools.market.execution import replace_order_impl
        from printer.support.alerts import NOOP_ALERTS
        from printer.trading.models import OrderSide, TimeInForce

        # Existing order at $1/share = $100 premium notional (well under $500 cap).
        occ = "SPY250127C00608000"
        session_id = "sess-replace-cap"
        client_order_id = vbook.generate_client_order_id(session_id)
        await vbook.record_order(
            order_id="ord-original",
            client_order_id=client_order_id,
            session_id=session_id,
            strategy_name="opts",
            symbol=occ,
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("100"),  # premium notional
            cycle_id="c1",
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = lambda **_: Decimal("0")
        broker.replace_order = AsyncMock()  # should not be called — risk rejects first

        market_data = MagicMock()

        tracker = MagicMock()
        tracker.match_session_orders = vbook._store.match_session_orders
        tracker.get_session_realized_pnl = AsyncMock(return_value=Decimal("0"))
        tracker.get_pending_buy_notional_by_symbol = AsyncMock(return_value={})
        tracker.get_current_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.get_account_drawdown = AsyncMock(return_value=Decimal("0"))
        tracker.log_tool_call = AsyncMock(return_value=None)

        state = OptionsServerState(
            settings=make_settings(),
            risk=RiskManager(RiskLimits(max_order_value=Decimal("500")), PortfolioRiskLimits()),
            tracker=tracker,
            virtual_book=vbook,
            alert_manager=NOOP_ALERTS,
            cycle_id="c1",
            session_id=session_id,
            strategy_name="opts",
            read_only=False,
            capital_allocation=None,
            role=None,
            run_id=None,
            subagent_name="",
            unrestricted=False,
            notes_budget_chars=40_000,
            broker=broker,
            market_data=market_data,
            market=MarketType.OPTIONS,
            default_time_in_force=TimeInForce.DAY,
        )

        ctx = MagicMock()
        ctx.lifespan_context = state

        # Agent submits limit_price=$6/share → risk should see $6 * 1 * 100 = $600 > $500 cap.
        with pytest.raises(ToolError, match=r"max_order_value|MAX_ORDER_VALUE"):
            await replace_order_impl(
                ctx,
                order_id="ord-original",
                limit_price=6.0,
                market=MarketType.OPTIONS,
            )
        broker.replace_order.assert_not_called()

    async def test_replace_excludes_own_reservation_in_stored_scale(
        self, vbook: VirtualBook
    ) -> None:
        """A replace leaves its own order out of the pending-notional map, and
        the rest stays in the stored per-contract scale — the symbol's other
        reservation still counts in full."""
        from printer.mcp.state import OptionsServerState
        from printer.mcp.tools.market.execution import replace_order_impl
        from printer.support.alerts import NOOP_ALERTS
        from printer.trading.models import (
            Order,
            OrderSide,
            OrderStatus,
            OrderType,
            TimeInForce,
        )

        occ = "SPY250127C00608000"
        session_id = "sess-replace-notional"
        client_order_id = vbook.generate_client_order_id(session_id)
        await vbook.record_order(
            order_id="ord-original",
            client_order_id=client_order_id,
            session_id=session_id,
            strategy_name="opts",
            symbol=occ,
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("500"),  # per-contract, as stored at placement
            cycle_id="c1",
        )
        await vbook.record_order(
            order_id="ord-other",
            client_order_id=vbook.generate_client_order_id(session_id),
            session_id=session_id,
            strategy_name="opts",
            symbol=occ,
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("700"),
            cycle_id="c1",
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = lambda **_: Decimal("0")
        broker.replace_order = AsyncMock(
            return_value=Order(
                id="ord-replaced",
                symbol=occ,
                qty=Decimal("1"),
                filled_qty=Decimal("0"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.NEW,
                limit_price=Decimal("5"),
            )
        )

        risk_spy = MagicMock()
        risk_spy.check_order = MagicMock(return_value=MagicMock(passed=True))
        # An exposure cap must be set or collect_risk_context skips the
        # pending-notional fetch entirely.
        risk_spy.limits = RiskLimits(max_exposure=Decimal("100000"))

        state = OptionsServerState(
            settings=make_settings(),
            risk=risk_spy,
            tracker=vbook.store,
            virtual_book=vbook,
            alert_manager=NOOP_ALERTS,
            cycle_id="c1",
            session_id=session_id,
            strategy_name="opts",
            read_only=False,
            capital_allocation=None,
            role=None,
            run_id=None,
            subagent_name="",
            unrestricted=False,
            notes_budget_chars=40_000,
            broker=broker,
            market_data=MagicMock(),
            market=MarketType.OPTIONS,
            default_time_in_force=TimeInForce.DAY,
        )
        ctx = MagicMock()
        ctx.lifespan_context = state

        await replace_order_impl(ctx, order_id="ord-original", qty=1, market=MarketType.OPTIONS)

        # The replaced order's own $500 is left out; the other $700 remains.
        passed_notional = risk_spy.check_order.call_args.kwargs["pending_buy_notional"]
        assert passed_notional == {occ: Decimal("700")}


# ── T3: Long-only sell-to-open rejection ──────────────────────────────────


class TestLongOnlySellRejection:
    """Verifies the existing _check_sell_qty rejects sell-to-open on options.

    The system doesn't allow shorting any market via the existing risk check,
    so options inherit long-only enforcement automatically.  This test locks
    in that behaviour for options specifically.
    """

    def test_sell_with_no_position_rejected(self) -> None:
        from printer.core.risk import RejectionKind, RiskManager
        from printer.trading.models import OrderRequest, OrderSide

        limits = RiskLimits()
        risk = RiskManager(limits, PortfolioRiskLimits())
        # Sell 5 contracts of an option we don't own — must reject.
        order = OrderRequest(
            symbol="SPY250127C00608000",
            qty=Decimal("5"),
            side=OrderSide.SELL,
        )
        result = risk.check_order(
            order,
            virtual_positions=[],  # empty — no position
            quote=Decimal("150"),
        )
        assert not result.passed
        assert result.rejection_kind == RejectionKind.SELL_QTY


class TestSpreadLegCloseRiskReducing:
    """Closing a spread's short leg must be risk-reducing.

    A spread opens as a bounded unit (cost basis = max loss) but closes
    leg-by-leg through single-leg check_order. A buy_to_close on the short
    leg has to net against the held short — otherwise it's billed as fresh
    gross leg notional and a spread that opened within limits can't be
    unwound.
    """

    SHORT_LEG = "XYZ270319P00230000"
    LONG_LEG = "XYZ270319P00240000"

    def _spread_book(self) -> list[Position]:
        from printer.trading.models import Position

        # A held bear-put debit spread: long the 240 put, short the 230, for a
        # $270 debit on a $1000 width.
        return [
            Position(
                symbol=self.SHORT_LEG,
                qty=Decimal("-1"),
                side=OrderSide.SELL,
                avg_entry_price=Decimal("2140"),
                cost_basis=Decimal("2140"),
                realized_pnl=Decimal("0"),
            ),
            Position(
                symbol=self.LONG_LEG,
                qty=Decimal("1"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("2410"),
                cost_basis=Decimal("2410"),
                realized_pnl=Decimal("0"),
            ),
        ]

    def _tight_risk(self) -> RiskManager:
        from printer.core.risk import RiskManager

        # The spread fits these as a unit (max loss $270), but its gross leg
        # notional ($4550) dwarfs them, so only correct netting lets a close through.
        limits = RiskLimits(
            max_exposure=Decimal("600"),
            max_position_value=Decimal("300"),
            max_positions=5,
        )
        return RiskManager(limits, PortfolioRiskLimits())

    def test_buy_to_close_short_leg_passes(self) -> None:
        from printer.trading.models import OrderRequest, PositionIntent

        order = OrderRequest(
            symbol=self.SHORT_LEG,
            qty=Decimal("1"),
            side=OrderSide.BUY,
            position_intent=PositionIntent.BUY_TO_CLOSE,
        )
        result = self._tight_risk().check_order(
            order,
            virtual_positions=self._spread_book(),
            quote=Decimal("18.75"),  # per-share premium; x100 internally
        )
        assert result.passed, result.reason

    def test_sell_to_close_long_leg_is_refused_while_it_covers_the_short(self) -> None:
        from printer.core.risk import RejectionKind
        from printer.trading.models import OrderRequest, PositionIntent

        order = OrderRequest(
            symbol=self.LONG_LEG,
            qty=Decimal("1"),
            side=OrderSide.SELL,
            position_intent=PositionIntent.SELL_TO_CLOSE,
        )
        result = self._tight_risk().check_order(
            order,
            virtual_positions=self._spread_book(),
            quote=Decimal("20.90"),
        )
        assert result.rejection_kind is RejectionKind.COVERS_SHORT
        assert result.reason.startswith(
            f"Cannot sell 1 {self.LONG_LEG} — it covers your short {self.SHORT_LEG}."
        )

    def test_buy_beyond_short_charges_excess_as_entry(self) -> None:
        from printer.core.risk import RejectionKind
        from printer.trading.models import OrderRequest

        # Buy 3 against a 1-lot short: 1 covers the short, 2 open a fresh long.
        # The excess must be charged, so the tight position cap rejects it —
        # the netting can't be abused to open longs for free.
        order = OrderRequest(
            symbol=self.SHORT_LEG,
            qty=Decimal("3"),
            side=OrderSide.BUY,
        )
        result = self._tight_risk().check_order(
            order,
            virtual_positions=self._spread_book(),
            quote=Decimal("18.75"),
        )
        assert not result.passed
        assert result.rejection_kind == RejectionKind.MAX_POSITION_VALUE

    def test_pending_buy_consumes_cover_capacity(self) -> None:
        from printer.core.risk import RejectionKind
        from printer.trading.models import OrderRequest, PositionIntent

        # A pending buy already covers the -1 short, so a second buy_to_close
        # adds a fresh long rather than netting again — must not be exempted.
        order = OrderRequest(
            symbol=self.SHORT_LEG,
            qty=Decimal("1"),
            side=OrderSide.BUY,
            position_intent=PositionIntent.BUY_TO_CLOSE,
        )
        result = self._tight_risk().check_order(
            order,
            virtual_positions=self._spread_book(),
            quote=Decimal("18.75"),
            pending_buy_qty=Decimal("1"),
        )
        assert not result.passed
        assert result.rejection_kind == RejectionKind.MAX_POSITION_VALUE


# ── T7: Chain response embeds underlying spot price ───────────────────────


class TestChainEmbedsUnderlyingPrice:
    """Verifies get_chain_impl looks up the STOCKS state for the underlying
    quote and embeds it in OptionChainList.

    Avoids running the full FastMCP HTTP stack; just exercises the impl
    function with a mocked state.  In test mode ``get_state`` returns the
    lifespan_context regardless of the ``market`` arg, so a single mock
    serves both the OPTIONS chain call and the STOCKS quote call.
    """

    async def test_underlying_price_populated(self) -> None:
        from datetime import UTC, datetime

        from printer.mcp.tools.market.data import get_chain_impl
        from printer.trading.models import Quote

        underlying_quote = Quote(
            symbol="SPY",
            bid_price=Decimal("608.00"),
            ask_price=Decimal("608.10"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            timestamp=datetime(2025, 1, 15, 15, 30, tzinfo=UTC),
        )
        state = MagicMock()
        state.market_data = MagicMock()
        state.market_data.get_chain = AsyncMock(return_value=[])
        state.market_data.get_latest_quote = AsyncMock(return_value=underlying_quote)

        ctx = MagicMock()
        ctx.lifespan_context = state  # test mode: lifespan returns concrete state

        result = await get_chain_impl(ctx, underlying="SPY")
        assert result.underlying == "SPY"
        # mid = (608.00 + 608.10) / 2 = 608.05
        assert result.underlying_price == Decimal("608.05")
        assert result.underlying_quote_timestamp is not None

    async def test_raises_when_underlying_quote_fetch_fails(self) -> None:
        """Transient broker error on the underlying quote — also fails loud."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.tools.market.data import get_chain_impl

        state = MagicMock()
        state.market_data = MagicMock()
        state.market_data.get_chain = AsyncMock(return_value=[])
        state.market_data.get_latest_quote = AsyncMock(side_effect=RuntimeError("broker timeout"))

        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(ToolError, match="Underlying quote failed for SPY"):
            await get_chain_impl(ctx, underlying="SPY")

    async def test_chain_failure_cancels_pending_quote_task(self) -> None:
        """Non-ValueError chain failure must still cancel the pending quote task —
        otherwise asyncio emits 'Task was destroyed but it is pending' warnings
        and any exception inside the orphaned task surfaces unhandled."""
        import asyncio as _asyncio

        from printer.mcp.tools.market.data import get_chain_impl

        chain_failed = _asyncio.Event()
        quote_started = _asyncio.Event()
        quote_cancelled = _asyncio.Event()

        async def slow_quote(_sym: str) -> object:
            quote_started.set()
            try:
                await _asyncio.sleep(10)  # would outlive the chain failure
                return MagicMock()
            except _asyncio.CancelledError:
                quote_cancelled.set()
                raise

        async def failing_chain(*_args: object, **_kwargs: object) -> list[object]:
            await quote_started.wait()  # ensure quote_task is in flight
            chain_failed.set()
            raise RuntimeError("simulated broker outage")

        state = MagicMock()
        state.market_data = MagicMock()
        state.market_data.get_chain = failing_chain
        state.market_data.get_latest_quote = slow_quote

        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(RuntimeError, match="simulated broker outage"):
            await get_chain_impl(ctx, underlying="SPY")
        # Yield to let cancellation propagate.
        await _asyncio.sleep(0)
        assert chain_failed.is_set()
        assert quote_cancelled.is_set(), "quote_task was orphaned, not cancelled"


# ── EquityServerState.enrich_positions cross-market filter ────────────────


class TestEnrichPositionsFilter:
    async def test_filters_to_state_market(self) -> None:
        """Mixed-symbol positions are filtered to ``self.market`` before enrichment."""
        from printer.mcp.state import OptionsServerState
        from printer.trading.models import Position

        positions = [
            Position(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("180"),
                cost_basis=Decimal("1800"),
                realized_pnl=Decimal("0"),
            ),
            Position(
                symbol="SPY250127C00608000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("150"),
                cost_basis=Decimal("150"),
                realized_pnl=Decimal("0"),
            ),
            Position(
                symbol="BTC/USD",
                qty=Decimal("0.5"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("50000"),
                cost_basis=Decimal("25000"),
                realized_pnl=Decimal("0"),
            ),
        ]

        # Build a minimal OptionsServerState with mocked market_data.
        # The enrich call should filter to OPTIONS symbols only, so the mocked
        # get_snapshots receives just the OCC symbol.
        captured_symbols: list[str] = []

        async def fake_get_snapshots(symbols: list[str]) -> list[Any]:
            captured_symbols.extend(symbols)
            return []

        market_data = MagicMock()
        market_data.get_snapshots = fake_get_snapshots
        # Build the state with required base + options-specific fields.
        state = OptionsServerState(
            settings=make_settings(),
            risk=MagicMock(),
            tracker=MagicMock(),
            virtual_book=MagicMock(),
            alert_manager=MagicMock(),
            cycle_id="c1",
            session_id="s1",
            strategy_name="test",
            read_only=False,
            capital_allocation=None,
            role=None,
            run_id=None,
            subagent_name="",
            unrestricted=False,
            notes_budget_chars=40_000,
            broker=MagicMock(),
            market_data=market_data,
            market=MarketType.OPTIONS,
        )
        result = await state.enrich_positions(positions)
        # Positions returned in same order, length unchanged.
        assert len(result) == 3
        # Only the OCC symbol was passed to the options market-data client.
        assert captured_symbols == ["SPY250127C00608000"]


# ── Universe enrichment per-market news filter ────────────────────────────


class TestUniverseEnrichmentNewsFilter:
    async def test_news_filtered_per_market(self) -> None:
        """Per-market news filtering: stocks news gets only stock symbols, OCC excluded."""
        from printer.config import RiskLimits
        from printer.prompts.prefetch import fetch_universe_enrichment

        captured_news_calls: list[tuple[MarketType, list[str]]] = []

        def make_client(mt: MarketType) -> MagicMock:
            client = MagicMock()
            client.get_snapshots = AsyncMock(return_value=[])

            async def fake_get_news(symbols: list[str] | None = None, **_: Any) -> list[Any]:
                if symbols is not None:
                    captured_news_calls.append((mt, list(symbols)))
                return []

            client.get_news = fake_get_news
            return client

        market_data = {
            MarketType.STOCKS: make_client(MarketType.STOCKS),
            MarketType.CRYPTO: make_client(MarketType.CRYPTO),
        }

        strategy = Strategy(
            name="mixed",
            harness=AgentHarnessType.NOOP,
            markets=[MarketType.STOCKS, MarketType.CRYPTO],
            strategy="test",
        )
        risk = RiskLimits(allowed_symbols=["AAPL", "BTC/USD"])

        await fetch_universe_enrichment(
            settings=make_settings(),
            strategy=strategy,
            risk_limits=risk,
            market_data=market_data,
        )

        # Both markets' news endpoints are exercised, each with only their own symbols.
        # (The original bug: a `break` after the first market dropped crypto news.)
        markets_called = {mt for mt, _ in captured_news_calls}
        assert markets_called == {MarketType.STOCKS, MarketType.CRYPTO}, (
            f"Expected both stocks and crypto news; got {markets_called}"
        )
        for mt, syms in captured_news_calls:
            if mt == MarketType.STOCKS:
                assert syms == ["AAPL"]
            else:
                assert syms == ["BTC/USD"]


# ── Orchestrator needed_markets expansion ─────────────────────────────────


class TestNeededMarketsExpansion:
    """When a strategy enables OPTIONS, callers must also build the STOCKS
    market-data client (``get_option_chain`` needs the underlying spot).
    The dependency lives in ``required_market_data_types`` — this test locks
    its contract for orchestrator, snapshot, and state.resolve_states.
    """

    def test_options_only_pulls_in_stocks(self) -> None:
        from printer.brokers import required_market_data_types

        result = required_market_data_types(frozenset({MarketType.OPTIONS}))
        assert MarketType.STOCKS in result
        assert MarketType.OPTIONS in result

    def test_stocks_only_unchanged(self) -> None:
        from printer.brokers import required_market_data_types

        assert required_market_data_types(frozenset({MarketType.STOCKS})) == frozenset(
            {MarketType.STOCKS}
        )

    def test_crypto_only_unchanged(self) -> None:
        from printer.brokers import required_market_data_types

        assert required_market_data_types(frozenset({MarketType.CRYPTO})) == frozenset(
            {MarketType.CRYPTO}
        )

    def test_mixed_stocks_options_collapses(self) -> None:
        from printer.brokers import required_market_data_types

        assert required_market_data_types(
            frozenset({MarketType.STOCKS, MarketType.OPTIONS})
        ) == frozenset({MarketType.STOCKS, MarketType.OPTIONS})


# ── Sleep-window: OCC bars routed to options client, not stocks-news ──────


class TestSleepWindowOptionsRouting:
    async def test_options_position_routes_bars_only(self) -> None:
        """Options symbols get bars from the options client; stocks news gets only stock symbols."""
        from datetime import UTC, datetime, timedelta

        from printer.prompts.prefetch import fetch_sleep_window
        from printer.trading.models import Position

        captured_bars: list[tuple[MarketType, str]] = []
        captured_news: list[tuple[MarketType, list[str]]] = []

        def make_client(mt: MarketType) -> MagicMock:
            client = MagicMock()

            async def fake_bars(symbol: str, **_: Any) -> list[Any]:
                captured_bars.append((mt, symbol))
                return []

            async def fake_news(symbols: list[str] | None = None, **_: Any) -> list[Any]:
                if symbols is not None:
                    captured_news.append((mt, list(symbols)))
                return []

            client.get_bars = fake_bars
            client.get_news = fake_news
            return client

        market_data = {
            MarketType.STOCKS: make_client(MarketType.STOCKS),
            MarketType.OPTIONS: make_client(MarketType.OPTIONS),
        }

        positions = [
            Position(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("180"),
                cost_basis=Decimal("1800"),
                realized_pnl=Decimal("0"),
            ),
            Position(
                symbol="SPY250127C00608000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("150"),
                cost_basis=Decimal("150"),
                realized_pnl=Decimal("0"),
            ),
        ]

        now = datetime.now(UTC)
        await fetch_sleep_window(
            settings=make_settings(),
            positions=positions,
            markets=frozenset({MarketType.STOCKS, MarketType.OPTIONS}),
            sleep_started_at=now - timedelta(hours=2),
            sleep_ended_at=now,
            market_data=market_data,
        )

        # Each symbol's bars are fetched from the right market's client.  The
        # function may also fetch the index (SPY) on the stocks side; the
        # important invariant is the OCC goes only to options.
        stocks_bars = {sym for mt, sym in captured_bars if mt == MarketType.STOCKS}
        options_bars = {sym for mt, sym in captured_bars if mt == MarketType.OPTIONS}
        assert "AAPL" in stocks_bars
        assert "SPY250127C00608000" not in stocks_bars
        assert "SPY250127C00608000" in options_bars
        # News goes only through the stocks client (options has no news endpoint).
        # The stocks news call must include AAPL (held stock) AND SPY (underlier
        # of the held option) — without OCC strings leaking through.
        stocks_news_calls = [(mt, syms) for mt, syms in captured_news if mt == MarketType.STOCKS]
        assert stocks_news_calls, "stocks news endpoint should be called"
        for _, syms in stocks_news_calls:
            assert "SPY250127C00608000" not in syms
            assert "AAPL" in syms
            assert "SPY" in syms  # option underlier news
        # Options client should not receive get_news.
        for mt, syms in captured_news:
            if mt == MarketType.OPTIONS:
                pytest.fail(f"Options client should not receive get_news, got {syms}")


# ── Partial-fill multi-step premium-notional path ─────────────────────────


class TestReplaceCrossMarketRejection:
    """replace_order_impl rejects cross-market replacements after symbol resolution."""

    async def test_replace_options_via_stock_market_rejects(self, vbook: VirtualBook) -> None:
        """An OCC order can't be replaced through the stocks tool."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.tools.market.execution import replace_order_impl

        # Set up a stub OrderLog for an OCC symbol.
        await vbook.record_order(
            "ord-cross-1",
            "ptr-cross-1",
            "sess-cross",
            "strat",
            "SPY250127C00608000",
            OrderSide.BUY,
            Decimal("1"),
        )
        # Mock state with market=STOCKS (would be used by replace_stock_order).
        state = MagicMock()
        state.market = MarketType.STOCKS
        state.session_id = "sess-cross"
        state.strategy_name = "strat"
        state.virtual_book = vbook
        state.tracker = MagicMock()
        state.tracker.match_session_orders = vbook._store.match_session_orders
        state.read_only = False
        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(ToolError, match=r"OCC option symbol .* routed to a stocks tool"):
            await replace_order_impl(
                ctx,
                order_id="ord-cross-1",
                limit_price=2.0,
                market=MarketType.STOCKS,
            )

    async def test_replace_stock_via_options_market_rejects(self, vbook: VirtualBook) -> None:
        """A stock order can't be replaced through the options tool."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.tools.market.execution import replace_order_impl

        await vbook.record_order(
            "ord-cross-2",
            "ptr-cross-2",
            "sess-cross",
            "strat",
            "AAPL",
            OrderSide.BUY,
            Decimal("10"),
        )
        state = MagicMock()
        state.market = MarketType.OPTIONS
        state.session_id = "sess-cross"
        state.strategy_name = "strat"
        state.virtual_book = vbook
        state.tracker = MagicMock()
        state.tracker.match_session_orders = vbook._store.match_session_orders
        state.read_only = False
        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(ToolError, match="Not an OCC option symbol"):
            await replace_order_impl(
                ctx,
                order_id="ord-cross-2",
                limit_price=185.0,
                market=MarketType.OPTIONS,
            )

    async def test_replace_options_via_crypto_market_rejects(self, vbook: VirtualBook) -> None:
        """OCC routed through crypto tool is rejected by the same symmetric guard."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.tools.market.execution import replace_order_impl

        await vbook.record_order(
            "ord-cross-3",
            "ptr-cross-3",
            "sess-cross",
            "strat",
            "SPY250127C00608000",
            OrderSide.BUY,
            Decimal("1"),
        )
        state = MagicMock()
        state.market = MarketType.CRYPTO
        state.session_id = "sess-cross"
        state.strategy_name = "strat"
        state.virtual_book = vbook
        state.tracker = MagicMock()
        state.tracker.match_session_orders = vbook._store.match_session_orders
        state.read_only = False
        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(ToolError, match=r"OCC option symbol .* routed to a crypto tool"):
            await replace_order_impl(
                ctx,
                order_id="ord-cross-3",
                limit_price=2.0,
                market=MarketType.CRYPTO,
            )

    async def test_replace_crypto_via_options_market_rejects(self, vbook: VirtualBook) -> None:
        """A non-OCC crypto symbol routed through options replace is rejected."""
        from fastmcp.exceptions import ToolError

        from printer.mcp.tools.market.execution import replace_order_impl

        await vbook.record_order(
            "ord-cross-4",
            "ptr-cross-4",
            "sess-cross",
            "strat",
            "BTC/USD",
            OrderSide.BUY,
            Decimal("1"),
        )
        state = MagicMock()
        state.market = MarketType.OPTIONS
        state.session_id = "sess-cross"
        state.strategy_name = "strat"
        state.virtual_book = vbook
        state.tracker = MagicMock()
        state.tracker.match_session_orders = vbook._store.match_session_orders
        state.read_only = False
        ctx = MagicMock()
        ctx.lifespan_context = state

        with pytest.raises(ToolError, match="Not an OCC option symbol"):
            await replace_order_impl(
                ctx,
                order_id="ord-cross-4",
                limit_price=50000.0,
                market=MarketType.OPTIONS,
            )


class TestOrphanRecoveryOptionsScale:
    """B1 regression: orphan-recovered OrderLog must store premium notional."""

    async def test_orphan_recovered_options_limit_uses_premium_notional(
        self, vbook: VirtualBook
    ) -> None:
        from datetime import UTC, datetime

        import structlog

        from printer.brokers.alpaca.broker import AlpacaBroker
        from printer.brokers.alpaca.reconcile import _reconcile_alpaca_sessions
        from printer.tracking.models import Session, SessionStatus
        from printer.trading.models import (
            Order,
            OrderClass,
            OrderStatus,
            OrderType,
            TimeInForce,
        )

        # Construct a broker-side options order that the vbook hasn't seen.
        # Orphan recovery should record it with limit_price in premium notional.
        occ = "SPY250127C00608000"
        broker_order = Order(
            id="ord-orphan-1",
            client_order_id="ptr-sess-orp-orphan1",
            symbol=occ,
            qty=Decimal("1"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.NEW,
            limit_price=Decimal("1.50"),  # broker per-share quote
            order_class=OrderClass.SIMPLE,
            submitted_at=datetime.now(UTC),
        )

        broker = MagicMock(spec=AlpacaBroker)
        broker.name = "alpaca"
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.get_orders_since = AsyncMock(return_value=[broker_order])
        broker.get_order = AsyncMock(return_value=broker_order)
        broker.get_positions = AsyncMock(return_value=[])

        sessions: dict[str, Session] = {
            "sess-orphan": Session(
                id="sess-orphan",
                strategy_name="strat",
                harness="claude_agent_sdk",
                model="opus",
                market="options",
                status=SessionStatus.RUNNING,
                started_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        }
        settings = MagicMock()
        log = structlog.get_logger()

        await _reconcile_alpaca_sessions(vbook, broker, settings, sessions, log, full=True)

        recovered = await vbook._store.get_session_order("ord-orphan-1")
        assert recovered is not None
        assert recovered.limit_price == Decimal("150")  # premium notional, not 1.50


class TestPromptUnitConsistency:
    """B2 regression: OrderLog/FillEvent prompt rendering matches broker per-share scale."""

    def test_format_order_line_shows_per_share_for_options(self) -> None:
        from datetime import UTC, datetime

        from printer.prompts.order_lines import format_order_line
        from printer.tracking.models import OrderLog

        # OrderLog stores premium notional; the prompt should display per-share.
        log = OrderLog(
            order_id="o1",
            symbol="SPY250127C00608000",
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("150"),
            filled_avg_price=Decimal("150"),
            status="filled",
            created_at=datetime.now(UTC),
        )
        line = format_order_line(log)
        # Per-share is 1.50, not 150.
        assert "limit @$1.50" in line  # order_type word + price; no "limit limit@" stutter
        assert "fill@$1.50" in line
        assert "$150.00" not in line

    def test_format_recent_fills_shows_per_share_for_options(self) -> None:
        from datetime import UTC, datetime

        from printer.prompts.builder import _format_recent_fills
        from printer.tracking.models import FillEvent

        fill = FillEvent(
            id="f1",
            order_id="o1",
            session_id="s1",
            symbol="SPY250127C00608000",
            side=OrderSide.BUY,
            fill_qty=Decimal("1"),
            total_qty=Decimal("1"),
            total_filled_qty=Decimal("1"),
            fill_price=Decimal("150"),
            limit_price=Decimal("150"),
            timestamp=datetime.now(UTC),
        )
        out = _format_recent_fills([fill])
        assert "$1.50" in out
        assert "$150.00" not in out

    def test_format_open_orders_renders_option_per_share(self) -> None:
        """Open orders block reads OrderLog prices, which are stored
        per-position-unit (x100 for options) — it must convert back to the
        per-share quote the agent placed the order in."""
        from datetime import UTC, datetime

        from printer.prompts.builder import _format_open_orders
        from printer.tracking.models import OrderLog

        order = OrderLog(
            order_id="o1",
            symbol="SPY250127C00608000",
            qty=Decimal("10"),
            filled_qty=Decimal("4"),
            side=OrderSide.BUY,
            order_type="stop_limit",
            time_in_force="day",
            status="new",
            limit_price=Decimal("150.00"),  # stored premium notional (1.50 x 100)
            stop_price=Decimal("120.00"),  # stored 1.20 x 100
            filled_avg_price=Decimal("130.00"),  # stored 1.30 x 100
            created_at=datetime.now(UTC),
        )
        out = _format_open_orders([order])
        # Per-share display on every price field — not the stored x100 notional.
        assert "$1.50" in out
        assert "$1.20" in out
        assert "$1.30" in out
        assert "$150.00" not in out
        assert "$120.00" not in out
        assert "$130.00" not in out


@pytest.mark.usefixtures("drift_clock")
class TestDriftPersistenceRefresh:
    """B3 regression: track_persistent_drifts must run for stocks/crypto every cycle."""

    async def test_stock_drift_state_refreshed_every_pass(self, vbook: VirtualBook) -> None:
        import structlog

        from printer.brokers.alpaca.broker import AlpacaBroker
        from printer.brokers.alpaca.reconcile import _reconcile_alpaca_drift
        from printer.trading.models import BrokerPosition

        # Without B3 fix the first pass leaves the alpaca-scope tracker empty,
        # so the second pass never classifies the drift as persistent.
        position = BrokerPosition(
            symbol="AAPL",
            qty=Decimal("5"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("180"),
            cost_basis=Decimal("900"),
            market_value=Decimal("900"),
            unrealized_pnl=Decimal("0"),
            current_price=Decimal("180"),
        )
        broker = MagicMock(spec=AlpacaBroker)
        broker.name = "alpaca"
        broker.get_positions = AsyncMock(return_value=[position])

        settings = MagicMock()
        log = structlog.get_logger()

        await _reconcile_alpaca_drift(vbook, broker, settings, log)
        # After pass 1 the alpaca scope should be populated.
        assert {s: amt for s, (amt, _) in vbook._previous_drifts["alpaca"].items()} == {
            "AAPL": Decimal("5")
        }

        await _reconcile_alpaca_drift(vbook, broker, settings, log)
        # Slot still tracking the same drift after pass 2.
        assert {s: amt for s, (amt, _) in vbook._previous_drifts["alpaca"].items()} == {
            "AAPL": Decimal("5")
        }


class TestChainTruncationRaises:
    """L2 regression: get_chain raises when Alpaca reports next_page_token."""

    async def test_get_chain_raises_on_truncation(
        self, options_md_client: OptionsMarketDataClient
    ) -> None:
        mock_get = AsyncMock(
            return_value={
                "snapshots": {"SPY250127C00608000": {}},
                "next_page_token": "page-2-token",
            }
        )
        options_md_client._get = mock_get  # type: ignore[method-assign]

        with pytest.raises(ValueError, match="truncated"):
            await options_md_client.get_chain("SPY")


class TestFormatPositionsOccEnrichment:
    """The OCC-info suffix in _format_positions surfaces underlying/strike/expiry/DTE."""

    def test_occ_position_renders_with_metadata(self) -> None:
        from datetime import UTC, datetime

        from printer.prompts.builder import _format_positions
        from printer.trading.models import Position

        pos = Position(
            symbol="SPY250127C00608000",
            qty=Decimal("1"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("150"),
            realized_pnl=Decimal("0"),
            current_price=Decimal("160"),
            unrealized_pnl=Decimal("10"),
            unrealized_pnl_pct=Decimal("6.67"),
            opened_at=datetime(2025, 1, 15, 10, 0, tzinfo=UTC),
        )
        out = _format_positions([pos])
        assert "SPY $608C exp 2025-01-27" in out
        assert "DTE" in out

    def test_stock_position_no_occ_suffix(self) -> None:
        from printer.prompts.builder import _format_positions
        from printer.trading.models import Position

        pos = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("180"),
            cost_basis=Decimal("1800"),
            realized_pnl=Decimal("0"),
        )
        out = _format_positions([pos])
        assert "exp" not in out
        assert "DTE" not in out


class TestMarketOverviewOptionsOnly:
    """Options-only sessions must still get a stocks-side market overview anchor."""

    async def test_options_only_pulls_in_stocks_overview(self) -> None:
        from printer.prompts.prefetch import fetch_market_overview

        snapshots_called: list[list[str]] = []
        movers_called = [False]
        actives_called = [False]

        async def _snapshots(symbols: list[str]) -> list[Any]:
            snapshots_called.append(symbols)
            return []

        async def _movers(top: int = 10) -> dict[str, list[Any]]:
            movers_called[0] = True
            return {"gainers": [], "losers": []}

        async def _actives(top: int = 10) -> list[Any]:
            actives_called[0] = True
            return []

        stocks_client = MagicMock()
        stocks_client.get_snapshots = _snapshots
        stocks_client.get_market_movers = _movers
        stocks_client.get_most_actives = _actives

        # Options-only markets, but stocks client present (orchestrator's
        # required_market_data_types adds STOCKS).
        result = await fetch_market_overview(
            settings=make_settings(),
            markets=frozenset({MarketType.OPTIONS}),
            market_data={MarketType.STOCKS: stocks_client},
        )
        # Stocks endpoints were exercised.
        assert snapshots_called, "stocks snapshots should be fetched for options-only sessions"
        assert movers_called[0]
        assert actives_called[0]
        # Result is None because the mocks return empty (not an error).
        assert result is None or result.index_snapshots == []


class TestAllowlistOptionUnderlying:
    """Risk allowlist matches the underlying for OCC symbols, not the OCC string."""

    def test_allowlist_underlying_permits_options(self) -> None:
        from printer.core.risk import RiskManager
        from printer.trading.models import OrderRequest

        risk = RiskManager(RiskLimits(allowed_symbols=["SPY"]), PortfolioRiskLimits())
        order = OrderRequest(symbol="SPY250127C00608000", qty=Decimal("1"), side=OrderSide.BUY)
        result = risk.check_order(order, virtual_positions=[])
        assert result.passed

    def test_allowlist_underlying_rejects_other_options(self) -> None:
        from printer.core.risk import RejectionKind, RiskManager
        from printer.trading.models import OrderRequest

        risk = RiskManager(RiskLimits(allowed_symbols=["SPY"]), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL250117C00150000", qty=Decimal("1"), side=OrderSide.BUY)
        result = risk.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind == RejectionKind.SYMBOL_NOT_ALLOWED

    def test_blocklist_underlying_blocks_options(self) -> None:
        from printer.core.risk import RejectionKind, RiskManager
        from printer.trading.models import OrderRequest

        risk = RiskManager(RiskLimits(blocked_symbols=["SPY"]), PortfolioRiskLimits())
        order = OrderRequest(symbol="SPY250127C00608000", qty=Decimal("1"), side=OrderSide.BUY)
        result = risk.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind == RejectionKind.SYMBOL_BLOCKED


class TestPartialFillsPremiumNotional:
    """Multi-fill cumulative-average path through ``_compute_fill_delta``
    must keep avg_entry in premium notional across partial buys + sell."""

    async def test_partial_buy_then_partial_sell(self, vbook: VirtualBook) -> None:
        occ = "SPY250127C00608000"
        # Submit a 2-contract buy.
        await vbook.record_order(
            "ord-pf-1", "ptr-pf-1", "sess-1", "strat1", occ, OrderSide.BUY, Decimal("2")
        )
        # Fill 1 of 2 @ $1.50 (per share) -> stored as $150 per contract.
        await vbook.record_fill("ord-pf-1", Decimal("1"), Decimal("1.50"))
        pos = await vbook.get_position("sess-1", occ)
        assert pos is not None
        assert pos.qty == Decimal("1")
        assert pos.avg_entry_price == Decimal("150")
        # Fill the other 1 @ $1.60 cumulative — broker reports a new
        # cumulative avg of (1*1.50 + 1*1.60) / 2 = $1.55.
        await vbook.record_fill("ord-pf-1", Decimal("2"), Decimal("1.55"))
        pos = await vbook.get_position("sess-1", occ)
        assert pos is not None
        assert pos.qty == Decimal("2")
        # Volume-weighted avg entry premium notional = $155 per contract.
        assert pos.avg_entry_price == Decimal("155")
        # Sell 1 contract at $1.80 cumulative avg.
        await vbook.record_order(
            "ord-pf-2", "ptr-pf-2", "sess-1", "strat1", occ, OrderSide.SELL, Decimal("1")
        )
        await vbook.record_fill("ord-pf-2", Decimal("1"), Decimal("1.80"))
        pos = await vbook.get_position("sess-1", occ)
        assert pos is not None
        assert pos.qty == Decimal("1")
        # avg_entry stays at $155 (sells don't change avg entry).
        assert pos.avg_entry_price == Decimal("155")
        # Realized P&L = (180 - 155) * 1 contract = $25.
        assert pos.realized_pnl == Decimal("25")
