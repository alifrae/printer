"""Risk manager unit tests."""

from decimal import Decimal
from itertools import product

import pytest

from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.risk import ContractEventContext, RejectionKind, RiskManager
from printer.support.utils import ZERO
from printer.trading.models import OrderRequest, OrderSide, OrderType, Position
from printer.trading.orders import PendingSells, check_price
from printer.trading.prediction import ContractAction, ContractSide


class TestRiskCheckOrder:
    def test_passes_valid_order(
        self,
        risk_manager: RiskManager,
        buy_order: OrderRequest,
    ) -> None:
        result = risk_manager.check_order(buy_order, virtual_positions=[])
        assert result.passed
        assert result.reason == "All checks passed"

    def test_blocks_blocked_symbol(
        self,
        risk_manager: RiskManager,
    ) -> None:
        gme_order = OrderRequest(symbol="GME", qty=Decimal("1"), side=OrderSide.BUY)
        result = risk_manager.check_order(gme_order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    def test_blocks_blocked_symbol_case_insensitive(
        self,
        risk_manager: RiskManager,
    ) -> None:
        gme_order = OrderRequest(symbol="gme", qty=Decimal("1"), side=OrderSide.BUY)
        result = risk_manager.check_order(gme_order, virtual_positions=[])
        assert not result.passed

    def test_sells_exempt_from_blocklist(
        self,
        risk_manager: RiskManager,
    ) -> None:
        # Allow/block gates entry, not exit — selling a blocked symbol must
        # remain possible so risk reduction is never trapped.
        order = OrderRequest(symbol="GME", qty=Decimal("5"), side=OrderSide.SELL)
        result = risk_manager.check_order(order, virtual_positions=[_make_position("GME")])
        assert result.passed

    def test_sells_exempt_from_allowlist(self) -> None:
        limits = RiskLimits(allowed_symbols=["AAPL"])
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("1"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[_make_position("MSFT")])
        assert result.passed


class TestAllowlist:
    def test_passes_when_symbol_on_allowlist(self) -> None:
        limits = RiskLimits(allowed_symbols=["AAPL", "MSFT"])
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[])
        assert result.passed

    def test_blocks_when_symbol_not_on_allowlist(self) -> None:
        limits = RiskLimits(allowed_symbols=["AAPL", "MSFT"])
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="GOOG", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_NOT_ALLOWED

    def test_allowlist_case_insensitive(self) -> None:
        limits = RiskLimits(allowed_symbols=["AAPL"])
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="aapl", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[])
        assert result.passed


class TestEdgeCases:
    def test_reports_the_first_failing_check(self) -> None:
        limits = RiskLimits(blocked_symbols=["BAD"], max_order_value=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="BAD", qty=Decimal("99999"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("10"))
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    def test_overlapping_allowed_and_blocked_rejected_at_config(self) -> None:
        with pytest.raises(ValueError, match="both blocked and allowed"):
            RiskLimits(allowed_symbols=["AAPL"], blocked_symbols=["AAPL"])

    def test_overlapping_lists_case_insensitive(self) -> None:
        with pytest.raises(ValueError, match="both blocked and allowed"):
            RiskLimits(allowed_symbols=["aapl"], blocked_symbols=["AAPL"])

    def test_overlapping_series_lists_rejected(self) -> None:
        with pytest.raises(ValueError, match="Series in both blocked and allowed"):
            RiskLimits(allowed_series=["KXBTC"], blocked_series=["kxbtc"])

    def test_empty_lists_passes_everything(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="ANYTHING", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[])
        assert result.passed

    def test_single_symbol_allowlist(self) -> None:
        limits = RiskLimits(allowed_symbols=["SPY"])
        rm = RiskManager(limits, PortfolioRiskLimits())
        spy = OrderRequest(symbol="SPY", qty=Decimal("1"), side=OrderSide.BUY)
        other = OrderRequest(symbol="QQQ", qty=Decimal("1"), side=OrderSide.BUY)
        assert rm.check_order(spy, virtual_positions=[]).passed
        assert not rm.check_order(other, virtual_positions=[]).passed


# ── Virtual-Position-Aware Risk Checks ────────────────────────────────────


def _make_position(
    symbol: str = "AAPL",
    qty: Decimal = Decimal("10"),
    avg_entry: Decimal = Decimal("150"),
) -> Position:
    """Helper to build a Position for risk check tests."""
    return Position(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY if qty > 0 else OrderSide.SELL,
        avg_entry_price=avg_entry,
        cost_basis=abs(qty) * avg_entry,
        realized_pnl=Decimal("0"),
    )


class TestSellQtyCheck:
    def test_sell_within_position_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert result.passed

    def test_sell_exact_position_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert result.passed

    def test_sell_exceeds_position_fails(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("15"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert not result.passed
        assert "Cannot sell" in result.reason

    def test_sell_no_position_fails(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert "Cannot sell" in result.reason

    def test_buy_order_skips_sell_check(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("100"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[])
        assert result.passed

    def test_sell_fractional_within_position_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("0.5"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("1.0"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert result.passed

    def test_sell_fractional_exceeds_by_tiny_amount_fails(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10.001"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10.0"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert not result.passed
        assert "Cannot sell" in result.reason

    def test_sell_checks_correct_symbol_only(self) -> None:
        """Sell check should only match the order's symbol, not sum across portfolio."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("5")), _make_position("MSFT", Decimal("20"))]
        result = rm.check_order(order, virtual_positions=positions)
        assert not result.passed

    def test_sell_zero_qty_position_fails(self) -> None:
        """Selling from a zero-qty (closed) position should fail."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.SELL)
        # Zero-qty position: side must be BUY (model validator requires it)
        zero_pos = Position(
            symbol="AAPL",
            qty=Decimal("0"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("0"),
            realized_pnl=Decimal("0"),
        )
        result = rm.check_order(order, virtual_positions=[zero_pos])
        assert not result.passed
        assert "no position held" in result.reason

    def test_stock_sell_to_open_names_shorting_policy(self) -> None:
        """A flat stock sell without allow_short reads as policy, not a data bug."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AMD", qty=Decimal("1"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert "short selling is not enabled" in result.reason

    def test_option_sell_omits_shorting_policy(self) -> None:
        """Options can't short regardless of allow_short — no policy note."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="SPY250127C00608000", qty=Decimal("1"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert "short selling" not in result.reason

    def test_crypto_sell_omits_shorting_policy(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="BTC/USD", qty=Decimal("1"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert "short selling" not in result.reason


class TestPendingSellQtyRisk:
    """Tests for pending sell quantity deduction in risk checks."""

    def test_pending_sell_reduces_available_qty(self) -> None:
        """Sell rejected when pending sells consume available position."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("AAPL", Decimal("10"))]
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        # 10 held - 8 pending = 2 available, trying to sell 5 → fail
        result = rm.check_order(order, virtual_positions=positions, pending_sell_qty=Decimal("8"))
        assert not result.passed
        assert "pending sell" in result.reason

    def test_pending_sell_exact_remaining_passes(self) -> None:
        """Sell for exactly the remaining available qty passes."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("AAPL", Decimal("10"))]
        order = OrderRequest(symbol="AAPL", qty=Decimal("4"), side=OrderSide.SELL)
        # 10 held - 6 pending = 4 available, selling 4 → pass
        result = rm.check_order(order, virtual_positions=positions, pending_sell_qty=Decimal("6"))
        assert result.passed

    def test_pending_sell_fully_consumed_fails(self) -> None:
        """Sell fails when all position qty is consumed by pending sells."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("AAPL", Decimal("10"))]
        order = OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.SELL)
        # 10 held - 10 pending = 0 available → fail
        result = rm.check_order(order, virtual_positions=positions, pending_sell_qty=Decimal("10"))
        assert not result.passed
        assert "0 available" in result.reason
        assert "pending sell" in result.reason

    def test_zero_pending_sell_unchanged_behavior(self) -> None:
        """With zero pending sells, behavior is unchanged."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("AAPL", Decimal("10"))]
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=positions, pending_sell_qty=Decimal("0"))
        assert result.passed

    def test_contract_order_pending_sell(self) -> None:
        """Contract order sell check also deducts pending sells."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("T:yes", Decimal("10"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            virtual_positions=positions,
            pending_sell_qty=Decimal("8"),
        )
        assert not result.passed
        assert "pending sell" in result.reason


class TestMaxOrderValue:
    def test_within_limit_passes(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("150"))
        assert result.passed  # 10 * 150 = 1500 < 5000

    def test_exceeds_limit_fails(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("1000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("150"))
        assert not result.passed  # 10 * 150 = 1500 > 1000
        assert "max_order_value" in result.reason

    def test_no_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("1000"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("150"))
        assert result.passed

    def test_uses_limit_price_as_fallback(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("1000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
        )
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed  # Uses limit_price=150, 10*150=1500 > 1000


class TestMaxPositionValue:
    def test_new_position_within_limit(self) -> None:
        limits = RiskLimits(max_position_value=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("150"))
        assert result.passed  # 10 * 150 = 1500 < 5000

    def test_adding_to_position_exceeds(self) -> None:
        limits = RiskLimits(max_position_value=Decimal("2000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("10"), Decimal("150"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("150"))
        assert not result.passed  # (10+5) * 150 = 2250 > 2000
        assert "max_position_value" in result.reason

    def test_sell_order_skipped(self) -> None:
        limits = RiskLimits(max_position_value=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("10"), Decimal("150"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("150"))
        assert result.passed  # Sells reduce position, always pass


class TestMaxExposure:
    def test_within_limit(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("10000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("10"), Decimal("150"))  # cost_basis=1500
        order = OrderRequest(symbol="MSFT", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("300"))
        assert result.passed  # 1500 + 3000 = 4500 < 10000

    def test_exceeds_limit(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("3000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("10"), Decimal("150"))  # cost_basis=1500
        order = OrderRequest(symbol="MSFT", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("300"))
        assert not result.passed  # 1500 + 3000 = 4500 > 3000
        assert "max_exposure" in result.reason

    def test_sell_skipped(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("10"), Decimal("150"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("150"))
        assert result.passed

    def test_capital_backstop_enforced(self) -> None:
        """A cap auto-derived from capital_allocation hard-rejects over-budget buys."""
        limits = RiskLimits().with_capital_backstop(Decimal("1000"), Decimal("0"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = _make_position("AAPL", Decimal("5"), Decimal("150"))  # cost_basis=750
        order = OrderRequest(symbol="MSFT", qty=Decimal("2"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=[existing], quote=Decimal("300"))
        assert not result.passed  # 750 + 600 = 1350 > 1000
        assert "max_exposure" in result.reason


class TestPendingBuyReservation:
    """Resting buys are committed capital — the entry trio must count them."""

    def test_stacked_resting_buys_breach_max_exposure(self) -> None:
        # Five $3k resting buys against a $10k cap: with $9k already resting,
        # the next $3k order must be rejected even with zero filled positions.
        limits = RiskLimits(max_exposure=Decimal("10000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("10"), side=OrderSide.BUY)
        pending = {"AAPL": Decimal("3000"), "GOOG": Decimal("3000"), "ADBE": Decimal("3000")}
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("300"),
            pending_buy_notional=pending,
        )
        assert not result.passed  # 9000 pending + 3000 order > 10000
        assert "reserved by your unfilled buy orders" in result.reason

    def test_pending_within_limit_passes(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("10000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("10"), side=OrderSide.BUY)
        pending = {"AAPL": Decimal("3000"), "GOOG": Decimal("3000")}
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("300"),
            pending_buy_notional=pending,
        )
        assert result.passed  # 6000 pending + 3000 order = 9000 <= 10000

    def test_same_symbol_pending_stacks_into_position_value(self) -> None:
        limits = RiskLimits(max_position_value=Decimal("3000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("150"),
            pending_buy_notional={"AAPL": Decimal("2000")},
        )
        assert not result.passed  # 1500 order + 2000 resting > 3000
        assert "reserved by your unfilled buy orders" in result.reason

    def test_pending_new_symbols_occupy_position_slots(self) -> None:
        limits = RiskLimits(max_positions=2)
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="GOOG", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL")],
            quote=Decimal("100"),
            pending_buy_notional={"MSFT": Decimal("500")},
        )
        assert not result.passed  # 1 held + 1 pending-new + this new = 3 > 2
        assert "new symbol(s) with unfilled buy orders" in result.reason

    def test_own_symbol_pending_does_not_block_its_slot(self) -> None:
        # A resting buy on the SAME symbol as the order doesn't double-occupy.
        limits = RiskLimits(max_positions=2)
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL")],
            quote=Decimal("100"),
            pending_buy_notional={"MSFT": Decimal("500")},
        )
        assert result.passed  # 1 held + this new = 2 <= 2

    def test_sells_ignore_pending_buys(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("10"))],
            quote=Decimal("150"),
            pending_buy_notional={"GOOG": Decimal("99999")},
        )
        assert result.passed  # risk-reducing — pending reservation not applied

    def test_contract_order_reserves_pending(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXTEST-26DEC31",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=50,
            price_dollars=Decimal("0.50"),  # $25 order
            virtual_positions=[],
            pending_buy_notional={"KXOTHER-26DEC31:yes": Decimal("80")},
        )
        assert not result.passed  # 80 pending + 25 order > 100
        assert "reserved by your unfilled buy orders" in result.reason

    def test_cover_buys_net_against_short_entry_notional(self) -> None:
        # Short $1000 of AAPL with a $1100 resting stop-cover: only the $100
        # excess reserves — the cover portion is protective, not new capital.
        limits = RiskLimits(max_exposure=Decimal("1700"), allow_short=True)
        rm = RiskManager(limits, PortfolioRiskLimits())
        short = _make_position("AAPL", Decimal("-10"), Decimal("100"))  # cost_basis 1000
        order = OrderRequest(symbol="MSFT", qty=Decimal("5"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[short],
            quote=Decimal("100"),  # $500 order
            pending_buy_notional={"AAPL": Decimal("1100")},
        )
        # 1000 short basis + (1100 - 1000) netted pending + 500 order = 1600 <= 1700.
        # Without netting: 1000 + 1100 + 500 = 2600 would reject.
        assert result.passed, result.reason

    def test_short_opening_sell_reserves_pending(self) -> None:
        # A short-opening sell is risk-adding — resting buys reserve against it
        # the same as they would against a buy.
        limits = RiskLimits(max_exposure=Decimal("10000"), allow_short=True)
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="MSFT", qty=Decimal("10"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("300"),  # $3000 short entry
            pending_buy_notional={"GOOG": Decimal("9000")},
        )
        assert not result.passed  # 9000 pending + 3000 short > 10000
        assert "reserved by your unfilled buy orders" in result.reason


class TestMaxPositions:
    def test_within_limit(self) -> None:
        limits = RiskLimits(max_positions=3)
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("AAPL"), _make_position("MSFT")]
        order = OrderRequest(symbol="GOOG", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=existing)
        assert result.passed  # 2 positions + 1 new = 3 <= 3

    def test_exceeds_limit(self) -> None:
        limits = RiskLimits(max_positions=2)
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("AAPL"), _make_position("MSFT")]
        order = OrderRequest(symbol="GOOG", qty=Decimal("1"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=existing)
        assert not result.passed  # Already at 2, adding new = 3 > 2
        assert "max_positions" in result.reason

    def test_adding_to_existing_position_passes(self) -> None:
        limits = RiskLimits(max_positions=2)
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("AAPL"), _make_position("MSFT")]
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.BUY)
        result = rm.check_order(order, virtual_positions=existing)
        assert result.passed  # Adding to existing, not a new position

    def test_sell_skipped(self) -> None:
        limits = RiskLimits(max_positions=1)
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("AAPL"), _make_position("MSFT")]
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=existing)
        assert result.passed


# ── Contract Order Risk Checks ─────────────────────────────────────────


class TestCheckContractOrder:
    def test_passes_valid_order(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="PRES-2024",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[],
        )
        assert result.passed

    def test_blocked_symbol(self) -> None:
        rm = RiskManager(RiskLimits(blocked_symbols=["PRES-2024"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="PRES-2024",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "blocked" in result.reason.lower()

    def test_allowlist_rejects(self) -> None:
        rm = RiskManager(RiskLimits(allowed_symbols=["OTHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="PRES-2024",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "not in allowed" in result.reason

    def test_symbol_block_does_not_trap_sells(self) -> None:
        rm = RiskManager(RiskLimits(blocked_symbols=["PRES-2024"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="PRES-2024",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[_make_position("PRES-2024:yes", avg_entry=Decimal("0.50"))],
        )
        assert result.passed

    def test_blocked_series(self) -> None:
        rm = RiskManager(RiskLimits(blocked_series=["KXWEATHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-NYC-MAYHIGH-T80",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            series_ticker="KXWEATHER",
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SERIES_BLOCKED

    def test_blocked_series_case_insensitive(self) -> None:
        rm = RiskManager(RiskLimits(blocked_series=["KXWEATHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="kxweather",
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SERIES_BLOCKED

    def test_blocked_series_allows_unrelated_series(self) -> None:
        rm = RiskManager(RiskLimits(blocked_series=["KXWEATHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXSAMPLEMENTIONS-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="KXSAMPLEMENTIONS",
            virtual_positions=[],
        )
        assert result.passed

    def test_allowed_series_rejects_others(self) -> None:
        rm = RiskManager(RiskLimits(allowed_series=["KXSAMPLEMENTIONS"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="KXWEATHER",
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SERIES_NOT_ALLOWED

    def test_allowed_series_admits_match(self) -> None:
        rm = RiskManager(RiskLimits(allowed_series=["KXSAMPLEMENTIONS"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXSAMPLEMENTIONS-26MAY18",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="KXSAMPLEMENTIONS",
            virtual_positions=[],
        )
        assert result.passed

    def test_series_unresolved_fails_closed(self) -> None:
        rm = RiskManager(RiskLimits(allowed_series=["KXSAMPLEMENTIONS"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXSAMPLEMENTIONS-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker=None,
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SERIES_UNRESOLVED

    def test_series_block_does_not_trap_sells(self) -> None:
        # Closing a Kalshi position requires selling; series gate must exempt sells
        # so a later blocklist edit can't lock a position until settlement.
        rm = RiskManager(RiskLimits(blocked_series=["KXWEATHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-X",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="KXWEATHER",
            virtual_positions=[_make_position("KXWEATHER-X:yes", avg_entry=Decimal("0.50"))],
        )
        assert result.passed

    def test_series_allowlist_does_not_trap_sells(self) -> None:
        rm = RiskManager(RiskLimits(allowed_series=["OTHER"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-X",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker="KXWEATHER",
            virtual_positions=[_make_position("KXWEATHER-X:yes", avg_entry=Decimal("0.50"))],
        )
        assert result.passed

    def test_series_unresolved_allowed_on_sells(self) -> None:
        # Sells skip the resolve entirely, so series_ticker=None must not block.
        rm = RiskManager(RiskLimits(allowed_series=["KXSAMPLEMENTIONS"]), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXWEATHER-X",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker=None,
            virtual_positions=[_make_position("KXWEATHER-X:yes", avg_entry=Decimal("0.50"))],
        )
        assert result.passed

    def test_series_no_list_ignores_unresolved(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KXANYTHING-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            series_ticker=None,
            virtual_positions=[],
        )
        assert result.passed

    def test_max_order_value(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("5"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # 10 contracts * $0.65 = $6.50 > $5
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "max_order_value" in result.reason

    def test_max_order_value_within(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # 10 * $0.65 = $6.50 < $10
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.65"),
            virtual_positions=[],
        )
        assert result.passed

    def test_max_exposure(self) -> None:
        limits = RiskLimits(max_exposure=Decimal("5"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("OTHER", Decimal("1"), Decimal("3"))]
        # existing: $3, new: 10*$0.50=$5, total $8 > $5
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.50"),
            virtual_positions=existing,
        )
        assert not result.passed
        assert "max_exposure" in result.reason

    def test_max_positions(self) -> None:
        limits = RiskLimits(max_positions=1)
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("OTHER")]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            virtual_positions=existing,
        )
        assert not result.passed
        assert "max_positions" in result.reason

    def test_sell_skips_value_checks(self) -> None:
        limits = RiskLimits(max_order_value=Decimal("1"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=100,
            price_dollars=Decimal("0.99"),
            virtual_positions=[
                _make_position("T:yes", qty=Decimal("100"), avg_entry=Decimal("0.50"))
            ],
        )
        assert result.passed

    def test_sell_uses_composite_symbol(self) -> None:
        """Sell-qty check matches against composite vbook symbol (TICKER:side)."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        # Position is in "T:yes" — selling "T" side YES should match
        existing = [_make_position("T:yes", qty=Decimal("5"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            virtual_positions=existing,
        )
        assert result.passed

    def test_sell_wrong_side_rejected(self) -> None:
        """Selling NO when only YES position exists is rejected."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("5"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.NO,
            count=5,
            virtual_positions=existing,
        )
        assert not result.passed
        assert "no position held" in result.reason

    def test_max_position_value(self) -> None:
        """Position value check prevents growing a single position too large."""
        limits = RiskLimits(max_position_value=Decimal("10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # Existing: qty=10, avg_entry=0.80 → cost_basis=$8.00
        # New order: 5 * $0.50 = $2.50 → total $10.50 > $10
        existing = [_make_position("T:yes", qty=Decimal("10"), avg_entry=Decimal("0.80"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            price_dollars=Decimal("0.50"),
            virtual_positions=existing,
        )
        assert not result.passed
        assert "max_position_value" in result.reason

    def test_max_position_value_within(self) -> None:
        """Position value within limit passes."""
        limits = RiskLimits(max_position_value=Decimal("20"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # Existing: qty=10, avg_entry=0.80 → cost_basis=$8.00
        # New order: 5 * $0.50 = $2.50 → total $10.50 < $20
        existing = [_make_position("T:yes", qty=Decimal("10"), avg_entry=Decimal("0.80"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=5,
            price_dollars=Decimal("0.50"),
            virtual_positions=existing,
        )
        assert result.passed

    def test_no_price_with_value_limits_rejects(self) -> None:
        """Buy order with no price and value-based limits must be rejected."""
        limits = RiskLimits(max_order_value=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=None,
            virtual_positions=[],
        )
        assert not result.passed
        assert "no price available" in result.reason.lower()

    def test_no_price_without_value_limits_passes(self) -> None:
        """Buy order with no price but no value-based limits should pass."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=None,
            virtual_positions=[],
        )
        assert result.passed

    def test_sell_no_price_passes(self) -> None:
        """Sell order with no price should pass regardless of value limits."""
        limits = RiskLimits(max_order_value=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("10"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            price_dollars=None,
            virtual_positions=existing,
        )
        assert result.passed

    def test_sell_exact_contract_position_passes(self) -> None:
        """Selling exactly the number of contracts owned should pass."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("10"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=10,
            virtual_positions=existing,
        )
        assert result.passed

    def test_sell_exceeds_contract_position_fails(self) -> None:
        """Selling more contracts than owned should fail."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("5"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=10,
            virtual_positions=existing,
        )
        assert not result.passed
        assert "only 5 available" in result.reason

    def test_sell_no_contract_position_fails(self) -> None:
        """Selling when no position exists at all should fail."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=1,
            virtual_positions=[],
        )
        assert not result.passed
        assert "no position held" in result.reason

    def test_no_buy_exposure_uses_complement_price(self) -> None:
        """NO buy at yes_price=0.20 costs 0.80/contract — exposure check must use 0.80."""
        limits = RiskLimits(max_exposure=Decimal("5"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("OTHER", Decimal("1"), Decimal("3"))]  # cost_basis=3
        # 10 NO at yes_price=0.20 → actual cost = 10 * 0.80 = $8, total = $11 > $5
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            count=10,
            price_dollars=Decimal("0.20"),
            virtual_positions=existing,
        )
        assert not result.passed
        assert "max_exposure" in result.reason

    def test_no_buy_order_value_uses_complement_price(self) -> None:
        """NO buy order value = count * (1 - yes_price), not count * yes_price."""
        limits = RiskLimits(max_order_value=Decimal("5"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # 10 NO at yes_price=0.20 → actual cost = 10 * 0.80 = $8 > $5
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            count=10,
            price_dollars=Decimal("0.20"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "max_order_value" in result.reason

    def test_no_buy_position_value_uses_complement_price(self) -> None:
        """NO buy position value accumulates using actual cost, not yes_price."""
        limits = RiskLimits(max_position_value=Decimal("10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("T:no", Decimal("5"), Decimal("0.80"))]  # cost_basis=4
        # 10 NO at yes_price=0.20 → cost = 10*0.80 = $8, total = $12 > $10
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            count=10,
            price_dollars=Decimal("0.20"),
            virtual_positions=existing,
        )
        assert not result.passed
        assert "max_position_value" in result.reason

    @pytest.mark.parametrize(
        ("action", "side", "held", "open_buy", "reason"),
        [
            (ContractAction.BUY, ContractSide.YES, ("T:no",), False, "while holding 3 T:no"),
            (ContractAction.BUY, ContractSide.NO, ("T:yes",), False, "while holding 3 T:yes"),
            (ContractAction.BUY, ContractSide.YES, (), True, "a buy of T:no is open"),
            (ContractAction.BUY, ContractSide.NO, ("T:no",), False, None),
            (ContractAction.BUY, ContractSide.YES, ("U:no",), False, None),
            # A sell always passes, even from a book already holding both contracts.
            (ContractAction.SELL, ContractSide.YES, ("T:yes", "T:no"), True, None),
        ],
    )
    def test_opposite_contract_buy(
        self,
        action: ContractAction,
        side: ContractSide,
        held: tuple[str, ...],
        open_buy: bool,
        reason: str | None,
    ) -> None:
        """Kalshi nets a market's two contracts, so a buy of one while holding or
        bidding for the other is refused; the same contract and other markets pass."""
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=action,
            side=side,
            count=3,
            price_dollars=Decimal("0.40"),
            virtual_positions=[_make_position(h, Decimal("3"), Decimal("0.60")) for h in held],
            opposite_open_buy_qty=Decimal("2") if open_buy else ZERO,
        )
        if reason is None:
            assert result.passed, result.reason
        else:
            assert not result.passed
            assert result.rejection_kind is RejectionKind.OPPOSITE_CONTRACT
            assert reason in result.reason


# ── Max Loss (Circuit Breaker) ─────────────────────────────────────────


class TestMaxLoss:
    def test_no_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, realized_pnl=Decimal("-99999"), virtual_positions=[])
        assert result.passed

    def test_loss_within_limit_passes(self) -> None:
        limits = RiskLimits(max_loss=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, realized_pnl=Decimal("-3000"), virtual_positions=[])
        assert result.passed

    def test_loss_at_limit_blocks_buy(self) -> None:
        limits = RiskLimits(max_loss=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, realized_pnl=Decimal("-5000"), virtual_positions=[])
        assert not result.passed
        assert "max_loss" in result.reason

    def test_loss_exceeds_limit_blocks_buy(self) -> None:
        limits = RiskLimits(max_loss=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, realized_pnl=Decimal("-7500"), virtual_positions=[])
        assert not result.passed
        assert "max_loss" in result.reason

    def test_profitable_session_passes(self) -> None:
        limits = RiskLimits(max_loss=Decimal("5000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, realized_pnl=Decimal("10000"), virtual_positions=[])
        assert result.passed

    def test_sell_always_passes(self) -> None:
        """Sells must be allowed even when loss limit is breached."""
        limits = RiskLimits(max_loss=Decimal("1000"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(order, virtual_positions=positions, realized_pnl=Decimal("-5000"))
        assert result.passed

    def test_contract_order_loss_blocks_buy(self) -> None:
        limits = RiskLimits(max_loss=Decimal("500"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.50"),
            realized_pnl=Decimal("-600"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "max_loss" in result.reason

    def test_contract_order_sell_passes(self) -> None:
        limits = RiskLimits(max_loss=Decimal("500"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("10"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            virtual_positions=existing,
            realized_pnl=Decimal("-600"),
        )
        assert result.passed


class TestMaxDrawdownRisk:
    def test_no_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, current_drawdown=Decimal("0.50"), virtual_positions=[])
        assert result.passed

    def test_drawdown_within_limit_passes(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.20"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, current_drawdown=Decimal("0.10"), virtual_positions=[])
        assert result.passed

    def test_drawdown_at_limit_blocks_buy(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, current_drawdown=Decimal("0.10"), virtual_positions=[])
        assert not result.passed
        assert "max_drawdown" in result.reason

    def test_drawdown_exceeds_limit_blocks_buy(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.05"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, current_drawdown=Decimal("0.10"), virtual_positions=[])
        assert not result.passed
        assert "max_drawdown" in result.reason

    def test_sell_always_passes(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.01"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(
            order, virtual_positions=positions, current_drawdown=Decimal("0.50")
        )
        assert result.passed

    def test_zero_drawdown_passes(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, current_drawdown=ZERO, virtual_positions=[])
        assert result.passed

    def test_contract_order_drawdown_blocks_buy(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.05"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.50"),
            current_drawdown=Decimal("0.10"),
            virtual_positions=[],
        )
        assert not result.passed
        assert "max_drawdown" in result.reason

    def test_contract_order_sell_passes(self) -> None:
        limits = RiskLimits(max_drawdown=Decimal("0.01"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("T:yes", qty=Decimal("10"))]
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=5,
            virtual_positions=existing,
            current_drawdown=Decimal("0.50"),
        )
        assert result.passed


# A list entry and an order symbol that share one key. Options on BRK.B trade under the
# OCC root BRKB.
_SPELLINGS = [
    ("BTC/USD", "BTCUSD"),
    ("BTCUSD", "BTC/USD"),
    *product(["BRK.B", "BRK-B", "BRKB"], ["BRK.B", "BRKB270115C00500000"]),
]


class TestRestrictedSymbols:
    """Account-wide compliance hard block — sells are NOT exempt."""

    def _rm(self, restricted: tuple[str, ...] = ("ACME",)) -> RiskManager:
        return RiskManager(RiskLimits(), PortfolioRiskLimits(restricted_symbols=list(restricted)))

    def test_buy_rejected(self) -> None:
        result = self._rm().check_order(
            OrderRequest(symbol="ACME", qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED
        assert not result.circuit_breaker

    def test_sell_rejected_unlike_blocklist(self) -> None:
        # The differentiator vs blocked_symbols: exits are NOT exempt.
        result = self._rm().check_order(
            OrderRequest(symbol="ACME", qty=Decimal("5"), side=OrderSide.SELL), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_option_on_restricted_underlying_rejected_both_sides(self) -> None:
        rm = self._rm()
        for side in (OrderSide.BUY, OrderSide.SELL):
            result = rm.check_order(
                OrderRequest(symbol="ACME260117C00300000", qty=Decimal("1"), side=side),
                virtual_positions=[],
            )
            assert not result.passed
            assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_adjusted_occ_root_rejected(self) -> None:
        # ACME7 (post-corporate-action root) must still match ACME.
        result = self._rm().check_order(
            OrderRequest(symbol="ACME7260117C00300000", qty=Decimal("1"), side=OrderSide.BUY),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_contract_order_rejected(self) -> None:
        rm = self._rm(restricted=("KXFOO-26",))
        result = rm.check_contract_order(
            ticker="KXFOO-26",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=1,
            price_dollars=Decimal("0.50"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_unrelated_symbol_unaffected(self) -> None:
        rm = self._rm()
        for side in (OrderSide.BUY, OrderSide.SELL):
            order = OrderRequest(symbol="TSLA", qty=Decimal("1"), side=side)
            assert rm.check_order(order, virtual_positions=[_make_position("TSLA")]).passed

    def test_strategy_merge_cannot_clear(self) -> None:
        # Strategy overrides merge into RiskLimits only; the portfolio object
        # is passed separately and untouched — even an override that wipes
        # blocked_symbols leaves the restriction standing.
        merged = RiskLimits(blocked_symbols=["ACME"]).merge(RiskLimits(blocked_symbols=[]))
        rm = RiskManager(merged, PortfolioRiskLimits(restricted_symbols=["ACME"]))
        result = rm.check_order(
            OrderRequest(symbol="ACME", qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_normalizes_case(self) -> None:
        assert PortfolioRiskLimits(restricted_symbols=["acme"]).restricted_symbols == ["ACME"]

    def test_occ_symbol_in_list_rejected(self) -> None:
        with pytest.raises(ValueError, match="underlying ticker"):
            PortfolioRiskLimits(restricted_symbols=["ACME260117C00300000"])

    @pytest.mark.parametrize(("entry", "symbol"), _SPELLINGS)
    def test_restricted_entry_blocks_every_spelling(self, entry: str, symbol: str) -> None:
        result = self._rm(restricted=(entry,)).check_order(
            OrderRequest(symbol=symbol, qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    @pytest.mark.parametrize(("entry", "symbol"), _SPELLINGS)
    def test_blocked_entry_blocks_every_spelling(self, entry: str, symbol: str) -> None:
        rm = RiskManager(RiskLimits(blocked_symbols=[entry]), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol=symbol, qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    @pytest.mark.parametrize(("entry", "symbol"), _SPELLINGS)
    def test_allowed_entry_admits_every_spelling(self, entry: str, symbol: str) -> None:
        rm = RiskManager(RiskLimits(allowed_symbols=[entry]), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol=symbol, qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert result.passed, result.reason

    def test_does_not_activate_dynamic_backstop(self) -> None:
        # restricted_symbols must not trip the account-lock / cross-session
        # query machinery gated on is_active().
        assert not PortfolioRiskLimits(restricted_symbols=["TSLA"]).is_active()


class TestPortfolioRiskLimitsModel:
    """Unit tests for the global account-wide backstop config model."""

    def test_breakers_off_by_default(self) -> None:
        p = PortfolioRiskLimits()
        assert not p.is_active()
        assert not p.symbol_exposure_configured
        assert p.resolved_symbol_cap(Decimal("100000")) is None
        assert p.restricted_symbols == []

    def test_account_drawdown_breach(self) -> None:
        p = PortfolioRiskLimits(max_account_drawdown=Decimal("0.20"))
        assert p.is_active()
        assert not p.account_drawdown_breached(Decimal("0.10"))
        assert p.account_drawdown_breached(Decimal("0.20"))
        assert p.account_drawdown_breached(Decimal("0.25"))

    def test_resolved_cap_absolute_only(self) -> None:
        p = PortfolioRiskLimits(max_symbol_exposure=Decimal("5000"))
        assert p.resolved_symbol_cap(Decimal("100000")) == Decimal("5000")

    def test_resolved_cap_pct_against_equity(self) -> None:
        p = PortfolioRiskLimits(max_symbol_exposure_pct=Decimal("25"))
        assert p.resolved_symbol_cap(Decimal("100000")) == Decimal("25000")

    def test_resolved_cap_stricter_wins(self) -> None:
        p = PortfolioRiskLimits(
            max_symbol_exposure=Decimal("5000"), max_symbol_exposure_pct=Decimal("25")
        )
        # 25% of 100k = 25k; absolute 5k is stricter.
        assert p.resolved_symbol_cap(Decimal("100000")) == Decimal("5000")
        # 25% of 10k = 2.5k; now the pct is stricter.
        assert p.resolved_symbol_cap(Decimal("10000")) == Decimal("2500")

    def test_pct_ignored_when_equity_nonpositive(self) -> None:
        p = PortfolioRiskLimits(max_symbol_exposure_pct=Decimal("25"))
        assert p.resolved_symbol_cap(ZERO) is None

    def test_validation_bounds(self) -> None:
        with pytest.raises(ValueError):
            PortfolioRiskLimits(max_account_drawdown=Decimal("1.5"))
        with pytest.raises(ValueError):
            PortfolioRiskLimits(max_symbol_exposure=Decimal("0"))
        with pytest.raises(ValueError):
            PortfolioRiskLimits(max_symbol_exposure_pct=Decimal("150"))


class TestAccountDrawdownBackstop:
    """Account-wide drawdown circuit breaker (RiskManager.check_order)."""

    def test_no_portfolio_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, account_drawdown=Decimal("0.99"), virtual_positions=[])
        assert result.passed

    def test_within_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits(max_account_drawdown=Decimal("0.25")))
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, account_drawdown=Decimal("0.10"), virtual_positions=[])
        assert result.passed

    def test_breach_blocks_buy_as_circuit_breaker(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits(max_account_drawdown=Decimal("0.20")))
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(order, account_drawdown=Decimal("0.22"), virtual_positions=[])
        assert not result.passed
        assert result.circuit_breaker
        assert result.rejection_kind == RejectionKind.ACCOUNT_DRAWDOWN
        assert "across all strategies" in result.reason

    def test_sell_always_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits(max_account_drawdown=Decimal("0.05")))
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        positions = [_make_position("AAPL", Decimal("10"))]
        result = rm.check_order(
            order, virtual_positions=positions, account_drawdown=Decimal("0.50")
        )
        assert result.passed

    def test_contract_order_blocks_buy(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits(max_account_drawdown=Decimal("0.10")))
        result = rm.check_contract_order(
            ticker="T",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=10,
            price_dollars=Decimal("0.50"),
            account_drawdown=Decimal("0.20"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind == RejectionKind.ACCOUNT_DRAWDOWN


class TestSymbolConcentrationBackstop:
    """Account-wide per-underlying concentration cap (RiskManager.check_order).

    ``account_symbol_notional`` (aggregate already held across all sessions) and
    ``account_symbol_cap`` (pre-resolved dollar cap) are supplied by the caller;
    the order's own notional is added by the check.
    """

    def _buy(self, qty: str = "10") -> OrderRequest:
        return OrderRequest(symbol="AAPL", qty=Decimal(qty), side=OrderSide.BUY)

    def test_no_cap_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_order(
            self._buy(),
            quote=Decimal("100"),
            account_symbol_notional=Decimal("999999"),
            account_symbol_cap=None,
            virtual_positions=[],
        )
        assert result.passed

    def test_under_cap_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        # 4000 held + 10*100 = 5000, cap 6000 → ok.
        result = rm.check_order(
            self._buy(),
            quote=Decimal("100"),
            account_symbol_notional=Decimal("4000"),
            account_symbol_cap=Decimal("6000"),
            virtual_positions=[],
        )
        assert result.passed

    def test_over_cap_blocks_buy_as_circuit_breaker(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        # 4500 held + 10*100 = 5500 > cap 5000 → block.
        result = rm.check_order(
            self._buy(),
            quote=Decimal("100"),
            account_symbol_notional=Decimal("4500"),
            account_symbol_cap=Decimal("5000"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.circuit_breaker
        assert result.rejection_kind == RejectionKind.SYMBOL_CONCENTRATION
        assert "AAPL" in result.reason
        assert "across all strategies" in result.reason

    def test_sell_always_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        positions = [_make_position("AAPL", Decimal("100"))]
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=positions,
            quote=Decimal("100"),
            account_symbol_notional=Decimal("999999"),
            account_symbol_cap=Decimal("5000"),
        )
        assert result.passed

    def test_no_price_buy_fails_closed(self) -> None:
        # A cap is configured but the buy has no usable price (market order, no
        # quote) → must fail closed rather than slip past at ZERO notional.
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_order(
            self._buy(),  # no limit_price
            quote=None,
            account_symbol_notional=Decimal("4000"),
            account_symbol_cap=Decimal("5000"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind == RejectionKind.NO_PRICE_AVAILABLE


# ── Max Event Exposure ─────────────────────────────────────────────────────


def _ev_ctx(
    event_ticker: str = "KX",
    same_event_filled_cost: Decimal = ZERO,
    same_event_pending_buy_notional: Decimal = ZERO,
) -> ContractEventContext:
    return ContractEventContext(
        event_ticker=event_ticker,
        same_event_filled_cost=same_event_filled_cost,
        same_event_pending_buy_notional=same_event_pending_buy_notional,
    )


class TestMaxEventExposure:
    """Cap on filled + pending committed capital per event. Pure arithmetic —
    grouping logic lives in ``collect_contract_event_context`` (covered by
    integration tests in test_prediction_server.py)."""

    def test_no_limit_passes(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_contract_order(
            ticker="KX-B",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=100,
            price_dollars=Decimal("0.50"),
            virtual_positions=[],
            event_ctx=_ev_ctx(same_event_filled_cost=Decimal("999")),
        )
        assert result.passed

    def test_blocks_when_combined_exposure_exceeds(self) -> None:
        limits = RiskLimits(max_event_exposure=Decimal("40"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # Filled $30 + new $20 = $50 > $40
        result = rm.check_contract_order(
            ticker="KX-B",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=100,
            price_dollars=Decimal("0.20"),
            virtual_positions=[],
            event_ctx=_ev_ctx(same_event_filled_cost=Decimal("30")),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.EVENT_EXPOSURE
        assert "KX" in result.reason
        assert "$50.00" in result.reason

    def test_passes_when_combined_within_limit(self) -> None:
        limits = RiskLimits(max_event_exposure=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # Filled $30 + new $20 = $50 < $100
        result = rm.check_contract_order(
            ticker="KX-B",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=100,
            price_dollars=Decimal("0.20"),
            virtual_positions=[],
            event_ctx=_ev_ctx(same_event_filled_cost=Decimal("30")),
        )
        assert result.passed

    def test_sell_exempt(self) -> None:
        limits = RiskLimits(max_event_exposure=Decimal("10"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("KX-A:yes", Decimal("100"), Decimal("0.30"))]
        result = rm.check_contract_order(
            ticker="KX-A",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            count=50,
            price_dollars=Decimal("0.30"),
            virtual_positions=existing,
            event_ctx=_ev_ctx(same_event_filled_cost=Decimal("999")),
        )
        assert result.passed

    def test_pending_buy_notional_counts_toward_cap(self) -> None:
        """Pending buys are summed alongside filled cost — closes the stack-and-fill bypass."""
        limits = RiskLimits(max_event_exposure=Decimal("40"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        # Filled $10 + pending $25 + new $10 = $45 > $40
        result = rm.check_contract_order(
            ticker="KX-C",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=50,
            price_dollars=Decimal("0.20"),
            virtual_positions=[],
            event_ctx=_ev_ctx(
                same_event_filled_cost=Decimal("10"),
                same_event_pending_buy_notional=Decimal("25"),
            ),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.EVENT_EXPOSURE
        assert "pending buys $25.00" in result.reason

    def test_no_event_ctx_skips_check(self) -> None:
        """Without event_ctx, the cap doesn't engage even at huge exposure."""
        limits = RiskLimits(max_event_exposure=Decimal("1"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        existing = [_make_position("KX-A:yes", Decimal("100"), Decimal("0.50"))]
        result = rm.check_contract_order(
            ticker="KX-B",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=100,
            price_dollars=Decimal("0.20"),
            virtual_positions=existing,
        )
        assert result.passed


# ── RiskCheckResult.rejection_kind smoke-tests ─────────────────────────────


class TestRejectionKind:
    """Confirm rejection_kind is set for each failing check."""

    def test_blocked_symbol_kind(self) -> None:
        rm = RiskManager(RiskLimits(blocked_symbols=["BAD"]), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="BAD", qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    def test_allowlist_kind(self) -> None:
        rm = RiskManager(RiskLimits(allowed_symbols=["AAPL"]), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="MSFT", qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_NOT_ALLOWED

    def test_max_loss_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_loss=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.BUY),
            realized_pnl=Decimal("-150"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_max_drawdown_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_drawdown=Decimal("0.05")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.BUY),
            current_drawdown=Decimal("0.10"),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_DRAWDOWN

    def test_max_order_value_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_order_value=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY),
            virtual_positions=[],
            quote=Decimal("150"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_ORDER_VALUE

    def test_max_position_value_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_position_value=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY),
            virtual_positions=[],
            quote=Decimal("150"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_POSITION_VALUE

    def test_max_exposure_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_exposure=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY),
            virtual_positions=[],
            quote=Decimal("150"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_EXPOSURE

    def test_max_positions_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_positions=1), PortfolioRiskLimits())
        existing = [_make_position("AAPL", Decimal("10"), Decimal("100"))]
        result = rm.check_order(
            OrderRequest(symbol="MSFT", qty=Decimal("1"), side=OrderSide.BUY),
            virtual_positions=existing,
            quote=Decimal("100"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_POSITIONS

    def test_sell_qty_kind(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("100"), side=OrderSide.SELL),
            virtual_positions=[],
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SELL_QTY

    def test_no_price_available_kind(self) -> None:
        rm = RiskManager(RiskLimits(max_position_value=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY),
            virtual_positions=[],
            # no quote, no limit_price → "no price available" path
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.NO_PRICE_AVAILABLE

    def test_passing_check_has_no_kind(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.BUY), virtual_positions=[]
        )
        assert result.passed
        assert result.rejection_kind is None


class TestAllowShort:
    @staticmethod
    def _rm(**limit_kwargs: object) -> RiskManager:
        return RiskManager(RiskLimits(allow_short=True, **limit_kwargs), PortfolioRiskLimits())  # type: ignore[arg-type]

    def test_sell_beyond_held_passes(self) -> None:
        order = OrderRequest(symbol="AAPL", qty=Decimal("15"), side=OrderSide.SELL)
        result = self._rm().check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("10"))],
            quote=Decimal("100"),
        )
        assert result.passed

    def test_sell_from_flat_opens_short(self) -> None:
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = self._rm().check_order(order, virtual_positions=[], quote=Decimal("100"))
        assert result.passed

    def test_crypto_stays_long_only(self) -> None:
        order = OrderRequest(symbol="BTC/USD", qty=Decimal("1"), side=OrderSide.SELL)
        result = self._rm().check_order(order, virtual_positions=[], quote=Decimal("50000"))
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SELL_QTY

    def test_options_stay_long_only(self) -> None:
        order = OrderRequest(symbol="SPY250127C00608000", qty=Decimal("1"), side=OrderSide.SELL)
        result = self._rm().check_order(order, virtual_positions=[], quote=Decimal("1.50"))
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SELL_QTY

    def test_circuit_breaker_blocks_short_open(self) -> None:
        rm = self._rm(max_loss=Decimal("100"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("100"),
            realized_pnl=Decimal("-150"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_circuit_breaker_allows_closing_sell(self) -> None:
        rm = self._rm(max_loss=Decimal("100"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("10"))],
            quote=Decimal("100"),
            realized_pnl=Decimal("-150"),
        )
        assert result.passed

    def test_circuit_breaker_allows_cover_buy(self) -> None:
        rm = self._rm(max_loss=Decimal("100"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("-10"))],
            quote=Decimal("100"),
            realized_pnl=Decimal("-150"),
        )
        assert result.passed

    def test_circuit_breaker_blocks_buy_beyond_cover(self) -> None:
        rm = self._rm(max_loss=Decimal("100"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("15"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("-10"))],
            quote=Decimal("100"),
            realized_pnl=Decimal("-150"),
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_order_value_applies_to_short_portion_only(self) -> None:
        rm = self._rm(max_order_value=Decimal("600"))
        positions = [_make_position("AAPL", Decimal("10"))]
        within = OrderRequest(symbol="AAPL", qty=Decimal("15"), side=OrderSide.SELL)
        result = rm.check_order(within, virtual_positions=positions, quote=Decimal("100"))
        assert result.passed  # entry portion 5 * $100 = $500

        beyond = OrderRequest(symbol="AAPL", qty=Decimal("17"), side=OrderSide.SELL)
        result = rm.check_order(beyond, virtual_positions=positions, quote=Decimal("100"))
        assert not result.passed  # entry portion 7 * $100 = $700
        assert result.rejection_kind is RejectionKind.MAX_ORDER_VALUE

    def test_position_value_includes_pending_sells(self) -> None:
        rm = self._rm(max_position_value=Decimal("600"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("100"),
            pending_sell_qty=Decimal("5"),
        )
        assert not result.passed  # projected short |0 - 5 - 5| * $100 = $1,000
        assert result.rejection_kind is RejectionKind.MAX_POSITION_VALUE

    def test_exposure_counts_short_notional(self) -> None:
        rm = self._rm(max_exposure=Decimal("1000"))
        positions = [_make_position("MSFT", Decimal("5"), Decimal("150"))]  # $750 invested
        order = OrderRequest(symbol="AAPL", qty=Decimal("3"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=positions, quote=Decimal("100"))
        assert not result.passed  # $750 + $300 short = $1,050
        assert result.rejection_kind is RejectionKind.MAX_EXPOSURE

    def test_pending_buys_consume_cover_capacity(self) -> None:
        rm = self._rm(max_loss=Decimal("100"))
        order = OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("-10"))],
            quote=Decimal("100"),
            pending_buy_qty=Decimal("10"),
            realized_pnl=Decimal("-150"),
        )
        assert not result.passed  # pending buys already claim the full cover
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_blocked_symbol_short_rejected(self) -> None:
        rm = RiskManager(
            RiskLimits(allow_short=True, blocked_symbols=["GME"]), PortfolioRiskLimits()
        )
        order = OrderRequest(symbol="GME", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("20"))
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    def test_disabled_by_default(self) -> None:
        merged = RiskLimits().merge(RiskLimits())
        assert merged.allow_short is False

    def test_merge_strategy_override(self) -> None:
        merged = RiskLimits().merge(RiskLimits(allow_short=True))
        assert merged.allow_short is True


class TestCoverWithShortingOff:
    """A short can outlive allow_short (the setting removed while it is held, a
    position adjustment). A buy that only covers it still reduces risk, so no
    entry gate applies to it; the excess of a larger buy is an entry."""

    @staticmethod
    def _short() -> list[Position]:
        return [_make_position("AAPL", Decimal("-10"), Decimal("100"))]

    @staticmethod
    def _buy(qty: str, symbol: str = "AAPL") -> OrderRequest:
        return OrderRequest(symbol=symbol, qty=Decimal(qty), side=OrderSide.BUY)

    @pytest.mark.parametrize(
        ("limits", "portfolio", "state"),
        [
            (
                RiskLimits(max_loss=Decimal("100")),
                PortfolioRiskLimits(),
                {"realized_pnl": Decimal("-500")},
            ),
            (
                RiskLimits(max_drawdown=Decimal("0.1")),
                PortfolioRiskLimits(),
                {"current_drawdown": Decimal("0.2")},
            ),
            (
                RiskLimits(),
                PortfolioRiskLimits(max_account_drawdown=Decimal("0.1")),
                {"account_drawdown": Decimal("0.2")},
            ),
            (RiskLimits(allowed_symbols=["MSFT"]), PortfolioRiskLimits(), {}),
            (RiskLimits(blocked_symbols=["AAPL"]), PortfolioRiskLimits(), {}),
            (RiskLimits(max_exposure=Decimal("500")), PortfolioRiskLimits(), {}),
            (
                RiskLimits(),
                PortfolioRiskLimits(max_symbol_exposure=Decimal("500")),
                {"account_symbol_notional": Decimal("400"), "account_symbol_cap": Decimal("500")},
            ),
        ],
        ids=[
            "max_loss",
            "max_drawdown",
            "account_drawdown",
            "allowlist",
            "blocklist",
            "max_exposure",
            "account_symbol_cap",
        ],
    )
    def test_cover_passes(
        self, limits: RiskLimits, portfolio: PortfolioRiskLimits, state: dict[str, object]
    ) -> None:
        rm = RiskManager(limits, portfolio)
        for qty in ("4", "10"):
            result = rm.check_order(
                self._buy(qty),
                virtual_positions=self._short(),
                quote=Decimal("100"),
                **state,  # type: ignore[arg-type]
            )
            assert result.passed, (qty, result.reason)

    def test_buy_beyond_the_short_is_an_entry_for_the_excess(self) -> None:
        rm = RiskManager(RiskLimits(max_order_value=Decimal("600")), PortfolioRiskLimits())
        within = rm.check_order(
            self._buy("15"), virtual_positions=self._short(), quote=Decimal("100")
        )
        assert within.passed, within.reason  # entry part 5 x $100 = $500
        beyond = rm.check_order(
            self._buy("17"), virtual_positions=self._short(), quote=Decimal("100")
        )
        assert beyond.rejection_kind is RejectionKind.MAX_ORDER_VALUE  # 7 x $100 = $700

    def test_breaker_refuses_a_buy_beyond_the_short_whole(self) -> None:
        rm = RiskManager(RiskLimits(max_loss=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            self._buy("15"),
            virtual_positions=self._short(),
            quote=Decimal("100"),
            realized_pnl=Decimal("-500"),
        )
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_working_covers_use_up_the_short(self) -> None:
        rm = RiskManager(RiskLimits(max_loss=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            self._buy("5"),
            virtual_positions=self._short(),
            quote=Decimal("100"),
            pending_buy_qty=Decimal("10"),
            realized_pnl=Decimal("-500"),
        )
        assert result.rejection_kind is RejectionKind.MAX_LOSS

    def test_crypto_short_cover_passes(self) -> None:
        rm = RiskManager(RiskLimits(max_loss=Decimal("100")), PortfolioRiskLimits())
        result = rm.check_order(
            self._buy("1", "BTC/USD"),
            virtual_positions=[_make_position("BTC/USD", Decimal("-1"), Decimal("50000"))],
            quote=Decimal("50000"),
            realized_pnl=Decimal("-500"),
        )
        assert result.passed, result.reason

    def test_restricted_symbol_still_refuses_the_cover(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits(restricted_symbols=["AAPL"]))
        result = rm.check_order(
            self._buy("10"), virtual_positions=self._short(), quote=Decimal("100")
        )
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    def test_long_sell_passes_with_permissions_removed(self) -> None:
        rm = RiskManager(
            RiskLimits(max_loss=Decimal("100"), allowed_symbols=["MSFT"]), PortfolioRiskLimits()
        )
        result = rm.check_order(
            OrderRequest(symbol="AAPL", qty=Decimal("5"), side=OrderSide.SELL),
            virtual_positions=[_make_position("AAPL", Decimal("10"))],
            quote=Decimal("100"),
            realized_pnl=Decimal("-500"),
        )
        assert result.passed, result.reason


class TestBracketLegReservation:
    """An exit leg nets against the qty its unfilled bracket parent reserved."""

    def test_exit_leg_sells_against_unfilled_parent(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("263.50"),
            parent_reserved_qty=Decimal("5"),
        )
        assert result.passed, result.reason  # parent's 5 unfilled shares back the leg

    def test_naked_sell_still_blocked_without_reservation(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(order, virtual_positions=[], quote=Decimal("263.50"))
        assert not result.passed  # the default must not soften a plain naked sell
        assert result.rejection_kind is RejectionKind.SELL_QTY

    def test_exit_leg_beyond_parent_still_gated(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("20"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("263.50"),
            parent_reserved_qty=Decimal("5"),
        )
        assert not result.passed  # only the parent's 5 are covered
        assert result.rejection_kind is RejectionKind.SELL_QTY
        assert "only 5 available" in result.reason

    def test_partially_filled_parent_sums_with_position(self) -> None:
        rm = RiskManager(RiskLimits(), PortfolioRiskLimits())
        held = [_make_position("IBM", Decimal("3"), Decimal("250"))]
        within = rm.check_order(
            OrderRequest(symbol="IBM", qty=Decimal("5"), side=OrderSide.SELL),
            virtual_positions=held,
            quote=Decimal("263.50"),
            parent_reserved_qty=Decimal("2"),
        )
        assert within.passed, within.reason  # 3 filled + 2 still reserved
        beyond = rm.check_order(
            OrderRequest(symbol="IBM", qty=Decimal("6"), side=OrderSide.SELL),
            virtual_positions=held,
            quote=Decimal("263.50"),
            parent_reserved_qty=Decimal("2"),
        )
        assert not beyond.passed
        assert beyond.rejection_kind is RejectionKind.SELL_QTY
        assert "only 5 available" in beyond.reason

    def test_reservation_exempts_position_value_under_allow_short(self) -> None:
        limits = RiskLimits(allow_short=True, max_position_value=Decimal("1500.00"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("5"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("263.50"),
            pending_buy_notional={"IBM": Decimal("1250.00")},
            parent_reserved_qty=Decimal("5"),
        )
        # Without the reservation: 5 * 263.50 + 1250.00 = 2567.50 > 1500.00.
        assert result.passed, result.reason

    def test_leg_growth_beyond_parent_counts_as_short(self) -> None:
        limits = RiskLimits(allow_short=True, max_position_value=Decimal("1500.00"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("20"), side=OrderSide.SELL)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("263.50"),
            pending_buy_notional={"IBM": Decimal("1250.00")},
            parent_reserved_qty=Decimal("5"),
        )
        assert not result.passed  # |5 - 20| * 263.50 = 3952.50 + 1250.00 resting
        assert result.rejection_kind is RejectionKind.MAX_POSITION_VALUE

    def test_short_bracket_buy_leg_covers_parent_short(self) -> None:
        limits = RiskLimits(allow_short=True, max_loss=Decimal("100"))
        rm = RiskManager(limits, PortfolioRiskLimits())
        order = OrderRequest(symbol="IBM", qty=Decimal("5"), side=OrderSide.BUY)
        result = rm.check_order(
            order,
            virtual_positions=[],
            quote=Decimal("250"),
            parent_reserved_qty=Decimal("-5"),
            realized_pnl=Decimal("-150"),
        )
        # Covers the parent's resting short, so the breaker lets it through.
        assert result.passed, result.reason


_D = Decimal
_BUY, _SELL = OrderSide.BUY, OrderSide.SELL
_MKT, _LMT, _STP, _STL, _TRL = (
    OrderType.MARKET,
    OrderType.LIMIT,
    OrderType.STOP,
    OrderType.STOP_LIMIT,
    OrderType.TRAILING_STOP,
)


class TestCheckPrice:
    """An order is valued at the most it can fill at, slippage aside."""

    @pytest.mark.parametrize(
        ("side", "order_type", "limit", "stop", "trail", "may_short", "with_quote", "without"),
        [
            (_BUY, _MKT, None, None, None, False, "50", None),
            (_BUY, _LMT, "40", None, None, False, "40", "40"),
            (_BUY, _STL, "60", "55", None, False, "60", "60"),
            (_BUY, _STP, None, "100", None, False, "100", None),
            (_BUY, _STP, None, "40", None, False, "50", None),
            (_BUY, _TRL, None, None, "20", False, "60", None),
            (_SELL, _MKT, None, None, None, True, "50", None),
            (_SELL, _STP, None, "40", None, True, "50", None),
            (_SELL, _TRL, None, None, "20", True, "50", None),
            (_SELL, _LMT, "1", None, None, True, "50", None),
            (_SELL, _LMT, "70", None, None, True, "70", None),
            (_SELL, _STL, "45", "46", None, True, "50", None),
            (_SELL, _LMT, "40", None, None, False, "40", "40"),
            (_SELL, _MKT, None, None, None, False, "50", None),
        ],
        ids=[
            "buy-market",
            "buy-limit",
            "buy-stop-limit",
            "buy-stop-above-quote",
            "buy-stop-below-quote",
            "buy-trailing-stop",
            "short-market",
            "short-stop",
            "short-trailing-stop",
            "short-limit-under-quote",
            "short-limit-over-quote",
            "short-stop-limit",
            "long-only-sell-limit",
            "long-only-sell-market",
        ],
    )
    def test_rule(
        self,
        side: OrderSide,
        order_type: OrderType,
        limit: str | None,
        stop: str | None,
        trail: str | None,
        may_short: bool,
        with_quote: str,
        without: str | None,
    ) -> None:
        order = OrderRequest(
            symbol="XYZ",
            qty=_D("10"),
            side=side,
            order_type=order_type,
            limit_price=None if limit is None else _D(limit),
            stop_price=None if stop is None else _D(stop),
            trail_percent=None if trail is None else _D(trail),
        )
        assert check_price(order, _D("50"), may_short=may_short) == _D(with_quote)
        expected = None if without is None else _D(without)
        assert check_price(order, None, may_short=may_short) == expected


class TestOrderCheckedAtItsFillPrice:
    """``check_order`` gets the market's quote and values the order at its check price."""

    @staticmethod
    def _rm(limits: RiskLimits) -> RiskManager:
        return RiskManager(limits, PortfolioRiskLimits())

    def test_short_sale_without_a_quote_fails_closed(self) -> None:
        rm = self._rm(RiskLimits(allow_short=True, max_order_value=_D("100000")))
        order = OrderRequest(
            symbol="XYZ", qty=_D("10"), side=_SELL, order_type=_LMT, limit_price=_D("100")
        )
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.NO_PRICE_AVAILABLE
        assert result.reason == (
            "Cannot evaluate value-based risk limits — no price available. "
            "Retry when market data is available."
        )

    def test_buy_without_a_quote_is_still_told_to_use_a_limit(self) -> None:
        rm = self._rm(RiskLimits(allow_short=True, max_order_value=_D("100000")))
        order = OrderRequest(
            symbol="XYZ", qty=_D("10"), side=_BUY, order_type=_STP, stop_price=_D("100")
        )
        result = rm.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.reason == (
            "Cannot evaluate value-based risk limits — no price available. "
            "Use a limit order or retry when market data is available."
        )

    def test_closing_sell_needs_no_quote(self) -> None:
        rm = self._rm(
            RiskLimits(
                allow_short=True,
                max_order_value=_D("100"),
                max_position_value=_D("100"),
                max_exposure=_D("100"),
            )
        )
        order = OrderRequest(symbol="XYZ", qty=_D("10"), side=_SELL)
        result = rm.check_order(order, virtual_positions=[_make_position("XYZ", _D("10"))])
        assert result.passed, result.reason


class TestRestingShortSales:
    """What working sells would sell past the held long is a short on order: it
    reserves exposure and a position slot until it fills."""

    _FREE_ROOM = " — cancel any you no longer want, to free room)"

    @staticmethod
    def _short_sale() -> OrderRequest:
        return OrderRequest(
            symbol="QRS", qty=_D("8"), side=_SELL, order_type=_LMT, limit_price=_D("100")
        )

    def test_resting_short_sale_reserves_exposure(self) -> None:
        rm = RiskManager(
            RiskLimits(allow_short=True, max_exposure=_D("1000")), PortfolioRiskLimits()
        )
        result = rm.check_order(
            self._short_sale(),
            virtual_positions=[],
            quote=_D("90"),
            pending_sell_notional={"XYZ": PendingSells(_D("8"), _D("800"))},
        )
        assert not result.passed
        assert result.reason == (
            "Total exposure $1600.00 would exceed max_exposure $1000.00 (includes $800.00 "
            "reserved by your unfilled buy and short-sale orders" + self._FREE_ROOM
        )

    def test_resting_short_sale_holds_a_position_slot(self) -> None:
        rm = RiskManager(RiskLimits(allow_short=True, max_positions=1), PortfolioRiskLimits())
        result = rm.check_order(
            self._short_sale(),
            virtual_positions=[],
            quote=_D("90"),
            pending_sell_notional={"XYZ": PendingSells(_D("8"), _D("800"))},
        )
        assert not result.passed
        assert result.reason == (
            "Already at 1 positions (counting 1 new symbol(s) with unfilled buy or "
            "short-sale orders) — max_positions is 1"
        )

    def test_unfilled_short_bracket_counts_once(self) -> None:
        """Entry 10 at 100 with cover legs at 110 and 90 counts 1,100 whether the
        entry is working or filled: its legs cover it as they cover the filled short."""
        rm = RiskManager(
            RiskLimits(allow_short=True, max_exposure=_D("1000")), PortfolioRiskLimits()
        )
        order = OrderRequest(
            symbol="QRS", qty=_D("1"), side=_BUY, order_type=_LMT, limit_price=_D("100")
        )
        legs = {"XYZ": _D("1100")}
        working = rm.check_order(
            order,
            virtual_positions=[],
            pending_buy_notional=legs,
            pending_sell_notional={"XYZ": PendingSells(_D("10"), _D("1000"))},
        )
        filled = rm.check_order(
            order,
            virtual_positions=[_make_position("XYZ", _D("-10"), _D("100"))],
            pending_buy_notional=legs,
        )
        assert working.reason == (
            "Total exposure $1200.00 would exceed max_exposure $1000.00 (includes $1100.00 "
            "reserved by your unfilled buy and short-sale orders" + self._FREE_ROOM
        )
        assert filled.reason == (
            "Total exposure $1200.00 would exceed max_exposure $1000.00 (includes $100.00 "
            "reserved by your unfilled buy orders" + self._FREE_ROOM
        )

    def test_sell_within_the_held_long_reserves_nothing(self) -> None:
        rm = RiskManager(
            RiskLimits(allow_short=True, max_exposure=_D("2000")), PortfolioRiskLimits()
        )
        held = [_make_position("XYZ", _D("10"), _D("100"))]
        order = OrderRequest(
            symbol="QRS", qty=_D("9"), side=_BUY, order_type=_LMT, limit_price=_D("100")
        )
        within = rm.check_order(
            order,
            virtual_positions=held,
            pending_sell_notional={"XYZ": PendingSells(_D("10"), _D("1100"))},
        )
        assert within.passed, within.reason
        # A sell of 15 on a long of 10 opens a short of 5: a third of its notional.
        past = rm.check_order(
            order,
            virtual_positions=held,
            pending_sell_notional={"XYZ": PendingSells(_D("15"), _D("1650"))},
        )
        assert past.reason == (
            "Total exposure $2450.00 would exceed max_exposure $2000.00 (includes $550.00 "
            "reserved by your unfilled buy and short-sale orders" + self._FREE_ROOM
        )

    def test_long_only_session_ignores_resting_sells(self) -> None:
        rm = RiskManager(
            RiskLimits(max_exposure=_D("1000"), max_positions=1), PortfolioRiskLimits()
        )
        order = OrderRequest(
            symbol="QRS", qty=_D("9"), side=_BUY, order_type=_LMT, limit_price=_D("100")
        )
        result = rm.check_order(
            order,
            virtual_positions=[],
            pending_sell_notional={"XYZ": PendingSells(_D("8"), _D("800"))},
        )
        assert result.passed, result.reason


class TestTotalExposure:
    @staticmethod
    def _manager(cap: str = "2000", **limits: object) -> RiskManager:
        return RiskManager(
            RiskLimits.model_validate(limits),
            PortfolioRiskLimits(max_total_exposure=Decimal(cap)),
        )

    @staticmethod
    def _buy(qty: str) -> OrderRequest:
        return OrderRequest(
            symbol="AAPL",
            qty=Decimal(qty),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("100"),
        )

    def test_allows_up_to_the_cap(self) -> None:
        result = self._manager().check_order(
            self._buy("5"), virtual_positions=[], account_exposure=Decimal("1500")
        )
        assert result.passed

    def test_refuses_past_the_cap(self) -> None:
        result = self._manager().check_order(
            self._buy("6"), virtual_positions=[], account_exposure=Decimal("1500")
        )
        assert result.rejection_kind is RejectionKind.TOTAL_EXPOSURE
        assert "$500.00 of room is left under the limit" in result.reason

    def test_refuses_an_order_it_cannot_value(self) -> None:
        order = OrderRequest(symbol="AAPL", qty=Decimal("1"), side=OrderSide.BUY)
        result = self._manager().check_order(order, virtual_positions=[])
        assert result.rejection_kind is RejectionKind.NO_PRICE_AVAILABLE

    def test_exits_pass_when_over_the_cap(self) -> None:
        order = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.SELL)
        result = self._manager().check_order(
            order,
            virtual_positions=[_make_position("AAPL", Decimal("10"))],
            account_exposure=Decimal("9000"),
        )
        assert result.passed

    def test_disables_shorting_the_strategy_allows(self) -> None:
        rm = self._manager(allow_short=True)
        order = OrderRequest(
            symbol="AAPL",
            qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("100"),
        )
        result = rm.check_order(order, virtual_positions=[])
        assert not rm.can_short("AAPL")
        assert result.rejection_kind is RejectionKind.SELL_QTY

    def test_applies_to_contracts(self) -> None:
        result = self._manager("100").check_contract_order(
            ticker="MKT",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            count=Decimal("10"),
            price_dollars=Decimal("0.60"),
            virtual_positions=[],
            account_exposure=Decimal("95"),
        )
        assert result.rejection_kind is RejectionKind.TOTAL_EXPOSURE

    def test_cap_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="max_total_exposure must be positive"):
            PortfolioRiskLimits(max_total_exposure=Decimal("0"))
