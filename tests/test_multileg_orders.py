"""Tests for multi-leg (mleg) options orders.

Covers:
- ``MultilegOrderRequest`` validator (any 2-4 leg bounded spread).
- ``compute_spread_max_loss`` payoff-graph math across common shapes.
- ``_build_multileg_body`` produces the exact wire shape the broker expects.
- ``parse_order`` populates ``position_intent`` and ``ratio_qty`` on legs.
- ``AlpacaBroker.submit_multileg_order`` forwards to the underlying client.
- ``RiskManager.check_multileg_order`` enforces the cost-basis cap and allowlist.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastmcp.exceptions import ToolError, ValidationError
from fastmcp.tools import Tool

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import _build_multileg_body, parse_order
from printer.brokers.alpaca.reconcile import _build_orphan_broker_infos
from printer.config import PortfolioRiskLimits, RiskLimits
from printer.core.risk import (
    RejectionKind,
    RiskManager,
    compute_risk_utilization,
    compute_spread_max_loss,
)
from printer.core.virtual_book import VirtualBook, session_order_prefix
from printer.mcp.state import EquityServerState, OptionsServerState, StockServerState
from printer.mcp.tools.market import options as options_tools
from printer.mcp.tools.market.execution import (
    close_position_impl,
    place_order_impl,
    place_spread_impl,
    replace_order_impl,
)
from printer.mcp.tools.market.risk_context import collect_portfolio_risk_context
from printer.scripted.base import _to_jsonable
from printer.support.alerts import NOOP_ALERTS, AlertEvent
from printer.support.types import MarketType, OptionType
from printer.support.utils import ZERO, symbol_list_key
from printer.tracking.models import OrderLog
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    MultilegLeg,
    MultilegOrderRequest,
    Order,
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionIntent,
    TimeInForce,
    build_strategy_account,
    options_close_intent,
    position_values,
    spread_order_max_loss,
    worst_intrinsic,
)
from tests.helpers import make_base_state_kwargs, make_ctx, make_settings


@pytest.fixture
async def vbook() -> AsyncIterator[VirtualBook]:
    store = await TrackingStore.create(db_path=Path(":memory:"))
    try:
        yield VirtualBook(store)
    finally:
        await store.close()


def _make_options_state(
    vbook: VirtualBook,
    broker: Any,
    *,
    risk_limits: RiskLimits | None = None,
    session_id: str = "sid",
    cycle_id: str | None = "cyc",
) -> OptionsServerState:
    tracker = MagicMock()
    tracker.get_session_realized_pnl = AsyncMock(return_value=Decimal("0"))
    tracker.get_pending_buy_notional_by_symbol = AsyncMock(return_value={})
    tracker.get_current_drawdown = AsyncMock(return_value=Decimal("0"))
    tracker.get_account_drawdown = AsyncMock(return_value=Decimal("0"))
    tracker.log_tool_call = AsyncMock(return_value=None)
    return OptionsServerState(
        settings=MagicMock(portfolio_risk=PortfolioRiskLimits()),
        risk=RiskManager(risk_limits or RiskLimits(), PortfolioRiskLimits()),
        tracker=tracker,
        virtual_book=vbook,
        alert_manager=NOOP_ALERTS,
        cycle_id=cycle_id,
        session_id=session_id,
        strategy_name="strat",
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


def _vertical(
    *,
    root: str = "SPY",
    long_strike: str = "00800000",
    short_strike: str = "00805000",
    qty: int = 1,
    limit_price: str = "0.50",
) -> MultilegOrderRequest:
    return MultilegOrderRequest(
        legs=[
            MultilegLeg(
                symbol=f"{root}260529C{long_strike}",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            ),
            MultilegLeg(
                symbol=f"{root}260529C{short_strike}",
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_OPEN,
            ),
        ],
        qty=qty,
        limit_price=Decimal(limit_price),
    )


# ── MultilegOrderRequest validator ────────────────────────────────────────


class TestMultilegOrderRequestValidator:
    def test_canonical_call_vertical_accepted(self) -> None:
        req = _vertical()
        assert req.qty == 1
        assert req.limit_price == Decimal("0.50")
        assert req.time_in_force is TimeInForce.DAY
        assert req.underlying == "SPY"

    def test_put_vertical_accepted(self) -> None:
        req = MultilegOrderRequest(
            legs=[
                MultilegLeg(
                    symbol="SPY260529P00700000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
                MultilegLeg(
                    symbol="SPY260529P00695000",
                    side=OrderSide.SELL,
                    position_intent=PositionIntent.SELL_TO_OPEN,
                ),
            ],
            qty=1,
            limit_price=Decimal("0.45"),
        )
        assert req.underlying == "SPY"

    def test_one_leg_rejected(self) -> None:
        with pytest.raises(ValueError, match="2-4 legs"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    def test_five_legs_rejected(self) -> None:
        with pytest.raises(ValueError, match="2-4 legs"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol=f"SPY260529C0080{i}000",
                        side=OrderSide.BUY if i % 2 == 0 else OrderSide.SELL,
                        position_intent=PositionIntent.BUY_TO_OPEN
                        if i % 2 == 0
                        else PositionIntent.SELL_TO_OPEN,
                    )
                    for i in range(5)
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    def test_mismatched_underlying_rejected(self) -> None:
        with pytest.raises(ValueError, match="all legs must share underlying"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="QQQ260529C00500000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    def test_mismatched_expiry_rejected(self) -> None:
        with pytest.raises(ValueError, match="all legs must share expiry"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="SPY260605C00805000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    async def test_leg_side_must_match_intent(self) -> None:
        with pytest.raises(ValueError, match="position_intent buy_to_open doesn't match side sell"):
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.SELL,
                position_intent=PositionIntent.BUY_TO_OPEN,
            )
        impl = AsyncMock()
        legs = [
            {"symbol": "SPY260529C00800000", "side": "sell", "position_intent": "buy_to_open"},
            {"symbol": "SPY260529C00805000", "side": "sell", "position_intent": "sell_to_open"},
        ]
        with (
            patch.object(options_tools, "place_spread_impl", impl),
            pytest.raises(ValidationError, match="doesn't match side sell"),
        ):
            await Tool.from_function(options_tools.place_option_spread).run(
                {"legs": legs, "qty": 1, "limit_price": -4.0}
            )
        impl.assert_not_awaited()

    def test_mixed_option_type_accepted(self) -> None:
        """Iron condors and straddles need mixed call+put legs."""
        req = MultilegOrderRequest(
            legs=[
                MultilegLeg(
                    symbol="SPY260529C00800000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
                MultilegLeg(
                    symbol="SPY260529P00800000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
            ],
            qty=1,
            limit_price=Decimal("5.00"),
        )
        assert req.underlying == "SPY"

    def test_credit_accepted(self) -> None:
        """Credit verticals: net premium is negative."""
        req = MultilegOrderRequest(
            legs=[
                MultilegLeg(
                    symbol="SPY260529C00805000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
                MultilegLeg(
                    symbol="SPY260529C00800000",
                    side=OrderSide.SELL,
                    position_intent=PositionIntent.SELL_TO_OPEN,
                ),
            ],
            qty=1,
            limit_price=Decimal("-1.50"),
        )
        assert req.limit_price == Decimal("-1.50")

    def test_zero_cost_accepted(self) -> None:
        """Zero net cost (collar / par spread)."""
        req = MultilegOrderRequest(
            legs=[
                MultilegLeg(
                    symbol="SPY260529C00800000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
                MultilegLeg(
                    symbol="SPY260529C00810000",
                    side=OrderSide.SELL,
                    position_intent=PositionIntent.SELL_TO_OPEN,
                ),
            ],
            qty=1,
            limit_price=Decimal("0"),
        )
        assert req.limit_price == ZERO

    def test_naked_short_call_rejected(self) -> None:
        """Single sell_to_open call with no covering long → unbounded."""
        with pytest.raises(ValueError, match="net short call"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="SPY260529P00700000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("1.00"),
            )

    def test_naked_short_put_rejected(self) -> None:
        with pytest.raises(ValueError, match="net short put"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529P00800000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="SPY260529C00900000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("1.00"),
            )

    def test_call_ratio_backspread_rejected(self) -> None:
        """1 long + 2 short calls → net_call = -1 → unbounded."""
        with pytest.raises(ValueError, match="net short call"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="SPY260529C00810000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                        ratio_qty=2,
                    ),
                ],
                qty=1,
                limit_price=Decimal("1.00"),
            )

    def test_non_canonical_ratio_rejected(self) -> None:
        """2:2 should be 1:1; validator gives the divisor in the error."""
        with pytest.raises(ValueError, match=r"GCD=2.*divide all ratios by 2"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                        ratio_qty=2,
                    ),
                    MultilegLeg(
                        symbol="SPY260529C00805000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                        ratio_qty=2,
                    ),
                ],
                qty=1,
                limit_price=Decimal("1.00"),
            )

    def test_zero_ratio_rejected(self) -> None:
        with pytest.raises(ValueError, match="greater than or equal to 1"):
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
                ratio_qty=0,
            )

    def test_close_intent_rejected(self) -> None:
        """Mleg path is for opening only — close intents are nonsensical here."""
        with pytest.raises(ValueError, match="multi-leg legs must be opens"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY260529C00800000",
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_CLOSE,
                    ),
                    MultilegLeg(
                        symbol="SPY260529C00805000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    def test_equity_leg_rejected(self) -> None:
        with pytest.raises(ValueError, match="OCC option format"):
            MultilegOrderRequest(
                legs=[
                    MultilegLeg(
                        symbol="SPY",  # equity, not OCC
                        side=OrderSide.BUY,
                        position_intent=PositionIntent.BUY_TO_OPEN,
                    ),
                    MultilegLeg(
                        symbol="SPY260529C00805000",
                        side=OrderSide.SELL,
                        position_intent=PositionIntent.SELL_TO_OPEN,
                    ),
                ],
                qty=1,
                limit_price=Decimal("0.50"),
            )

    def test_butterfly_1_2_1_ratio_accepted(self) -> None:
        """Long call butterfly: 1:2:1 ratios, GCD=1, net_call=0 (bounded)."""
        req = MultilegOrderRequest(
            legs=[
                MultilegLeg(
                    symbol="SPY260529C00795000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
                MultilegLeg(
                    symbol="SPY260529C00800000",
                    side=OrderSide.SELL,
                    position_intent=PositionIntent.SELL_TO_OPEN,
                    ratio_qty=2,
                ),
                MultilegLeg(
                    symbol="SPY260529C00805000",
                    side=OrderSide.BUY,
                    position_intent=PositionIntent.BUY_TO_OPEN,
                ),
            ],
            qty=1,
            limit_price=Decimal("1.00"),
        )
        assert len(req.legs) == 3


# ── _build_multileg_body wire shape ───────────────────────────────────────


class TestBuildMultilegBody:
    def test_canonical_shape(self) -> None:
        req = _vertical(qty=5, limit_price="0.45")
        body = _build_multileg_body(req)
        assert body == {
            "order_class": "mleg",
            "qty": "5",
            "type": "limit",
            "limit_price": "0.45",
            "time_in_force": "day",
            "legs": [
                {
                    "symbol": "SPY260529C00800000",
                    "side": "buy",
                    "position_intent": "buy_to_open",
                    "ratio_qty": "1",
                },
                {
                    "symbol": "SPY260529C00805000",
                    "side": "sell",
                    "position_intent": "sell_to_open",
                    "ratio_qty": "1",
                },
            ],
        }

    def test_includes_client_order_id_when_set(self) -> None:
        req = _vertical()
        req2 = req.model_copy(update={"client_order_id": "ptr-test-001"})
        body = _build_multileg_body(req2)
        assert body["client_order_id"] == "ptr-test-001"


# ── parse_order on an Alpaca mleg response ────────────────────────────────


# The shape POST /v2/orders returns for an mleg order (ids are synthetic).
_ALPACA_MLEG_RESPONSE: dict[str, object] = {
    "id": "7ebd0641-903a-403e-b8c7-8e5ec6fc0eac",
    "client_order_id": "78bdb878-2c84-43b3-84f2-ef6829422966",
    "symbol": "",
    "asset_class": "",
    "qty": "1",
    "filled_qty": "0",
    "side": "",
    "order_type": "limit",
    "type": "limit",
    "time_in_force": "day",
    "limit_price": "0.01",
    "stop_price": None,
    "status": "accepted",
    "extended_hours": False,
    "order_class": "mleg",
    "legs": [
        {
            "id": "eec1ad99-fa9b-4d60-9f8d-cbe88aa89900",
            "client_order_id": "42c31e84-f4e0-41c3-beef-923a467bb58f",
            "symbol": "SPY260529C00800000",
            "asset_class": "us_option",
            "qty": "1",
            "filled_qty": "0",
            "side": "buy",
            "order_type": "limit",
            "type": "limit",
            "time_in_force": "day",
            "status": "accepted",
            "extended_hours": False,
            "order_class": "mleg",
            "position_intent": "buy_to_open",
            "ratio_qty": "1",
            "limit_price": None,
            "stop_price": None,
        },
        {
            "id": "3a5ae288-5514-447b-83ca-5f5c10d0de66",
            "client_order_id": "dd9a7a46-eb47-4e2c-a50f-d7999ca5101c",
            "symbol": "SPY260529C00805000",
            "asset_class": "us_option",
            "qty": "1",
            "filled_qty": "0",
            "side": "sell",
            "order_type": "limit",
            "type": "limit",
            "time_in_force": "day",
            "status": "accepted",
            "extended_hours": False,
            "order_class": "mleg",
            "position_intent": "sell_to_open",
            "ratio_qty": "1",
            "limit_price": None,
            "stop_price": None,
        },
    ],
}


class TestParseOrderMleg:
    def test_parent_has_none_symbol_and_legs(self) -> None:
        order = parse_order(_ALPACA_MLEG_RESPONSE)
        # Mleg parents have no real symbol/side — broker returns empty strings,
        # which we map to None so consumers can branch cleanly.
        assert order.symbol is None
        assert order.side is None
        assert order.order_class is OrderClass.MLEG
        assert order.status is OrderStatus.ACCEPTED
        assert order.qty == Decimal("1")
        assert order.limit_price == Decimal("0.01")
        assert order.legs is not None
        assert len(order.legs) == 2

    def test_legs_carry_position_intent_and_ratio_qty(self) -> None:
        order = parse_order(_ALPACA_MLEG_RESPONSE)
        assert order.legs is not None
        long_leg, short_leg = order.legs
        assert long_leg.symbol == "SPY260529C00800000"
        assert long_leg.side is OrderSide.BUY
        assert long_leg.position_intent is PositionIntent.BUY_TO_OPEN
        assert long_leg.ratio_qty == 1
        assert short_leg.position_intent is PositionIntent.SELL_TO_OPEN
        assert short_leg.ratio_qty == 1


# ── Broker adapter forwards to client ─────────────────────────────────────


@pytest.fixture
def alpaca() -> AlpacaBroker:
    broker = AlpacaBroker(make_settings())
    broker._client = AsyncMock()  # type: ignore[assignment]
    return broker


class TestAlpacaSubmitMultileg:
    async def test_forwards_request_to_client(self, alpaca: AlpacaBroker) -> None:
        req = _vertical()
        await alpaca.submit_multileg_order(req)
        alpaca._client.submit_multileg_order.assert_awaited_once_with(req)  # type: ignore[attr-defined]


# ── Risk check ────────────────────────────────────────────────────────────


def _risk(**overrides: object) -> RiskManager:
    return RiskManager(RiskLimits.model_validate(overrides), PortfolioRiskLimits())


class TestCheckMultilegOrder:
    def test_passes_default_limits(self) -> None:
        risk = _risk()
        result = risk.check_multileg_order(
            _vertical(qty=1, limit_price="0.50"), virtual_positions=[]
        )
        assert result.passed, result.reason

    def test_blocked_underlying_rejected(self) -> None:
        risk = _risk(blocked_symbols=["SPY"])
        result = risk.check_multileg_order(_vertical(), virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_BLOCKED

    def test_restricted_underlying_rejected(self) -> None:
        risk = RiskManager(RiskLimits(), PortfolioRiskLimits(restricted_symbols=["SPY"]))
        result = risk.check_multileg_order(_vertical(), virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.SYMBOL_RESTRICTED

    @pytest.mark.parametrize(
        ("root", "entry"),
        [("ACME7", "ACME"), ("BRKB", "BRK.B"), ("BRKB", "BRK-B"), ("BRKB", "BRKB")],
    )
    @pytest.mark.parametrize(
        ("field", "kind"),
        [
            ("restricted_symbols", RejectionKind.SYMBOL_RESTRICTED),
            ("blocked_symbols", RejectionKind.SYMBOL_BLOCKED),
            ("allowed_symbols", None),
        ],
    )
    def test_spread_is_gated_by_its_ticker_in_any_spelling(
        self, root: str, entry: str, field: str, kind: RejectionKind | None
    ) -> None:
        # ACME7 is ACME's option root after a corporate action; options on BRK.B trade
        # under the OCC root BRKB.
        if field == "restricted_symbols":
            risk = RiskManager(RiskLimits(), PortfolioRiskLimits(restricted_symbols=[entry]))
        else:
            risk = RiskManager(RiskLimits.model_validate({field: [entry]}), PortfolioRiskLimits())
        result = risk.check_multileg_order(_vertical(root=root), virtual_positions=[])
        assert result.rejection_kind is kind, result.reason
        if kind is not None:
            assert result.reason.startswith(f"Symbol {symbol_list_key(entry)} is ")

    def test_max_order_value_enforced_on_cost_basis(self) -> None:
        # 1 spread x $0.50 x 100 = $50 max loss. max_order_value=$10 should fail.
        risk = _risk(max_order_value="10")
        result = risk.check_multileg_order(
            _vertical(qty=1, limit_price="0.50"), virtual_positions=[]
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_ORDER_VALUE

    def test_max_order_value_passes_when_within_limit(self) -> None:
        # 1 spread x $0.10 x 100 = $10 max loss; max_order_value=$50 should pass.
        risk = _risk(max_order_value="50")
        result = risk.check_multileg_order(
            _vertical(qty=1, limit_price="0.10"), virtual_positions=[]
        )
        assert result.passed, result.reason


# ── DTE bounds + naked-short guard ─────────────────────────────────────────


def _occ_relative_to_today(*, days: int, strike: str = "00500000", call: bool = True) -> str:
    """Build an OCC option symbol whose expiry is *days* days from today (ET)."""
    from datetime import datetime, timedelta

    from printer.trading.sessions import ET

    expiry = (datetime.now(ET).date() + timedelta(days=days)).strftime("%y%m%d")
    cp = "C" if call else "P"
    return f"SPY{expiry}{cp}{strike}"


class TestDteBounds:
    def test_within_band_passes(self) -> None:
        risk = _risk(min_dte_days=5, max_dte_days=60)
        leg_long = MultilegLeg(
            symbol=_occ_relative_to_today(days=20, strike="00800000"),
            side=OrderSide.BUY,
            position_intent=PositionIntent.BUY_TO_OPEN,
        )
        leg_short = MultilegLeg(
            symbol=_occ_relative_to_today(days=20, strike="00805000"),
            side=OrderSide.SELL,
            position_intent=PositionIntent.SELL_TO_OPEN,
        )
        req = MultilegOrderRequest(legs=[leg_long, leg_short], qty=1, limit_price=Decimal("0.50"))
        result = risk.check_multileg_order(req, virtual_positions=[])
        assert result.passed, result.reason

    def test_below_min_rejected(self) -> None:
        risk = _risk(min_dte_days=14)
        leg_long = MultilegLeg(
            symbol=_occ_relative_to_today(days=3, strike="00800000"),
            side=OrderSide.BUY,
            position_intent=PositionIntent.BUY_TO_OPEN,
        )
        leg_short = MultilegLeg(
            symbol=_occ_relative_to_today(days=3, strike="00805000"),
            side=OrderSide.SELL,
            position_intent=PositionIntent.SELL_TO_OPEN,
        )
        req = MultilegOrderRequest(legs=[leg_long, leg_short], qty=1, limit_price=Decimal("0.50"))
        result = risk.check_multileg_order(req, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.DTE_OUT_OF_RANGE

    def test_above_max_rejected(self) -> None:
        risk = _risk(max_dte_days=30)
        order = OrderRequest(
            symbol=_occ_relative_to_today(days=120, strike="00800000"),
            qty=Decimal("1"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.50"),
        )
        result = risk.check_order(order, virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.DTE_OUT_OF_RANGE

    def test_sell_exempt(self) -> None:
        risk = _risk(min_dte_days=14)
        sym = _occ_relative_to_today(days=3, strike="00800000")
        order = OrderRequest(
            symbol=sym,
            qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.50"),
        )
        # Provide a matching long position so the sell isn't rejected for sell_qty.
        pos = Position(
            symbol=sym,
            qty=Decimal("1"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("1"),
            cost_basis=Decimal("1"),
            realized_pnl=Decimal("0"),
        )
        result = risk.check_order(order, virtual_positions=[pos], quote=Decimal("1.50"))
        assert result.passed, result.reason

    def test_evening_utc_overlap_uses_et_date(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """At 9pm ET the UTC date is already tomorrow — DTE must use the ET date."""
        from datetime import datetime

        from printer.trading.sessions import ET
        from tests.helpers import frozen_datetime

        # 2026-07-08 21:00 ET == 2026-07-09 01:00 UTC.
        monkeypatch.setattr(
            "printer.core.risk.datetime",
            frozen_datetime(datetime(2026, 7, 8, 21, 0, tzinfo=ET)),
        )

        def _order(occ: str) -> OrderRequest:
            return OrderRequest(
                symbol=occ,
                qty=Decimal("1"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.50"),
            )

        # Expires tomorrow ET (Jul 9) → DTE 1; the UTC date would say 0 and reject.
        risk = _risk(min_dte_days=1)
        result = risk.check_order(_order("SPY260709C00500000"), virtual_positions=[])
        assert result.passed, result.reason

        # Expires 2 ET days out → DTE 2; the UTC date would say 1 and let it pass.
        risk = _risk(max_dte_days=1)
        result = risk.check_order(_order("SPY260710C00500000"), virtual_positions=[])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.DTE_OUT_OF_RANGE

    def test_non_option_symbol_skipped(self) -> None:
        risk = _risk(min_dte_days=14, max_dte_days=30)
        order = OrderRequest(
            symbol="AAPL",
            qty=Decimal("1"),
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
        )
        result = risk.check_order(order, virtual_positions=[])
        assert result.passed, result.reason


class TestSellToOpenGuard:
    def test_orderrequest_rejects_sell_to_open(self) -> None:
        with pytest.raises(ValueError, match="sell_to_open is not allowed"):
            OrderRequest(
                symbol="SPY260529C00800000",
                qty=Decimal("1"),
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.50"),
                position_intent=PositionIntent.SELL_TO_OPEN,
            )

    def test_orderrequest_accepts_sell_to_close(self) -> None:
        OrderRequest(
            symbol="SPY260529C00800000",
            qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1.50"),
            position_intent=PositionIntent.SELL_TO_CLOSE,
        )

    def test_buy_with_sell_to_close_rejected(self) -> None:
        """side=BUY with SELL_TO_CLOSE intent — broker would reject opaquely."""
        with pytest.raises(ValueError, match="doesn't match side"):
            OrderRequest(
                symbol="SPY260529C00800000",
                qty=Decimal("1"),
                side=OrderSide.BUY,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.50"),
                position_intent=PositionIntent.SELL_TO_CLOSE,
            )

    def test_sell_with_buy_to_close_rejected(self) -> None:
        """side=SELL with BUY_TO_CLOSE intent — broker would reject opaquely."""
        with pytest.raises(ValueError, match="doesn't match side"):
            OrderRequest(
                symbol="SPY260529C00805000",
                qty=Decimal("1"),
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                limit_price=Decimal("1.50"),
                position_intent=PositionIntent.BUY_TO_CLOSE,
            )


# ── Pydantic argument serialization through ScriptContext.call_tool ────────


class TestScriptContextSerialization:
    """ScriptContext.call_tool must coerce Pydantic models in args to JSON dicts.

    Without this, ``json.dumps(args, default=str)`` produces Python repr strings
    and the MCP server-side validator rejects them. Regression guard for the
    typed-tools-typed-list-of-models codegen path.
    """

    def test_to_jsonable_unwraps_pydantic_models(self) -> None:
        """Direct unit on the helper that fixes the serialization bug."""
        leg_a = MultilegLeg(
            symbol="SPY260529C00800000",
            side=OrderSide.BUY,
            position_intent=PositionIntent.BUY_TO_OPEN,
        )
        leg_b = MultilegLeg(
            symbol="SPY260529C00805000",
            side=OrderSide.SELL,
            position_intent=PositionIntent.SELL_TO_OPEN,
        )

        out = _to_jsonable({"legs": [leg_a, leg_b], "qty": 1, "limit_price": 0.5})

        assert isinstance(out["legs"], list)
        assert all(isinstance(leg, dict) for leg in out["legs"])
        assert out["legs"][0]["symbol"] == "SPY260529C00800000"
        assert out["legs"][0]["position_intent"] == "buy_to_open"
        assert out["legs"][0]["ratio_qty"] == 1
        assert out["qty"] == 1
        assert out["limit_price"] == 0.5


# ── close_position_impl pins position_intent on options closes ─────────────


class TestClosePositionIntent:
    """close_option_position must pass explicit BUY_TO_CLOSE / SELL_TO_CLOSE on
    OCC symbols so the broker doesn't infer a fresh open against a short leg.
    """

    @staticmethod
    async def _run_close(
        symbol: str, position_qty: Decimal, market: MarketType = MarketType.OPTIONS
    ) -> Any:
        """Drive close_position_impl with a stubbed state and capture the OrderRequest."""
        from unittest.mock import AsyncMock as _AsyncMock
        from unittest.mock import patch

        side = OrderSide.BUY if position_qty > 0 else OrderSide.SELL
        pos = Position(
            symbol=symbol,
            qty=position_qty,
            side=side,
            avg_entry_price=Decimal("1"),
            cost_basis=abs(position_qty),
            realized_pnl=Decimal("0"),
        )
        order_response = Order(
            id="oid",
            symbol=symbol,
            qty=abs(position_qty),
            filled_qty=abs(position_qty),
            side=OrderSide.SELL if position_qty > 0 else OrderSide.BUY,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("1"),
        )
        captured: dict[str, Any] = {}

        async def fake_execute_broker_call(*args: Any, **kw: Any) -> Any:
            captured["req"] = kw["broker_fn"].args[0]
            return order_response

        vbook = _AsyncMock()
        vbook.get_position.return_value = pos
        vbook.get_positions.return_value = [pos]
        vbook.get_session_orders.return_value = []
        vbook.get_open_symbol_orders.return_value = []
        vbook.generate_client_order_id = MagicMock(return_value="ptr-test")
        # Sync method returning a real lock — AsyncMock would hand back a coroutine.
        vbook.session_order_lock = MagicMock(return_value=asyncio.Lock())

        broker = MagicMock()
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))

        state = MagicMock()
        state.broker = broker
        state.virtual_book = vbook
        state.market = market
        state.session_id = "sid"
        state.strategy_name = "strat"
        state.cycle_id = "cyc"
        state.default_time_in_force = TimeInForce.DAY

        with (
            patch("printer.mcp.tools.market.execution.get_state", return_value=state),
            patch("printer.mcp.tools.market.execution.check_writable"),
            patch(
                "printer.mcp.tools.market.execution.execute_broker_call",
                side_effect=fake_execute_broker_call,
            ),
            patch(
                "printer.mcp.tools.market.execution.record_vbook_order_and_fill", new=_AsyncMock()
            ),
        ):
            await close_position_impl(None, symbol=symbol, market=market)  # type: ignore[arg-type]
        return captured["req"]

    async def test_long_option_close_uses_sell_to_close(self) -> None:
        req = await self._run_close("SPY260529C00800000", Decimal("1"))
        assert req.position_intent is PositionIntent.SELL_TO_CLOSE

    async def test_short_option_close_uses_buy_to_close(self) -> None:
        req = await self._run_close("SPY260529C00805000", Decimal("-1"))
        assert req.position_intent is PositionIntent.BUY_TO_CLOSE

    async def test_equity_close_has_no_position_intent(self) -> None:
        req = await self._run_close("AAPL", Decimal("10"), MarketType.STOCKS)
        assert req.position_intent is None


class TestOptionsCloseIntentHelper:
    """Direct unit tests for options_close_intent — covers all 3 close paths."""

    def test_options_long_close_returns_sell_to_close(self) -> None:
        assert (
            options_close_intent("SPY260529C00800000", OrderSide.SELL)
            is PositionIntent.SELL_TO_CLOSE
        )

    def test_options_short_close_returns_buy_to_close(self) -> None:
        assert (
            options_close_intent("SPY260529C00800000", OrderSide.BUY) is PositionIntent.BUY_TO_CLOSE
        )

    def test_equity_returns_none(self) -> None:
        assert options_close_intent("AAPL", OrderSide.SELL) is None
        assert options_close_intent("AAPL", OrderSide.BUY) is None

    def test_crypto_returns_none(self) -> None:
        assert options_close_intent("BTC/USD", OrderSide.SELL) is None


class TestAlpacaBrokerClosePosition:
    """AlpacaBroker.close_position must pin position_intent on options."""

    @pytest.fixture
    def broker(self) -> AlpacaBroker:
        b = AlpacaBroker(make_settings())
        b._client = AsyncMock()  # type: ignore[assignment]
        return b

    async def test_long_option_close(self, broker: AlpacaBroker) -> None:
        await broker.close_position(
            "SPY260529C00800000", Decimal("1"), is_long=True, client_order_id="ptr-test-c"
        )
        req = broker._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.position_intent is PositionIntent.SELL_TO_CLOSE

    async def test_short_option_close(self, broker: AlpacaBroker) -> None:
        await broker.close_position(
            "SPY260529C00805000", Decimal("1"), is_long=False, client_order_id="ptr-test-c"
        )
        req = broker._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.position_intent is PositionIntent.BUY_TO_CLOSE

    async def test_stock_close_has_no_intent(self, broker: AlpacaBroker) -> None:
        await broker.close_position(
            "AAPL", Decimal("10"), is_long=True, client_order_id="ptr-test-c"
        )
        req = broker._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.position_intent is None


# ── compute_spread_max_loss payoff math ────────────────────────────────────


def _leg(*, strike: int, call: bool, buy: bool, ratio_qty: int = 1) -> MultilegLeg:
    """Build an OCC leg with strike and call/put encoded in the symbol.

    OCC strike is 8 digits = strike-price * 1000, zero-padded.
    """
    occ_strike = f"{strike * 1000:08d}"
    cp = "C" if call else "P"
    return MultilegLeg(
        symbol=f"SPY260529{cp}{occ_strike}",
        side=OrderSide.BUY if buy else OrderSide.SELL,
        position_intent=PositionIntent.BUY_TO_OPEN if buy else PositionIntent.SELL_TO_OPEN,
        ratio_qty=ratio_qty,
    )


def _spread(
    *, legs: list[MultilegLeg], qty: int = 1, limit_price: str = "0.00"
) -> MultilegOrderRequest:
    return MultilegOrderRequest(legs=legs, qty=qty, limit_price=Decimal(limit_price))


def test_total_exposure_cap_counts_a_spreads_max_loss() -> None:
    rm = RiskManager(RiskLimits(), PortfolioRiskLimits(max_total_exposure=Decimal("450")))
    spread = _spread(
        legs=[_leg(strike=95, call=False, buy=True), _leg(strike=100, call=False, buy=False)],
        limit_price="-1.00",
    )
    assert rm.check_multileg_order(
        spread, virtual_positions=[], account_exposure=Decimal("50")
    ).passed
    refused = rm.check_multileg_order(spread, virtual_positions=[], account_exposure=Decimal("51"))
    assert refused.rejection_kind is RejectionKind.TOTAL_EXPOSURE


class TestComputeSpreadMaxLoss:
    def test_debit_call_vertical(self) -> None:
        # Long 100C / short 105C, $1 debit → max loss = $100 per spread
        spread = _spread(
            legs=[_leg(strike=100, call=True, buy=True), _leg(strike=105, call=True, buy=False)],
            limit_price="1.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("100")

    def test_credit_put_vertical(self) -> None:
        # Long 95P / short 100P, $1 credit → max loss = (5 - 1) * 100 = $400
        spread = _spread(
            legs=[_leg(strike=95, call=False, buy=True), _leg(strike=100, call=False, buy=False)],
            limit_price="-1.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("400")

    def test_iron_condor(self) -> None:
        # Long 80P / short 90P / short 110C / long 120C, $2 credit
        # Wider wing = 10 (both 10 wide) → max loss = (10 - 2) * 100 = $800
        spread = _spread(
            legs=[
                _leg(strike=80, call=False, buy=True),
                _leg(strike=90, call=False, buy=False),
                _leg(strike=110, call=True, buy=False),
                _leg(strike=120, call=True, buy=True),
            ],
            limit_price="-2.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("800")

    def test_long_call_butterfly(self) -> None:
        # Long 95C / short 100Cx2 / long 105C, $1 debit → max loss = $100
        spread = _spread(
            legs=[
                _leg(strike=95, call=True, buy=True),
                _leg(strike=100, call=True, buy=False, ratio_qty=2),
                _leg(strike=105, call=True, buy=True),
            ],
            limit_price="1.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("100")

    def test_long_straddle(self) -> None:
        # Long 100C + long 100P, $5 debit → max loss = $500 (at S=100, both worthless)
        spread = _spread(
            legs=[_leg(strike=100, call=True, buy=True), _leg(strike=100, call=False, buy=True)],
            limit_price="5.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("500")

    def test_long_strangle(self) -> None:
        # Long 95P + long 105C, $2 debit → max loss = $200 (at S in [95,105], both worthless)
        spread = _spread(
            legs=[_leg(strike=95, call=False, buy=True), _leg(strike=105, call=True, buy=True)],
            limit_price="2.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("200")

    def test_zero_cost_collar(self) -> None:
        # Long 100C / short 110C at zero net cost → max loss = 0 (no risk to upside,
        # we *receive* up to 10 in intrinsic at S=110+; below 100, both worthless and
        # cost was zero → P&L = 0).
        spread = _spread(
            legs=[_leg(strike=100, call=True, buy=True), _leg(strike=110, call=True, buy=False)],
            limit_price="0",
        )
        assert compute_spread_max_loss(spread) == ZERO

    def test_broken_wing_butterfly(self) -> None:
        # Long 95C / short 100Cx2 / long 110C — wider upper wing.
        # Net call ratio = 1 - 2 + 1 = 0 (bounded). Net put = 0.
        # Max loss at S>=110: 1*15 - 2*10 + 1*0 = -5. min intrinsic = -5.
        # max loss per share = limit_price - (-5) = 1 + 5 = 6 (if debit $1).
        # Total = 6 * 100 = $600.
        spread = _spread(
            legs=[
                _leg(strike=95, call=True, buy=True),
                _leg(strike=100, call=True, buy=False, ratio_qty=2),
                _leg(strike=110, call=True, buy=True),
            ],
            limit_price="1.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("600")

    def test_quantity_scales_max_loss(self) -> None:
        spread = _spread(
            legs=[_leg(strike=100, call=True, buy=True), _leg(strike=105, call=True, buy=False)],
            qty=10,
            limit_price="1.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("1000")

    def test_legs_that_guarantee_value_count_at_the_debit(self) -> None:
        # Long 95C + long 105P are always worth $10 together; the whole debit still counts.
        spread = _spread(
            legs=[_leg(strike=95, call=True, buy=True), _leg(strike=105, call=False, buy=True)],
            limit_price="12.00",
        )
        assert compute_spread_max_loss(spread) == Decimal("1200")

    def test_worst_intrinsic_is_none_for_net_short_calls(self) -> None:
        call, put = OptionType.CALL, OptionType.PUT
        assert worst_intrinsic([(Decimal(-1), call, Decimal(100))]) is None
        assert (
            worst_intrinsic([(Decimal(1), call, Decimal(100)), (Decimal(-2), call, Decimal(105))])
            is None
        )
        # A net short put is bounded: it can lose at most its strike.
        assert worst_intrinsic([(Decimal(-1), put, Decimal(100))]) == Decimal(-100)
        assert (
            worst_intrinsic([(Decimal(1), call, Decimal(100)), (Decimal(-1), call, Decimal(105))])
            == ZERO
        )


# ── _check_max_positions_for_spread ───────────────────────────────────────


class TestCheckMaxPositionsForSpread:
    """Each spread leg becomes its own OCC vbook position.

    The pre-fill cap must count the OCC slots that will be NEW after fill, not
    just +1 against the underlying (which never matches an OCC symbol).
    """

    def _pos(self, symbol: str) -> Position:
        return Position(
            symbol=symbol,
            qty=Decimal("1"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("1"),
            cost_basis=Decimal("1"),
            realized_pnl=Decimal("0"),
        )

    def test_iron_condor_4_new_legs_against_max_4_passes_when_empty(self) -> None:
        risk = _risk(max_positions=4)
        spread = _spread(
            legs=[
                _leg(strike=80, call=False, buy=True),
                _leg(strike=90, call=False, buy=False),
                _leg(strike=110, call=True, buy=False),
                _leg(strike=120, call=True, buy=True),
            ],
            limit_price="-2.00",
        )
        result = risk.check_multileg_order(spread, virtual_positions=[])
        assert result.passed, result.reason

    def test_iron_condor_rejected_when_existing_positions_fill_cap(self) -> None:
        # max_positions=4 with 1 existing position; iron condor adds 4 new → 5 > 4 → reject.
        risk = _risk(max_positions=4)
        spread = _spread(
            legs=[
                _leg(strike=80, call=False, buy=True),
                _leg(strike=90, call=False, buy=False),
                _leg(strike=110, call=True, buy=False),
                _leg(strike=120, call=True, buy=True),
            ],
            limit_price="-2.00",
        )
        result = risk.check_multileg_order(spread, virtual_positions=[self._pos("AAPL")])
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_POSITIONS

    def test_overlapping_leg_doesnt_count_as_new(self) -> None:
        # A 2-leg vertical where one leg's symbol already exists in vbook.
        # Cap = 2, existing = 1 (overlapping leg) → spread adds 1 new → 2 == 2 → pass.
        risk = _risk(max_positions=2)
        spread = _spread(
            legs=[_leg(strike=100, call=True, buy=True), _leg(strike=105, call=True, buy=False)],
            limit_price="1.00",
        )
        existing_symbol = spread.legs[0].symbol
        result = risk.check_multileg_order(spread, virtual_positions=[self._pos(existing_symbol)])
        assert result.passed, result.reason

    def test_resting_buys_reserve_exposure_against_spread(self) -> None:
        # $80 resting buy elsewhere + $50 spread max-loss > $100 cap → reject.
        risk = _risk(max_exposure="100")
        result = risk.check_multileg_order(
            _vertical(qty=1, limit_price="0.50"),  # $50 max loss
            virtual_positions=[],
            pending_buy_notional={"AAPL": Decimal("80")},
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_EXPOSURE
        assert "reserved by your unfilled buy orders" in result.reason

    def test_pending_new_symbol_occupies_slot_against_spread(self) -> None:
        # Cap = 2: the vertical's 2 new legs + 1 resting buy on an unheld symbol = 3 > 2.
        risk = _risk(max_positions=2)
        result = risk.check_multileg_order(
            _vertical(),
            virtual_positions=[],
            pending_buy_notional={"AAPL": Decimal("500")},
        )
        assert not result.passed
        assert result.rejection_kind is RejectionKind.MAX_POSITIONS
        assert "new symbol(s) with unfilled buy orders" in result.reason

    def test_resting_buy_on_own_leg_does_not_double_occupy(self) -> None:
        # A resting buy on one of the spread's own legs shares that leg's slot.
        risk = _risk(max_positions=2)
        spread = _vertical()
        result = risk.check_multileg_order(
            spread,
            virtual_positions=[],
            pending_buy_notional={spread.legs[0].symbol: Decimal("500")},
        )
        assert result.passed, result.reason


# ── reconcile orphan recovery: mleg parent filter + leg expansion ──────────


def _mleg_parent() -> Order:
    """Parse the mleg response fixture into our Order model."""
    return parse_order(_ALPACA_MLEG_RESPONSE)


class TestBuildOrphanBrokerInfos:
    """orphan recovery's broker_infos construction must:
    - skip mleg parents (empty symbol/side would corrupt the orders table);
    - expand parent.legs into per-leg BrokerOrderInfo entries that inherit the
      parent's session-prefixed COID and carry spread_group_id.
    """

    def test_mleg_parent_filtered(self) -> None:
        infos = _build_orphan_broker_infos([_mleg_parent()])
        assert all(i.symbol != "" for i in infos)
        assert all(i.order_class == OrderClass.MLEG.value for i in infos)

    def test_mleg_legs_expanded_with_parent_coid(self) -> None:
        parent = _mleg_parent()
        infos = _build_orphan_broker_infos([parent])
        assert len(infos) == 2
        assert {i.symbol for i in infos} == {
            "SPY260529C00800000",
            "SPY260529C00805000",
        }
        # Every expanded leg carries the parent's COID (session-prefix matching
        # uses this for orphan recovery).
        assert all(i.client_order_id == parent.client_order_id for i in infos)
        # And every expanded leg points back to the parent's broker id.
        assert all(i.spread_group_id == parent.id for i in infos)

    def test_single_leg_passes_through(self) -> None:
        single = Order(
            id="o1",
            symbol="AAPL",
            qty=Decimal("10"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
            limit_price=Decimal("150"),
        )
        infos = _build_orphan_broker_infos([single])
        assert len(infos) == 1
        assert infos[0].symbol == "AAPL"
        assert infos[0].order_class == "simple"
        assert infos[0].spread_group_id is None

    def test_mleg_parent_with_no_legs_skipped(self) -> None:
        """Defensive: a parent without legs[] (shouldn't happen) is skipped."""
        empty_parent = Order(
            id="parent-empty",
            symbol="",
            qty=Decimal("1"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
            order_class=OrderClass.MLEG,
            legs=None,
        )
        assert _build_orphan_broker_infos([empty_parent]) == []


# ── place_spread_impl end-to-end (mocked broker + vbook) ───────────────────


class TestPlaceSpreadImpl:
    """End-to-end coverage of the spread submission path:
    risk-check → broker submit → per-leg vbook recording with spread_group_id.
    """

    async def test_records_each_leg_with_spread_group_id(self, vbook: VirtualBook) -> None:
        legs = [
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            ),
            MultilegLeg(
                symbol="SPY260529C00805000",
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_OPEN,
            ),
        ]

        leg_orders = [
            Order(
                id=f"leg-{i}",
                symbol=leg.symbol,
                qty=Decimal("1"),
                filled_qty=Decimal("1"),
                side=leg.side,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.FILLED,
                filled_avg_price=Decimal("1"),
                position_intent=leg.position_intent,
                ratio_qty=1,
                order_class=OrderClass.MLEG,
            )
            for i, leg in enumerate(legs)
        ]
        parent_response = Order(
            id="spread-parent",
            symbol=None,
            qty=Decimal("1"),
            filled_qty=Decimal("1"),
            side=None,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            limit_price=Decimal("0.50"),
            order_class=OrderClass.MLEG,
            legs=leg_orders,
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))
        broker.submit_multileg_order = AsyncMock(return_value=parent_response)

        state = _make_options_state(vbook, broker)
        ctx = MagicMock()
        ctx.lifespan_context = state

        order = await place_spread_impl(
            ctx,
            legs=legs,
            qty=1,
            limit_price=0.50,
            thesis="IV crush after earnings",
            invalidation="Underlying gaps past the short strike",
        )

        # Broker received the constructed MultilegOrderRequest with our legs and qty.
        broker.submit_multileg_order.assert_awaited_once()
        sent_req = broker.submit_multileg_order.await_args.args[0]
        assert isinstance(sent_req, MultilegOrderRequest)
        assert sent_req.qty == 1
        assert len(sent_req.legs) == 2

        # Both legs were recorded in vbook with order_class=mleg and parent's id
        # as spread_group_id.
        recorded = await vbook.get_session_orders("sid")
        recorded_by_symbol = {o.symbol: o for o in recorded}
        assert set(recorded_by_symbol) == {"SPY260529C00800000", "SPY260529C00805000"}
        for o in recorded:
            assert o.order_class == OrderClass.MLEG.value
            assert o.spread_group_id == "spread-parent"
            # One stated claim, duplicated onto every leg row.
            assert o.thesis == "IV crush after earnings"
            assert o.invalidation == "Underlying gaps past the short strike"

        assert order.id == "spread-parent"
        assert order.legs is not None
        assert len(order.legs) == 2

    async def test_legless_response_returns_unrecorded(self, vbook: VirtualBook) -> None:
        """Broker accepted but returned no legs — return without recording so
        the agent doesn't double-submit; reconcile recovers it.
        """
        legs = [
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            ),
            MultilegLeg(
                symbol="SPY260529C00805000",
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_OPEN,
            ),
        ]
        legless_parent = Order(
            id="spread-parent",
            symbol=None,
            qty=Decimal("1"),
            filled_qty=Decimal("0"),
            side=None,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.ACCEPTED,
            limit_price=Decimal("0.50"),
            order_class=OrderClass.MLEG,
            legs=None,
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))
        broker.submit_multileg_order = AsyncMock(return_value=legless_parent)

        state = _make_options_state(vbook, broker)
        state.alert_manager = MagicMock()
        ctx = MagicMock()
        ctx.lifespan_context = state

        order = await place_spread_impl(ctx, legs=legs, qty=1, limit_price=0.50)

        assert order.id == "spread-parent"
        # Nothing recorded — reconcile is the only recovery path, so it pages.
        assert await vbook.get_session_orders("sid") == []
        [alert] = state.alert_manager.send_nowait.call_args_list
        assert alert.args[0] is AlertEvent.ORDER_UNRECORDED
        assert alert.kwargs["cooldown_scope"] == "spread-parent"

    async def test_risk_rejection_skips_broker_and_records_audit(self, vbook: VirtualBook) -> None:
        """Risk-gate contract for the spread path: rejection must short-circuit
        before the broker call, surface a ToolError, log an audit row, and
        leave the vbook untouched.
        """
        from fastmcp.exceptions import ToolError

        legs = [
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            ),
            MultilegLeg(
                symbol="SPY260529C00805000",
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_OPEN,
            ),
        ]

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.submit_multileg_order = AsyncMock()

        state = _make_options_state(
            vbook,
            broker,
            risk_limits=RiskLimits(blocked_symbols=["SPY"]),
        )
        ctx = MagicMock()
        ctx.lifespan_context = state

        log_tool_call: AsyncMock = state.tracker.log_tool_call  # type: ignore[assignment]

        with pytest.raises(ToolError, match=r"^Risk check failed"):
            await place_spread_impl(ctx, legs=legs, qty=1, limit_price=0.50)

        broker.submit_multileg_order.assert_not_awaited()
        assert await vbook.get_session_orders("sid") == []

        log_tool_call.assert_awaited_once()
        assert log_tool_call.await_args is not None
        assert log_tool_call.await_args.kwargs["tool_name"] == "place_order:risk_rejected"


# ── A working spread reserves its max loss (real store, real risk check) ──

_RESERVE_SID = "example-session"
_EXPIRY = "270115"  # 2027-01-15: clear of any DTE bound


def _occ(strike: int, *, call: bool = True) -> str:
    return f"SPY{_EXPIRY}{'C' if call else 'P'}{strike * 1000:08d}"


def _open_leg(symbol: str, side: OrderSide, ratio_qty: int = 1) -> MultilegLeg:
    intent = PositionIntent.BUY_TO_OPEN if side == OrderSide.BUY else PositionIntent.SELL_TO_OPEN
    return MultilegLeg(symbol=symbol, side=side, position_intent=intent, ratio_qty=ratio_qty)


def _call_vertical(long_strike: int) -> list[MultilegLeg]:
    """Long the long_strike call, short the one $5 above."""
    return [
        _open_leg(_occ(long_strike), OrderSide.BUY),
        _open_leg(_occ(long_strike + 5), OrderSide.SELL),
    ]


def _put_credit_spread(short_strike: int) -> list[MultilegLeg]:
    """Short the short_strike put, long the one $50 below."""
    return [
        _open_leg(_occ(short_strike, call=False), OrderSide.SELL),
        _open_leg(_occ(short_strike - 50, call=False), OrderSide.BUY),
    ]


_spread_ids = itertools.count(1)


def _answer_spread(status: OrderStatus = OrderStatus.ACCEPTED) -> Any:
    """A submit_multileg_order fake answering as Alpaca does a fresh spread:
    nothing filled, each leg's qty the spread qty times its ratio."""

    def answer(req: MultilegOrderRequest) -> Order:
        n = next(_spread_ids)
        legs = [
            Order(
                id=f"spread-{n}-leg-{i}",
                symbol=leg.symbol,
                qty=Decimal(req.qty * leg.ratio_qty),
                filled_qty=ZERO,
                side=leg.side,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=status,
                position_intent=leg.position_intent,
                ratio_qty=leg.ratio_qty,
                order_class=OrderClass.MLEG,
            )
            for i, leg in enumerate(req.legs)
        ]
        return Order(
            id=f"spread-{n}",
            symbol=None,
            qty=Decimal(req.qty),
            filled_qty=ZERO,
            side=None,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.DAY,
            status=status,
            limit_price=req.limit_price,
            order_class=OrderClass.MLEG,
            legs=legs,
        )

    return answer


def _answer_order(req: OrderRequest) -> Order:
    """A submit_order fake: the single-leg order accepted, nothing filled."""
    return Order(
        id=f"order-{next(_spread_ids)}",
        symbol=req.symbol,
        qty=req.qty or ZERO,
        filled_qty=ZERO,
        side=req.side,
        order_type=req.order_type,
        time_in_force=TimeInForce.DAY,
        status=OrderStatus.ACCEPTED,
        limit_price=req.limit_price,
    )


async def _reserving_states(
    store: TrackingStore,
    limits: RiskLimits,
    *,
    spread_status: OrderStatus = OrderStatus.ACCEPTED,
    portfolio: PortfolioRiskLimits | None = None,
) -> tuple[OptionsServerState, StockServerState]:
    """The options and stock states one session trading both markets resolves
    to: one store, one virtual book, one risk manager, a fake broker."""
    if await store.get_session(_RESERVE_SID) is None:
        await store.create_session(_RESERVE_SID, "example-options-trader", "noop", "m")
    broker = MagicMock()
    broker.error_types = ()
    broker.format_error = lambda e: str(e)
    broker.estimate_fee = lambda **_kw: ZERO
    broker.classify_market = AlpacaBroker.classify_market
    broker.submit_multileg_order = AsyncMock(side_effect=_answer_spread(spread_status))
    broker.submit_order = AsyncMock(side_effect=_answer_order)
    broker.cancel_order = AsyncMock(return_value=None)
    broker.replace_order = AsyncMock()

    def settings(**kw: Any) -> Any:
        return make_settings(portfolio_risk=portfolio or PortfolioRiskLimits(), **kw)

    base = await make_base_state_kwargs(
        store,
        limits,
        cycle_id=None,
        session_id=_RESERVE_SID,
        settings_factory=settings,
        capital_allocation=None,
    )
    opts = OptionsServerState(
        **base,
        broker=broker,
        market_data=MagicMock(),
        market=MarketType.OPTIONS,
        default_time_in_force=TimeInForce.DAY,
    )
    stock = StockServerState(
        **base, broker=broker, market_data=MagicMock(), market=MarketType.STOCKS
    )
    return opts, stock


async def _place_spread(
    state: OptionsServerState, legs: list[MultilegLeg], *, qty: int, limit_price: float
) -> Order:
    return await place_spread_impl(make_ctx(state), legs=legs, qty=qty, limit_price=limit_price)


async def _vertical_600(state: OptionsServerState, long_strike: int = 600) -> Order:
    """2 call verticals at a $3.00 debit: max loss 3.00 x 2 x 100 = $600."""
    return await _place_spread(state, _call_vertical(long_strike), qty=2, limit_price=3.00)


async def _limit_order(
    state: EquityServerState,
    symbol: str,
    side: str,
    qty: float,
    limit_price: float,
    *,
    position_intent: PositionIntent | None = None,
) -> Order:
    return await place_order_impl(
        make_ctx(state),
        symbol=symbol,
        qty=qty,
        side=side,
        order_type="limit",
        limit_price=limit_price,
        position_intent=position_intent,
        market=state.market,
    )


async def _fill(store: TrackingStore, order_id: str, qty: Decimal, price: Decimal) -> None:
    await store.virtual_book.record_fill_and_status(order_id, qty, price, "filled")


async def _legs_by_symbol(store: TrackingStore) -> dict[str, OrderLog]:
    return {o.symbol: o for o in await store.get_session_orders(_RESERVE_SID)}


_CAP_1000 = {
    "max_exposure": RiskLimits(max_exposure=Decimal("1000")),
    # A $1,000 allocation with no exposure limit, as resolve_cycle_risk hands it a session.
    "allocation": RiskLimits().with_capital_backstop(Decimal("1000"), ZERO),
}


class TestWorkingSpreadReservesMaxLoss:
    """A spread is checked at its max loss; while it works, that max loss
    counts against the session's limits for every later order."""

    @pytest.mark.parametrize("limits", _CAP_1000.values(), ids=_CAP_1000.keys())
    async def test_second_spread_sees_the_first(
        self, tracking_store: TrackingStore, limits: RiskLimits
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, limits)
        await _vertical_600(opts)
        with pytest.raises(ToolError, match="max_exposure"):
            await _vertical_600(opts, long_strike=610)
        opts.broker.submit_multileg_order.assert_awaited_once()

    async def test_stock_buy_sees_a_working_spread(self, tracking_store: TrackingStore) -> None:
        opts, stock = await _reserving_states(
            tracking_store, RiskLimits(max_exposure=Decimal("1000"))
        )
        await _vertical_600(opts)
        with pytest.raises(ToolError, match="max_exposure"):
            await _limit_order(stock, "AAPL", "buy", 6, 100.0)
        await _limit_order(stock, "AAPL", "buy", 4, 100.0)  # $400 fits beside the $600

    @pytest.mark.parametrize(
        ("legs", "qty", "limit_price", "reserving_leg", "max_loss"),
        [
            # Debit: the debit paid. 3.00 x 2 x 100.
            (_call_vertical(600), 2, 3.00, _occ(600), Decimal("600")),
            # Credit: the width less the credit. (50 - 0.95) x 100, on the long put.
            (_put_credit_spread(500), 1, -0.95, _occ(450, call=False), Decimal("4905")),
            # Ratio: short 1 100C, long 2 105C at 0.50; worst at 105: 0.50 + 5.00, x 100.
            (
                [_open_leg(_occ(100), OrderSide.SELL), _open_leg(_occ(105), OrderSide.BUY, 2)],
                1,
                0.50,
                _occ(105),
                Decimal("550"),
            ),
        ],
        ids=["debit_vertical", "credit_vertical", "ratio_backspread"],
    )
    async def test_records_the_checked_max_loss(
        self,
        tracking_store: TrackingStore,
        legs: list[MultilegLeg],
        qty: int,
        limit_price: float,
        reserving_leg: str,
        max_loss: Decimal,
    ) -> None:
        """The first buy leg carries the max loss the check used; the others carry none."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("9999")))
        await _place_spread(opts, legs, qty=qty, limit_price=limit_price)
        rows = await _legs_by_symbol(tracking_store)
        reserving = rows.pop(reserving_leg)
        assert reserving.risk_price is not None
        assert reserving.qty * reserving.risk_price == max_loss
        assert all(row.risk_price is None for row in rows.values())
        pending = await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID)
        assert pending == {reserving_leg: max_loss}

    async def test_partial_fill_reserves_the_unfilled_part(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("9999")))
        await _vertical_600(opts)
        rows = await _legs_by_symbol(tracking_store)
        long_leg, short_leg = rows[_occ(600)], rows[_occ(605)]

        # The short leg fills first: nothing of the max loss is booked, all of it stays.
        await tracking_store.virtual_book.record_fill_and_status(
            short_leg.order_id, Decimal("2"), Decimal("2.00"), "filled"
        )
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600")
        }
        # Half the long leg fills: half the max loss stays reserved.
        await tracking_store.virtual_book.record_fill_and_status(
            long_leg.order_id, Decimal("1"), Decimal("5.00"), "partially_filled"
        )
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("300")
        }
        # Filled: the reservation is gone and the legs count as positions.
        await _fill(tracking_store, long_leg.order_id, Decimal("2"), Decimal("5.00"))
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {}
        positions = await tracking_store.virtual_book.get_positions(_RESERVE_SID)
        assert {p.symbol: p.cost_basis for p in positions} == {
            _occ(600): Decimal("1000"),
            _occ(605): Decimal("400"),
        }

    async def test_filled_spread_counts_at_its_max_loss(
        self, tracking_store: TrackingStore
    ) -> None:
        """Once booked, the legs count together at the $600 their order reserved, not
        at their $1,400 cost basis: a second $600 spread fills a $1,200 cap."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1200")))
        await _vertical_600(opts)
        rows = await _legs_by_symbol(tracking_store)
        await _fill(tracking_store, rows[_occ(600)].order_id, Decimal("2"), Decimal("5.00"))
        await _fill(tracking_store, rows[_occ(605)].order_id, Decimal("2"), Decimal("2.00"))
        await _vertical_600(opts, long_strike=610)
        with pytest.raises(ToolError, match=r"Total exposure \$1800\.00 would exceed"):
            await _vertical_600(opts, long_strike=620)

    @pytest.mark.parametrize("status", ["expired", "canceled", "rejected"])
    async def test_spread_that_ends_releases_its_reservation(
        self, tracking_store: TrackingStore, status: str
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1000")))
        await _vertical_600(opts)
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600")
        }
        for row in await tracking_store.get_session_orders(_RESERVE_SID):
            await tracking_store.virtual_book.record_order_status(row.order_id, status)
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {}
        await _vertical_600(opts, long_strike=610)

    async def test_spread_rejected_on_placement_reserves_nothing(
        self, tracking_store: TrackingStore
    ) -> None:
        """The broker answers the first spread rejected: only the second reserves."""
        opts, _ = await _reserving_states(
            tracking_store,
            RiskLimits(max_exposure=Decimal("1000")),
            spread_status=OrderStatus.REJECTED,
        )
        await _vertical_600(opts)
        opts.broker.submit_multileg_order.side_effect = _answer_spread()
        await _vertical_600(opts, long_strike=610)
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(610): Decimal("600")
        }
        with pytest.raises(ToolError, match="max_exposure"):
            await _vertical_600(opts, long_strike=620)

    async def test_reservation_is_rebuilt_from_the_store(self, tmp_path: Path) -> None:
        """A restart with a spread working: the reservation comes back from its rows."""
        db = tmp_path / "printer.db"
        store = await TrackingStore.create(db_path=db)
        try:
            opts, _ = await _reserving_states(store, RiskLimits(max_exposure=Decimal("1000")))
            await _vertical_600(opts)
        finally:
            await store.close()
        reopened = await TrackingStore.create(db_path=db)
        try:
            assert await reopened.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
                _occ(600): Decimal("600")
            }
            opts, _ = await _reserving_states(reopened, RiskLimits(max_exposure=Decimal("1000")))
            with pytest.raises(ToolError, match="max_exposure"):
                await _vertical_600(opts, long_strike=610)
        finally:
            await reopened.close()

    async def test_closing_legs_pass_with_spreads_holding_the_cap(
        self, tracking_store: TrackingStore
    ) -> None:
        """A filled call spread (its $600 max loss) and a working one on the same
        expiry ($600) hold a $1,200 cap full: a new entry is refused, and the filled
        spread closes short leg first, then long. The working spread covers its own
        short leg, so it asks nothing of the filled spread's long."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1200")))
        await _vertical_600(opts)
        rows = await _legs_by_symbol(tracking_store)
        await _fill(tracking_store, rows[_occ(600)].order_id, Decimal("2"), Decimal("5.00"))
        await _fill(tracking_store, rows[_occ(605)].order_id, Decimal("2"), Decimal("2.00"))
        await _vertical_600(opts, long_strike=610)

        with pytest.raises(ToolError, match="max_exposure"):
            await _limit_order(opts, _occ(700), "buy", 1, 1.00)
        with pytest.raises(ToolError, match="it covers your short SPY270115C00605000"):
            await _limit_order(
                opts, _occ(600), "sell", 2, 5.00, position_intent=PositionIntent.SELL_TO_CLOSE
            )
        buy_back = await _limit_order(
            opts, _occ(605), "buy", 2, 2.00, position_intent=PositionIntent.BUY_TO_CLOSE
        )
        await _fill(tracking_store, buy_back.id, Decimal("2"), Decimal("2.00"))
        await _limit_order(
            opts, _occ(600), "sell", 2, 5.00, position_intent=PositionIntent.SELL_TO_CLOSE
        )

    async def test_max_loss_is_not_netted_against_a_held_short(
        self, tracking_store: TrackingStore
    ) -> None:
        """Short 1 500P at $1.00 and long 1 450P at $0.05 count at their $4,905 max loss.
        A debit put vertical buying the same 500P adds its $200 max loss whole: a
        cover's netting is for a single-leg buy closing the short, not for a spread's
        max loss."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("5200")))
        for order_id, symbol, side, price in (
            ("held-short", _occ(500, call=False), "sell", "1.00"),
            ("held-long", _occ(450, call=False), "buy", "0.05"),
        ):
            await tracking_store.record_session_order(
                order_id=order_id,
                client_order_id=f"ptr-{order_id}",
                session_id=_RESERVE_SID,
                strategy_name="example-options-trader",
                symbol=symbol,
                side=side,
                qty=Decimal("1"),
                order_type="limit",
                limit_price=Decimal(price),
            )
            await _fill(tracking_store, order_id, Decimal("1"), Decimal(price))
        put_vertical = [
            _open_leg(_occ(500, call=False), OrderSide.BUY),
            _open_leg(_occ(495, call=False), OrderSide.SELL),
        ]
        await _place_spread(opts, put_vertical, qty=1, limit_price=2.00)

        with pytest.raises(ToolError) as refused:
            await _limit_order(opts, _occ(700), "buy", 1, 1.00)
        assert str(refused.value) == (
            "Risk check failed: Total exposure $5205.00 would exceed max_exposure $5200.00 "
            "(includes $200.00 reserved for the max loss of your working spread orders "
            "— cancel any you no longer want, to free room)"
        )

    async def test_account_symbol_cap_leaves_options_out(
        self, tracking_store: TrackingStore
    ) -> None:
        """By design the account-wide symbol cap covers stocks and crypto only:
        a working SPY spread adds nothing to the account's SPY aggregate."""
        opts, stock = await _reserving_states(
            tracking_store,
            RiskLimits(),
            portfolio=PortfolioRiskLimits(max_symbol_exposure=Decimal("1000")),
        )
        await _vertical_600(opts)
        pctx = await collect_portfolio_risk_context(stock, "SPY", Decimal("100"), False)
        assert pctx.account_symbol_notional == ZERO
        await _limit_order(stock, "SPY", "buy", 10, 100.0)  # $1,000: exactly the cap


def _booked(symbol: str, qty: str, entry: str) -> Position:
    signed, price = Decimal(qty), Decimal(entry)
    return Position(
        symbol=symbol,
        qty=signed,
        side=OrderSide.BUY if signed > 0 else OrderSide.SELL,
        avg_entry_price=price,
        cost_basis=abs(signed) * price,
        realized_pnl=ZERO,
    )


def _held(symbol: str, qty: int, per_share: str) -> Position:
    """An option position at *per_share* premium, booked per contract as the book does."""
    return _booked(symbol, str(qty), str(Decimal(per_share) * 100))


class TestHeldStructureValue:
    """Option legs on one underlying count as one holding, each expiry's legs
    together at their max loss."""

    def test_long_only_counts_at_premium_paid(self) -> None:
        held = [
            _held(_occ(600), 2, "5.00"),
            _held(_occ(550, call=False), 1, "3.00"),
            _held(_occ(620, call=False), 1, "21.00"),  # struck above the call: keeps $20
        ]
        assert position_values(held) == [Decimal("3400")]

    @pytest.mark.parametrize(
        ("legs", "qty", "limit_price", "fill_prices", "max_loss"),
        [
            (_call_vertical(600), 2, 3.00, {_occ(600): "5.00", _occ(605): "2.00"}, "600"),
            (
                _put_credit_spread(500),
                1,
                -0.95,
                {_occ(500, call=False): "1.00", _occ(450, call=False): "0.05"},
                "4905",
            ),
            (
                [_open_leg(_occ(100), OrderSide.SELL), _open_leg(_occ(105), OrderSide.BUY, 2)],
                1,
                0.50,
                {_occ(100): "1.50", _occ(105): "1.00"},
                "550",
            ),
        ],
        ids=["debit_vertical", "credit_vertical", "ratio_backspread"],
    )
    async def test_filled_spread_counts_what_its_order_reserved(
        self,
        tracking_store: TrackingStore,
        legs: list[MultilegLeg],
        qty: int,
        limit_price: float,
        fill_prices: dict[str, str],
        max_loss: str,
    ) -> None:
        """Filled at its limit, a spread's legs count exactly what the working order
        reserved, so exposure doesn't move when it fills."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits())
        await _place_spread(opts, legs, qty=qty, limit_price=limit_price)
        reserved = await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID)
        assert sum(reserved.values()) == Decimal(max_loss)
        for row in await tracking_store.get_session_orders(_RESERVE_SID):
            await _fill(tracking_store, row.order_id, row.qty, Decimal(fill_prices[row.symbol]))
        positions = await tracking_store.virtual_book.get_positions(_RESERVE_SID)
        assert position_values(positions) == [Decimal(max_loss)]

    def test_expiries_never_net(self) -> None:
        """A calendar walks each expiry alone: the long January call at its $500
        premium, the short February call (uncovered there) at its $600 cost basis."""
        held = [_held(_occ(600), 1, "5.00"), _held(f"SPY270219C{600 * 1000:08d}", -1, "6.00")]
        assert position_values(held) == [Decimal("1100")]

    def test_uncovered_short_call_counts_leg_by_leg(self) -> None:
        held = [_held(_occ(600), 1, "5.00"), _held(_occ(605), -2, "2.00")]
        assert position_values(held) == [Decimal("900")]

    def test_uncovered_short_put_counts_at_its_strike(self) -> None:
        """Its strike value less the credit: (500 - 1.00) x 100."""
        assert position_values([_held(_occ(500, call=False), -1, "1.00")]) == [Decimal("49900")]

    def test_stock_and_prediction_positions_count_at_cost_basis(self) -> None:
        held = [
            _booked("AAPL", "10", "150"),
            _booked("ACME", "-20", "40"),
            _booked("BTC/USD", "0.5", "60000"),
            _booked("KXFOO-26:yes", "30", "0.40"),
        ]
        assert position_values(held) == [p.cost_basis for p in held]

    def test_utilization_and_buying_power_read_the_same_number(self) -> None:
        """A $600 vertical and $1,500 of stock: $2,100 invested, the vertical's $600 the
        largest holding on SPY's side, and buying power the allocation less both."""
        held = [
            _held(_occ(600), 2, "5.00"),
            _held(_occ(605), -2, "2.00"),
            _booked("AAPL", "10", "150"),
        ]
        limits = RiskLimits(max_exposure=Decimal("5000"), max_position_value=Decimal("5000"))
        used = {u.field: u.current for u in compute_risk_utilization(limits, held, ZERO, ZERO)}
        assert used["max_exposure"] == Decimal("2100")
        assert used["max_position_value"] == Decimal("1500")
        account = build_strategy_account("example", held, ZERO, Decimal("10000"))
        assert account.invested == Decimal("2100")
        assert account.buying_power == Decimal("7900")

    def test_allocation_alone_caps_stacked_credit_spreads(self) -> None:
        """Five-wide put credit spreads at a $0.10 credit risk $490 each. With a $1,000
        allocation and nothing else, two fill and the third is refused."""
        risk = RiskManager(
            RiskLimits().with_capital_backstop(Decimal("1000"), ZERO), PortfolioRiskLimits()
        )
        held: list[Position] = []
        for n in range(30):
            short, cover = _occ(600 - 10 * n, call=False), _occ(595 - 10 * n, call=False)
            spread = MultilegOrderRequest(
                legs=[_open_leg(short, OrderSide.SELL), _open_leg(cover, OrderSide.BUY)],
                qty=1,
                limit_price=Decimal("-0.10"),
            )
            result = risk.check_multileg_order(spread, virtual_positions=held)
            if not result.passed:
                break
            held += [_held(short, -1, "0.15"), _held(cover, 1, "0.05")]
        assert len(held) == 4
        assert result.reason == "Total exposure $1470.00 would exceed max_exposure $1000.00"


class TestOptionPositionValue:
    """Option legs on one underlying are one position: what is held, what working
    orders there reserve, and the order."""

    _LIMITS = RiskLimits(max_position_value=Decimal("1000"))
    _CAP_650 = RiskLimits(max_position_value=Decimal("650"))
    _SPREAD_NOTE = (
        "reserved for the max loss of your working spread orders — cancel any you no "
        "longer want, to free room)"
    )

    @pytest.mark.parametrize("fill", [True, False], ids=["held", "working"])
    async def test_verticals_stack_against_max_position_value(
        self, tracking_store: TrackingStore, fill: bool
    ) -> None:
        """Identical $300 verticals, filled or left working: the fourth is refused."""
        opts, _ = await _reserving_states(tracking_store, self._LIMITS)
        prices = {_occ(600): Decimal("5.00"), _occ(605): Decimal("2.00")}
        for _ in range(3):
            await _place_spread(opts, _call_vertical(600), qty=1, limit_price=3.00)
            for row in await tracking_store.get_session_orders(_RESERVE_SID, open_only=True):
                if fill:
                    await _fill(tracking_store, row.order_id, row.qty, prices[row.symbol])
        with pytest.raises(ToolError) as refused:
            await _place_spread(opts, _call_vertical(600), qty=1, limit_price=3.00)
        held, note = ("900", "") if fill else ("0", f" (includes $900.00 {self._SPREAD_NOTE}")
        assert str(refused.value) == (
            f"Risk check failed: Position value $1200.00 for SPY options, ${held}.00 held and "
            f"$300.00 for this order, would exceed max_position_value $1000.00{note}"
        )

    async def test_single_legs_stack_and_a_spread_fits_beside_one(
        self, tracking_store: TrackingStore
    ) -> None:
        """A $93 leg fits a $150 cap and a $141 leg beside it doesn't; a spread
        risking $1 does."""
        opts, _ = await _reserving_states(
            tracking_store, RiskLimits(max_position_value=Decimal("150"))
        )
        first = await _limit_order(opts, _occ(605), "buy", 1, 0.93)
        await _fill(tracking_store, first.id, Decimal("1"), Decimal("0.93"))
        with pytest.raises(ToolError) as refused:
            await _limit_order(opts, _occ(600), "buy", 1, 1.41)
        assert str(refused.value) == (
            "Risk check failed: Position value $234.00 for SPY options, $93.00 held and "
            "$141.00 for this order, would exceed max_position_value $150.00"
        )
        await _place_spread(opts, _call_vertical(610), qty=1, limit_price=0.01)

    async def test_single_leg_buy_counts_with_a_held_spread(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, self._CAP_650)
        await _vertical_600(opts)
        rows = await _legs_by_symbol(tracking_store)
        await _fill(tracking_store, rows[_occ(600)].order_id, Decimal("2"), Decimal("5.00"))
        await _fill(tracking_store, rows[_occ(605)].order_id, Decimal("2"), Decimal("2.00"))
        with pytest.raises(ToolError) as refused:
            await _limit_order(opts, _occ(620), "buy", 1, 1.00)
        assert str(refused.value) == (
            "Risk check failed: Position value $700.00 for SPY options, $600.00 held and "
            "$100.00 for this order, would exceed max_position_value $650.00"
        )
        await _limit_order(opts, _occ(620), "buy", 1, 0.50)

    async def test_single_leg_buy_counts_with_the_working_spread(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, self._CAP_650)
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await _limit_order(opts, _occ(600), "buy", 1, 1.00)
        assert str(refused.value) == (
            "Risk check failed: Position value $700.00 for SPY options, $0.00 held and "
            "$100.00 for this order, would exceed max_position_value $650.00 (includes "
            f"$600.00 {self._SPREAD_NOTE}"
        )

    async def test_spread_counts_a_working_single_leg_buy(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, self._CAP_650)
        await _limit_order(opts, _occ(620), "buy", 1, 1.00)
        with pytest.raises(ToolError) as refused:
            await _vertical_600(opts)
        assert str(refused.value) == (
            "Risk check failed: Position value $700.00 for SPY options, $0.00 held and "
            "$600.00 for this order, would exceed max_position_value $650.00 (includes "
            "$100.00 reserved by your unfilled buy orders — cancel any you no longer want, "
            "to free room)"
        )

    def test_other_underlyings_and_stock_are_left_out(self) -> None:
        risk = RiskManager(self._LIMITS, PortfolioRiskLimits())
        held = [
            _held(f"QQQ{_EXPIRY}C00500000", 1, "9.00"),
            _booked("SPY", "10", "600"),
        ]
        vertical = MultilegOrderRequest(
            legs=_call_vertical(600), qty=3, limit_price=Decimal("3.00")
        )
        assert risk.check_multileg_order(vertical, virtual_positions=held).passed


def _adopted_spread(
    legs: list[dict[str, object]], *, qty: str = "2", limit_price: str | None = "3.00"
) -> Order:
    """A spread parent as the broker returns it, placed by the reserving session."""
    return parse_order(
        {
            **_ALPACA_MLEG_RESPONSE,
            "client_order_id": f"{session_order_prefix(_RESERVE_SID)}adopted",
            "qty": qty,
            "limit_price": limit_price,
            "legs": legs,
        }
    )


def _broker_leg(
    leg_id: str,
    symbol: str,
    side: str,
    intent: str | None,
    *,
    qty: str = "2",
    ratio: str | None = "1",
) -> dict[str, object]:
    leg = _ALPACA_MLEG_RESPONSE["legs"][0]  # type: ignore[index]
    return {
        **leg,
        "id": leg_id,
        "symbol": symbol,
        "side": side,
        "position_intent": intent,
        "qty": qty,
        "ratio_qty": ratio,
    }


_VERTICAL_LEGS = [
    _broker_leg("leg-long", _occ(600), "buy", "buy_to_open"),
    _broker_leg("leg-short", _occ(605), "sell", "sell_to_open"),
]


class TestAdoptedSpread:
    """A spread recovered after a timeout reserves what a placed one does."""

    async def test_adopted_spread_reserves_its_max_loss(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session(_RESERVE_SID, "example-options-trader", "noop", "m")
        infos = _build_orphan_broker_infos([_adopted_spread(_VERTICAL_LEGS)])
        recovered = await tracking_store.virtual_book.reconcile_orphaned_orders(
            _RESERVE_SID, "example-options-trader", infos
        )
        assert recovered == 2
        # Two $3.00 verticals: $600, on the long leg, as place_option_spread records it.
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600")
        }

    async def test_adopted_order_of_a_shape_printer_does_not_place_is_recorded_unpriced(
        self, tracking_store: TrackingStore
    ) -> None:
        """A spread that closes a leg, as one placed by hand on the broker's site can."""
        await tracking_store.create_session(_RESERVE_SID, "example-options-trader", "noop", "m")
        closing = [
            _broker_leg("leg-long", _occ(600), "buy", "buy_to_open"),
            _broker_leg("leg-close", _occ(605), "sell", "sell_to_close"),
        ]
        infos = _build_orphan_broker_infos([_adopted_spread(closing)])
        await tracking_store.virtual_book.reconcile_orphaned_orders(
            _RESERVE_SID, "example-options-trader", infos
        )
        rows = await _legs_by_symbol(tracking_store)
        assert {row.risk_price for row in rows.values()} == {None}
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {}

    def test_max_loss_of_a_placed_shape(self) -> None:
        assert spread_order_max_loss(_adopted_spread(_VERTICAL_LEGS)) == Decimal("600")

    @pytest.mark.parametrize(
        "parent",
        [
            _adopted_spread(
                [_VERTICAL_LEGS[0], _broker_leg("s", _occ(605), "sell", "sell_to_close")]
            ),
            _adopted_spread([_VERTICAL_LEGS[0], _broker_leg("s", _occ(605), "sell", None)]),
            _adopted_spread(
                [_VERTICAL_LEGS[0], _broker_leg("s", _occ(605), "sell", "sell_to_open", ratio=None)]
            ),
            _adopted_spread(_VERTICAL_LEGS, limit_price=None),
            _adopted_spread([]),
            _adopted_spread(_VERTICAL_LEGS, qty="1.5"),
            _adopted_spread(
                [
                    _broker_leg("l", _occ(600), "buy", "buy_to_open"),
                    _broker_leg("s", _occ(605), "sell", "sell_to_open", ratio="2"),
                ]
            ),
        ],
        ids=[
            "closing_leg",
            "no_intent",
            "no_ratio",
            "no_limit",
            "no_legs",
            "fractional_qty",
            "naked_short_call",
        ],
    )
    def test_max_loss_is_none_for_a_shape_printer_does_not_place(self, parent: Order) -> None:
        assert spread_order_max_loss(parent) is None


class TestRepricingAWorkingSpread:
    """A spread can't be amended or canceled by the agent; re-pricing one means
    placing another while the first still works."""

    async def test_second_spread_is_checked_with_the_first_reserved(
        self, tracking_store: TrackingStore
    ) -> None:
        """Room for both: both are placed, and both max losses stay reserved
        (either or both may fill)."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1200")))
        await _vertical_600(opts)
        await _place_spread(opts, _call_vertical(600), qty=2, limit_price=2.90)
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("1180")
        }
        with pytest.raises(ToolError, match="max_exposure"):
            await _place_spread(opts, _call_vertical(600), qty=1, limit_price=0.50)

    async def test_a_leg_cannot_be_replaced(self, tracking_store: TrackingStore) -> None:
        """Replacing one leg would split the package and swap the spread's
        reserved max loss for one leg's premium; it is refused before the broker."""
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1000")))
        opts.broker.replace_order = AsyncMock()
        await _vertical_600(opts)
        long_leg = (await _legs_by_symbol(tracking_store))[_occ(600)]
        with pytest.raises(ToolError) as refused:
            await replace_order_impl(
                make_ctx(opts),
                order_id=long_leg.order_id,
                limit_price=2.50,
                market=MarketType.OPTIONS,
            )
        assert str(refused.value) == (
            f"Order {long_leg.order_id} is one leg of a spread order, which can't be "
            "re-priced: cancel_order on it cancels the whole spread, then place the spread "
            "again at the new price."
        )
        opts.broker.replace_order.assert_not_awaited()
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600")
        }


class TestWorkingSpreadRefusalReason:
    """The agent can't cancel a spread, so the reason names what frees its room."""

    async def test_spread_reservation_named(self, tracking_store: TrackingStore) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1000")))
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await _vertical_600(opts, long_strike=610)
        assert str(refused.value) == (
            "Risk check failed: Total exposure $1200.00 would exceed max_exposure $1000.00 "
            "(includes $600.00 reserved for the max loss of your working spread orders "
            "— cancel any you no longer want, to free room)"
        )

    async def test_buys_and_spreads_named_apart(self, tracking_store: TrackingStore) -> None:
        opts, stock = await _reserving_states(
            tracking_store, RiskLimits(max_exposure=Decimal("1000"))
        )
        await _limit_order(stock, "MSFT", "buy", 2, 100.0)
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await _limit_order(stock, "AAPL", "buy", 3, 100.0)
        assert str(refused.value) == (
            "Risk check failed: Total exposure $1100.00 would exceed max_exposure $1000.00 "
            "(includes $200.00 reserved by your unfilled buy orders and $600.00 for the max "
            "loss of your working spread orders — cancel any you no longer want, to free room)"
        )

    async def test_a_replace_names_the_spread_part(self, tracking_store: TrackingStore) -> None:
        opts, stock = await _reserving_states(
            tracking_store, RiskLimits(max_exposure=Decimal("1000"))
        )
        working = await _limit_order(stock, "AAPL", "buy", 3, 100.0)
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await replace_order_impl(
                make_ctx(stock), order_id=working.id, qty=5, market=MarketType.STOCKS
            )
        assert str(refused.value) == (
            "Risk check failed: Total exposure $1100.00 would exceed max_exposure $1000.00 "
            "(includes $600.00 reserved for the max loss of your working spread orders "
            "— cancel any you no longer want, to free room)"
        )

    async def test_buys_alone_read_as_before(self, tracking_store: TrackingStore) -> None:
        _, stock = await _reserving_states(tracking_store, RiskLimits(max_exposure=Decimal("1000")))
        await _limit_order(stock, "MSFT", "buy", 8, 100.0)
        with pytest.raises(ToolError) as refused:
            await _limit_order(stock, "AAPL", "buy", 3, 100.0)
        assert str(refused.value) == (
            "Risk check failed: Total exposure $1100.00 would exceed max_exposure $1000.00 "
            "(includes $800.00 reserved by your unfilled buy orders — cancel any you no "
            "longer want, to free room)"
        )


class TestWorkingSpreadHoldsSlots:
    """Each leg of a working spread opens a position when it fills, so each
    holds a max_positions slot meanwhile — the short legs included."""

    async def test_second_vertical_sees_the_first_legs(self, tracking_store: TrackingStore) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_positions=2))
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await _vertical_600(opts, long_strike=610)
        assert str(refused.value) == (
            "Risk check failed: Spread would create 2 new position(s); total would be 4, "
            "max_positions is 2 (counting 2 leg(s) of your working spread orders)"
        )

    async def test_stock_buy_counts_working_spread_legs(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, stock = await _reserving_states(tracking_store, RiskLimits(max_positions=2))
        await _vertical_600(opts)
        with pytest.raises(ToolError) as refused:
            await _limit_order(stock, "AAPL", "buy", 1, 100.0)
        assert str(refused.value) == (
            "Risk check failed: Already at 2 positions (counting 2 leg(s) of your working "
            "spread orders) — max_positions is 2"
        )

    async def test_unfilled_buys_and_spread_legs_both_named(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, stock = await _reserving_states(tracking_store, RiskLimits(max_positions=3))
        await _vertical_600(opts)
        await _limit_order(stock, "MSFT", "buy", 1, 100.0)
        with pytest.raises(ToolError) as refused:
            await _limit_order(stock, "AAPL", "buy", 1, 100.0)
        assert str(refused.value) == (
            "Risk check failed: Already at 3 positions (counting 1 new symbol(s) with unfilled "
            "buy orders and 2 leg(s) of your working spread orders) — max_positions is 3"
        )

    async def test_every_working_leg_is_listed(self, tracking_store: TrackingStore) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_positions=9))
        await _vertical_600(opts)
        assert await tracking_store.get_pending_spread_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600"),
            _occ(605): ZERO,
        }
        short_leg = (await _legs_by_symbol(tracking_store))[_occ(605)]
        await _fill(tracking_store, short_leg.order_id, Decimal("2"), Decimal("2.00"))
        assert await tracking_store.get_pending_spread_notional_by_symbol(_RESERVE_SID) == {
            _occ(600): Decimal("600")
        }

    @pytest.mark.parametrize("status", ["expired", "canceled", "rejected", "done_for_day"])
    async def test_a_spread_that_ends_frees_its_slots(
        self, tracking_store: TrackingStore, status: str
    ) -> None:
        opts, stock = await _reserving_states(tracking_store, RiskLimits(max_positions=2))
        await _place_spread(opts, _call_vertical(600), qty=1, limit_price=1.00)
        with pytest.raises(ToolError, match="max_positions"):
            await _limit_order(stock, "AAPL", "buy", 1, 100.0)
        for row in await tracking_store.get_session_orders(_RESERVE_SID):
            await tracking_store.virtual_book.record_order_status(row.order_id, status)
        assert await tracking_store.get_pending_spread_notional_by_symbol(_RESERVE_SID) == {}
        await _limit_order(stock, "AAPL", "buy", 1, 100.0)

    async def test_the_same_spread_again_reuses_its_slots(
        self, tracking_store: TrackingStore
    ) -> None:
        opts, _ = await _reserving_states(tracking_store, RiskLimits(max_positions=2))
        await _vertical_600(opts)
        await _vertical_600(opts)
        assert opts.broker.submit_multileg_order.await_count == 2

    async def test_spread_with_no_max_loss_still_holds_slots(
        self, tracking_store: TrackingStore
    ) -> None:
        """A vertical at a $0 net price has no max loss to reserve, yet its two
        legs still open two positions."""
        opts, stock = await _reserving_states(tracking_store, RiskLimits(max_positions=2))
        await _place_spread(opts, _call_vertical(600), qty=1, limit_price=0.0)
        assert await tracking_store.get_pending_buy_notional_by_symbol(_RESERVE_SID) == {}
        with pytest.raises(ToolError, match="max_positions"):
            await _limit_order(stock, "AAPL", "buy", 1, 100.0)


# ── close_position_impl: mleg legs are skipped from cancel ─────────────────


class TestClosePositionMlegSkip:
    """close_position_impl must NOT cancel mleg legs (broker rejects DELETE on
    individual leg ids). The non-mleg orders for the same symbol are cancelled
    normally.
    """

    async def test_simple_orders_cancelled_mleg_skipped(self, vbook: VirtualBook) -> None:
        sym = "SPY260529C00800000"
        session_id = "sid"

        # Seed the vbook with an open mleg leg + an open simple order, and a
        # filled buy that creates the position to close.
        await vbook.record_order(
            order_id="entry-1",
            client_order_id="ptr-entry-1",
            session_id=session_id,
            strategy_name="strat",
            symbol=sym,
            side=OrderSide.BUY,
            qty=Decimal("1"),
            order_type="market",
            cycle_id="cyc",
            status="filled",
        )
        await vbook.record_fill(
            order_id="entry-1",
            total_filled_qty=Decimal("1"),
            filled_avg_price=Decimal("1"),
        )
        await vbook.record_order(
            order_id="mleg-1",
            client_order_id="ptr-mleg-1",
            session_id=session_id,
            strategy_name="strat",
            symbol=sym,
            side=OrderSide.SELL,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("2"),
            cycle_id="cyc",
            order_class=OrderClass.MLEG.value,
        )
        await vbook.record_order(
            order_id="simple-1",
            client_order_id="ptr-simple-1",
            session_id=session_id,
            strategy_name="strat",
            symbol=sym,
            side=OrderSide.SELL,
            qty=Decimal("1"),
            order_type="limit",
            limit_price=Decimal("2"),
            cycle_id="cyc",
        )

        order_response = Order(
            id="close-oid",
            symbol=sym,
            qty=Decimal("1"),
            filled_qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal("1"),
        )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))
        broker.submit_order = AsyncMock(return_value=order_response)
        broker.cancel_order = AsyncMock(return_value=None)
        broker.get_order = AsyncMock(
            return_value=Order(
                id="simple-1",
                symbol=sym,
                qty=Decimal("1"),
                filled_qty=Decimal("0"),
                side=OrderSide.SELL,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.CANCELED,
            )
        )

        state = _make_options_state(vbook, broker, session_id=session_id)
        ctx = MagicMock()
        ctx.lifespan_context = state

        await close_position_impl(
            ctx,
            symbol=sym,
            market=MarketType.OPTIONS,
        )

        # Only the simple order's id was cancelled at the broker; the mleg leg was skipped.
        cancelled_ids = [c.args[0] for c in broker.cancel_order.await_args_list]
        assert cancelled_ids == ["simple-1"]


class TestConcurrentOrderLock:
    """Concurrent same-session placements serialize through session_order_lock so
    their risk-check → submit → record critical sections can't interleave and
    overshoot cumulative risk caps."""

    async def test_concurrent_spreads_do_not_interleave(self, vbook: VirtualBook) -> None:
        legs = [
            MultilegLeg(
                symbol="SPY260529C00800000",
                side=OrderSide.BUY,
                position_intent=PositionIntent.BUY_TO_OPEN,
            ),
            MultilegLeg(
                symbol="SPY260529C00805000",
                side=OrderSide.SELL,
                position_intent=PositionIntent.SELL_TO_OPEN,
            ),
        ]
        events: list[str] = []

        async def slow_submit(_req: Any) -> Order:
            events.append("enter")
            await asyncio.sleep(0.02)  # hold the critical section open
            events.append("exit")
            return Order(
                id="p",
                symbol=None,
                qty=Decimal("1"),
                filled_qty=Decimal("0"),
                side=None,
                order_type=OrderType.LIMIT,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.ACCEPTED,
                limit_price=Decimal("0.50"),
                order_class=OrderClass.MLEG,
                legs=None,
            )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))
        broker.submit_multileg_order = slow_submit

        state = _make_options_state(vbook, broker)
        ctx = MagicMock()
        ctx.lifespan_context = state

        await asyncio.gather(
            place_spread_impl(ctx, legs=legs, qty=1, limit_price=0.50),
            place_spread_impl(ctx, legs=legs, qty=1, limit_price=0.50),
        )

        # Serialized: one full critical section completes before the next starts.
        # Without the lock this would be ["enter", "enter", "exit", "exit"].
        assert events == ["enter", "exit", "enter", "exit"]


class TestConcurrentClosePositionLock:
    """close_position_impl reads the position, then submits a close for the whole
    quantity. Without a lock spanning that window, two concurrent closes on the
    same symbol both read the pre-close qty and both sell all of it, flipping the
    book short."""

    async def test_concurrent_closes_do_not_oversell(self, vbook: VirtualBook) -> None:
        sym = "SPY260529C00800000"
        session_id = "sid"

        await vbook.record_order(
            order_id="entry-1",
            client_order_id="ptr-entry-1",
            session_id=session_id,
            strategy_name="strat",
            symbol=sym,
            side=OrderSide.BUY,
            qty=Decimal("10"),
            order_type="market",
            cycle_id="cyc",
        )
        await vbook.record_fill(
            order_id="entry-1",
            total_filled_qty=Decimal("10"),
            filled_avg_price=Decimal("1"),
        )

        events: list[str] = []
        submitted_qty: list[Decimal] = []
        counter = itertools.count()

        async def slow_submit(req: Any) -> Order:
            events.append("enter")
            submitted_qty.append(req.qty)
            await asyncio.sleep(0.02)  # hold the critical section open
            events.append("exit")
            return Order(
                id=f"close-{next(counter)}",
                symbol=sym,
                qty=req.qty,
                filled_qty=req.qty,
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.FILLED,
                filled_avg_price=Decimal("1"),
            )

        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = lambda e: str(e)
        broker.estimate_fee = MagicMock(return_value=Decimal("0"))
        broker.estimate_fee_in_base = MagicMock(return_value=Decimal("0"))
        broker.submit_order = AsyncMock(side_effect=slow_submit)
        broker.cancel_order = AsyncMock(return_value=None)

        state = _make_options_state(vbook, broker, session_id=session_id)
        ctx = MagicMock()
        ctx.lifespan_context = state

        from fastmcp.exceptions import ToolError

        results = await asyncio.gather(
            close_position_impl(ctx, symbol=sym, market=MarketType.OPTIONS),
            close_position_impl(ctx, symbol=sym, market=MarketType.OPTIONS),
            return_exceptions=True,
        )

        # One trip to the broker. Without the lock both closes read qty=10 before
        # either recorded its fill, giving ["enter", "enter", "exit", "exit"] and
        # two sells of 10 against a 10-share position.
        assert events == ["enter", "exit"]
        assert submitted_qty == [Decimal("10")]

        # The loser sees the position already flat and refuses.
        assert any(isinstance(r, ToolError) for r in results)

        pos = await vbook.get_position(session_id, sym)
        assert pos is None or pos.qty == Decimal("0")


# ── A long option can't be sold out from under a short it covers ──────────


class TestLegSaleKeepsShortsCovered:
    """Selling a long option is refused when it lowers the worst case of the
    calls (or puts) it is held with; buying a short back never is."""

    async def _state(self, store: TrackingStore) -> OptionsServerState:
        return (await _reserving_states(store, RiskLimits()))[0]

    async def _book(
        self,
        store: TrackingStore,
        symbol: str,
        qty: int,
        *,
        filled: bool = True,
        **row: Any,
    ) -> str:
        """Record an order for *qty* signed contracts at $1.00, filled unless told not."""
        order_id = f"seed-{symbol}-{qty}-{filled}"
        await store.record_session_order(
            order_id=order_id,
            client_order_id=f"ptr-{order_id}",
            session_id=_RESERVE_SID,
            strategy_name="example-options-trader",
            symbol=symbol,
            side="buy" if qty > 0 else "sell",
            qty=Decimal(abs(qty)),
            order_type="limit",
            limit_price=Decimal("100"),
            **row,
        )
        if filled:
            await store.virtual_book.record_fill_and_status(
                order_id, Decimal(abs(qty)), Decimal("1.00"), "filled"
            )
        return order_id

    async def _sell(self, state: Any, symbol: str, qty: int) -> Any:
        return await options_tools.place_option_order(
            symbol=symbol,
            qty=qty,
            side="sell",
            order_type="limit",
            limit_price=1.0,
            position_intent="sell_to_close",
            ctx=make_ctx(state),
        )

    async def test_selling_the_cover_is_refused(self, tracking_store: TrackingStore) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 2)
        await self._book(tracking_store, _occ(605), -2)
        with pytest.raises(ToolError) as refused:
            await self._sell(state, _occ(600), 1)
        assert str(refused.value) == (
            "Risk check failed: Cannot sell 1 SPY270115C00600000 — it covers your short "
            "SPY270115C00605000. Buy the short back first (buy_to_close); once that fill "
            "shows in your positions, sell this leg."
        )
        state.broker.submit_order.assert_not_awaited()
        sale = OrderRequest(
            symbol=_occ(600),
            qty=Decimal("1"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("1"),
        )
        positions = await tracking_store.virtual_book.get_positions(_RESERVE_SID)
        result = state.risk.check_order(sale, virtual_positions=positions)
        assert result.rejection_kind is RejectionKind.COVERS_SHORT

    def test_buy_to_close_passes_with_a_breaker_tripped(self) -> None:
        held = [
            Position(
                symbol=_occ(600),
                qty=Decimal("2"),
                side=OrderSide.BUY,
                avg_entry_price=Decimal("500"),
                cost_basis=Decimal("1000"),
                realized_pnl=Decimal("0"),
            ),
            Position(
                symbol=_occ(605),
                qty=Decimal("-2"),
                side=OrderSide.SELL,
                avg_entry_price=Decimal("200"),
                cost_basis=Decimal("400"),
                realized_pnl=Decimal("0"),
            ),
        ]
        risk = RiskManager(
            RiskLimits(max_loss=Decimal("1"), max_exposure=Decimal("1")), PortfolioRiskLimits()
        )
        buy_back = OrderRequest(
            symbol=_occ(605),
            qty=Decimal("2"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("3"),
            position_intent=PositionIntent.BUY_TO_CLOSE,
        )
        result = risk.check_order(buy_back, virtual_positions=held, realized_pnl=Decimal("-5"))
        assert result.passed, result.reason

    async def test_long_sells_once_the_short_is_closed(self, tracking_store: TrackingStore) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 1)
        await self._book(tracking_store, _occ(605), -1)
        await self._book(tracking_store, _occ(605), 1)  # the buy-back, filled
        await self._sell(state, _occ(600), 1)
        state.broker.submit_order.assert_awaited_once()

    async def test_an_extra_long_sells(self, tracking_store: TrackingStore) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 3)
        await self._book(tracking_store, _occ(605), -2)
        await self._sell(state, _occ(600), 1)
        with pytest.raises(ToolError, match="it covers your short"):
            await self._sell(state, _occ(600), 1)

    async def test_a_put_beside_a_call_spread_sells(self, tracking_store: TrackingStore) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 1)
        await self._book(tracking_store, _occ(605), -1)
        await self._book(tracking_store, _occ(590, call=False), 1)
        await self._sell(state, _occ(590, call=False), 1)
        state.broker.submit_order.assert_awaited_once()

    async def test_swapping_to_a_further_cover_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        """A far put bought cheap still covers the short, but fifty times worse: the
        near cover can't be sold."""
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600, call=False), -1)
        await self._book(tracking_store, _occ(595, call=False), 1)
        await self._book(tracking_store, _occ(350, call=False), 1)
        with pytest.raises(ToolError, match="it covers your short SPY270115P00600000"):
            await self._sell(state, _occ(595, call=False), 1)

    async def test_second_redundant_cover_is_refused_while_the_first_sale_is_pending(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600, call=False), -1)
        await self._book(tracking_store, _occ(610, call=False), 1)
        await self._book(tracking_store, _occ(620, call=False), 1)
        await self._sell(state, _occ(610, call=False), 1)
        with pytest.raises(ToolError, match="it covers your short"):
            await self._sell(state, _occ(620, call=False), 1)

    async def test_working_spreads_short_leg_counts_before_its_fill_is_booked(
        self, tracking_store: TrackingStore
    ) -> None:
        """The spread's long leg is booked, its short leg's fill not yet."""
        state = await self._state(tracking_store)
        spread = {"order_class": "mleg", "spread_group_id": "spread-1"}
        await self._book(tracking_store, _occ(600), 1, **spread)
        await self._book(tracking_store, _occ(605), -1, filled=False, **spread)
        with pytest.raises(ToolError, match="it covers your short SPY270115C00605000"):
            await self._sell(state, _occ(600), 1)

    async def test_a_long_beside_a_working_spread_closes(
        self, tracking_store: TrackingStore
    ) -> None:
        """A working spread's legs fill together, so it covers its own short leg and
        asks nothing of a long the session holds beside it."""
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 2)
        spread = {"order_class": "mleg", "spread_group_id": "spread-1"}
        await self._book(tracking_store, _occ(610), 1, filled=False, **spread)
        await self._book(tracking_store, _occ(615), -1, filled=False, **spread)
        await options_tools.close_option_position(symbol=_occ(600), ctx=make_ctx(state))
        sent = state.broker.submit_order.await_args.args[0]
        assert (sent.symbol, sent.side, sent.qty) == (_occ(600), OrderSide.SELL, Decimal("2"))

    async def test_a_working_spreads_long_covers_only_its_own_short(
        self, tracking_store: TrackingStore
    ) -> None:
        """A working strangle's unfilled long call is no cover for a short the
        session holds: the strangle may never fill."""
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 1)
        await self._book(tracking_store, _occ(605), -1)
        strangle = {"order_class": "mleg", "spread_group_id": "strangle-1"}
        await self._book(tracking_store, _occ(602), 1, filled=False, **strangle)
        await self._book(tracking_store, _occ(590, call=False), 1, filled=False, **strangle)
        with pytest.raises(ToolError, match="it covers your short SPY270115C00605000"):
            await self._sell(state, _occ(600), 1)

    async def test_close_option_position_refuses_the_cover_before_cancelling_anything(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 2)
        await self._book(tracking_store, _occ(605), -2)
        exit_order = await self._book(tracking_store, _occ(600), -2, filled=False)
        with pytest.raises(ToolError, match="it covers your short SPY270115C00605000"):
            await options_tools.close_option_position(symbol=_occ(600), ctx=make_ctx(state))
        state.broker.cancel_order.assert_not_awaited()
        state.broker.submit_order.assert_not_awaited()
        row = await tracking_store.get_session_order(exit_order)
        assert row is not None and row.status == "submitted"

    async def test_close_option_position_closes_the_short_leg(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 2)
        await self._book(tracking_store, _occ(605), -2)
        await options_tools.close_option_position(symbol=_occ(605), ctx=make_ctx(state))
        sent = state.broker.submit_order.await_args.args[0]
        assert (sent.symbol, sent.side, sent.qty) == (_occ(605), OrderSide.BUY, Decimal("2"))

    async def test_replace_cannot_grow_a_sale_past_the_cover(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await self._state(tracking_store)
        await self._book(tracking_store, _occ(600), 3)
        await self._book(tracking_store, _occ(605), -2)
        sale = await self._sell(state, _occ(600), 1)
        with pytest.raises(ToolError, match="Cannot sell 2 SPY270115C00600000 — it covers"):
            await options_tools.replace_option_order(order_id=sale.id, qty=2, ctx=make_ctx(state))
        state.broker.replace_order.assert_not_awaited()
