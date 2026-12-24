"""Tests for the crypto MCP server tool handlers."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from fastmcp.exceptions import ToolError
from pydantic_core import to_json

from printer.brokers.alpaca.crypto_market_data import CryptoMarketDataClient
from printer.config import RiskLimits
from printer.mcp.state import CryptoServerState
from printer.mcp.tools.market.crypto import (
    close_crypto_position,
    get_crypto_asset,
    get_crypto_bars,
    get_crypto_news,
    get_crypto_position,
    get_crypto_quote,
    get_crypto_quotes,
    get_crypto_snapshot,
    get_crypto_technicals,
    place_crypto_order,
    replace_crypto_order,
)
from printer.mcp.tools.orders import (
    cancel_all_orders,
    get_order,
    get_orders,
    get_portfolio,
    get_positions,
)
from printer.support.types import AgentRole, MarketType
from printer.tracking.store import TrackingStore
from printer.trading.models import (
    Bar,
    MarketSnapshot,
    NewsArticle,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Quote,
    TimeInForce,
)
from tests.helpers import _SENTINEL, make_base_state_kwargs, make_ctx

# ── Test infrastructure ─────────────────────────────────────────────────────

_NOW = datetime.now(UTC)


async def _make_crypto_state(
    tracking_store: TrackingStore,
    risk_limits: RiskLimits | None = None,
    cycle_id: str | object | None = _SENTINEL,
    session_id: str | None = "test-session",
    read_only: bool = False,
) -> CryptoServerState:
    """Create a CryptoServerState with mock clients for crypto testing."""
    base = await make_base_state_kwargs(
        tracking_store,
        risk_limits,
        cycle_id,
        session_id=session_id or "test-session",
        read_only=read_only,
    )
    base["session_id"] = session_id  # preserve None if passed
    from printer.brokers import BrokerName
    from printer.brokers.alpaca.client import AlpacaAPIError

    broker = AsyncMock()
    broker.name = BrokerName.ALPACA
    broker.error_types = (AlpacaAPIError, ConnectionError, TimeoutError, OSError)
    broker.format_error = lambda e: str(e)
    broker.estimate_fee = lambda **_kw: Decimal("0")
    broker.estimate_fee_in_base = lambda **_kw: Decimal("0")
    # Default quote so market-order price estimation sees a real Quote (the
    # empty-book guard compares a side of it); tests override per scenario.
    market_data = AsyncMock(spec=CryptoMarketDataClient)
    market_data.get_latest_quote.return_value = _sample_quote()
    return CryptoServerState(
        **base,
        broker=broker,
        market_data=market_data,
        market=MarketType.CRYPTO,
        default_time_in_force=TimeInForce.GTC,
    )


def _sample_order(
    *,
    status: OrderStatus = OrderStatus.NEW,
    filled_qty: Decimal = Decimal("0"),
    filled_avg_price: Decimal | None = None,
) -> Order:
    return Order(
        id="ord-crypto-123",
        client_order_id="ptr-test-abc123",
        symbol="BTC/USD",
        qty=Decimal("0.5"),
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        status=status,
        filled_qty=filled_qty,
        filled_avg_price=filled_avg_price,
        created_at=_NOW,
        updated_at=_NOW,
    )


def _sample_quote() -> Quote:
    return Quote(
        symbol="BTC/USD",
        bid_price=Decimal("50000"),
        ask_price=Decimal("50100"),
        bid_size=Decimal("1"),
        ask_size=Decimal("2"),
        timestamp=_NOW,
    )


def _sample_bar() -> Bar:
    return Bar(
        symbol="BTC/USD",
        timestamp=_NOW,
        open=Decimal("49000"),
        high=Decimal("51000"),
        low=Decimal("48500"),
        close=Decimal("50500"),
        volume=Decimal("150"),
        vwap=Decimal("50000"),
    )


def _sample_snapshot() -> MarketSnapshot:
    return MarketSnapshot(
        symbol="BTC/USD",
        latest_trade_price=Decimal("50000"),
        latest_trade_size=Decimal("0.5"),
        latest_trade_timestamp=_NOW,
        bid_price=Decimal("49999"),
        ask_price=Decimal("50001"),
        bid_size=Decimal("1"),
        ask_size=Decimal("2"),
    )


# ── Account / Portfolio tests ─────────────────────────────────────────────


class TestGetPortfolio:
    async def test_returns_portfolio(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        result = await get_portfolio(ctx=ctx)
        assert result.account.strategy_name == "test-strategy"
        assert result.position_count == 0


# ── Position tests ─────────────────────────────────────────────────────────


class TestGetPositions:
    async def test_empty(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        result = await get_positions(ctx=ctx)
        assert result.positions == []


class TestGetPosition:
    async def test_not_found(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="No position"):
            await get_crypto_position("BTC/USD", ctx=ctx)


# ── Order tests ─────────────────────────────────────────────────────────────


class TestPlaceOrder:
    async def test_successful_order(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.broker.submit_order.return_value = _sample_order()
        state.market_data.get_latest_quote.return_value = _sample_quote()
        ctx = make_ctx(state)

        result = await place_crypto_order(
            symbol="BTC/USD",
            qty=0.5,
            side="buy",
            order_type="market",
            ctx=ctx,
        )
        assert result.id == "ord-crypto-123"
        assert result.symbol == "BTC/USD"

    async def test_risk_rejection(self, tracking_store: TrackingStore) -> None:
        limits = RiskLimits(blocked_symbols=["BTC/USD"])
        state = await _make_crypto_state(tracking_store, risk_limits=limits)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_crypto_order(symbol="BTC/USD", qty=0.5, side="buy", ctx=ctx)

    async def test_invalid_side(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid order"):
            await place_crypto_order(symbol="BTC/USD", qty=0.5, side="invalid", ctx=ctx)

    async def test_read_only_rejected(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store, read_only=True)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="read-only"):
            await place_crypto_order(symbol="BTC/USD", qty=0.5, side="buy", ctx=ctx)

    async def test_filled_order_records_fill(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        filled_order = _sample_order(
            status=OrderStatus.FILLED,
            filled_qty=Decimal("0.5"),
            filled_avg_price=Decimal("50050"),
        )
        state.broker.submit_order.return_value = filled_order
        state.market_data.get_latest_quote.return_value = _sample_quote()
        ctx = make_ctx(state)

        result = await place_crypto_order(symbol="BTC/USD", qty=0.5, side="buy", ctx=ctx)
        assert result.status == OrderStatus.FILLED

    async def test_crypto_notional_market_buy_reserves(self, tracking_store: TrackingStore) -> None:
        """An unfilled notional buy reads back its notional, and reserves it (to the
        synthetic qty's precision) until its fill is booked."""
        state = await _make_crypto_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("1500"))
        )
        state.broker.submit_order.return_value = _sample_order(
            status=OrderStatus.ACCEPTED
        ).model_copy(update={"qty": None, "notional": Decimal("1000")})
        ctx = make_ctx(state)

        result = await place_crypto_order(symbol="BTC/USD", notional=1000.0, side="buy", ctx=ctx)
        body = json.loads(to_json(result))
        assert "qty" not in body and body["notional"] == "1000"
        pending = await tracking_store.get_pending_buy_notional_by_symbol("test-session")
        assert abs(pending["BTC/USD"] - Decimal("1000")) < Decimal("0.01")
        with pytest.raises(ToolError, match="reserved by your unfilled buy orders"):
            await place_crypto_order(symbol="BTC/USD", notional=600.0, side="buy", ctx=ctx)
        assert state.broker.submit_order.call_count == 1


class TestClosePosition:
    async def test_no_position(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="No position"):
            await close_crypto_position("BTC/USD", ctx=ctx)

    async def test_close_existing(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        # Set up a virtual position
        vbook = state.virtual_book
        await vbook.record_order(
            order_id="ord-1",
            client_order_id="ptr-1",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="BTC/USD",
            side=OrderSide.BUY,
            qty=Decimal("0.5"),
        )
        await vbook.record_fill("ord-1", Decimal("0.5"), Decimal("50000"))

        state.broker.submit_order.return_value = _sample_order(
            status=OrderStatus.FILLED,
            filled_qty=Decimal("0.5"),
            filled_avg_price=Decimal("50100"),
        )
        ctx = make_ctx(state)
        result = await close_crypto_position("BTC/USD", ctx=ctx)
        assert result.order.status == OrderStatus.FILLED


# ── Market Data tests ──────────────────────────────────────────────────────


class TestGetQuote:
    async def test_returns_quote(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_latest_quote.return_value = _sample_quote()
        ctx = make_ctx(state)
        result = await get_crypto_quote("BTC/USD", ctx=ctx)
        assert result.symbol == "BTC/USD"
        assert result.bid_price is not None


class TestGetQuotes:
    async def test_returns_quotes(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_latest_quotes.return_value = [_sample_quote()]
        ctx = make_ctx(state)
        result = await get_crypto_quotes("BTC/USD,ETH/USD", ctx=ctx)
        assert len(result.quotes) == 1


class TestGetBars:
    async def test_returns_bars(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_bars.return_value = [_sample_bar()]
        ctx = make_ctx(state)
        result = await get_crypto_bars("BTC/USD", ctx=ctx)
        assert len(result.bars) == 1
        assert result.bars[0].symbol == "BTC/USD"


class TestGetSnapshot:
    async def test_returns_snapshot(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_snapshot.return_value = _sample_snapshot()
        ctx = make_ctx(state)
        result = await get_crypto_snapshot("BTC/USD", ctx=ctx)
        assert result.symbol == "BTC/USD"


class TestGetTechnicals:
    async def test_returns_technicals(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        # Need enough bars for technicals computation
        bars = [
            Bar(
                symbol="BTC/USD",
                timestamp=_NOW,
                open=Decimal(str(50000 + i * 100)),
                high=Decimal(str(51000 + i * 100)),
                low=Decimal(str(49000 + i * 100)),
                close=Decimal(str(50500 + i * 100)),
                volume=Decimal("100"),
                vwap=Decimal(str(50000 + i * 100)),
            )
            for i in range(50)
        ]
        state.market_data.get_bars.return_value = bars
        ctx = make_ctx(state)
        result = await get_crypto_technicals("BTC/USD", ctx=ctx)
        assert result.symbol == "BTC/USD"

    async def test_no_bars(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_bars.return_value = []
        ctx = make_ctx(state)
        with pytest.raises(ToolError):
            await get_crypto_technicals("BTC/USD", ctx=ctx)


class TestGetNews:
    async def test_returns_news(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_news.return_value = [
            NewsArticle(
                id=1,
                headline="Bitcoin hits new high",
                source="CryptoNews",
                url="https://example.com/1",
                summary="BTC surges past $100k",
                created_at=str(_NOW),
                updated_at=str(_NOW),
                symbols=["BTC/USD"],
                author="Test Author",
            )
        ]
        ctx = make_ctx(state)
        result = await get_crypto_news("BTC/USD", ctx=ctx)
        assert len(result.articles) == 1
        assert result.articles[0].headline == "Bitcoin hits new high"

    async def test_no_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        state.market_data.get_news.return_value = []
        ctx = make_ctx(state)
        result = await get_crypto_news(ctx=ctx)
        assert result.articles == []


# ── Common tools tests ──────────────────────────────────────────────────────


class TestCommonTools:
    async def test_get_orders_empty(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        result = await get_orders(ctx=ctx)
        assert result.orders == []
        assert result.total == 0

    async def test_get_order_not_found(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="none of your orders has id"):
            await get_order("nonexistent", ctx=ctx)

    async def test_cancel_all_empty(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store)
        ctx = make_ctx(state)
        result = await cancel_all_orders(ctx=ctx)
        assert result.count == 0


class TestReplaceOrder:
    async def test_replace_crypto_order(self, tracking_store: TrackingStore) -> None:
        """Replace order should work for crypto orders."""
        state = await _make_crypto_state(tracking_store)
        cycle_id = await tracking_store.create_cycle(
            harness="test", model="test", agent_role=AgentRole.AGENT
        )
        state.cycle_id = cycle_id
        ctx = make_ctx(state)

        # Set up an existing limit order in vbook
        await tracking_store.record_session_order(
            order_id="ord-crypto-123",
            client_order_id="ptr-test-crypto",
            session_id="test-session",
            strategy_name="test-strategy",
            symbol="BTC/USD",
            side="buy",
            qty=Decimal("0.5"),
            order_type="limit",
            limit_price=Decimal("50000"),
            cycle_id=cycle_id,
        )

        new_order = Order(
            id="ord-crypto-456",
            symbol="BTC/USD",
            qty=Decimal("0.5"),
            filled_qty=Decimal("0"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.NEW,
            limit_price=Decimal("49500"),
            replaces="ord-crypto-123",
        )
        state.broker.replace_order.return_value = new_order

        result = await replace_crypto_order(
            order_id="ord-crypto-123",
            limit_price=49500.0,
            ctx=ctx,
        )
        assert result.id == "ord-crypto-456"
        assert result.replaces == "ord-crypto-123"

        # Old order should be marked replaced
        old = await tracking_store.get_session_order("ord-crypto-123")
        assert old is not None
        assert old.status == "replaced"

    async def test_replace_read_only_rejected(self, tracking_store: TrackingStore) -> None:
        state = await _make_crypto_state(tracking_store, read_only=True)
        ctx = make_ctx(state)
        with pytest.raises(ToolError, match="read-only"):
            await replace_crypto_order(order_id="ord-1", limit_price=50000.0, ctx=ctx)


# ── get_crypto_asset ──────────────────────────────────────────────────────


class TestGetCryptoAsset:
    async def test_returns_asset_info(self, tracking_store: TrackingStore) -> None:
        from printer.trading.models import AssetInfo

        state = await _make_crypto_state(tracking_store)
        state.broker.get_asset.return_value = AssetInfo(
            symbol="BTC/USD",
            name="Bitcoin / US Dollar",
            asset_class="crypto",
            exchange="CRYPTO",
            status="active",
            tradable=True,
            fractionable=True,
        )
        ctx = make_ctx(state)
        result = await get_crypto_asset("BTC/USD", ctx=ctx)
        assert result.symbol == "BTC/USD"
        assert result.asset_class == "crypto"
