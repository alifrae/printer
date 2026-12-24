"""Tests for AlpacaClient conversion functions and retry logic."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import structlog
import structlog.testing

from printer.brokers.alpaca.client import (
    _ORDERS_MAX_PAGES,
    AlpacaAPIError,
    AlpacaClient,
    _build_order_body,
    _position_side,
    parse_order,
    parse_position,
)
from printer.support.retry import is_retryable_broker as is_retryable_alpaca
from printer.support.retry import retry_async
from printer.trading.models import (
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    StopLoss,
    TakeProfit,
    TimeInForce,
)
from tests.helpers import make_settings
from tests.helpers import mock_response as _mock_response

# ── _position_side ────────────────────────────────────────────────────────


class TestPositionSide:
    def test_long_maps_to_buy(self) -> None:
        assert _position_side("long") == OrderSide.BUY

    def test_short_maps_to_sell(self) -> None:
        assert _position_side("short") == OrderSide.SELL

    def test_unknown_side_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown position side"):
            _position_side("flat")


# ── parse_position ──────────────────────────────────────────────────────


def _mock_position_data(**overrides: object) -> dict[str, Any]:
    """Create a dict mimicking an Alpaca position JSON response."""
    defaults: dict[str, Any] = {
        "symbol": "AAPL",
        "qty": "10",
        "side": "long",
        "market_value": "1500.00",
        "cost_basis": "1400.00",
        "unrealized_pl": "100.00",
        "unrealized_plpc": "0.0714",
        "current_price": "150.00",
        "avg_entry_price": "140.00",
    }
    defaults.update(overrides)
    return defaults


class TestConvertPosition:
    def test_all_fields_mapped(self) -> None:
        pos = parse_position(_mock_position_data())
        assert pos.symbol == "AAPL"
        assert pos.qty == Decimal("10")
        assert pos.side == OrderSide.BUY
        assert pos.market_value == Decimal("1500.00")
        assert pos.cost_basis == Decimal("1400.00")
        assert pos.unrealized_pnl == Decimal("100.00")
        assert pos.current_price == Decimal("150.00")
        assert pos.avg_entry_price == Decimal("140.00")

    def test_short_position(self) -> None:
        pos = parse_position(_mock_position_data(side="short"))
        assert pos.side == OrderSide.SELL

    def test_decimal_precision_preserved(self) -> None:
        pos = parse_position(_mock_position_data(current_price="123.4567"))
        assert pos.current_price == Decimal("123.4567")

    def test_crypto_symbol_normalized(self) -> None:
        """Alpaca positions API returns BTCUSD; normalize to BTC/USD."""
        pos = parse_position(_mock_position_data(symbol="BTCUSD", asset_class="crypto"))
        assert pos.symbol == "BTC/USD"

    def test_crypto_slash_format_preserved(self) -> None:
        """Already-normalized BTC/USD passes through unchanged."""
        pos = parse_position(_mock_position_data(symbol="BTC/USD", asset_class="crypto"))
        assert pos.symbol == "BTC/USD"

    def test_equity_symbol_unchanged(self) -> None:
        """Equity symbols are never modified."""
        pos = parse_position(_mock_position_data(symbol="AAPL", asset_class="us_equity"))
        assert pos.symbol == "AAPL"

    def test_crypto_normalization_multiple_pairs(self) -> None:
        """All crypto pairs ending in USD are normalized when asset_class=crypto."""
        for raw, expected in [
            ("ETHUSD", "ETH/USD"),
            ("SOLUSD", "SOL/USD"),
            ("DOGEUSD", "DOGE/USD"),
        ]:
            pos = parse_position(_mock_position_data(symbol=raw, asset_class="crypto"))
            assert pos.symbol == expected, f"{raw} → {pos.symbol}, expected {expected}"

    def test_crypto_normalization_non_usd_quotes(self) -> None:
        """Known non-USD quote suffixes are matched longest-first."""
        for raw, expected in [
            ("ETHUSDT", "ETH/USDT"),
            ("AAVEUSDC", "AAVE/USDC"),
            ("ETHBTC", "ETH/BTC"),
            ("USDTUSD", "USDT/USD"),  # Tether/USD must not match its own USDT prefix
        ]:
            pos = parse_position(_mock_position_data(symbol=raw, asset_class="crypto"))
            assert pos.symbol == expected, f"{raw} → {pos.symbol}, expected {expected}"

    def test_crypto_unknown_quote_passes_through(self) -> None:
        """A symbol with no recognized quote suffix is left untouched."""
        pos = parse_position(_mock_position_data(symbol="ETHEUR", asset_class="crypto"))
        assert pos.symbol == "ETHEUR"


# ── parse_order ─────────────────────────────────────────────────────────


def _mock_order_data(**overrides: object) -> dict[str, Any]:
    """Create a dict mimicking an Alpaca order JSON response."""
    now = datetime.now(UTC).isoformat()
    defaults: dict[str, Any] = {
        "id": "order-123",
        "symbol": "MSFT",
        "qty": "5",
        "filled_qty": "0",
        "side": "buy",
        "type": "market",
        "time_in_force": "day",
        "status": "new",
        "limit_price": None,
        "stop_price": None,
        "filled_avg_price": None,
        "submitted_at": now,
        "filled_at": None,
        "client_order_id": None,
    }
    defaults.update(overrides)
    return defaults


class TestConvertOrder:
    def test_market_order_fields(self) -> None:
        order = parse_order(_mock_order_data())
        assert order.id == "order-123"
        assert order.symbol == "MSFT"
        assert order.qty == Decimal("5")
        assert order.filled_qty == Decimal("0")
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.MARKET
        assert order.time_in_force == TimeInForce.DAY
        assert order.status == OrderStatus.NEW
        assert order.limit_price is None
        assert order.stop_price is None
        assert order.filled_avg_price is None

    def test_notional_order_null_qty(self) -> None:
        # A dollar-amount order reports qty=null and its notional; an
        # externally-placed one shouldn't crash the shared-account order parse.
        order = parse_order(_mock_order_data(qty=None, notional="250"))
        assert (order.qty, order.notional) == (None, Decimal("250"))

    def test_limit_order_with_prices(self) -> None:
        order = parse_order(_mock_order_data(type="limit", limit_price="155.50"))
        assert order.order_type == OrderType.LIMIT
        assert order.limit_price == Decimal("155.50")

    def test_filled_order(self) -> None:
        now = datetime.now(UTC).isoformat()
        order = parse_order(
            _mock_order_data(
                status="filled",
                filled_qty="5",
                filled_avg_price="152.30",
                filled_at=now,
            )
        )
        assert order.status == OrderStatus.FILLED
        assert order.filled_qty == Decimal("5")
        assert order.filled_avg_price == Decimal("152.30")
        assert order.filled_at is not None

    def test_none_filled_qty_defaults_to_zero(self) -> None:
        order = parse_order(_mock_order_data(filled_qty=None))
        assert order.filled_qty == Decimal("0")

    def test_auction_orders_and_bidding_status_parse(self) -> None:
        """Every time in force and status Alpaca documents, including the auction ones
        an order placed outside Printer can carry."""
        on_open = parse_order(_mock_order_data(time_in_force="opg", status="accepted_for_bidding"))
        on_close = parse_order(_mock_order_data(time_in_force="cls"))
        assert (on_open.time_in_force, on_open.status) == (
            TimeInForce.OPG,
            OrderStatus.ACCEPTED_FOR_BIDDING,
        )
        assert on_close.time_in_force == TimeInForce.CLS


# ── _build_order_body ─────────────────────────────────────────────────────


class TestBuildOrderBody:
    def test_market_order(self) -> None:
        req = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = _build_order_body(req)
        assert result["symbol"] == "AAPL"
        assert result["qty"] == "10"
        assert result["side"] == "buy"
        assert result["type"] == "market"
        assert result["time_in_force"] == "day"
        assert "limit_price" not in result
        assert "stop_price" not in result

    def test_limit_order(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("5"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150.00"),
        )
        result = _build_order_body(req)
        assert result["type"] == "limit"
        assert result["limit_price"] == "150.00"

    def test_stop_order(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("5"),
            side=OrderSide.SELL,
            order_type=OrderType.STOP,
            stop_price=Decimal("140.00"),
        )
        result = _build_order_body(req)
        assert result["type"] == "stop"
        assert result["stop_price"] == "140.00"

    def test_stop_limit_order(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("5"),
            side=OrderSide.SELL,
            order_type=OrderType.STOP_LIMIT,
            limit_price=Decimal("139.00"),
            stop_price=Decimal("140.00"),
        )
        result = _build_order_body(req)
        assert result["type"] == "stop_limit"
        assert result["limit_price"] == "139.00"
        assert result["stop_price"] == "140.00"

    def test_trailing_stop_order(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("5"),
            side=OrderSide.SELL,
            order_type=OrderType.TRAILING_STOP,
            trail_percent=Decimal("2.5"),
        )
        result = _build_order_body(req)
        assert result["type"] == "trailing_stop"
        assert result["trail_percent"] == "2.5"

    def test_client_order_id_included(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            client_order_id="my-id-123",
        )
        result = _build_order_body(req)
        assert result["client_order_id"] == "my-id-123"

    def test_extended_hours_included_when_set(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150.00"),
            extended_hours=True,
        )
        result = _build_order_body(req)
        assert result["extended_hours"] is True

    def test_extended_hours_omitted_by_default(self) -> None:
        req = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = _build_order_body(req)
        assert "extended_hours" not in result


# ── Retry logic ──────────────────────────────────────────────────────────


class TestIsRetryable:
    def test_connection_error_retryable(self) -> None:
        assert is_retryable_alpaca(ConnectionError("reset")) is True

    def test_timeout_error_retryable(self) -> None:
        assert is_retryable_alpaca(TimeoutError()) is True

    def test_os_error_retryable(self) -> None:
        assert is_retryable_alpaca(OSError("network down")) is True

    def test_httpx_timeout_retryable(self) -> None:
        assert is_retryable_alpaca(httpx.ReadTimeout("timeout")) is True

    def test_api_error_429_retryable(self) -> None:
        err = AlpacaAPIError(429, "rate limited")
        assert is_retryable_alpaca(err) is True

    def test_api_error_503_retryable(self) -> None:
        err = AlpacaAPIError(503, "service unavailable")
        assert is_retryable_alpaca(err) is True

    def test_api_error_504_retryable(self) -> None:
        err = AlpacaAPIError(504, "gateway timeout")
        assert is_retryable_alpaca(err) is True

    def test_api_error_500_retryable(self) -> None:
        err = AlpacaAPIError(500, "internal server error")
        assert is_retryable_alpaca(err) is True

    def test_api_error_502_retryable(self) -> None:
        err = AlpacaAPIError(502, "bad gateway")
        assert is_retryable_alpaca(err) is True

    def test_api_error_400_not_retryable(self) -> None:
        err = AlpacaAPIError(400, "bad request")
        assert is_retryable_alpaca(err) is False

    def test_api_error_422_not_retryable(self) -> None:
        err = AlpacaAPIError(422, "unprocessable")
        assert is_retryable_alpaca(err) is False

    def test_httpx_read_error_retryable(self) -> None:
        assert is_retryable_alpaca(httpx.ReadError("broken pipe")) is True

    def test_httpx_write_error_retryable(self) -> None:
        assert is_retryable_alpaca(httpx.WriteError("write failed")) is True

    def test_value_error_not_retryable(self) -> None:
        assert is_retryable_alpaca(ValueError("bad input")) is False


class TestRetry:
    _RETRY_KWARGS: ClassVar[dict[str, Any]] = {
        "is_retryable": is_retryable_alpaca,
        "event_name": "alpaca_retry",
    }

    async def test_succeeds_on_first_attempt(self) -> None:
        result = await retry_async(AsyncMock(return_value="ok"), **self._RETRY_KWARGS)
        assert result == "ok"

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_retries_on_connection_error(self, _sleep: AsyncMock) -> None:
        call_count = 0

        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("reset")
            return "recovered"

        result = await retry_async(flaky, **self._RETRY_KWARGS)
        assert result == "recovered"
        assert call_count == 3

    async def test_raises_non_retryable_immediately(self) -> None:
        async def bad() -> str:
            raise ValueError("invalid")

        with pytest.raises(ValueError, match="invalid"):
            await retry_async(bad, **self._RETRY_KWARGS)

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_raises_after_max_attempts(self, _sleep: AsyncMock) -> None:
        async def always_fails() -> str:
            raise ConnectionError("down")

        with pytest.raises(ConnectionError, match="down"):
            await retry_async(always_fails, **self._RETRY_KWARGS)


# ── AlpacaClient wrapper methods ──────────────────────────────────────────


def _make_client() -> AlpacaClient:
    """Create an AlpacaClient with mocked httpx.AsyncClient."""
    with patch("printer.brokers.alpaca.client.httpx.AsyncClient"):
        return AlpacaClient(make_settings())


class TestAlpacaClientGetClock:
    async def test_returns_market_clock(self) -> None:
        client = _make_client()
        now = datetime.now(UTC).isoformat()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "timestamp": now,
                    "is_open": True,
                    "next_open": now,
                    "next_close": now,
                }
            )
        )
        result = await client.get_clock()
        assert result.is_open is True


class TestAlpacaClientGetAccount:
    async def test_returns_account_summary(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "equity": "50000.00",
                    "cash": "20000.00",
                    "buying_power": "40000.00",
                    "portfolio_value": "50000.00",
                    "last_equity": "49500.00",
                }
            )
        )
        result = await client.get_account()
        assert result.equity == Decimal("50000.00")
        assert result.cash == Decimal("20000.00")
        assert result.daily_pnl == Decimal("500.00")

    async def test_zero_last_equity_no_crash(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "equity": "50000.00",
                    "cash": "20000.00",
                    "buying_power": "40000.00",
                    "portfolio_value": "50000.00",
                    "last_equity": "0",
                }
            )
        )
        result = await client.get_account()
        assert result.daily_pnl == Decimal("50000.00")


class TestAlpacaClientGetPositions:
    async def test_returns_positions(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=[_mock_position_data()])
        )
        result = await client.get_positions()
        assert len(result) == 1
        assert result[0].symbol == "AAPL"
        assert result[0].qty == Decimal("10")


class TestAlpacaClientSubmitOrder:
    async def test_submits_market_order(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=_mock_order_data(id="order-1", symbol="AAPL"))
        )
        req = OrderRequest(symbol="AAPL", qty=Decimal("10"), side=OrderSide.BUY)
        result = await client.submit_order(req)
        assert result.id == "order-1"
        assert result.symbol == "AAPL"


class TestAlpacaClientCryptoFeeActivities:
    async def test_sums_usd_fees_per_order_skipping_unattributable(self) -> None:
        """Shapes observed live: USD CFEE rows carry order_id + negative
        net_amount; base-asset rows have symbol/qty; equity-style rows lack
        order_id entirely."""
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data=[
                    {"activity_type": "CFEE", "order_id": "o1", "net_amount": "-2.13"},
                    {"activity_type": "CFEE", "order_id": "o1", "net_amount": "-0.50"},
                    {"activity_type": "CFEE", "order_id": "o2", "net_amount": "-1.00"},
                    # Base-asset fee (symbol set) — taken in crypto qty, skip.
                    {
                        "activity_type": "CFEE",
                        "order_id": "o3",
                        "symbol": "ETHUSD",
                        "qty": "-0.0007",
                        "net_amount": "0",
                    },
                    # Unattributed — skip.
                    {"activity_type": "CFEE", "order_id": None, "net_amount": "-9.99"},
                ]
            )
        )
        fees = await client.get_crypto_fee_activities("2026-01-01")
        assert fees == {"o1": Decimal("2.63"), "o2": Decimal("1.00")}


class TestAlpacaClientCancelOrder:
    async def test_cancel_returns_none(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(status_code=204, json_data=None)
        )
        await client.cancel_order("order-1")
        client._http.request.assert_awaited_once()

    @pytest.mark.parametrize("status", [422, 500])
    async def test_cancel_error_propagates(self, status: int) -> None:
        client = _make_client()
        client._request = AsyncMock(side_effect=AlpacaAPIError(status, "refused"))
        with pytest.raises(AlpacaAPIError):
            await client.cancel_order("ord-1")


# ── Bracket order body ──────────────────────────────────────────────────


class TestBuildOrderBodyBracket:
    def test_bracket_order_includes_legs(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfit(limit_price=Decimal("170")),
            stop_loss=StopLoss(stop_price=Decimal("140")),
        )
        result = _build_order_body(req)
        assert result["order_class"] == "bracket"
        assert result["take_profit"] == {"limit_price": "170"}
        assert result["stop_loss"] == {"stop_price": "140"}

    def test_bracket_with_stop_limit_leg(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfit(limit_price=Decimal("170")),
            stop_loss=StopLoss(stop_price=Decimal("140"), limit_price=Decimal("139")),
        )
        result = _build_order_body(req)
        assert result["stop_loss"] == {"stop_price": "140", "limit_price": "139"}

    def test_oto_with_take_profit_only(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("150"),
            order_class=OrderClass.OTO,
            take_profit=TakeProfit(limit_price=Decimal("170")),
        )
        result = _build_order_body(req)
        assert result["order_class"] == "oto"
        assert result["take_profit"] == {"limit_price": "170"}
        assert "stop_loss" not in result

    def test_simple_order_omits_order_class(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
        )
        result = _build_order_body(req)
        assert "order_class" not in result
        assert "take_profit" not in result
        assert "stop_loss" not in result


# ── parse_order with legs ───────────────────────────────────────────────


class TestParseOrderBracket:
    def test_bracket_order_with_legs(self) -> None:
        data = _mock_order_data(
            order_class="bracket",
            legs=[
                _mock_order_data(
                    id="leg-tp-1",
                    side="sell",
                    type="limit",
                    limit_price="170.00",
                    status="held",
                ),
                _mock_order_data(
                    id="leg-sl-1",
                    side="sell",
                    type="stop",
                    stop_price="140.00",
                    status="held",
                ),
            ],
        )
        order = parse_order(data)
        assert order.order_class == OrderClass.BRACKET
        assert order.legs is not None
        assert len(order.legs) == 2
        assert order.legs[0].id == "leg-tp-1"
        assert order.legs[0].order_type == OrderType.LIMIT
        assert order.legs[0].limit_price == Decimal("170.00")
        assert order.legs[1].id == "leg-sl-1"
        assert order.legs[1].order_type == OrderType.STOP

    def test_simple_order_has_no_legs(self) -> None:
        order = parse_order(_mock_order_data())
        assert order.order_class == OrderClass.SIMPLE
        assert order.legs is None

    def test_trailing_stop_fields(self) -> None:
        data = _mock_order_data(
            type="trailing_stop",
            trail_percent="1.5",
            trail_price="148.50",
            hwm="150.00",
        )
        order = parse_order(data)
        assert order.order_type == OrderType.TRAILING_STOP
        assert order.trail_percent == Decimal("1.5")
        assert order.trail_price == Decimal("148.50")
        assert order.hwm == Decimal("150.00")

    def test_trailing_stop_fields_absent(self) -> None:
        order = parse_order(_mock_order_data())
        assert order.trail_percent is None
        assert order.trail_price is None
        assert order.hwm is None

    def test_extended_hours_parsed(self) -> None:
        order = parse_order(_mock_order_data(extended_hours=True))
        assert order.extended_hours is True
        order2 = parse_order(_mock_order_data())
        assert order2.extended_hours is False

    def test_replaced_by_and_replaces_fields(self) -> None:
        data = _mock_order_data(
            status="replaced",
            replaced_by="new-order-id",
        )
        order = parse_order(data)
        assert order.status == OrderStatus.REPLACED
        assert order.replaced_by == "new-order-id"

        data2 = _mock_order_data(replaces="old-order-id")
        order2 = parse_order(data2)
        assert order2.replaces == "old-order-id"


# ── OrderRequest validation ─────────────────────────────────────────────


class TestOrderRequestBracketValidation:
    def test_bracket_requires_both_legs(self) -> None:
        with pytest.raises(ValueError, match="both take_profit and stop_loss"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfit(limit_price=Decimal("170")),
                # Missing stop_loss
            )

    def test_bracket_requires_stop_loss(self) -> None:
        with pytest.raises(ValueError, match="both take_profit and stop_loss"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.BRACKET,
                stop_loss=StopLoss(stop_price=Decimal("140")),
                # Missing take_profit
            )

    def test_oco_requires_both_legs(self) -> None:
        with pytest.raises(ValueError, match="both take_profit and stop_loss"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.OCO,
            )

    def test_oco_requires_take_profit(self) -> None:
        with pytest.raises(ValueError, match="both take_profit and stop_loss"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.OCO,
                stop_loss=StopLoss(stop_price=Decimal("140")),
            )

    def test_oco_requires_stop_loss(self) -> None:
        with pytest.raises(ValueError, match="both take_profit and stop_loss"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.OCO,
                take_profit=TakeProfit(limit_price=Decimal("170")),
            )

    def test_oco_derives_take_profit_from_limit_price(self) -> None:
        req = OrderRequest(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            limit_price=Decimal("170"),
            order_class=OrderClass.OCO,
            stop_loss=StopLoss(stop_price=Decimal("140")),
        )
        assert req.take_profit is not None
        assert req.take_profit.limit_price == Decimal("170")

    def test_oto_requires_at_least_one_leg(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                order_class=OrderClass.OTO,
            )

    def test_simple_rejects_legs(self) -> None:
        with pytest.raises(ValueError, match="require order_class"):
            OrderRequest(
                symbol="AAPL",
                qty=Decimal("10"),
                side=OrderSide.BUY,
                take_profit=TakeProfit(limit_price=Decimal("170")),
            )

    def test_take_profit_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            TakeProfit(limit_price=Decimal("-10"))

    def test_stop_loss_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            StopLoss(stop_price=Decimal("0"))


# ── AlpacaClient replace_order ──────────────────────────────────────────


class TestAlpacaClientReplaceOrder:
    async def test_sends_patch_returns_new_order(self) -> None:
        client = _make_client()
        new_order_data = _mock_order_data(
            id="new-order-456",
            type="limit",
            limit_price="155.00",
            status="new",
            replaces="order-123",
        )
        client._http.request = AsyncMock(return_value=_mock_response(json_data=new_order_data))
        result = await client.replace_order(
            "order-123",
            limit_price=Decimal("155.00"),
            client_order_id="ptr-test-new123",
        )
        assert result.id == "new-order-456"
        assert result.replaces == "order-123"
        assert result.limit_price == Decimal("155.00")
        # Verify PATCH was called
        call_args = client._http.request.call_args
        assert call_args[0][0] == "PATCH"
        assert "/v2/orders/order-123" in call_args[0][1]

    async def test_replace_sends_only_provided_fields(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=_mock_order_data(id="new-1"))
        )
        await client.replace_order("old-1", qty=Decimal("20"))
        call_args = client._http.request.call_args
        body = call_args[1]["json"]
        assert body == {"qty": "20"}

    async def test_replace_sends_a_new_trail_as_trail(self) -> None:
        """Alpaca's replace body names the trailing value ``trail``; it ignores
        ``trail_percent`` there."""
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=_mock_order_data(id="new-1"))
        )
        await client.replace_order("old-1", trail_percent=Decimal("2"))
        assert client._http.request.call_args[1]["json"] == {"trail": "2"}

    async def test_replace_api_error_propagated(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(status_code=422, json_data=None)
        )
        with pytest.raises(AlpacaAPIError):
            await client.replace_order("order-123", limit_price=Decimal("155"))


# ── AlpacaClient get_calendar ─────────────────────────────────────────


class TestAlpacaClientGetCalendar:
    async def test_returns_trading_days(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data=[
                    {
                        "date": "2026-03-10",
                        "open": "09:30",
                        "close": "16:00",
                        "session_open": "0400",
                        "session_close": "2000",
                    },
                    {"date": "2026-03-11", "open": "09:30", "close": "16:00"},
                ]
            )
        )
        result = await client.get_calendar(start="2026-03-10", end="2026-03-11")
        assert len(result) == 2
        assert result[0].date == "2026-03-10"
        assert result[0].open_time == "09:30"
        assert result[0].close_time == "16:00"
        assert result[0].session_open == "0400"
        assert result[0].session_close == "2000"
        # Fields absent from the payload parse as None, not an error.
        assert result[1].session_open is None
        assert result[1].session_close is None

    async def test_early_close_day(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data=[
                    {
                        "date": "2026-11-27",
                        "open": "09:30",
                        "close": "13:00",
                        "session_open": "0400",
                        "session_close": "1700",
                    },
                ]
            )
        )
        result = await client.get_calendar(start="2026-11-27", end="2026-11-27")
        assert result[0].close_time == "13:00"
        assert result[0].session_close == "1700"

    async def test_empty_calendar(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(return_value=_mock_response(json_data=[]))
        result = await client.get_calendar(start="2026-12-25", end="2026-12-25")
        assert result == []


# ── AlpacaClient get_asset ────────────────────────────────────────────


class TestAlpacaClientGetAsset:
    async def test_returns_asset_info(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "id": "asset-id-1",
                    "symbol": "AAPL",
                    "name": "Apple Inc.",
                    "class": "us_equity",
                    "exchange": "NASDAQ",
                    "status": "active",
                    "tradable": True,
                    "fractionable": True,
                }
            )
        )
        result = await client.get_asset("AAPL")
        assert result.symbol == "AAPL"
        assert result.name == "Apple Inc."
        assert result.asset_class == "us_equity"
        assert result.exchange == "NASDAQ"
        assert result.status == "active"
        assert result.tradable is True
        assert result.fractionable is True

    async def test_not_found_raises(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(status_code=404, json_data=None)
        )
        with pytest.raises(AlpacaAPIError) as exc_info:
            await client.get_asset("ZZZZZ")
        assert exc_info.value.status_code == 404

    async def test_non_tradable_asset(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "id": "asset-id-2",
                    "symbol": "DELISTED",
                    "name": "Delisted Corp",
                    "class": "us_equity",
                    "exchange": "NYSE",
                    "status": "inactive",
                    "tradable": False,
                    "fractionable": False,
                }
            )
        )
        result = await client.get_asset("DELISTED")
        assert result.tradable is False
        assert result.status == "inactive"

    async def test_overnight_tradable_from_attributes(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "symbol": "AAPL",
                    "class": "us_equity",
                    "tradable": True,
                    "attributes": ["fractional_eh_enabled", "has_options", "overnight_tradable"],
                }
            )
        )
        result = await client.get_asset("AAPL")
        assert result.overnight_tradable is True

    async def test_overnight_halted_is_not_overnight_tradable(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "symbol": "BRK.A",
                    "class": "us_equity",
                    "tradable": True,
                    "attributes": ["overnight_halted"],
                }
            )
        )
        result = await client.get_asset("BRK.A")
        assert result.overnight_tradable is False

    async def test_overnight_tradable_defaults_false_without_attributes(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={"symbol": "FOO", "class": "us_equity", "tradable": True}
            )
        )
        result = await client.get_asset("FOO")
        assert result.overnight_tradable is False

    @pytest.mark.parametrize(
        ("borrow_fields", "expected"),
        [
            ({"shortable": True, "borrow_status": "hard_to_borrow"}, False),
            ({"shortable": True, "borrow_status": "easy_to_borrow"}, True),
            ({"shortable": True}, True),
            ({"shortable": False, "borrow_status": "easy_to_borrow"}, False),
        ],
        ids=["hard_to_borrow", "easy_to_borrow", "no_borrow_status", "not_shortable_etb"],
    )
    async def test_shortable_reflects_borrow_status(
        self, borrow_fields: dict[str, Any], expected: bool
    ) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data={
                    "symbol": "FOO",
                    "class": "us_equity",
                    "tradable": True,
                    **borrow_fields,
                }
            )
        )
        result = await client.get_asset("FOO")
        assert result.shortable is expected


class TestAlpacaClientCryptoFeeActivitiesPagination:
    async def test_follows_page_token_across_full_pages(self) -> None:
        """A full page means more rows may exist — the next page is fetched
        with page_token so an order's fee rows can't be truncated mid-sum."""
        client = _make_client()
        page1 = [
            {"activity_type": "CFEE", "order_id": "o1", "net_amount": "-1.00", "id": f"row-{i}"}
            for i in range(100)
        ]
        page2 = [
            {"activity_type": "CFEE", "order_id": "o1", "net_amount": "-1.00", "id": "row-100"},
            {"activity_type": "CFEE", "order_id": "o2", "net_amount": "-3.00", "id": "row-101"},
        ]
        client._http.request = AsyncMock(
            side_effect=[_mock_response(json_data=page1), _mock_response(json_data=page2)]
        )

        fees = await client.get_crypto_fee_activities("2026-01-01")

        assert fees == {"o1": Decimal("101.00"), "o2": Decimal("3.00")}
        assert client._http.request.await_count == 2
        second_params = client._http.request.await_args_list[1].kwargs["params"]
        assert second_params["page_token"] == "row-99"

    async def test_page_cap_returns_no_fees(self) -> None:
        """A capped fetch may have cut any order's row set mid-sum — no
        partial sums are returned for correction."""
        client = _make_client()
        pages = [
            _mock_response(
                json_data=[
                    {
                        "activity_type": "CFEE",
                        "order_id": "o1",
                        "net_amount": "-1.00",
                        "id": f"row-{p}-{i}",
                    }
                    for i in range(100)
                ]
            )
            for p in range(10)
        ]
        client._http.request = AsyncMock(side_effect=pages)

        fees = await client.get_crypto_fee_activities("2026-01-01")

        assert fees == {}
        assert client._http.request.await_count == 10


def _div_row(**overrides: object) -> dict[str, Any]:
    """A DIV activity row as Alpaca returns it."""
    row: dict[str, Any] = {
        "id": "20260331000000000::00000000-0000-4000-8000-000000000001",
        "activity_type": "DIV",
        "activity_sub_type": "CDIV",
        "date": "2026-03-31",
        "created_at": "2026-03-31T12:00:00.000000Z",
        "net_amount": "5.25",
        "description": "Cash DIV @ 0.50, Pos QTY: 10.5, Rec Date: 2026-03-16",
        "symbol": "ACME",
        "per_share_amount": "0.50",
        "status": "executed",
        "currency": "USD",
    }
    row.update(overrides)
    return row


class TestAlpacaClientIncomeActivities:
    async def test_parses_a_div_row(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(return_value=_mock_response(json_data=[_div_row()]))

        [activity] = await client.get_income_activities("2026-03-01")

        assert activity.activity_id == "20260331000000000::00000000-0000-4000-8000-000000000001"
        assert activity.activity_type == "DIV"
        assert activity.symbol == "ACME"
        assert activity.account_qty == Decimal("10.5")
        assert activity.record_date == date(2026, 3, 16)
        assert activity.pay_date == date(2026, 3, 31)
        assert activity.net_amount == Decimal("5.25")
        assert activity.per_share_amount == Decimal("0.50")
        params = client._http.request.await_args_list[0].kwargs["params"]
        assert params["after"] == "2026-03-01"
        assert params["activity_types"].split(",")[0] == "DIV"

    async def test_skips_rows_not_yet_executed(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(
                json_data=[_div_row(id="pending", status="pending"), _div_row(id="done")]
            )
        )

        activities = await client.get_income_activities("2026-03-01")

        assert [a.activity_id for a in activities] == ["done"]

    async def test_description_without_qty_or_record_date_parses_none(self) -> None:
        client = _make_client()
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=[_div_row(description="Cash DIV @ 0.50")])
        )

        [activity] = await client.get_income_activities("2026-03-01")

        assert activity.account_qty is None and activity.record_date is None

    async def test_follows_page_token_from_the_raw_last_row(self) -> None:
        """The token is the last raw row's id, even when that row is filtered out."""
        client = _make_client()
        page1 = [_div_row(id=f"row-{i}") for i in range(99)]
        page1.append(_div_row(id="row-99", status="pending"))
        client._http.request = AsyncMock(
            side_effect=[
                _mock_response(json_data=page1),
                _mock_response(json_data=[_div_row(id="row-100")]),
            ]
        )

        activities = await client.get_income_activities("2026-03-01")

        assert len(activities) == 100
        second_params = client._http.request.await_args_list[1].kwargs["params"]
        assert second_params["page_token"] == "row-99"

    async def test_page_cap_returns_what_it_read(self) -> None:
        client = _make_client()
        pages = [
            _mock_response(json_data=[_div_row(id=f"row-{p}-{i}") for i in range(100)])
            for p in range(10)
        ]
        client._http.request = AsyncMock(side_effect=pages)

        with structlog.testing.capture_logs() as captured:
            activities = await client.get_income_activities("2026-03-01")

        assert len(activities) == 1000
        assert any(e["event"] == "income_activities_page_cap" for e in captured)


class TestAlpacaClientGetOrdersSince:
    @staticmethod
    def _order(order_id: str, submitted_at: datetime) -> dict[str, Any]:
        return _mock_order_data(id=order_id, submitted_at=submitted_at.isoformat())

    async def test_short_page_single_request(self) -> None:
        client = _make_client()
        now = datetime.now(UTC)
        client._http.request = AsyncMock(
            return_value=_mock_response(json_data=[self._order("o1", now)])
        )

        orders = await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)

        assert [o.id for o in orders] == ["o1"]
        assert client._http.request.await_count == 1
        params = client._http.request.await_args_list[0].kwargs["params"]
        assert params == {
            "status": "all",
            "limit": 3,
            "after": "2026-01-01T00:00:00+00:00",
            "direction": "desc",
        }

    async def test_full_page_walks_until_with_overlap(self) -> None:
        """A full page → next page fetched with until = oldest + 1µs; the
        refetched boundary row is deduped by id."""
        client = _make_client()
        base = datetime(2026, 7, 1, tzinfo=UTC)
        t = [base + timedelta(minutes=i) for i in range(4)]
        page1 = [self._order("o1", t[3]), self._order("o2", t[2]), self._order("o3", t[1])]
        page2 = [self._order("o3", t[1]), self._order("o4", t[0])]
        client._http.request = AsyncMock(
            side_effect=[_mock_response(json_data=page1), _mock_response(json_data=page2)]
        )

        orders = await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)

        assert sorted(o.id for o in orders) == ["o1", "o2", "o3", "o4"]
        assert client._http.request.await_count == 2
        second_params = client._http.request.await_args_list[1].kwargs["params"]
        assert second_params["until"] == (t[1] + timedelta(microseconds=1)).isoformat()

    async def test_page_cap_returns_partial(self) -> None:
        """Unlike fee sums, a capped order fetch keeps the partial set."""
        client = _make_client()
        base = datetime(2026, 7, 1, tzinfo=UTC)
        pages = [
            _mock_response(
                json_data=[
                    self._order(f"o-{p}-{i}", base - timedelta(minutes=3 * p + i)) for i in range(3)
                ]
            )
            for p in range(_ORDERS_MAX_PAGES)
        ]
        client._http.request = AsyncMock(side_effect=pages)

        orders = await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)

        assert len(orders) == 3 * _ORDERS_MAX_PAGES
        assert client._http.request.await_count == _ORDERS_MAX_PAGES

    async def test_an_order_that_wont_parse_is_logged_and_left_out(self) -> None:
        """One account order the model can't parse (one placed outside Printer with a
        time in force Alpaca adds later, say) can't fail the fetch; it still counts
        toward a full page."""
        client = _make_client()
        base = datetime(2026, 7, 1, tzinfo=UTC)
        unknown = {
            **self._order("ext-1", base - timedelta(minutes=1)),
            "time_in_force": "gtd",
            "client_order_id": "app-order-1",
        }
        page1 = [self._order("o1", base), unknown, self._order("o2", base - timedelta(minutes=2))]
        page2 = [self._order("o3", base - timedelta(minutes=3))]
        client._http.request = AsyncMock(
            side_effect=[_mock_response(json_data=page1), _mock_response(json_data=page2)]
        )

        with structlog.testing.capture_logs() as captured:
            orders = await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)
            client._http.request.side_effect = [_mock_response(json_data=page1[:2])]
            await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)

        assert sorted(o.id for o in orders) == ["o1", "o2", "o3"]
        # Reported once, though every pass refetches it.
        [skipped] = [e for e in captured if e["event"] == "order_unparseable"]
        # The client id tells the operator's order from one of Printer's ("ptr-…").
        assert (skipped["order_id"], skipped["client_order_id"], skipped["log_level"]) == (
            "ext-1",
            "app-order-1",
            "error",
        )

    async def test_all_duplicate_page_stalls(self) -> None:
        """A full page that adds no new ids stops the walk instead of looping."""
        client = _make_client()
        base = datetime(2026, 7, 1, tzinfo=UTC)
        page = [self._order(f"o{i}", base - timedelta(minutes=i)) for i in range(3)]
        client._http.request = AsyncMock(
            side_effect=[_mock_response(json_data=page), _mock_response(json_data=page)]
        )

        orders = await client.get_orders_since("2026-01-01T00:00:00+00:00", page_size=3)

        assert sorted(o.id for o in orders) == ["o0", "o1", "o2"]
        assert client._http.request.await_count == 2
