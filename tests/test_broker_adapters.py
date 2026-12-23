"""Direct behavior tests for the Alpaca / Kalshi broker adapters.

``test_broker_protocol_conformance.py`` verifies that both adapters satisfy
their runtime_checkable protocols.  This module exercises the *behavior* of
the methods the migration added (``close_position``, ``get_account_summary``,
``enrich_positions``) so that drift in the adapter-↔-HTTP-client translation
shows up as a test failure, not a production surprise.

Every test mocks the underlying HTTP client via ``_client`` so nothing
touches the network.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import ClassVar
from unittest.mock import AsyncMock

import httpx
import pytest

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.client import AlpacaAPIError
from printer.brokers.alpaca.fees import estimate_alpaca_order_fee
from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.client import KalshiAPIError
from printer.support.types import MarketType
from printer.support.utils import ZERO
from printer.trading.models import (
    AccountSummary,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    TimeInForce,
)
from printer.trading.prediction import (
    Balance,
    ContractAction,
    ContractOrder,
    ContractOrderRequest,
    ContractOrderStatus,
    ContractSide,
    ContractTimeInForce,
    Event,
    Market,
    MarketStatus,
)
from tests.helpers import kalshi_test_pem, make_kalshi_settings, make_settings


@pytest.fixture
def alpaca() -> AlpacaBroker:
    broker = AlpacaBroker(make_settings())
    broker._client = AsyncMock()  # type: ignore[assignment]
    return broker


@pytest.fixture
def kalshi() -> KalshiBroker:
    broker = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
    broker._client = AsyncMock()  # type: ignore[assignment]
    return broker


# ── AlpacaBroker ──────────────────────────────────────────────────────────


class TestAlpacaCloseLong:
    async def test_stock_long_submits_sell_day_market(self, alpaca: AlpacaBroker) -> None:
        await alpaca.close_position(
            "AAPL", Decimal("10"), is_long=True, client_order_id="ptr-test-c"
        )
        alpaca._client.submit_order.assert_awaited_once()  # type: ignore[attr-defined]
        request = alpaca._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert request.symbol == "AAPL"
        assert request.qty == Decimal("10")
        assert request.side is OrderSide.SELL
        assert request.order_type is OrderType.MARKET
        assert request.time_in_force is TimeInForce.DAY

    async def test_stock_short_submits_buy_to_cover(self, alpaca: AlpacaBroker) -> None:
        await alpaca.close_position(
            "AAPL", Decimal("10"), is_long=False, client_order_id="ptr-test-c"
        )
        request = alpaca._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert request.side is OrderSide.BUY
        assert request.time_in_force is TimeInForce.DAY

    async def test_crypto_long_submits_sell_gtc_market(self, alpaca: AlpacaBroker) -> None:
        await alpaca.close_position(
            "BTC/USD", Decimal("1.5"), is_long=True, client_order_id="ptr-test-c"
        )
        request = alpaca._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert request.symbol == "BTC/USD"
        assert request.qty == Decimal("1.5")
        assert request.side is OrderSide.SELL
        assert request.time_in_force is TimeInForce.GTC

    async def test_negative_qty_is_absolutized(self, alpaca: AlpacaBroker) -> None:
        await alpaca.close_position(
            "AAPL", Decimal("-5"), is_long=True, client_order_id="ptr-test-c"
        )
        request = alpaca._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert request.qty == Decimal("5")

    async def test_unknown_symbol_raises(self, alpaca: AlpacaBroker) -> None:
        """Non-Alpaca symbols (e.g. prediction-style ``TICKER:yes``) fail fast."""
        with pytest.raises(ValueError, match="unknown symbol"):
            await alpaca.close_position(
                "TICKER:yes", Decimal("1"), is_long=True, client_order_id="ptr-test-c"
            )
        alpaca._client.submit_order.assert_not_called()  # type: ignore[attr-defined]

    async def test_client_order_id_threads_to_request(self, alpaca: AlpacaBroker) -> None:
        """Operator liquidate tags the close so reconciliation can attribute it."""
        await alpaca.close_position(
            "AAPL", Decimal("10"), is_long=True, client_order_id="ptr-abc12345-x"
        )
        request = alpaca._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert request.client_order_id == "ptr-abc12345-x"


class TestAlpacaSubmitOrderCryptoQuote:
    """Only USD-quoted crypto pairs may be traded — downstream accounting is USD."""

    @staticmethod
    def _request(symbol: str) -> OrderRequest:
        return OrderRequest(symbol=symbol, qty=Decimal("1"), side=OrderSide.BUY)

    @pytest.mark.parametrize("symbol", ["ETH/USDT", "AAVE/USDC", "ETH/BTC"])
    async def test_non_usd_quoted_crypto_rejected(self, alpaca: AlpacaBroker, symbol: str) -> None:
        with pytest.raises(ValueError, match="non-USD-quoted"):
            await alpaca.submit_order(self._request(symbol))
        alpaca._client.submit_order.assert_not_called()  # type: ignore[attr-defined]

    async def test_usd_quoted_crypto_passes_through(self, alpaca: AlpacaBroker) -> None:
        request = self._request("BTC/USD")
        await alpaca.submit_order(request)
        alpaca._client.submit_order.assert_awaited_once_with(request)  # type: ignore[attr-defined]

    async def test_stock_order_passes_through(self, alpaca: AlpacaBroker) -> None:
        request = self._request("AAPL")
        await alpaca.submit_order(request)
        alpaca._client.submit_order.assert_awaited_once_with(request)  # type: ignore[attr-defined]


class TestAlpacaMarketOrderTif:
    def test_stock_symbol_returns_day(self) -> None:
        assert AlpacaBroker.market_order_tif("AAPL") is TimeInForce.DAY

    def test_crypto_symbol_returns_gtc(self) -> None:
        assert AlpacaBroker.market_order_tif("BTC/USD") is TimeInForce.GTC


class TestRefusedCredentials:
    """Which account-call errors mean the broker refused the keys themselves."""

    @pytest.mark.parametrize(
        ("error", "refused"),
        [
            (AlpacaAPIError(401, '{"code":40110000,"message":"request is not authorized"}'), True),
            (AlpacaAPIError(403, '{"message":"forbidden."}'), True),
            (AlpacaAPIError(503, "unavailable"), False),
            (httpx.ConnectError("no route"), False),
        ],
        ids=["401", "403", "503", "transport"],
    )
    def test_alpaca(self, alpaca: AlpacaBroker, error: Exception, refused: bool) -> None:
        assert alpaca.refuses_credentials(error) is refused

    @pytest.mark.parametrize(
        ("error", "refused"),
        [
            (KalshiAPIError(401, '{"error":{"code":"authentication_error"}}'), True),
            (KalshiAPIError(401, '{"error":{"code":"header_timestamp_expired"}}'), False),
            (KalshiAPIError(403, "<html>Request blocked.</html>"), False),
            (KalshiAPIError(403, '{"error":{"code":"forbidden"}}'), True),
            (KalshiAPIError(503, "unavailable"), False),
        ],
        ids=["401", "clock-skew", "cdn-block", "403", "503"],
    )
    def test_kalshi(self, kalshi: KalshiBroker, error: Exception, refused: bool) -> None:
        assert kalshi.refuses_credentials(error) is refused


class TestTransportErrorHandling:
    def test_alpaca_transport_disconnect_is_caught(self, alpaca: AlpacaBroker) -> None:
        # "Server disconnected without sending a response" — must be catchable so it
        # surfaces as a clean broker error instead of crashing the cycle.
        err = httpx.RemoteProtocolError("Server disconnected without sending a response")
        assert isinstance(err, alpaca.error_types)

    def test_kalshi_transport_disconnect_is_caught(self, kalshi: KalshiBroker) -> None:
        err = httpx.RemoteProtocolError("Server disconnected without sending a response")
        assert isinstance(err, kalshi.error_types)

    @pytest.mark.parametrize(
        ("error", "text"),
        [
            (
                httpx.RemoteProtocolError("Server disconnected without sending a response"),
                "Server disconnected without sending a response (no response received)",
            ),
            # An httpx timeout's message is empty: the type names the cause.
            (httpx.ReadTimeout(""), "ReadTimeout (no response received)"),
        ],
        ids=["disconnect", "timeout"],
    )
    def test_transport_error_message_says_no_response(
        self, alpaca: AlpacaBroker, kalshi: KalshiBroker, error: Exception, text: str
    ) -> None:
        for broker in (alpaca, kalshi):
            assert broker.format_error(error) == text

    def test_api_error_message_is_verbatim(self, alpaca: AlpacaBroker) -> None:
        # Definitive API rejection (got a response): no transport note.
        err = AlpacaAPIError(403, "account not eligible to trade long option contracts")
        msg = alpaca.format_error(err)
        assert "no response" not in msg
        assert "403" in msg

    def test_bracket_entry_422_gets_account_level_hint(self, alpaca: AlpacaBroker) -> None:
        # The bracket entry/exit check runs against the account's net position, which
        # a flat session can't see — the hint gives the agent the interpretive key.
        err = AlpacaAPIError(
            422, '{"code":42210000,"message":"bracket orders must be entry orders"}'
        )
        msg = alpaca.format_error(err)
        assert "bracket orders must be entry orders" in msg
        assert "standalone stop" in msg

    def test_oco_exit_422_gets_account_level_hint(self, alpaca: AlpacaBroker) -> None:
        # An offsetting account position rejects the bracket entry AND the OCO exit —
        # the same hint has to cover both halves or the exit leg lands unexplained.
        err = AlpacaAPIError(422, '{"code":42210000,"message":"oco orders must be exit orders"}')
        msg = alpaca.format_error(err)
        assert "oco orders must be exit orders" in msg
        assert "standalone stop" in msg

    def test_other_422_has_no_account_level_hint(self, alpaca: AlpacaBroker) -> None:
        # Near-miss on purpose: this shares "orders must be" with the classification
        # rejections, so a loosened match would attach the hint to the wrong error.
        err = AlpacaAPIError(
            422, '{"code":42210000,"message":"fractional orders must be DAY orders"}'
        )
        assert "standalone stop" not in alpaca.format_error(err)


class TestAlpacaAccountSummary:
    async def test_returns_equity_buying_power_and_cash(self, alpaca: AlpacaBroker) -> None:
        alpaca._client.get_account.return_value = AccountSummary(  # type: ignore[attr-defined]
            equity=Decimal("100000"),
            cash=Decimal("50000"),
            buying_power=Decimal("200000"),
            portfolio_value=Decimal("100000"),
        )
        equity, buying_power, cash = await alpaca.get_account_summary()
        assert equity == Decimal("100000")
        assert buying_power == Decimal("200000")
        assert cash == Decimal("50000")


class TestAlpacaFeeParity:
    """The fill path (broker.estimate_fee) and the reconciliation path
    (estimate_alpaca_order_fee) must charge identical fees for any filled order.

    The contracts deliberately diverge on unfilled/unpriced orders — the fill
    path returns ZERO, reconciliation returns None ("don't touch the booked
    fee") — so parity is asserted only where both book a fee.
    """

    _CASES: ClassVar = [
        ("AAPL", MarketType.STOCKS),
        ("BTC/USD", MarketType.CRYPTO),
        ("AAPL991231C00200000", MarketType.OPTIONS),
    ]

    @staticmethod
    def _order(symbol: str, side: OrderSide, filled_qty: str, price: str | None) -> Order:
        return Order(
            id="o-parity",
            symbol=symbol,
            qty=Decimal(filled_qty) if Decimal(filled_qty) > 0 else Decimal("1"),
            filled_qty=Decimal(filled_qty),
            side=side,
            order_type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            status=OrderStatus.FILLED,
            filled_avg_price=Decimal(price) if price else None,
        )

    def test_filled_orders_charge_identical_fees(self, alpaca: AlpacaBroker) -> None:
        for symbol, market in self._CASES:
            for side in (OrderSide.BUY, OrderSide.SELL):
                for qty, price in (("3", "150.25"), ("0.5", "60000"), ("200", "12.01")):
                    fill_path = alpaca.estimate_fee(
                        filled_qty=Decimal(qty),
                        filled_avg_price=Decimal(price),
                        side=side,
                        market=market,
                    )
                    recon_path = estimate_alpaca_order_fee(self._order(symbol, side, qty, price))
                    assert recon_path == fill_path, (
                        f"fee drift: {symbol} {side.value} qty={qty} price={price} "
                        f"fill={fill_path} recon={recon_path}"
                    )

    def test_zero_fill_divergence_is_the_contract(self, alpaca: AlpacaBroker) -> None:
        """ZERO vs None on no-fill is deliberate: reconciliation must not
        overwrite a previously booked fee with a zero for an unfilled order."""
        for symbol, market in self._CASES:
            fill_path = alpaca.estimate_fee(
                filled_qty=ZERO,
                filled_avg_price=Decimal("100"),
                side=OrderSide.SELL,
                market=market,
            )
            recon_path = estimate_alpaca_order_fee(self._order(symbol, OrderSide.SELL, "0", "100"))
            assert fill_path == ZERO
            assert recon_path is None


class TestAlpacaEstimateFeeInBase:
    """Crypto buys pay the fee in base asset; everything else returns ZERO."""

    def test_crypto_buy_returns_base_fee(self, alpaca: AlpacaBroker) -> None:
        fee = alpaca.estimate_fee_in_base(
            symbol="BTC/USD",
            filled_qty=Decimal("2"),
            filled_avg_price=Decimal("60000"),
            side=OrderSide.BUY,
        )
        # qty * rate = 2 * 0.0025 = 0.005
        assert fee == Decimal("0.005")

    @pytest.mark.parametrize(
        ("symbol", "filled", "held"),
        [
            ("BTC/USD", "0.000525683", "0.000524368"),
            ("ETH/USD", "0.015822985", "0.015783427"),
            ("LINK/USD", "1.478535362", "1.474839023"),
        ],
    )
    def test_crypto_buy_nets_to_what_alpaca_holds(
        self, alpaca: AlpacaBroker, symbol: str, filled: str, held: str
    ) -> None:
        """Alpaca's answers to market buys: the position gains the net cut (not
        rounded) to the 9 decimal places it holds."""
        fee = alpaca.estimate_fee_in_base(
            symbol=symbol,
            filled_qty=Decimal(filled),
            filled_avg_price=Decimal("1"),
            side=OrderSide.BUY,
        )
        assert Decimal(filled) - fee == Decimal(held)

    def test_crypto_sell_returns_zero(self, alpaca: AlpacaBroker) -> None:
        """Sell fees are charged in USD (see ``estimate_fee``), not base asset."""
        fee = alpaca.estimate_fee_in_base(
            symbol="BTC/USD",
            filled_qty=Decimal("2"),
            filled_avg_price=Decimal("60000"),
            side=OrderSide.SELL,
        )
        assert fee == Decimal("0")

    def test_stock_symbol_returns_zero(self, alpaca: AlpacaBroker) -> None:
        """No base-asset fee component for equities."""
        fee = alpaca.estimate_fee_in_base(
            symbol="AAPL",
            filled_qty=Decimal("100"),
            filled_avg_price=Decimal("150"),
            side=OrderSide.BUY,
        )
        assert fee == Decimal("0")

    def test_zero_qty_returns_zero(self, alpaca: AlpacaBroker) -> None:
        fee = alpaca.estimate_fee_in_base(
            symbol="BTC/USD",
            filled_qty=Decimal("0"),
            filled_avg_price=Decimal("60000"),
            side=OrderSide.BUY,
        )
        assert fee == Decimal("0")


# ── KalshiBroker ──────────────────────────────────────────────────────────


def _make_event(event_ticker: str, series_ticker: str = "", category: str = "") -> Event:
    return Event(
        event_ticker=event_ticker, series_ticker=series_ticker, category=category, title="t"
    )


class TestKalshiResolveCategory:
    async def test_resolves_from_the_cached_event(self, kalshi: KalshiBroker) -> None:
        """Kalshi puts category on the event, not the market; one event fetch
        serves category and series lookups alike for the cache TTL."""
        kalshi._client.get_event.return_value = _make_event(  # type: ignore[attr-defined]
            "KXSAMPLEVISITS-27MAR12", series_ticker="KXSAMPLEVISITS", category="Economics"
        )
        kalshi._client.get_market.return_value = Market(  # type: ignore[attr-defined]
            ticker="KXSAMPLEVISITS-27MAR12-T2104733", event_ticker="KXSAMPLEVISITS-27MAR12"
        )

        assert await kalshi.resolve_category("KXSAMPLEVISITS-27MAR12") == "Economics"
        assert await kalshi.resolve_category("KXSAMPLEVISITS-27MAR12") == "Economics"
        assert await kalshi.resolve_series_ticker("KXSAMPLEVISITS-27MAR12-T2104733") == (
            "KXSAMPLEVISITS"
        )
        kalshi._client.get_event.assert_awaited_once_with(  # type: ignore[attr-defined]
            "KXSAMPLEVISITS-27MAR12"
        )


class TestKalshiClosePosition:
    @pytest.fixture(autouse=True)
    def _filled(self, kalshi: KalshiBroker) -> None:
        kalshi._client.submit_order.return_value = ContractOrder(  # type: ignore[attr-defined]
            order_id="close-1", status=ContractOrderStatus.EXECUTED, filled_count=1
        )

    async def test_submits_aggressive_sell_ioc_on_yes_side(self, kalshi: KalshiBroker) -> None:
        await kalshi.close_position(
            "DEMO-TICKER:yes", Decimal("10"), is_long=True, client_order_id="ptr-test-c"
        )
        kalshi._client.submit_order.assert_awaited_once()  # type: ignore[attr-defined]
        req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert isinstance(req, ContractOrderRequest)
        assert req.ticker == "DEMO-TICKER"
        assert req.action is ContractAction.SELL
        assert req.side is ContractSide.YES
        assert req.count == 10
        assert req.tif is ContractTimeInForce.IOC
        # Aggressive YES close price = $0.01 (floor of the book)
        assert req.yes_price == Decimal("0.01")

    async def test_closes_a_fractional_holding_in_full(self, kalshi: KalshiBroker) -> None:
        await kalshi.close_position(
            "DEMO-TICKER:no", Decimal("4.15"), is_long=True, client_order_id="ptr-test-c"
        )
        req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.count == Decimal("4.15")

    async def test_no_side_uses_upper_bound_price(self, kalshi: KalshiBroker) -> None:
        await kalshi.close_position(
            "DEMO-TICKER:no", Decimal("5"), is_long=True, client_order_id="ptr-test-c"
        )
        req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.side is ContractSide.NO
        # Aggressive NO close price = $0.99 (ceiling)
        assert req.yes_price == Decimal("0.99")

    async def test_is_long_ignored_for_predictions(self, kalshi: KalshiBroker) -> None:
        """Protocol says prediction brokers ignore ``is_long`` — verify the order is identical."""
        await kalshi.close_position(
            "T:yes", Decimal("3"), is_long=True, client_order_id="ptr-test-c"
        )
        long_req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        kalshi._client.submit_order.reset_mock()  # type: ignore[attr-defined]
        await kalshi.close_position(
            "T:yes", Decimal("3"), is_long=False, client_order_id="ptr-test-c"
        )
        short_req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        # Same action, side, qty, and price.
        assert long_req.action == short_req.action
        assert long_req.side == short_req.side
        assert long_req.count == short_req.count
        assert long_req.yes_price == short_req.yes_price
        assert long_req.tif == short_req.tif

    async def test_malformed_symbol_raises_valueerror(self, kalshi: KalshiBroker) -> None:
        with pytest.raises(ValueError, match="Malformed Kalshi symbol"):
            await kalshi.close_position(
                "NOT-A-VBOOK-SYMBOL", Decimal("1"), is_long=True, client_order_id="ptr-test-c"
            )
        kalshi._client.submit_order.assert_not_called()  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("status", "filled"),
        [(ContractOrderStatus.CANCELED, 3), (ContractOrderStatus.RESTING, 0)],
        ids=["partial", "awaiting-pricing"],
    )
    async def test_close_that_filled_some_returns(
        self, kalshi: KalshiBroker, status: ContractOrderStatus, filled: int
    ) -> None:
        kalshi._client.submit_order.return_value = ContractOrder(  # type: ignore[attr-defined]
            order_id="close-1", status=status, filled_count=filled
        )
        await kalshi.close_position(
            "T:yes", Decimal("5"), is_long=True, client_order_id="ptr-test-c"
        )

    async def test_zero_qty_raises(self, kalshi: KalshiBroker) -> None:
        with pytest.raises(ValueError, match="qty must be positive"):
            await kalshi.close_position(
                "T:yes", Decimal("0"), is_long=True, client_order_id="ptr-test-c"
            )
        kalshi._client.submit_order.assert_not_called()  # type: ignore[attr-defined]

    async def test_api_errors_propagate(self, kalshi: KalshiBroker) -> None:
        body = '{"error": {"code": "insufficient_balance"}}'
        kalshi._client.submit_order.side_effect = KalshiAPIError(400, body)  # type: ignore[attr-defined]
        with pytest.raises(KalshiAPIError):
            await kalshi.close_position(
                "T:yes", Decimal("5"), is_long=True, client_order_id="ptr-test-c"
            )

    async def test_close_that_fills_nothing_raises(self, kalshi: KalshiBroker) -> None:
        """Liquidation must count an IOC close that filled nothing as a failed close."""
        kalshi._client.submit_order.return_value = ContractOrder(  # type: ignore[attr-defined]
            order_id="close-1", status=ContractOrderStatus.CANCELED, filled_count=0
        )
        with pytest.raises(RuntimeError, match="filled nothing"):
            await kalshi.close_position(
                "T:yes", Decimal("3"), is_long=True, client_order_id="ptr-test-c"
            )

    async def test_client_order_id_tags_the_close(self, kalshi: KalshiBroker) -> None:
        """Operator liquidate's session-prefixed coid reaches the order."""
        await kalshi.close_position(
            "DEMO-TICKER:yes", Decimal("4"), is_long=True, client_order_id="ptr-abc12345-y"
        )
        req = kalshi._client.submit_order.call_args.args[0]  # type: ignore[attr-defined]
        assert req.client_order_id == "ptr-abc12345-y"


class TestKalshiAccountSummary:
    async def test_returns_equity_and_balance_twice(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_balance.return_value = Balance(  # type: ignore[attr-defined]
            balance=Decimal("250"),
            portfolio_value=Decimal("750"),
        )
        equity, buying_power, cash = await kalshi.get_account_summary()
        # total_value = balance + portfolio_value = 1000; no margin ⇒ bp == cash.
        assert equity == Decimal("1000")
        assert buying_power == Decimal("250")
        assert cash == Decimal("250")


class TestKalshiEnrichPositions:
    async def test_delegates_to_contract_enrichment(self, kalshi: KalshiBroker) -> None:
        position = Position(
            symbol="DEMO:yes",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.40"),
            cost_basis=Decimal("4.00"),
            realized_pnl=Decimal("0"),
        )
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [
                Market(
                    ticker="DEMO",
                    event_ticker="DEMO-EVENT",
                    title="Demo market",
                    status=MarketStatus.ACTIVE,
                    yes_bid=Decimal("0.55"),
                    yes_ask=Decimal("0.60"),
                    no_bid=Decimal("0.40"),
                    no_ask=Decimal("0.45"),
                    last_price=Decimal("0.57"),
                    volume=100,
                    open_interest=50,
                )
            ],
            None,
        )
        enriched = await kalshi.enrich_positions([position])
        assert len(enriched) == 1
        # Enricher uses yes_bid for YES-side positions (best available exit price).
        assert enriched[0].current_price == Decimal("0.55")
        # One batched request, not a per-ticker get_market call.
        kalshi._client.get_markets.assert_awaited_once_with(tickers="DEMO", limit=1)  # type: ignore[attr-defined]
        kalshi._client.get_market.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_empty_positions_short_circuits(self, kalshi: KalshiBroker) -> None:
        enriched = await kalshi.enrich_positions([])
        assert enriched == []
        kalshi._client.get_market.assert_not_called()  # type: ignore[attr-defined]


class TestEnrichPositionsByBrokerMixedMarkets:
    """``enrich_positions_by_broker`` must pass through positions whose
    symbols don't belong to the requested market — otherwise a crypto
    position would get shipped to Alpaca's stock snapshot API (or a
    Kalshi vbook symbol would leak across venues)."""

    async def test_stocks_market_skips_crypto_and_prediction_symbols(self) -> None:
        from unittest.mock import AsyncMock

        from printer.support.types import MarketType
        from printer.trading.enrichment import enrich_positions_by_broker
        from printer.trading.models import MarketSnapshot

        aapl = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        btc = Position(
            symbol="BTC/USD",
            qty=Decimal("1"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("50000"),
            cost_basis=Decimal("50000"),
            realized_pnl=Decimal("0"),
        )
        kalshi_pos = Position(
            symbol="DEMO:yes",
            qty=Decimal("5"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.50"),
            cost_basis=Decimal("2.50"),
            realized_pnl=Decimal("0"),
        )

        market_data = AsyncMock()
        market_data.get_snapshots = AsyncMock(
            return_value=[
                MarketSnapshot(symbol="AAPL", latest_trade_price=Decimal("155")),
            ]
        )

        enriched = await enrich_positions_by_broker(
            MarketType.STOCKS,
            [aapl, btc, kalshi_pos],
            market_data=market_data,
        )

        market_data.get_snapshots.assert_awaited_once_with(["AAPL"])
        enriched_by_sym = {p.symbol: p for p in enriched}
        assert enriched_by_sym["AAPL"].current_price == Decimal("155")
        # Crypto and prediction positions untouched — no price enrichment.
        assert enriched_by_sym["BTC/USD"].current_price is None
        assert enriched_by_sym["DEMO:yes"].current_price is None

    async def test_prediction_market_only_enriches_prediction_symbols(
        self, kalshi: KalshiBroker
    ) -> None:
        from printer.support.types import MarketType
        from printer.trading.enrichment import enrich_positions_by_broker

        aapl = Position(
            symbol="AAPL",
            qty=Decimal("10"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("150"),
            cost_basis=Decimal("1500"),
            realized_pnl=Decimal("0"),
        )
        kalshi_pos = Position(
            symbol="DEMO:yes",
            qty=Decimal("5"),
            side=OrderSide.BUY,
            avg_entry_price=Decimal("0.40"),
            cost_basis=Decimal("2.00"),
            realized_pnl=Decimal("0"),
        )
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [
                Market(
                    ticker="DEMO",
                    event_ticker="DEMO-EVENT",
                    title="Demo",
                    status=MarketStatus.ACTIVE,
                    yes_bid=Decimal("0.55"),
                    yes_ask=Decimal("0.60"),
                    no_bid=Decimal("0.40"),
                    no_ask=Decimal("0.45"),
                    last_price=Decimal("0.57"),
                    volume=100,
                    open_interest=50,
                )
            ],
            None,
        )

        enriched = await enrich_positions_by_broker(
            MarketType.PREDICTION,
            [aapl, kalshi_pos],
            prediction_broker=kalshi,
        )

        # Kalshi's enricher ignores non-prediction symbols (AAPL passes through).
        enriched_by_sym = {p.symbol: p for p in enriched}
        assert enriched_by_sym["DEMO:yes"].current_price == Decimal("0.55")
        assert enriched_by_sym["AAPL"].current_price is None


class TestKalshiEstimateFeeInBase:
    """Prediction contracts have no base-asset fee — always ZERO."""

    @pytest.mark.parametrize("side", [OrderSide.BUY, OrderSide.SELL])
    def test_always_zero(self, kalshi: KalshiBroker, side: OrderSide) -> None:
        fee = kalshi.estimate_fee_in_base(
            symbol="DEMO:yes",
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("0.50"),
            side=side,
        )
        assert fee == Decimal("0")


class TestKalshiResolveEventTicker:
    """Cache-backed event_ticker resolution used by the event-exposure risk check."""

    def _make_market(self, ticker: str, event_ticker: str) -> Market:
        return Market(
            ticker=ticker,
            event_ticker=event_ticker,
            title="t",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.5"),
            yes_ask=Decimal("0.5"),
            no_bid=Decimal("0.5"),
            no_ask=Decimal("0.5"),
            last_price=Decimal("0.5"),
            volume=0,
            open_interest=0,
        )

    async def test_returns_event_ticker(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KX-A", "KX"
        )
        result = await kalshi.resolve_event_ticker("KX-A")
        assert result == "KX"

    async def test_caches_subsequent_calls(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KX-A", "KX"
        )
        await kalshi.resolve_event_ticker("KX-A")
        await kalshi.resolve_event_ticker("KX-A")
        await kalshi.resolve_event_ticker("KX-A")
        assert kalshi._client.get_market.await_count == 1  # type: ignore[attr-defined]

    async def test_concurrent_same_ticker_dedupes(self, kalshi: KalshiBroker) -> None:
        """Per-ticker lock means concurrent resolves of the same ticker fetch once."""
        import asyncio

        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KX-A", "KX"
        )
        results = await asyncio.gather(
            kalshi.resolve_event_ticker("KX-A"),
            kalshi.resolve_event_ticker("KX-A"),
            kalshi.resolve_event_ticker("KX-A"),
        )
        assert list(results) == ["KX", "KX", "KX"]
        assert kalshi._client.get_market.await_count == 1  # type: ignore[attr-defined]

    async def test_resolve_many_batch_fetches_in_one_call(self, kalshi: KalshiBroker) -> None:
        """resolve_event_tickers issues a single get_markets HTTP call, not N."""
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [self._make_market("KX-A", "KX"), self._make_market("OTHER-A", "OTHER")],
            None,
        )
        result = await kalshi.resolve_event_tickers(["KX-A", "OTHER-A", "KX-A"])
        assert result == {"KX-A": "KX", "OTHER-A": "OTHER"}
        # Single batch call (KX-A appears twice but is deduped before the request).
        assert kalshi._client.get_markets.await_count == 1  # type: ignore[attr-defined]
        kalshi._client.get_market.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_resolve_many_fail_closed_on_broker_error(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_markets.side_effect = RuntimeError("broker down")  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="broker down"):
            await kalshi.resolve_event_tickers(["KX-A", "OTHER-A"])

    async def test_resolve_many_fail_closed_on_missing_ticker(self, kalshi: KalshiBroker) -> None:
        """If Kalshi doesn't return a requested ticker, fail closed."""
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [self._make_market("KX-A", "KX")],
            None,
        )
        with pytest.raises(RuntimeError, match="did not return market metadata"):
            await kalshi.resolve_event_tickers(["KX-A", "BAD"])

    async def test_resolve_many_uses_cache(self, kalshi: KalshiBroker) -> None:
        """Already-cached tickers don't trigger a network call."""
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KX-A", "KX"
        )
        await kalshi.resolve_event_ticker("KX-A")  # warms cache via get_market
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [self._make_market("OTHER-A", "OTHER")],
            None,
        )
        result = await kalshi.resolve_event_tickers(["KX-A", "OTHER-A"])
        assert result == {"KX-A": "KX", "OTHER-A": "OTHER"}
        # Only OTHER-A required a network call; KX-A came from cache.
        assert kalshi._client.get_markets.await_count == 1  # type: ignore[attr-defined]

    async def test_resolve_many_empty(self, kalshi: KalshiBroker) -> None:
        result = await kalshi.resolve_event_tickers([])
        assert result == {}
        kalshi._client.get_market.assert_not_awaited()  # type: ignore[attr-defined]
        kalshi._client.get_markets.assert_not_awaited()  # type: ignore[attr-defined]


class TestKalshiGetMarketsByTickers:
    """Batched ticker -> Market fetch used by enrichment and settlement reconcile."""

    def _make_market(self, ticker: str) -> Market:
        return Market(
            ticker=ticker,
            event_ticker="EVT",
            title="t",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.5"),
            yes_ask=Decimal("0.5"),
            no_bid=Decimal("0.5"),
            no_ask=Decimal("0.5"),
            last_price=Decimal("0.5"),
            volume=0,
            open_interest=0,
        )

    async def test_returns_ticker_map_in_one_call(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_markets.return_value = (  # type: ignore[attr-defined]
            [self._make_market("KX-A"), self._make_market("KX-B")],
            None,
        )
        result = await kalshi.get_markets_by_tickers(["KX-A", "KX-B", "KX-A"])
        assert set(result) == {"KX-A", "KX-B"}
        assert result["KX-A"].ticker == "KX-A"
        # Single batched call; the duplicate ticker is deduped before the request.
        assert kalshi._client.get_markets.await_count == 1  # type: ignore[attr-defined]
        kalshi._client.get_market.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_fail_soft_on_chunk_error(self, kalshi: KalshiBroker) -> None:
        """A failed fetch leaves tickers absent rather than raising."""
        kalshi._client.get_markets.side_effect = RuntimeError("broker down")  # type: ignore[attr-defined]
        result = await kalshi.get_markets_by_tickers(["KX-A", "KX-B"])
        assert result == {}

    async def test_empty_skips_network(self, kalshi: KalshiBroker) -> None:
        result = await kalshi.get_markets_by_tickers([])
        assert result == {}
        kalshi._client.get_markets.assert_not_awaited()  # type: ignore[attr-defined]


class TestKalshiResolveSeriesTicker:
    """Two-hop cache-backed series_ticker resolution used by the series risk check."""

    def _make_market(self, ticker: str, event_ticker: str) -> Market:
        return Market(
            ticker=ticker,
            event_ticker=event_ticker,
            title="t",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.5"),
            yes_ask=Decimal("0.5"),
            no_bid=Decimal("0.5"),
            no_ask=Decimal("0.5"),
            last_price=Decimal("0.5"),
            volume=0,
            open_interest=0,
        )

    async def test_returns_series_ticker(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KXBTC-X", "KXBTC-26"
        )
        kalshi._client.get_event.return_value = _make_event("KXBTC-26", "KXBTC")  # type: ignore[attr-defined]
        result = await kalshi.resolve_series_ticker("KXBTC-X")
        assert result == "KXBTC"

    async def test_caches_subsequent_calls(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KXBTC-X", "KXBTC-26"
        )
        kalshi._client.get_event.return_value = _make_event("KXBTC-26", "KXBTC")  # type: ignore[attr-defined]
        await kalshi.resolve_series_ticker("KXBTC-X")
        await kalshi.resolve_series_ticker("KXBTC-X")
        assert kalshi._client.get_market.await_count == 1  # type: ignore[attr-defined]
        assert kalshi._client.get_event.await_count == 1  # type: ignore[attr-defined]

    async def test_reuses_event_ticker_cache(self, kalshi: KalshiBroker) -> None:
        """A prior resolve_event_ticker warms the cache, so series resolve skips get_market."""
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KXBTC-X", "KXBTC-26"
        )
        kalshi._client.get_event.return_value = _make_event("KXBTC-26", "KXBTC")  # type: ignore[attr-defined]
        await kalshi.resolve_event_ticker("KXBTC-X")
        assert kalshi._client.get_market.await_count == 1  # type: ignore[attr-defined]
        await kalshi.resolve_series_ticker("KXBTC-X")
        assert kalshi._client.get_market.await_count == 1  # type: ignore[attr-defined]
        assert kalshi._client.get_event.await_count == 1  # type: ignore[attr-defined]

    async def test_fail_closed_on_empty_series_ticker(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_market.return_value = self._make_market(  # type: ignore[attr-defined]
            "KXBTC-X", "KXBTC-26"
        )
        kalshi._client.get_event.return_value = _make_event("KXBTC-26", "")  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="no series_ticker"):
            await kalshi.resolve_series_ticker("KXBTC-X")


class TestKalshiScanOpenMarkets:
    """Page-by-page scan of open markets behind the browse path of search_markets."""

    @staticmethod
    def _serve(kalshi: KalshiBroker, count: int, *, last_cursor: str | None) -> list[list[Market]]:
        """``count`` one-market pages linked by cursors c1, c2, …; the last has ``last_cursor``."""
        pages = [[Market(ticker=f"M{i}", event_ticker="KXE")] for i in range(count)]
        cursors = [f"c{i}" for i in range(1, count)] + [last_cursor]
        kalshi._client.get_markets.side_effect = list(zip(pages, cursors, strict=True))  # type: ignore[attr-defined]
        return pages

    @staticmethod
    async def _scan(kalshi: KalshiBroker, **kwargs: object) -> list[tuple[list[Market], bool]]:
        args: dict[str, object] = {
            "series_ticker": None,
            "min_close_ts": 1000,
            "max_close_ts": 2000,
            "exclude_parlays": True,
            "max_pages": 10,
        }
        return [page async for page in kalshi.scan_open_markets(**(args | kwargs))]  # type: ignore[arg-type]

    async def test_scan_open_markets_pages_until_cursor_ends(self, kalshi: KalshiBroker) -> None:
        p1, p2, p3 = self._serve(kalshi, 3, last_cursor=None)

        assert await self._scan(kalshi) == [(p1, True), (p2, True), (p3, False)]

        calls = kalshi._client.get_markets.await_args_list  # type: ignore[attr-defined]
        assert [c.kwargs["cursor"] for c in calls] == [None, "c1", "c2"]
        for call in calls:
            assert call.kwargs == call.kwargs | {
                "series_ticker": None,
                "status": "open",
                "limit": 1000,
                "mve_filter": "exclude",
                "min_close_ts": 1000,
                "max_close_ts": 2000,
            }

    async def test_scan_open_markets_stops_at_max_pages(self, kalshi: KalshiBroker) -> None:
        p1, p2, _ = self._serve(kalshi, 3, last_cursor="c3")

        assert await self._scan(kalshi, max_pages=2, exclude_parlays=False) == [
            (p1, True),
            (p2, True),
        ]
        assert kalshi._client.get_markets.await_count == 2  # type: ignore[attr-defined]
        assert kalshi._client.get_markets.await_args.kwargs["mve_filter"] is None  # type: ignore[attr-defined]

    async def test_scan_slots_bound_page_requests(self, kalshi: KalshiBroker) -> None:
        """Two long scans hold both slots; a one-page scan behind them waits a page, not a scan."""
        gate = asyncio.Event()
        pages_of = {"LONG1": 3, "LONG2": 3, "SHORT": 1}
        in_flight = peak = 0

        async def get_markets(**kwargs: object) -> tuple[list[Market], str | None]:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await gate.wait()
            in_flight -= 1
            page = int(str(kwargs["cursor"] or 0)) + 1
            return [], str(page) if page < pages_of[str(kwargs["series_ticker"])] else None

        kalshi._client.get_markets.side_effect = get_markets  # type: ignore[attr-defined]
        finished: list[str] = []

        async def scan(series: str) -> None:
            await self._scan(kalshi, series_ticker=series)
            finished.append(series)

        tasks = [asyncio.create_task(scan(s)) for s in pages_of]
        for _ in range(5):
            await asyncio.sleep(0)
        assert in_flight == 2

        gate.set()
        await asyncio.gather(*tasks)
        assert peak == 2
        assert finished[0] == "SHORT"
        assert sorted(finished) == ["LONG1", "LONG2", "SHORT"]
        assert kalshi._scan_slots._value == 2


class TestKalshiCategorySeries:
    """Category membership and legacy-event series behind search_markets' category filter."""

    async def test_series_in_category_cached_for_ttl(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_series_tickers.return_value = ["KXCPI", "KXGDP"]  # type: ignore[attr-defined]

        assert await kalshi.series_in_category("Economics") == {"KXCPI", "KXGDP"}
        assert await kalshi.series_in_category("Economics") == {"KXCPI", "KXGDP"}
        kalshi._client.get_series_tickers.assert_awaited_once_with("Economics")  # type: ignore[attr-defined]

        series, _ = kalshi._category_series["Economics"]
        kalshi._category_series["Economics"] = (series, datetime.now(UTC) - timedelta(hours=2))
        await kalshi.series_in_category("Economics")
        assert kalshi._client.get_series_tickers.await_count == 2  # type: ignore[attr-defined]

    async def test_series_in_category_empty_or_failed_not_cached(
        self, kalshi: KalshiBroker
    ) -> None:
        kalshi._client.get_series_tickers.return_value = []  # type: ignore[attr-defined]
        assert await kalshi.series_in_category("Weather") == frozenset()
        assert await kalshi.series_in_category("Weather") == frozenset()
        assert kalshi._client.get_series_tickers.await_count == 2  # type: ignore[attr-defined]

        kalshi._client.get_series_tickers.side_effect = KalshiAPIError(503, "down")  # type: ignore[attr-defined]
        with pytest.raises(KalshiAPIError):
            await kalshi.series_in_category("Economics")
        assert kalshi._category_series == {}

    async def test_series_of_events_reads_and_caches_each_event(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_event.side_effect = lambda t: _make_event(t, "KX" + t.split("-")[0])  # type: ignore[attr-defined]

        assert await kalshi.series_of_events(["SCOTREF-27", "MOON"]) == {
            "SCOTREF-27": "KXSCOTREF",
            "MOON": "KXMOON",
        }
        assert await kalshi.series_of_events(["MOON"]) == {"MOON": "KXMOON"}
        assert kalshi._client.get_event.await_count == 2  # type: ignore[attr-defined]

    async def test_series_of_events_waits_for_a_scan_slot(self, kalshi: KalshiBroker) -> None:
        kalshi._client.get_event.side_effect = lambda t: _make_event(t, "KXSCOTREF")  # type: ignore[attr-defined]
        await kalshi._scan_slots.acquire()
        await kalshi._scan_slots.acquire()
        task = asyncio.create_task(kalshi.series_of_events(["SCOTREF-27"]))
        for _ in range(5):
            await asyncio.sleep(0)
        kalshi._client.get_event.assert_not_awaited()  # type: ignore[attr-defined]
        kalshi._scan_slots.release()
        assert await task == {"SCOTREF-27": "KXSCOTREF"}
        kalshi._scan_slots.release()

    async def test_series_of_events_fails_closed_on_empty_series(
        self, kalshi: KalshiBroker
    ) -> None:
        kalshi._client.get_event.return_value = _make_event("SCOTREF-27", "")  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="no series_ticker"):
            await kalshi.series_of_events(["SCOTREF-27"])
        assert kalshi._scan_slots._value == 2
