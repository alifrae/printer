"""AlpacaBroker — adapter satisfying both ``StockBroker`` and ``CryptoBroker`` over AlpacaClient.

The HTTP client handles transport (auth, retry, pagination, JSON parsing).
This adapter owns policy that isn't transport: fee estimation, error
classification, symbol routing, capability flags, and agent-visible annex
text.  External callers depend on the ``StockBroker`` / ``CryptoBroker``
protocols; the HTTP client is a private implementation detail.
"""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal
from typing import Any

from printer.brokers.alpaca.client import AlpacaAPIError, AlpacaClient
from printer.brokers.alpaca.corporate_actions import CorporateAction
from printer.brokers.alpaca.fees import (
    CRYPTO_FEE_RATE,
    CRYPTO_QTY_QUANTUM,
    classify_alpaca_symbol,
    estimate_usd_fee,
)
from printer.brokers.names import BrokerName
from printer.config import Settings
from printer.support.retry import TRANSIENT_NETWORK_ERRORS
from printer.support.types import MarketType
from printer.support.utils import ZERO, error_text
from printer.trading.models import (
    AccountSummary,
    AssetInfo,
    BrokerPosition,
    IncomeActivity,
    MarketClock,
    MultilegOrderRequest,
    Order,
    OrderRequest,
    OrderSide,
    OrderType,
    TimeInForce,
    TradingDay,
    options_close_intent,
)

_ALPACA_ERROR_TYPES: tuple[type[BaseException], ...] = (AlpacaAPIError, *TRANSIENT_NETWORK_ERRORS)

_CRYPTO_AGENT_NOTES = """\
- Broker: Alpaca
- Crypto markets trade **24/7** — no market clock or trading hours restriction
- Symbols use pair format: BTC/USD, ETH/USD, SOL/USD, etc.
- Fractional quantities are supported (e.g. 0.001 BTC)
- Default time_in_force is GTC (good til canceled) — no "day" concept
- Fees: 0.15% maker / 0.25% taker. Buy fees are charged in the base asset \
(e.g. BTC for BTC/USD) and are already reflected in your position qty — the qty shown \
is what you actually hold after fee deduction. Sell fees are charged in USD and reduce \
P&L. Fee figures on order results assume the taker rate; resting limit fills cost less
- Order types are market, limit, stop_limit only (no bracket/OCO/OTO) — manage \
take-profit yourself with a limit sell or a watcher. A stop_limit or limit sell \
requires crypto you already hold
- Crypto is highly volatile"""

_RESTING_SELL_NOTE = (
    "A resting sell holds its shares, so a second exit on the same shares is rejected — "
    "watch the target and swap the stop for a limit sell when it's reached"
)

_STOCKS_AGENT_NOTES = f"""\
- Broker: Alpaca
- Indices aren't quotable (VIX, SPX, ^VIX, ...) — trade proxy ETFs/ETPs instead (SPY/QQQ; \
VIXY/VXX for VIX); VIX is already in your macro backdrop
- time_in_force 'day' (default) or 'gtc'; both are accepted anytime. Without extended_hours an \
order works only in regular hours (9:30am-4pm ET): placed outside them it queues for the next \
open, where 'day' lasts that session and 'gtc' persists (auto-cancels after 90 days). Stops and \
trailing stops trigger only in regular hours
- Fractional-qty orders must be time_in_force='day' and order_class='simple' (no bracket/OCO, no \
trailing stop), so a fractional-qty stop lasts one session — re-place it each session (placing \
it after the close queues it for the open)
- Bracket orders must open a position (buy entry, or sell-to-open short) — a bracket sell \
against a position you hold is rejected ("bracket orders must be entry orders"); exit an \
existing position with OCO instead. Brackets attach linked stop-loss + take-profit legs, \
'day'/'gtc' TIF only. For buys the take-profit limit sits above the stop-loss stop \
(reversed for short-entry sells), at least $0.01 apart; if the take-profit partially fills, \
the stop-loss auto-adjusts to the remaining qty. OCO attaches an exit pair to a position \
you already hold (no entry leg): use \
order_type='limit' with limit_price as the take-profit and stop_loss_stop_price as the stop \
(take_profit_limit_price defaults to limit_price). Once the entry fills, the stop leg shows status \
'held' (armed at the broker) and the take-profit shows 'new' (resting) — both are working; \
whichever fills first auto-cancels the other
- Entry vs exit is judged on the whole brokerage account's net position, which includes other \
strategies' holdings in this symbol: when those sit opposite your trade, your entry reads as an \
exit and your exit reads as an entry, so bracket, OCO, and OTO are all unavailable for it even \
when your own portfolio shows flat. Enter simple, then protect the fill with a standalone stop — \
standalone orders carry no entry/exit classification. {_RESTING_SELL_NOTE}
- A limit caps the fill (buy ≤ limit, sell ≥ limit), it isn't the fill price: a marketable limit \
fills at the current/auction price — often better than your limit on a gap
- Limit-price precision: 2 decimals at $1.00 and above, 4 decimals below $1.00
- Commission-free equities; minor regulatory fees on sells; no borrow or locate fee while a \
short's name is easy to borrow"""

_OPTIONS_AGENT_NOTES = """\
- Broker: Alpaca (options)
- Symbols use OCC format: e.g. SPY250127C00608000 = SPY, 2025-01-27, Call, $608 strike.
  get_option_chain / get_option_snapshot responses include parsed
  underlying / expiry / option_type / strike fields - no need to parse symbol strings
- One contract represents 100 shares of the underlying. **Premium math: 1 contract
  at $1.50 quote = $150 cash. Position and round-trip (get_trade_history) prices are
  tracked as dollars-per-contract (= broker quote x 100)**, so positions reflect actual
  cash at risk per contract. Order and fill prices (limit, stop, fill) are quoted
  per-share (broker convention)
- Order types: market, limit, stop, stop_limit (no trailing_stop). TIF: 'day' or 'gtc'
  only (no IOC/FOK). Quantity is integer contracts (no fractional). No bracket /
  OCO / OTO. No extended hours
- Stops trigger on the contract's own trade prints, and thin contracts print
  sporadically — a stop can fire late or not at all even when quotes blow through it.
  For protective exits prefer a resting limit or a watcher on the underlying's price
- Fee estimate ~$0.10/contract. Options market hours match stocks. ITM long options
  auto-exercise at expiry; the Do-Not-Exercise window closes ~3:30 PM ET on expiration day
- Liquidity check: if bid_price is None or zero, or ask_size is zero, the contract is
  effectively untradeable. Prefer strikes closer to the money or a different expiration.
  Watch the bid-ask spread (ask - bid) / mid - wide spreads cost slippage
- Math is on you: snapshots provide Greeks (delta/gamma/theta/vega), implied_volatility,
  parsed contract fields, and the chain response embeds the underlying spot price.
  From those: DTE = expiry - today; moneyness = (strike - spot) / spot; break-even for
  long call = strike + premium, long put = strike - premium;
  ITM probability ~ |delta|; portfolio Greek exposure = sum across positions
- Greeks and IV are snapshot-only (current) - there's no historical greeks/IV feed,
  and get_option_bars covers premium and volume, not greeks or IV. Track them in your
  notes if you want to follow how a held contract's IV or theta is trending"""

_ORDER_CLASS_CLASSIFICATION_HINT = (
    "The broker judges entry vs exit against the whole brokerage account's net position, not "
    "your portfolio's. If the offsetting position is your own, exit it with OCO. If it belongs "
    "to another strategy in this account, your entry reads as an exit and your exit reads as an "
    "entry, so bracket, OCO, and OTO are all unavailable for that symbol — enter with a simple "
    "order, then protect the fill with a standalone stop (order_type='stop'), which carries no "
    f"entry/exit classification. {_RESTING_SELL_NOTE}."
)


class AlpacaBroker:
    """Satisfies both ``StockBroker`` and ``CryptoBroker`` over AlpacaClient.

    Alpaca's order API is the same shape for stocks and crypto (take an
    ``OrderRequest`` with symbol, qty, side, order_type, tif), so one adapter
    implements both protocols structurally.  Market-level differences
    (symbol format, TIF default, fee rates, 24/7 vs hours, bracket support)
    are dispatched internally via ``MarketType``.
    """

    name: BrokerName = BrokerName.ALPACA
    markets: frozenset[MarketType] = frozenset(
        {MarketType.STOCKS, MarketType.CRYPTO, MarketType.OPTIONS}
    )

    def __init__(self, settings: Settings) -> None:
        self._client = AlpacaClient(settings)

    @property
    def error_types(self) -> tuple[type[BaseException], ...]:
        return _ALPACA_ERROR_TYPES

    def format_error(self, e: BaseException) -> str:
        if isinstance(e, AlpacaAPIError):
            text = str(e)
            # One branch covers bracket/OCO/OTO; the needles stay exact because
            # "fractional orders must be DAY orders" is an unrelated 422.
            if "must be entry orders" in text or "must be exit orders" in text:
                return f"{text} — {_ORDER_CLASS_CLASSIFICATION_HINT}"
            return text
        return f"{error_text(e)} (no response received)"

    def error_status_code(self, e: BaseException) -> int | None:
        return e.status_code if isinstance(e, AlpacaAPIError) else None

    def refuses_credentials(self, e: BaseException) -> bool:
        return self.error_status_code(e) in (401, 403)

    @staticmethod
    def classify_market(symbol: str) -> MarketType | None:
        return classify_alpaca_symbol(symbol)

    @staticmethod
    def market_order_tif(symbol: str) -> TimeInForce:
        """TIF for a MARKET order — GTC on 24/7 crypto, DAY on session-bound equities."""
        return (
            TimeInForce.GTC
            if AlpacaBroker.classify_market(symbol) == MarketType.CRYPTO
            else TimeInForce.DAY
        )

    @staticmethod
    def agent_notes(market: MarketType) -> str | None:
        if market == MarketType.CRYPTO:
            return _CRYPTO_AGENT_NOTES
        if market == MarketType.STOCKS:
            return _STOCKS_AGENT_NOTES
        if market == MarketType.OPTIONS:
            return _OPTIONS_AGENT_NOTES
        return None

    @staticmethod
    def default_index_symbol(market: MarketType) -> str | None:
        if market == MarketType.STOCKS:
            return "SPY"
        if market == MarketType.CRYPTO:
            return "BTC/USD"
        if market == MarketType.OPTIONS:
            # Options-only sessions still get an underlying market overview.
            return "SPY"
        return None

    def estimate_fee(
        self,
        *,
        filled_qty: Decimal,
        filled_avg_price: Decimal | None,
        side: OrderSide,
        market: MarketType,
    ) -> Decimal:
        fee = estimate_usd_fee(
            market, filled_qty=filled_qty, filled_avg_price=filled_avg_price, side=side
        )
        return ZERO if fee is None else fee

    def estimate_fee_in_base(
        self,
        *,
        symbol: str,
        filled_qty: Decimal,
        filled_avg_price: Decimal,
        side: OrderSide,
    ) -> Decimal:
        # Alpaca charges the crypto taker fee in the base asset on BUYs only:
        # filled_qty is gross, and the position gains the net cut to the 9
        # places Alpaca holds, so the fee is what the cut leaves off the fill.
        # Sells are charged in USD — see ``estimate_fee``.  Stock fills have
        # no base-asset fee component.
        del filled_avg_price  # unused — Alpaca's base-fee is a flat % of qty
        if AlpacaBroker.classify_market(symbol) != MarketType.CRYPTO:
            return ZERO
        if side != OrderSide.BUY or filled_qty <= ZERO:
            return ZERO
        net = (filled_qty * (1 - CRYPTO_FEE_RATE)).quantize(CRYPTO_QTY_QUANTUM, ROUND_DOWN)
        return filled_qty - net

    async def close(self) -> None:
        await self._client.close()

    async def get_account_summary(self) -> tuple[Decimal, Decimal, Decimal]:
        acct = await self._client.get_account()
        return acct.equity, acct.buying_power, acct.cash

    async def close_position(
        self,
        symbol: str,
        qty: Decimal,
        *,
        is_long: bool,
        client_order_id: str,
    ) -> None:
        if AlpacaBroker.classify_market(symbol) is None:
            msg = f"AlpacaBroker cannot close {symbol!r} — unknown symbol"
            raise ValueError(msg)
        close_side = OrderSide.SELL if is_long else OrderSide.BUY
        await self._client.submit_order(
            OrderRequest(
                symbol=symbol,
                qty=abs(qty),
                side=close_side,
                order_type=OrderType.MARKET,
                time_in_force=AlpacaBroker.market_order_tif(symbol),
                client_order_id=client_order_id,
                position_intent=options_close_intent(symbol, close_side),
            ),
        )

    # ── Trade operations (forwarded to the HTTP client) ──────────────────────

    async def submit_order(self, request: OrderRequest) -> Order:
        symbol = request.symbol
        if AlpacaBroker.classify_market(symbol) == MarketType.CRYPTO and not symbol.endswith(
            "/USD"
        ):
            msg = f"{symbol}: non-USD-quoted crypto pairs are not supported — trade the /USD pair"
            raise ValueError(msg)
        return await self._client.submit_order(request)

    async def submit_multileg_order(self, request: MultilegOrderRequest) -> Order:
        return await self._client.submit_multileg_order(request)

    async def get_order(self, order_id: str) -> Order:
        return await self._client.get_order(order_id)

    async def get_orders_since(self, after: str, *, status: str = "all") -> list[Order]:
        """All orders since *after* (paginated) — see the client."""
        return await self._client.get_orders_since(after, status=status)

    async def cancel_order(self, order_id: str, *, symbol: str) -> None:
        del symbol
        await self._client.cancel_order(order_id)

    async def get_crypto_fee_activities(self, after: str) -> dict[str, Decimal]:
        """Actual USD crypto fees per order_id since *after* — see the client."""
        return await self._client.get_crypto_fee_activities(after)

    async def get_income_activities(self, after: str) -> list[IncomeActivity]:
        """Executed dividend and distribution payments since *after* — see the client."""
        return await self._client.get_income_activities(after)

    async def get_corporate_actions(
        self, symbols: list[str], start: str, end: str
    ) -> list[CorporateAction]:
        """Split-family corporate actions for *symbols* between ISO dates."""
        return await self._client.get_corporate_actions(symbols, start, end)

    async def replace_order(
        self,
        order_id: str,
        *,
        qty: Decimal | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        time_in_force: TimeInForce | None = None,
        client_order_id: str | None = None,
    ) -> Order:
        return await self._client.replace_order(
            order_id,
            qty=qty,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_percent=trail_percent,
            time_in_force=time_in_force,
            client_order_id=client_order_id,
        )

    async def get_account(self) -> AccountSummary:
        return await self._client.get_account()

    async def get_positions(self) -> list[BrokerPosition]:
        return await self._client.get_positions()

    async def get_clock(self) -> MarketClock:
        return await self._client.get_clock()

    async def get_calendar(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> list[TradingDay]:
        return await self._client.get_calendar(start=start, end=end)

    async def get_asset(self, symbol: str) -> AssetInfo:
        return await self._client.get_asset(symbol)

    async def get_assets(
        self,
        *,
        asset_class: str = "",
        status: str = "active",
    ) -> list[AssetInfo]:
        return await self._client.get_assets(asset_class=asset_class, status=status)

    # ── Async context manager (parity with AlpacaClient) ─────────────────────

    async def __aenter__(self) -> AlpacaBroker:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._client.__aexit__()
