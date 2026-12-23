"""Alpaca broker fee estimation — crypto percentage fees, equity FINRA TAF and SEC §31."""

from __future__ import annotations

from decimal import Decimal

from printer.support.types import MarketType
from printer.support.utils import ZERO, is_crypto_symbol, is_options_symbol
from printer.trading.models import Order, OrderSide

# ── Broker fee rate constants ────────────────────────────────────────────────
# Alpaca equities: commission-free, FINRA TAF on sells only.
#   https://alpaca.markets/support/regulatory-fees
# Alpaca crypto: maker/taker volume-tiered (0.15%/0.25% at base tier).
#   https://docs.alpaca.markets/docs/crypto-fees
EQUITY_SELL_FEE_PER_SHARE = Decimal("0.000195")  # FINRA TAF
EQUITY_SEC_FEE_RATE = Decimal("0.0000206")  # SEC Section 31 fee (sells only)
CRYPTO_FEE_RATE = Decimal("0.0025")  # 0.25% taker at base tier
CRYPTO_QTY_QUANTUM = Decimal("0.000000001")  # Alpaca holds crypto to 9 decimal places

# Conservative pre-exchange estimate. Real per-contract regulatory fees
# (~$0.03 OCC + ~$0.02 ORF + tiny SEC §31 + FINRA TAF on sells) total
# under $0.10 typically; exchange routing fees vary.
OPTION_FEE_PER_CONTRACT = Decimal("0.10")

_FEE_QUANT = Decimal("0.01")


def compute_alpaca_fee(
    filled_qty: Decimal,
    filled_avg_price: Decimal,
    side: OrderSide,
    fee_rate: Decimal,
    sell_fee_per_share: Decimal,
    sell_fee_rate: Decimal = ZERO,
) -> Decimal:
    """Core fee calculation shared by all Alpaca fee estimation paths."""
    fee = ZERO
    if fee_rate > 0:
        fee += (filled_qty * filled_avg_price * fee_rate).quantize(_FEE_QUANT)
    if side == OrderSide.SELL:
        if sell_fee_per_share > 0:
            fee += (filled_qty * sell_fee_per_share).quantize(_FEE_QUANT)
        if sell_fee_rate > 0:
            fee += (filled_qty * filled_avg_price * sell_fee_rate).quantize(_FEE_QUANT)
    return fee


def compute_alpaca_option_fee(filled_qty: Decimal) -> Decimal:
    """Estimate Alpaca options fee — flat per-contract regulatory cost.

    Conservative pre-exchange estimate (~$0.10/contract).  Returns ``ZERO``
    when nothing has filled.
    """
    if filled_qty <= 0:
        return ZERO
    return (filled_qty * OPTION_FEE_PER_CONTRACT).quantize(_FEE_QUANT)


def classify_alpaca_symbol(symbol: str) -> MarketType | None:
    """Map an Alpaca symbol shape to its MarketType (None for non-Alpaca symbols).

    Lives in this leaf module so both ``AlpacaBroker.classify_market`` and the
    fee dispatcher can reuse it without a broker→fees→broker cycle.
    """
    if ":" in symbol:
        return None
    if is_crypto_symbol(symbol):
        return MarketType.CRYPTO
    if is_options_symbol(symbol):
        return MarketType.OPTIONS
    return MarketType.STOCKS


def estimate_usd_fee(
    market: MarketType,
    *,
    filled_qty: Decimal,
    filled_avg_price: Decimal | None,
    side: OrderSide | None,
) -> Decimal | None:
    """Estimated USD fee for an Alpaca fill, or ``None`` when it can't be priced.

    ``None`` means "not enough information" — no fill, unpriced, or unknown
    side; callers that need a number map it to ``ZERO``.  Crypto buys return
    ``ZERO`` outright: their fee is charged in the base asset
    (``estimate_fee_in_base``), never in USD.  Raises ``ValueError`` for a
    market Alpaca doesn't serve.
    """
    if filled_qty <= 0:
        return None
    match market:
        case MarketType.OPTIONS:
            return compute_alpaca_option_fee(filled_qty)
        case MarketType.CRYPTO:
            if side == OrderSide.BUY:
                return ZERO
            if side is None or filled_avg_price is None:
                return None
            return compute_alpaca_fee(filled_qty, filled_avg_price, side, CRYPTO_FEE_RATE, ZERO)
        case MarketType.STOCKS:
            if side is None or filled_avg_price is None:
                return None
            return compute_alpaca_fee(
                filled_qty,
                filled_avg_price,
                side,
                ZERO,
                EQUITY_SELL_FEE_PER_SHARE,
                EQUITY_SEC_FEE_RATE,
            )
        case _:
            msg = f"Cannot estimate Alpaca fee for market: {market.value}"
            raise ValueError(msg)


def estimate_alpaca_order_fee(order: Order) -> Decimal | None:
    """Estimate fees for an Alpaca order, resolving the market from its symbol.

    Returns ``None`` for an order with no symbol or that ``estimate_usd_fee``
    can't price; raises ``ValueError`` for a symbol shape that doesn't map to
    a known Alpaca market.
    """
    if order.symbol is None:
        return None
    market = classify_alpaca_symbol(order.symbol)
    if market is None:
        msg = f"Cannot estimate fee for unknown market: {order.symbol}"
        raise ValueError(msg)
    return estimate_usd_fee(
        market,
        filled_qty=order.filled_qty,
        filled_avg_price=order.filled_avg_price,
        side=order.side,
    )
