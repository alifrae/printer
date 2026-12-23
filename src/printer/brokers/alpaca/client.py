"""Thin async wrapper around the Alpaca Trading REST API.

API docs: https://docs.alpaca.markets/reference
Live read-only probe: ``uv run s probe_clients``
"""

import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import httpx
import structlog

from printer.brokers.alpaca.corporate_actions import (
    SPLIT_ACTION_TYPES,
    CorporateAction,
    parse_corporate_actions,
)
from printer.config import Settings
from printer.support.retry import (
    AsyncHttpClient,
    BrokerAPIError,
    is_retryable_broker,
    retry_async,
)
from printer.support.utils import ZERO, error_text, opt_decimal, to_decimal
from printer.trading.models import (
    AccountSummary,
    AssetInfo,
    BrokerPosition,
    IncomeActivity,
    MarketClock,
    MultilegOrderRequest,
    Order,
    OrderClass,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionIntent,
    TimeInForce,
    TradingDay,
)

logger = structlog.get_logger()

# /v2/account/activities caps pages at 100 rows; the page cap bounds a
# pathological backlog while comfortably covering real fill bursts.
_ACTIVITIES_PAGE_SIZE = 100
_ACTIVITIES_MAX_PAGES = 10

# /v2/orders caps limit at 500; the page cap bounds a pathological backlog
# (5,000 orders ≫ any realistic reconcile window).
_ORDERS_PAGE_SIZE = 500
_ORDERS_MAX_PAGES = 10

# The DIV family: DIV is the common one; the rest carry the same cash-per-holding
# meaning and cost nothing to include.
_INCOME_ACTIVITY_TYPES = (
    "DIV",
    "DIVCGL",
    "DIVCGS",
    "DIVFEE",
    "DIVFT",
    "DIVNRA",
    "DIVROC",
    "DIVTW",
    "DIVTXEX",
)
# The paid share count and record date exist only in the row's description:
# "Cash DIV @ 0.50, Pos QTY: 10.5, Rec Date: 2026-03-16".
_POS_QTY = re.compile(r"Pos QTY:\s*(-?\d+(?:\.\d+)?)")
_REC_DATE = re.compile(r"Rec Date:\s*(\d{4}-\d{2}-\d{2})")

_CORPORATE_ACTIONS_URL = "https://data.alpaca.markets/v1/corporate-actions"
_TRADING_BASE_PAPER = "https://paper-api.alpaca.markets"
_TRADING_BASE_LIVE = "https://api.alpaca.markets"


class AlpacaAPIError(BrokerAPIError):
    """Error from the Alpaca REST API."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(status_code, f"Alpaca API error {status_code}: {message}")


def auth_headers(settings: Settings) -> dict[str, str]:
    """Build Alpaca auth headers from settings."""
    return {
        "APCA-API-KEY-ID": settings.alpaca_api_key.get_secret_value(),
        "APCA-API-SECRET-KEY": settings.alpaca_secret_key.get_secret_value(),
    }


def _position_side(side: str) -> OrderSide:
    """Map Alpaca position side string to our OrderSide."""
    match side:
        case "long":
            return OrderSide.BUY
        case "short":
            return OrderSide.SELL
        case _:
            msg = f"Unknown position side: {side}"
            raise ValueError(msg)


# Longest-first so USDT/USDC match before USD ("USDTUSD" → USDT/USD, not USDTUS/D).
_CRYPTO_QUOTE_SUFFIXES = ("USDT", "USDC", "USD", "BTC")


def normalize_crypto_symbol(symbol: str) -> str:
    """Insert the slash Alpaca's positions API omits (``BTCUSD`` → ``BTC/USD``)."""
    for quote in _CRYPTO_QUOTE_SUFFIXES:
        base = symbol.removesuffix(quote)
        if base and base != symbol:
            return f"{base}/{quote}"
    return symbol


def parse_position(data: dict[str, Any]) -> BrokerPosition:
    """Convert Alpaca position JSON to our domain model."""
    symbol = data["symbol"]
    # Alpaca positions API returns crypto without slash (BTCUSD);
    # normalize to the BASE/QUOTE format used by the trading API and virtual book.
    if data.get("asset_class") == "crypto" and "/" not in symbol:
        symbol = normalize_crypto_symbol(symbol)
    return BrokerPosition(
        symbol=symbol,
        qty=to_decimal(data["qty"]),
        side=_position_side(data["side"]),
        market_value=to_decimal(data["market_value"]),
        cost_basis=to_decimal(data["cost_basis"]),
        unrealized_pnl=to_decimal(data["unrealized_pl"]),
        current_price=to_decimal(data["current_price"]),
        avg_entry_price=to_decimal(data["avg_entry_price"]),
    )


def parse_order(data: dict[str, Any]) -> Order:
    """Convert Alpaca order JSON to our domain model.

    Mleg parents return empty symbol/side — we map those to ``None`` so
    consumers can branch on ``order_class == MLEG`` (or check for None)
    instead of acting on a fake side.
    """
    legs_data = data.get("legs")
    legs = [parse_order(leg) for leg in legs_data] if legs_data else None
    raw_side = data.get("side")
    side = OrderSide(raw_side) if raw_side else None
    symbol = data.get("symbol") or None

    ratio_qty_raw = data.get("ratio_qty")
    ratio_qty = int(ratio_qty_raw) if ratio_qty_raw is not None else None
    intent_raw = data.get("position_intent")
    position_intent = PositionIntent(intent_raw) if intent_raw else None

    return Order(
        id=str(data["id"]),
        symbol=symbol,
        qty=opt_decimal(data.get("qty")),
        notional=opt_decimal(data.get("notional")),
        filled_qty=to_decimal(data.get("filled_qty") or 0),
        side=side,
        order_type=OrderType(data["type"]),
        time_in_force=TimeInForce(data["time_in_force"]),
        status=OrderStatus(data["status"]),
        limit_price=opt_decimal(data.get("limit_price")),
        stop_price=opt_decimal(data.get("stop_price")),
        trail_percent=opt_decimal(data.get("trail_percent")),
        trail_price=opt_decimal(data.get("trail_price")),
        hwm=opt_decimal(data.get("hwm")),
        filled_avg_price=opt_decimal(data.get("filled_avg_price")),
        submitted_at=data.get("submitted_at"),
        filled_at=data.get("filled_at"),
        expires_at=data.get("expires_at"),
        client_order_id=data.get("client_order_id"),
        extended_hours=bool(data.get("extended_hours", False)),
        order_class=OrderClass(data.get("order_class") or "simple"),
        legs=legs,
        replaced_by=data.get("replaced_by"),
        replaces=data.get("replaces"),
        position_intent=position_intent,
        ratio_qty=ratio_qty,
    )


def _build_multileg_body(req: MultilegOrderRequest) -> dict[str, Any]:
    """Convert our MultilegOrderRequest to a JSON dict for the Alpaca mleg endpoint."""
    body: dict[str, Any] = {
        "order_class": OrderClass.MLEG.value,
        "qty": str(req.qty),
        "type": "limit",
        "limit_price": str(req.limit_price),
        "time_in_force": req.time_in_force.value,
        "legs": [
            {
                "symbol": leg.symbol,
                "side": leg.side.value,
                "position_intent": leg.position_intent.value,
                "ratio_qty": str(leg.ratio_qty),
            }
            for leg in req.legs
        ],
    }
    if req.client_order_id is not None:
        body["client_order_id"] = req.client_order_id
    return body


def _build_order_body(req: OrderRequest) -> dict[str, Any]:
    """Convert our OrderRequest to a JSON-serializable dict for the Alpaca API."""
    body: dict[str, Any] = {
        "symbol": req.symbol,
        "side": req.side.value,
        "type": req.order_type.value,
        "time_in_force": req.time_in_force.value,
    }
    # Exactly one of qty/notional (OrderRequest validator) — notional orders
    # let Alpaca execute the precise dollar amount with fractional fills.
    if req.notional is not None:
        body["notional"] = str(req.notional)
    else:
        body["qty"] = str(req.qty)
    if req.client_order_id is not None:
        body["client_order_id"] = req.client_order_id
    if req.limit_price is not None:
        body["limit_price"] = str(req.limit_price)
    if req.stop_price is not None:
        body["stop_price"] = str(req.stop_price)
    if req.trail_percent is not None:
        body["trail_percent"] = str(req.trail_percent)
    if req.extended_hours:
        body["extended_hours"] = True
    if req.order_class != OrderClass.SIMPLE:
        body["order_class"] = req.order_class.value
    if req.position_intent is not None:
        body["position_intent"] = req.position_intent.value
    if req.take_profit is not None:
        body["take_profit"] = {"limit_price": str(req.take_profit.limit_price)}
    if req.stop_loss is not None:
        sl: dict[str, str] = {"stop_price": str(req.stop_loss.stop_price)}
        if req.stop_loss.limit_price is not None:
            sl["limit_price"] = str(req.stop_loss.limit_price)
        body["stop_loss"] = sl
    return body


def parse_income_activity(item: dict[str, Any]) -> IncomeActivity:
    """Convert one DIV-family account activity to our domain model."""
    description = item.get("description") or ""
    qty = _POS_QTY.search(description)
    record = _REC_DATE.search(description)
    return IncomeActivity(
        activity_id=item["id"],
        activity_type=item["activity_type"],
        symbol=item.get("symbol") or None,
        pay_date=date.fromisoformat(item["date"]),
        net_amount=to_decimal(item["net_amount"]),
        per_share_amount=opt_decimal(item.get("per_share_amount")),
        account_qty=Decimal(qty.group(1)) if qty else None,
        record_date=date.fromisoformat(record.group(1)) if record else None,
        description=description,
    )


def _parse_asset(data: dict[str, Any]) -> AssetInfo:
    """Convert Alpaca asset JSON to our domain model."""
    # Overnight eligibility is list-membership in `attributes`; the top-level
    # `overnight_tradable` field is null. Overnight-halted names carry
    # `overnight_halted` instead and are correctly excluded here.
    attributes = data.get("attributes") or []
    # Shorting a hard-to-borrow name needs a locate request, which Printer doesn't expose.
    hard_to_borrow = data.get("borrow_status") == "hard_to_borrow"
    return AssetInfo(
        symbol=data["symbol"],
        name=data.get("name", ""),
        asset_class=data.get("class", data.get("asset_class", "")),
        exchange=data.get("exchange", ""),
        status=data.get("status", ""),
        tradable=bool(data.get("tradable", False)),
        fractionable=bool(data.get("fractionable", False)),
        shortable=bool(data.get("shortable", False)) and not hard_to_borrow,
        overnight_tradable="overnight_tradable" in attributes,
    )


class AlpacaClient(AsyncHttpClient):
    """Async wrapper around the Alpaca Trading REST API, returning our domain models."""

    def __init__(self, settings: Settings) -> None:
        base_url = _TRADING_BASE_PAPER if settings.is_paper else _TRADING_BASE_LIVE
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers=auth_headers(settings),
            timeout=30.0,
        )
        self._log = logger.bind(component="alpaca_client", paper=settings.is_paper)
        # The batch refetches 30 days of orders every pass: report each bad one once.
        self._unparseable_orders: set[str] = set()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """Make an HTTP request and return parsed JSON, raising AlpacaAPIError on failure."""
        response = await self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise AlpacaAPIError(response.status_code, response.text)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    async def _get(self, path: str, **kwargs: Any) -> Any:
        """GET with retry on transient errors."""
        return await retry_async(
            self._request,
            "GET",
            path,
            is_retryable=is_retryable_broker,
            event_name="alpaca_retry",
            **kwargs,
        )

    async def get_clock(self) -> MarketClock:
        data = await self._get("/v2/clock")
        return MarketClock(
            timestamp=data["timestamp"],
            is_open=bool(data["is_open"]),
            next_open=data["next_open"],
            next_close=data["next_close"],
        )

    async def get_account(self) -> AccountSummary:
        data = await self._get("/v2/account")
        equity = to_decimal(data["equity"])
        last_equity = to_decimal(data["last_equity"])
        daily_pnl = equity - last_equity
        if not last_equity:
            self._log.warning("zero_last_equity", equity=str(equity))
        return AccountSummary(
            equity=equity,
            cash=to_decimal(data["cash"]),
            buying_power=to_decimal(data["buying_power"]),
            portfolio_value=to_decimal(data["portfolio_value"]),
            daily_pnl=daily_pnl,
        )

    async def get_positions(self) -> list[BrokerPosition]:
        data = await self._get("/v2/positions")
        return [parse_position(p) for p in data]

    async def submit_order(self, request: OrderRequest) -> Order:
        # No retry — retrying a mutating order risks double-execution if the first
        # attempt succeeded at the broker but the response was lost in transit.
        self._log.info("submitting_order", symbol=request.symbol, side=request.side)
        body = _build_order_body(request)
        data = await self._request("POST", "/v2/orders", json=body)
        return parse_order(data)

    async def submit_multileg_order(self, request: MultilegOrderRequest) -> Order:
        """Submit a multi-leg (mleg) options order. No retry, see submit_order."""
        self._log.info(
            "submitting_multileg_order",
            underlying=request.underlying,
            qty=request.qty,
            limit_price=str(request.limit_price),
            legs=len(request.legs),
        )
        body = _build_multileg_body(request)
        data = await self._request("POST", "/v2/orders", json=body)
        return parse_order(data)

    async def _order_rows(
        self,
        *,
        status: str,
        limit: int,
        after: str | None = None,
        until: str | None = None,
        direction: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str | int] = {"status": status, "limit": limit}
        if after is not None:
            params["after"] = after
        if until is not None:
            params["until"] = until
        if direction is not None:
            params["direction"] = direction
        rows: list[dict[str, Any]] = await self._get("/v2/orders", params=params)
        return rows

    async def get_orders_since(
        self,
        after: str,
        *,
        status: str = "all",
        page_size: int = _ORDERS_PAGE_SIZE,
    ) -> list[Order]:
        """All orders submitted after *after* (ISO timestamp), following
        ``until`` pagination past the per-request row cap.

        Unlike ``get_crypto_fee_activities`` (partial sums are wrong), a
        capped or stalled fetch returns the partial set — consumers treat a
        missing order as unrecovered, never as evidence of absence. For the same
        reason an order that won't parse (a time in force or status the model
        lacks, e.g. one placed outside Printer) is logged and left out, so it
        can't fail the whole fetch.

        Live-verified: mleg parents carry ``legs`` without ``nested=true``.
        """
        seen: dict[str, Order] = {}
        until: str | None = None
        for _ in range(_ORDERS_MAX_PAGES):
            rows = await self._order_rows(
                status=status, limit=page_size, after=after, until=until, direction="desc"
            )
            page = self._parse_each_order(rows)
            new = [o for o in page if o.id not in seen]
            seen.update((o.id, o) for o in new)
            if len(rows) < page_size:
                return list(seen.values())
            oldest = min((o.submitted_at for o in page if o.submitted_at is not None), default=None)
            if oldest is None or not new:
                logger.warning("orders_pagination_stalled", after=after, fetched=len(seen))
                return list(seen.values())
            # +1µs overlap: `until` is exclusive and Alpaca timestamps carry
            # sub-microsecond precision our datetimes truncate — refetch the
            # boundary row and dedupe by id rather than risk skipping
            # same-timestamp siblings.
            until = (oldest + timedelta(microseconds=1)).isoformat()
        logger.warning("orders_page_cap", pages=_ORDERS_MAX_PAGES, after=after, fetched=len(seen))
        return list(seen.values())

    def _parse_each_order(self, rows: list[dict[str, Any]]) -> list[Order]:
        """Parse each order row, leaving out any that won't parse."""
        orders: list[Order] = []
        for row in rows:
            try:
                orders.append(parse_order(row))
            except Exception as e:
                order_id = str(row.get("id"))
                if order_id not in self._unparseable_orders:
                    self._unparseable_orders.add(order_id)
                    self._log.error(
                        "order_unparseable",
                        order_id=order_id,
                        client_order_id=row.get("client_order_id"),
                        error=error_text(e),
                    )
        return orders

    async def get_order(self, order_id: str) -> Order:
        """Get a single order by its ID (works for any status including filled)."""
        data = await self._get(f"/v2/orders/{order_id}")
        return parse_order(data)

    async def _get_activities(
        self, activity_types: str, after: str
    ) -> tuple[list[dict[str, Any]], bool]:
        """Account activity rows of *activity_types* (comma-separated) since
        *after* (ISO date), newest first, following ``page_token`` pagination.
        The flag is True when the page cap cut the fetch short."""
        rows: list[dict[str, Any]] = []
        params: dict[str, str | int] = {
            "activity_types": activity_types,
            "after": after,
            "page_size": _ACTIVITIES_PAGE_SIZE,
        }
        for _ in range(_ACTIVITIES_MAX_PAGES):
            data = await self._get("/v2/account/activities", params=params)
            rows.extend(data)
            if len(data) < _ACTIVITIES_PAGE_SIZE:
                return rows, False
            params["page_token"] = data[-1]["id"]
        return rows, True

    async def get_crypto_fee_activities(self, after: str) -> dict[str, Decimal]:
        """Actual USD crypto fees (CFEE) per order_id since *after* (ISO date), summed.

        Returns empty when the page cap is hit — rows come newest-first, so no
        per-order sum from a capped fetch is provably complete.

        Only USD-denominated entries carry the fee in ``net_amount`` (negative);
        base-asset entries (``symbol`` set, fee taken in crypto qty) and rows
        without an ``order_id`` are skipped — they can't be attributed to an
        order's USD fee total.
        """
        rows, capped = await self._get_activities("CFEE", after)
        if capped:
            logger.warning("crypto_fee_activities_page_cap", pages=_ACTIVITIES_MAX_PAGES)
            return {}
        fees: dict[str, Decimal] = {}
        for item in rows:
            order_id = item.get("order_id")
            if not order_id or item.get("symbol"):
                continue
            amount = -to_decimal(item.get("net_amount") or 0)
            if amount > 0:
                fees[order_id] = fees.get(order_id, ZERO) + amount
        return fees

    async def get_income_activities(self, after: str) -> list[IncomeActivity]:
        """Executed DIV-family activities since *after* (ISO date), newest first.

        Rows are independent, so a capped fetch returns what it read. A row not
        yet ``executed`` is left out, to be read once it executes.
        """
        rows, capped = await self._get_activities(",".join(_INCOME_ACTIVITY_TYPES), after)
        if capped:
            logger.warning("income_activities_page_cap", pages=_ACTIVITIES_MAX_PAGES)
        return [parse_income_activity(item) for item in rows if item.get("status") == "executed"]

    async def get_corporate_actions(
        self, symbols: list[str], start: str, end: str
    ) -> list[CorporateAction]:
        """Split-family corporate actions for *symbols* between ISO dates.

        Hits the market-data host by absolute URL — same credentials, and the
        one corporate-actions read doesn't warrant threading a market-data
        client into reconciliation.
        """
        actions: list[CorporateAction] = []
        params: dict[str, str | int] = {
            "symbols": ",".join(symbols),
            "types": ",".join(SPLIT_ACTION_TYPES),
            "start": start,
            "end": end,
            "limit": 1000,
        }
        for _ in range(_ACTIVITIES_MAX_PAGES):
            data = await self._get(_CORPORATE_ACTIONS_URL, params=params)
            actions.extend(parse_corporate_actions(data))
            token = data.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        else:
            logger.warning("corporate_actions_page_cap", pages=_ACTIVITIES_MAX_PAGES)
        return actions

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
        """Replace an open order (PATCH /v2/orders/{order_id}).

        Each parameter overrides the corresponding attribute on the existing
        order.  Alpaca creates a new order with a new ID — the original
        transitions to 'replaced' status.  No retry (mutation).
        """
        body: dict[str, Any] = {}
        if qty is not None:
            body["qty"] = str(qty)
        if limit_price is not None:
            body["limit_price"] = str(limit_price)
        if stop_price is not None:
            body["stop_price"] = str(stop_price)
        if trail_percent is not None:
            body["trail_percent"] = str(trail_percent)
        if time_in_force is not None:
            body["time_in_force"] = time_in_force.value
        if client_order_id is not None:
            body["client_order_id"] = client_order_id
        self._log.info("replacing_order", order_id=order_id)
        data = await self._request("PATCH", f"/v2/orders/{order_id}", json=body)
        return parse_order(data)

    async def get_calendar(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
    ) -> list[TradingDay]:
        """Get the trading calendar for a date range.

        Returns trading days with open/close times in Eastern Time.
        ``start`` and ``end`` are YYYY-MM-DD strings.
        """
        params: dict[str, str] = {}
        if start:
            params["start"] = start
        if end:
            params["end"] = end
        data = await self._get("/v2/calendar", params=params)
        return [
            TradingDay(
                date=d["date"],
                open_time=d["open"],
                close_time=d["close"],
                session_open=d.get("session_open"),
                session_close=d.get("session_close"),
            )
            for d in data
        ]

    async def get_asset(self, symbol: str) -> AssetInfo:
        """Look up asset information by symbol (e.g. 'AAPL', 'BTC/USD')."""
        data = await self._get(f"/v2/assets/{symbol}")
        return _parse_asset(data)

    async def get_assets(
        self,
        *,
        asset_class: str = "",
        status: str = "active",
    ) -> list[AssetInfo]:
        """List assets, optionally filtered by class (e.g. 'crypto', 'us_equity')."""
        params: dict[str, str] = {"status": status}
        if asset_class:
            params["asset_class"] = asset_class
        data = await self._get("/v2/assets", params=params)
        return [_parse_asset(a) for a in data]

    # No retry on mutating operations — retrying cancels/closes risks double-execution
    # or confusing error states. Let the caller handle failures explicitly.
    async def cancel_order(self, order_id: str) -> None:
        """Request a cancel. Alpaca accepts it without confirming the order is off
        the book (it can sit in pending_cancel), so nothing is confirmed here."""
        self._log.info("canceling_order", order_id=order_id)
        try:
            await self._request("DELETE", f"/v2/orders/{order_id}")
        except AlpacaAPIError as e:
            # 422 on a cancel means the order is already canceling or in a
            # terminal state (a benign double-cancel race) — treat as a no-op;
            # the caller re-reads the order's real status afterward, which is
            # what surfaces a cancel stuck in pending_cancel.
            if e.status_code == 422:
                self._log.info("cancel_order_noop", order_id=order_id)
                return
            raise
