"""Tests for the prediction market MCP server tool handlers."""

import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastmcp.exceptions import ToolError
from fastmcp.tools.base import default_serializer

from printer.brokers.kalshi.broker import KalshiBroker
from printer.brokers.kalshi.client import KalshiAPIError, _search_matches
from printer.config import RiskLimits
from printer.mcp.state import PredictionServerState
from printer.mcp.tools.market.prediction import (
    _BROWSE_MAX_PAGES,
    SortBy,
    get_event,
    get_events,
    get_market,
    get_market_categories,
    get_market_history,
    get_market_trades,
    get_markets,
    get_orderbook,
    get_prediction_position,
    get_prediction_quotes,
    get_series,
    get_settlements,
    place_prediction_order,
    search_markets,
)
from printer.mcp.tools.notes import delete_note, get_notes, save_note
from printer.mcp.tools.orders import (
    cancel_all_orders,
    cancel_order,
    get_order,
    get_orders,
    get_portfolio,
    get_positions,
)
from printer.support.retry import MAX_ATTEMPTS
from printer.tracking.store import TrackingStore
from printer.trading.models import OrderSide, Position
from printer.trading.prediction import (
    Candlestick,
    ContractAction,
    ContractOrder,
    ContractOrderStatus,
    ContractOrderType,
    ContractSide,
    Event,
    Market,
    MarketDetail,
    MarketResult,
    MarketStatus,
    Orderbook,
    Trade,
)
from tests.golden_suite import check_golden_dir
from tests.helpers import (
    _SENTINEL,
    KALSHI_CUTOFF,
    KalshiRoutes,
    batch_market_fetcher,
    kalshi_broker_over,
    kalshi_cutoff_response,
    kalshi_test_pem,
    kalshi_trade_row,
    make_base_state_kwargs,
    make_ctx,
    make_kalshi_settings,
    mock_response,
    seed_position,
)

# ── Test infrastructure ─────────────────────────────────────────────────────

_NOW = datetime.now(UTC)


async def _make_prediction_state(
    tracking_store: TrackingStore,
    risk_limits: RiskLimits | None = None,
    cycle_id: str | object | None = _SENTINEL,
    session_id: str | None = "test-session",
    read_only: bool = False,
) -> PredictionServerState:
    """Create a PredictionServerState with mock KalshiBroker."""

    base = await make_base_state_kwargs(
        tracking_store,
        risk_limits,
        cycle_id,
        session_id=session_id or "test-session",
        read_only=read_only,
        settings_factory=make_kalshi_settings,
    )
    base["session_id"] = session_id  # preserve None if passed
    from printer.brokers.kalshi.client import KalshiAPIError

    broker = AsyncMock()
    broker.error_types = (KalshiAPIError, ConnectionError, TimeoutError, OSError)
    broker.format_error = lambda e: str(e)
    broker.cancel_order.return_value = None
    broker.error_status_code = lambda e: e.status_code if isinstance(e, KalshiAPIError) else None
    broker.estimate_fee_in_base = MagicMock(return_value=Decimal("0"))
    broker.resolve_category = AsyncMock(return_value="")

    # Delegate the protocol's enrich_positions to the real enrichment helper,
    # adapting the mock's per-ticker ``get_market`` into the batch fetcher the
    # helper now expects (fail-soft, like the real broker), so tests that
    # configure ``broker.get_market.return_value`` / ``.side_effect`` keep working.
    async def _enrich(positions: list[Position]) -> list[Position]:
        from printer.brokers.kalshi.enrichment import enrich_contract_positions

        return await enrich_contract_positions(batch_market_fetcher(broker.get_market), positions)

    broker.enrich_positions.side_effect = _enrich
    return PredictionServerState(**base, broker=broker)


def _sample_event() -> Event:
    return Event(
        event_ticker="PRES-2024",
        title="2024 Presidential Election",
        category="politics",
        sub_title="Who will win?",
        mutually_exclusive=True,
    )


def _sample_market() -> MarketDetail:
    return MarketDetail(
        ticker="PRES-2024-DEM",
        event_ticker="PRES-2024",
        title="Democratic nominee wins",
        status=MarketStatus.ACTIVE,
        yes_bid=Decimal("0.45"),
        yes_ask=Decimal("0.47"),
        no_bid=Decimal("0.53"),
        no_ask=Decimal("0.55"),
        last_price=Decimal("0.46"),
        volume=10000,
        open_interest=5000,
        close_time=_NOW,
    )


def _sample_contract_order(
    *,
    filled_count: int = 0,
    taker_fill_cost: Decimal = Decimal("0"),
    status: ContractOrderStatus = ContractOrderStatus.RESTING,
) -> ContractOrder:
    return ContractOrder(
        order_id="kord-123",
        ticker="PRES-2024-DEM",
        action=ContractAction.BUY,
        side=ContractSide.YES,
        outcome_side=ContractSide.YES,
        type=ContractOrderType.LIMIT,
        status=status,
        yes_price=Decimal("0.45"),
        no_price=Decimal("0.55"),
        count=10,
        remaining_count=10 - filled_count,
        filled_count=filled_count,
        taker_fill_cost=taker_fill_cost,
        client_order_id="ptr-test-abc123",
        created_time=_NOW,
    )


# ── Market Data Tools ───────────────────────────────────────────────────────


class TestGetEvents:
    async def test_returns_events(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_events.return_value = ([_sample_event()], None)
        ctx = make_ctx(state)

        result = await get_events(series_ticker="KXPOLITICS", limit=10, ctx=ctx)
        assert len(result.events) == 1
        assert result.events[0].event_ticker == "PRES-2024"
        assert result.next_cursor is None
        state.broker.get_events.assert_called_once_with(
            series_ticker="KXPOLITICS", limit=10, cursor=None
        )


class TestGetEvent:
    async def test_returns_event(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_event.return_value = _sample_event()
        ctx = make_ctx(state)

        result = await get_event(event_ticker="PRES-2024", ctx=ctx)
        assert result.title == "2024 Presidential Election"


class TestGetMarkets:
    async def test_returns_markets(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_markets.return_value = ([_sample_market()], None)
        ctx = make_ctx(state)

        result = await get_markets(event_ticker="PRES-2024", limit=10, ctx=ctx)
        assert len(result.markets) == 1
        assert result.markets[0].ticker == "PRES-2024-DEM"
        assert result.next_cursor is None


class TestGetPredictionQuotes:
    async def test_reports_unmatched_tickers(self, tracking_store: TrackingStore) -> None:
        """Tickers the broker returns no market for land in not_found."""
        state = await _make_prediction_state(tracking_store)
        state.broker.get_markets.return_value = ([_sample_market()], None)
        ctx = make_ctx(state)

        result = await get_prediction_quotes(tickers="PRES-2024-DEM,KXFEDHIKE-26DEC31", ctx=ctx)
        assert [q.ticker for q in result.quotes] == ["PRES-2024-DEM"]
        assert result.not_found == ["KXFEDHIKE-26DEC31"]

    async def test_all_matched_means_empty_not_found(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_markets.return_value = ([_sample_market()], None)
        ctx = make_ctx(state)

        result = await get_prediction_quotes(tickers="PRES-2024-DEM", ctx=ctx)
        assert result.not_found == []


class TestGetMarket:
    async def test_returns_market(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_market.return_value = _sample_market()
        ctx = make_ctx(state)

        result = await get_market(ticker="PRES-2024-DEM", ctx=ctx)
        assert result.ticker == "PRES-2024-DEM"
        assert result.yes_bid == Decimal("0.45")

    async def test_fills_category_from_the_event(self, tracking_store: TrackingStore) -> None:
        """Kalshi's market payload has no category; the tool resolves it via the event."""
        state = await _make_prediction_state(tracking_store)
        state.broker.get_market.return_value = _sample_market()
        state.broker.resolve_category.return_value = "Politics"
        ctx = make_ctx(state)

        result = await get_market(ticker="PRES-2024-DEM", ctx=ctx)
        assert result.category == "Politics"
        state.broker.resolve_category.assert_awaited_once_with(_sample_market().event_ticker)

    async def test_category_lookup_failure_keeps_the_market(
        self, tracking_store: TrackingStore
    ) -> None:
        """Category is enrichment from a second request; its failure must not
        turn the primary market read into an error."""
        state = await _make_prediction_state(tracking_store)
        state.broker.get_market.return_value = _sample_market()
        state.broker.resolve_category.side_effect = KalshiAPIError(404, "not found")
        ctx = make_ctx(state)

        result = await get_market(ticker="PRES-2024-DEM", ctx=ctx)
        assert result.ticker == "PRES-2024-DEM"
        assert result.category == ""


class TestGetOrderbook:
    async def test_returns_orderbook(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_orderbook.return_value = Orderbook(
            ticker="PRES-2024-DEM",
            yes_bids=[(Decimal("0.45"), 100), (Decimal("0.44"), 200)],
            no_bids=[(Decimal("0.53"), 100)],
        )
        ctx = make_ctx(state)

        result = await get_orderbook(ticker="PRES-2024-DEM", ctx=ctx)
        assert result.ticker == "PRES-2024-DEM"
        assert len(result.yes_bids) == 2


class TestGetMarketHistory:
    async def test_returns_candles(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_candlesticks.return_value = [
            Candlestick(
                ticker="PRES-2024-DEM",
                end_period_ts=1700000000,
                open=Decimal("44"),
                high=Decimal("47"),
                low=Decimal("43"),
                close=Decimal("46"),
                volume=1000,
            )
        ]
        ctx = make_ctx(state)

        result = await get_market_history(
            series_ticker="KXPRES",
            ticker="PRES-2024-DEM",
            period="1d",
            limit=10,
            ctx=ctx,
        )
        assert len(result.candlesticks) == 1
        assert result.candlesticks[0].ticker == "PRES-2024-DEM"

    async def test_contract_book_tickers(self, tracking_store: TrackingStore) -> None:
        """A ':yes' book names its market; ':no' is refused, since candles are YES prices."""
        state = await _make_prediction_state(tracking_store)
        state.broker.get_candlesticks.return_value = []
        ctx = make_ctx(state)

        await get_market_history(series_ticker="KXPRES", ticker="PRES-2024-DEM:yes", ctx=ctx)
        with pytest.raises(ToolError, match="YES prices: pass PRES-2024-DEM"):
            await get_market_history(series_ticker="KXPRES", ticker="PRES-2024-DEM:no", ctx=ctx)

        state.broker.get_candlesticks.assert_awaited_once_with(
            "KXPRES", "PRES-2024-DEM", period_minutes=1440, limit=50
        )


class TestGetMarketTrades:
    async def test_returns_trades(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.get_trades.return_value = (
            [
                Trade(
                    trade_id="t-1",
                    ticker="PRES-2024-DEM",
                    taker_side=ContractSide.YES,
                    count=5,
                    yes_price=Decimal("0.45"),
                    no_price=Decimal("0.55"),
                    created_time=_NOW,
                )
            ],
            None,
        )
        ctx = make_ctx(state)

        result = await get_market_trades(ticker="PRES-2024-DEM", limit=10, ctx=ctx)
        assert len(result.trades) == 1
        assert result.trades[0].trade_id == "t-1"
        assert result.next_cursor is None


_CUTOFF_TS = str(int(KALSHI_CUTOFF.timestamp()))
_NOT_FOUND = {"error": {"code": "not_found", "message": "not found"}}


def _market_row(ticker: str, settled: str | None = None) -> dict[str, object]:
    row: dict[str, object] = {"ticker": ticker, "event_ticker": "KXSAMPLEGDP-25"}
    if settled:
        row |= {"status": "finalized", "result": "yes", "settlement_ts": settled}
    return row


def _page(key: str, rows: list[dict[str, object]], cursor: str = "") -> httpx.Response:
    return mock_response(json_data={key: rows, "cursor": cursor})


class TestKalshiArchive:
    """Settled markets and old trades past Kalshi's cutoff, read through the real adapter."""

    @staticmethod
    async def _state(
        tracking_store: TrackingStore, routes: dict[str, httpx.Response | list[httpx.Response]]
    ) -> tuple[PredictionServerState, KalshiRoutes]:
        state = await _make_prediction_state(tracking_store)
        kalshi = KalshiRoutes({"/historical/cutoff": kalshi_cutoff_response(), **routes})
        state.broker = kalshi_broker_over(kalshi)
        return state, kalshi

    async def test_get_market_reads_a_settled_market_from_the_archive(
        self, tracking_store: TrackingStore
    ) -> None:
        archived = {"market": _market_row("KXSAMPLEGDP-25-B3.1", "2026-02-20T14:37:50Z")}
        event = {"event": {"event_ticker": "KXSAMPLEGDP-25", "category": "Economics"}}
        state, kalshi = await self._state(
            tracking_store,
            {
                "/markets/KXSAMPLEGDP-25-B3.1": mock_response(404, _NOT_FOUND),
                "/historical/markets/KXSAMPLEGDP-25-B3.1": mock_response(json_data=archived),
                "/events/KXSAMPLEGDP-25": mock_response(json_data=event),
            },
        )

        result = await get_market(ticker="KXSAMPLEGDP-25-B3.1:yes", ctx=make_ctx(state))

        assert (result.ticker, result.result, result.category) == (
            "KXSAMPLEGDP-25-B3.1",
            "yes",
            "Economics",
        )
        assert kalshi.paths == [
            "/markets/KXSAMPLEGDP-25-B3.1",
            "/historical/markets/KXSAMPLEGDP-25-B3.1",
            "/events/KXSAMPLEGDP-25",
        ]
        assert "settlement_ts" not in result.model_dump_json()

    async def test_unknown_ticker_is_the_live_not_found(
        self, tracking_store: TrackingStore
    ) -> None:
        archive_404 = {"error": {"code": "failed_to_get_market_by_ticker:_not_found"}}
        state, _ = await self._state(
            tracking_store,
            {
                "/markets/NOPE": mock_response(404, _NOT_FOUND),
                "/historical/markets/NOPE": mock_response(404, archive_404),
            },
        )

        with pytest.raises(KalshiAPIError) as exc:
            await get_market(ticker="NOPE", ctx=make_ctx(state))

        assert (exc.value.status_code, exc.value.error_code()) == (404, "not_found")

    async def test_settled_listing_continues_into_the_archive(
        self, tracking_store: TrackingStore
    ) -> None:
        state, kalshi = await self._state(
            tracking_store,
            {
                "/markets": _page("markets", [_market_row("GDP-26", "2026-10-29T15:18:23Z")]),
                "/historical/markets": _page(
                    "markets", [_market_row("GDP-25", "2026-02-20T14:37:50Z")]
                ),
            },
        )

        result = await get_markets(
            series_ticker="KXSAMPLEGDP", status="settled", ctx=make_ctx(state)
        )

        assert [m.ticker for m in result.markets] == ["GDP-26", "GDP-25"]
        assert result.next_cursor is None
        assert kalshi.calls[1:] == [
            (
                "/markets",
                {
                    "limit": "50",
                    "series_ticker": "KXSAMPLEGDP",
                    "status": "settled",
                    "min_settled_ts": _CUTOFF_TS,
                },
            ),
            ("/historical/markets", {"limit": "49", "series_ticker": "KXSAMPLEGDP"}),
        ]

    async def test_a_market_both_tiers_hold_comes_back_once(
        self, tracking_store: TrackingStore
    ) -> None:
        """Both endpoints keep markets near the cutoff; each tier serves only its side of it."""
        state, _ = await self._state(
            tracking_store,
            {
                "/markets": _page(
                    "markets",
                    [
                        _market_row("OPEN"),
                        _market_row("AFTER", "2026-09-07T05:00:00Z"),
                        _market_row("BEFORE", "2026-09-06T23:58:00Z"),
                    ],
                ),
                "/historical/markets": _page(
                    "markets",
                    [
                        _market_row("AFTER", "2026-09-07T05:00:00Z"),
                        _market_row("BEFORE", "2026-09-06T23:58:00Z"),
                        _market_row("OLDER", "2026-02-20T14:37:50Z"),
                    ],
                ),
            },
        )

        result = await get_markets(event_ticker="KXSAMPLEGDP-25", ctx=make_ctx(state))

        assert [m.ticker for m in result.markets] == ["OPEN", "AFTER", "BEFORE", "OLDER"]

    async def test_get_market_shows_the_exchange_index(self, tracking_store: TrackingStore) -> None:
        market = {"market": _market_row("KXBTCD-T1") | {"exchange_index": 2}}
        event = {"event": {"event_ticker": "KXSAMPLEGDP-25", "category": "Crypto"}}
        state, _ = await self._state(
            tracking_store,
            {
                "/markets/KXBTCD-T1": mock_response(json_data=market),
                "/events/KXSAMPLEGDP-25": mock_response(json_data=event),
            },
        )

        result = await get_market(ticker="KXBTCD-T1", ctx=make_ctx(state))

        assert result.model_dump(mode="json")["exchange_index"] == 2

    async def test_get_markets_rows_show_the_exchange_index(
        self, tracking_store: TrackingStore
    ) -> None:
        live = _market_row("ON-2") | {"exchange_index": 2}
        archived = _market_row("ON-0", "2026-02-20T14:37:50Z") | {"exchange_index": 0}
        state, _ = await self._state(
            tracking_store,
            {
                "/markets": _page("markets", [live]),
                "/historical/markets": _page("markets", [archived]),
            },
        )

        result = await get_markets(event_ticker="KXSAMPLEGDP-25", ctx=make_ctx(state))

        dumped = result.model_dump(mode="json")["markets"]
        assert [(m["ticker"], m["exchange_index"]) for m in dumped] == [("ON-2", 2), ("ON-0", 0)]

    async def test_trade_pages_hand_over_to_the_archive(
        self, tracking_store: TrackingStore
    ) -> None:
        state, kalshi = await self._state(
            tracking_store,
            {
                "/markets/trades": [
                    _page(
                        "trades",
                        [
                            kalshi_trade_row("t5", "2026-11-04T05:00:00Z"),
                            kalshi_trade_row("t4", "2026-10-01T00:00:00Z"),
                        ],
                        cursor="L2",
                    ),
                    _page("trades", [kalshi_trade_row("t3", "2026-09-10T18:00:00Z")]),
                ],
                "/historical/trades": [
                    _page("trades", [kalshi_trade_row("t2", "2026-09-05T12:00:00Z")], cursor="H2"),
                    _page("trades", [kalshi_trade_row("t1", "2026-08-22T12:00:00Z")]),
                ],
            },
        )
        ctx = make_ctx(state)

        pages = [await get_market_trades(ticker="T", limit=2, ctx=ctx)]
        while cursor := pages[-1].next_cursor:
            pages.append(await get_market_trades(ticker="T", limit=2, cursor=cursor, ctx=ctx))

        assert [[t.trade_id for t in p.trades] for p in pages] == [
            ["t5", "t4"],
            ["t3", "t2"],
            ["t1"],
        ]
        assert [p.next_cursor for p in pages] == ["L2", "historical:H2", None]
        assert kalshi.calls == [
            ("/historical/cutoff", {}),
            ("/markets/trades", {"ticker": "T", "limit": "2", "min_ts": _CUTOFF_TS}),
            (
                "/markets/trades",
                {"ticker": "T", "limit": "2", "cursor": "L2", "min_ts": _CUTOFF_TS},
            ),
            ("/historical/trades", {"ticker": "T", "limit": "1", "max_ts": _CUTOFF_TS}),
            (
                "/historical/trades",
                {"ticker": "T", "limit": "2", "cursor": "H2", "max_ts": _CUTOFF_TS},
            ),
        ]

    @pytest.mark.parametrize(("archived", "next_cursor"), [([], None), (["t0"], "historical:")])
    async def test_full_last_live_page_promises_more_only_if_the_archive_has_it(
        self, tracking_store: TrackingStore, archived: list[str], next_cursor: str | None
    ) -> None:
        live = [
            kalshi_trade_row("t2", "2026-10-02T00:00:00Z"),
            kalshi_trade_row("t1", "2026-10-01T00:00:00Z"),
        ]
        old = [kalshi_trade_row(t, "2026-08-01T00:00:00Z") for t in archived]
        state, kalshi = await self._state(
            tracking_store,
            {"/markets/trades": _page("trades", live), "/historical/trades": _page("trades", old)},
        )

        result = await get_market_trades(ticker="T", limit=2, ctx=make_ctx(state))

        assert [t.trade_id for t in result.trades] == ["t2", "t1"]
        assert result.next_cursor == next_cursor
        assert kalshi.calls[-1] == (
            "/historical/trades",
            {"ticker": "T", "limit": "1", "max_ts": _CUTOFF_TS},
        )

    async def test_quotes_found_live_skip_the_archive(self, tracking_store: TrackingStore) -> None:
        state, kalshi = await self._state(
            tracking_store,
            {"/markets": _page("markets", [_market_row("A"), _market_row("B")])},
        )

        result = await get_prediction_quotes(tickers="A:yes, B,A:no", ctx=make_ctx(state))

        assert ([q.ticker for q in result.quotes], result.not_found) == (["A", "B"], [])
        assert kalshi.calls == [("/markets", {"limit": "50", "tickers": "A,B"})]

    async def test_ticker_lookups_need_no_cutoff(self, tracking_store: TrackingStore) -> None:
        """Only the tickers live lacks go to the archive, even with the cutoff endpoint down."""
        state, kalshi = await self._state(
            tracking_store,
            {
                "/historical/cutoff": mock_response(503, {}),
                "/markets": _page("markets", [_market_row("A")]),
                "/historical/markets": _page(
                    "markets", [_market_row("OLD", "2026-02-20T14:37:50Z")]
                ),
            },
        )

        result = await get_prediction_quotes(tickers="A,OLD:no", ctx=make_ctx(state))

        assert ([q.ticker for q in result.quotes], result.not_found) == (["A", "OLD"], [])
        assert kalshi.calls == [
            ("/markets", {"limit": "50", "tickers": "A,OLD"}),
            ("/historical/markets", {"limit": "1", "tickers": "OLD"}),
        ]

    @pytest.mark.parametrize("too_old", [False, True])
    @pytest.mark.parametrize(
        "failure",
        [
            mock_response(503, {}),
            mock_response(json_data={"unexpected": 1}),
            httpx.Response(200, text="<html>", request=httpx.Request("GET", "https://test")),
        ],
        ids=["unavailable", "malformed", "not-json"],
    )
    async def test_a_failed_cutoff_refresh_keeps_the_cached_one_until_too_old(
        self,
        tracking_store: TrackingStore,
        monkeypatch: pytest.MonkeyPatch,
        too_old: bool,
        failure: httpx.Response,
    ) -> None:
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        monkeypatch.setattr("printer.brokers.kalshi.broker._CUTOFF_TTL", timedelta(0))
        if too_old:
            monkeypatch.setattr("printer.brokers.kalshi.broker._MAX_CUTOFF_AGE", timedelta(0))
        live = _page("trades", [kalshi_trade_row("t1", "2026-10-01T00:00:00Z")], cursor="L2")
        state, kalshi = await self._state(
            tracking_store,
            {
                "/historical/cutoff": [kalshi_cutoff_response(), failure],
                "/markets/trades": live,
            },
        )
        ctx = make_ctx(state)
        await get_market_trades(ticker="T", ctx=ctx)

        if too_old:
            with pytest.raises((KalshiAPIError, ValueError)):
                await get_market_trades(ticker="T", ctx=ctx)
        else:
            result = await get_market_trades(ticker="T", ctx=ctx)
            assert [t.trade_id for t in result.trades] == ["t1"]
            assert kalshi.calls[-1] == (
                "/markets/trades",
                {"ticker": "T", "limit": "50", "min_ts": _CUTOFF_TS},
            )
        if not too_old:
            # A refresh with a usable cutoff in hand is one attempt, not a retry ladder.
            assert kalshi.paths.count("/historical/cutoff") == 2

    async def test_reads_that_reach_the_archive_fail_without_any_cutoff(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        state, kalshi = await self._state(
            tracking_store, {"/historical/cutoff": mock_response(503, {})}
        )

        ctx = make_ctx(state)

        for _ in range(3):
            with pytest.raises(KalshiAPIError) as exc:
                await get_market_trades(ticker="T", ctx=ctx)
            assert exc.value.status_code == 503

        # One retry ladder for the window: later callers get its failure without asking again.
        assert kalshi.paths == ["/historical/cutoff"] * MAX_ATTEMPTS

    async def test_callers_mid_refresh_never_take_a_cutoff_past_its_age(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        monkeypatch.setattr("printer.brokers.kalshi.broker._CUTOFF_TTL", timedelta(0))
        monkeypatch.setattr("printer.brokers.kalshi.broker._MAX_CUTOFF_AGE", timedelta(0))
        live = _page("trades", [kalshi_trade_row("t1", "2026-10-01T00:00:00Z")], cursor="L2")
        state, _ = await self._state(
            tracking_store,
            {
                "/historical/cutoff": [kalshi_cutoff_response(), mock_response(503, {})],
                "/markets/trades": live,
            },
        )
        ctx = make_ctx(state)
        await get_market_trades(ticker="T", ctx=ctx)
        broker = state.broker
        assert isinstance(broker, KalshiBroker)

        async with broker._cutoff_lock:  # a refresh in flight
            waiting = asyncio.create_task(get_market_trades(ticker="T", ctx=ctx))
            await asyncio.sleep(0.01)
            assert not waiting.done()
        with pytest.raises(KalshiAPIError):
            await waiting

    async def test_open_listing_stays_live(self, tracking_store: TrackingStore) -> None:
        state, kalshi = await self._state(
            tracking_store, {"/markets": _page("markets", [_market_row("A")])}
        )

        await get_markets(event_ticker="KXSAMPLEGDP-25", status="open", ctx=make_ctx(state))

        assert kalshi.paths == ["/markets"]


# ── Account Tools ──────────────────────────────────────────────────────────


class TestGetPositions:
    async def test_returns_empty_positions(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_positions(ctx=ctx)
        assert result.positions == []


class TestGetPosition:
    async def test_returns_position(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book
        # Record an order and fill so a position exists
        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-abc",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("kord-1", Decimal("10"), Decimal("0.45"))
        ctx = make_ctx(state)

        result = await get_prediction_position(ticker="PRES-2024-DEM", ctx=ctx)
        assert len(result.positions) == 1
        assert result.positions[0].symbol == "PRES-2024-DEM:yes"
        assert result.positions[0].qty == Decimal("10")

    async def test_not_found(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="No position"):
            await get_prediction_position(ticker="NONEXISTENT", ctx=ctx)


class TestGetPortfolio:
    async def test_returns_combined_view(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_exposure=Decimal("10000")),
        )
        ctx = make_ctx(state)

        result = await get_portfolio(ctx=ctx)
        assert result.account is not None
        assert result.account.strategy_name == "test-strategy"
        assert result.account.capital_allocation == Decimal("10000")
        assert result.positions is not None
        assert result.position_count == 0


# ── Trading Tools ──────────────────────────────────────────────────────────


class TestPlaceOrder:
    async def test_success_path(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        order = _sample_contract_order()
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        result = await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            tif="gtc",
            ctx=ctx,
        )
        assert result.order_id == "kord-123"
        assert result.status == ContractOrderStatus.RESTING
        state.broker.submit_order.assert_called_once()

    async def test_a_working_spread_is_named_in_the_refusal(
        self, tracking_store: TrackingStore
    ) -> None:
        """A session trading options too: its working spread's $600 max loss counts
        against a contract buy, and the reason says what frees it."""
        state = await _make_prediction_state(
            tracking_store, risk_limits=RiskLimits(max_exposure=Decimal("1000"))
        )
        for order_id, symbol, side, risk_price in (
            ("leg-long", "SPY270115C00600000", "buy", Decimal("300")),
            ("leg-short", "SPY270115C00605000", "sell", None),
        ):
            await tracking_store.record_session_order(
                order_id=order_id,
                client_order_id=f"ptr-{order_id}",
                session_id="test-session",
                strategy_name="test-strategy",
                symbol=symbol,
                side=side,
                qty=Decimal("2"),
                order_type="limit",
                order_class="mleg",
                status="accepted",
                spread_group_id="spread-1",
                risk_price=risk_price,
            )

        with pytest.raises(ToolError) as refused:
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=1000,
                yes_price=0.45,
                ctx=make_ctx(state),
            )
        assert str(refused.value) == (
            "Risk check failed: Total exposure $1050.00 would exceed max_exposure $1000.00 "
            "(includes $600.00 reserved for the max loss of your working spread orders "
            "— cancel any you no longer want, to free room)"
        )
        state.broker.submit_order.assert_not_called()

    async def test_risk_check_failure(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(blocked_symbols=["PRES-2024-DEM"]),
        )
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_invalid_order_params(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid order"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="invalid_action",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )

    async def test_broker_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.submit_order.side_effect = ConnectionError("Connection failed")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Connection failed"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )

    async def test_immediate_fill_updates_virtual_book(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        order = _sample_contract_order(
            filled_count=10, taker_fill_cost=Decimal("4.50"), status=ContractOrderStatus.EXECUTED
        )
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            ctx=ctx,
        )

        # Virtual book should have the position (composite symbol: ticker:side)
        pos = await state.virtual_book.get_position(state.session_id, "PRES-2024-DEM:yes")
        assert pos is not None
        assert pos.qty == Decimal("10")

    async def test_result_reports_avg_fill_price_per_held_contract(
        self, tracking_store: TrackingStore
    ) -> None:
        """A sell NO's fill cost is in YES dollars; avg_fill_price is per NO contract."""
        state = await _make_prediction_state(tracking_store)
        await state.virtual_book.record_order(
            "kord-open",
            "c0",
            state.session_id,
            "test-strategy",
            "PRES-2024-DEM:no",
            OrderSide.BUY,
            Decimal("10"),
        )
        await state.virtual_book.record_fill("kord-open", Decimal("10"), Decimal("0.60"))
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-sell",
            ticker="PRES-2024-DEM",
            action=ContractAction.SELL,
            side=ContractSide.NO,
            outcome_side=ContractSide.YES,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.13"),
            count=10,
            filled_count=10,
            taker_fill_cost=Decimal("1.30"),
        )
        ctx = make_ctx(state)

        result = await place_prediction_order(
            ticker="PRES-2024-DEM", action="sell", side="no", count=10, yes_price=0.13, ctx=ctx
        )

        assert result.avg_fill_price == Decimal("0.87")
        assert "outcome_side" not in result.model_dump()

    async def test_capped_ioc_sell_books_only_what_filled(
        self, tracking_store: TrackingStore
    ) -> None:
        """An IOC sell the exchange caps (reduce-only) books its fill and ends canceled."""
        state = await _make_prediction_state(tracking_store)
        await state.virtual_book.record_order(
            "kord-open",
            "c0",
            state.session_id,
            "test-strategy",
            "PRES-2024-DEM:no",
            OrderSide.BUY,
            Decimal("2"),
            status="executed",
        )
        await state.virtual_book.record_fill("kord-open", Decimal("2"), Decimal("0.60"))
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-sell",
            ticker="PRES-2024-DEM",
            action=ContractAction.SELL,
            side=ContractSide.NO,
            outcome_side=ContractSide.YES,
            status=ContractOrderStatus.CANCELED,
            yes_price=Decimal("0.30"),
            count=2,
            filled_count=1,
            taker_fill_cost=Decimal("0.30"),
        )

        result = await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="sell",
            side="no",
            count=2,
            yes_price=0.30,
            tif="ioc",
            ctx=make_ctx(state),
        )

        assert (result.status, result.filled_count) == (ContractOrderStatus.CANCELED, 1)
        pos = await state.virtual_book.get_position(state.session_id, "PRES-2024-DEM:no")
        assert pos is not None and pos.qty == Decimal("1")
        assert await tracking_store.get_pending_session_orders(state.session_id) == []

    async def test_placement_ioc_partial_records_canceled_after_its_fill(
        self, tracking_store: TrackingStore
    ) -> None:
        """An IOC buy the venue partly fills and cancels at placement is recorded
        canceled once its fill is booked, and never passes through a derived status."""
        state = await _make_prediction_state(tracking_store)
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-ioc",
            ticker="PRES-2024-DEM",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            status=ContractOrderStatus.CANCELED,
            yes_price=Decimal("0.30"),
            count=2,
            filled_count=1,
            taker_fill_cost=Decimal("0.30"),
        )

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=2,
            yes_price=0.30,
            tif="ioc",
            ctx=make_ctx(state),
        )

        row = await tracking_store.get_session_order("kord-ioc")
        assert row is not None
        assert (row.status, row.filled_qty) == ("canceled", Decimal("1"))
        cursor = await tracking_store._conn.execute(
            "SELECT status, filled_qty FROM order_versions WHERE order_id = 'kord-ioc' ORDER BY id"
        )
        # The working row as placed, then with its fill booked.
        assert [tuple(r) for r in await cursor.fetchall()] == [
            ("submitted", "0"),
            ("submitted", "1"),
        ]

    async def test_prediction_order_records_its_check_price(
        self, tracking_store: TrackingStore
    ) -> None:
        """An order records the YES-equivalent price it was checked at as
        risk_price, equal to its limit, a buy and a sell alike."""
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-no-buy",
            ticker="PRES-2024-DEM",
            action=ContractAction.BUY,
            side=ContractSide.NO,
            outcome_side=ContractSide.NO,
            status=ContractOrderStatus.RESTING,
            yes_price=Decimal("0.30"),
            count=10,
        )
        await place_prediction_order(
            ticker="PRES-2024-DEM", action="buy", side="no", count=10, yes_price=0.30, ctx=ctx
        )
        await state.virtual_book.record_order(
            "kord-held",
            "c0",
            state.session_id,
            "test-strategy",
            "PRES-2024-DEM:yes",
            OrderSide.BUY,
            Decimal("5"),
            status="executed",
        )
        await state.virtual_book.record_fill("kord-held", Decimal("5"), Decimal("0.60"))
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-sell",
            ticker="PRES-2024-DEM",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            status=ContractOrderStatus.RESTING,
            yes_price=Decimal("0.70"),
            count=5,
        )
        await place_prediction_order(
            ticker="PRES-2024-DEM", action="sell", side="yes", count=5, yes_price=0.70, ctx=ctx
        )

        cursor = await tracking_store._conn.execute(
            "SELECT order_id, limit_price, risk_price FROM orders "
            "WHERE order_id IN ('kord-no-buy', 'kord-sell') ORDER BY order_id"
        )
        assert [tuple(r) for r in await cursor.fetchall()] == [
            ("kord-no-buy", "0.3", "0.3"),
            ("kord-sell", "0.7", "0.7"),
        ]
        # The NO buy still reserves its complement: 10 x (1 - 0.30).
        assert await tracking_store.get_pending_buy_notional_by_symbol(state.session_id) == {
            "PRES-2024-DEM:no": Decimal("7.00")
        }

    async def test_buying_the_other_contract_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        """Kalshi nets a market's YES and NO, so a NO buy while holding YES would close the
        YES rather than open a NO position — refused before it reaches the exchange."""
        state = await _make_prediction_state(tracking_store)

        # Buy YES
        yes_order = ContractOrder(
            order_id="kord-yes",
            ticker="PRES-2024-DEM",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.45"),
            no_price=Decimal("0.55"),
            count=10,
            remaining_count=0,
            filled_count=10,
            taker_fill_cost=Decimal("4.50"),
            client_order_id="ptr-test-yes",
            created_time=_NOW,
        )
        state.broker.submit_order.return_value = yes_order
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            ctx=ctx,
        )

        state.broker.submit_order.reset_mock()

        with pytest.raises(ToolError, match="Cannot buy PRES-2024-DEM:no while holding 10"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="no",
                count=5,
                yes_price=0.55,
                ctx=ctx,
            )

        state.broker.submit_order.assert_not_awaited()
        positions = await state.virtual_book.get_positions(state.session_id)
        assert [(p.symbol, p.qty) for p in positions] == [("PRES-2024-DEM:yes", Decimal("10"))]

    async def test_buying_against_an_open_buy_of_the_other_contract_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        """Both filling would net out at the exchange, so an open buy counts like a
        holding — refused even with no risk limits configured."""
        state = await _make_prediction_state(tracking_store)
        state.broker.submit_order.return_value = _sample_contract_order()  # resting YES buy
        ctx = make_ctx(state)
        await place_prediction_order(
            ticker="PRES-2024-DEM", action="buy", side="yes", count=10, yes_price=0.45, ctx=ctx
        )
        state.broker.submit_order.reset_mock()

        with pytest.raises(ToolError, match="while a buy of PRES-2024-DEM:yes is open"):
            await place_prediction_order(
                ticker="PRES-2024-DEM", action="buy", side="no", count=5, yes_price=0.55, ctx=ctx
            )
        state.broker.submit_order.assert_not_awaited()

    async def test_no_cycle_id_skips_order_logging(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store, cycle_id=None)
        order = _sample_contract_order()
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        result = await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            ctx=ctx,
        )
        assert result.order_id == "kord-123"

    async def test_canceled_ioc_stored_as_canceled(self, tracking_store: TrackingStore) -> None:
        """IOC order immediately canceled by Kalshi stores 'canceled' status in DB."""
        state = await _make_prediction_state(tracking_store)
        order = _sample_contract_order(status=ContractOrderStatus.CANCELED)
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            tif="ioc",
            ctx=ctx,
        )

        db_order = await tracking_store.get_session_order("kord-123")
        assert db_order is not None
        assert db_order.status == "canceled"

    async def test_resting_order_stored_as_resting(self, tracking_store: TrackingStore) -> None:
        """GTC limit order returns 'resting' from Kalshi and is stored as such."""
        state = await _make_prediction_state(tracking_store)
        order = _sample_contract_order(status=ContractOrderStatus.RESTING)
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            tif="gtc",
            ctx=ctx,
        )

        db_order = await tracking_store.get_session_order("kord-123")
        assert db_order is not None
        assert db_order.status == "resting"

    async def test_executed_order_stored_as_terminal(self, tracking_store: TrackingStore) -> None:
        """Immediately executed order is stored with terminal status."""
        state = await _make_prediction_state(tracking_store)
        order = _sample_contract_order(
            filled_count=10, taker_fill_cost=Decimal("4.50"), status=ContractOrderStatus.EXECUTED
        )
        state.broker.submit_order.return_value = order
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-DEM",
            action="buy",
            side="yes",
            count=10,
            yes_price=0.45,
            ctx=ctx,
        )

        db_order = await tracking_store.get_session_order("kord-123")
        assert db_order is not None
        # Terminal — "executed" from broker or "filled" from fill recording
        assert db_order.status in ("executed", "filled")


def _stub_event_resolution(state: PredictionServerState, event: str = "PRES-2024") -> None:
    """Stub broker to return *event* as the event_ticker for any market ticker."""
    state.broker.resolve_event_ticker.return_value = event
    state.broker.resolve_event_tickers.side_effect = lambda tickers: dict.fromkeys(tickers, event)


class TestPlaceOrderPriceGrid:
    """The tool over the real Kalshi adapter, with only HTTP mocked."""

    @staticmethod
    async def _kalshi_state(
        tracking_store: TrackingStore, *responses: httpx.Response | Exception
    ) -> tuple[PredictionServerState, AsyncMock]:
        state = await _make_prediction_state(tracking_store)
        broker = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
        request = AsyncMock(side_effect=list(responses))
        broker._client._http.request = request  # type: ignore[method-assign]
        state.broker = broker
        return state, request

    async def test_sub_cent_price_is_sent_journaled_and_echoed_exactly(
        self, tracking_store: TrackingStore
    ) -> None:
        receipt = {"order_id": "k-1", "fill_count": "0.00", "remaining_count": "200.00"}
        state, request = await self._kalshi_state(tracking_store, mock_response(json_data=receipt))

        result = await place_prediction_order(
            ticker="KXSAMPLEGDP-26-B2.6",
            action="buy",
            side="no",
            count=200,
            yes_price=0.382,
            tif="gtc",
            ctx=make_ctx(state),
        )

        assert request.call_args.kwargs["json"]["price"] == "0.382"
        assert (result.yes_price, result.no_price) == (Decimal("0.382"), Decimal("0.618"))
        [journaled] = await tracking_store.get_pending_session_orders(state.session_id)
        assert journaled.limit_price == Decimal("0.382")

    async def test_price_past_kalshi_precision_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        state, request = await self._kalshi_state(tracking_store)

        with pytest.raises(ToolError, match="at most 4 decimal places"):
            await place_prediction_order(
                ticker="T",
                action="buy",
                side="yes",
                count=1,
                yes_price=0.84501,
                ctx=make_ctx(state),
            )
        request.assert_not_called()

    async def test_off_grid_rejection_names_the_market_grid(
        self, tracking_store: TrackingStore
    ) -> None:
        rejection = {"error": {"code": "invalid_price", "message": "invalid price"}}
        market = {
            "market": {
                "ticker": "T",
                "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}],
            }
        }
        state, _ = await self._kalshi_state(
            tracking_store, mock_response(400, rejection), mock_response(json_data=market)
        )

        with pytest.raises(ToolError) as exc:
            await place_prediction_order(
                ticker="T", action="buy", side="yes", count=1, yes_price=0.845, ctx=make_ctx(state)
            )
        assert str(exc.value).endswith(
            "yes_price 0.845 is off this market's price grid ($0.01 steps there); "
            "nearest valid: 0.84 or 0.85"
        )

    async def test_unreadable_grid_keeps_kalshis_own_rejection(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The grid hint is optional: a failed read never stands in for the order's rejection."""
        monkeypatch.setattr("printer.support.retry.asyncio.sleep", AsyncMock())
        rejection = {"error": {"code": "invalid_price", "message": "invalid price"}}
        state, _ = await self._kalshi_state(
            tracking_store, mock_response(400, rejection), *[httpx.ConnectError("down")] * 3
        )

        with pytest.raises(ToolError) as exc:
            await place_prediction_order(
                ticker="T", action="buy", side="yes", count=1, yes_price=0.845, ctx=make_ctx(state)
            )
        assert str(exc.value) == (
            'Order submission failed: HTTP 400: {"error":{"code":"invalid_price",'
            '"message":"invalid price"}}'
        )

    @pytest.mark.parametrize("status", [500, 502, 503, 504])
    async def test_server_error_is_an_unknown_outcome(
        self, tracking_store: TrackingStore, status: int
    ) -> None:
        """A 5xx isn't retried (the order may have been accepted), and the agent hears so."""
        body = {"error": {"code": "internal_server_error", "message": "internal error"}}
        state, request = await self._kalshi_state(tracking_store, mock_response(status, body))

        with pytest.raises(ToolError) as exc:
            await place_prediction_order(
                ticker="T", action="buy", side="yes", count=1, yes_price=0.5, ctx=make_ctx(state)
            )
        assert request.call_count == 1
        assert str(exc.value).startswith(
            f"Order outcome unknown: the broker returned a server error (HTTP {status}), so "
            "the order may be live."
        )

    async def test_4xx_is_a_rejection(self, tracking_store: TrackingStore) -> None:
        rejection = {"error": {"code": "insufficient_balance", "message": "insufficient balance"}}
        state, _ = await self._kalshi_state(tracking_store, mock_response(400, rejection))

        with pytest.raises(ToolError) as exc:
            await place_prediction_order(
                ticker="T", action="buy", side="yes", count=1, yes_price=0.5, ctx=make_ctx(state)
            )
        assert str(exc.value) == (
            'Order submission failed: HTTP 400: {"error":{"code":"insufficient_balance",'
            '"message":"insufficient balance"}}'
        )

    async def test_cancel_tool_routes_by_the_orders_market(
        self, tracking_store: TrackingStore
    ) -> None:
        receipt = {"order_id": "kord-1", "reduced_by": "5.00", "ts_ms": 1}
        state, request = await self._kalshi_state(tracking_store, mock_response(json_data=receipt))
        await state.virtual_book.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="KXT-1:no",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

        result = await cancel_order(order_id="kord-1", ctx=make_ctx(state))

        assert result.status == "canceled"
        method, url = request.call_args.args[:2]
        assert (method, url.rsplit("/", 1)[1]) == ("DELETE", "kord-1")
        assert request.call_args.kwargs["params"] == {"market_ticker": "KXT-1"}


class TestPlaceOrderEventExposure:
    """Event-exposure cap behavior at the place_prediction_order level."""

    async def test_resolve_failure_raises_tool_error(self, tracking_store: TrackingStore) -> None:
        """If the broker can't resolve event_ticker for the new order, fail closed."""
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_event_exposure=Decimal("100")),
        )
        state.broker.resolve_event_ticker.side_effect = ConnectionError("kalshi 503")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Cannot verify event exposure"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_resolve_404_reports_unknown_ticker(self, tracking_store: TrackingStore) -> None:
        """A 404 on the metadata resolve means the ticker doesn't exist — say so
        instead of suggesting a retry."""
        from printer.brokers.kalshi.client import KalshiAPIError

        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_event_exposure=Decimal("100")),
        )
        state.broker.resolve_event_ticker.side_effect = KalshiAPIError(404, "not found")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="not found at the broker"):
            await place_prediction_order(
                ticker="KXFEDHIKE-26DEC31",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_caps_concurrent_same_event_orders(self, tracking_store: TrackingStore) -> None:
        """Two concurrent placements on different markets in the same event:
        the per-session lock serializes them, the second sees the first's
        position and is rejected by the cap.
        """
        import asyncio as _asyncio

        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_event_exposure=Decimal("5")),
        )

        # Both markets share event "PRES-2024"
        _stub_event_resolution(state)

        # Each broker submit returns an immediately-filled order so the
        # position lands in vbook before the lock releases.
        order_a = ContractOrder(
            order_id="kord-A",
            ticker="PRES-2024-A",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.40"),
            no_price=Decimal("0.60"),
            count=10,
            remaining_count=0,
            filled_count=10,
            taker_fill_cost=Decimal("4.00"),  # 10 * 0.40 = $4
            client_order_id="ptr-test-a",
            created_time=_NOW,
        )
        order_b = ContractOrder(
            order_id="kord-B",
            ticker="PRES-2024-B",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.40"),
            no_price=Decimal("0.60"),
            count=10,
            remaining_count=0,
            filled_count=10,
            taker_fill_cost=Decimal("4.00"),
            client_order_id="ptr-test-b",
            created_time=_NOW,
        )
        # Submit returns A then B — but only one should actually be submitted.
        state.broker.submit_order.side_effect = [order_a, order_b]
        ctx = make_ctx(state)

        async def _place(ticker: str) -> ContractOrder | Exception:
            try:
                return await place_prediction_order(
                    ticker=ticker,
                    action="buy",
                    side="yes",
                    count=10,
                    yes_price=0.40,
                    ctx=ctx,
                )
            except ToolError as e:
                return e

        results = await _asyncio.gather(
            _place("PRES-2024-A"),
            _place("PRES-2024-B"),
            return_exceptions=False,
        )

        # Exactly one should have succeeded; the other should be a ToolError
        # mentioning event_exposure.
        successes = [r for r in results if isinstance(r, ContractOrder)]
        failures = [r for r in results if isinstance(r, ToolError)]
        assert len(successes) == 1
        assert len(failures) == 1
        assert "Event PRES-2024" in str(failures[0])
        # Broker only submitted once (the other was blocked at risk).
        assert state.broker.submit_order.await_count == 1

    async def test_caps_resting_limit_buys_with_no_prior_position(
        self, tracking_store: TrackingStore
    ) -> None:
        """Resting (unfilled) buys count toward the cap *before* any sibling fills.

        Regression for the bypass where pending notional was derived from the
        positions table — empty until something filled, so stacked GTC limits
        on sibling tickers walked right through the cap.
        """
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_event_exposure=Decimal("40")),
        )
        _stub_event_resolution(state)

        # First order: resting (no fill yet). Position list stays empty.
        resting_a = ContractOrder(
            order_id="kord-A",
            ticker="PRES-2024-A",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.RESTING,
            yes_price=Decimal("0.30"),
            no_price=Decimal("0.70"),
            count=100,
            remaining_count=100,
            filled_count=0,
            taker_fill_cost=Decimal("0"),
            client_order_id="ptr-test-a",
            created_time=_NOW,
        )
        state.broker.submit_order.return_value = resting_a
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-A",
            action="buy",
            side="yes",
            count=100,
            yes_price=0.30,
            ctx=ctx,
        )
        # First order rests in vbook; no virtual position yet.
        assert await state.virtual_book.get_position(state.session_id, "PRES-2024-A:yes") is None
        pending = await state.tracker.get_pending_buy_notional_by_symbol(state.session_id)
        assert pending == {"PRES-2024-A:yes": Decimal("30")}

        # Second order on a sibling — combined committed capital is $60,
        # exceeds the $40 cap. The cap must reject even though no position exists.
        with pytest.raises(ToolError, match="Event PRES-2024"):
            await place_prediction_order(
                ticker="PRES-2024-B",
                action="buy",
                side="yes",
                count=100,
                yes_price=0.30,
                ctx=ctx,
            )
        # First submit happened; second was blocked at risk before submit.
        assert state.broker.submit_order.await_count == 1

    async def test_caps_partial_fill_plus_remaining_pending(
        self, tracking_store: TrackingStore
    ) -> None:
        """A half-filled prior order contributes both filled cost basis and
        remaining pending notional to the cap.
        """
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_event_exposure=Decimal("40")),
        )
        _stub_event_resolution(state)

        # First order: half-filled at $0.30. Filled cost basis = $15, pending notional = $15.
        partial = ContractOrder(
            order_id="kord-A",
            ticker="PRES-2024-A",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.RESTING,
            yes_price=Decimal("0.30"),
            no_price=Decimal("0.70"),
            count=100,
            remaining_count=50,
            filled_count=50,
            taker_fill_cost=Decimal("15"),
            client_order_id="ptr-test-a",
            created_time=_NOW,
        )
        state.broker.submit_order.return_value = partial
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="PRES-2024-A",
            action="buy",
            side="yes",
            count=100,
            yes_price=0.30,
            ctx=ctx,
        )

        # Filled $15 + pending $15 = $30. New $20 order would push to $50 > $40 cap.
        with pytest.raises(ToolError, match="Event PRES-2024"):
            await place_prediction_order(
                ticker="PRES-2024-B",
                action="buy",
                side="yes",
                count=100,
                yes_price=0.20,
                ctx=ctx,
            )
        assert state.broker.submit_order.await_count == 1


class TestPlaceOrderSeriesGating:
    """Series allow/block enforcement at the place_prediction_order level."""

    async def test_resolve_failure_raises_tool_error(self, tracking_store: TrackingStore) -> None:
        """When a series list is configured and series resolve fails, fail closed."""
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(allowed_series=["KXBTC"]),
        )
        state.broker.resolve_series_ticker.side_effect = ConnectionError("kalshi 503")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Cannot verify series"):
            await place_prediction_order(
                ticker="KXBTC-26MAY18",
                action="buy",
                side="yes",
                count=1,
                yes_price=0.45,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_sell_skips_series_resolve(self, tracking_store: TrackingStore) -> None:
        """Sells are exempt from series gating — the broker resolve is never called."""
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(allowed_series=["KXBTC"]),
        )
        vbook = state.virtual_book
        # Seed a YES position so the sell_qty check passes.
        await vbook.record_order(
            order_id="prev-1",
            client_order_id="ptr-prev-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="KXOTHER-X:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )
        await vbook.record_fill("prev-1", Decimal("5"), Decimal("0.30"))
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-1",
            ticker="KXOTHER-X",
            action=ContractAction.SELL,
            side=ContractSide.YES,
            outcome_side=ContractSide.NO,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.50"),
            no_price=Decimal("0.50"),
            count=1,
            remaining_count=0,
            filled_count=1,
            taker_fill_cost=Decimal("0.50"),
            client_order_id="any",
            created_time=_NOW,
        )
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="KXOTHER-X",
            action="sell",
            side="yes",
            count=1,
            yes_price=0.50,
            ctx=ctx,
        )
        state.broker.resolve_series_ticker.assert_not_called()

    async def test_no_list_skips_series_resolve(self, tracking_store: TrackingStore) -> None:
        """No series list configured → no broker call at all."""
        state = await _make_prediction_state(tracking_store)
        state.broker.submit_order.return_value = ContractOrder(
            order_id="kord-1",
            ticker="KXANY-X",
            action=ContractAction.BUY,
            side=ContractSide.YES,
            outcome_side=ContractSide.YES,
            type=ContractOrderType.LIMIT,
            status=ContractOrderStatus.EXECUTED,
            yes_price=Decimal("0.30"),
            no_price=Decimal("0.70"),
            count=1,
            remaining_count=0,
            filled_count=1,
            taker_fill_cost=Decimal("0.30"),
            client_order_id="any",
            created_time=_NOW,
        )
        ctx = make_ctx(state)

        await place_prediction_order(
            ticker="KXANY-X",
            action="buy",
            side="yes",
            count=1,
            yes_price=0.30,
            ctx=ctx,
        )
        state.broker.resolve_series_ticker.assert_not_called()


class TestGetOrders:
    async def test_returns_empty_when_no_orders(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        result = await get_orders(ctx=ctx)
        assert result.orders == []
        assert result.total == 0

    async def test_returns_strategy_orders(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        # Record an order in the virtual book
        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

        ctx = make_ctx(state)

        result = await get_orders(ctx=ctx)
        assert len(result.orders) == 1
        assert result.orders[0].symbol == "PRES-2024-DEM:yes"
        assert result.total == 1


class TestGetOrder:
    async def test_owned_order_returns_successfully(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

        ctx = make_ctx(state)

        result = await get_order(order_id="kord-1", ctx=ctx)
        assert result.order_id == "kord-1"
        assert result.symbol == "PRES-2024-DEM:yes"

    async def test_unowned_order_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="none of your orders has id"):
            await get_order(order_id="kord-other", ctx=ctx)


class TestCancelOrder:
    async def test_success(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

        state.broker.cancel_order.return_value = Decimal("5")
        ctx = make_ctx(state)

        result = await cancel_order(order_id="kord-1", ctx=ctx)
        assert result.status == "canceled"

    async def test_rejects_other_strategy_order(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="none of your orders has id"):
            await cancel_order(order_id="kord-other", ctx=ctx)

    async def test_failure_returns_error(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

        state.broker.cancel_order.side_effect = ConnectionError("Cancel failed")
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Failed to cancel"):
            await cancel_order(order_id="kord-1", ctx=ctx)


class TestConfirmedCancel:
    """Kalshi confirms a cancel in its receipt; reads lag it, so the receipt settles it."""

    async def _order(self, state: PredictionServerState) -> None:
        await state.virtual_book.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:no",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )

    async def test_confirmed_cancel_is_final_without_a_read(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = Decimal("5")

        result = await cancel_order(order_id="kord-1", ctx=make_ctx(state))

        assert (result.status, result.warning) == ("canceled", None)
        state.broker.cancel_order.assert_awaited_once_with("kord-1", symbol="PRES-2024-DEM:no")
        state.broker.get_order.assert_not_awaited()
        assert await tracking_store.get_pending_session_orders(state.session_id) == []

    async def test_fill_before_the_cancel_is_reported_and_left_for_reconcile(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = Decimal("3")

        result = await cancel_order(order_id="kord-1", ctx=make_ctx(state))

        assert result.status == "canceled"
        assert result.warning == (
            "2 of 5 filled before the cancel landed — that fill stands and posts to your "
            "position shortly."
        )
        pending = await tracking_store.get_pending_session_orders(state.session_id)
        assert [o.order_id for o in pending] == ["kord-1"]

    async def test_unconfirmed_cancel_reads_the_order_back(
        self, tracking_store: TrackingStore
    ) -> None:
        """Nothing canceled (or already gone): the read-back says how it ended."""
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = None
        state.broker.get_order.return_value = ContractOrder(
            order_id="kord-1",
            status=ContractOrderStatus.EXECUTED,
            count=5,
            filled_count=5,
            outcome_side=ContractSide.NO,
            taker_fill_cost=Decimal("2.60"),
        )

        with pytest.raises(ToolError, match="already filled"):
            await cancel_order(order_id="kord-1", ctx=make_ctx(state))

    async def test_failed_read_back_leaves_the_order_for_reconciliation(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = None
        state.broker.get_order.side_effect = ConnectionError("replica down")

        result = await cancel_order(order_id="kord-1", ctx=make_ctx(state))

        assert result.warning is not None and "not finalized" in result.warning
        pending = await tracking_store.get_pending_session_orders(state.session_id)
        assert [o.order_id for o in pending] == ["kord-1"]

    async def test_cancel_all_reports_a_fill_that_beat_the_cancel(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = Decimal("3")

        result = await cancel_all_orders(ctx=make_ctx(state))

        assert (result.status, result.count, result.filled_order_ids) == ("partial", 0, ["kord-1"])

    async def test_cancel_all_counts_confirmed_cancels(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        await self._order(state)
        state.broker.cancel_order.return_value = Decimal("5")

        result = await cancel_all_orders(ctx=make_ctx(state))

        assert (result.status, result.count) == ("canceled", 1)


class TestCancelAllOrders:
    async def test_cancels_strategy_orders(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        for i in range(3):
            await vbook.record_order(
                order_id=f"kord-{i}",
                client_order_id=f"ptr-test-strategy-{i}",
                session_id=state.session_id,
                strategy_name="test-strategy",
                symbol="PRES-2024-DEM:yes",
                side=OrderSide.BUY,
                qty=Decimal("5"),
            )

        state.broker.cancel_order.return_value = Decimal("5")
        ctx = make_ctx(state)

        result = await cancel_all_orders(ctx=ctx)
        assert result.status == "canceled"
        assert result.count == 3

    async def test_no_orders_returns_zero(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        result = await cancel_all_orders(ctx=ctx)
        assert result.count == 0


# ── Read-only mode ──────────────────────────────────────────────────────────


class TestReadOnlyMode:
    async def test_place_order_blocked(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store, read_only=True)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="read-only"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.45,
                ctx=ctx,
            )

    async def test_cancel_order_blocked(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store, read_only=True)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="read-only"):
            await cancel_order(order_id="kord-1", ctx=ctx)

    async def test_cancel_all_orders_blocked(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store, read_only=True)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="read-only"):
            await cancel_all_orders(ctx=ctx)

    async def test_read_tools_still_work(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store, read_only=True)
        state.broker.get_events.return_value = ([_sample_event()], None)
        ctx = make_ctx(state)

        result = await get_events(ctx=ctx)
        assert len(result.events) == 1


# ── Common tools ─────────────────────────────────────────────────────────────


class TestCommonToolsRegistered:
    async def test_save_and_get_notes(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        await save_note(key="thesis", content="Markets are efficient", ctx=ctx)
        result = await get_notes(ctx=ctx)
        assert len(result.notes) == 1
        assert result.notes[0].key == "thesis"

    async def test_delete_note(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        await save_note(key="thesis", content="Markets are efficient", ctx=ctx)
        result = await delete_note(key="thesis", ctx=ctx)
        assert result.status == "deleted"


# ── Risk enforcement ────────────────────────────────────────────────────────


class TestRiskAlwaysEnforced:
    async def test_blocked_symbol_always_rejected(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(blocked_symbols=["PRES-2024-DEM"]),
        )
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Risk check failed"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=1,
                yes_price=0.50,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()

    async def test_max_order_value_enforced(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(
            tracking_store,
            risk_limits=RiskLimits(max_order_value=Decimal("1.00")),
        )
        ctx = make_ctx(state)

        # 10 contracts at $0.50 = $5.00, exceeds $1.00 limit
        with pytest.raises(ToolError, match="Risk check failed"):
            await place_prediction_order(
                ticker="PRES-2024-DEM",
                action="buy",
                side="yes",
                count=10,
                yes_price=0.50,
                ctx=ctx,
            )
        state.broker.submit_order.assert_not_called()


# ── Price enrichment ─────────────────────────────────────────────────────────


class TestPriceEnrichment:
    async def test_positions_enriched_with_current_prices(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        # Create a YES position at $0.45
        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("kord-1", Decimal("10"), Decimal("0.45"))

        # Mock get_market to return current prices (yes_bid=$0.60)
        state.broker.get_market.return_value = Market(
            ticker="PRES-2024-DEM",
            event_ticker="PRES-2024",
            title="Test",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.60"),
            yes_ask=Decimal("0.65"),
            no_bid=Decimal("0.35"),
            no_ask=Decimal("0.40"),
            last_price=Decimal("0.62"),
            volume=1000,
            open_interest=500,
        )
        ctx = make_ctx(state)

        result = await get_positions(ctx=ctx)
        assert len(result.positions) == 1
        pos = result.positions[0]
        # current_price = yes_bid = 0.60
        assert pos.current_price == Decimal("0.6")
        # market_value = 10 * 0.60 = 6.00
        assert pos.market_value == Decimal("6")
        # unrealized = 6.00 - 4.50 = 1.50
        assert pos.unrealized_pnl == Decimal("1.5")

    async def test_enrichment_failure_returns_unenriched(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("5"),
        )
        await vbook.record_fill("kord-1", Decimal("5"), Decimal("0.50"))

        # Make market fetch fail
        state.broker.get_market.side_effect = ConnectionError("timeout")
        ctx = make_ctx(state)

        result = await get_positions(ctx=ctx)
        assert len(result.positions) == 1
        # Unenriched: current_price should be None
        assert result.positions[0].current_price is None

    async def test_account_includes_unrealized_pnl(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:yes",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("kord-1", Decimal("10"), Decimal("0.40"))

        state.broker.get_market.return_value = Market(
            ticker="PRES-2024-DEM",
            event_ticker="PRES-2024",
            title="Test",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.55"),
            yes_ask=Decimal("0.60"),
            no_bid=Decimal("0.40"),
            no_ask=Decimal("0.45"),
            last_price=Decimal("0.57"),
            volume=1000,
            open_interest=500,
        )
        ctx = make_ctx(state)

        result = await get_portfolio(ctx=ctx)
        # cost_basis = 10 * 0.40 = $4.00, market_value = 10 * 0.55 = $5.50
        # unrealized_pnl = $1.50
        assert result.account.unrealized_pnl == Decimal("1.5")

    async def test_no_side_enrichment(self, tracking_store: TrackingStore) -> None:
        """NO positions use no_bid for enrichment."""
        state = await _make_prediction_state(tracking_store)
        vbook = state.virtual_book

        await vbook.record_order(
            order_id="kord-1",
            client_order_id="ptr-test-strategy-1",
            session_id=state.session_id,
            strategy_name="test-strategy",
            symbol="PRES-2024-DEM:no",
            side=OrderSide.BUY,
            qty=Decimal("10"),
        )
        await vbook.record_fill("kord-1", Decimal("10"), Decimal("0.55"))

        state.broker.get_market.return_value = Market(
            ticker="PRES-2024-DEM",
            event_ticker="PRES-2024",
            title="Test",
            status=MarketStatus.ACTIVE,
            yes_bid=Decimal("0.40"),
            yes_ask=Decimal("0.45"),
            no_bid=Decimal("0.55"),
            no_ask=Decimal("0.60"),
            last_price=Decimal("0.42"),
            volume=1000,
            open_interest=500,
        )
        ctx = make_ctx(state)

        result = await get_positions(ctx=ctx)
        assert len(result.positions) == 1
        # current_price = no_bid = 0.55
        assert result.positions[0].current_price == Decimal("0.55")


# ── Series & Settlements tool tests ────────────────────────────────────────


class TestGetSeries:
    async def test_returns_series(self, tracking_store: TrackingStore) -> None:
        from printer.trading.prediction import Series

        state = await _make_prediction_state(tracking_store)
        mock_series = Series(
            ticker="KXBTC",
            title="Bitcoin Daily",
            frequency="daily",
            category="crypto",
        )
        state.broker.get_series = AsyncMock(return_value=mock_series)
        ctx = make_ctx(state)
        result = await get_series("KXBTC", ctx=ctx)
        assert result.ticker == "KXBTC"
        assert result.title == "Bitcoin Daily"
        state.broker.get_series.assert_awaited_once_with("KXBTC")


class TestGetSettlements:
    async def test_returns_session_settlements(self, tracking_store: TrackingStore) -> None:
        """get_settlements returns settlements from the local DB, scoped to session."""
        state = await _make_prediction_state(tracking_store)
        # Create a position and settle it
        await seed_position(tracking_store, "test-session", "PRES-2024-DEM:yes", "10", "0.50", "0")
        vbook = tracking_store.virtual_book
        await vbook.record_settlement(
            "test-session", "PRES-2024-DEM:yes", Decimal("1"), market_result=MarketResult.YES
        )
        ctx = make_ctx(state)
        result = await get_settlements(ctx=ctx)
        assert len(result.settlements) == 1
        assert result.settlements[0].symbol == "PRES-2024-DEM:yes"
        assert result.settlements[0].market_result == "yes"
        assert result.settlements[0].pnl == Decimal("5")
        assert result.total == 1
        assert result.offset == 0
        assert result.has_more is False

    async def test_filter_by_symbol(self, tracking_store: TrackingStore) -> None:
        """get_settlements filters by symbol in SQL."""
        state = await _make_prediction_state(tracking_store)
        vbook = tracking_store.virtual_book
        for sym, price in [("A:yes", "0.50"), ("B:yes", "0.60"), ("C:yes", "0.70")]:
            await seed_position(tracking_store, "test-session", sym, "10", price, "0")
            await vbook.record_settlement("test-session", sym, Decimal("1"))
        ctx = make_ctx(state)
        result = await get_settlements(symbol="A:yes", ctx=ctx)
        assert len(result.settlements) == 1
        assert result.settlements[0].symbol == "A:yes"
        assert result.total == 1

        several = await get_settlements(symbol="A:yes, C:yes", ctx=ctx)
        assert {s.symbol for s in several.settlements} == {"A:yes", "C:yes"}
        assert several.total == 2

    async def test_pagination(self, tracking_store: TrackingStore) -> None:
        """get_settlements supports offset-based pagination."""
        state = await _make_prediction_state(tracking_store)
        vbook = tracking_store.virtual_book
        for sym in ["A:yes", "B:yes", "C:yes"]:
            await seed_position(tracking_store, "test-session", sym, "10", "0.50", "0")
            await vbook.record_settlement("test-session", sym, Decimal("1"))
        ctx = make_ctx(state)

        page1 = await get_settlements(limit=2, ctx=ctx)
        assert len(page1.settlements) == 2
        assert page1.total == 3
        assert page1.has_more is True

        page2 = await get_settlements(limit=2, offset=2, ctx=ctx)
        assert len(page2.settlements) == 1
        assert page2.has_more is False


# ── Search & Discovery Tools ──────────────────────────────────────────────


def _make_market(
    ticker: str,
    title: str,
    volume: int = 1000,
    status: MarketStatus = MarketStatus.ACTIVE,
    close_time: datetime | None = None,
    yes_bid: Decimal = Decimal("0.45"),
    yes_ask: Decimal = Decimal("0.47"),
    event_ticker: str = "",
) -> Market:
    """Create a Market with only the fields search_markets cares about."""
    return Market(
        ticker=ticker,
        event_ticker=event_ticker or f"EVT-{ticker}",
        title=title,
        status=status,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        volume=volume,
        open_interest=500,
        close_time=close_time,
    )


def _scan(*pages: list[Market], more: bool = False) -> MagicMock:
    """A ``scan_open_markets`` fake yielding ``pages``; the last one reports ``more``."""

    async def scan(**_: object) -> AsyncGenerator[tuple[list[Market], bool]]:
        for i, page in enumerate(pages, 1):
            yield page, i < len(pages) or more

    return MagicMock(side_effect=scan)


def _real_kalshi(state: PredictionServerState) -> AsyncMock:
    """Put a real KalshiBroker in ``state`` over a mocked HTTP client, and return the client."""
    broker = KalshiBroker(make_kalshi_settings(kalshi_private_key=kalshi_test_pem()))
    broker._client = AsyncMock()  # type: ignore[assignment]
    state.broker = broker
    return broker._client  # type: ignore[return-value]


def _v1_search(state: PredictionServerState, series: list[dict[str, object]]) -> None:
    """Answer ``state``'s text searches with the open markets of v1 search rows ``series``."""
    state.broker.search_markets = AsyncMock(return_value=_search_matches(series))


def _v1_series(series: str, event: str, category: str, *tickers: str) -> dict[str, object]:
    """A v1 search series dict with open markets ``tickers``."""
    return {
        "series_ticker": series,
        "event_ticker": event,
        "event_title": event,
        "category": category,
        "markets": [
            {
                "ticker": t,
                "yes_bid_dollars": "0.40",
                "yes_ask_dollars": "0.42",
                "volume": 100,
                "close_ts": "2099-12-31T00:00:00Z",
            }
            for t in tickers
        ],
    }


class TestSearchMarkets:
    async def test_keyword_filter(self, tracking_store: TrackingStore) -> None:
        """Text queries use v1 fuzzy search endpoint."""
        state = await _make_prediction_state(tracking_store)
        _v1_search(
            state,
            [
                {
                    "series_ticker": "KXBTC1",
                    "event_ticker": "KXBTC1-26MAR",
                    "event_title": "Bitcoin price this month?",
                    "markets": [
                        {
                            "ticker": "BTC-1",
                            "yes_subtitle": "Above 100k",
                            "yes_bid_dollars": "0.45",
                            "yes_ask_dollars": "0.47",
                            "volume": 500,
                            "close_ts": "2099-12-31T00:00:00Z",
                        },
                        {
                            "ticker": "BTC-2",
                            "yes_subtitle": "Above 90k",
                            "yes_bid_dollars": "0.70",
                            "yes_ask_dollars": "0.72",
                            "volume": 9000,
                            "close_ts": "2099-12-31T00:00:00Z",
                        },
                    ],
                },
            ],
        )
        ctx = make_ctx(state)

        result = await search_markets(query="bitcoin", ctx=ctx)
        assert len(result.markets) == 2
        assert result.query == "bitcoin"
        assert result.total_fetched == 2
        # Preserves API relevance order (not re-sorted by volume)
        assert result.markets[0].ticker == "BTC-1"
        assert result.markets[1].ticker == "BTC-2"
        # v1 counts both sides of each trade — halved to match the v2 path
        assert result.markets[0].volume == 250
        assert result.markets[1].volume == 4500
        # Title constructed from event_title + yes_subtitle
        assert "Above 100k" in result.markets[0].title
        # v1 search called, not v2 get_markets
        state.broker.search_markets.assert_called_once_with("bitcoin")
        state.broker.get_markets.assert_not_called()
        state.broker.scan_open_markets.assert_not_called()

    async def test_keyword_results_carry_series_category(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        _v1_search(
            state,
            [
                {
                    "series_ticker": "KXBILLS",
                    "event_ticker": "KXBILLS-NIL",
                    "event_title": "NIL bill signed?",
                    "category": "Politics",
                    "markets": [
                        {
                            "ticker": "KXBILLS-NIL",
                            "yes_bid_dollars": "0.30",
                            "yes_ask_dollars": "0.34",
                            "volume": 100,
                            "close_ts": "2099-12-31T00:00:00Z",
                        }
                    ],
                }
            ],
        )
        result = await search_markets(query="nil bill", ctx=make_ctx(state))
        assert result.markets[0].category == "Politics"
        assert result.markets[0].open_interest is None

    async def test_event_date_converts_to_close_time_filter(
        self, tracking_store: TrackingStore
    ) -> None:
        """event_date parameter filters to markets closing within 48h of that date."""
        state = await _make_prediction_state(tracking_store)
        _v1_search(
            state,
            [
                {
                    "series_ticker": "KXTEMP",
                    "event_ticker": "KXTEMP-26MAR23",
                    "event_title": "Temperature tomorrow?",
                    "markets": [
                        {
                            "ticker": "MAR23-1",
                            "yes_subtitle": "Above 80",
                            "yes_bid_dollars": "0.50",
                            "yes_ask_dollars": "0.52",
                            "volume": 100,
                            # Closes ~32h after Mar 23 midnight — within 48h window
                            "close_ts": "2099-03-24T08:00:00Z",
                        },
                        {
                            "ticker": "MAR30-1",
                            "yes_subtitle": "Above 80",
                            "yes_bid_dollars": "0.40",
                            "yes_ask_dollars": "0.42",
                            "volume": 200,
                            # Closes 7+ days later — outside 48h window
                            "close_ts": "2099-03-31T08:00:00Z",
                        },
                    ],
                },
            ],
        )
        ctx = make_ctx(state)

        result = await search_markets(query="temperature", event_date="2099-03-23", ctx=ctx)
        assert len(result.markets) == 1
        assert result.markets[0].ticker == "MAR23-1"

    async def test_event_date_invalid_raises_tool_error(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        ctx = make_ctx(state)

        with pytest.raises(ToolError, match="Invalid event_date"):
            await search_markets(query="temperature", event_date="not-a-date", ctx=ctx)

    async def test_v1_search_no_results(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        _v1_search(state, [])
        ctx = make_ctx(state)

        result = await search_markets(query="xyznonexistent", ctx=ctx)
        assert len(result.markets) == 0
        assert result.total_fetched == 0
        assert result.query == "xyznonexistent"

    async def test_v1_search_volume_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        _v1_search(
            state,
            [
                {
                    "series_ticker": "S1",
                    "event_ticker": "E1",
                    "event_title": "Event 1",
                    "markets": [
                        {
                            "ticker": "M-HIGH",
                            "yes_subtitle": "Above 50",
                            "yes_bid_dollars": "0.50",
                            "yes_ask_dollars": "0.52",
                            "volume": 10000,
                        },
                        {
                            "ticker": "M-LOW",
                            "yes_subtitle": "Above 40",
                            "yes_bid_dollars": "0.30",
                            "yes_ask_dollars": "0.32",
                            "volume": 50,
                        },
                    ],
                },
            ],
        )
        ctx = make_ctx(state)

        result = await search_markets(query="test", min_volume=1000, ctx=ctx)
        assert len(result.markets) == 1
        assert result.markets[0].ticker == "M-HIGH"

    async def test_close_time_filters_scan_window_and_drop_non_active(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        active = _make_market("M1", "Active market", status=MarketStatus.ACTIVE)
        closed = _make_market("M2", "Closed market", status=MarketStatus.CLOSED)
        state.broker.scan_open_markets = _scan([active, closed])

        result = await search_markets(closing_before_hours=24, ctx=make_ctx(state))

        call_kwargs = state.broker.scan_open_markets.call_args.kwargs
        assert call_kwargs["min_close_ts"] is not None
        assert call_kwargs["max_close_ts"] is not None
        assert [m.ticker for m in result.markets] == ["M1"]

    async def test_close_time_window(self, tracking_store: TrackingStore) -> None:
        """closing_after_hours + closing_before_hours defines a window."""
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan([])
        ctx = make_ctx(state)

        await search_markets(closing_after_hours=24, closing_before_hours=72, ctx=ctx)
        call_kwargs = state.broker.scan_open_markets.call_args.kwargs
        now = datetime.now(UTC).timestamp()
        assert abs(call_kwargs["min_close_ts"] - (now + 24 * 3600)) < 60
        assert abs(call_kwargs["max_close_ts"] - (now + 72 * 3600)) < 60

    async def test_volume_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        markets = [
            _make_market("HIGH", "High volume", volume=10000),
            _make_market("LOW", "Low volume", volume=50),
        ]
        state.broker.scan_open_markets = _scan(markets)
        ctx = make_ctx(state)

        result = await search_markets(min_volume=1000, ctx=ctx)
        assert len(result.markets) == 1
        assert result.markets[0].ticker == "HIGH"

    async def test_probability_filter(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        markets = [
            _make_market("MID", "Mid prob", yes_bid=Decimal("0.40"), yes_ask=Decimal("0.50")),
            _make_market("HIGH", "High prob", yes_bid=Decimal("0.90"), yes_ask=Decimal("0.92")),
            _make_market("LOW", "Low prob", yes_bid=Decimal("0.05"), yes_ask=Decimal("0.07")),
        ]
        state.broker.scan_open_markets = _scan(markets)
        ctx = make_ctx(state)

        result = await search_markets(min_probability=20, max_probability=80, ctx=ctx)
        assert len(result.markets) == 1
        assert result.markets[0].ticker == "MID"

    async def test_sort_by_close_time(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        markets = [
            _make_market("LATE", "Closes late", close_time=_NOW + timedelta(days=7)),
            _make_market("SOON", "Closes soon", close_time=_NOW + timedelta(hours=6)),
        ]
        state.broker.scan_open_markets = _scan(markets)
        ctx = make_ctx(state)

        result = await search_markets(sort_by="close_time", ctx=ctx)
        assert result.markets[0].ticker == "SOON"
        assert result.markets[1].ticker == "LATE"

    async def test_sort_by_probability(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        markets = [
            _make_market("LOW", "Low prob", yes_bid=Decimal("0.10"), yes_ask=Decimal("0.12")),
            _make_market("HIGH", "High prob", yes_bid=Decimal("0.80"), yes_ask=Decimal("0.82")),
            _make_market("MID", "Mid prob", yes_bid=Decimal("0.45"), yes_ask=Decimal("0.47")),
        ]
        state.broker.scan_open_markets = _scan(markets)
        ctx = make_ctx(state)

        result = await search_markets(sort_by="probability", ctx=ctx)
        assert result.markets[0].ticker == "HIGH"
        assert result.markets[2].ticker == "LOW"

    async def test_limit_respected(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        markets = [_make_market(f"M{i}", f"Market {i}", volume=100 - i) for i in range(10)]
        state.broker.scan_open_markets = _scan(markets)
        ctx = make_ctx(state)

        result = await search_markets(limit=3, ctx=ctx)
        assert len(result.markets) == 3

    async def test_no_filters_returns_open_markets(self, tracking_store: TrackingStore) -> None:
        """With no close time filters, the scan runs without a window."""
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan([_sample_market()])
        ctx = make_ctx(state)

        result = await search_markets(ctx=ctx)
        call_kwargs = state.broker.scan_open_markets.call_args.kwargs
        assert (call_kwargs["min_close_ts"], call_kwargs["max_close_ts"]) == (None, None)
        assert [m.ticker for m in result.markets] == ["PRES-2024-DEM"]

    async def test_series_ticker_passthrough(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan([])
        ctx = make_ctx(state)

        await search_markets(series_ticker="KXBTC", ctx=ctx)
        call_kwargs = state.broker.scan_open_markets.call_args.kwargs
        assert call_kwargs["series_ticker"] == "KXBTC"

    async def test_browse_scans_every_page(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        pages = (
            [_make_market(f"A{i}", "Other", volume=10) for i in range(3)],
            [_make_market(f"B{i}", "Other", volume=10) for i in range(2)],
            [_make_market("HIT", "Target", volume=5000)],
        )
        state.broker.scan_open_markets = _scan(*pages)

        result = await search_markets(min_volume=1000, ctx=make_ctx(state))

        assert [m.ticker for m in result.markets] == ["HIT"]
        assert (result.total_fetched, result.matched, result.note) == (6, 1, None)
        state.broker.scan_open_markets.assert_called_once_with(
            series_ticker=None,
            min_close_ts=None,
            max_close_ts=None,
            exclude_parlays=True,
            max_pages=_BROWSE_MAX_PAGES,
        )

        state.broker.scan_open_markets = _scan(*pages)
        result = await search_markets(
            closing_after_hours=24, closing_before_hours=72, min_volume=1000, ctx=make_ctx(state)
        )
        assert [m.ticker for m in result.markets] == ["HIT"]
        call_kwargs = state.broker.scan_open_markets.call_args.kwargs
        assert call_kwargs["series_ticker"] is None
        assert call_kwargs["max_pages"] == _BROWSE_MAX_PAGES
        assert call_kwargs["min_close_ts"] < call_kwargs["max_close_ts"]

        # _make_market's EVT-… events would read as legacy: no category, so no lookups at all
        state.broker.get_markets.assert_not_called()
        state.broker.get_tags_by_categories.assert_not_awaited()
        state.broker.series_in_category.assert_not_awaited()
        state.broker.series_of_events.assert_not_awaited()

    @pytest.mark.parametrize("sort_by", ["volume", "close_time", "probability"])
    async def test_browse_top_limit_across_pages_matches_full_sort(
        self, tracking_store: TrackingStore, sort_by: str
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        # (ticker, volume, hours to close or None, yes price): ties straddle pages
        specs = [
            ("P1A", 50, 5, "0.40"),
            ("P1B", 90, 2, "0.80"),
            ("P1C", 50, None, "0.40"),
            ("P2A", 90, 2, "0.80"),
            ("P2B", 50, 5, "0.40"),
            ("P2C", 10, None, "0.20"),
            ("P3A", 90, 1, "0.80"),
            ("P3B", 50, 2, "0.40"),
        ]
        markets = [
            _make_market(
                ticker,
                ticker,
                volume=volume,
                close_time=None if hours is None else _NOW + timedelta(hours=hours),
                yes_bid=Decimal(price),
                yes_ask=Decimal(price),
            )
            for ticker, volume, hours, price in specs
        ]
        state.broker.scan_open_markets = _scan(markets[:3], markets[3:6], markets[6:])
        paged = await search_markets(sort_by=sort_by, limit=4, ctx=make_ctx(state))
        state.broker.scan_open_markets = _scan(markets)
        whole = await search_markets(sort_by=sort_by, limit=4, ctx=make_ctx(state))

        assert [m.ticker for m in paged.markets] == [m.ticker for m in whole.markets]
        assert paged.matched == 8

    async def test_browse_matched_counts_beyond_limit(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan(
            [_make_market(f"A{i}", "a", volume=100 + i) for i in range(6)],
            [_make_market(f"B{i}", "b", volume=200 + i) for i in range(4)],
        )

        result = await search_markets(limit=3, ctx=make_ctx(state))

        assert result.matched == 10
        assert [m.ticker for m in result.markets] == ["B3", "B2", "B1"]

    async def test_browse_note_only_when_scan_stops_early(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        pages = [[_make_market(f"{p}{i}", "m") for i in range(600)] for p in "AB"]
        state.broker.scan_open_markets = _scan(*pages, more=True)

        result = await search_markets(ctx=make_ctx(state))

        assert result.total_fetched == 1200
        assert result.note is not None
        assert "Scanned 1,200 open markets" in result.note
        assert "Narrow the close-time window" in result.note

        state.broker.scan_open_markets = _scan(*pages)
        assert (await search_markets(ctx=make_ctx(state))).note is None

    async def test_browse_query_with_series_filters_titles_across_pages(
        self, tracking_store: TrackingStore
    ) -> None:
        """With series_ticker set, query is a verbatim title filter over every scanned page."""
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan(
            [
                _make_market("BTC-1", "Will Bitcoin hit 100k?", volume=5000),
                _make_market("ETH-1", "Ethereum price prediction", volume=3000),
            ],
            [_make_market("BTC-2", "Bitcoin above 90k?", volume=4000)],
        )

        result = await search_markets(query="bitcoin", series_ticker="KXBTC", ctx=make_ctx(state))

        assert [m.ticker for m in result.markets] == ["BTC-1", "BTC-2"]
        assert (result.query, result.total_fetched, result.matched) == ("bitcoin", 3, 2)
        assert state.broker.scan_open_markets.call_args.kwargs["series_ticker"] == "KXBTC"
        state.broker.search_markets.assert_not_called()

    async def test_browse_through_real_kalshi_broker(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        client = _real_kalshi(state)
        client.get_markets.side_effect = [
            ([_make_market("A", "a", volume=100)], "c1"),
            ([_make_market("B", "b", volume=300)], "c2"),
            ([_make_market("C", "c", volume=200)], None),
        ]

        result = await search_markets(
            closing_after_hours=1, closing_before_hours=48, ctx=make_ctx(state)
        )

        assert [m.ticker for m in result.markets] == ["B", "C", "A"]
        assert (result.total_fetched, result.matched, result.note) == (3, 3, None)
        calls = client.get_markets.await_args_list
        assert [c.kwargs["cursor"] for c in calls] == [None, "c1", "c2"]
        window = (calls[0].kwargs["min_close_ts"], calls[0].kwargs["max_close_ts"])
        assert window[0] < window[1]
        for call in calls:
            assert call.kwargs["status"] == "open"
            assert call.kwargs["limit"] == 1000
            assert call.kwargs["mve_filter"] == "exclude"
            assert (call.kwargs["min_close_ts"], call.kwargs["max_close_ts"]) == window

    async def test_scan_slot_released_on_error_and_cancel(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        client = _real_kalshi(state)
        assert isinstance(state.broker, KalshiBroker)
        slots = state.broker._scan_slots

        # (a) the tool fails on a page mid-scan
        from printer.mcp.tools.market import prediction

        real_to_summary = prediction._to_summary

        def to_summary(m: Market) -> object:
            if m.ticker == "BAD":
                raise ValueError("bad row")
            return real_to_summary(m)

        monkeypatch.setattr(prediction, "_to_summary", to_summary)
        client.get_markets.side_effect = [
            ([_make_market("OK", "ok")], "c1"),
            ([_make_market("BAD", "bad")], "c2"),
            ([_make_market("NEVER", "never")], None),
        ]
        with pytest.raises(ValueError, match="bad row"):
            await search_markets(ctx=make_ctx(state))
        assert client.get_markets.await_count == 2
        assert slots._value == 2

        # (b) the tool is cancelled while page 2's request is in flight
        entered = asyncio.Event()

        async def get_markets(**kwargs: object) -> tuple[list[Market], str | None]:
            if kwargs["cursor"] is None:
                return [_make_market("OK", "ok")], "c1"
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        client.get_markets.side_effect = get_markets
        task = asyncio.create_task(search_markets(ctx=make_ctx(state)))
        await entered.wait()
        assert slots._value == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slots._value == 2

    async def test_browse_excludes_parlays_unless_asked(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        state.broker.scan_open_markets = _scan([])
        ctx = make_ctx(state)

        async def exclude_parlays(**kwargs: object) -> bool:
            await search_markets(**kwargs, ctx=ctx)  # type: ignore[arg-type]
            return bool(state.broker.scan_open_markets.call_args.kwargs["exclude_parlays"])

        assert await exclude_parlays() is True
        assert await exclude_parlays(closing_before_hours=24) is True
        assert await exclude_parlays(include_parlays=True) is False
        assert await exclude_parlays(series_ticker="KXMVECROSSCATEGORY") is False

    async def test_text_search_ignores_include_parlays(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        _v1_search(
            state,
            [
                _v1_series(
                    "KXMVECROSSCATEGORY", "KXMVECROSSCATEGORY-S26", "Exotics", "KXMVECROSS-1"
                ),
                _v1_series("KXCPI", "KXCPI-26DEC", "Economics", "KXCPI-26DEC-T3.0"),
            ],
        )
        ctx = make_ctx(state)

        default = await search_markets(query="cpi", ctx=ctx)
        flagged = await search_markets(query="cpi", include_parlays=True, ctx=ctx)

        assert flagged == default
        assert [m.ticker for m in flagged.markets] == ["KXMVECROSS-1", "KXCPI-26DEC-T3.0"]
        state.broker.scan_open_markets.assert_not_called()

    @staticmethod
    def _categories(state: PredictionServerState, listing: dict[str, set[str]]) -> None:
        """Kalshi's category names (``listing``'s keys) and the series each one lists."""
        state.broker.get_tags_by_categories.return_value = {  # type: ignore[attr-defined]
            name: [] for name in listing
        }
        state.broker.series_in_category = AsyncMock(  # type: ignore[method-assign]
            side_effect=lambda c: frozenset(listing.get(c, ()))
        )

    async def test_category_filter_narrows_browse_and_fills_category(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        self._categories(state, {"Economics": {"KXCPI"}, "Sports": {"KXNBAGAME"}})
        state.broker.scan_open_markets = _scan(
            [
                _make_market("CPI-1", "cpi", volume=300, event_ticker="KXCPI-26DEC"),
                _make_market("NBA-1", "nba", volume=900, event_ticker="KXNBAGAME-26DEC08LALBOS"),
            ],
            [
                _make_market("CPI-2", "cpi", volume=500, event_ticker="KXCPI-27JAN"),
                _make_market("ODD-1", "odd", volume=700, event_ticker="KXODDITY-26"),
            ],
        )

        result = await search_markets(category="Economics", ctx=make_ctx(state))

        assert [(m.ticker, m.category) for m in result.markets] == [
            ("CPI-2", "Economics"),
            ("CPI-1", "Economics"),
        ]
        assert (result.total_fetched, result.matched) == (4, 2)
        state.broker.series_of_events.assert_not_awaited()

    async def test_category_legacy_event_maps_to_kx_series(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        client = _real_kalshi(state)
        client.get_tags_by_categories.return_value = {"Politics": [], "Elections": []}
        client.get_series_tickers.side_effect = lambda c: {
            "Politics": ["KXSCOTREF", "KXMOON", "KXBILLS"],
            "Elections": ["SCOTREF"],
        }[c]
        client.get_markets.return_value = (
            [
                _make_market("SCOTREF-27-YES", "scot", volume=400, event_ticker="SCOTREF-27"),
                _make_market("MOON-26", "moon", volume=300, event_ticker="MOON"),
                _make_market("COSTCOHOTDOG-1", "hot dog", volume=200, event_ticker="COSTCOHOTDOG"),
                _make_market("KXBILLS-NIL", "nil", volume=100, event_ticker="KXBILLS"),
            ],
            None,
        )
        series_of = {"SCOTREF-27": "KXSCOTREF", "MOON": "KXMOON", "COSTCOHOTDOG": "KXCOSTCOHOTDOG"}
        in_flight = peak = 0

        async def get_event(event_ticker: str) -> Event:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return Event(event_ticker=event_ticker, series_ticker=series_of[event_ticker])

        client.get_event.side_effect = get_event

        politics = await search_markets(category="politics", ctx=make_ctx(state))

        assert [(m.ticker, m.category) for m in politics.markets] == [
            ("SCOTREF-27-YES", "Politics"),
            ("MOON-26", "Politics"),
            ("KXBILLS-NIL", "Politics"),
        ]
        assert client.get_event.await_count == 3
        assert peak == 1

        # SCOTREF-27's series is KXSCOTREF, not the SCOTREF series Elections lists
        elections = await search_markets(category="Elections", ctx=make_ctx(state))
        assert (elections.markets, elections.matched) == ([], 0)
        assert client.get_event.await_count == 3

    async def test_category_hyphenated_series(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        self._categories(state, {"Science and Technology": {"KXNEWOUTBREAK-P"}})
        state.broker.scan_open_markets = _scan(
            [_make_market("KXNEWOUTBREAK-P-26-T1", "outbreak", event_ticker="KXNEWOUTBREAK-P-26")]
        )

        result = await search_markets(category="Science and Technology", ctx=make_ctx(state))

        assert [(m.ticker, m.category) for m in result.markets] == [
            ("KXNEWOUTBREAK-P-26-T1", "Science and Technology")
        ]

    async def test_text_search_category_uses_v1_series_ticker(
        self, tracking_store: TrackingStore
    ) -> None:
        state = await _make_prediction_state(tracking_store)
        self._categories(state, {"Financials": {"KXCOSTCOHOTDOG"}, "Sports": {"KXNBAGAME"}})
        _v1_search(
            state,
            [
                _v1_series("KXCOSTCOHOTDOG", "COSTCOHOTDOG", "Companies", "COSTCOHOTDOG-150"),
                _v1_series("KXNBAGAME", "KXNBAGAME-26DEC08", "Sports", "NBA-1", "NBA-2"),
            ],
        )

        filtered = await search_markets(query="costco", category="Financials", ctx=make_ctx(state))

        assert [(m.ticker, m.category) for m in filtered.markets] == [
            ("COSTCOHOTDOG-150", "Financials")
        ]
        assert (filtered.total_fetched, filtered.matched) == (3, 1)

        unfiltered = await search_markets(query="costco", ctx=make_ctx(state))

        assert [(m.ticker, m.category) for m in unfiltered.markets] == [
            ("COSTCOHOTDOG-150", "Companies"),
            ("NBA-1", "Sports"),
            ("NBA-2", "Sports"),
        ]
        assert (unfiltered.total_fetched, unfiltered.matched) == (3, 3)

    async def test_text_search_row_with_null_series_ticker(
        self, tracking_store: TrackingStore
    ) -> None:
        """A series row with a null series_ticker still lists; a category filter, keyed
        by series, leaves it out."""
        state = await _make_prediction_state(tracking_store)
        self._categories(state, {"Economics": {"KXCPI"}})
        untickered = _v1_series("", "CPI-27JAN", "Economics", "CPI-1") | {"series_ticker": None}
        _v1_search(state, [untickered, _v1_series("KXCPI", "KXCPI-27JAN", "Economics", "KXCPI-1")])

        unfiltered = await search_markets(query="cpi", ctx=make_ctx(state))
        filtered = await search_markets(query="cpi", category="Economics", ctx=make_ctx(state))

        assert [m.ticker for m in unfiltered.markets] == ["CPI-1", "KXCPI-1"]
        assert [m.ticker for m in filtered.markets] == ["KXCPI-1"]
        assert (filtered.total_fetched, filtered.matched) == (2, 1)

    async def test_category_names_case_and_extra(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        self._categories(
            state,
            {
                "Economics": {"KXCPI"},
                "Climate and Weather": {"KXHIGHNY"},
                "Politics": set(),
                "World": {"KXUKPM"},
            },
        )
        # World holds series but is missing from the tag map
        state.broker.get_tags_by_categories.return_value = {
            "Economics": [],
            "Climate and Weather": [],
            "Politics": [],
        }
        state.broker.scan_open_markets = _scan(
            [
                _make_market("CPI-1", "cpi", event_ticker="KXCPI-26DEC"),
                _make_market("NY-1", "ny", event_ticker="KXHIGHNY-26DEC09"),
                _make_market("UK-1", "uk", event_ticker="KXUKPM-27"),
            ]
        )
        ctx = make_ctx(state)

        result = await search_markets(category="economics, Climate and Weather", ctx=ctx)
        assert {(m.ticker, m.category) for m in result.markets} == {
            ("CPI-1", "Economics"),
            ("NY-1", "Climate and Weather"),
        }

        result = await search_markets(category="world", ctx=ctx)
        assert [(m.ticker, m.category) for m in result.markets] == [("UK-1", "World")]

        with pytest.raises(ToolError, match="Unknown category 'Weather'") as exc:
            await search_markets(category="Weather", ctx=ctx)
        assert "Climate and Weather, Economics, Politics" in str(exc.value)


def _v1_market(ticker: str, **fields: object) -> dict[str, object]:
    """A v1 search market row as Kalshi sends it, with ``fields`` overriding."""
    return {
        "ticker": ticker,
        "yes_subtitle": "",
        "no_subtitle": "",
        "yes_bid": 0,
        "yes_ask": 0,
        "yes_bid_dollars": "0.0000",
        "yes_ask_dollars": "0.0000",
        "last_price": 0,
        "last_price_dollars": "0.0000",
        "volume": 0,
        "open_ts": "2026-11-01T14:00:00Z",
        "close_ts": "2099-01-27T19:00:00Z",
        "expected_expiration_ts": "2099-01-27T19:00:00Z",
        "result": "",
        "score": 0,
        **fields,
    }


# A v1 fuzzy-search response in Kalshi's shape, with a row for every case the
# adapter's parse handles: a duplicate ticker, settled and closed rows, missing and
# malformed fields, and a half-cent mid that rounds.
_RECORDED_V1_SEARCH = {
    "current_page": [
        {
            "series_ticker": "KXFEDDECISION",
            "series_title": "Fed decision",
            "event_ticker": "KXFEDDECISION-27JAN",
            "event_title": "Fed decision in Jan 2027?",
            "event_subtitle": "Jan 27, 2027",
            "category": "Economics",
            "active_market_count": 4,
            "total_series_volume": 1840211,
            "fee_type": "quadratic",
            "score": 1342.7,
            "markets": [
                _v1_market(
                    "KXFEDDECISION-27JAN-C25",
                    yes_subtitle="Cut 25bps",
                    yes_bid=45,
                    yes_ask=47,
                    yes_bid_dollars="0.4500",
                    yes_ask_dollars="0.4700",
                    volume=12345,
                ),
                _v1_market(
                    "KXFEDDECISION-27JAN-C50",
                    yes_subtitle="Cut 50bps",
                    yes_bid_dollars="0.0050",
                    yes_ask_dollars="0.0051",
                    volume="57",
                ),
                _v1_market(
                    "KXFEDDECISION-27JAN-H0",
                    yes_subtitle="Hold",
                    yes_bid_dollars="0.9900",
                    yes_ask_dollars="1.0000",
                    volume=800,
                    result="yes",
                ),
                _v1_market(
                    "KXFEDDECISION-26DEC-H0",
                    yes_subtitle="Hold (Dec)",
                    volume=900,
                    close_ts="2020-12-10T19:00:00Z",
                ),
            ],
        },
        {
            "series_ticker": "FED",
            "event_ticker": "FED-27JAN",
            "event_title": "Fed funds upper bound, Jan 2027",
            "active_market_count": 3,
            "markets": [
                _v1_market(
                    "KXFEDDECISION-27JAN-C25",
                    yes_subtitle="Duplicate",
                    yes_bid_dollars="0.1000",
                    yes_ask_dollars="0.2000",
                    volume=1,
                ),
                {"ticker": "FED-27JAN-T4.00", "yes_subtitle": ""},
                _v1_market(
                    "FED-27JAN-T4.25",
                    yes_subtitle="Above 4.25%",
                    yes_bid_dollars="0.6100",
                    yes_ask_dollars="0.6400",
                    volume=None,
                    close_ts="not-a-date",
                ),
            ],
        },
        {
            "series_ticker": "KXCPI",
            "event_ticker": "KXCPI-27JAN",
            "event_title": "CPI in Jan 2027?",
            "category": None,
            "active_market_count": 2,
            "markets": [
                _v1_market(
                    "KXCPI-27JAN-T0.3",
                    yes_subtitle="Above 0.3%",
                    yes_bid_dollars="0.9100",
                    yes_ask_dollars="0.9300",
                    volume=999,
                    close_ts="2099-02-11T13:30:00Z",
                ),
                _v1_market(
                    "KXCPI-27JAN-T0.5",
                    yes_subtitle="Above 0.5%",
                    yes_bid_dollars="0.0100",
                    yes_ask_dollars="0.0300",
                    close_ts="2099-02-11T13:30:00+00:00",
                ),
            ],
        },
        {"series_ticker": "KXEMPTY", "event_ticker": "KXEMPTY-27", "markets": None},
    ],
    "total_results_count": 4,
}

_RECORDED_SEARCH_CALLS: dict[str, dict[str, Any]] = {
    "relevance": {},
    "volume_top3": {"sort_by": SortBy.VOLUME, "limit": 3},
    "close_time": {"sort_by": SortBy.CLOSE_TIME},
    "probability": {"sort_by": SortBy.PROBABILITY},
    "filters": {"min_volume": 10, "min_probability": 40, "max_probability": 95},
    "closing_after": {"closing_after_hours": 24},
    "category": {"category": "economics"},
}


class TestSearchMarketsRecordedResponse:
    async def test_tool_text_for_a_recorded_v1_response(
        self, tracking_store: TrackingStore, request: pytest.FixtureRequest
    ) -> None:
        """What the agent reads, end to end through the real Kalshi adapter."""
        state = await _make_prediction_state(tracking_store)
        kalshi = KalshiRoutes(
            {
                "/v1/search/series": mock_response(json_data=_RECORDED_V1_SEARCH),
                "/search/tags_by_categories": mock_response(
                    json_data={"tags_by_categories": {"Economics": ["Fed"], "Politics": None}}
                ),
                "/series": mock_response(
                    json_data={"series": [{"ticker": "KXFEDDECISION"}, {"ticker": "KXCPI"}]}
                ),
            }
        )
        state.broker = kalshi_broker_over(kalshi)

        sections = []
        for name, kwargs in _RECORDED_SEARCH_CALLS.items():
            result = await search_markets(query="fed", **kwargs, ctx=make_ctx(state))
            sections.append(f"## {name}\n{default_serializer(result)}\n")

        check_golden_dir(request, "tool_outputs", {"search_markets.txt": "\n".join(sections)})


class TestGetMarketCategories:
    async def test_returns_categories(self, tracking_store: TrackingStore) -> None:
        state = await _make_prediction_state(tracking_store)
        mock_categories = {
            "Politics": ["elections", "policy"],
            "Economics": ["inflation", "gdp"],
        }
        state.broker.get_tags_by_categories.return_value = mock_categories
        ctx = make_ctx(state)

        result = await get_market_categories(ctx=ctx)
        assert result.categories == mock_categories
        assert "Politics" in result.categories
        assert result.categories["Economics"] == ["inflation", "gdp"]
