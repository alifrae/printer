"""Recording a position the operator closed outside Printer (``ctl record-close``).

The real manager gate, store, VirtualBook, settlement journal and ledger check;
the brokers are mocks that must never be called.
"""

from __future__ import annotations

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog
from fastmcp.exceptions import ToolError

from printer.brokers.alpaca.broker import AlpacaBroker
from printer.brokers.alpaca.reconcile import _settle_expired_options
from printer.brokers.kalshi.reconcile import reconcile_kalshi_settlements
from printer.brokers.names import BrokerName
from printer.config import PortfolioRiskLimits, RiskLimits, effective_risk_limits
from printer.core.cycle_inputs import LiveCycleState, _fetch_live_state
from printer.core.external_close import CloseNotRecordedError, RecordedClose, RefusalKind
from printer.core.ledger_check import verify_session_ledger
from printer.core.manager import (
    LiquidationInProgressError,
    StartRefusedError,
    StrategyManager,
)
from printer.core.reconciliation import run_reconciliation
from printer.dashboard.formatters import fmt_pnl
from printer.mcp.responses import SettlementSummary
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.state import StockServerState
from printer.mcp.tools.market.execution import place_order_impl
from printer.mcp.tools.market.risk_context import collect_portfolio_risk_context
from printer.support.alerts import AlertEvent
from printer.support.types import MarketType
from printer.support.utils import ZERO
from printer.tracking.models import (
    MessageSource,
    OrderLog,
    SessionStatus,
    SettlementSource,
    StopReason,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderSide, OrderStatus, TimeInForce
from tests.helpers import (
    make_base_state_kwargs,
    make_ctx,
    make_settings,
    make_strategy,
    mock_alpaca_client,
    mock_kalshi_client,
    mock_mcp_host,
    mock_session_brokers,
    start_then_stop,
    wire_batch_markets,
)

log = structlog.get_logger()

_EXPIRED_CALL = "EXMPL250710C00200000"  # expired before any test run date
_LIVE_CALL = "EXMPL991231C00200000"


@pytest.fixture
def brokers() -> tuple[AsyncMock, AsyncMock]:
    return mock_alpaca_client(), mock_kalshi_client()


@pytest.fixture
def manager(tracking_store: TrackingStore, brokers: tuple[AsyncMock, AsyncMock]) -> StrategyManager:
    alpaca, kalshi = brokers
    manager = StrategyManager(
        make_settings(), tracking_store, credentials={}, clear_refs_fd=None, refused_keys={}
    )
    manager.configure_mcp(
        RunContextRegistry(), "http://test-mcp", host=mock_mcp_host(alpaca=alpaca, kalshi=kalshi)
    )
    return manager


async def _stopped_session(store: TrackingStore, market: MarketType) -> str:
    sid = f"exmpl{market.value[:6]}0001"
    await store.create_session(sid, "example-trader", "noop", "m", market=frozenset({market}))
    await store.mark_session_running(sid)
    await store.complete_session(sid, SessionStatus.STOPPED, reason=StopReason.GRACEFUL)
    return sid


async def _hold(
    store: TrackingStore, sid: str, symbol: str, qty: str, price: str, *, status: str = "filled"
) -> None:
    """A Printer order that opened the position (signed qty), booked through the journal."""
    side = OrderSide.BUY if Decimal(qty) > 0 else OrderSide.SELL
    order_id = f"open-{sid}-{symbol}-{status}"
    await store.virtual_book.record_order(
        order_id=order_id,
        client_order_id=f"ptr-{sid[:8]}-{order_id}",
        session_id=sid,
        strategy_name="example-trader",
        symbol=symbol,
        side=side,
        qty=abs(Decimal(qty)),
        order_type="limit",
        limit_price=Decimal(price),
    )
    if status == "filled":
        await store.virtual_book.record_fill_and_status(
            order_id, abs(Decimal(qty)), Decimal(price), "filled"
        )


async def _notices(store: TrackingStore, sid: str) -> list[str]:
    return [
        m.message
        for m in await store.get_operator_messages(sid)
        if m.source == MessageSource.SYSTEM
    ]


def _untouched(brokers: tuple[AsyncMock, AsyncMock]) -> None:
    for broker in brokers:
        for method in ("submit_order", "cancel_order", "close_position", "replace_order"):
            getattr(broker, method).assert_not_awaited()


class TestRecordsTheClose:
    @pytest.mark.parametrize(
        ("market", "symbol", "qty", "entry", "price", "realized", "notice"),
        [
            (
                MarketType.STOCKS,
                "EXMPL",
                "10",
                "100",
                "110",
                "100",
                "Your EXMPL position of 10 was closed at $110, outside your own orders.",
            ),
            (
                MarketType.STOCKS,
                "EXMPL",
                "-10",
                "100",
                "90",
                "100",
                "Your EXMPL short of 10 was covered at $90, outside your own orders.",
            ),
            (
                MarketType.CRYPTO,
                "BTC/USD",
                "0.5",
                "60000",
                "58000",
                "-1000",
                "Your BTC/USD position of 0.5 was closed at $58000, outside your own orders.",
            ),
            (
                # Per-share premium in, per-contract book: 2 x (3.10 - 2.50) x 100.
                MarketType.OPTIONS,
                _LIVE_CALL,
                "2",
                "2.50",
                "3.10",
                "120",
                f"Your {_LIVE_CALL} position of 2 was closed at $3.1, outside your own orders.",
            ),
            (
                MarketType.PREDICTION,
                "KXEXMPL-27JAN15:yes",
                "10",
                "0.40",
                "0.55",
                "1.5",
                (
                    "Your KXEXMPL-27JAN15:yes position of 10 was closed at $0.55, outside "
                    "your own orders."
                ),
            ),
            (
                MarketType.PREDICTION,
                "KXEXMPL-27JAN15:no",
                "10",
                "0.70",
                "0.65",
                "-0.5",
                (
                    "Your KXEXMPL-27JAN15:no position of 10 was closed at $0.65, outside "
                    "your own orders."
                ),
            ),
        ],
        ids=["stock_long", "stock_short", "crypto", "option", "contract_yes", "contract_no"],
    )
    async def test_whole_position_closes_flat_at_the_price(
        self,
        manager: StrategyManager,
        tracking_store: TrackingStore,
        brokers: tuple[AsyncMock, AsyncMock],
        market: MarketType,
        symbol: str,
        qty: str,
        entry: str,
        price: str,
        realized: str,
        notice: str,
    ) -> None:
        sid = await _stopped_session(tracking_store, market)
        await _hold(tracking_store, sid, symbol, qty, entry)

        closed = await manager.record_external_close(sid, symbol, Decimal(price), note="x")

        row = await tracking_store.get_session_position(sid, symbol)
        assert row is not None
        assert row["qty"] == 0
        assert row["realized_pnl"] == Decimal(realized)
        assert (closed.closed, closed.pnl, closed.remaining) == (
            Decimal(qty),
            Decimal(realized),
            Decimal(0),
        )
        assert await verify_session_ledger(tracking_store, sid) == []
        assert await _notices(tracking_store, sid) == [notice]
        _untouched(brokers)

    @pytest.mark.parametrize(
        ("qty", "close", "price", "left", "notice"),
        [
            (
                "10",
                "4",
                "110",
                "6",
                (
                    "4 of your EXMPL position of 10 was closed at $110, outside your own "
                    "orders; 6 remains."
                ),
            ),
            (
                "-10",
                "4",
                "90",
                "-6",
                (
                    "4 of your EXMPL short of 10 was covered at $90, outside your own "
                    "orders; 6 remains."
                ),
            ),
        ],
        ids=["long", "short"],
    )
    async def test_part_of_a_position(
        self,
        manager: StrategyManager,
        tracking_store: TrackingStore,
        qty: str,
        close: str,
        price: str,
        left: str,
        notice: str,
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", qty, "100")

        closed = await manager.record_external_close(
            sid, "exmpl", Decimal(price), qty=Decimal(close)
        )

        row = await tracking_store.get_session_position(sid, "EXMPL")
        assert row is not None
        assert (row["qty"], row["avg_entry_price"], row["realized_pnl"]) == (
            Decimal(left),
            Decimal("100"),
            Decimal("40"),
        )
        assert closed.remaining == Decimal(left)
        assert await verify_session_ledger(tracking_store, sid) == []
        assert await _notices(tracking_store, sid) == [notice]

    @pytest.mark.parametrize(
        ("market", "symbol", "qty", "entry", "price", "fee"),
        [
            (MarketType.CRYPTO, "BTC/USD", "0.3", "60000", "58000", "43.51"),
            (MarketType.PREDICTION, "KXEXMPL-27JAN15:yes", "300", "0.40", "0.91", "1.72"),
            (MarketType.OPTIONS, _LIVE_CALL, "2", "2.50", "3.10", "0.13"),
            (MarketType.STOCKS, "EXMPL", "-10", "100", "90", "0.05"),
            (MarketType.PREDICTION, "KXEXMPL-27JAN15:no", "3.5", "0.70", "0.65", "0.06"),
        ],
        ids=["crypto", "contract", "option", "stock_short", "contract_half_cent"],
    )
    async def test_the_fee_books_as_printer_own_close_would(
        self,
        manager: StrategyManager,
        tracking_store: TrackingStore,
        market: MarketType,
        symbol: str,
        qty: str,
        entry: str,
        price: str,
        fee: str,
    ) -> None:
        """A twin session's Printer order closing the same position at the same
        price, charged the same fee, ends with the same book."""
        sid = await _stopped_session(tracking_store, market)
        twin = "exmpltwin0001"
        await tracking_store.create_session(
            twin, "example-trader", "noop", "m", market=frozenset({market})
        )
        for session in (sid, twin):
            await _hold(tracking_store, session, symbol, qty, entry)

        await manager.record_external_close(sid, symbol, Decimal(price), fee=Decimal(fee))
        side = OrderSide.SELL if Decimal(qty) > 0 else OrderSide.BUY
        await tracking_store.virtual_book.record_order(
            order_id="twin-close",
            client_order_id=f"ptr-{twin[:8]}-twin-close",
            session_id=twin,
            strategy_name="example-trader",
            symbol=symbol,
            side=side,
            qty=abs(Decimal(qty)),
            order_type="limit",
            limit_price=Decimal(price),
        )
        await tracking_store.virtual_book.record_fill_and_status(
            "twin-close", abs(Decimal(qty)), Decimal(price), "filled", fee=Decimal(fee)
        )

        recorded = await tracking_store.get_session_position(sid, symbol)
        printer_close = await tracking_store.get_session_position(twin, symbol)
        assert recorded is not None and printer_close is not None
        assert recorded["qty"] == printer_close["qty"] == 0
        assert str(recorded["realized_pnl"]) == str(printer_close["realized_pnl"])
        assert await verify_session_ledger(tracking_store, sid) == []

    async def test_a_half_cent_shows_as_the_preview_does(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        """3.5 contracts closed $0.05 under entry with a $0.06 fee realize -0.235, which
        the CLI's preview shows as -$0.24; the dashboard shows the booked figure alike."""
        sid = await _stopped_session(tracking_store, MarketType.PREDICTION)
        await _hold(tracking_store, sid, "KXEXMPL-27JAN15:no", "3.5", "0.70")
        closed = await manager.record_external_close(
            sid, "KXEXMPL-27JAN15:no", Decimal("0.65"), fee=Decimal("0.06")
        )
        assert str(closed.pnl) == "-0.23500000"
        assert fmt_pnl(closed.pnl)["value"] == "-$0.24"

    async def test_the_settlement_records_who_and_why(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        await manager.record_external_close(
            sid, "EXMPL", Decimal("110"), note="sold on the broker's app while Printer was down"
        )

        [settled] = await tracking_store.get_session_settlements(sid)
        assert (settled.source, settled.note, settled.settlement_price) == (
            SettlementSource.OPERATOR,
            "sold on the broker's app while Printer was down",
            Decimal("110"),
        )
        assert "Printer was down" not in "".join(await _notices(tracking_store, sid))
        summary = SettlementSummary.from_settlement(settled).model_dump()
        assert "note" not in summary and "source" not in summary

    async def test_a_session_just_stopped(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await start_then_stop(manager, "noop")
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        closed = await manager.record_external_close(sid, "EXMPL", Decimal("110"))
        assert (closed.closed, closed.remaining) == (Decimal(10), ZERO)

    async def test_repeating_it_changes_nothing(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        await manager.record_external_close(sid, "EXMPL", Decimal("110"))

        with pytest.raises(CloseNotRecordedError) as refused:
            await manager.record_external_close(sid, "EXMPL", Decimal("110"))

        assert refused.value.kind is RefusalKind.NOT_FOUND
        assert await tracking_store.get_session_realized_pnl(sid) == Decimal("100")
        assert len(await tracking_store.get_session_settlements(sid)) == 1
        assert len(await _notices(tracking_store, sid)) == 1


class TestLaterSettlementFindsNothing:
    """An option that expires, or a contract whose market resolves, after its close
    was recorded must not be settled again at the result."""

    async def test_expired_option(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.OPTIONS)
        await _hold(tracking_store, sid, _EXPIRED_CALL, "2", "2.50")
        await manager.record_external_close(sid, _EXPIRED_CALL, Decimal("3.10"))

        await _settle_expired_options(tracking_store.virtual_book, make_settings(), {}, log)

        assert len(await tracking_store.get_session_settlements(sid)) == 1
        assert await tracking_store.get_session_realized_pnl(sid) == Decimal("120")

    async def test_resolved_contract(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.PREDICTION)
        await _hold(tracking_store, sid, "KXEXMPL-27JAN15:yes", "10", "0.40")
        await manager.record_external_close(sid, "KXEXMPL-27JAN15:yes", Decimal("0.55"))
        client = AsyncMock()
        wire_batch_markets(client)

        settled = await reconcile_kalshi_settlements(client, tracking_store.virtual_book, sid, log)

        assert settled == 0
        client.get_markets_by_tickers.assert_not_awaited()
        assert len(await tracking_store.get_session_settlements(sid)) == 1


class TestRefusals:
    """Each refusal says why in one line and writes nothing."""

    async def _refusal(
        self,
        manager: StrategyManager,
        store: TrackingStore,
        sid: str,
        symbol: str = "EXMPL",
        price: str = "110",
        qty: str | None = None,
    ) -> CloseNotRecordedError:
        with pytest.raises(CloseNotRecordedError) as refused:
            await manager.record_external_close(
                sid, symbol, Decimal(price), qty=Decimal(qty) if qty else None
            )
        assert "\n" not in str(refused.value)
        assert await store.get_session_settlements(sid) == []
        assert await _notices(store, sid) == []
        return refused.value

    async def test_unknown_session(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        refused = await self._refusal(manager, tracking_store, "no-such-session")
        assert (refused.kind, str(refused)) == (RefusalKind.NOT_FOUND, "Session not found")

    async def test_running_session(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = "exmplrunning01"
        await tracking_store.create_session(sid, "example-trader", "noop", "m")
        await tracking_store.mark_session_running(sid)
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        refused = await self._refusal(manager, tracking_store, sid)
        assert refused.kind is RefusalKind.CONFLICT
        assert str(refused) == (
            f"Session {sid} isn't stopped: stop it first, so its agent can't trade "
            "the position meanwhile"
        )

    async def test_session_being_liquidated(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        with manager._claim_book(sid, "liquidation"), pytest.raises(LiquidationInProgressError):
            await manager.record_external_close(sid, "EXMPL", Decimal("110"))

    async def test_a_record_in_flight_is_named_to_what_waits(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        refusals: list[str] = []

        async def meanwhile(*_: object, **__: object) -> RecordedClose:
            with pytest.raises(LiquidationInProgressError) as liquidating:
                await manager.liquidate_session(sid)
            with pytest.raises(StartRefusedError) as resuming:
                await manager.resume_session(sid)
            refusals.extend([str(liquidating.value), str(resuming.value)])
            return RecordedClose("EXMPL", Decimal(10), Decimal(110), Decimal(100), ZERO)

        with patch("printer.core.manager.record_external_close", meanwhile):
            await manager.record_external_close(sid, "EXMPL", Decimal("110"))
        assert refusals == [
            f"A record-close of session {sid} is already in progress",
            f"Session '{sid}' has a record-close in progress",
        ]

    async def test_no_position(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        refused = await self._refusal(manager, tracking_store, sid)
        assert (refused.kind, str(refused)) == (
            RefusalKind.NOT_FOUND,
            "No open EXMPL position in this session",
        )

    async def test_a_bare_ticker_is_told_its_book(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.PREDICTION)
        await _hold(tracking_store, sid, "KXEXMPL-27JAN15:no", "10", "0.40")
        refused = await self._refusal(manager, tracking_store, sid, symbol="KXEXMPL-27JAN15")
        assert (refused.kind, str(refused)) == (
            RefusalKind.NOT_FOUND,
            "No open KXEXMPL-27JAN15 position in this session; it holds KXEXMPL-27JAN15:no",
        )

    async def test_working_order(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", "10", "100")
        await _hold(tracking_store, sid, "EXMPL", "-10", "120", status="new")
        refused = await self._refusal(manager, tracking_store, sid)
        assert (refused.kind, str(refused)) == (
            RefusalKind.CONFLICT,
            (
                "EXMPL has 1 working order in this session: record the close once it has "
                "ended, or a late fill would count twice"
            ),
        )

    @pytest.mark.parametrize("qty", ["11", "10.5"])
    async def test_more_than_held(
        self, manager: StrategyManager, tracking_store: TrackingStore, qty: str
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.STOCKS)
        await _hold(tracking_store, sid, "EXMPL", "-10", "100")
        refused = await self._refusal(manager, tracking_store, sid, qty=qty)
        assert (refused.kind, str(refused)) == (
            RefusalKind.INVALID,
            f"Can't record closing {qty} of EXMPL: the session holds 10",
        )

    async def test_settled_while_recording(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        """A resolution booked between the record's read and its write: the close
        didn't happen, so it isn't reported or announced."""
        sid = await _stopped_session(tracking_store, MarketType.PREDICTION)
        symbol = "KXEXMPL-27JAN15:yes"
        await _hold(tracking_store, sid, symbol, "10", "0.40")
        read_orders = tracking_store.virtual_book.get_open_symbol_orders

        async def resolved_meanwhile(session_id: str, sym: str) -> list[OrderLog]:
            await tracking_store.virtual_book.record_settlement(sid, symbol, Decimal("1"))
            return await read_orders(session_id, sym)

        with (
            patch.object(tracking_store.virtual_book, "get_open_symbol_orders", resolved_meanwhile),
            pytest.raises(CloseNotRecordedError) as refused,
        ):
            await manager.record_external_close(sid, symbol, Decimal("0.55"))
        assert (refused.value.kind, str(refused.value)) == (
            RefusalKind.CONFLICT,
            (
                f"The {symbol} position changed while recording, so nothing was recorded — "
                "check it and retry"
            ),
        )
        [settled] = await tracking_store.get_session_settlements(sid)
        assert (settled.settlement_price, settled.source) == (Decimal("1"), None)
        assert await _notices(tracking_store, sid) == []

    async def test_contract_price_above_one_dollar(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid = await _stopped_session(tracking_store, MarketType.PREDICTION)
        await _hold(tracking_store, sid, "KXEXMPL-27JAN15:yes", "10", "0.40")
        refused = await self._refusal(
            manager, tracking_store, sid, symbol="KXEXMPL-27JAN15:yes", price="55"
        )
        assert (refused.kind, str(refused)) == (
            RefusalKind.INVALID,
            "A contract's price is at most $1, not $55",
        )


# ── After the close is recorded (from the external-close probe) ────────────


async def _sold_at_the_broker(
    store: TrackingStore, market: MarketType, symbol: str
) -> tuple[str, AsyncMock]:
    """A stopped session held 10 @ $100; the operator sold them at the broker's site.
    Returns the session and an Alpaca mock reporting the account flat."""
    sid = await _stopped_session(store, market)
    await _hold(store, sid, symbol, "10", "100")
    alpaca = mock_alpaca_client()
    alpaca.get_orders_since.return_value = []
    alpaca.get_positions.return_value = []
    return sid, alpaca


async def _full_passes(store: TrackingStore, sid: str, alpaca: AsyncMock, n: int) -> AsyncMock:
    alerts = AsyncMock()
    alerts.send_nowait = MagicMock()
    for _ in range(n):
        await run_reconciliation(
            store,
            make_settings(),
            log,
            brokers={BrokerName.ALPACA: alpaca},
            session_ids={sid},
            full=True,
            alert_manager=alerts,
        )
    return alerts


class TestAfterTheRecord:
    @pytest.mark.parametrize(
        ("market", "symbol"), [(MarketType.STOCKS, "EXMPL"), (MarketType.CRYPTO, "BTC/USD")]
    )
    async def test_reconciliation_goes_quiet(
        self,
        manager: StrategyManager,
        tracking_store: TrackingStore,
        drift_clock: None,
        market: MarketType,
        symbol: str,
    ) -> None:
        sid, alpaca = await _sold_at_the_broker(tracking_store, market, symbol)
        before = await _full_passes(tracking_store, sid, alpaca, 2)
        assert [c.args[0] for c in before.send_nowait.call_args_list] == [
            AlertEvent.POSITION_DRIFT_DETECTED
        ]

        await manager.record_external_close(sid, symbol, Decimal("110"))
        after = await _full_passes(tracking_store, sid, alpaca, 3)

        after.send_nowait.assert_not_called()  # no drift, no ledger mismatch
        alpaca.submit_order.assert_not_awaited()

    async def test_exposure_and_the_account_cap_stop_counting_it(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid, _ = await _sold_at_the_broker(tracking_store, MarketType.STOCKS, "EXMPL")

        async def state(limits: RiskLimits, portfolio: PortfolioRiskLimits) -> StockServerState:
            base = await make_base_state_kwargs(
                tracking_store,
                limits,
                cycle_id=None,
                session_id=sid,
                settings_factory=lambda **kw: make_settings(portfolio_risk=portfolio, **kw),
                capital_allocation=None,
            )
            broker = mock_alpaca_client()
            broker.error_types = (ConnectionError,)
            broker.estimate_fee = lambda **_: ZERO
            broker.classify_market = AlpacaBroker.classify_market
            broker.submit_order.side_effect = lambda req: Order(
                id=f"buy-{id(req)}",
                symbol=req.symbol,
                qty=req.qty,
                filled_qty=ZERO,
                side=req.side,
                order_type=req.order_type,
                time_in_force=TimeInForce.DAY,
                status=OrderStatus.ACCEPTED,
                limit_price=req.limit_price,
            )
            return StockServerState(
                **base, broker=broker, market_data=AsyncMock(), market=MarketType.STOCKS
            )

        capped = await state(RiskLimits(max_exposure=Decimal("1000")), PortfolioRiskLimits())
        account = await state(
            RiskLimits(), PortfolioRiskLimits(max_symbol_exposure=Decimal("1000"))
        )

        async def buy(on: StockServerState) -> None:
            await place_order_impl(
                make_ctx(on),
                symbol="EXMPL",
                qty=1,
                side="buy",
                order_type="limit",
                limit_price=100.0,
                market=MarketType.STOCKS,
            )

        with pytest.raises(ToolError, match="max_exposure"):
            await buy(capped)
        with pytest.raises(ToolError, match="Account-wide safety limit"):
            await buy(account)

        await manager.record_external_close(sid, "EXMPL", Decimal("110"))

        pctx = await collect_portfolio_risk_context(account, "EXMPL", Decimal("100"), False)
        assert pctx.account_symbol_notional == ZERO
        await buy(capped)
        await buy(account)

    async def test_a_resumed_prompt_no_longer_holds_it(
        self, manager: StrategyManager, tracking_store: TrackingStore
    ) -> None:
        sid, alpaca = await _sold_at_the_broker(tracking_store, MarketType.STOCKS, "EXMPL")

        async def live() -> LiveCycleState:
            strategy = make_strategy()
            settings = make_settings()
            return await _fetch_live_state(
                settings,
                tracking_store,
                sid,
                strategy,
                effective_risk=effective_risk_limits(settings, strategy),
                session_brokers=mock_session_brokers(alpaca=alpaca),
                market_data={
                    MarketType.STOCKS: AsyncMock(
                        **{
                            "get_snapshots.return_value": [],
                            "get_market_movers.return_value": {},
                            "get_most_actives.return_value": [],
                        }
                    )
                },
            )

        assert [p.symbol for p in (await live()).positions] == ["EXMPL"]
        await manager.record_external_close(sid, "EXMPL", Decimal("110"))

        state = await live()
        assert state.positions == []
        assert [m.message for m in state.operator_messages] == [
            "Your EXMPL position of 10 was closed at $110, outside your own orders."
        ]

    async def test_liquidate_then_sends_nothing_for_it(
        self,
        manager: StrategyManager,
        tracking_store: TrackingStore,
        brokers: tuple[AsyncMock, AsyncMock],
    ) -> None:
        sid, _ = await _sold_at_the_broker(tracking_store, MarketType.STOCKS, "EXMPL")
        await _hold(tracking_store, sid, "OTHER", "5", "50")
        await manager.record_external_close(sid, "EXMPL", Decimal("110"))
        alpaca, _ = brokers

        with (
            patch("printer.core.reconciliation.run_reconciliation", new_callable=AsyncMock),
            patch("printer.core.manager.snapshot_portfolio", new_callable=AsyncMock),
        ):
            result = await manager.liquidate_session(sid)

        assert result is not None and result.closed == 1
        assert [c.args[0] for c in alpaca.close_position.await_args_list] == ["OTHER"]
