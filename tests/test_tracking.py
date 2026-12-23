"""Tracking store tests using async aiosqlite."""

import asyncio
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, get_args
from unittest.mock import AsyncMock

import aiosqlite
import anyio
import pytest
import structlog.testing

from printer.mcp.responses import FeedbackStatus
from printer.support.types import AgentRole, MarketType, TradingMode
from printer.support.utils import AGGREGATE_SESSION_ID, cancel_and_gather, opt_decimal
from printer.tracking._runs import RUN_CHILD_COLUMNS, RUN_LINK_COLUMNS
from printer.tracking._search import fts_match_query
from printer.tracking._sessions import SESSION_CHILD_TABLES, SESSION_LINK_TABLES
from printer.tracking.migrate import MigrationError
from printer.tracking.models import (
    FEEDBACK_QUEUE_CATEGORIES,
    AgentRunStatus,
    CycleBreakdown,
    CycleStatus,
    DemoDatabaseError,
    HistorySearch,
    IncomeCredit,
    LifecycleEvent,
    OperatorOutcome,
    OutcomeCounts,
    PortfolioSnapshot,
    ResumeReason,
    SessionStatus,
    StopReason,
    TradingModeMismatchError,
)
from printer.tracking.store import TrackingStore
from printer.trading.models import IncomeActivity
from tests.helpers import (
    backdate_session_end,
    captured_sql,
    complete_seeded_dream,
    create_test_cycle,
    live_output,
    record_agent_run,
    seed_cycle,
    seed_dream,
    seed_feedback,
    seed_light_dream_entry,
    seed_position,
    seed_report_cycle,
    seed_session,
    seed_snapshot_at,
    unguarded,
)


class TestTransactionResilience:
    """A cancel landing on ``_transaction()``'s ``BEGIN`` must not leave the
    shared connection wedged.

    aiosqlite runs each queued statement on its worker thread even when the
    awaiting coroutine was cancelled, so a cancelled ``BEGIN IMMEDIATE`` can
    still open a transaction. With ``BEGIN`` inside the ``try``, the ``except``
    enqueues a ROLLBACK right after it (FIFO) and closes it; otherwise the
    leaked-open transaction makes every future ``BEGIN`` raise "cannot start a
    transaction within a transaction" until the process restarts.
    """

    async def test_cancelled_begin_does_not_wedge_connection(
        self, tracking_store: TrackingStore
    ) -> None:
        async def victim() -> None:
            async with tracking_store._transaction():
                await asyncio.sleep(5)  # held open; cancel lands here or on BEGIN

        # Hammer cancels so some land on the BEGIN await (the leak window).
        for _ in range(40):
            t = asyncio.create_task(victim())
            await asyncio.sleep(0)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            await asyncio.sleep(0.01)

        # The connection must be usable — no leaked-open transaction.
        assert not tracking_store._conn.in_transaction
        await tracking_store._write("CREATE TABLE IF NOT EXISTS _probe(x)")
        await tracking_store._write("INSERT INTO _probe VALUES (1)")
        cur = await tracking_store._conn.execute("SELECT COUNT(*) FROM _probe")
        row = await cur.fetchone()
        assert row is not None and row[0] == 1


class TestCreate:
    async def test_a_failed_open_closes_its_connection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The connection's thread isn't a daemon: left open, it keeps the process
        that failed to open the store alive."""
        connections: list[aiosqlite.Connection] = []
        connect = aiosqlite.connect

        def recording_connect(*args: Any, **kwargs: Any) -> aiosqlite.Connection:
            connections.append(connect(*args, **kwargs))
            return connections[-1]

        failure = MigrationError(1, "first", RuntimeError("disk I/O error"))
        monkeypatch.setattr(aiosqlite, "connect", recording_connect)
        monkeypatch.setattr(
            "printer.tracking.migrate.apply_migrations", AsyncMock(side_effect=failure)
        )
        try:
            with pytest.raises(MigrationError) as raised:
                await TrackingStore.create(tmp_path / "printer.db")
            assert raised.value is failure
            [conn] = connections
            assert conn._connection is None
        finally:
            for conn in connections:
                await conn.close()


class TestClaimTradingMode:
    async def test_the_first_claim_holds_and_the_other_mode_is_refused(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.claim_trading_mode(TradingMode.PAPER)
        await tracking_store.claim_trading_mode(TradingMode.PAPER)

        with pytest.raises(TradingModeMismatchError) as refused:
            await tracking_store.claim_trading_mode(TradingMode.LIVE)

        assert (refused.value.recorded, refused.value.requested) == (
            TradingMode.PAPER,
            TradingMode.LIVE,
        )
        await tracking_store.claim_trading_mode(TradingMode.PAPER)

    @pytest.mark.parametrize("mode", list(TradingMode))
    async def test_the_demo_claim_holds_against_every_mode(
        self, tracking_store: TrackingStore, mode: TradingMode
    ) -> None:
        assert not await tracking_store.is_demo()
        await tracking_store.claim_for_demo()

        assert await tracking_store.is_demo()
        with pytest.raises(DemoDatabaseError):
            await tracking_store.claim_trading_mode(mode)
        assert await tracking_store.is_demo()

    async def test_a_claimed_database_cannot_become_the_demo(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.claim_trading_mode(TradingMode.PAPER)

        with pytest.raises(sqlite3.IntegrityError):
            await tracking_store.claim_for_demo()
        assert not await tracking_store.is_demo()


class TestCycleLifecycle:
    async def test_create_and_get_cycle(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="noop",
        )
        assert len(cycle_id) == 12

        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.harness == "claude_agent_sdk"
        assert cycle.model == "opus"
        assert cycle.agent_role == AgentRole.AGENT
        assert cycle.strategy_name == "noop"
        assert cycle.status == CycleStatus.RUNNING

    async def test_complete_cycle(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.complete_cycle(cycle_id, CycleStatus.COMPLETED)

        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.status == CycleStatus.COMPLETED
        assert cycle.ended_at is not None

    async def test_list_cycles(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.create_cycle(
            harness="codex", model="o4-mini", agent_role=AgentRole.AGENT
        )

        cycles = await tracking_store.list_cycles()
        assert len(cycles) == 2
        # Newest first
        assert cycles[0].harness == "codex"
        assert cycles[1].harness == "claude_agent_sdk"

    async def test_cycles_pending_memory(self, tracking_store: TrackingStore) -> None:
        """Report cycles after the newest captured one, numbered in the all-cycles
        space, oldest *limit* first, with the newest pending cycle's number."""
        c1 = await seed_report_cycle(tracking_store, "s1", summary="one")
        await seed_light_dream_entry(
            tracking_store, session_id="s1", content="memo", cycle_id=c1, cycle_number=1
        )
        await create_test_cycle(tracking_store, "s1")
        c3 = await seed_report_cycle(tracking_store, "s1", summary="three", plan="p3")
        c4 = await seed_report_cycle(tracking_store, "s1", summary="four")
        c5 = await seed_report_cycle(tracking_store, "s1", summary="five")
        await seed_report_cycle(tracking_store, "other", summary="elsewhere")

        cycles, latest = await tracking_store.get_cycles_pending_memory("s1", limit=10)
        assert [(c["cycle_id"], c["cycle_number"]) for c in cycles] == [(c3, 3), (c4, 4), (c5, 5)]
        assert (cycles[0]["summary"], cycles[0]["next_cycle_plan"]) == ("three", "p3")
        assert latest == 5

        cycles, latest = await tracking_store.get_cycles_pending_memory("s1", limit=2)
        assert [c["cycle_id"] for c in cycles] == [c3, c4]
        assert latest == 5

        await seed_light_dream_entry(
            tracking_store, session_id="s1", content="memo", cycle_id=c4, cycle_number=4
        )
        cycles, latest = await tracking_store.get_cycles_pending_memory("s1", limit=2)
        assert [c["cycle_id"] for c in cycles] == [c5]
        assert latest == 5

        await seed_light_dream_entry(
            tracking_store, session_id="s1", content="memo", cycle_id=c5, cycle_number=5
        )
        assert await tracking_store.get_cycles_pending_memory("s1", limit=10) == ([], 0)

    async def test_cycles_pending_memory_without_memory_starts_at_the_newest(
        self, tracking_store: TrackingStore
    ) -> None:
        """No memory means nothing to catch up on: capture starts at the newest
        *limit* report cycles."""
        c1 = await seed_report_cycle(tracking_store, "s1")
        c2 = await seed_report_cycle(tracking_store, "s1")
        await create_test_cycle(tracking_store, "s1")
        c4 = await seed_report_cycle(tracking_store, "s1")
        cycles, latest = await tracking_store.get_cycles_pending_memory("s1", limit=10)
        assert [c["cycle_id"] for c in cycles] == [c1, c2, c4]
        assert latest == 4

        cycles, latest = await tracking_store.get_cycles_pending_memory("s1", limit=2)
        assert [c["cycle_id"] for c in cycles] == [c2, c4]
        assert latest == 4

    async def test_next_cycle_number_counts_every_row(self, tracking_store: TrackingStore) -> None:
        """The number the prompt prints is the ordinal the new row will take —
        failed and rate-limited attempts count, other sessions don't."""
        assert await tracking_store.next_cycle_number("sess_aaa") == 1
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_aaa",
        )
        await tracking_store.complete_cycle(c1, CycleStatus.RATE_LIMITED)
        await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_bbb",
        )
        assert await tracking_store.next_cycle_number("sess_aaa") == 2
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_aaa",
        )
        assert await tracking_store.get_cycle_number("sess_aaa", c2) == 2
        assert await tracking_store.next_cycle_number("sess_aaa") == 3

    async def test_session_id_stored_and_filtered(self, tracking_store: TrackingStore) -> None:
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_aaa",
        )
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_aaa",
        )
        c3 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess_bbb",
        )

        cycle1 = await tracking_store.get_cycle(c1)
        assert cycle1 is not None
        assert cycle1.session_id == "sess_aaa"

        # Filter by session_id
        sess_a = await tracking_store.list_cycles(session_id="sess_aaa")
        assert len(sess_a) == 2
        assert {c.id for c in sess_a} == {c1, c2}

        sess_b = await tracking_store.list_cycles(session_id="sess_bbb")
        assert len(sess_b) == 1
        assert sess_b[0].id == c3

        # All cycles
        all_cycles = await tracking_store.list_cycles()
        assert len(all_cycles) == 3

    async def test_session_id_defaults_empty(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.session_id == ""

    async def test_get_nonexistent_cycle(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.get_cycle("nonexistent") is None

    async def test_config_snapshot_preserved(self, tracking_store: TrackingStore) -> None:
        snapshot = {"risk_limits": {"blocked_symbols": []}, "mode": "paper"}
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            config_snapshot=snapshot,
        )
        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.config_snapshot["mode"] == "paper"


class TestOrderRecency:
    async def _finished_cycle(
        self,
        store: TrackingStore,
        session_id: str,
        status: CycleStatus = CycleStatus.COMPLETED,
    ) -> str:
        cid = await store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=session_id,
        )
        await store.complete_cycle(cid, status)
        return cid

    async def _order(self, store: TrackingStore, session_id: str, order_id: str) -> None:
        # Tiny pause so the next cycle's started_at is strictly after the order
        await asyncio.sleep(0.001)
        await store.record_session_order(
            order_id=order_id,
            client_order_id=f"ptr-{session_id}-{order_id}",
            session_id=session_id,
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("1"),
        )
        await asyncio.sleep(0.001)

    async def test_no_orders_splits_cycles_by_outcome(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        before = datetime.now(UTC)
        await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.FAILED)
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.RATE_LIMITED)
        # Running cycle is excluded
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        breakdown, idle_since = await tracking_store.get_order_recency("sess1")
        assert breakdown == CycleBreakdown(reported=1, failed=1, rate_limited=1)
        # Never ordered — idle stretch starts at the first finished cycle
        assert idle_since is not None
        assert before <= idle_since <= datetime.now(UTC)

    async def test_no_finished_cycles_returns_none(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        assert await tracking_store.get_order_recency("sess1") == (CycleBreakdown(), None)

    async def test_order_resets_count_and_idle_since(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess1")
        await self._order(tracking_store, "sess1", "ord1")
        breakdown, idle_since = await tracking_store.get_order_recency("sess1")
        assert breakdown == CycleBreakdown()
        assert idle_since is not None

        await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess1")
        breakdown2, idle_since2 = await tracking_store.get_order_recency("sess1")
        assert breakdown2 == CycleBreakdown(reported=2)
        # Idle stretch still anchored to the order, not the newer cycles
        assert idle_since2 == idle_since

    async def test_bulk_matches_single(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "noop", "claude_agent_sdk", "opus")
        await self._finished_cycle(tracking_store, "sess1")
        await self._order(tracking_store, "sess1", "ord1")
        await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess2")

        stats = await tracking_store.get_order_recency_bulk(["sess1", "sess2", "x"])
        assert stats["sess1"] == await tracking_store.get_order_recency("sess1")
        assert stats["sess2"] == await tracking_store.get_order_recency("sess2")
        assert stats["sess1"][0] == CycleBreakdown(reported=1)
        assert stats["sess2"][0] == CycleBreakdown(reported=1)
        # Unknown sessions are absent, and the singular falls back to empty
        assert "x" not in stats
        assert await tracking_store.get_order_recency("x") == (CycleBreakdown(), None)
        assert await tracking_store.get_order_recency_bulk([]) == {}

    async def test_outcomes_counted_from_whole_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.DEGRADED)
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.FAILED)
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.RATE_LIMITED)
        outcomes = await tracking_store.count_cycle_outcomes("sess1")
        # COMPLETED and DEGRADED both count as reported
        assert outcomes == CycleBreakdown(reported=2, failed=1, rate_limited=1)

    async def test_outcomes_windowed_after_cycle(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        anchor = await self._finished_cycle(tracking_store, "sess1")
        await self._finished_cycle(tracking_store, "sess1", CycleStatus.FAILED)
        await self._finished_cycle(tracking_store, "sess1")
        windowed = await tracking_store.count_cycle_outcomes("sess1", after_cycle_id=anchor)
        assert windowed == CycleBreakdown(reported=1, failed=1)


class TestOrderLogging:
    async def test_linked_orders(self, tracking_store: TrackingStore) -> None:
        """A child's linked orders are its parent and siblings; a parent's are its children."""
        for oid, parent in (("p", None), ("c1", "p"), ("c2", "p"), ("solo", None)):
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"ptr-{oid}",
                session_id="s1",
                strategy_name="strat",
                symbol="AAPL",
                side="sell",
                qty=Decimal("1"),
                parent_order_id=parent,
            )
        await tracking_store.record_session_order(
            order_id="c2-old",
            client_order_id="ptr-c2-old",
            session_id="s1",
            strategy_name="strat",
            symbol="AAPL",
            side="sell",
            qty=Decimal("1"),
            parent_order_id="p",
            status="replaced",
        )
        sib = await tracking_store.get_linked_orders("c1")
        assert sorted(o.order_id for o in sib) == ["c2", "p"]
        kids = await tracking_store.get_linked_orders("p")
        assert sorted(o.order_id for o in kids) == ["c1", "c2"]
        assert await tracking_store.get_linked_orders("solo") == []

    """Tests for order queries via the consolidated orders table."""

    async def _seed_order(
        self,
        store: TrackingStore,
        *,
        order_id: str,
        session_id: str = "sess1",
        strategy_name: str = "noop",
        cycle_id: str | None = None,
        symbol: str = "AAPL",
        side: str = "buy",
        qty: str = "10",
        order_type: str = "market",
        limit_price: str | None = None,
        fill_price: str | None = None,
    ) -> None:
        await store.record_session_order(
            order_id=order_id,
            client_order_id=f"ptr-{session_id[:8]}-{order_id}",
            session_id=session_id,
            strategy_name=strategy_name,
            symbol=symbol,
            side=side,
            qty=Decimal(qty),
            order_type=order_type,
            limit_price=opt_decimal(limit_price),
            cycle_id=cycle_id,
        )
        if fill_price is not None:
            await store.virtual_book.record_fill(order_id, Decimal(qty), Decimal(fill_price))
            await store.virtual_book.record_order_status(order_id, "filled")

    async def test_log_and_get_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )

        await self._seed_order(
            tracking_store,
            order_id="ord-1",
            cycle_id=cycle_id,
            symbol="AAPL",
            side="buy",
            qty="10",
            order_type="limit",
            limit_price="150.00",
            fill_price="149.95",
        )

        orders = await tracking_store.get_orders(cycle_id)
        assert len(orders) == 1
        assert orders[0].symbol == "AAPL"
        assert orders[0].side == "buy"
        assert orders[0].qty == Decimal("10")
        assert orders[0].limit_price == Decimal("150.00")
        assert orders[0].filled_avg_price == Decimal("149.95")
        assert orders[0].status == "filled"

    async def test_multiple_orders_ordered(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await self._seed_order(
            tracking_store, order_id="ord-1", cycle_id=cycle_id, symbol="AAPL", qty="5"
        )
        await self._seed_order(
            tracking_store,
            order_id="ord-2",
            cycle_id=cycle_id,
            symbol="MSFT",
            qty="10",
            order_type="limit",
            limit_price="400",
        )

        orders = await tracking_store.get_orders(cycle_id)
        assert len(orders) == 2
        assert orders[0].symbol == "AAPL"
        assert orders[1].symbol == "MSFT"

    async def test_no_orders_returns_empty(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        orders = await tracking_store.get_orders(cycle_id)
        assert orders == []

    async def test_stop_trail_round_trip(self, tracking_store: TrackingStore) -> None:
        """stop_price and trail_percent survive a DB round-trip."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.record_session_order(
            order_id="ord-stop",
            client_order_id="ptr-sess1-ordstop",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="stop",
            stop_price=Decimal("145.00"),
            cycle_id=cycle_id,
        )
        await tracking_store.record_session_order(
            order_id="ord-trail",
            client_order_id="ptr-sess1-ordtrail",
            session_id="sess1",
            strategy_name="noop",
            symbol="MSFT",
            side="sell",
            qty=Decimal("5"),
            order_type="trailing_stop",
            trail_percent=Decimal("2.5"),
            cycle_id=cycle_id,
        )

        orders = await tracking_store.get_orders(cycle_id)
        assert len(orders) == 2

        stop_order = next(o for o in orders if o.symbol == "AAPL")
        assert stop_order.stop_price == Decimal("145.00")
        assert stop_order.trail_percent is None

        trail_order = next(o for o in orders if o.symbol == "MSFT")
        assert trail_order.stop_price is None
        assert trail_order.trail_percent == Decimal("2.5")

    async def test_count_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        assert await tracking_store.count_orders(cycle_id) == 0
        await self._seed_order(
            tracking_store,
            order_id="ord-1",
            cycle_id=cycle_id,
            symbol="AAPL",
            fill_price="100",
        )
        await self._seed_order(
            tracking_store,
            order_id="ord-2",
            cycle_id=cycle_id,
            symbol="GOOG",
            qty="5",
            order_type="limit",
            fill_price="100",
        )
        assert await tracking_store.count_orders(cycle_id) == 2

    async def test_get_orders_with_limit_offset(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        for i, sym in enumerate(("AAPL", "GOOG", "TSLA")):
            await self._seed_order(
                tracking_store,
                order_id=f"ord-{i}",
                cycle_id=cycle_id,
                symbol=sym,
                fill_price="100",
            )
        page1 = await tracking_store.get_orders(cycle_id, limit=2, offset=0)
        assert len(page1) == 2
        page2 = await tracking_store.get_orders(cycle_id, limit=2, offset=2)
        assert len(page2) == 1

    async def test_get_all_orders_cross_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "strat-b", "claude_agent_sdk", "opus")
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess2"
        )
        await self._seed_order(
            tracking_store, order_id="ord-1", session_id="sess1", cycle_id=c1, symbol="AAPL"
        )
        await self._seed_order(
            tracking_store, order_id="ord-2", session_id="sess2", cycle_id=c2, symbol="MSFT"
        )

        orders = await tracking_store.get_all_orders()
        assert len(orders) == 2
        symbols = {o.symbol for o in orders}
        assert symbols == {"AAPL", "MSFT"}
        # Most recent first
        assert orders[0].created_at >= orders[1].created_at

    async def test_get_all_orders_pagination(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        c = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        for i in range(3):
            await self._seed_order(
                tracking_store, order_id=f"ord-{i}", cycle_id=c, symbol=f"SYM{i}"
            )
        page1 = await tracking_store.get_all_orders(limit=2, offset=0)
        page2 = await tracking_store.get_all_orders(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1
        assert {o.order_id for o in page1} & {o.order_id for o in page2} == set()

    async def test_count_all_orders(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_all_orders() == 0
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        c = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await self._seed_order(tracking_store, order_id="ord-1", cycle_id=c)
        await self._seed_order(tracking_store, order_id="ord-2", cycle_id=c)
        assert await tracking_store.count_all_orders() == 2


class TestOrderInitialStatus:
    """Tests for storing broker status at order creation time."""

    async def test_record_order_with_explicit_status(self, tracking_store: TrackingStore) -> None:
        """Broker-reported status is stored instead of hardcoded 'submitted'."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.record_session_order(
            order_id="ord-canceled",
            client_order_id="ptr-sess1-canceled",
            session_id="sess1",
            strategy_name="noop",
            symbol="KXTEST:yes",
            side="buy",
            qty=Decimal("50"),
            status="canceled",
        )
        order = await tracking_store.get_session_order("ord-canceled")
        assert order is not None
        assert order.status == "canceled"

    async def test_record_order_default_status(self, tracking_store: TrackingStore) -> None:
        """Without explicit status, orders default to 'submitted'."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.record_session_order(
            order_id="ord-default",
            client_order_id="ptr-sess1-default",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
        )
        order = await tracking_store.get_session_order("ord-default")
        assert order is not None
        assert order.status == "submitted"

    async def test_terminal_status_excluded_from_pending(
        self, tracking_store: TrackingStore
    ) -> None:
        """Orders inserted with terminal status are not returned by get_pending_session_orders."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        # Insert one terminal and one non-terminal order
        await tracking_store.record_session_order(
            order_id="ord-canceled",
            client_order_id="ptr-sess1-canceled",
            session_id="sess1",
            strategy_name="noop",
            symbol="KXTEST:yes",
            side="buy",
            qty=Decimal("50"),
            status="canceled",
        )
        await tracking_store.record_session_order(
            order_id="ord-resting",
            client_order_id="ptr-sess1-resting",
            session_id="sess1",
            strategy_name="noop",
            symbol="KXTEST2:yes",
            side="buy",
            qty=Decimal("30"),
            status="resting",
        )
        pending = await tracking_store.get_pending_session_orders(session_id="sess1")
        pending_ids = {o.order_id for o in pending}
        assert "ord-canceled" not in pending_ids
        assert "ord-resting" in pending_ids


async def _record_order(
    store: TrackingStore, order_id: str, *, symbol: str = "AAPL", status: str = "accepted"
) -> None:
    await store.record_session_order(
        order_id=order_id,
        client_order_id=f"ptr-sess1-{order_id}",
        session_id="sess1",
        strategy_name="noop",
        symbol=symbol,
        side="sell",
        qty=Decimal("5"),
        status=status,
    )


class TestGetOrdersTerminalSince:
    async def test_returns_transitions_since_cutoff(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(tracking_store, "ord-pending")
        await _record_order(tracking_store, "ord-done", symbol="ADBE")
        past = datetime(2020, 1, 1, tzinfo=UTC)
        assert await tracking_store.get_orders_terminal_since("sess1", past) == []
        await tracking_store.update_session_order("ord-done", status="canceled")
        terminal = await tracking_store.get_orders_terminal_since("sess1", past)
        assert [o.order_id for o in terminal] == ["ord-done"]
        assert terminal[0].status == "canceled"

    async def test_excludes_transitions_before_cutoff(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(tracking_store, "ord-old")
        await tracking_store.update_session_order("ord-old", status="expired")
        future = datetime(2100, 1, 1, tzinfo=UTC)
        assert await tracking_store.get_orders_terminal_since("sess1", future) == []

    async def test_excludes_replaced_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(tracking_store, "ord-replaced")
        await tracking_store.update_session_order("ord-replaced", status="replaced")
        past = datetime(2020, 1, 1, tzinfo=UTC)
        assert await tracking_store.get_orders_terminal_since("sess1", past) == []

    async def test_scoped_to_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(tracking_store, "ord-done")
        await tracking_store.update_session_order("ord-done", status="canceled")
        past = datetime(2020, 1, 1, tzinfo=UTC)
        assert await tracking_store.get_orders_terminal_since("other-sess", past) == []

    async def test_later_writes_keep_the_transition_time(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(tracking_store, "ord-done")
        await tracking_store.update_session_order("ord-done", status="canceled")
        after_cancel = datetime.now(UTC)
        await tracking_store.update_session_order("ord-done", stop_price=Decimal("101"))
        await tracking_store.update_session_order("ord-done", status="canceled")
        assert await tracking_store.get_orders_terminal_since("sess1", after_cancel) == []


async def _book_fill(store: TrackingStore, order_id: str, *, filled: str) -> None:
    """Book one more AAPL share of a ``_record_order`` sell at 100, *filled* in all."""
    await store.record_fill_atomic(
        order_id,
        Decimal(filled),
        Decimal("100"),
        -Decimal(filled),
        Decimal("100"),
        Decimal("0"),
        Decimal("0"),
        fill_event_id=f"fe-{order_id}-{filled}",
        fill_qty=Decimal("1"),
        fill_price=Decimal("100"),
        fill_fee=Decimal("0"),
        fill_fee_in_base=Decimal("0"),
    )


class TestOrderTerminalAt:
    async def _terminal_at(self, store: TrackingStore, order_id: str) -> datetime | None:
        order = await store.get_session_order(order_id)
        assert order is not None
        return order.terminal_at

    async def test_stamped_when_the_order_ends(self, tracking_store: TrackingStore) -> None:
        store = tracking_store
        await store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(store, "rejected", status="rejected")
        await _record_order(store, "working")
        assert await self._terminal_at(store, "rejected") is not None
        assert await self._terminal_at(store, "working") is None

        await _book_fill(store, "working", filled="1")
        assert await self._terminal_at(store, "working") is None
        # A fill books quantities only; the broker's status write ends the order.
        await _book_fill(store, "working", filled="2")
        assert await self._terminal_at(store, "working") is None
        await store.update_session_order("working", status="filled")
        assert await self._terminal_at(store, "working") is not None

    async def test_kept_through_later_writes_and_cleared_if_reopened(
        self, tracking_store: TrackingStore
    ) -> None:
        store = tracking_store
        await store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await _record_order(store, "o1")
        await store.update_session_order("o1", status="canceled")
        first = await self._terminal_at(store, "o1")
        await store.update_session_order("o1", status="canceled", stop_price=Decimal("1"))
        assert await self._terminal_at(store, "o1") == first
        await store.update_session_order("o1", status="pending_new")
        assert await self._terminal_at(store, "o1") is None


class TestUpdateSessionOrder:
    async def test_status_update_preserves_booked_fill(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )

        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="ptr-sess1-ord-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("100"),
            order_type="limit",
            cycle_id=cycle_id,
        )
        await tracking_store.virtual_book.record_fill("ord-1", Decimal("30"), Decimal("100"))
        await tracking_store.update_session_order("ord-1", status="canceled")

        orders = await tracking_store.get_orders(cycle_id)
        assert orders[0].filled_qty == Decimal("30")
        assert orders[0].status == "canceled"


class TestPromptStorage:
    async def test_prompt_stored_and_retrieved(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            prompt="You are a trading agent...",
        )
        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.prompt == "You are a trading agent..."

    async def test_prompt_defaults_empty(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.prompt == ""


class TestToolCallAudit:
    async def test_log_and_get_tool_calls(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        call_id = await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_account",
            args_json="{}",
            duration_ms=42,
        )
        assert len(call_id) == 12

        calls = await tracking_store.get_tool_calls(cycle_id)
        assert len(calls) == 1
        assert calls[0].tool_name == "get_account"
        assert calls[0].duration_ms == 42
        assert calls[0].error is None
        # Name filter narrows the listing at the store
        await tracking_store.log_tool_call(cycle_id, "save_note", '{"key": "k"}', 1)
        by_name = await tracking_store.get_tool_calls(cycle_id, tool_names=("save_note",))
        assert [c.tool_name for c in by_name] == ["save_note"]
        assert await tracking_store.get_tool_calls(cycle_id, tool_names=("delete_note",)) == []

    async def test_tool_call_with_error(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="place_order",
            args_json='{"symbol": "AAPL"}',
            duration_ms=150,
            error="Risk check failed",
        )

        calls = await tracking_store.get_tool_calls(cycle_id)
        assert len(calls) == 1
        assert calls[0].error == "Risk check failed"

    async def test_no_tool_calls_returns_empty(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        calls = await tracking_store.get_tool_calls(cycle_id)
        assert calls == []

    async def test_count_tool_calls(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        assert await tracking_store.count_tool_calls(cycle_id) == 0
        await tracking_store.log_tool_call(cycle_id, "tool_a", "{}", 100)
        await tracking_store.log_tool_call(cycle_id, "tool_b", "{}", 200)
        assert await tracking_store.count_tool_calls(cycle_id) == 2

    async def test_get_tool_calls_with_limit_offset(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.log_tool_call(cycle_id, "tool_a", "{}", 100)
        await tracking_store.log_tool_call(cycle_id, "tool_b", "{}", 200)
        await tracking_store.log_tool_call(cycle_id, "tool_c", "{}", 300)
        page1 = await tracking_store.get_tool_calls(cycle_id, limit=2, offset=0)
        assert len(page1) == 2
        page2 = await tracking_store.get_tool_calls(cycle_id, limit=2, offset=2)
        assert len(page2) == 1

    async def test_get_tool_usage_stats(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 100)
        await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 200)
        await tracking_store.log_tool_call(
            cycle_id, "place_order", "{}", 300, error="Risk check failed"
        )
        stats = await tracking_store.get_tool_usage_stats()
        by_name = {s["tool_name"]: s for s in stats}
        assert by_name["get_quote"]["call_count"] == 2
        assert by_name["get_quote"]["error_count"] == 0
        assert by_name["get_quote"]["avg_duration_ms"] == 150
        assert by_name["place_order"]["call_count"] == 1
        assert by_name["place_order"]["error_count"] == 1

    async def test_refused_calls_excluded_from_error_stats(
        self, tracking_store: TrackingStore
    ) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cycle_id, "get_bars", "{}", 100)
        await tracking_store.log_tool_call(cycle_id, "get_bars", "{}", 200, error="real failure")
        refused_id = await tracking_store.log_tool_call(
            cycle_id, "get_bars", "{}", 0, error="Research capacity spent", refused=True
        )

        stats = await tracking_store.get_tool_usage_stats()
        by_name = {s["tool_name"]: s for s in stats}
        assert by_name["get_bars"]["call_count"] == 3
        assert by_name["get_bars"]["error_count"] == 1
        assert by_name["get_bars"]["refused_count"] == 1

        errors = await tracking_store.get_all_tool_calls(errors_only=True)
        assert [tc.error for tc in errors] == ["real failure"]
        assert await tracking_store.count_all_tool_calls(errors_only=True) == 1

        refused = await tracking_store.get_all_tool_calls(refused_only=True)
        assert [tc.id for tc in refused] == [refused_id]
        assert refused[0].refused is True
        assert await tracking_store.count_all_tool_calls(refused_only=True) == 1

    async def test_benign_calls_excluded_from_error_stats(
        self, tracking_store: TrackingStore
    ) -> None:
        """Flat-position lookups are expected outcomes, not failures — they
        must not count toward error rates, mirroring designed refusals."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cycle_id, "get_stock_position", "{}", 100)
        await tracking_store.log_tool_call(
            cycle_id, "get_stock_position", "{}", 200, error="real failure"
        )
        await tracking_store.log_tool_call(
            cycle_id, "get_stock_position", "{}", 50, error="No position in PYPL", benign=True
        )

        stats = await tracking_store.get_tool_usage_stats()
        by_name = {s["tool_name"]: s for s in stats}
        assert by_name["get_stock_position"]["call_count"] == 3
        assert by_name["get_stock_position"]["error_count"] == 1
        assert by_name["get_stock_position"]["refused_count"] == 0

        errors = await tracking_store.get_all_tool_calls(errors_only=True)
        assert [tc.error for tc in errors] == ["real failure"]
        # Benign rows keep their error text in the full audit listing.
        all_calls = await tracking_store.get_tool_calls(cycle_id)
        assert sum(1 for tc in all_calls if tc.benign) == 1

    async def test_get_tool_usage_stats_since_filter(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        old_id_1 = await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 100)
        old_id_2 = await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 200)
        await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 300)
        await tracking_store.log_tool_call(cycle_id, "get_quote", "{}", 400)

        old_ts = (datetime.now(UTC) - timedelta(days=30)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE tool_calls SET timestamp = ? WHERE id IN (?, ?)",
            (old_ts, old_id_1, old_id_2),
        )
        await tracking_store._conn.commit()

        since = datetime.now(UTC) - timedelta(days=7)
        windowed = await tracking_store.get_tool_usage_stats(since=since)
        assert {s["tool_name"]: s["call_count"] for s in windowed} == {"get_quote": 2}

        all_time = await tracking_store.get_tool_usage_stats()
        assert {s["tool_name"]: s["call_count"] for s in all_time} == {"get_quote": 4}

    async def test_get_all_tool_calls(self, tracking_store: TrackingStore) -> None:
        cid1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        cid2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cid1, "tool_a", "{}", 100)
        await tracking_store.log_tool_call(cid2, "tool_b", "{}", 200)
        await tracking_store.log_tool_call(cid1, "tool_c", "{}", 300)

        all_calls = await tracking_store.get_all_tool_calls(limit=10)
        assert len(all_calls) == 3
        # Most recent first
        assert all_calls[0].tool_name == "tool_c"

        # Pagination
        page1 = await tracking_store.get_all_tool_calls(limit=2, offset=0)
        page2 = await tracking_store.get_all_tool_calls(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1

    async def test_count_all_tool_calls(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_all_tool_calls() == 0
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cid, "tool_a", "{}", 100)
        await tracking_store.log_tool_call(cid, "tool_b", "{}", 200)
        assert await tracking_store.count_all_tool_calls() == 2

    async def test_get_all_tool_calls_filters(self, tracking_store: TrackingStore) -> None:
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(cid, "tool_a", "{}", 100)
        await tracking_store.log_tool_call(cid, "tool_a", "{}", 110, error="boom")
        await tracking_store.log_tool_call(cid, "tool_b", "{}", 200)
        await tracking_store.log_tool_call(cid, "tool_b", "{}", 210, error="kapow")

        # Filter by tool_name
        a_calls = await tracking_store.get_all_tool_calls(limit=10, tool_name="tool_a")
        assert len(a_calls) == 2
        assert all(c.tool_name == "tool_a" for c in a_calls)
        assert await tracking_store.count_all_tool_calls(tool_name="tool_a") == 2

        # Filter by errors_only
        errs = await tracking_store.get_all_tool_calls(limit=10, errors_only=True)
        assert len(errs) == 2
        assert all(c.error for c in errs)
        assert await tracking_store.count_all_tool_calls(errors_only=True) == 2

        # Combined
        a_errs = await tracking_store.get_all_tool_calls(
            limit=10, tool_name="tool_a", errors_only=True
        )
        assert len(a_errs) == 1
        assert a_errs[0].tool_name == "tool_a"
        assert a_errs[0].error == "boom"
        assert await tracking_store.count_all_tool_calls(tool_name="tool_a", errors_only=True) == 1

    async def test_get_subagent_usage_stats(self, tracking_store: TrackingStore) -> None:
        cid1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        cid2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        # Researcher: 2 cycles, 3 calls (one error)
        await tracking_store.log_tool_call(cid1, "t", "{}", 100, subagent_name="researcher")
        await tracking_store.log_tool_call(cid1, "t", "{}", 200, subagent_name="researcher")
        await tracking_store.log_tool_call(
            cid2, "t", "{}", 300, error="boom", subagent_name="researcher"
        )
        # Challenger: 1 cycle, 1 call
        await tracking_store.log_tool_call(cid1, "t", "{}", 50, subagent_name="challenger")
        # Main-agent calls must be excluded
        await tracking_store.log_tool_call(cid1, "t", "{}", 999)

        stats = await tracking_store.get_subagent_usage_stats()
        by_name = {s["subagent_name"]: s for s in stats}
        assert set(by_name) == {"researcher", "challenger"}
        assert by_name["researcher"]["call_count"] == 3
        assert by_name["researcher"]["cycles_active"] == 2
        assert by_name["researcher"]["error_count"] == 1
        assert by_name["challenger"]["call_count"] == 1
        assert by_name["challenger"]["cycles_active"] == 1
        assert by_name["challenger"]["error_count"] == 0

    async def test_get_subagent_usage_stats_splits_by_role(
        self, tracking_store: TrackingStore
    ) -> None:
        """The same subagent name invoked by different roles produces separate
        rows — so a dreamer's subagent isn't merged with the main agent's."""
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        await tracking_store.log_tool_call(
            cid, "t", "{}", 100, role=AgentRole.AGENT, subagent_name="researcher"
        )
        await tracking_store.log_tool_call(
            cid, "t", "{}", 100, role=AgentRole.DREAMER, subagent_name="researcher"
        )
        await tracking_store.log_tool_call(
            cid, "t", "{}", 100, role=AgentRole.DREAMER, subagent_name="researcher"
        )

        stats = await tracking_store.get_subagent_usage_stats()
        keyed = {(s["subagent_name"], s["role"]): s for s in stats}
        assert keyed[("researcher", "agent")]["call_count"] == 1
        assert keyed[("researcher", "dreamer")]["call_count"] == 2

    async def test_get_subagent_usage_stats_since_filter(
        self, tracking_store: TrackingStore
    ) -> None:
        cid_old = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        cid_recent = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT
        )
        # Two old (out-of-window) calls + one out-of-window error
        old1 = await tracking_store.log_tool_call(
            cid_old, "t", "{}", 100, subagent_name="researcher"
        )
        old2 = await tracking_store.log_tool_call(
            cid_old, "t", "{}", 200, error="ancient", subagent_name="researcher"
        )
        # One in-window call in a distinct cycle
        await tracking_store.log_tool_call(cid_recent, "t", "{}", 50, subagent_name="researcher")

        old_ts = (datetime.now(UTC) - timedelta(days=30)).isoformat()
        await tracking_store._conn.execute(
            "UPDATE tool_calls SET timestamp = ? WHERE id IN (?, ?)",
            (old_ts, old1, old2),
        )
        await tracking_store._conn.commit()

        since = datetime.now(UTC) - timedelta(days=7)
        windowed = await tracking_store.get_subagent_usage_stats(since=since)
        assert len(windowed) == 1
        win = windowed[0]
        assert win["subagent_name"] == "researcher"
        assert win["call_count"] == 1
        assert win["cycles_active"] == 1
        assert win["error_count"] == 0
        assert datetime.fromisoformat(win["last_used"]) >= since

        all_time = await tracking_store.get_subagent_usage_stats()
        keyed = {s["subagent_name"]: s for s in all_time}
        assert keyed["researcher"]["call_count"] == 3
        assert keyed["researcher"]["cycles_active"] == 2
        assert keyed["researcher"]["error_count"] == 1

    async def test_get_subagent_strategy_breakdown_excludes_orphan_cycle(
        self, tracking_store: TrackingStore
    ) -> None:
        """Tool calls whose cycle_id doesn't match a real cycle row are dropped
        by the INNER JOIN — but they still surface in get_subagent_usage_stats."""
        real_cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="alpha",
        )
        await tracking_store.log_tool_call(real_cid, "t", "{}", 100, subagent_name="researcher")
        # Orphan: cycle_id doesn't exist in cycles table (mirrors ops_monitor today)
        await tracking_store.log_tool_call(
            "nonexistent-cycle", "t", "{}", 200, subagent_name="ops_investigator"
        )

        breakdown = await tracking_store.get_subagent_strategy_breakdown()
        keyed = {(b["subagent_name"], b["strategy_name"]) for b in breakdown}
        assert keyed == {("researcher", "alpha")}

        # But the orphan-cycle subagent still appears in the per-subagent rollup
        stats = await tracking_store.get_subagent_usage_stats()
        by_name = {s["subagent_name"]: s for s in stats}
        assert "ops_investigator" in by_name
        assert by_name["ops_investigator"]["cycles_active"] == 1
        assert by_name["ops_investigator"]["call_count"] == 1

    async def test_get_subagent_strategy_breakdown_splits_by_role(
        self, tracking_store: TrackingStore
    ) -> None:
        """Strategy attribution is per-role: a subagent run by the dreamer under a
        strategy is reported against the dreamer, not the strategy's main agent."""
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="alpha",
        )
        await tracking_store.log_tool_call(
            cid, "t", "{}", 100, role=AgentRole.AGENT, subagent_name="researcher"
        )
        await tracking_store.log_tool_call(
            cid, "t", "{}", 100, role=AgentRole.DREAMER, subagent_name="researcher"
        )

        breakdown = await tracking_store.get_subagent_strategy_breakdown()
        keyed = {(b["subagent_name"], b["role"], b["strategy_name"]) for b in breakdown}
        assert keyed == {("researcher", "agent", "alpha"), ("researcher", "dreamer", "alpha")}

    async def test_get_subagent_strategy_breakdown(self, tracking_store: TrackingStore) -> None:
        cid_alpha_1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="alpha",
        )
        cid_alpha_2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="alpha",
        )
        cid_beta = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="beta",
        )
        # Researcher invoked in 2 alpha cycles + 1 beta cycle
        await tracking_store.log_tool_call(cid_alpha_1, "t", "{}", 100, subagent_name="researcher")
        await tracking_store.log_tool_call(cid_alpha_1, "t", "{}", 200, subagent_name="researcher")
        await tracking_store.log_tool_call(cid_alpha_2, "t", "{}", 200, subagent_name="researcher")
        await tracking_store.log_tool_call(cid_beta, "t", "{}", 300, subagent_name="researcher")
        # Challenger only in beta
        await tracking_store.log_tool_call(cid_beta, "t", "{}", 50, subagent_name="challenger")
        # Main-agent call excluded
        await tracking_store.log_tool_call(cid_alpha_1, "t", "{}", 999)

        breakdown = await tracking_store.get_subagent_strategy_breakdown()
        keyed = {(b["subagent_name"], b["strategy_name"]): b["cycles_active"] for b in breakdown}
        assert keyed == {
            ("researcher", "alpha"): 2,
            ("researcher", "beta"): 1,
            ("challenger", "beta"): 1,
        }

    async def test_subagent_name_stored_and_retrieved(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        # Log with subagent_name
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="research_tool",
            args_json="{}",
            duration_ms=100,
            subagent_name="researcher",
        )
        # Log without subagent_name (default)
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="main_tool",
            args_json="{}",
            duration_ms=50,
        )

        calls = await tracking_store.get_tool_calls(cycle_id)
        assert len(calls) == 2
        # Verify subagent call preserved its name
        subagent_call = next(c for c in calls if c.tool_name == "research_tool")
        assert subagent_call.subagent_name == "researcher"
        # Verify default call has empty string
        main_call = next(c for c in calls if c.tool_name == "main_tool")
        assert main_call.subagent_name == ""

    async def test_get_cycles_bulk(self, tracking_store: TrackingStore) -> None:
        cid1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="alpha",
        )
        cid2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="beta",
        )
        # Bulk lookup
        cycles = await tracking_store.get_cycles_bulk([cid1, cid2])
        assert len(cycles) == 2
        names = {c.id: c.strategy_name for c in cycles}
        assert names[cid1] == "alpha"
        assert names[cid2] == "beta"

        # Duplicates in input
        cycles_dup = await tracking_store.get_cycles_bulk([cid1, cid1])
        assert len(cycles_dup) == 1

        # Empty input
        assert await tracking_store.get_cycles_bulk([]) == []


class TestNaivePositionTimestamp:
    async def test_every_position_read_takes_a_naive_updated_at(
        self, tracking_store: TrackingStore
    ) -> None:
        """A closed row written before timestamps carried an offset still loads on
        every read."""
        sid = await seed_session(tracking_store)
        await seed_position(
            tracking_store,
            sid,
            "BTC/USD",
            "0",
            "0",
            "-1.50000000",
            updated_at="2026-03-02T10:00:00.123456",
        )

        reads = (
            await tracking_store.get_all_closed_positions(),
            await tracking_store.get_closed_positions(sid),
            await tracking_store.get_session_positions(sid),
        )

        for rows in reads:
            [row] = rows
            assert row["updated_at"] == "2026-03-02T10:00:00.123456"
            assert row["realized_pnl"] == Decimal("-1.50000000")


class TestLiveOutput:
    async def test_append_and_get_output(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(cycle_id, seq=0, event_type="text", content="line 1\n")
        await tracking_store.append_event(cycle_id, seq=1, event_type="text", content="line 2\n")

        output = await live_output(tracking_store, cycle_id)
        assert output == "line 1\nline 2\n"

    async def test_empty_output(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        output = await live_output(tracking_store, cycle_id)
        assert output == ""

    async def test_line_ordering_preserved(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        for i in range(5):
            await tracking_store.append_event(
                cycle_id, seq=i, event_type="text", content=f"line {i}\n"
            )

        output = await live_output(tracking_store, cycle_id)
        assert output == "line 0\nline 1\nline 2\nline 3\nline 4\n"

    async def test_incremental_read(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(cycle_id, seq=0, event_type="text", content="chunk 0")
        await tracking_store.append_event(cycle_id, seq=1, event_type="text", content="chunk 1")
        await tracking_store.append_event(cycle_id, seq=2, event_type="text", content="chunk 2")

        # Read all from start
        events, max_seq = await tracking_store.get_live_output_incremental(cycle_id)
        text = "".join(c for _, c, _, _, _, _ in events)
        assert text == "chunk 0chunk 1chunk 2"
        assert max_seq == 2

        # Read only new data after seq 1
        events2, max_seq2 = await tracking_store.get_live_output_incremental(cycle_id, after_seq=1)
        text2 = "".join(c for _, c, _, _, _, _ in events2)
        assert text2 == "chunk 2"
        assert max_seq2 == 2

        # Read after max — nothing new
        events3, max_seq3 = await tracking_store.get_live_output_incremental(cycle_id, after_seq=2)
        assert events3 == []
        assert max_seq3 == 2

    async def test_parent_tool_use_id_round_trip(self, tracking_store: TrackingStore) -> None:
        """parent_tool_use_id is preserved through append_event and get_live_output_incremental."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(
            cycle_id,
            seq=0,
            event_type="text",
            content="output text",
            parent_tool_use_id="tu-parent-1",
        )

        events, _ = await tracking_store.get_live_output_incremental(cycle_id)
        assert len(events) == 1
        assert events[0].parent_tool_use_id == "tu-parent-1"


class TestGetEventBlocks:
    async def test_event_type_filter(self, tracking_store: TrackingStore) -> None:
        """``event_type`` filter scopes the returned rows."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(cycle_id, seq=0, event_type="thinking", content="AAA")
        await tracking_store.append_event(cycle_id, seq=1, event_type="text", content="DDD")

        rows, total = await tracking_store.get_event_blocks(cycle_id)
        assert total == 2
        assert [r["content"] for r in rows] == ["AAA", "DDD"]

        rows2, total2 = await tracking_store.get_event_blocks(cycle_id, event_types=["thinking"])
        assert total2 == 1
        assert rows2[0]["content"] == "AAA"

        rows3, total3 = await tracking_store.get_event_blocks(cycle_id, event_types=["text"])
        assert total3 == 1
        assert rows3[0]["content"] == "DDD"

        rows4, total4 = await tracking_store.get_event_blocks(
            cycle_id, event_types=["thinking", "text"]
        )
        assert total4 == 2
        assert [r["content"] for r in rows4] == ["AAA", "DDD"]

    async def test_search_filter(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(cycle_id, seq=0, event_type="text", content="hello world")
        await tracking_store.append_event(
            cycle_id, seq=1, event_type="text", content="goodbye world"
        )

        rows, total = await tracking_store.get_event_blocks(cycle_id, search="hello")
        assert total == 1
        assert rows[0]["content"] == "hello world"

    async def test_pagination(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        for i in range(5):
            await tracking_store.append_event(
                cycle_id, seq=i, event_type="text", content=f"block{i}"
            )

        rows, total = await tracking_store.get_event_blocks(cycle_id, limit=2, offset=0)
        assert total == 5
        assert len(rows) == 2
        assert rows[0]["content"] == "block0"
        assert rows[1]["content"] == "block1"

        rows2, _ = await tracking_store.get_event_blocks(cycle_id, limit=2, offset=3)
        assert len(rows2) == 2
        assert rows2[0]["content"] == "block3"

    async def test_seq_filter(self, tracking_store: TrackingStore) -> None:
        """Filter by ``seq`` returns a specific event."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        for i in range(5):
            await tracking_store.append_event(
                cycle_id, seq=i, event_type="text", content=f"block{i}"
            )

        rows, total = await tracking_store.get_event_blocks(cycle_id, seq=2)
        assert total == 1
        assert len(rows) == 1
        assert rows[0]["content"] == "block2"
        assert rows[0]["seq"] == 2

    async def test_parent_tool_use_id_round_trip(self, tracking_store: TrackingStore) -> None:
        """``parent_tool_use_id`` survives append + get_event_blocks."""
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.append_event(
            cycle_id,
            seq=0,
            event_type="text",
            content="hello",
            parent_tool_use_id="tu-1",
        )

        rows, total = await tracking_store.get_event_blocks(cycle_id)
        assert total == 1
        assert rows[0]["parent_tool_use_id"] == "tu-1"
        assert rows[0]["content"] == "hello"


class TestToolCallResultText:
    async def test_result_text_stored(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_account",
            args_json="{}",
            duration_ms=50,
            result_text='{"equity": "100000"}',
        )
        calls = await tracking_store.get_tool_calls(cycle_id)
        assert len(calls) == 1
        assert calls[0].result_text == '{"equity": "100000"}'

    async def test_result_text_default_none(self, tracking_store: TrackingStore) -> None:
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.log_tool_call(
            cycle_id=cycle_id,
            tool_name="get_account",
            args_json="{}",
            duration_ms=50,
        )
        calls = await tracking_store.get_tool_calls(cycle_id)
        assert calls[0].result_text is None


class TestPortfolioSnapshots:
    async def test_log_and_get_snapshots(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="noop",
            session_id="sess1",
        )
        snap_id = await tracking_store.log_portfolio_snapshot(
            cycle_id=cycle_id,
            equity=Decimal("100000.00"),
            buying_power=Decimal("50000.00"),
            total_pnl=Decimal("250.00"),
            session_id="sess1",
        )
        assert len(snap_id) == 12

        snapshots = await tracking_store.get_portfolio_snapshots()
        assert len(snapshots) == 1
        assert isinstance(snapshots[0], PortfolioSnapshot)
        assert snapshots[0].equity == Decimal("100000.00")
        assert snapshots[0].cash == Decimal("50000.00")
        assert snapshots[0].total_pnl == Decimal("250.00")
        assert snapshots[0].cycle_id == cycle_id
        # Default omitted → broker-fallback path → None.
        assert snapshots[0].capital_allocation is None

    async def test_capital_allocation_round_trips(self, tracking_store: TrackingStore) -> None:
        """capital_allocation column persists Decimal and None values without loss."""
        await tracking_store.create_session("sess-alloc", "noop", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10500.00"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("500.00"),
            session_id="sess-alloc",
            capital_allocation=Decimal("10000.00"),
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10500.00"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("500.00"),
            session_id="sess-alloc",
            capital_allocation=None,
        )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-alloc")
        # DESC order — newest (None) first.
        allocs = [s.capital_allocation for s in snapshots]
        assert allocs == [None, Decimal("10000.00")]

    async def test_benchmark_round_trips(self, tracking_store: TrackingStore) -> None:
        """benchmark_symbol/benchmark_price persist Decimal and None values without loss."""
        await tracking_store.create_session("sess-bench", "noop", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10000.00"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("0"),
            session_id="sess-bench",
            benchmark_symbol="SPY",
            benchmark_price=Decimal("500.1234"),
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10100.00"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("100.00"),
            session_id="sess-bench",
        )

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess-bench")
        # DESC order — newest (no benchmark) first.
        symbols = [s.benchmark_symbol for s in snapshots]
        prices = [s.benchmark_price for s in snapshots]
        assert symbols == [None, "SPY"]
        assert prices == [None, Decimal("500.1234")]

    async def test_filter_by_cycle_id(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "same", "claude_agent_sdk", "opus")
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="same",
            session_id="sess1",
        )
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="same",
            session_id="sess1",
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=c1,
            equity=Decimal("100"),
            buying_power=Decimal("50"),
            total_pnl=Decimal("10"),
            session_id="sess1",
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=c2,
            equity=Decimal("200"),
            buying_power=Decimal("100"),
            total_pnl=Decimal("20"),
            session_id="sess1",
        )

        # Filter by cycle_id returns only that cycle's snapshots
        r1_snaps = await tracking_store.get_portfolio_snapshots(cycle_id=c1)
        assert len(r1_snaps) == 1
        assert r1_snaps[0].equity == Decimal("100")

        r2_snaps = await tracking_store.get_portfolio_snapshots(cycle_id=c2)
        assert len(r2_snaps) == 1
        assert r2_snaps[0].equity == Decimal("200")

        # The session's filter returns both
        assert len(await tracking_store.get_portfolio_snapshots(session_id="sess1")) == 2

    async def test_initial_snapshot_no_cycle(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        snap_id = await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("100000.00"),
            buying_power=Decimal("50000.00"),
            total_pnl=Decimal("0.00"),
            session_id="sess1",
        )
        assert len(snap_id) == 12

        snapshots = await tracking_store.get_portfolio_snapshots(session_id="sess1")
        assert len(snapshots) == 1
        assert snapshots[0].cycle_id is None
        assert snapshots[0].session_id == "sess1"
        assert snapshots[0].equity == Decimal("100000.00")

    async def test_filter_by_session_id(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "noop", "claude_agent_sdk", "opus")

        # Initial snapshot for sess1
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("100"),
            buying_power=Decimal("50"),
            total_pnl=Decimal("0"),
            session_id="sess1",
        )
        # Cycle snapshot for sess1
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            strategy_name="noop",
            session_id="sess1",
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=c1,
            equity=Decimal("101"),
            buying_power=Decimal("49"),
            total_pnl=Decimal("1"),
            session_id="sess1",
        )
        # Initial snapshot for sess2
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("200"),
            buying_power=Decimal("100"),
            total_pnl=Decimal("0"),
            session_id="sess2",
        )

        sess1_snaps = await tracking_store.get_portfolio_snapshots(session_id="sess1")
        assert len(sess1_snaps) == 2

        sess2_snaps = await tracking_store.get_portfolio_snapshots(session_id="sess2")
        assert len(sess2_snaps) == 1
        assert sess2_snaps[0].equity == Decimal("200")

    async def test_filter_by_since(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        now = datetime.now(UTC)
        # One snapshot well outside the window, one inside it.
        await seed_snapshot_at(tracking_store, "sess1", now - timedelta(days=30), Decimal("0"))
        await seed_snapshot_at(tracking_store, "sess1", now, Decimal("10"))

        since = now - timedelta(days=1)
        windowed = await tracking_store.get_portfolio_snapshots(session_id="sess1", since=since)
        assert len(windowed) == 1
        assert windowed[0].total_pnl == Decimal("10")

        all_time = await tracking_store.get_portfolio_snapshots(session_id="sess1")
        assert len(all_time) == 2

    async def test_filter_by_until_is_exclusive(self, tracking_store: TrackingStore) -> None:
        """``until`` excludes its own instant, matching get_pnl_window's half-open window."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        base = datetime(2026, 6, 1, tzinfo=UTC)
        for offset, pnl in [(0, "0"), (1, "10"), (2, "20")]:
            await seed_snapshot_at(
                tracking_store, "sess1", base + timedelta(days=offset), Decimal(pnl)
            )

        bounded = await tracking_store.get_portfolio_snapshots(
            session_id="sess1", until=base + timedelta(days=2)
        )
        assert sorted(s.total_pnl for s in bounded) == [Decimal("0"), Decimal("10")]

        both = await tracking_store.get_portfolio_snapshots(
            session_id="sess1", since=base + timedelta(days=1), until=base + timedelta(days=2)
        )
        assert [s.total_pnl for s in both] == [Decimal("10")]

    async def test_bulk_filters_by_until(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "noop", "claude_agent_sdk", "opus")
        base = datetime(2026, 6, 1, tzinfo=UTC)
        for sid in ("sess1", "sess2"):
            for offset, pnl in [(0, "0"), (1, "10"), (2, "20")]:
                await seed_snapshot_at(
                    tracking_store, sid, base + timedelta(days=offset), Decimal(pnl)
                )

        grouped = await tracking_store.get_portfolio_snapshots_bulk(
            ["sess1", "sess2"], since=base, until=base + timedelta(days=2)
        )
        for sid in ("sess1", "sess2"):
            assert sorted(s.total_pnl for s in grouped[sid]) == [Decimal("0"), Decimal("10")]

    async def test_bulk_row_cap_applies_within_the_window(
        self, tracking_store: TrackingStore
    ) -> None:
        """The per-session cap keeps the newest rows *inside* the window, not overall."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        base = datetime(2026, 6, 1, tzinfo=UTC)
        for offset in range(5):
            await seed_snapshot_at(
                tracking_store, "sess1", base + timedelta(days=offset), Decimal(offset)
            )

        grouped = await tracking_store.get_portfolio_snapshots_bulk(
            ["sess1"], limit_per_session=2, until=base + timedelta(days=3)
        )
        # Days 0-2 are in window; the cap keeps the newest two of those.
        assert sorted(s.total_pnl for s in grouped["sess1"]) == [Decimal("1"), Decimal("2")]

    async def test_empty_snapshots(self, tracking_store: TrackingStore) -> None:
        snapshots = await tracking_store.get_portfolio_snapshots()
        assert snapshots == []


async def _snap(store: TrackingStore, sid: str, equity: str, pnl: str) -> None:
    await store.log_portfolio_snapshot(
        cycle_id=None,
        equity=Decimal(equity),
        buying_power=Decimal("0"),
        total_pnl=Decimal(pnl),
        session_id=sid,
    )


class TestBuildSha:
    async def test_agent_runs_carry_the_store_build(self, tmp_path: Path) -> None:
        async with await TrackingStore.create(db_path=tmp_path / "t.db", build_sha="abc") as store:
            await store.start_agent_run(
                run_id="r1",
                agent_type=AgentRole.LIGHT_DREAMER,
                session_id=None,
                cycle_id=None,
                started_at=datetime(2026, 9, 26, tzinfo=UTC),
            )
            run = await store.get_agent_run("r1")
            assert run is not None and run["build_sha"] == "abc"

    async def test_dev_store_leaves_it_null(self, tracking_store: TrackingStore) -> None:
        await tracking_store.start_agent_run(
            run_id="r1",
            agent_type=AgentRole.LIGHT_DREAMER,
            session_id=None,
            cycle_id=None,
            started_at=datetime(2026, 9, 26, tzinfo=UTC),
        )
        run = await tracking_store.get_agent_run("r1")
        assert run is not None and run["build_sha"] is None


class TestSessionsNeedingSnapshot:
    async def test_open_positions_and_unsnapshotted_book_changes(
        self, tracking_store: TrackingStore
    ) -> None:
        for sid in ("holding", "moved", "settled", "untouched"):
            await tracking_store.create_session(sid, sid, "claude_agent_sdk", "opus")
        await seed_position(tracking_store, "holding", "AAPL", "5", "100", "0")
        await _snap(tracking_store, "holding", "10000", "0")
        # Went flat (a late fill) after its last snapshot.
        await _snap(tracking_store, "moved", "10000", "0")
        await seed_position(tracking_store, "moved", "AAPL", "0", "100", "50")
        # Flat and already snapshotted since.
        await seed_position(tracking_store, "settled", "AAPL", "0", "100", "50")
        await _snap(tracking_store, "settled", "10050", "50")

        assert await tracking_store.get_sessions_needing_snapshot() == {"holding", "moved"}


class TestAggregateEquity:
    async def test_returns_equity_and_pnl_tuple(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "alpha", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "beta", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id="sess1",
        )
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("20000"),
            buying_power=Decimal("10000"),
            total_pnl=Decimal("500"),
            session_id="sess2",
        )
        result = await tracking_store.get_aggregate_equity()
        assert result is not None
        assert result.equity == Decimal("30000")
        assert result.total_pnl == Decimal("600")
        assert result.live_capital == Decimal("29400")

    async def test_returns_none_when_no_snapshots(self, tracking_store: TrackingStore) -> None:
        result = await tracking_store.get_aggregate_equity()
        assert result is None

    async def test_excludes_aggregate_sentinel(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "alpha", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id="sess1",
        )
        # Sentinel snapshot should be excluded from aggregation
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("99999"),
            buying_power=Decimal("0"),
            total_pnl=Decimal("99999"),
            session_id=AGGREGATE_SESSION_ID,
        )
        result = await tracking_store.get_aggregate_equity()
        assert result is not None
        assert result.equity == Decimal("10000")
        assert result.total_pnl == Decimal("100")

    async def _running_and_stopped(self, store: TrackingStore) -> None:
        """s1 running (capital 10000, pnl +100); s2 stopped (capital 5000, pnl -10)."""
        await store.create_session("s1", "alpha", "claude_agent_sdk", "opus")
        await store.create_session("s2", "beta", "claude_agent_sdk", "opus")
        await _snap(store, "s1", "10100", "100")
        await _snap(store, "s2", "4990", "-10")
        await store.complete_session("s2", SessionStatus.STOPPED)

    async def test_live_capital_excludes_stopped_flat_session(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._running_and_stopped(tracking_store)
        result = await tracking_store.get_aggregate_equity()
        assert result is not None
        # The retired session keeps its P&L in equity but not its allocation.
        assert result.equity == Decimal("10090")
        assert result.total_pnl == Decimal("90")
        assert result.live_capital == Decimal("10000")

    async def test_live_capital_includes_stopped_session_holding_positions(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._running_and_stopped(tracking_store)
        await seed_position(tracking_store, "s2", "AAPL", "1", "100", "0")
        result = await tracking_store.get_aggregate_equity()
        assert result is not None
        assert result.live_capital == Decimal("15000")

    async def test_live_capital_includes_session_marked_for_restart(
        self, tracking_store: TrackingStore
    ) -> None:
        """A deploy stops sessions after marking them for restart; they stay in
        the base through that window so in-flight orders aren't falsely blocked."""
        await self._running_and_stopped(tracking_store)
        await tracking_store.mark_sessions_for_restart(["s2"])
        result = await tracking_store.get_aggregate_equity()
        assert result is not None
        assert result.live_capital == Decimal("15000")


class TestOrderFilledAt:
    async def test_fill_write_stamps_filled_at_and_unfilled_stays_none(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "alpha", "claude_agent_sdk", "opus")
        for oid in ("o-filled", "o-open"):
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"cli-{oid}",
                session_id="s1",
                strategy_name="alpha",
                symbol="AAPL",
                side="buy",
                qty=Decimal("2"),
            )
        before = datetime.now(UTC)
        await tracking_store.record_fill_atomic(
            "o-filled",
            Decimal("2"),
            Decimal("100"),
            Decimal("2"),
            Decimal("100"),
            Decimal("0"),
            Decimal("0"),
            fill_event_id="fe-1",
            fill_qty=Decimal("2"),
            fill_price=Decimal("100"),
            fill_fee=Decimal("0"),
            fill_fee_in_base=Decimal("0"),
        )

        orders = {o.order_id: o for o in await tracking_store.get_session_orders("s1")}
        filled_at = orders["o-filled"].filled_at
        assert filled_at is not None and filled_at >= before
        assert orders["o-open"].filled_at is None
        order = await tracking_store.get_session_order("o-filled")
        assert order is not None and order.filled_at == filled_at


class TestAccountDrawdown:
    async def test_no_sentinel_returns_zero(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "alpha", "claude_agent_sdk", "opus")
        await _snap(tracking_store, "s1", "9000", "-1000")
        assert await tracking_store.get_account_drawdown() == Decimal("0")

    async def test_base_is_live_capital_plus_peak(self, tracking_store: TrackingStore) -> None:
        """Stopped, flat sessions keep their P&L in the drawdown but not their
        capital in the base."""
        await tracking_store.create_session("s1", "alpha", "claude_agent_sdk", "opus")
        await tracking_store.create_session("s2", "beta", "claude_agent_sdk", "opus")
        await _snap(tracking_store, "s1", "9700", "-300")
        await _snap(tracking_store, "s2", "5000", "0")
        await tracking_store.complete_session("s2", SessionStatus.STOPPED)
        await _snap(tracking_store, AGGREGATE_SESSION_ID, "15500", "500")
        # D = 500 - (-300) = 800; base = live capital 10000 + peak 500.
        assert await tracking_store.get_account_drawdown() == Decimal("800") / Decimal("10500")

    async def test_current_above_peak_returns_zero(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "alpha", "claude_agent_sdk", "opus")
        await _snap(tracking_store, AGGREGATE_SESSION_ID, "10100", "100")
        await _snap(tracking_store, "s1", "10500", "500")
        assert await tracking_store.get_account_drawdown() == Decimal("0")


class TestCurrentDrawdown:
    async def test_no_snapshots_returns_zero(self, tracking_store: TrackingStore) -> None:
        result = await tracking_store.get_current_drawdown("nonexistent")
        assert result == Decimal("0")

    async def test_single_snapshot_returns_zero(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=None,
            equity=Decimal("100000"),
            buying_power=Decimal("50000"),
            total_pnl=Decimal("0"),
            session_id="sess1",
        )
        result = await tracking_store.get_current_drawdown("sess1")
        assert result == Decimal("0")

    async def test_drawdown_from_peak(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        # equity = 100k allocation + total_pnl
        for equity, pnl in [
            (Decimal("100000"), Decimal("0")),
            (Decimal("110000"), Decimal("10000")),
            (Decimal("99000"), Decimal("-1000")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("50000"),
                total_pnl=pnl,
                session_id="sess1",
            )
        result = await tracking_store.get_current_drawdown("sess1")
        # Peak pnl = 10000; latest pnl = -1000 at equity 99000 (capital 100000).
        # drawdown = 11000 / (100000 + 10000) = 0.1
        assert result == Decimal("11000") / Decimal("110000")

    async def test_nonpositive_peak_equity_fails_open_to_zero(
        self, tracking_store: TrackingStore
    ) -> None:
        """A real peak with non-positive equity disables the drawdown breaker
        (returns 0 = no breach) — pin this safety-critical fail-open."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for equity, pnl in [
            (Decimal("0"), Decimal("0")),
            (Decimal("-500"), Decimal("-500")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("0"),
                total_pnl=pnl,
                session_id="sess1",
            )
        # Peak pnl = 0 restated at capital 0 with a genuine 500 decline — still 0.
        with structlog.testing.capture_logs() as logs:
            assert await tracking_store.get_current_drawdown("sess1") == Decimal("0")
        [warning] = [
            e for e in logs if e["event"] == "drawdown_breaker_disabled_nonpositive_peak_equity"
        ]
        assert warning["peak_equity"] == "0"

    async def test_negative_peak_equity_fails_open_despite_decline(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for equity, pnl in [
            (Decimal("-100"), Decimal("1000")),
            (Decimal("-2000"), Decimal("-900")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("0"),
                total_pnl=pnl,
                session_id="sess1",
            )
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("0")

    async def test_no_drawdown_when_at_peak(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for equity, pnl in [
            (Decimal("100000"), Decimal("0")),
            (Decimal("105000"), Decimal("5000")),
            (Decimal("110000"), Decimal("10000")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("50000"),
                total_pnl=pnl,
                session_id="sess1",
            )
        result = await tracking_store.get_current_drawdown("sess1")
        assert result == Decimal("0")

    async def test_session_isolation(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "noop", "claude_agent_sdk", "opus")
        # sess1: peak pnl=0 at 100k, latest pnl=-10k at 90k → 10% drawdown
        for equity, pnl in [
            (Decimal("100000"), Decimal("0")),
            (Decimal("90000"), Decimal("-10000")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("0"),
                total_pnl=pnl,
                session_id="sess1",
            )
        # sess2: monotonically increasing pnl, no drawdown
        for equity, pnl in [
            (Decimal("50000"), Decimal("0")),
            (Decimal("60000"), Decimal("10000")),
        ]:
            await tracking_store.log_portfolio_snapshot(
                cycle_id=None,
                equity=equity,
                buying_power=Decimal("0"),
                total_pnl=pnl,
                session_id="sess2",
            )
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("0.1")
        assert await tracking_store.get_current_drawdown("sess2") == Decimal("0")

    async def _log(self, store: TrackingStore, rows: list[tuple[str, str]]) -> None:
        await store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for equity, pnl in rows:
            await _snap(store, "sess1", equity, pnl)

    async def test_capital_added_after_peak_restates_base(
        self, tracking_store: TrackingStore
    ) -> None:
        """Adding capital after a loss keeps the dollar drawdown (no peak is
        created or erased) but measures it against today's larger book."""
        # $10k at peak pnl 0; lose $1k; operator adds $10k (pnl still -1k).
        await self._log(tracking_store, [("10000", "0"), ("9000", "-1000"), ("19000", "-1000")])
        # 1000 / (capital 20000 + peak 0)
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("0.05")

    async def test_capital_withdrawn_after_peak_narrows_base(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._log(tracking_store, [("10000", "0"), ("11000", "1000"), ("5500", "500")])
        # 500 / (capital 5000 + peak 1000)
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("500") / Decimal(
            "6000"
        )

    async def test_capital_add_releases_tripped_reading(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._log(tracking_store, [("10000", "0"), ("7500", "-2500")])
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("0.25")
        await _snap(tracking_store, "sess1", "97500", "-2500")
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("0.025")

    async def test_nonpositive_latest_equity_reads_full_loss(
        self, tracking_store: TrackingStore
    ) -> None:
        """Losing more than the capital fails closed (ratio above 1), not open."""
        await self._log(tracking_store, [("10000", "0"), ("-200", "-10200")])
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("1.02")

    async def test_never_profitable_uses_least_negative_peak(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._log(tracking_store, [("9950", "-50"), ("9900", "-100"), ("9800", "-200")])
        # 150 / (capital 10000 + peak -50)
        assert await tracking_store.get_current_drawdown("sess1") == Decimal("150") / Decimal(
            "9950"
        )


class TestSessionLifecycle:
    async def test_create_and_get_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.id == "sess1"
        assert session.strategy_name == "noop"
        assert session.harness == "claude_agent_sdk"
        assert session.model == "opus"
        assert session.status == SessionStatus.RUNNING
        assert session.cycle_count == 0
        assert session.next_wake_at is None

    async def test_create_session_with_single_market(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session(
            "sess-m1", "noop", "claude_agent_sdk", "opus", market=MarketType.PREDICTION
        )
        session = await tracking_store.get_session("sess-m1")
        assert session is not None
        assert session.market == "prediction"
        assert session.market_types == frozenset({MarketType.PREDICTION})

    async def test_create_session_with_multi_market(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session(
            "sess-mm",
            "noop",
            "claude_agent_sdk",
            "opus",
            market=frozenset({MarketType.STOCKS, MarketType.PREDICTION}),
        )
        session = await tracking_store.get_session("sess-mm")
        assert session is not None
        assert session.market_types == frozenset({MarketType.STOCKS, MarketType.PREDICTION})
        # Stored as comma-separated, sorted
        assert session.market == "prediction,stocks"

    async def test_create_session_with_all_markets(self, tracking_store: TrackingStore) -> None:
        all_markets = frozenset({MarketType.STOCKS, MarketType.CRYPTO, MarketType.PREDICTION})
        await tracking_store.create_session(
            "sess-all",
            "noop",
            "claude_agent_sdk",
            "opus",
            market=all_markets,
        )
        session = await tracking_store.get_session("sess-all")
        assert session is not None
        assert session.market_types == all_markets
        assert session.market == "crypto,prediction,stocks"

    async def test_default_market_is_stocks(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess-def", "noop", "claude_agent_sdk", "opus")
        session = await tracking_store.get_session("sess-def")
        assert session is not None
        assert session.market == "stocks"
        assert session.market_types == frozenset({MarketType.STOCKS})

    async def test_get_sessions_bulk(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "alpha", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "beta", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess3", "gamma", "claude_agent_sdk", "opus")

        # Fetch subset
        sessions = await tracking_store.get_sessions_bulk(["sess1", "sess3"])
        assert {s.id for s in sessions} == {"sess1", "sess3"}

        # Empty input
        assert await tracking_store.get_sessions_bulk([]) == []

        # Non-existent IDs silently skipped
        sessions = await tracking_store.get_sessions_bulk(["sess1", "nonexistent"])
        assert [s.id for s in sessions] == ["sess1"]

    async def test_list_sessions_ordering(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "alpha", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "beta", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("sess1", SessionStatus.STOPPED)

        sessions = await tracking_store.list_sessions()
        assert len(sessions) == 2
        # Running first, stopped second
        assert sessions[0].id == "sess2"
        assert sessions[0].status == SessionStatus.RUNNING
        assert sessions[1].id == "sess1"
        assert sessions[1].status == SessionStatus.STOPPED

    async def test_list_sessions_recent_cycle_first_within_group(
        self, tracking_store: TrackingStore
    ) -> None:
        """Within a status group, the session with the most recent cycle sorts first."""
        for sid in ("sess1", "sess2", "sess3"):
            await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "opus")
        # sess1 cycles first, then sess2 — sess2 is the more recently active.
        # sess3 never cycles, so it sorts last within the group.
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess2"
        )

        sessions = await tracking_store.list_sessions()
        assert [s.id for s in sessions] == ["sess2", "sess1", "sess3"]

    async def test_create_cycle_increments_count(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")

        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.cycle_count == 1

        await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id="sess1"
        )
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.cycle_count == 2

    async def test_set_next_wake_at(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )

        wake = datetime(2026, 2, 24, 14, 30, 0, tzinfo=UTC)
        await tracking_store.set_next_wake_at("sess1", cycle_id, wake)

        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.status == SessionStatus.SLEEPING
        assert session.next_wake_at == wake

        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.next_wake_at == wake

    async def test_complete_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("sess1", SessionStatus.STOPPED)

        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.status == SessionStatus.STOPPED
        assert session.ended_at is not None
        assert session.next_wake_at is None

    async def test_complete_preserves_next_wake_at(self, tracking_store: TrackingStore) -> None:
        """complete_session preserves next_wake_at so auto-resume can honor remaining sleep."""
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )
        wake = datetime(2026, 2, 24, 14, 30, 0, tzinfo=UTC)
        await tracking_store.set_next_wake_at("sess1", cycle_id, wake)

        await tracking_store.complete_session("sess1", SessionStatus.STOPPED)
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.next_wake_at == wake

    async def test_mark_session_stopping(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")

        await tracking_store.mark_session_stopping("sess1")
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.status == SessionStatus.STOPPING
        # ended_at should NOT be set (only complete_session does that)
        assert session.ended_at is None

    async def test_get_nonexistent_session(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.get_session("nonexistent") is None

    async def test_cycle_count_resets_status_to_running(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess1",
        )
        wake = datetime.now(UTC) + timedelta(hours=1)
        await tracking_store.set_next_wake_at("sess1", cycle_id, wake)

        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.status == SessionStatus.SLEEPING

        # Starting a new cycle resets to running
        await tracking_store.mark_session_running("sess1")
        session = await tracking_store.get_session("sess1")
        assert session is not None
        assert session.status == SessionStatus.RUNNING
        assert session.next_wake_at is None

    async def test_reap_stale_sessions(self, tracking_store: TrackingStore) -> None:
        """All non-stopped sessions are reaped unconditionally at startup."""
        await tracking_store.create_session("sleeping", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("running", "noop", "claude_agent_sdk", "opus")

        # One sleeping session with future wake time
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sleeping",
        )
        future_wake = datetime.now(UTC) + timedelta(hours=1)
        await tracking_store.set_next_wake_at("sleeping", cycle_id, future_wake)

        # One running session (no next_wake_at)
        cycle_id2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="running",
        )

        result = await tracking_store.reap_stale_sessions()
        # 2 sessions + 2 orphaned cycles
        assert result.reaped == 4
        # Neither was flagged by a shutdown: the process died under them.
        assert result.unclean_sessions == 2

        for sid in ("sleeping", "running"):
            session = await tracking_store.get_session(sid)
            assert session is not None
            assert session.status == SessionStatus.STOPPED

        for cid in (cycle_id, cycle_id2):
            cycle = await tracking_store.get_cycle(cid)
            assert cycle is not None
            assert cycle.status == CycleStatus.FAILED

    async def test_reap_stale_sessions_fails_orphaned_cycles(
        self, tracking_store: TrackingStore
    ) -> None:
        """Orphaned running cycles should be marked failed when their session is reaped."""
        await tracking_store.create_session("dead", "noop", "claude_agent_sdk", "opus")

        # Create a running cycle for the dead session
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="dead",
        )

        # Set next_wake_at far in the past so the session gets reaped
        past_wake = datetime.now(UTC) - timedelta(minutes=20)
        await tracking_store.set_next_wake_at("dead", cycle_id, past_wake)

        result = await tracking_store.reap_stale_sessions()
        # Session + cycle both reaped
        assert result.reaped == 2

        session = await tracking_store.get_session("dead")
        assert session is not None
        assert session.status == SessionStatus.STOPPED

        cycle = await tracking_store.get_cycle(cycle_id)
        assert cycle is not None
        assert cycle.status == CycleStatus.FAILED
        assert cycle.error == "Interrupted by system restart"

    async def test_reap_stale_sessions_reaps_ephemeral_workspaces(
        self,
        tracking_store: TrackingStore,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Stale non-AGENT agent_runs leave per-run workspaces at
        ``WORKSPACES_DIR / run.id`` (see role_run.py:144). reap_stale_sessions
        nukes them — mirroring the per-run finally-block cleanup that's
        skipped on SIGKILL — while leaving the AGENT session workspace
        untouched (it's keyed by session_id and may be resumed)."""
        workspaces_dir = tmp_path / "workspaces"
        monkeypatch.setattr("printer.tracking._sessions.WORKSPACES_DIR", workspaces_dir)
        workspaces_dir.mkdir()

        # Two stale ephemeral runs (different roles to prove agent_type-agnostic)
        for run_id, role in (
            ("dream-1", AgentRole.DREAMER),
            ("watch-1", AgentRole.WATCHER),
        ):
            await tracking_store.start_agent_run(
                run_id=run_id,
                agent_type=role,
                session_id=None,
                cycle_id=None,
                started_at=datetime.now(UTC),
            )
            ws = workspaces_dir / run_id
            ws.mkdir()
            (ws / "marker.txt").write_text("would-leak-on-crash")

        # An AGENT-style workspace at WORKSPACES_DIR / session_id — must NOT be reaped.
        await tracking_store.create_session("sess-keep", "noop", "claude_agent_sdk", "opus")
        cycle_id = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="sess-keep",
        )
        # cycle_id IS the AGENT's agent_run.id (orchestrator.py:675). The
        # workspace lives at WORKSPACES_DIR / session_id, not the run id —
        # create both to prove only the run-id-keyed one would be at risk.
        agent_workspace = workspaces_dir / "sess-keep"
        agent_workspace.mkdir()
        (agent_workspace / "session-state.txt").write_text("must-survive")

        await tracking_store.reap_stale_sessions()

        assert not (workspaces_dir / "dream-1").exists()
        assert not (workspaces_dir / "watch-1").exists()
        assert agent_workspace.exists()
        assert (agent_workspace / "session-state.txt").read_text() == "must-survive"
        # AGENT's agent_run.id == cycle_id; there's no dir at that path so the
        # rmtree would no-op anyway, but the agent_type filter is what makes
        # the contract explicit.
        assert not (workspaces_dir / cycle_id).exists()


class TestMarkSessionsForRestart:
    async def test_mark_stopped_sessions_for_restart(self, tracking_store: TrackingStore) -> None:
        """Flagged sessions are found by get_active_session_ids."""
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("s2", "noop", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        await tracking_store.complete_session("s2", SessionStatus.STOPPED)

        await tracking_store.mark_sessions_for_restart(["s1", "s2"])

        # Status stays STOPPED — the flag is orthogonal to status
        for sid in ("s1", "s2"):
            session = await tracking_store.get_session(sid)
            assert session is not None
            assert session.status == SessionStatus.STOPPED

        # get_active_session_ids should find them via restart_requested flag
        active = await tracking_store.get_active_session_ids()
        assert set(active) == {"s1", "s2"}

    async def test_mark_empty_list_is_noop(self, tracking_store: TrackingStore) -> None:
        """Empty list does nothing and does not error."""
        await tracking_store.mark_sessions_for_restart([])

    async def test_only_specified_sessions_are_marked(self, tracking_store: TrackingStore) -> None:
        """Sessions not in the list are not found by get_active_session_ids."""
        await tracking_store.create_session("keep", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("skip", "noop", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("keep", SessionStatus.STOPPED)
        await tracking_store.complete_session("skip", SessionStatus.STOPPED)

        await tracking_store.mark_sessions_for_restart(["keep"])

        active = await tracking_store.get_active_session_ids()
        assert active == ["keep"]

    async def test_reap_flags_swept_sessions_for_resume(
        self, tracking_store: TrackingStore
    ) -> None:
        """The sweep keeps the resume set in the DB until the resume loop consumes it."""
        await tracking_store.create_session("deployed", "noop", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("deployed", SessionStatus.STOPPED)
        await tracking_store.mark_sessions_for_restart(["deployed"])
        await tracking_store.create_session("killed", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("stopping", "noop", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_stopping("stopping")

        result = await tracking_store.reap_stale_sessions()

        assert result.unclean_sessions == 1
        assert sorted(await tracking_store.get_active_session_ids()) == ["deployed", "killed"]
        # Resuming clears the flag, whether or not the resume went through.
        await tracking_store.reopen_session("deployed", harness="claude_agent_sdk", model="opus")
        await tracking_store.clear_restart_requested("killed")
        await tracking_store.complete_session("deployed", SessionStatus.STOPPED)
        assert await tracking_store.get_active_session_ids() == []

    async def test_stopping_session_without_flag_not_resumed(
        self, tracking_store: TrackingStore
    ) -> None:
        """A session in STOPPING state (user-initiated) without the flag is not auto-resumed."""
        await tracking_store.create_session("s1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.mark_session_stopping("s1")

        active = await tracking_store.get_active_session_ids()
        assert active == []


class TestSessionLifecycleEvents:
    """The pause history that ``reopen_session`` used to destroy."""

    async def test_stop_and_resume_are_both_recorded(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.complete_session(
            "s1", SessionStatus.STOPPED, reason=StopReason.GRACEFUL
        )
        await tracking_store.reopen_session(
            "s1", harness="claude_agent_sdk", model="opus", reason=ResumeReason.OPERATOR
        )

        events = await tracking_store.get_session_lifecycle_events("s1")
        assert [(e.event, e.reason) for e in events] == [
            (LifecycleEvent.RESUMED, ResumeReason.OPERATOR.value),
            (LifecycleEvent.STOPPED, StopReason.GRACEFUL.value),
        ]

    async def test_resume_captures_pause_duration_before_it_is_erased(
        self, tracking_store: TrackingStore
    ) -> None:
        """``ended_at`` is the only record of the pause, and reopen clears it."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)
        # Backdate the stop by six days, as an operator pause would look.
        await backdate_session_end(tracking_store, "s1", days=6)

        await tracking_store.reopen_session("s1", harness="claude_agent_sdk", model="opus")

        session = await tracking_store.get_session("s1")
        assert session is not None
        assert session.ended_at is None  # erased, as before

        events = await tracking_store.get_session_lifecycle_events("s1")
        pause_seconds = events[0].details.pause_seconds
        assert pause_seconds is not None
        assert 5.9 < pause_seconds / 86400 < 6.1

    async def test_multiple_pauses_all_survive(self, tracking_store: TrackingStore) -> None:
        """A single ``last_paused_at`` column would lose everything but the last."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        for _ in range(3):
            await tracking_store.complete_session("s1", SessionStatus.STOPPED)
            await tracking_store.reopen_session("s1", harness="claude_agent_sdk", model="opus")

        events = await tracking_store.get_session_lifecycle_events("s1")
        assert len(events) == 6
        assert sum(e.event is LifecycleEvent.RESUMED for e in events) == 3

    async def test_repeat_stop_does_not_log_a_second_transition(
        self, tracking_store: TrackingStore
    ) -> None:
        """Force-stop runs the orchestrator finally *and* the manager cleanup."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.complete_session(
            "s1", SessionStatus.STOPPED, reason=StopReason.FORCE_STOP
        )
        session = await tracking_store.get_session("s1")
        assert session is not None
        first_ended_at = session.ended_at

        await tracking_store.complete_session(
            "s1", SessionStatus.STOPPED, reason=StopReason.GRACEFUL
        )

        events = await tracking_store.get_session_lifecycle_events("s1")
        assert [e.reason for e in events] == [StopReason.FORCE_STOP.value]
        session = await tracking_store.get_session("s1")
        assert session is not None
        assert session.ended_at == first_ended_at

    async def test_shutdown_is_distinguished_from_an_operator_stop(
        self, tracking_store: TrackingStore
    ) -> None:
        """A dashboard Stop All must not read as a missed wake.

        Both arrive at ``complete_session`` as an ordinary graceful stop; only
        the restart flag shutdown sets beforehand tells them apart.
        """
        await tracking_store.create_session("deploy", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.create_session("stopall", "strat-b", "claude_agent_sdk", "opus")
        await tracking_store.mark_sessions_for_restart(["deploy"])

        for sid in ("deploy", "stopall"):
            await tracking_store.complete_session(
                sid, SessionStatus.STOPPED, reason=StopReason.GRACEFUL
            )

        deploy = await tracking_store.get_session_lifecycle_events("deploy")
        assert [e.reason for e in deploy] == [StopReason.SHUTDOWN.value]
        # ...and the deploy stop stays out of the operator-pause view entirely.
        assert (
            await tracking_store.get_session_lifecycle_events("deploy", exclude_deploy_churn=True)
            == []
        )

        stopall = await tracking_store.get_session_lifecycle_events("stopall")
        assert [e.reason for e in stopall] == [StopReason.GRACEFUL.value]

    async def test_reap_records_restart_intent(self, tracking_store: TrackingStore) -> None:
        """``restart_requested`` separates a clean deploy from a crash, read before the reap."""
        await tracking_store.create_session("deployed", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.create_session("crashed", "strat-b", "claude_agent_sdk", "opus")
        await tracking_store.mark_sessions_for_restart(["deployed"])

        await tracking_store.reap_stale_sessions()

        for sid, expected in (("deployed", True), ("crashed", False)):
            events = await tracking_store.get_session_lifecycle_events(sid)
            assert [e.reason for e in events] == [StopReason.REAPED_ON_BOOT.value]
            assert events[0].details.restart_requested is expected

    async def test_churn_is_excluded_only_on_request(self, tracking_store: TrackingStore) -> None:
        """Restart pairs outnumber operator pauses ~10:1 and would bury them.

        The default stays the whole record, so a caller asking why a session
        last stopped is never silently handed ``[]`` for an ordinary deploy.
        """
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.reap_stale_sessions()
        await tracking_store.reopen_session(
            "s1", harness="claude_agent_sdk", model="opus", reason=ResumeReason.AUTO_RESUME_BOOT
        )
        await tracking_store.complete_session(
            "s1", SessionStatus.STOPPED, reason=StopReason.GRACEFUL
        )

        assert len(await tracking_store.get_session_lifecycle_events("s1")) == 3
        operator_only = await tracking_store.get_session_lifecycle_events(
            "s1", exclude_deploy_churn=True
        )
        assert [e.reason for e in operator_only] == [StopReason.GRACEFUL.value]

    async def test_delete_session_removes_lifecycle_rows(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)

        assert await tracking_store.delete_session("s1") is True
        assert await tracking_store.get_session_lifecycle_events("s1") == []


class TestResumeSession:
    async def test_reopen_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.complete_session("s1", SessionStatus.STOPPED)

        # Strategy config changed while stopped — reopen refreshes harness/model.
        await tracking_store.reopen_session("s1", harness="claude_agent_sdk", model="opus-4-8")
        session = await tracking_store.get_session("s1")
        assert session is not None
        assert session.status == SessionStatus.RUNNING
        assert session.ended_at is None
        assert session.next_wake_at is None
        assert session.harness == "claude_agent_sdk"
        assert session.model == "opus-4-8"

    async def test_streaks_survive_a_boot_but_not_an_operator_resume(
        self, tracking_store: TrackingStore
    ) -> None:
        """An operator resume is a deliberate retry; a restart carries both
        streak starts on, and the failure streak's reason with them."""
        capped = datetime(2026, 10, 2, 20, 0, tzinfo=UTC)
        failing = datetime(2026, 10, 3, 6, 30, tzinfo=UTC)
        why = "cycle setup failed: example broker error 401"
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.set_streak_starts(
            "s1",
            rate_limited_since=capped,
            failing_since=failing,
            failing_reason=why,
        )

        async def resume(
            reason: ResumeReason,
        ) -> tuple[datetime | None, datetime | None, str | None]:
            await tracking_store.complete_session("s1", SessionStatus.STOPPED)
            await tracking_store.reopen_session(
                "s1", harness="claude_agent_sdk", model="opus", reason=reason
            )
            session = await tracking_store.get_session("s1")
            assert session is not None
            return session.rate_limited_since, session.failing_since, session.failing_reason

        assert await resume(ResumeReason.AUTO_RESUME_BOOT) == (capped, failing, why)
        assert await resume(ResumeReason.OPERATOR) == (None, None, None)

    async def test_set_streak_starts_round_trips_and_clears(
        self, tracking_store: TrackingStore
    ) -> None:
        failing = datetime(2026, 10, 3, 6, 30, tzinfo=UTC)
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.set_streak_starts(
            "s1", rate_limited_since=None, failing_since=failing, failing_reason="example error"
        )
        session = await tracking_store.get_session("s1")
        assert session is not None
        assert (session.rate_limited_since, session.failing_since, session.failing_reason) == (
            None,
            failing,
            "example error",
        )
        await tracking_store.set_streak_starts(
            "s1", rate_limited_since=None, failing_since=None, failing_reason=None
        )
        session = await tracking_store.get_session("s1")
        assert session is not None
        assert (session.failing_since, session.failing_reason) == (None, None)

    async def test_reopen_only_affects_stopped(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        # s1 is running — reopen should be a no-op
        await tracking_store.reopen_session("s1", harness="claude_agent_sdk", model="opus")
        session = await tracking_store.get_session("s1")
        assert session is not None
        assert session.status == SessionStatus.RUNNING

    async def test_get_last_report_cycle_with_structured_output(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        report_json = json.dumps({"summary": "bought AAPL", "wait_seconds": 300})
        await tracking_store.complete_cycle(
            cid, CycleStatus.COMPLETED, structured_output=report_json
        )

        cycle = await tracking_store.get_last_report_cycle("s1")
        assert cycle is not None
        assert cycle.id == cid
        assert cycle.structured_output == report_json
        assert cycle.ended_at is not None

    async def test_get_last_report_cycle_no_structured_output(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)

        assert await tracking_store.get_last_report_cycle("s1") is None

    async def test_get_last_report_cycle_empty_session(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.get_last_report_cycle("nonexistent") is None

    @pytest.mark.parametrize("status", [CycleStatus.FAILED, CycleStatus.RATE_LIMITED])
    async def test_get_last_report_cycle_skips_attempts_without_output(
        self, tracking_store: TrackingStore, status: CycleStatus
    ) -> None:
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        report_json = json.dumps({"summary": "good cycle"})
        await tracking_store.complete_cycle(
            c1, CycleStatus.COMPLETED, structured_output=report_json
        )
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        await tracking_store.complete_cycle(c2, status)

        cycle = await tracking_store.get_last_report_cycle("s1")
        assert cycle is not None
        assert cycle.id == c1
        assert cycle.structured_output == report_json

    async def test_get_last_report_cycle_prefers_newer_salvaged_output(
        self, tracking_store: TrackingStore
    ) -> None:
        """A timed-out/cancelled cycle can carry a salvaged report — resume
        should read it over the older completed cycle's."""
        await tracking_store.create_session("s1", "strat-a", "claude_agent_sdk", "opus")
        c1 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        await tracking_store.complete_cycle(
            c1, CycleStatus.COMPLETED, structured_output=json.dumps({"summary": "old plan"})
        )
        c2 = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id="s1",
        )
        salvaged = json.dumps({"summary": "new plan, submitted before timeout"})
        await tracking_store.complete_cycle(
            c2, CycleStatus.FAILED, error="Agent timed out", structured_output=salvaged
        )

        cycle = await tracking_store.get_last_report_cycle("s1")
        assert cycle is not None
        assert cycle.id == c2
        assert cycle.structured_output == salvaged

    async def test_complete_cycle_with_structured_output(
        self, tracking_store: TrackingStore
    ) -> None:
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        report_json = json.dumps({"summary": "test", "wait_seconds": 60})
        await tracking_store.complete_cycle(
            cid, CycleStatus.COMPLETED, structured_output=report_json
        )

        cycle = await tracking_store.get_cycle(cid)
        assert cycle is not None
        assert cycle.structured_output == report_json

    async def test_structured_output_defaults_none(self, tracking_store: TrackingStore) -> None:
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
        )
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)

        cycle = await tracking_store.get_cycle(cid)
        assert cycle is not None
        assert cycle.structured_output is None


class TestDeleteSession:
    async def test_delete_stopped_session(self, tracking_store: TrackingStore) -> None:
        """Deleting a stopped session removes all related data."""
        sid = "sess_delete"
        await tracking_store.create_session(sid, "test-strategy", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=sid,
            strategy_name="test-strategy",
        )
        await tracking_store.record_session_order(
            order_id="ord-del-1",
            client_order_id="ptr-sessdel-ord-del-1",
            session_id=sid,
            strategy_name="test-strategy",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
            order_type="market",
            cycle_id=cid,
        )
        await tracking_store.log_tool_call(cid, "get_account", "{}", 100)
        await tracking_store.append_event(cid, seq=0, event_type="text", content="Some output")
        await tracking_store.log_portfolio_snapshot(
            cycle_id=cid,
            equity=Decimal("10000"),
            buying_power=Decimal("5000"),
            total_pnl=Decimal("100"),
            session_id=sid,
        )
        await tracking_store.save_note(sid, "key1", "value1")
        await tracking_store.record_fill_atomic(
            order_id="ord-del-1",
            filled_qty=Decimal("10"),
            filled_avg_price=Decimal("150.00"),
            qty=Decimal("10"),
            avg_entry_price=Decimal("150.00"),
            realized_pnl=Decimal("-0.05"),
            total_fees=Decimal("0.05"),
            fill_event_id="fill-del-1",
            fill_qty=Decimal("10"),
            fill_price=Decimal("150.00"),
            fill_fee=Decimal("0.05"),
            fill_fee_in_base=Decimal("0"),
        )
        await tracking_store.apply_fee_correction(order_id="ord-del-1", total_fees=Decimal("0.04"))
        await tracking_store.record_income(
            IncomeActivity(
                activity_id="div-del-1",
                activity_type="DIV",
                symbol="AAPL",
                pay_date=date(2026, 12, 4),
                net_amount=Decimal("2.5"),
                per_share_amount=Decimal("0.25"),
                account_qty=Decimal("10"),
                record_date=date(2026, 11, 16),
                description="Cash DIV",
            ),
            status="matched",
            income_credits=[
                IncomeCredit(
                    id="ic-del-1",
                    activity_id="div-del-1",
                    session_id=sid,
                    symbol="AAPL",
                    qty=Decimal("10"),
                    amount=Decimal("2.5"),
                    credited_at=datetime.now(UTC),
                )
            ],
        )

        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)

        async def journal_rows(table: str) -> int:
            return await tracking_store._count(
                f"SELECT COUNT(*) FROM {table} WHERE session_id = ?", (sid,)
            )

        assert await journal_rows("order_versions") == 2
        assert await journal_rows("fee_corrections") == 1
        assert await journal_rows("income_credits") == 1

        result = await tracking_store.delete_session(sid)
        assert result is True

        # Verify everything is gone
        assert await tracking_store.get_session(sid) is None
        assert await tracking_store.list_cycles(session_id=sid) == []
        assert await tracking_store.get_orders(cid) == []
        assert await tracking_store.get_tool_calls(cid) == []
        assert await tracking_store.get_portfolio_snapshots(session_id=sid) == []
        assert await tracking_store.get_notes(sid) == []
        assert await journal_rows("fill_events") == 0
        assert await journal_rows("order_versions") == 0
        assert await journal_rows("fee_corrections") == 0
        assert await journal_rows("income_credits") == 0

    async def test_delete_session_cascades_running_memory_and_screens(
        self, tracking_store: TrackingStore
    ) -> None:
        """Deleting a session removes running_memory_history, dream_screens, and cycle_events."""
        sid = "sess_cascade"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=sid,
            strategy_name="test",
        )
        from tests.helpers import seed_dream_screen

        await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            content="Memory v1",
            cycle_id=cid,
            cycle_number=1,
            run_id="rmh-1",
        )
        await seed_dream_screen(
            tracking_store, sid, cid, approved=False, reason="Not enough", run_id="ds-1"
        )

        # Write cycle_events for the running memory entry and dream screen
        await tracking_store.append_event(
            "rmh-1", seq=0, event_type="text", content="Light dream output"
        )
        await tracking_store.append_event(
            "ds-1", seq=0, event_type="text", content="Screen reasoning"
        )

        # Verify events exist before delete
        assert await live_output(tracking_store, "rmh-1") == "Light dream output"
        assert await live_output(tracking_store, "ds-1") == "Screen reasoning"

        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        await tracking_store.delete_session(sid)

        assert await tracking_store.count_running_memory_history(sid) == 0
        assert await tracking_store.count_session_dream_screens(sid) == 0

        # Verify cycle_events for both run_ids are also deleted
        assert await live_output(tracking_store, "rmh-1") == ""
        assert await live_output(tracking_store, "ds-1") == ""

    async def test_delete_session_removes_cycle_start_hook_calls(
        self, tracking_store: TrackingStore
    ) -> None:
        """The hook's tool calls carry its run, never a cycle, even once the
        run row is linked to the cycle it fed."""
        sid = "sess_hook"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        async with tracking_store.agent_run(
            agent_type=AgentRole.HOOK, session_id=sid, cycle_id=None
        ) as hook:
            await tracking_store.log_tool_call(
                None, "get_positions", "{}", 3, role=AgentRole.HOOK, run_id=hook.id
            )
        cid = await tracking_store.create_cycle(
            harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id=sid
        )
        await tracking_store.update_agent_run(hook.id, cycle_id=cid)
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)

        assert await tracking_store.delete_session(sid) is True

        assert await tracking_store._count("SELECT COUNT(*) FROM tool_calls", ()) == 0

    async def test_delete_session_binds_no_variable_per_run(
        self, tracking_store: TrackingStore
    ) -> None:
        """A long-lived session has tens of thousands of runs, more than some
        SQLite builds bind in one statement (32,766 on macOS)."""
        sid = "sess_long"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        for _ in range(3):
            cid = await seed_cycle(tracking_store, sid)
            await tracking_store.log_tool_call(cid, "get_account", "{}", 1, run_id=cid)
            await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        conn = tracking_store._conn
        await conn._execute(conn._conn.setlimit, sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 2)

        assert await tracking_store.delete_session(sid) is True

        for table in ("agent_runs", "cycles", "tool_calls", "cycle_events"):
            assert await tracking_store._count(f"SELECT COUNT(*) FROM {table}", ()) == 0

    async def test_delete_running_session_rejected(self, tracking_store: TrackingStore) -> None:
        """Cannot delete a running session."""
        sid = "sess_running"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        result = await tracking_store.delete_session(sid)
        assert result is False
        assert await tracking_store.get_session(sid) is not None

    async def test_delete_nonexistent_session(self, tracking_store: TrackingStore) -> None:
        """Deleting a nonexistent session returns False."""
        result = await tracking_store.delete_session("does-not-exist")
        assert result is False

    async def test_delete_does_not_affect_other_sessions(
        self, tracking_store: TrackingStore
    ) -> None:
        """Deleting one session leaves other sessions intact."""
        sid1 = "sess_keep"
        sid2 = "sess_delete"
        await tracking_store.create_session(sid1, "s1", "claude_agent_sdk", "opus")
        await tracking_store.create_session(sid2, "s2", "claude_agent_sdk", "opus")
        await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=sid1,
        )
        await tracking_store.create_cycle(
            harness="claude_agent_sdk",
            model="opus",
            agent_role=AgentRole.AGENT,
            session_id=sid2,
        )
        await tracking_store.complete_session(sid2, SessionStatus.STOPPED)

        result = await tracking_store.delete_session(sid2)
        assert result is True

        assert await tracking_store.get_session(sid1) is not None
        assert len(await tracking_store.list_cycles(session_id=sid1)) == 1
        assert await tracking_store.get_session(sid2) is None


async def _columns_named(store: TrackingStore, *names: str) -> set[tuple[str, str]]:
    """Every (table, column) in the live schema named *name* or ``*_name`` for one of *names*."""
    suffixes = tuple(f"_{n}" for n in names)
    found: set[tuple[str, str]] = set()
    cursor = await store._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    for (table,) in await cursor.fetchall():
        info = await (await store._conn.execute(f"PRAGMA table_info({table})")).fetchall()
        found |= {
            (table, c["name"]) for c in info if c["name"] in names or c["name"].endswith(suffixes)
        }
    return found


async def _run_keyed_columns(store: TrackingStore) -> set[tuple[str, str]]:
    """Every (table, column) in the live schema holding a run's id: each run- or
    cycle-id column, and the id of each table a view joins to agent_runs."""
    found = await _columns_named(store, "run_id", "cycle_id")
    cursor = await store._conn.execute("SELECT sql FROM sqlite_master WHERE type = 'view'")
    for (sql,) in await cursor.fetchall():
        if "agent_runs" in sql:
            joined = re.findall(r"\b(?:FROM|JOIN)\s+(\w+)", sql)
            found |= {(t, "id") for t in joined if t != "agent_runs"}
    return found


async def _seed_row(store: TrackingStore, table: str, column: str, value: str) -> None:
    """Insert a row with *column* = *value* unless one exists, filling every
    other required column and creating the foreign-key parents it needs."""
    conn = store._conn
    if await store._count(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (value,)):
        return
    values: dict[str, object] = {column: value}
    for fk in await (await conn.execute(f"PRAGMA foreign_key_list({table})")).fetchall():
        parent = values.setdefault(fk["from"], f"{table}.{fk['from']}")
        await _seed_row(store, fk["table"], fk["to"], str(parent))
    for col in await (await conn.execute(f"PRAGMA table_info({table})")).fetchall():
        if col["name"] not in values and col["notnull"] and col["dflt_value"] is None:
            values[col["name"]] = 0 if "INT" in col["type"] else f"{table}.{col['name']}"
    names = ", ".join(values)
    marks = ", ".join("?" * len(values))
    await conn.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(values.values()))


class TestRunCascade:
    """Deleting runs takes every row keyed to them. The run-keyed columns come
    from the live schema by name (extension tables through their view onto
    agent_runs), so a new one must be classified before it can be left
    behind, as tool_calls once were."""

    async def test_every_run_keyed_column_is_a_child_or_a_link(
        self, tracking_store: TrackingStore
    ) -> None:
        children = set(RUN_CHILD_COLUMNS)
        assert not children & RUN_LINK_COLUMNS
        assert await _run_keyed_columns(tracking_store) == children | RUN_LINK_COLUMNS

    async def test_session_delete_deletes_every_row_of_its_runs(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = "sess_cascade_all"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        cid = await seed_cycle(tracking_store, sid)
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED)
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        children = sorted(await _run_keyed_columns(tracking_store) - RUN_LINK_COLUMNS)
        for table, column in children:
            await _seed_row(tracking_store, table, column, cid)

        await tracking_store.delete_session(sid)

        left = [
            (table, column)
            for table, column in children
            if await tracking_store._count(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (cid,)
            )
        ]
        assert left == []


class TestSessionCascade:
    """Deleting a session takes every row keyed to it. The session-keyed columns
    come from the live schema, so a new one must be classified as a child or a
    link before a session delete can leave its rows behind."""

    async def test_every_session_keyed_column_is_a_child_or_a_link(
        self, tracking_store: TrackingStore
    ) -> None:
        assert not set(SESSION_CHILD_TABLES) & SESSION_LINK_TABLES
        # agent_runs rows go through the run cascade.
        tables = {*SESSION_CHILD_TABLES, *SESSION_LINK_TABLES, "agent_runs"}
        assert await _columns_named(tracking_store, "session_id") == {
            (table, "session_id") for table in tables
        }

    async def test_delete_session_deletes_every_child_row_and_keeps_links(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = "sess_cascade_tables"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        keyed = sorted(await _columns_named(tracking_store, "session_id"))
        with unguarded(tracking_store):
            for table, column in keyed:
                await _seed_row(tracking_store, table, column, sid)

        assert await tracking_store.delete_session(sid) is True

        left = {
            table
            for table, column in keyed
            if await tracking_store._count(
                f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (sid,)
            )
        }
        assert left == SESSION_LINK_TABLES


class TestFillEvents:
    """Tests for fill event recording and querying."""

    async def _seed_fill_event(
        self,
        store: TrackingStore,
        *,
        order_id: str = "ord-1",
        session_id: str = "sess1",
        symbol: str = "AAPL",
        fill_event_id: str = "fe-1",
        fill_side: str = "buy",
        fill_qty: str = "5",
        fill_price: str = "150.00",
        fill_total_qty: str = "10",
    ) -> None:
        """Insert an order then call record_fill_atomic with a fill event."""
        await store.record_session_order(
            order_id=order_id,
            client_order_id=f"ptr-{session_id[:8]}-{order_id}",
            session_id=session_id,
            strategy_name="noop",
            symbol=symbol,
            side=fill_side,
            qty=Decimal(fill_total_qty),
            order_type="limit",
            limit_price=Decimal("151.00"),
        )
        await store.record_fill_atomic(
            order_id=order_id,
            filled_qty=Decimal(fill_qty),
            filled_avg_price=Decimal(fill_price),
            qty=Decimal(fill_qty),
            avg_entry_price=Decimal(fill_price),
            realized_pnl=Decimal("0"),
            total_fees=Decimal("0"),
            fill_event_id=fill_event_id,
            fill_qty=Decimal(fill_qty),
            fill_price=Decimal(fill_price),
            fill_fee=Decimal("0"),
            fill_fee_in_base=Decimal("0"),
        )

    async def test_fill_events_symbol_filter_matches_both_prediction_books(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(
            tracking_store, order_id="o-yes", symbol="KXBTC-26MAR:yes", fill_event_id="fe-yes"
        )
        await self._seed_fill_event(
            tracking_store, order_id="o-no", symbol="KXBTC-26MAR:no", fill_event_id="fe-no"
        )
        await self._seed_fill_event(
            tracking_store, order_id="o-other", symbol="KXBTC-26MAR-T5:yes", fill_event_id="fe-x"
        )

        # A bare ticker covers both books and the markets filed under it.
        family = await tracking_store.get_fill_events("sess1", symbols=["KXBTC-26MAR"])
        assert {e.id for e in family} == {"fe-yes", "fe-no", "fe-x"}
        one = await tracking_store.get_fill_events("sess1", symbols=["KXBTC-26MAR:no"])
        assert {e.id for e in one} == {"fe-no"}

    @pytest.mark.parametrize(
        ("symbol", "expected"),
        [
            ("KXSAMPLEGAS", {"fe-feb", "fe-mar"}),  # series
            ("KXSAMPLEGAS-27FEB26", {"fe-feb"}),  # event
            ("KXSAMPLEG", set()),  # not a whole ticker segment
            ("BRK", set()),  # BRK.B isn't filed under BRK
            ("BRK.B", {"fe-brk"}),
        ],
    )
    async def test_fill_events_series_and_event_tickers_cover_their_markets(
        self, tracking_store: TrackingStore, symbol: str, expected: set[str]
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for fid, sym in (
            ("fe-feb", "KXSAMPLEGAS-27FEB26-T5.4:no"),
            ("fe-mar", "KXSAMPLEGAS-27MAR26-T5.5:yes"),
            ("fe-other", "KXSAMPLEGASX-27FEB26-T1:yes"),
            ("fe-brk", "BRK.B"),
        ):
            await self._seed_fill_event(
                tracking_store, order_id=f"o-{fid}", symbol=sym, fill_event_id=fid
            )

        events = await tracking_store.get_fill_events("sess1", symbols=[symbol])
        assert {e.id for e in events} == expected

    async def test_record_fill_atomic_creates_fill_event(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(tracking_store)

        events = await tracking_store.get_fill_events("sess1")
        assert len(events) == 1
        e = events[0]
        assert e.id == "fe-1"
        assert e.order_id == "ord-1"
        assert e.symbol == "AAPL"
        assert e.side == "buy"
        assert e.fill_qty == Decimal("5")
        assert e.fill_price == Decimal("150.00")
        assert e.order_type == "limit"
        assert e.limit_price == Decimal("151.00")

    async def test_get_fill_events_since_filters_by_timestamp(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(tracking_store, fill_event_id="fe-1", order_id="ord-1")

        # Get timestamp of the first event, then insert another
        events = await tracking_store.get_fill_events("sess1")
        cutoff = events[0].timestamp

        await self._seed_fill_event(
            tracking_store,
            fill_event_id="fe-2",
            order_id="ord-2",
            symbol="MSFT",
            fill_price="300.00",
        )

        # Only the second event should appear (strictly after cutoff)
        recent = await tracking_store.get_fill_events_since("sess1", cutoff)
        assert len(recent) == 1
        assert recent[0].id == "fe-2"
        # A bound in another zone is the same instant, normalized before the text compare.
        eastern = cutoff.astimezone(timezone(timedelta(hours=-5)))
        assert [e.id for e in await tracking_store.get_fill_events_since("sess1", eastern)] == [
            "fe-2"
        ]

    async def test_get_fill_events_with_symbol_filter(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(
            tracking_store, fill_event_id="fe-1", order_id="ord-1", symbol="AAPL"
        )
        await self._seed_fill_event(
            tracking_store, fill_event_id="fe-2", order_id="ord-2", symbol="MSFT"
        )

        events = await tracking_store.get_fill_events("sess1", symbols=["MSFT"])
        assert len(events) == 1
        assert events[0].symbol == "MSFT"

    async def test_get_fill_events_with_order_id_filter(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(tracking_store, fill_event_id="fe-1", order_id="ord-1")
        await self._seed_fill_event(tracking_store, fill_event_id="fe-2", order_id="ord-2")

        events = await tracking_store.get_fill_events("sess1", order_id="ord-2")
        assert len(events) == 1
        assert events[0].order_id == "ord-2"

    async def test_get_fill_events_pagination(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for i in range(5):
            await self._seed_fill_event(
                tracking_store,
                fill_event_id=f"fe-{i}",
                order_id=f"ord-{i}",
                symbol="AAPL",
            )

        page1 = await tracking_store.get_fill_events("sess1", limit=2, offset=0)
        page2 = await tracking_store.get_fill_events("sess1", limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 2
        # Pages should have different events
        assert {e.id for e in page1} & {e.id for e in page2} == set()

    async def test_get_all_fill_events_cross_session(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "strat-a", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "strat-b", "claude_agent_sdk", "opus")
        await self._seed_fill_event(
            tracking_store, fill_event_id="fe-1", order_id="ord-1", session_id="sess1"
        )
        await self._seed_fill_event(
            tracking_store, fill_event_id="fe-2", order_id="ord-2", session_id="sess2"
        )

        events = await tracking_store.get_all_fill_events()
        assert len(events) == 2
        session_ids = {e.session_id for e in events}
        assert session_ids == {"sess1", "sess2"}
        # Most recent first
        assert events[0].timestamp >= events[1].timestamp

    async def test_get_all_fill_events_pagination(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        for i in range(3):
            await self._seed_fill_event(
                tracking_store, fill_event_id=f"fe-{i}", order_id=f"ord-{i}"
            )
        page1 = await tracking_store.get_all_fill_events(limit=2, offset=0)
        page2 = await tracking_store.get_all_fill_events(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1
        assert {e.id for e in page1} & {e.id for e in page2} == set()

    async def test_count_all_fill_events(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.count_all_fill_events() == 0
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await self._seed_fill_event(tracking_store, fill_event_id="fe-1", order_id="ord-1")
        await self._seed_fill_event(tracking_store, fill_event_id="fe-2", order_id="ord-2")
        assert await tracking_store.count_all_fill_events() == 2


class TestReplacementFillChecked:
    """Tests for replacement_fill_checked tracking on orders."""

    async def test_get_unchecked_replaced_orders(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="ptr-sess1---ord-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
        )
        # Mark as replaced with checked=0
        await tracking_store.update_session_order(
            "ord-1", status="replaced", replacement_fill_checked=0
        )

        unchecked = await tracking_store.get_unchecked_replaced_orders(None)
        assert len(unchecked) == 1
        assert unchecked[0].order_id == "ord-1"
        assert unchecked[0].replacement_fill_checked == 0

    async def test_get_unchecked_replaced_orders_session_filter(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.create_session("sess2", "noop", "claude_agent_sdk", "opus")

        for sid, oid in [("sess1", "ord-1"), ("sess2", "ord-2")]:
            await tracking_store.record_session_order(
                order_id=oid,
                client_order_id=f"ptr-{sid[:8]}-{oid}",
                session_id=sid,
                strategy_name="noop",
                symbol="AAPL",
                side="buy",
                qty=Decimal("10"),
            )
            await tracking_store.update_session_order(
                oid, status="replaced", replacement_fill_checked=0
            )

        # Filter to sess1 only
        unchecked = await tracking_store.get_unchecked_replaced_orders({"sess1"})
        assert len(unchecked) == 1
        assert unchecked[0].session_id == "sess1"

    async def test_update_replacement_fill_checked(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await tracking_store.record_session_order(
            order_id="ord-1",
            client_order_id="ptr-sess1---ord-1",
            session_id="sess1",
            strategy_name="noop",
            symbol="AAPL",
            side="buy",
            qty=Decimal("10"),
        )
        await tracking_store.update_session_order(
            "ord-1", status="replaced", replacement_fill_checked=0
        )
        # Now mark as checked
        await tracking_store.update_session_order("ord-1", replacement_fill_checked=1)

        unchecked = await tracking_store.get_unchecked_replaced_orders(None)
        assert len(unchecked) == 0


class TestPositionOpenedAt:
    """Tests for the opened_at column on session_positions."""

    async def test_opened_at_set_on_first_upsert(self, tracking_store: TrackingStore) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="10",
            avg_entry_price="150.00",
            realized_pnl="0",
        )

        row = await tracking_store.get_session_position("sess1", "AAPL")
        assert row is not None
        assert row["opened_at"] is not None

    async def test_opened_at_preserved_on_update_nonzero(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="10",
            avg_entry_price="150.00",
            realized_pnl="0",
        )
        row1 = await tracking_store.get_session_position("sess1", "AAPL")
        assert row1 is not None
        original_opened_at = row1["opened_at"]

        # Update with different qty (still non-zero) — opened_at should NOT change
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="20",
            avg_entry_price="155.00",
            realized_pnl="0",
        )
        row2 = await tracking_store.get_session_position("sess1", "AAPL")
        assert row2 is not None
        assert row2["opened_at"] == original_opened_at

    async def test_opened_at_resets_when_position_was_zero(
        self, tracking_store: TrackingStore
    ) -> None:
        await tracking_store.create_session("sess1", "noop", "claude_agent_sdk", "opus")
        # Create position
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="10",
            avg_entry_price="150.00",
            realized_pnl="0",
        )
        row1 = await tracking_store.get_session_position("sess1", "AAPL")
        assert row1 is not None
        original_opened_at = row1["opened_at"]

        # Close position (qty=0)
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="0",
            avg_entry_price="150.00",
            realized_pnl="50.00",
        )

        # Re-open position — opened_at should be reset
        await seed_position(
            tracking_store,
            session_id="sess1",
            symbol="AAPL",
            qty="5",
            avg_entry_price="160.00",
            realized_pnl="50.00",
        )
        row3 = await tracking_store.get_session_position("sess1", "AAPL")
        assert row3 is not None
        assert row3["opened_at"] is not None
        assert row3["opened_at"] != original_opened_at


class TestContextManager:
    async def test_context_manager_closes_connection(self, tracking_store: TrackingStore) -> None:
        # Use the existing tracking_store just to verify context manager behavior
        # by creating a second store in a temp dir
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            async with await TrackingStore.create(db_path=Path(tmp) / "test.db") as store:
                cid = await store.create_cycle(
                    harness="test", model="test", agent_role=AgentRole.AGENT
                )
                assert cid
            # Verify connection is closed by trying to use it
            with pytest.raises(ValueError):
                await store.create_cycle(harness="test", model="test", agent_role=AgentRole.AGENT)

    async def test_multi_market_positions_found_by_market_filter(
        self, tracking_store: TrackingStore
    ) -> None:
        """Multi-market sessions must be matched by INSTR, not SQL IN."""
        # Create a multi-market session (stored as "crypto,stocks")
        await tracking_store.create_session(
            "sess-mm",
            "multi",
            "claude_agent_sdk",
            "opus",
            market=frozenset({MarketType.STOCKS, MarketType.CRYPTO}),
        )
        await seed_position(tracking_store, "sess-mm", "AAPL", "10", "150.00", "0")
        await seed_position(tracking_store, "sess-mm", "BTC/USD", "0.5", "60000", "0")

        # Filtering by STOCKS should include the multi-market session
        by_stocks = await tracking_store.get_all_virtual_positions_by_symbol(
            markets={MarketType.STOCKS}
        )
        assert "AAPL" in by_stocks
        assert "BTC/USD" in by_stocks  # same session, both positions returned

        # Filtering by CRYPTO should also include it
        by_crypto = await tracking_store.get_all_virtual_positions_by_symbol(
            markets={MarketType.CRYPTO}
        )
        assert "BTC/USD" in by_crypto

        # Filtering by EVENTS should NOT include it
        by_events = await tracking_store.get_all_virtual_positions_by_symbol(
            markets={MarketType.PREDICTION}
        )
        assert len(by_events) == 0

    async def test_context_manager_on_exception(self, tracking_store: TrackingStore) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            try:
                async with await TrackingStore.create(db_path=Path(tmp) / "test.db") as store:
                    await store.create_cycle(
                        harness="test", model="test", agent_role=AgentRole.AGENT
                    )
                    raise RuntimeError("test error")
            except RuntimeError:
                pass
            # Connection should still be closed
            with pytest.raises(ValueError):
                await store.create_cycle(harness="test", model="test", agent_role=AgentRole.AGENT)


class TestPendingBuyNotional:
    """Event-exposure cap values resting NO buys at their true cost (1 - yes_price)."""

    async def test_no_buy_valued_at_complement(self, tracking_store: TrackingStore) -> None:
        await tracking_store.record_session_order(
            order_id="o1",
            client_order_id="c1",
            session_id="sess-no",
            strategy_name="kalshi",
            symbol="MKT:no",
            side="buy",
            qty=Decimal("10"),
            limit_price=Decimal("0.30"),
            status="submitted",
        )
        totals = await tracking_store.get_pending_buy_notional_by_symbol("sess-no")
        assert totals["MKT:no"] == Decimal("7.00")  # 10 * (1 - 0.30)

    async def test_yes_buy_valued_at_price(self, tracking_store: TrackingStore) -> None:
        await tracking_store.record_session_order(
            order_id="o2",
            client_order_id="c2",
            session_id="sess-yes",
            strategy_name="kalshi",
            symbol="MKT:yes",
            side="buy",
            qty=Decimal("10"),
            limit_price=Decimal("0.30"),
            status="submitted",
        )
        totals = await tracking_store.get_pending_buy_notional_by_symbol("sess-yes")
        assert totals["MKT:yes"] == Decimal("3.00")  # 10 * 0.30

    async def test_options_buy_not_double_multiplied(self, tracking_store: TrackingStore) -> None:
        """Stored option prices are already per-contract (premium x 100) — the
        notional must not re-apply the contract multiplier."""
        await tracking_store.record_session_order(
            order_id="o3",
            client_order_id="c3",
            session_id="sess-opt",
            strategy_name="options",
            symbol="SPY250127C00608000",
            side="buy",
            qty=Decimal("1"),
            limit_price=Decimal("150"),  # $1.50 premium stored as per-contract 150
            status="submitted",
        )
        totals = await tracking_store.get_pending_buy_notional_by_symbol("sess-opt")
        assert totals["SPY250127C00608000"] == Decimal("150")  # not 15,000


class TestWriteSerialization:
    """Single-statement writes serialize against open transactions so they can't be
    folded into another coroutine's transaction and lost on rollback."""

    async def test_bare_write_survives_concurrent_transaction_rollback(
        self, tracking_store: TrackingStore
    ) -> None:
        store = tracking_store

        async def bare() -> None:
            await store.log_tool_call(
                cycle_id=None, tool_name="bare_probe", args_json="{}", duration_ms=1
            )

        task: asyncio.Task[None] | None = None
        with pytest.raises(RuntimeError):
            async with store._transaction():
                await store._conn.execute(
                    "INSERT INTO tool_calls "
                    "(id, cycle_id, timestamp, tool_name, args_json, duration_ms, "
                    "error, result_text, role, run_id, subagent_name) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        "txrow",
                        None,
                        "2026-01-01T00:00:00Z",
                        "tx_probe",
                        "{}",
                        1,
                        None,
                        None,
                        "agent",
                        "",
                        "",
                    ),
                )
                # Launch a bare write that must block on the write lock, not interleave.
                task = asyncio.create_task(bare())
                await asyncio.sleep(0.05)
                raise RuntimeError("rollback")

        assert task is not None
        await task

        cur = await store._conn.execute(
            "SELECT tool_name FROM tool_calls WHERE tool_name IN ('bare_probe', 'tx_probe')"
        )
        names = {r[0] for r in await cur.fetchall()}
        assert "bare_probe" in names  # bare write survived the rollback
        assert "tx_probe" not in names  # transaction row was rolled back

    async def test_write_reenters_open_transaction_same_task(
        self, tracking_store: TrackingStore
    ) -> None:
        """A _write issued by the same task that holds an open _transaction must
        re-enter (not deadlock) and join that transaction — so it rolls back with
        it. This is the create_cycle/complete_cycle path (they call _write-using
        helpers inside a transaction)."""
        store = tracking_store

        with pytest.raises(RuntimeError):
            async with store._transaction():
                # nested single-statement write via the locked helper, same task
                await store.log_tool_call(
                    cycle_id=None, tool_name="nested_probe", args_json="{}", duration_ms=1
                )
                raise RuntimeError("rollback")

        cur = await store._conn.execute(
            "SELECT COUNT(*) FROM tool_calls WHERE tool_name = 'nested_probe'"
        )
        row = await cur.fetchone()
        assert row is not None
        assert row[0] == 0  # nested write joined the transaction and rolled back

    async def test_audit_row_lands_when_caller_cancelled_mid_wait(self, tmp_path: Path) -> None:
        """A caller torn down while its audit INSERT waits on the write lock still
        lands the row — even when the store closes right after, as at shutdown."""
        db_path = tmp_path / "tracking.db"
        async with await TrackingStore.create(db_path=db_path) as store, store._transaction():
            task = asyncio.create_task(
                store.log_tool_call(
                    cycle_id=None, tool_name="orphan_probe", args_json="{}", duration_ms=0
                )
            )
            await asyncio.sleep(0.05)  # let it queue behind the lock
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        async with await TrackingStore.create(db_path=db_path) as reopened:
            count = await reopened._count(
                "SELECT COUNT(*) FROM tool_calls WHERE tool_name = 'orphan_probe'"
            )
        assert count == 1

    async def test_close_drain_is_bounded(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A detached write that can't get the lock doesn't stall shutdown, and
        giving up on it is logged."""
        store = tracking_store
        monkeypatch.setattr("printer.tracking._base._DETACHED_DRAIN_SECONDS", 0.05)
        await store._write_lock.acquire()
        caller = asyncio.create_task(
            store.log_tool_call(cycle_id=None, tool_name="stuck", args_json="{}", duration_ms=0)
        )
        await asyncio.sleep(0.01)  # caller detaches its write onto the held lock
        try:
            with structlog.testing.capture_logs() as logs:
                async with asyncio.timeout(5):
                    await store.close()
        finally:
            await cancel_and_gather(caller)
            store._write_lock.release()
        assert [e["count"] for e in logs if e["event"] == "detached_writes_abandoned"] == [1]


class TestPrevRunningMemoryEntry:
    """Tests for get_prev_running_memory_entry (powers the light-dream memory diff)."""

    async def test_returns_immediately_prior_entry(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        for n in (1, 2, 3):
            await seed_light_dream_entry(
                tracking_store,
                session_id=sid,
                run_id=f"rm-{n}",
                cycle_number=n,
                content=f"Memory v{n}",
                started_at=datetime(2026, 1, 1, 0, 0, n, tzinfo=UTC),
            )

        latest = await tracking_store.get_running_memory_entry("rm-3")
        assert latest is not None
        prev = await tracking_store.get_prev_running_memory_entry(latest)
        assert prev is not None
        assert prev["cycle_number"] == 2
        assert prev["content"] == "Memory v2"

    async def test_none_for_oldest_entry(self, tracking_store: TrackingStore) -> None:

        sid = await tracking_store.create_session("s1", "test", "noop", "noop")
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid,
            run_id="rm-1",
            cycle_number=1,
            content="Memory v1",
            started_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
        )

        oldest = await tracking_store.get_running_memory_entry("rm-1")
        assert oldest is not None
        prev = await tracking_store.get_prev_running_memory_entry(oldest)
        assert prev is None

    async def test_scoped_to_session(self, tracking_store: TrackingStore) -> None:

        sid_a = await tracking_store.create_session("sa", "test", "noop", "noop")
        sid_b = await tracking_store.create_session("sb", "test", "noop", "noop")
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid_a,
            run_id="rm-a",
            cycle_number=1,
            content="A memory",
            started_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
        )
        await seed_light_dream_entry(
            tracking_store,
            session_id=sid_b,
            run_id="rm-b",
            cycle_number=1,
            content="B memory",
            started_at=datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC),
        )

        entry_b = await tracking_store.get_running_memory_entry("rm-b")
        assert entry_b is not None
        # Earlier entry belongs to a different session, so there's no prior for B.
        prev = await tracking_store.get_prev_running_memory_entry(entry_b)
        assert prev is None


class TestCredentialState:
    """Durable provider evidence for the Claude sign-in: cap streaks and refusals."""

    async def test_round_trip(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_credential("fp1", "a", 3, None, None)
        await tracking_store.save_credential("fp2", "b", 7, None, None)
        saved = await tracking_store.load_credentials()
        assert {fp: s.consecutive_caps for fp, s in saved.items()} == {"fp1": 3, "fp2": 7}
        assert {(s.refused_since, s.refusal_error) for s in saved.values()} == {(None, None)}

    async def test_refusal_round_trips(self, tracking_store: TrackingStore) -> None:
        since = datetime(2026, 1, 1, tzinfo=UTC)
        await tracking_store.save_credential("fp1", "a", 0, since, "refused")
        saved = (await tracking_store.load_credentials())["fp1"]
        assert (saved.consecutive_caps, saved.refused_since, saved.refusal_error) == (
            0,
            since,
            "refused",
        )
        await tracking_store.save_credential("fp1", "a", 0, None, None)  # re-admitted
        saved = (await tracking_store.load_credentials())["fp1"]
        assert (saved.refused_since, saved.refusal_error) == (None, None)

    async def test_stamps_when_the_row_was_last_touched(
        self, tracking_store: TrackingStore
    ) -> None:
        """``updated_at`` anchors the streak: it is restored with it, never waited on."""
        before = datetime.now(UTC)
        await tracking_store.save_credential("fp1", "a", 3, None, None)
        saved = await tracking_store.load_credentials()
        assert before <= saved["fp1"].updated_at <= datetime.now(UTC)

    async def test_upsert_overwrites_and_relabels(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_credential("fp1", "a", 3, None, None)
        await tracking_store.save_credential("fp1", "renamed", 0, None, None)
        saved = await tracking_store.load_credentials()
        assert saved["fp1"].consecutive_caps == 0
        # The row is keyed by fingerprint, so a label edit updates in place rather
        # than stranding the streak under the old name.
        cursor = await tracking_store._conn.execute("SELECT label FROM credential_state")
        assert [r["label"] for r in await cursor.fetchall()] == ["renamed"]

    async def test_empty_when_nothing_saved(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.load_credentials() == {}


class TestLatestPortfolioSnapshotsBulk:
    async def test_newest_per_session_and_skips_empty(self, tracking_store: TrackingStore) -> None:
        base = datetime(2026, 6, 1, tzinfo=UTC)
        for sid in ("a", "b", "empty"):
            await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        for sid, pnls in (("a", ["1", "2", "3"]), ("b", ["7"])):
            for i, pnl in enumerate(pnls):
                await seed_snapshot_at(tracking_store, sid, base + timedelta(hours=i), Decimal(pnl))

        latest = await tracking_store.get_latest_portfolio_snapshots_bulk(["a", "b", "empty"])

        assert {sid: s.total_pnl for sid, s in latest.items()} == {
            "a": Decimal("3"),
            "b": Decimal("7"),
        }
        assert await tracking_store.get_latest_portfolio_snapshots_bulk([]) == {}

    async def test_tied_timestamps_resolve_by_write_order(
        self, tracking_store: TrackingStore
    ) -> None:
        """The latest of one timestamp is the last written."""
        when = datetime(2026, 6, 1, tzinfo=UTC)
        await tracking_store.create_session("a", "test", "claude_agent_sdk", "opus")
        for pnl in ("1", "2", "3"):
            await seed_snapshot_at(tracking_store, "a", when, Decimal(pnl))

        latest = await tracking_store.get_latest_portfolio_snapshots_bulk(["a"])

        assert latest["a"].total_pnl == Decimal("3")


class TestLastCycleInfo:
    async def _cycle(
        self, store: TrackingStore, session_id: str, status: CycleStatus | None
    ) -> str:
        cid = await create_test_cycle(store, session_id)
        if status is not None:
            await store.complete_cycle(cid, status)
        await asyncio.sleep(0.001)  # keep started_at strictly increasing
        return cid

    async def test_newest_ended_cycle_per_session(self, tracking_store: TrackingStore) -> None:
        for sid in ("s1", "s2", "idle"):
            await tracking_store.create_session(sid, "noop", "claude_agent_sdk", "opus")
        await self._cycle(tracking_store, "s1", CycleStatus.COMPLETED)
        failed = await self._cycle(tracking_store, "s1", CycleStatus.FAILED)
        await self._cycle(tracking_store, "s1", None)  # still running: not ended
        done = await self._cycle(tracking_store, "s2", CycleStatus.COMPLETED)
        # A later non-cycle run (a watcher) doesn't count as the session's last cycle.
        now = datetime.now(UTC).isoformat()
        await record_agent_run(
            tracking_store,
            run_id="w1",
            agent_type=AgentRole.WATCHER,
            session_id="s2",
            cycle_id=None,
            started_at=now,
            ended_at=now,
            duration_ms=0,
            status="completed",
        )

        info = await tracking_store.get_last_cycle_info(["s1", "s2", "idle"])

        assert set(info) == {"s1", "s2"}
        for sid, cid, status in (
            ("s1", failed, CycleStatus.FAILED),
            ("s2", done, CycleStatus.COMPLETED),
        ):
            cycle = await tracking_store.get_cycle(cid)
            assert cycle is not None
            assert info[sid] == (cycle.ended_at, status)
        assert await tracking_store.get_last_cycle_info([]) == {}


async def _query_plan(store: TrackingStore, call: Callable[[], Awaitable[object]]) -> list[str]:
    """EXPLAIN QUERY PLAN lines of every statement ``call`` runs on *store*."""
    async with captured_sql(store) as statements:
        await call()
    plan: list[str] = []
    for sql in statements:
        cursor = await store._conn.execute(f"EXPLAIN QUERY PLAN {sql}")
        plan.extend(row[3] for row in await cursor.fetchall())
    return plan


_SNAPSHOT_SEEK = (
    "SEARCH portfolio_snapshots USING COVERING INDEX idx_portfolio_snapshots_session_ts "
    "(session_id=?"
)
_RUN_SEEK = "SEARCH ar USING INDEX idx_agent_runs_session_started (session_id=?"


class TestHomeQueryPlans:
    """Home's per-session reads stay index seeks. Seeded tests can't tell a seek from
    a walk over every session's history, and prod keeps no ANALYZE stats, so the plan
    here is the plan prod runs."""

    @pytest.mark.parametrize(
        ("call", "seek"),
        [
            (
                lambda store, ids: store.get_latest_portfolio_snapshots_bulk(ids),
                _SNAPSHOT_SEEK,
            ),
            (
                lambda store, ids: store.get_daily_closes(
                    ids, [(datetime.now(UTC) - timedelta(days=1), datetime.now(UTC))]
                ),
                f"{_SNAPSHOT_SEEK} AND timestamp>? AND timestamp<?)",
            ),
            (
                lambda store, ids: store.get_baseline_pnl(ids, datetime.now(UTC)),
                f"{_SNAPSHOT_SEEK} AND timestamp<?)",
            ),
            (lambda store, ids: store.get_last_cycle_info(ids), f"{_RUN_SEEK})"),
            (
                lambda store, ids: store.get_order_recency_bulk(ids),
                f"{_RUN_SEEK} AND started_at>?)",
            ),
        ],
    )
    async def test_per_session_reads_seek(
        self,
        tracking_store: TrackingStore,
        call: Callable[[TrackingStore, list[str]], Awaitable[object]],
        seek: str,
    ) -> None:
        plan = await _query_plan(tracking_store, lambda: call(tracking_store, ["s1", "s2"]))
        assert any(line.startswith(seek) for line in plan), plan
        # Only the id list itself is scanned, never a table.
        scans = [line for line in plan if line.startswith("SCAN")]
        assert all("VIRTUAL TABLE" in line for line in scans), plan


class TestToolStatsPlans:
    """The /tools stats read only their covering indexes. A predicate column an
    index lacks sends them through every wide tool_calls row instead."""

    @pytest.mark.parametrize(
        ("call", "index"),
        [
            (TrackingStore.get_tool_usage_stats, "idx_tool_calls_tool_stats"),
            (TrackingStore.get_subagent_usage_stats, "idx_tool_calls_subagent_stats"),
        ],
    )
    async def test_stats_read_a_covering_index(
        self, tracking_store: TrackingStore, call: Callable[..., Awaitable[object]], index: str
    ) -> None:
        since = datetime.now(UTC) - timedelta(days=7)
        plan = await _query_plan(tracking_store, lambda: call(tracking_store, since=since))
        assert any(f"USING COVERING INDEX {index}" in line for line in plan), plan


# ── Notes history + history search ──────────────────────────────────────────


async def _search(
    store: TrackingStore, session_id: str, query: str, *, limit_per_source: int = 3
) -> HistorySearch:
    """fts_match_query + search_history, asserting the query is searchable."""
    match = fts_match_query(query)
    assert match is not None
    return await store.search_history(session_id, match, limit_per_source=limit_per_source)


class TestFtsMatchQuery:
    def test_quotes_and_joins_tokens(self) -> None:
        assert fts_match_query("NVDA thesis") == '"NVDA" "thesis"'

    def test_neutralizes_operators_and_quotes(self) -> None:
        assert fts_match_query('a AND "b OR c') == '"a" "AND" "b" "OR" "c"'
        assert fts_match_query("col:val NEAR(x,y) pre*") == '"col:val" "NEAR(x,y)" "pre*"'

    def test_symbol_only_input_yields_none(self) -> None:
        assert fts_match_query("$$$ *** !!") is None
        assert fts_match_query("   ") is None

    def test_ticker_punctuation_kept(self) -> None:
        assert fts_match_query("BTC/USD") == '"BTC/USD"'

    def test_any_term_joins_with_or(self) -> None:
        assert fts_match_query("NVDA earnings", any_term=True) == '"NVDA" OR "earnings"'
        assert fts_match_query("$$$", any_term=True) is None


class TestNotesHistory:
    async def test_first_save_no_archive(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "k", "v1")
        assert await tracking_store.get_note_history("nh-s1") == []

    async def test_overwrite_archives_prior_version(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "k", "v1")
        await tracking_store.save_note("nh-s1", "k", "v2")
        hist = await tracking_store.get_note_history("nh-s1")
        assert len(hist) == 1
        assert hist[0]["key"] == "k"
        assert hist[0]["content"] == "v1"
        assert hist[0]["reason"] == "overwrite"
        assert hist[0]["updated_at"] <= hist[0]["superseded_at"]
        note = await tracking_store.get_note("nh-s1", "k")
        assert note is not None and note.content == "v2"

    async def test_identical_resave_no_archive(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "k", "same")
        await tracking_store.save_note("nh-s1", "k", "same")
        assert await tracking_store.get_note_history("nh-s1") == []

    async def test_delete_archives_with_reason(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "k", "v1")
        assert await tracking_store.delete_note("nh-s1", "k") is True
        hist = await tracking_store.get_note_history("nh-s1", "k")
        assert [h["reason"] for h in hist] == ["delete"]
        assert hist[0]["content"] == "v1"
        assert await tracking_store.get_note("nh-s1", "k") is None

    async def test_delete_missing_returns_false(self, tracking_store: TrackingStore) -> None:
        assert await tracking_store.delete_note("nh-s1", "ghost") is False
        assert await tracking_store.get_note_history("nh-s1") == []

    async def test_script_keys_skip_archive_and_index(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "__script:state", "alpha beta")
        await tracking_store.save_note("nh-s1", "__script:state", "alpha gamma")
        await tracking_store.delete_note("nh-s1", "__script:state")
        assert await tracking_store.get_note_history("nh-s1") == []
        result = await _search(tracking_store, "nh-s1", "alpha")
        assert result["hits"] == []

    async def test_key_filter_and_ordering(self, tracking_store: TrackingStore) -> None:
        await tracking_store.save_note("nh-s1", "a", "a1")
        await tracking_store.save_note("nh-s1", "a", "a2")
        await tracking_store.save_note("nh-s1", "b", "b1")
        await tracking_store.save_note("nh-s1", "b", "b2")
        assert [h["key"] for h in await tracking_store.get_note_history("nh-s1", "a")] == ["a"]
        both = await tracking_store.get_note_history("nh-s1")
        assert len(both) == 2
        assert both[0]["superseded_at"] >= both[1]["superseded_at"]

    async def test_delete_session_cascades_history(self, tracking_store: TrackingStore) -> None:
        sid = "nh-cascade"
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")
        await tracking_store.save_note(sid, "k", "zephyr one")
        await tracking_store.save_note(sid, "k", "zephyr two")
        await tracking_store.complete_session(sid, SessionStatus.STOPPED)
        assert await tracking_store.delete_session(sid) is True
        assert await tracking_store.get_note_history(sid) == []
        result = await _search(tracking_store, sid, "zephyr")
        assert result["hits"] == [] and result["total_by_source"] == {}
        cursor = await tracking_store._conn.execute(
            "SELECT COUNT(*) FROM history_search_ref WHERE session_id = ?", (sid,)
        )
        assert (await cursor.fetchone())[0] == 0


class TestSearchHistory:
    async def _session(self, tracking_store: TrackingStore, sid: str) -> None:
        await tracking_store.create_session(sid, "test", "claude_agent_sdk", "opus")

    async def test_note_versions_collapse(self, tracking_store: TrackingStore) -> None:
        sid = "sh-notes"
        await self._session(tracking_store, sid)
        await tracking_store.save_note(sid, "nvda", "NVDA dip thesis v1")
        await tracking_store.save_note(sid, "nvda", "NVDA dip thesis v2")
        await tracking_store.save_note(sid, "nvda", "NVDA dip thesis v3")
        result = await _search(tracking_store, sid, "NVDA thesis")
        by_source = {h["source"]: h for h in result["hits"]}
        assert set(by_source) == {"note", "note_history"}
        assert by_source["note"]["match_count"] == 1
        assert "v3" in by_source["note"]["snippet"] or ">>" in by_source["note"]["snippet"]
        assert by_source["note_history"]["match_count"] == 2
        assert by_source["note_history"]["earliest_match"] is not None
        assert result["total_by_source"] == {"note": 1, "note_history": 2}

    async def test_running_memory_collapses_to_latest(self, tracking_store: TrackingStore) -> None:
        sid = "sh-rmh"
        await self._session(tracking_store, sid)
        for i in (1, 2, 3):
            await seed_light_dream_entry(
                tracking_store,
                session_id=sid,
                content=f"uranium squeeze mechanics rev {i}",
                cycle_number=i,
                run_id=f"rmh-{i}",
                started_at=datetime(2026, 8, i, tzinfo=UTC),
            )
        result = await _search(tracking_store, sid, "uranium squeeze")
        assert len(result["hits"]) == 1
        hit = result["hits"][0]
        assert hit["source"] == "running_memory"
        assert hit["match_count"] == 3
        assert hit["cycle_number"] == 3
        assert hit["earliest_match"] == "2026-08-01T00:00:00+00:00"

    async def test_cycle_reports_individual_with_numbers(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = "sh-cycles"
        await self._session(tracking_store, sid)
        for i in (1, 2):
            cid = await tracking_store.create_cycle(
                harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
            )
            await tracking_store.complete_cycle(
                cid,
                CycleStatus.COMPLETED,
                structured_output=json.dumps(
                    {"summary": f"Bought TSLA tranche {i}", "next_cycle_plan": "Hold"}
                ),
            )
        result = await _search(tracking_store, sid, "TSLA")
        assert [h["source"] for h in result["hits"]] == ["cycle_report", "cycle_report"]
        assert [h["cycle_number"] for h in result["hits"]] == [2, 1]

    async def test_recompleted_cycle_not_duplicated(self, tracking_store: TrackingStore) -> None:
        sid = "sh-recomplete"
        await self._session(tracking_store, sid)
        cid = await tracking_store.create_cycle(
            harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
        )
        output = json.dumps({"summary": "PLTR entry", "next_cycle_plan": ""})
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED, structured_output=output)
        await tracking_store.complete_cycle(cid, CycleStatus.COMPLETED, structured_output=output)
        result = await _search(tracking_store, sid, "PLTR")
        assert result["total_by_source"] == {"cycle_report": 1}

    async def test_review_indexed_without_evidence(self, tracking_store: TrackingStore) -> None:
        sid = "sh-review"
        await self._session(tracking_store, sid)
        cid = await tracking_store.create_cycle(
            harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
        )
        dream_id = await seed_dream(tracking_store, sid, cid)
        await complete_seeded_dream(
            tracking_store,
            dream_id,
            status="completed",
            duration_ms=5,
            assessment="Overtraded gap days",
            learnings_json=json.dumps(
                [{"insight": "Cap adds on gap days", "evidence": "AUDITONLY cycles 3-4"}]
            ),
        )
        result = await _search(tracking_store, sid, "gap days")
        assert [h["source"] for h in result["hits"]] == ["review"]
        assert result["hits"][0]["cycle_number"] == 1
        assert (await _search(tracking_store, sid, "AUDITONLY"))["hits"] == []

    async def test_note_keys_are_searchable(self, tracking_store: TrackingStore) -> None:
        sid = "sh-keys"
        await self._session(tracking_store, sid)
        await tracking_store.save_note(sid, "uranium_watchlist", "CCJ DNN UUUU")
        await tracking_store.save_note(sid, "uranium_watchlist", "CCJ DNN")
        result = await _search(tracking_store, sid, "uranium")
        assert {h["source"] for h in result["hits"]} == {"note", "note_history"}

    async def test_session_isolation(self, tracking_store: TrackingStore) -> None:
        await self._session(tracking_store, "sh-iso-a")
        await self._session(tracking_store, "sh-iso-b")
        await tracking_store.save_note("sh-iso-a", "k", "zebra migration pattern")
        assert (await _search(tracking_store, "sh-iso-b", "zebra"))["hits"] == []

    async def test_per_source_cap_with_totals(self, tracking_store: TrackingStore) -> None:
        sid = "sh-cap"
        await self._session(tracking_store, sid)
        for i in range(4):
            cid = await tracking_store.create_cycle(
                harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
            )
            await tracking_store.complete_cycle(
                cid,
                CycleStatus.COMPLETED,
                structured_output=json.dumps({"summary": f"AMD scalp {i}", "next_cycle_plan": ""}),
            )
        result = await _search(tracking_store, sid, "AMD", limit_per_source=3)
        assert len(result["hits"]) == 3
        assert result["total_by_source"] == {"cycle_report": 4}

    async def test_hostile_match_inputs_never_raise(self, tracking_store: TrackingStore) -> None:
        sid = "sh-hostile"
        await self._session(tracking_store, sid)
        await tracking_store.save_note(sid, "k", "plain content")
        for raw in ('"unbalanced', "NEAR(a,b)", "col:val", "a* -b", 'AND OR NOT "'):
            match = fts_match_query(raw)
            if match is not None:
                await tracking_store.search_history(sid, match)


class TestAgentRunError:
    """agent_runs.error keeps the failure cause for roles with no domain table."""

    async def test_handle_error_persisted(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.OPTIMIZER, session_id=None, cycle_id=None
        ) as handle:
            handle.status = AgentRunStatus.FAILED
            handle.error = "Agent run aborted: rate_limit mid-stream"
        row = await tracking_store.get_agent_run(handle.id)
        assert row is not None
        assert row["status"] == "failed"
        assert row["error"] == "Agent run aborted: rate_limit mid-stream"

    async def test_error_defaults_null_on_success(self, tracking_store: TrackingStore) -> None:
        async with tracking_store.agent_run(
            agent_type=AgentRole.ADVISOR, session_id=None, cycle_id=None
        ) as handle:
            pass
        row = await tracking_store.get_agent_run(handle.id)
        assert row is not None
        assert row["status"] == "completed"
        assert row["error"] is None


class TestAgentRunFinalize:
    """An agent_run's final status lands even when its task is torn down inside
    an anyio cancel scope — the MCP request handler's — where every later await
    is re-cancelled."""

    @staticmethod
    async def _run_cancelled_in_scope(
        store: TrackingStore, run_id: str, *, hold_lock: bool = False
    ) -> None:
        started = asyncio.Event()
        scope = anyio.CancelScope()

        async def runner() -> None:
            with scope:
                async with store.agent_run(
                    agent_type=AgentRole.SUMMARIZE, session_id=None, cycle_id=None, run_id=run_id
                ):
                    started.set()
                    await asyncio.sleep(30)

        async with anyio.create_task_group() as tg:
            tg.start_soon(runner)
            await started.wait()
            if hold_lock:
                async with store._transaction():
                    scope.cancel()
                    await asyncio.sleep(0.05)  # the finalizer queues behind the lock
            else:
                scope.cancel()

    @staticmethod
    async def _status(store: TrackingStore, run_id: str) -> tuple[str, int | None]:
        """The run's status once its finalizer, detached from the cancelled
        caller, has landed."""
        async with asyncio.timeout(5):
            while True:
                row = await store.get_agent_run(run_id)
                assert row is not None
                if row["status"] != "running" or not store._detached_writes:
                    return row["status"], row["duration_ms"]
                await asyncio.sleep(0.01)

    async def test_agent_run_finalizes_when_cancelled_in_anyio_scope(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._run_cancelled_in_scope(tracking_store, "run-anyio")
        status, duration_ms = await self._status(tracking_store, "run-anyio")
        assert status == "cancelled"
        assert duration_ms is not None

    async def test_agent_run_finalizes_after_lock_contention(
        self, tracking_store: TrackingStore
    ) -> None:
        await self._run_cancelled_in_scope(tracking_store, "run-contended", hold_lock=True)
        status, duration_ms = await self._status(tracking_store, "run-contended")
        assert status == "cancelled"
        assert duration_ms is not None

    async def test_agent_run_finalize_survives_immediate_close(self, tmp_path: Path) -> None:
        db_path = tmp_path / "tracking.db"
        store = await TrackingStore.create(db_path=db_path)
        await self._run_cancelled_in_scope(store, "run-closed", hold_lock=True)
        await store.close()
        async with await TrackingStore.create(db_path=db_path) as reopened:
            assert (await self._status(reopened, "run-closed"))[0] == "cancelled"

    async def test_complete_cycle_rolls_back_nested_run_completion(
        self, tracking_store: TrackingStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """complete_cycle's run completion joins its transaction: a normal
        completion commits without deadlocking, and a failure after it rolls
        both the run row and the cycle's output back."""
        store = tracking_store
        sid = await store.create_session("s1", "test", "noop", "noop")
        ok = await store.create_cycle(
            harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
        )
        async with asyncio.timeout(5):
            await store.complete_cycle(ok, CycleStatus.COMPLETED, structured_output='{"a": 1}')
        assert (await self._status(store, ok))[0] == "completed"

        bad = await store.create_cycle(
            harness="noop", model="m", agent_role=AgentRole.AGENT, session_id=sid
        )

        async def boom(**_kwargs: object) -> None:
            raise RuntimeError("forced failure after the run completion")

        monkeypatch.setattr(store, "_history_index_from_run", boom)
        with pytest.raises(RuntimeError, match="forced failure"):
            async with asyncio.timeout(5):
                await store.complete_cycle(bad, CycleStatus.COMPLETED, structured_output='{"b": 2}')
        assert (await self._status(store, bad))[0] == "running"
        cycle = await store.get_cycle(bad)
        assert cycle is not None
        assert cycle.structured_output is None


class TestFeedbackOutcome:
    async def test_set_by_prefix_then_reopen(self, tracking_store: TrackingStore) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        item = await tracking_store.set_feedback_outcome(
            fid[:5], OperatorOutcome.RESOLVED, note="fixed: x"
        )
        assert item is not None
        assert (item.id, item.outcome, item.outcome_note) == (fid, "resolved", "fixed: x")
        assert item.outcome_at is not None and item.outcome_at.tzinfo is not None

        item = await tracking_store.set_feedback_outcome(fid, None, note="ignored")
        assert item is not None
        assert (item.outcome, item.outcome_note, item.outcome_at) == (None, None, None)
        assert await tracking_store.set_feedback_outcome("nope", OperatorOutcome.DISMISSED) is None

    async def test_prefix_is_literal_not_a_pattern(self, tracking_store: TrackingStore) -> None:
        sid = await seed_session(tracking_store)
        fid = await seed_feedback(tracking_store, sid, "issue")
        for pattern in ("%", f"{fid[0]}_{fid[2:5]}"):
            assert await tracking_store.get_feedback_by_id(pattern) is None

    async def test_open_queue_skips_observations_and_triaged(
        self, tracking_store: TrackingStore
    ) -> None:
        sid = await seed_session(tracking_store)
        queued = [
            await seed_feedback(tracking_store, sid, category, ago=timedelta(minutes=i))
            for i, category in enumerate(FEEDBACK_QUEUE_CATEGORIES)
        ]
        await seed_feedback(tracking_store, sid, "observation")
        done = await seed_feedback(tracking_store, sid, "issue")
        await tracking_store.set_feedback_outcome(done, OperatorOutcome.DISMISSED)

        rows = await tracking_store.get_all_feedback(open_only=True)
        assert [r.id for r in rows] == queued
        assert await tracking_store.count_all_feedback() == OutcomeCounts(total=5, open=3)
        assert len(await tracking_store.get_all_feedback(open_only=True, category="issue")) == 1

    def test_queue_is_every_category_but_observation(self) -> None:
        categories = get_args(FeedbackStatus.model_fields["category"].annotation)
        assert set(FEEDBACK_QUEUE_CATEGORIES) == set(categories) - {"observation"}
