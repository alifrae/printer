"""Positions mixin — virtual position book, fills, settlements, and reconciliation."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

import aiosqlite

from printer.support.types import MarketType
from printer.support.utils import ZERO, generate_id
from printer.tracking._converters import (
    row_to_fee_correction,
    row_to_fill_event,
    row_to_income_credit,
    row_to_position_adjustment,
    row_to_position_row,
    row_to_settlement,
)
from printer.tracking._helpers import (
    _in_clause,
    _now_iso,
    _opt_str,
    _parse_dt,
    _ts,
    symbol_filter,
)
from printer.tracking._orders import OrderVersionsMixin
from printer.tracking.models import (
    FINISHED_CYCLE_STATUSES,
    FeeCorrection,
    FillEvent,
    IncomeCredit,
    OrderFee,
    PositionAdjustment,
    PositionRow,
    SettlementRecord,
    SettlementSource,
)
from printer.trading.models import IncomeActivity
from printer.trading.prediction import MarketResult

# Closed position: fully exited (zero qty) with realized P&L to show for it.
_CLOSED_WHERE = "CAST(qty AS REAL) = 0 AND CAST(realized_pnl AS REAL) != 0"

_UPSERT_POSITION_SQL = (
    "INSERT INTO session_positions (session_id, symbol, qty, avg_entry_price, "
    "realized_pnl, updated_at, opened_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT(session_id, symbol) DO UPDATE SET "
    "qty = excluded.qty, avg_entry_price = excluded.avg_entry_price, "
    "realized_pnl = excluded.realized_pnl, updated_at = excluded.updated_at, "
    "opened_at = CASE WHEN CAST(session_positions.qty AS REAL) = 0 "
    "THEN excluded.opened_at ELSE session_positions.opened_at END"
)


def _session_symbols_where(session_id: str, symbols: list[str] | None) -> tuple[str, list[str]]:
    """WHERE clause selecting a session's rows, narrowed to *symbols* when given."""
    where = "WHERE session_id = ?"
    params = [session_id]
    if symbols:
        condition, symbol_params = symbol_filter(symbols)
        where += f" AND {condition}"
        params.extend(symbol_params)
    return where, params


class PositionsMixin(OrderVersionsMixin):
    """Virtual position book, fill events, settlements, and reconciliation queries."""

    # ── Virtual Position Book ─────────────────────────────────────────────

    async def get_session_positions(self, session_id: str) -> list[PositionRow]:
        """Get all virtual positions for a session."""
        cursor = await self._conn.execute(
            "SELECT * FROM session_positions WHERE session_id = ?",
            (session_id,),
        )
        rows = await cursor.fetchall()
        return [row_to_position_row(r) for r in rows]

    async def get_session_position(self, session_id: str, symbol: str) -> PositionRow | None:
        """Get a single virtual position for a session + symbol."""
        cursor = await self._conn.execute(
            "SELECT * FROM session_positions WHERE session_id = ? AND symbol = ?",
            (session_id, symbol),
        )
        row = await cursor.fetchone()
        return row_to_position_row(row) if row else None

    async def record_fill_atomic(
        self,
        order_id: str,
        filled_qty: Decimal,
        filled_avg_price: Decimal,
        qty: Decimal,
        avg_entry_price: Decimal,
        realized_pnl: Decimal,
        total_fees: Decimal,
        *,
        fill_event_id: str,
        fill_qty: Decimal,
        fill_price: Decimal,
        fill_fee: Decimal,
        fill_fee_in_base: Decimal,
    ) -> None:
        """Book a fill: the position it leaves, the order's new fill state, and
        its fill_events row, in one transaction sharing one timestamp.

        The position and fill row take the order's session and symbol, and the
        fill row its side, qty, type and limit price. ``fill_fee`` is the USD
        fee taken from realized P&L, ``fill_fee_in_base`` the base-asset fee
        charged. The order's prior row is archived first. Raises RuntimeError
        when the order doesn't exist.
        """
        now = _now_iso()
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT session_id, symbol FROM orders WHERE order_id = ?", (order_id,)
            )
            order = await cursor.fetchone()
            if order is None:
                msg = f"No order {order_id} to book a fill on"
                raise RuntimeError(msg)
            # Position first: a read between the two counts the fill twice, never not at all.
            await self._conn.execute(
                _UPSERT_POSITION_SQL,
                (
                    order["session_id"],
                    order["symbol"],
                    str(qty),
                    str(avg_entry_price),
                    str(realized_pnl),
                    now,
                    now,
                ),
            )
            await self._update_order(
                order_id,
                now,
                "filled_qty = ?, filled_avg_price = ?, total_fees = ?, "
                "updated_at = ?, filled_at = ?",
                (str(filled_qty), str(filled_avg_price), str(total_fees), now, now),
            )
            await self._conn.execute(
                "INSERT INTO fill_events (id, session_id, order_id, symbol, side, fill_qty, "
                "fill_price, total_filled_qty, total_qty, order_type, limit_price, timestamp, "
                "fee, fee_in_base) "
                "SELECT ?, session_id, order_id, symbol, side, ?, ?, ?, qty, "
                "COALESCE(order_type, 'market'), limit_price, ?, ?, ? "
                "FROM orders WHERE order_id = ?",
                (
                    fill_event_id,
                    str(fill_qty),
                    str(fill_price),
                    str(filled_qty),
                    now,
                    str(fill_fee),
                    str(fill_fee_in_base),
                    order_id,
                ),
            )

    async def apply_fee_correction(self, *, order_id: str, total_fees: Decimal) -> None:
        """Set an order's fees to the broker-reported actual, moving its
        position's realized P&L by the old fees minus the new, and journal it.

        One transaction and one timestamp: the order's prior row is archived,
        its ``total_fees`` set (``updated_at`` untouched — a true-up isn't an
        order event), the position updated, and a fee_corrections row written.
        Raises RuntimeError when the order or its position row is missing.
        """
        now = _now_iso()
        async with self._transaction():
            cursor = await self._conn.execute(
                "SELECT o.session_id, o.symbol, o.total_fees, p.realized_pnl FROM orders o "
                "LEFT JOIN session_positions p "
                "ON p.session_id = o.session_id AND p.symbol = o.symbol "
                "WHERE o.order_id = ?",
                (order_id,),
            )
            row = await cursor.fetchone()
            if row is None or row["realized_pnl"] is None:
                msg = f"No order {order_id}, or no position of it, to correct fees on"
                raise RuntimeError(msg)
            session_id, symbol = row["session_id"], row["symbol"]
            fees_before = Decimal(row["total_fees"])
            new_realized = Decimal(row["realized_pnl"]) + (fees_before - total_fees)
            await self._update_order(order_id, now, "total_fees = ?", (str(total_fees),))
            await self._conn.execute(
                "UPDATE session_positions SET realized_pnl = ?, updated_at = ? "
                "WHERE session_id = ? AND symbol = ?",
                (str(new_realized), now, session_id, symbol),
            )
            await self._conn.execute(
                "INSERT INTO fee_corrections (id, session_id, order_id, symbol, fees_before, "
                "fees_after, corrected_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    generate_id(),
                    session_id,
                    order_id,
                    symbol,
                    str(fees_before),
                    str(total_fees),
                    now,
                ),
            )

    async def record_settlement(
        self,
        session_id: str,
        symbol: str,
        realized_pnl: Decimal,
        *,
        remaining_qty: Decimal,
        settlement_id: str,
        qty: Decimal,
        avg_entry_price: Decimal,
        settlement_price: Decimal,
        pnl: Decimal,
        market_result: MarketResult | None = None,
        source: SettlementSource | None = None,
        note: str | None = None,
    ) -> None:
        """Settle ``qty`` of a virtual position: set it to ``remaining_qty``, update
        realized P&L, and persist the settlement.

        The avg_entry_price is preserved as a historical reference for the
        now-closed position.  A settlement row is inserted atomically alongside
        the position update so round-trip metrics can include settled positions.
        """
        now = _now_iso()
        async with self._transaction():
            await self._conn.execute(
                "UPDATE session_positions SET qty = ?, realized_pnl = ?, "
                "updated_at = ? WHERE session_id = ? AND symbol = ?",
                (str(remaining_qty), str(realized_pnl), now, session_id, symbol),
            )
            await self._conn.execute(
                "INSERT INTO settlements "
                "(id, session_id, symbol, qty, avg_entry_price, "
                "settlement_price, pnl, market_result, settled_at, source, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    settlement_id,
                    session_id,
                    symbol,
                    str(qty),
                    str(avg_entry_price),
                    str(settlement_price),
                    str(pnl),
                    market_result.value if market_result else None,
                    now,
                    source.value if source is not None else None,
                    note,
                ),
            )

    # ── Fill Events ────────────────────────────────────────────────────────

    async def get_fill_events_since(self, session_id: str, since: datetime) -> list[FillEvent]:
        """A session's fill events strictly after *since*, newest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM fill_events WHERE session_id = ? AND timestamp > ? "
            "ORDER BY timestamp DESC",
            (session_id, _ts(since)),
        )
        rows = await cursor.fetchall()
        return [row_to_fill_event(r) for r in rows]

    async def get_fill_events(
        self,
        session_id: str,
        *,
        symbols: list[str] | None = None,
        order_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[FillEvent]:
        """Get fill events with optional filters and pagination."""
        where, where_params = _session_symbols_where(session_id, symbols)
        params: list[object] = [*where_params]
        if order_id:
            where += " AND order_id = ?"
            params.append(order_id)
        params.extend([limit, offset])
        cursor = await self._conn.execute(
            f"SELECT * FROM fill_events {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            tuple(params),
        )
        rows = await cursor.fetchall()
        return [row_to_fill_event(r) for r in rows]

    async def get_fill_recency(self, session_id: str) -> datetime | None:
        """When the session's fill-idle stretch began: the last fill's
        timestamp, or the first finished cycle's start for a session that has
        never filled. ``None`` with no finished cycles."""
        ph, statuses = _in_clause(FINISHED_CYCLE_STATUSES)
        cursor = await self._conn.execute(
            f"SELECT COALESCE("
            f"  (SELECT MAX(timestamp) FROM fill_events WHERE session_id = ?), "
            f"  (SELECT MIN(started_at) FROM cycles_full "
            f"   WHERE session_id = ? AND status IN ({ph}))"
            f") AS idle_since",
            (session_id, session_id, *statuses),
        )
        row = await cursor.fetchone()
        idle_iso = row["idle_since"] if row else None
        return _parse_dt(idle_iso) if idle_iso else None

    async def record_position_adjustments(self, adjustments: list[PositionAdjustment]) -> None:
        """Apply journaled position adjustments atomically — all sessions or none.

        Each adjustment updates the session's ledger row and inserts its journal
        row in one transaction, sharing one timestamp, so the ledger replay
        invariant holds through the write. Raises sqlite3.IntegrityError if a
        (session, symbol, corporate_action_id) journal row already exists —
        callers dedupe first via get_adjusted_session_ids.
        """
        now = _now_iso()
        async with self._transaction():
            for adj in adjustments:
                await self._conn.execute(
                    "UPDATE session_positions SET qty = ?, avg_entry_price = ?, "
                    "updated_at = ? WHERE session_id = ? AND symbol = ?",
                    (str(adj.qty_after), str(adj.avg_entry_after), now, adj.session_id, adj.symbol),
                )
                await self._conn.execute(
                    "INSERT INTO position_adjustments (id, session_id, symbol, kind, "
                    "old_rate, new_rate, qty_before, qty_after, avg_entry_before, "
                    "avg_entry_after, source, corporate_action_id, note, adjusted_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        adj.id,
                        adj.session_id,
                        adj.symbol,
                        adj.kind,
                        str(adj.old_rate),
                        str(adj.new_rate),
                        str(adj.qty_before),
                        str(adj.qty_after),
                        str(adj.avg_entry_before),
                        str(adj.avg_entry_after),
                        adj.source,
                        adj.corporate_action_id,
                        adj.note,
                        now,
                    ),
                )

    async def record_income(
        self,
        activity: IncomeActivity,
        *,
        status: str,
        income_credits: Sequence[IncomeCredit],
    ) -> None:
        """Journal one broker income payment and apply its session credits, in one
        transaction: each credit's position row takes its amount into realized P&L
        and its ``credited_at`` as ``updated_at``.

        Raises sqlite3.IntegrityError if the payment is already journaled — callers
        dedupe first via get_processed_income_ids — and RuntimeError when a
        credited position row is missing.
        """
        async with self._transaction():
            await self._conn.execute(
                "INSERT INTO income_activities (activity_id, activity_type, symbol, pay_date, "
                "record_date, account_qty, net_amount, per_share_amount, status, description, "
                "processed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    activity.activity_id,
                    activity.activity_type,
                    activity.symbol,
                    activity.pay_date.isoformat(),
                    activity.record_date.isoformat() if activity.record_date else None,
                    _opt_str(activity.account_qty),
                    str(activity.net_amount),
                    _opt_str(activity.per_share_amount),
                    status,
                    activity.description,
                    _now_iso(),
                ),
            )
            for credit in income_credits:
                cursor = await self._conn.execute(
                    "SELECT realized_pnl FROM session_positions "
                    "WHERE session_id = ? AND symbol = ?",
                    (credit.session_id, credit.symbol),
                )
                row = await cursor.fetchone()
                if row is None:
                    msg = f"No {credit.symbol} position in session {credit.session_id} to credit"
                    raise RuntimeError(msg)
                credited_at = _ts(credit.credited_at)
                await self._conn.execute(
                    "UPDATE session_positions SET realized_pnl = ?, updated_at = ? "
                    "WHERE session_id = ? AND symbol = ?",
                    (
                        str(Decimal(row["realized_pnl"]) + credit.amount),
                        credited_at,
                        credit.session_id,
                        credit.symbol,
                    ),
                )
                await self._conn.execute(
                    "INSERT INTO income_credits (id, activity_id, session_id, symbol, qty, "
                    "amount, credited_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        credit.id,
                        credit.activity_id,
                        credit.session_id,
                        credit.symbol,
                        str(credit.qty),
                        str(credit.amount),
                        credited_at,
                    ),
                )

    async def get_processed_income_ids(self, activity_ids: Sequence[str]) -> set[str]:
        """The given broker income activities that are already journaled."""
        if not activity_ids:
            return set()
        ph, ids = _in_clause(activity_ids)
        cursor = await self._conn.execute(
            f"SELECT activity_id FROM income_activities WHERE activity_id IN ({ph})", ids
        )
        return {row["activity_id"] for row in await cursor.fetchall()}

    async def get_sessions_with_fills_before(self, symbol: str, before: datetime) -> list[str]:
        """Sessions with a fill in exactly *symbol* strictly before *before*."""
        cursor = await self._conn.execute(
            "SELECT DISTINCT session_id FROM fill_events WHERE symbol = ? AND timestamp < ?",
            (symbol, _ts(before)),
        )
        return [row["session_id"] for row in await cursor.fetchall()]

    async def get_adjusted_session_ids(self, symbol: str, corporate_action_id: str) -> set[str]:
        """Sessions already journaled for this corporate action + symbol."""
        cursor = await self._conn.execute(
            "SELECT session_id FROM position_adjustments "
            "WHERE symbol = ? AND corporate_action_id = ?",
            (symbol, corporate_action_id),
        )
        rows = await cursor.fetchall()
        return {row["session_id"] for row in rows}

    # ── Ledger replay reads (oldest-first application order) ─────────────────

    async def _journal_for_replay(
        self, table: str, time_column: str, session_id: str, symbols: list[str] | None
    ) -> list[aiosqlite.Row]:
        where, params = _session_symbols_where(session_id, symbols)
        cursor = await self._conn.execute(
            f"SELECT * FROM {table} {where} ORDER BY {time_column} ASC, rowid ASC", params
        )
        return list(await cursor.fetchall())

    async def get_fill_events_for_replay(
        self, session_id: str, *, symbols: list[str] | None = None
    ) -> list[FillEvent]:
        """A session's fill events — all, or *symbols*' — in application order.

        rowid breaks same-timestamp ties correctly: fills per (session, symbol)
        are serialized by the virtual book's fill locks, so insert order is
        application order.
        """
        rows = await self._journal_for_replay("fill_events", "timestamp", session_id, symbols)
        return [row_to_fill_event(r) for r in rows]

    async def get_settlements_for_replay(
        self, session_id: str, *, symbols: list[str] | None = None
    ) -> list[SettlementRecord]:
        """A session's settlements — all, or *symbols*' — in application order."""
        rows = await self._journal_for_replay("settlements", "settled_at", session_id, symbols)
        return [row_to_settlement(r) for r in rows]

    async def get_position_adjustments_for_replay(
        self, session_id: str, *, symbols: list[str] | None = None
    ) -> list[PositionAdjustment]:
        """A session's position adjustments — all, or *symbols*' — in application order."""
        rows = await self._journal_for_replay(
            "position_adjustments", "adjusted_at", session_id, symbols
        )
        return [row_to_position_adjustment(r) for r in rows]

    async def get_income_credits_for_replay(self, session_id: str) -> list[IncomeCredit]:
        """All income credits for a session in application order."""
        rows = await self._journal_for_replay("income_credits", "credited_at", session_id, None)
        return [row_to_income_credit(r) for r in rows]

    async def get_order_fees_for_replay(self, session_id: str) -> list[OrderFee]:
        """Every order's fees for a session, with when it last filled and the
        fees it opened with.

        Only a replacement opens with fees. Its opening state is the one whose
        ``updated_at`` is its ``created_at`` (every later write moves
        ``updated_at``): archived at its first update, else still its row.
        """
        cursor = await self._conn.execute(
            "SELECT o.order_id, o.symbol, o.total_fees, o.filled_at, "
            "CASE WHEN o.replaces_order_id IS NULL THEN '0' ELSE COALESCE("
            "(SELECT v.total_fees FROM order_versions v WHERE v.session_id = o.session_id "
            "AND v.order_id = o.order_id AND v.updated_at = o.created_at ORDER BY v.id LIMIT 1), "
            "CASE WHEN o.updated_at = o.created_at THEN o.total_fees END, "
            "'0') END AS opening_fees "
            "FROM orders o WHERE o.session_id = ?",
            (session_id,),
        )
        return [
            OrderFee(
                row["order_id"],
                row["symbol"],
                Decimal(row["total_fees"]),
                _parse_dt(row["filled_at"]) if row["filled_at"] else None,
                Decimal(row["opening_fees"]),
            )
            for row in await cursor.fetchall()
        ]

    async def get_fee_corrections_for_replay(self, session_id: str) -> list[FeeCorrection]:
        """All fee corrections for a session in application order."""
        rows = await self._journal_for_replay("fee_corrections", "corrected_at", session_id, None)
        return [row_to_fee_correction(r) for r in rows]

    async def count_fill_events_for_symbol_since(self, symbol: str, since: datetime) -> int:
        """Count fills in a symbol across all sessions at or after *since*."""
        return await self._count(
            "SELECT COUNT(*) FROM fill_events WHERE symbol = ? AND timestamp >= ?",
            (symbol, _ts(since)),
        )

    # ── Cross-session fill queries ────────────────────────────────────────────

    async def get_all_fill_events(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[FillEvent]:
        """Get fill events across all sessions, most recent first."""
        cursor = await self._conn.execute(
            "SELECT * FROM fill_events ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_fill_event(r) for r in rows]

    async def count_all_fill_events(self) -> int:
        """Count fill events across all sessions."""
        return await self._count("SELECT COUNT(*) FROM fill_events")

    # ── Settlements ─────────────────────────────────────────────────────────

    async def get_session_settlements(
        self,
        session_id: str,
        *,
        symbols: list[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[SettlementRecord]:
        """Get settlement records for a session, most recent first."""
        where, where_params = _session_symbols_where(session_id, symbols)
        query = f"SELECT * FROM settlements {where} ORDER BY settled_at DESC"
        params: list[str | int] = [*where_params]
        if limit is not None or offset:
            query += " LIMIT ?"
            params.append(limit if limit is not None else -1)
        if offset:
            query += " OFFSET ?"
            params.append(offset)
        cursor = await self._conn.execute(query, params)
        rows = await cursor.fetchall()
        return [row_to_settlement(r) for r in rows]

    async def count_session_settlements(
        self, session_id: str, *, symbols: list[str] | None = None
    ) -> int:
        """Count settlement records for a session under the same filters as the page."""
        where, params = _session_symbols_where(session_id, symbols)
        return await self._count(f"SELECT COUNT(*) FROM settlements {where}", tuple(params))

    # ── Reconciliation Positions ──────────────────────────────────────────

    async def get_all_virtual_positions_by_symbol(
        self, *, markets: set[MarketType] | None = None
    ) -> dict[str, list[PositionRow]]:
        """Get all open virtual positions grouped by symbol (for reconciliation).

        Uses ``CAST(qty AS REAL) != 0`` to filter zero-qty rows stored as TEXT.
        The REAL cast correctly handles all zero string representations —
        including the scientific-notation form ``str(Decimal)`` emits for
        small-scale zeros like '0E-8' (a fully closed 8-dp crypto position).
        Dust like '1E-9' correctly reads as open; a false zero would need a
        double-subnormal (< ~5e-324), unreachable for trading quantities.

        When *markets* is provided, only positions from sessions of those market
        types are included (JOIN with ``sessions``).  Used by drift detection to
        avoid cross-market contamination (e.g. prediction-market positions
        appearing in equity drift checks).
        """
        if markets:
            # market column stores comma-separated values for multi-market
            # sessions (e.g. "crypto,stocks"), so use INSTR for substring matching
            clauses = " OR ".join(
                "INSTR(',' || s.market || ',', ',' || ? || ',') > 0" for _ in markets
            )
            cursor = await self._conn.execute(
                f"SELECT sp.* FROM session_positions sp "
                f"JOIN sessions s ON s.id = sp.session_id "
                f"WHERE CAST(sp.qty AS REAL) != 0 AND ({clauses})",
                tuple(m.value for m in markets),
            )
        else:
            cursor = await self._conn.execute(
                "SELECT * FROM session_positions WHERE CAST(qty AS REAL) != 0"
            )
        rows = await cursor.fetchall()
        result: dict[str, list[PositionRow]] = defaultdict(list)
        for r in rows:
            result[r["symbol"]].append(row_to_position_row(r))
        return dict(result)

    async def get_sessions_with_open_positions(self) -> set[str]:
        """Return session IDs that have at least one non-zero position."""
        cursor = await self._conn.execute(
            "SELECT DISTINCT session_id FROM session_positions WHERE CAST(qty AS REAL) != 0"
        )
        return {row["session_id"] for row in await cursor.fetchall()}

    async def get_sessions_needing_snapshot(self) -> set[str]:
        """Session IDs holding positions, or whose book changed after their latest
        snapshot (a late fill, settlement or adjustment that left it flat)."""
        cursor = await self._conn.execute(
            "SELECT DISTINCT sp.session_id FROM session_positions sp "
            "WHERE CAST(sp.qty AS REAL) != 0 OR sp.updated_at > COALESCE("
            "(SELECT MAX(ps.timestamp) FROM portfolio_snapshots ps "
            "WHERE ps.session_id = sp.session_id), '')"
        )
        return {row["session_id"] for row in await cursor.fetchall()}

    # ── Bulk Position Queries (N+1 fix) ─────────────────────────────────────

    async def get_positions_bulk(self, session_ids: list[str]) -> dict[str, list[PositionRow]]:
        """Get open (non-zero qty) positions grouped by session_id."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT * FROM session_positions "
            f"WHERE session_id IN ({ph}) AND CAST(qty AS REAL) != 0",
            ids,
        )
        rows = await cursor.fetchall()
        grouped: dict[str, list[PositionRow]] = defaultdict(list)
        for row in rows:
            grouped[row["session_id"]].append(row_to_position_row(row))
        return dict(grouped)

    async def get_closed_positions(self, session_id: str) -> list[PositionRow]:
        """Get closed (zero-qty) positions with non-zero realized P&L."""
        cursor = await self._conn.execute(
            f"SELECT * FROM session_positions WHERE session_id = ? AND {_CLOSED_WHERE}",
            (session_id,),
        )
        return [row_to_position_row(row) for row in await cursor.fetchall()]

    async def count_closed_positions(self, session_id: str) -> int:
        """Count closed (zero-qty) positions with non-zero realized P&L."""
        return await self._count(
            f"SELECT COUNT(*) FROM session_positions WHERE session_id = ? AND {_CLOSED_WHERE}",
            (session_id,),
        )

    async def get_all_closed_positions(self) -> list[PositionRow]:
        """Get closed (zero-qty) positions with non-zero realized P&L across all sessions."""
        cursor = await self._conn.execute(
            f"SELECT * FROM session_positions WHERE {_CLOSED_WHERE} ORDER BY updated_at DESC",
        )
        return [row_to_position_row(row) for row in await cursor.fetchall()]

    async def get_realized_pnl_rows_bulk(self, session_ids: list[str]) -> dict[str, list[Decimal]]:
        """Each position row's realized P&L, by session, in a single query."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT session_id, realized_pnl FROM session_positions WHERE session_id IN ({ph})",
            ids,
        )
        result: dict[str, list[Decimal]] = defaultdict(list)
        for row in await cursor.fetchall():
            result[row["session_id"]].append(Decimal(row["realized_pnl"]))
        return dict(result)

    async def get_position_counts_by_session(self, session_ids: list[str]) -> dict[str, int]:
        """Get active (non-zero qty) position counts per session in a single query."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        cursor = await self._conn.execute(
            f"SELECT session_id, COUNT(*) as pos_count "
            f"FROM session_positions "
            f"WHERE session_id IN ({ph}) AND CAST(qty AS REAL) != 0 "
            f"GROUP BY session_id",
            ids,
        )
        rows = await cursor.fetchall()
        return {row["session_id"]: row["pos_count"] for row in rows}

    async def get_session_realized_pnl(self, session_id: str) -> Decimal:
        """Sum realized P&L across ALL positions for a session (including closed)."""
        cursor = await self._conn.execute(
            "SELECT realized_pnl FROM session_positions WHERE session_id = ?",
            (session_id,),
        )
        rows = await cursor.fetchall()
        if not rows:
            return ZERO
        return sum((Decimal(r["realized_pnl"]) for r in rows), ZERO)
