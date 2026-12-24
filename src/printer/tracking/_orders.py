"""Orders mixin — order recording, queries, and bulk operations."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from printer.support.utils import ZERO, opt_decimal
from printer.tracking._base import TrackingStoreBase
from printer.tracking._converters import row_to_order
from printer.tracking._helpers import (
    _in_clause,
    _now_iso,
    _opt_str,
    _ts,
    symbol_filter,
    terminal_at_assignment,
)
from printer.tracking.models import OrderLog
from printer.trading.models import TERMINAL_ORDER_STATUSES, OrderClass, OrderSide, OrderStatus
from printer.trading.orders import (
    PendingSells,
    WorkingBuy,
    committed_buy_notional,
    reserve_price,
    reserved_notional,
    working_qty,
)

MIN_ORDER_ID_PREFIX = 8


def _remaining_qty(row: Any) -> Decimal:
    """Unfilled qty on a raw orders row."""
    return Decimal(row["qty"]) - Decimal(row["filled_qty"])


def _row_reserve_price(row: Any) -> Decimal | None:
    """``reserve_price`` of a raw orders row."""
    return reserve_price(
        opt_decimal(row["limit_price"]),
        opt_decimal(row["stop_price"]),
        opt_decimal(row["risk_price"]),
    )


# Working rows with what their parent has filled, for _sum_pending_qty.
_PENDING_ROWS_SQL = (
    "SELECT o.order_id, o.symbol, o.side, o.qty, o.filled_qty, o.parent_order_id, "
    "p.side AS parent_side, p.filled_qty AS parent_filled "
    "FROM orders o LEFT JOIN orders p ON p.order_id = o.parent_order_id "
)


def _pending_qty(row: Any) -> Decimal:
    """Unfilled qty a working row can still trade. An exit leg (its parent an
    entry on the other side) trades only what its entry has filled."""
    remaining = _remaining_qty(row)
    if row["parent_side"] is None or row["parent_side"] == row["side"]:
        return remaining
    delivered = Decimal(row["parent_filled"]) - Decimal(row["filled_qty"])
    return max(min(remaining, delivered), ZERO)


def _sum_pending_qty(rows: Iterable[Any]) -> Decimal:
    """Sum ``_pending_qty`` for one side, collapsing OCO/bracket legs.

    Rows must carry the columns ``_PENDING_ROWS_SQL`` selects.
    """
    return working_qty((r["parent_order_id"], r["order_id"], _pending_qty(r)) for r in rows)


def _orders_where(
    session_id: str,
    *,
    open_only: bool = False,
    cycle_ids: list[str] | None = None,
    symbols: list[str] | None = None,
) -> tuple[str, tuple[object, ...]]:
    """Build WHERE clause for orders queries."""
    conditions: list[str] = ["session_id = ?"]
    params_list: list[object] = [session_id]

    if open_only:
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        conditions.append(f"status NOT IN ({ph})")
        params_list.extend(statuses)

    if cycle_ids is not None:
        ph, ids = _in_clause(cycle_ids)
        conditions.append(f"cycle_id IN ({ph})")
        params_list.extend(ids)

    if symbols:
        condition, symbol_params = symbol_filter(symbols)
        conditions.append(condition)
        params_list.extend(symbol_params)

    where = "WHERE " + " AND ".join(conditions)
    return where, tuple(params_list)


class OrderVersionsMixin(TrackingStoreBase):
    """The one writer of orders UPDATEs, archiving the row it rewrites.

    Each update first copies the order's current row into ``order_versions``,
    stamped ``superseded_at`` with the write's own timestamp, in the same
    transaction — so the order's state at any instant is a lookup, like notes.
    """

    # Bound by _bind_order_archive at store open.
    _archive_order_sql: str

    async def _bind_order_archive(self) -> None:
        """Archive the columns orders and order_versions share in the live
        schema, so a column a later migration adds to both is kept even by
        code that predates it."""
        cursor = await self._conn.execute("PRAGMA table_info(order_versions)")
        versioned = {row[1] for row in await cursor.fetchall()}
        cursor = await self._conn.execute("PRAGMA table_info(orders)")
        columns = ", ".join(row[1] for row in await cursor.fetchall() if row[1] in versioned)
        self._archive_order_sql = (
            f"INSERT INTO order_versions (superseded_at, {columns}) "
            f"SELECT ?, {columns} FROM orders WHERE order_id = ?"
        )

    async def _update_order(
        self,
        order_id: str,
        now: str,
        assignments: str,
        params: Sequence[object],
        *,
        if_status: str | None = None,
    ) -> int:
        """``UPDATE orders SET <assignments> WHERE order_id = ?`` after archiving
        the row as superseded at *now*, joining the caller's transaction if one
        is open; with *if_status*, only while the row holds that status. Returns
        the rows updated (0 when the order doesn't exist or doesn't match)."""
        status_match = "" if if_status is None else " AND status = ?"
        keys = (order_id,) if if_status is None else (order_id, if_status)
        async with self._transaction():
            await self._conn.execute(self._archive_order_sql + status_match, (now, *keys))
            cursor = await self._conn.execute(
                f"UPDATE orders SET {assignments} WHERE order_id = ?{status_match}",
                (*params, *keys),
            )
            return cursor.rowcount


class OrdersMixin(OrderVersionsMixin):
    """Order CRUD, queries, and bulk order/position count operations."""

    # ── Order Queries (reads from unified orders table) ────────────────────

    async def get_orders(
        self,
        cycle_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[OrderLog]:
        """Get orders for a cycle.

        When *limit* is None (default), returns all orders; when set, applies
        LIMIT/OFFSET for pagination.
        """
        sql = "SELECT * FROM orders WHERE cycle_id = ? ORDER BY created_at"
        params: tuple[object, ...] = (cycle_id,)
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = (*params, limit, offset)
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def count_orders(self, cycle_id: str) -> int:
        """Count orders in a cycle (for pagination metadata)."""
        return await self._count(
            "SELECT COUNT(*) FROM orders WHERE cycle_id = ?",
            (cycle_id,),
        )

    async def get_session_orders(
        self,
        session_id: str,
        *,
        open_only: bool = False,
        symbols: list[str] | None = None,
        cycle_ids: list[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[OrderLog]:
        """Get a session's orders, newest first, with optional filters.

        ``open_only`` restricts to non-terminal statuses; ``cycle_ids``
        restricts to orders placed in those cycles. When *limit* is None
        (default), returns all matching orders; when set, applies
        LIMIT/OFFSET for pagination.
        """
        where, params = _orders_where(
            session_id, open_only=open_only, cycle_ids=cycle_ids, symbols=symbols
        )
        sql = f"SELECT * FROM orders {where} ORDER BY created_at DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = (*params, limit, offset)
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def count_session_orders(
        self,
        session_id: str,
        *,
        open_only: bool = False,
        symbols: list[str] | None = None,
        cycle_ids: list[str] | None = None,
    ) -> int:
        """Count a session's orders under the same filters as get_session_orders."""
        where, params = _orders_where(
            session_id, open_only=open_only, cycle_ids=cycle_ids, symbols=symbols
        )
        return await self._count(f"SELECT COUNT(*) FROM orders {where}", params)

    # ── Session Orders ─────────────────────────────────────────────────────

    async def record_session_order(
        self,
        order_id: str,
        client_order_id: str,
        session_id: str,
        strategy_name: str,
        symbol: str,
        side: str,
        qty: Decimal,
        order_type: str | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        time_in_force: str | None = None,
        expires_at: datetime | None = None,
        extended_hours: bool | None = None,
        cycle_id: str | None = None,
        parent_order_id: str | None = None,
        order_class: str = "simple",
        status: str = "submitted",
        spread_group_id: str | None = None,
        thesis: str | None = None,
        invalidation: str | None = None,
        replaces_order_id: str | None = None,
        risk_price: Decimal | None = None,
        filled_qty: Decimal = ZERO,
        filled_avg_price: Decimal | None = None,
        total_fees: Decimal = ZERO,
    ) -> None:
        """Record an order in the orders table, opening at the given fill state."""
        now = _now_iso()
        await self._write(
            "INSERT INTO orders (order_id, client_order_id, session_id, "
            "strategy_name, symbol, side, qty, filled_qty, filled_avg_price, total_fees, "
            "status, created_at, updated_at, "
            "terminal_at, order_type, limit_price, stop_price, trail_percent, "
            "time_in_force, expires_at, extended_hours, "
            "cycle_id, parent_order_id, order_class, spread_group_id, thesis, invalidation, "
            "replaces_order_id, risk_price) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
            "?, ?, ?, ?)",
            (
                order_id,
                client_order_id,
                session_id,
                strategy_name,
                symbol,
                side,
                str(qty),
                str(filled_qty),
                _opt_str(filled_avg_price),
                str(total_fees),
                status,
                now,
                now,
                now if status in TERMINAL_ORDER_STATUSES else None,
                order_type,
                _opt_str(limit_price),
                _opt_str(stop_price),
                _opt_str(trail_percent),
                time_in_force,
                expires_at.isoformat() if expires_at is not None else None,
                None if extended_hours is None else int(extended_hours),
                cycle_id,
                parent_order_id,
                order_class,
                spread_group_id,
                thesis,
                invalidation,
                replaces_order_id,
                _opt_str(risk_price),
            ),
        )

    async def update_session_order(
        self,
        order_id: str,
        *,
        status: str | None = None,
        replacement_fill_checked: int | None = None,
        stop_price: Decimal | None = None,
        qty: Decimal | None = None,
        if_status: str | None = None,
    ) -> bool:
        """Update order fields; only the passed (non-None) fields are written,
        and with *if_status* only while the order holds that status. Returns
        whether the order was updated."""
        updates: dict[str, str | int | None] = {
            "status": status,
            "replacement_fill_checked": replacement_fill_checked,
            "stop_price": _opt_str(stop_price),
            "qty": _opt_str(qty),
        }
        sets = {col: val for col, val in updates.items() if val is not None}
        if not sets:
            return False
        now = _now_iso()
        assignments = [f"{col} = ?" for col in ("updated_at", *sets)]
        params: list[str | int | bool | None] = [now, *sets.values()]
        if status is not None:
            terminal_sql, terminal_params = terminal_at_assignment(status, now)
            assignments.append(terminal_sql)
            params.extend(terminal_params)
        updated = await self._update_order(
            order_id, now, ", ".join(assignments), params, if_status=if_status
        )
        return updated > 0

    async def reparent_orders(self, parent_order_id: str, new_parent_order_id: str) -> None:
        """Point every working order whose parent is *parent_order_id* at
        *new_parent_order_id*; a finished one keeps the parent it ended under."""
        now = _now_iso()
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        async with self._transaction():
            cursor = await self._conn.execute(
                f"SELECT order_id FROM orders WHERE parent_order_id = ? AND status NOT IN ({ph})",
                (parent_order_id, *statuses),
            )
            for row in await cursor.fetchall():
                await self._update_order(
                    row["order_id"],
                    now,
                    "updated_at = ?, parent_order_id = ?",
                    (now, new_parent_order_id),
                )

    async def match_session_orders(
        self, session_id: str, order_id: str, *, limit: int
    ) -> list[OrderLog]:
        """A session's orders matching a possibly-abbreviated ID, newest first.

        LLM agents abbreviate UUIDs the way developers shorten git hashes, so
        an ID of ``MIN_ORDER_ID_PREFIX``+ characters with no exact match falls
        back to the orders it prefixes — several rows means it's ambiguous.
        An exact match is returned alone.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM orders WHERE session_id = ? AND order_id = ?",
            (session_id, order_id),
        )
        row = await cursor.fetchone()
        if row is not None:
            return [row_to_order(row)]
        if len(order_id) < MIN_ORDER_ID_PREFIX:
            return []
        # substr, not LIKE: agent input must not act as a wildcard pattern.
        cursor = await self._conn.execute(
            "SELECT * FROM orders WHERE session_id = ? AND substr(order_id, 1, ?) = ?"
            " ORDER BY created_at DESC LIMIT ?",
            (session_id, len(order_id), order_id, limit),
        )
        return [row_to_order(r) for r in await cursor.fetchall()]

    async def get_session_order(self, order_id: str) -> OrderLog | None:
        """Get an order by broker order_id."""
        cursor = await self._conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        row = await cursor.fetchone()
        return row_to_order(row) if row else None

    async def get_linked_orders(self, order_id: str) -> list[OrderLog]:
        """Orders sharing a bracket/OCO group with ``order_id``, excluding it.

        A child's group is its parent plus siblings; a parent's is its children.
        A re-priced leg's predecessor keeps the parent link but is no longer a leg.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM orders WHERE order_id != ? AND status != ? AND ("
            "parent_order_id = COALESCE((SELECT parent_order_id FROM orders WHERE order_id = ?), ?)"
            " OR order_id = (SELECT parent_order_id FROM orders WHERE order_id = ?))",
            (order_id, OrderStatus.REPLACED.value, order_id, order_id, order_id),
        )
        return [row_to_order(r) for r in await cursor.fetchall()]

    async def get_order_session(self, order_id: str) -> str | None:
        """Look up which session owns an order. Returns session_id or None."""
        cursor = await self._conn.execute(
            "SELECT session_id FROM orders WHERE order_id = ?",
            (order_id,),
        )
        row = await cursor.fetchone()
        return row["session_id"] if row else None

    async def get_spread_legs(self, session_id: str, spread_group_id: str) -> list[OrderLog]:
        """A session's leg rows of the spread order ``spread_group_id``, oldest first."""
        cursor = await self._conn.execute(
            "SELECT * FROM orders WHERE session_id = ? AND spread_group_id = ? ORDER BY created_at",
            (session_id, spread_group_id),
        )
        return [row_to_order(r) for r in await cursor.fetchall()]

    async def get_pending_session_orders(self, session_id: str | None = None) -> list[OrderLog]:
        """Get orders with non-terminal statuses for reconciliation."""
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        if session_id:
            cursor = await self._conn.execute(
                f"SELECT * FROM orders WHERE session_id = ? AND status NOT IN ({ph})",
                (session_id, *statuses),
            )
        else:
            cursor = await self._conn.execute(
                f"SELECT * FROM orders WHERE status NOT IN ({ph})",
                statuses,
            )
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def get_orders_terminal_since(self, session_id: str, since: datetime) -> list[OrderLog]:
        """Orders that reached a terminal status at or after *since*, newest first.

        ``replaced`` is excluded: replaces only happen from agent action inside a cycle.
        """
        cursor = await self._conn.execute(
            "SELECT * FROM orders WHERE session_id = ? AND status != 'replaced' "
            "AND terminal_at >= ? ORDER BY terminal_at DESC",
            (session_id, _ts(since)),
        )
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def get_unchecked_replaced_orders(
        self, session_ids: set[str] | None = None
    ) -> list[OrderLog]:
        """Get replaced orders whose broker fills haven't been verified yet."""
        query = "SELECT * FROM orders WHERE status = 'replaced' AND replacement_fill_checked = 0"
        params: list[str] = []
        if session_ids:
            ph, sids = _in_clause(session_ids)
            query += f" AND session_id IN ({ph})"
            params.extend(sids)
        cursor = await self._conn.execute(query, tuple(params))
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def get_pending_sell_qty(self, session_id: str, symbol: str) -> Decimal:
        """Sum unfilled sell qty for pending orders on a symbol.

        Mutually exclusive bracket/OCO legs contribute only their max remaining
        qty — at most one of them fills — and a bracket or OTO exit only what
        its entry has filled. Independent sells sum normally.
        """
        return await self._get_pending_side_qty(session_id, symbol, "sell")

    async def get_pending_buy_qty(self, session_id: str, symbol: str) -> Decimal:
        """Sum unfilled buy qty for pending orders on a symbol.

        Same leg-collapsing rules as ``get_pending_sell_qty``.
        """
        return await self._get_pending_side_qty(session_id, symbol, "buy")

    async def _get_pending_side_qty(self, session_id: str, symbol: str, side: str) -> Decimal:
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        cursor = await self._conn.execute(
            _PENDING_ROWS_SQL + "WHERE o.session_id = ? AND o.symbol = ? "
            f"AND o.side = ? AND o.status NOT IN ({ph})",
            (session_id, symbol, side, *statuses),
        )
        rows = await cursor.fetchall()
        return _sum_pending_qty(rows)

    async def get_pending_buy_notional_by_symbol(
        self, session_id: str | None, *, exclude_order_id: str | None = None
    ) -> dict[str, Decimal]:
        """Sum the remaining notional that pending BUY orders commit, by symbol.

        ``session_id=None`` spans every session. Notional is position-unit
        adjusted (stored prices already are; options carry the x100 contract
        multiplier), so it compares directly against cost basis and position
        values. ``exclude_order_id`` leaves out the order a replace is amending.

        Each order is priced by ``reserve_price`` and ``reserved_notional``.
        Mutually exclusive OCO/bracket legs contribute only their max. A working
        spread's max loss is here, on its first buy leg. Symbols with no
        remaining notional are omitted.

        Sells are in ``get_pending_sell_notional_by_symbol``.
        """
        ph_status, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        conditions = ["side = 'buy'", f"status NOT IN ({ph_status})"]
        params: list[object] = list(statuses)
        if session_id is not None:
            conditions.append("session_id = ?")
            params.append(session_id)
        if exclude_order_id is not None:
            conditions.append("order_id != ?")
            params.append(exclude_order_id)
        cursor = await self._conn.execute(
            "SELECT order_id, symbol, qty, filled_qty, limit_price, stop_price, risk_price, "
            f"parent_order_id FROM orders WHERE {' AND '.join(conditions)}",
            params,
        )
        return committed_buy_notional(
            WorkingBuy(
                order_id=r["order_id"],
                parent_order_id=r["parent_order_id"],
                symbol=r["symbol"],
                remaining=_remaining_qty(r),
                stored_price=_row_reserve_price(r),
            )
            for r in await cursor.fetchall()
        )

    async def get_pending_sell_notional_by_symbol(
        self, session_id: str, *, exclude_order_id: str | None = None
    ) -> dict[str, PendingSells]:
        """What a session's working sells would sell, by symbol: their unfilled qty
        and its value at each order's ``reserve_price``.

        Exit legs a broker attached to another order are left out (they sell only
        what their parent bought), as are spread legs, which reserve through the
        spread's max loss. ``exclude_order_id`` leaves out the order a replace is
        amending.
        """
        ph_status, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        conditions = [
            "session_id = ?",
            "side = 'sell'",
            "parent_order_id IS NULL",
            "order_class IS NOT ?",
            f"status NOT IN ({ph_status})",
        ]
        params: list[object] = [session_id, OrderClass.MLEG.value, *statuses]
        if exclude_order_id is not None:
            conditions.append("order_id != ?")
            params.append(exclude_order_id)
        cursor = await self._conn.execute(
            "SELECT symbol, qty, filled_qty, limit_price, stop_price, risk_price "
            f"FROM orders WHERE {' AND '.join(conditions)}",
            params,
        )
        totals: dict[str, PendingSells] = {}
        for r in await cursor.fetchall():
            remaining = _remaining_qty(r)
            if remaining <= ZERO:
                continue
            value = reserved_notional(r["symbol"], remaining, _row_reserve_price(r))
            qty, notional = totals.get(r["symbol"], PendingSells(ZERO, ZERO))
            totals[r["symbol"]] = PendingSells(qty + remaining, notional + value)
        return totals

    async def get_pending_spread_notional_by_symbol(
        self, session_id: str, *, exclude_order_id: str | None = None
    ) -> dict[str, Decimal]:
        """The max loss a session's working spreads reserve, by leg symbol.

        These are the amounts ``get_pending_buy_notional_by_symbol`` counts for
        spread legs, priced the same way, so a check can tell them apart. Every
        leg with qty still working is listed, at zero when it reserves nothing:
        each opens a position when it fills.
        """
        ph_status, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        conditions = ["session_id = ?", "order_class = ?", f"status NOT IN ({ph_status})"]
        params: list[object] = [session_id, OrderClass.MLEG.value, *statuses]
        if exclude_order_id is not None:
            conditions.append("order_id != ?")
            params.append(exclude_order_id)
        cursor = await self._conn.execute(
            "SELECT symbol, side, qty, filled_qty, limit_price, stop_price, risk_price "
            f"FROM orders WHERE {' AND '.join(conditions)}",
            params,
        )
        totals: dict[str, Decimal] = {}
        for r in await cursor.fetchall():
            remaining = _remaining_qty(r)
            if remaining <= ZERO:
                continue
            notional = ZERO
            if r["side"] == OrderSide.BUY.value:
                notional = reserved_notional(r["symbol"], remaining, _row_reserve_price(r))
            totals[r["symbol"]] = totals.get(r["symbol"], ZERO) + notional
        return totals

    async def get_pending_sells_by_symbol(self, session_id: str) -> dict[str, Decimal]:
        """Return remaining pending-sell qty per symbol for a session.

        Matches :meth:`get_pending_sell_qty` semantics — mutually exclusive
        bracket/OCO legs collapse to their max remaining qty, independent sells
        sum normally.  Symbols with zero pending sell qty are omitted.
        """
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        cursor = await self._conn.execute(
            _PENDING_ROWS_SQL + "WHERE o.session_id = ? AND o.side = 'sell' "
            f"AND o.status NOT IN ({ph})",
            (session_id, *statuses),
        )
        rows = await cursor.fetchall()
        by_symbol: dict[str, list[Any]] = defaultdict(list)
        for r in rows:
            by_symbol[r["symbol"]].append(r)
        totals: dict[str, Decimal] = {}
        for sym, sym_rows in by_symbol.items():
            total = _sum_pending_qty(sym_rows)
            if total > ZERO:
                totals[sym] = total
        return totals

    async def get_open_symbol_orders(self, session_id: str, symbol: str) -> list[OrderLog]:
        """Get all open (non-terminal) orders for a symbol in a session."""
        ph, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        cursor = await self._conn.execute(
            f"SELECT * FROM orders WHERE session_id = ? AND symbol = ? AND status NOT IN ({ph})",
            (session_id, symbol, *statuses),
        )
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    # ── Bulk order queries (N+1 fix) ────────────────────────────────────────

    async def get_order_counts_by_session(
        self, session_ids: list[str], since: datetime | None = None
    ) -> dict[str, int]:
        """Get order counts per session in a single query."""
        if not session_ids:
            return {}
        ph, ids = _in_clause(session_ids)
        where = f"session_id IN ({ph})"
        params: list[object] = list(ids)
        if since is not None:
            where += " AND created_at >= ?"
            params.append(_ts(since))
        cursor = await self._conn.execute(
            f"SELECT session_id, COUNT(*) as order_count "
            f"FROM orders WHERE {where} "
            f"GROUP BY session_id",
            params,
        )
        rows = await cursor.fetchall()
        return {row["session_id"]: row["order_count"] for row in rows}

    # ── Cross-session order queries ──────────────────────────────────────────

    async def get_all_orders(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[OrderLog]:
        """Get orders across all sessions, most recent first."""
        cursor = await self._conn.execute(
            "SELECT * FROM orders ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        return [row_to_order(r) for r in rows]

    async def count_all_orders(self) -> int:
        """Count total orders across all sessions."""
        return await self._count("SELECT COUNT(*) FROM orders")

    async def get_pending_order_counts_by_session(self, session_ids: list[str]) -> dict[str, int]:
        """Get pending (non-terminal) order counts per session."""
        if not session_ids:
            return {}
        ph_sessions, s_ids = _in_clause(session_ids)
        ph_statuses, statuses = _in_clause(TERMINAL_ORDER_STATUSES)
        cursor = await self._conn.execute(
            f"SELECT session_id, COUNT(*) as pending_count "
            f"FROM orders "
            f"WHERE session_id IN ({ph_sessions}) "
            f"AND status NOT IN ({ph_statuses}) "
            f"GROUP BY session_id",
            (*s_ids, *statuses),
        )
        rows = await cursor.fetchall()
        return {row["session_id"]: row["pending_count"] for row in rows}
