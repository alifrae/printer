"""The demo: a seeded database the dashboard serves, with nothing behind it that trades."""

import asyncio
import hashlib
import html
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import jsonschema  # type: ignore[import-untyped]
import pytest
from fastmcp.exceptions import ToolError
from typer.testing import CliRunner

from printer.brokers import BROKERS
from printer.brokers.alpaca.broker import AlpacaBroker
from printer.cli import app
from printer.config import RiskLimits
from printer.core.strategy import load_strategy
from printer.core.virtual_book import VirtualBook
from printer.dashboard.deps import dashboard_state
from printer.dashboard.routes.api import NO_TOOL_SERVER
from printer.dashboard.routes.exports import FILL_COLUMNS, TRADE_COLUMNS
from printer.demo.seed import seed
from printer.demo.server import READ_ONLY, DemoFiles, DemoRefusedError, create_demo_app
from printer.demo.settings import DemoSettings
from printer.demo.story import NATIVE_TOOLS, Call, Cycle, SessionStory, Story, build_story
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.server import create_unified_mcp
from printer.mcp.state import StockServerState, UnifiedResources
from printer.mcp.tools.market.execution import RISK_REJECTION_AUDIT_TOOL
from printer.mcp.tools.market.trading import place_stock_order
from printer.support.paths import PRINTER_DIR, PROJECT_ROOT
from printer.support.types import MarketType, TradingMode
from printer.support.utils import AGGREGATE_SESSION_ID, ZERO
from printer.tracking.store import TrackingStore
from printer.trading.models import Order, OrderRequest, OrderSide, OrderStatus
from printer.trading.sessions import ET
from tests.conftest import SeededDemo, dashboard_client, demo_app, read_rows
from tests.helpers import make_base_state_kwargs, make_ctx, make_settings, money, summary_tiles


def _last_snapshots(db: Path) -> dict[str, sqlite3.Row]:
    rows = read_rows(
        db,
        "SELECT s.strategy_name, ps.total_pnl, ps.capital_allocation FROM sessions s "
        "JOIN portfolio_snapshots ps ON ps.rowid = (SELECT rowid FROM portfolio_snapshots "
        "WHERE session_id = s.id ORDER BY timestamp DESC LIMIT 1)",
    )
    return {r["strategy_name"]: r for r in rows}


def _story_fingerprint(story: Story) -> list[object]:
    return [
        (
            s.id,
            s.strategy,
            s.started,
            s.stopped,
            [(c.at, c.summary, c.plan, c.thinking, c.orders, c.tokens, c.wake) for c in s.cycles],
        )
        for s in story.sessions
    ] + [story.marks(), [(r.at, r.assessment) for r in story.ops_runs]]


# Rows the seed writes, without the ids each write picks for itself.
_CONTENT = {
    "sessions": "SELECT id, strategy_name, harness, model, status, cycle_count, market "
    "FROM sessions ORDER BY id",
    "cycles": "SELECT session_id, status, structured_output, error, wake_reason "
    "FROM cycles_full ORDER BY started_at",
    "orders": "SELECT session_id, symbol, side, qty, filled_qty, filled_avg_price, status, "
    "order_type, limit_price, total_fees, thesis FROM orders ORDER BY created_at",
    "positions": "SELECT session_id, symbol, qty, avg_entry_price, realized_pnl "
    "FROM session_positions ORDER BY session_id, symbol",
    "notes": "SELECT session_id, key, content FROM notes ORDER BY session_id, key",
    "snapshots": "SELECT session_id, equity, total_pnl, benchmark_price "
    "FROM portfolio_snapshots ORDER BY session_id, timestamp",
    "findings": "SELECT severity, category, finding, outcome FROM ops_findings ORDER BY created_at",
    "runs": "SELECT agent_type, session_id, status, started_at, ended_at, duration_ms, "
    "cost_usd FROM agent_runs ORDER BY started_at, agent_type",
}


class TestStory:
    def test_the_same_moment_tells_the_same_story(self) -> None:
        now = datetime(2026, 12, 17, 21, 4, tzinfo=UTC)
        assert _story_fingerprint(build_story(now)) == _story_fingerprint(build_story(now))

    def test_each_story_is_written_for_its_strategy_files_capital(self) -> None:
        """Position sizes and reports assume a session's capital, and the dashboard
        values the session on its strategy file's: the two agree."""
        story = build_story(datetime(2026, 12, 17, 21, 4, tzinfo=UTC))
        assert {s.strategy: s.allocation for s in story.sessions} == {
            s.strategy: load_strategy(s.strategy, trading_mode=TradingMode.PAPER).capital_allocation
            for s in story.sessions
        }

    def test_every_session_runs_a_bundled_strategy(self, seeded_demo: SeededDemo) -> None:
        names = {
            r[0] for r in read_rows(seeded_demo.files.db, "SELECT strategy_name FROM sessions")
        }
        bundled = {
            path.stem
            for folder in ("examples", "_test")
            for path in (PROJECT_ROOT / "strategies" / folder).glob("*.yml")
        }
        assert names and names <= bundled

    def test_results_are_small_and_mixed(self, seeded_demo: SeededDemo) -> None:
        """No session shows a gain a reader could take for a performance claim, and
        together they are near flat."""
        last = _last_snapshots(seeded_demo.files.db)
        returns = {
            name: Decimal(r["total_pnl"]) / Decimal(r["capital_allocation"])
            for name, r in last.items()
        }
        assert all(abs(r) < Decimal("0.02") for r in returns.values()), returns
        assert any(r > 0 for r in returns.values()) and any(r < 0 for r in returns.values())
        total = sum((Decimal(r["total_pnl"]) for r in last.values()), Decimal(0))
        allocated = sum((Decimal(r["capital_allocation"]) for r in last.values()), Decimal(0))
        assert abs(total) < allocated * Decimal("0.005"), total


class TestSeed:
    async def test_the_same_moment_seeds_the_same_rows(
        self, seeded_demo: SeededDemo, tmp_path: Path
    ) -> None:
        again = DemoFiles(tmp_path / "demo")
        await again.prepare(seeded_demo.now)

        for table, sql in _CONTENT.items():
            first = [tuple(r) for r in read_rows(seeded_demo.files.db, sql)]
            assert first == [tuple(r) for r in read_rows(again.db, sql)], table

    def test_a_stock_session_snapshots_round_the_clock_still_while_closed(
        self, seeded_demo: SeededDemo
    ) -> None:
        """Snapshots run every hour, weekends included, and a stock book holds its
        value while its market is closed."""
        rows = read_rows(
            seeded_demo.files.db,
            "SELECT ps.timestamp, ps.total_pnl, ps.benchmark_price FROM portfolio_snapshots ps "
            "JOIN sessions s ON s.id = ps.session_id "
            "WHERE s.strategy_name = 'example-stock-trader' ORDER BY ps.timestamp",
        )
        weekends: defaultdict[int, set[tuple[str, str]]] = defaultdict(set)
        for row in rows:
            local = datetime.fromisoformat(row["timestamp"]).astimezone(ET)
            if local.weekday() >= 5:
                weekends[local.isocalendar().week].add((row["total_pnl"], row["benchmark_price"]))
        assert len(weekends) >= 3
        assert all(len(values) == 1 for values in weekends.values()), weekends

    def test_percentage_limits_resolve_on_capital_as_a_cycle_does(
        self, seeded_demo: SeededDemo
    ) -> None:
        """A cycle resolves its percentage limits on the allocation plus realized P&L,
        with no unrealized gain in the base: the latest one, after the last sale."""
        db = seeded_demo.files.db
        (cycle,) = read_rows(
            db,
            "SELECT c.config_snapshot FROM cycles_full c JOIN sessions s ON s.id = c.session_id "
            "WHERE s.strategy_name = 'example-stock-trader' ORDER BY c.started_at DESC LIMIT 1",
        )
        (row,) = read_rows(
            db,
            "SELECT SUM(CAST(p.realized_pnl AS REAL)) FROM session_positions p "
            "JOIN sessions s ON s.id = p.session_id WHERE s.strategy_name = 'example-stock-trader'",
        )
        base = Decimal(10_000) + Decimal(str(row[0])).quantize(Decimal("0.01"))
        snapshot = json.loads(cycle["config_snapshot"])
        limits, pcts = snapshot["risk_limits"], snapshot["risk_limits_pct_sources"]
        resolved = {name: Decimal(limits[name]) for name in pcts}

        assert resolved == {name: base * Decimal(pct) / 100 for name, pct in pcts.items()}

    def test_positions_are_the_sum_of_their_fills(self, seeded_demo: SeededDemo) -> None:
        db = seeded_demo.files.db
        held: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
        for f in read_rows(db, "SELECT session_id, symbol, side, fill_qty FROM fill_events"):
            sign = 1 if f["side"] == "buy" else -1
            held[f["session_id"], f["symbol"]] += sign * Decimal(f["fill_qty"])
        for s in read_rows(db, "SELECT session_id, symbol, qty FROM settlements"):
            held[s["session_id"], s["symbol"]] -= Decimal(s["qty"])
        positions = {
            (p["session_id"], p["symbol"]): Decimal(p["qty"])
            for p in read_rows(db, "SELECT session_id, symbol, qty FROM session_positions")
        }
        assert positions == dict(held)
        for o in read_rows(
            db,
            "SELECT o.filled_qty, COALESCE(SUM(CAST(f.fill_qty AS REAL)), 0) AS filled "
            "FROM orders o LEFT JOIN fill_events f ON f.order_id = o.order_id "
            "GROUP BY o.order_id",
        ):
            assert Decimal(o["filled_qty"]) == Decimal(str(o["filled"]))

    def test_equity_is_the_allocation_plus_pnl(self, seeded_demo: SeededDemo) -> None:
        snapshots = read_rows(
            seeded_demo.files.db,
            "SELECT equity, total_pnl, capital_allocation FROM portfolio_snapshots "
            f"WHERE session_id != '{AGGREGATE_SESSION_ID}'",
        )
        assert snapshots
        for s in snapshots:
            assert Decimal(s["equity"]) == Decimal(s["capital_allocation"]) + Decimal(
                s["total_pnl"]
            )

    def test_history_runs_up_to_the_moment_it_was_seeded(self, seeded_demo: SeededDemo) -> None:
        db, now = seeded_demo.files.db, seeded_demo.now
        started = [
            datetime.fromisoformat(r[0]) for r in read_rows(db, "SELECT started_at FROM agent_runs")
        ]
        assert max(started) < now
        first = min(
            datetime.fromisoformat(r[0]) for r in read_rows(db, "SELECT started_at FROM sessions")
        )
        assert now - timedelta(days=40) < first < now - timedelta(days=14)
        for r in read_rows(db, "SELECT next_wake_at FROM sessions WHERE status = 'sleeping'"):
            assert datetime.fromisoformat(r[0]) > now


async def _foreign_database(path: Path, shape: str) -> None:
    """A database the demo didn't seed: claimed by live trading, never claimed, or
    from an older Printer whose schema the current one would migrate."""
    if shape == "older_schema":
        conn = sqlite3.connect(path)
        conn.executescript("CREATE TABLE sessions (id TEXT); PRAGMA user_version = 7;")
        conn.close()
        return
    async with await TrackingStore.create(path) as store:
        if shape == "live":
            await store.claim_trading_mode(TradingMode.LIVE)
        await store.create_session("theirs0000000001", "their-strategy", "noop", "noop")


# One `printer demo` first run, with a seed that waits up to two seconds for another
# run to reach its own: two runs that aren't serialized both get there.
# The printer command, run from a fresh process.
_CLI = "from printer.cli import app; app()"

# A session page's P&L, as its header shows it.
_HEADER_PNL = re.compile(r'class="hero-pnl-value[^"]*">([^<]+)<')

# Every .env path opened while the demo's settings load.
_SETTINGS_OPENS = """
import sys

from printer.demo.settings import DemoSettings

opened = []
sys.addaudithook(lambda event, args: event == "open" and opened.append(str(args[0])))
DemoSettings()
print(sorted({path for path in opened if path.endswith(".env")}))
"""

_FIRST_RUN = """
import asyncio, os, sys, time
from datetime import datetime
from pathlib import Path

import printer.demo.server as server
from printer.demo.story import Story

root, now = Path(sys.argv[1]), datetime.fromisoformat(sys.argv[2])


async def seed_slowly(store, story):
    await store.claim_for_demo()
    (root.parent / f"seeding-{os.getpid()}").touch()
    deadline = time.monotonic() + 2
    while len(list(root.parent.glob("seeding-*"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    return []


server.seed = seed_slowly
server.build_story = lambda now: Story(now, [], [])
print(asyncio.run(server.DemoFiles(root).prepare(now)))
"""


async def _is_demo(db: Path) -> bool:
    async with await TrackingStore.open_read_only(db) as store:
        return await store.is_demo()


def _fingerprint(directory: Path) -> dict[str, str]:
    """Every file in *directory*, by name, with a hash of its bytes."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.iterdir()
        if p.is_file()
    }


@pytest.fixture
def quick_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """``prepare`` with an empty story: the directory rules without weeks of history."""

    async def claim(store: TrackingStore, story: Story) -> list[object]:
        await store.claim_for_demo()
        return []

    monkeypatch.setattr("printer.demo.server.build_story", lambda now: Story(now, [], []))
    monkeypatch.setattr("printer.demo.server.seed", claim)


@pytest.mark.usefixtures("quick_seed")
class TestDirectory:
    async def test_seeds_a_new_directory_then_reuses_it(self, tmp_path: Path) -> None:
        files = DemoFiles(tmp_path / "demo")
        now = datetime.now(UTC)

        assert await files.prepare(now)
        assert not await files.prepare(now)
        assert await files.prepare(now, reset=True)
        assert {p.name for p in files.root.iterdir()} >= {"printer.db", "printer.log"}

    @pytest.mark.parametrize("inside", ["", "demo"])
    async def test_refuses_printers_own_directory(self, inside: str) -> None:
        with pytest.raises(DemoRefusedError, match="Printer's own state directory"):
            await DemoFiles(PRINTER_DIR / inside).prepare(datetime.now(UTC))

    @pytest.mark.parametrize("claimed", [True, False])
    async def test_refuses_a_database_it_did_not_seed(self, tmp_path: Path, claimed: bool) -> None:
        files = DemoFiles(tmp_path)
        async with await TrackingStore.create(files.db) as store:
            if claimed:
                await store.claim_trading_mode(TradingMode.PAPER)

        for reset in (False, True):
            with pytest.raises(DemoRefusedError, match="the demo didn't create"):
                await files.prepare(datetime.now(UTC), reset=reset)
        async with await TrackingStore.create(files.db) as store:
            assert not await store.is_demo()

    @pytest.mark.parametrize("reset", [False, True])
    @pytest.mark.parametrize("shape", ["live", "unclaimed", "older_schema"])
    @pytest.mark.parametrize(
        "route", ["copy", "symlink", "partial_symlink", "state_dir", "dir_symlink"]
    )
    async def test_leaves_a_database_it_did_not_seed_untouched(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        route: str,
        shape: str,
        reset: bool,
    ) -> None:
        """However the demo is pointed at someone's database, it reads it without
        migrating or writing it, and never writes beside it."""
        state = tmp_path / "state"
        monkeypatch.setattr("printer.demo.server.PRINTER_DIR", state)
        home = tmp_path / "theirs"
        home.mkdir()
        await _foreign_database(home / "printer.db", shape)
        demo = tmp_path / "demo"
        match route:
            case "copy":
                demo.mkdir()
                shutil.copy(home / "printer.db", demo / "printer.db")
                home = demo
            case "symlink":
                demo.mkdir()
                (demo / "printer.db").symlink_to(home / "printer.db")
            case "partial_symlink":
                demo.mkdir()
                (demo / "printer.db.partial").symlink_to(home / "printer.db")
            case "state_dir":
                home.rename(state)
                home = demo = state
            case "dir_symlink":
                home.rename(state)
                home = state
                demo.symlink_to(state)
            case _:
                raise ValueError(route)
        before = _fingerprint(home)

        try:
            await DemoFiles(demo).prepare(datetime.now(UTC), reset=reset)
        except DemoRefusedError:
            assert route != "partial_symlink"
        else:
            assert route == "partial_symlink"
        assert _fingerprint(home) == before

    def test_two_first_runs_at_once_seed_once(self, tmp_path: Path) -> None:
        """Two `printer demo`s started together on a fresh install: the second waits
        for the first, then finds its demo; neither fails."""
        root, now = tmp_path / "demo", datetime.now(UTC).isoformat()
        runs = [
            subprocess.Popen(
                [sys.executable, "-c", _FIRST_RUN, str(root), now],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(2)
        ]
        outcomes = []
        for run in runs:
            try:
                out, err = run.communicate(timeout=90)
            except subprocess.TimeoutExpired:
                run.kill()
                out, err = run.communicate()
            last = out.strip().splitlines()[-1] if out.strip() else ""
            outcomes.append((run.returncode, last, err[-400:]))

        assert sorted((code, out) for code, out, _ in outcomes) == [(0, "False"), (0, "True")], (
            outcomes
        )
        assert not list(root.glob("printer.db.partial*"))
        assert asyncio.run(_is_demo(root / "printer.db"))

    async def test_a_first_run_puts_nothing_foreign_in_its_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second first run refuses a directory holding a name it doesn't know, so the
        first must never create one there, however briefly."""
        files = DemoFiles(tmp_path / "demo")
        created: set[str] = set()
        real_open = os.open

        def recording_open(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
            if flags & os.O_CREAT and Path(path).parent == files.root:
                created.add(Path(path).name)
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", recording_open)
        await files.prepare(datetime.now(UTC))

        assert "printer-demo.lock" in created
        assert created - files._ours() == set()

    async def test_refuses_a_directory_holding_other_files(self, tmp_path: Path) -> None:
        (tmp_path / "notes.txt").write_text("mine")

        with pytest.raises(DemoRefusedError, match=r"holds other files \(notes\.txt\)"):
            await DemoFiles(tmp_path).prepare(datetime.now(UTC))
        assert (tmp_path / "notes.txt").read_text() == "mine"
        assert not (tmp_path / "printer.db").exists()


async def _tool_schemas() -> dict[str, dict[str, Any]]:
    """Every MCP tool the product registers, by name, with its argument schema."""
    store = await TrackingStore.create(Path(":memory:"))
    try:
        resources = UnifiedResources(
            settings=make_settings(fmp_api_key="test-fmp"),
            tracker=store,
            virtual_book=VirtualBook(store=store),
            registry=RunContextRegistry(),
            mcp_http_url="http://127.0.0.1:0/mcp",
            brokers={market: AsyncMock() for market in MarketType},
            market_data={market: AsyncMock() for market in MarketType},
        )
        mcp = create_unified_mcp(resources)
        return {tool.name: tool.parameters for tool in await mcp.list_tools()}
    finally:
        await store.close()


class TestToolCalls:
    async def test_every_tool_call_is_one_the_product_takes(self, seeded_demo: SeededDemo) -> None:
        """Each call the demo shows names a real tool with arguments it accepts, so
        the story can't drift from the product."""
        schemas = await _tool_schemas()
        db = seeded_demo.files.db
        # The order tool's own record of a refused order is no call (TestRefusal).
        calls = {
            (row["tool_name"], row["args_json"])
            for row in read_rows(db, "SELECT tool_name, args_json FROM tool_calls")
            if row["tool_name"] != RISK_REJECTION_AUDIT_TOOL
        } | {
            (row["tool_name"], row["content"])
            for row in read_rows(
                db, "SELECT tool_name, content FROM cycle_events WHERE event_type = 'tool_call'"
            )
        }
        wrong = {}
        for name, raw in sorted(calls):
            args = json.loads(raw)
            if name in NATIVE_TOOLS:
                if set(args) != {"query"}:
                    wrong[name, raw] = "native arguments"
            elif name not in schemas:
                wrong[name, raw] = "no such tool"
            elif error := jsonschema.exceptions.best_match(
                jsonschema.Draft202012Validator(schemas[name]).iter_errors(args)
            ):
                wrong[name, raw] = error.message
        assert wrong == {}

    def test_every_symbol_a_call_names_is_one_its_session_trades_or_names(
        self, seeded_demo: SeededDemo
    ) -> None:
        """A symbol a session's call asks about is one it orders (a Kalshi market or
        that market's series), or a ticker its own words, reports and reasoning, name."""
        db = seeded_demo.files.db
        known: defaultdict[str, set[str]] = defaultdict(set)
        for row in read_rows(db, "SELECT session_id, symbol FROM orders"):
            market = row["symbol"].rpartition(":")[0] or row["symbol"]
            known[row["session_id"]] |= {market, market.split("-")[0]}
        for row in read_rows(
            db,
            "SELECT session_id, structured_output AS words FROM cycles_full "
            "WHERE structured_output IS NOT NULL "
            "UNION ALL "
            "SELECT c.session_id, e.content FROM cycle_events e "
            "JOIN cycles_full c ON c.id = e.run_id "
            "WHERE e.event_type IN ('thinking', 'text')",
        ):
            known[row["session_id"]] |= set(re.findall(r"\b[A-Z]{1,5}\b", row["words"]))
        calls = read_rows(
            db,
            "SELECT coalesce(c.session_id, r.session_id) AS session_id, t.tool_name, "
            "t.args_json AS args FROM tool_calls t "
            "LEFT JOIN cycles_full c ON c.id = t.cycle_id "
            "LEFT JOIN agent_runs r ON r.id = t.run_id "
            "UNION ALL "
            "SELECT coalesce(c.session_id, r.session_id), e.tool_name, e.content "
            "FROM cycle_events e "
            "LEFT JOIN cycles_full c ON c.id = e.run_id "
            "LEFT JOIN agent_runs r ON r.id = e.run_id "
            "WHERE e.event_type = 'tool_call'",
        )
        unknown = {
            (row["tool_name"], symbol)
            for row in calls
            for key, value in json.loads(row["args"]).items()
            if key in ("symbol", "symbols", "ticker", "series_ticker")
            for symbol in value.split(",")
            if symbol not in known[row["session_id"]]
        }
        assert len(calls) > 400
        assert unknown == set()


def _refusal(story: Story) -> tuple[SessionStory, Cycle, Call, Call]:
    """The stock session, its cycle with a refused order, that call and the order
    call after it."""
    (session,) = (s for s in story.sessions if s.strategy == "example-stock-trader")
    (cycle,) = (c for c in session.cycles if any(call.refused for call in c.calls))
    k = next(i for i, call in enumerate(cycle.calls) if call.refused)
    return session, cycle, cycle.calls[k], cycle.calls[k + 1]


def _until(session: SessionStory, t: datetime) -> SessionStory:
    """*session*'s story before *t*: what had happened when a cycle started then."""
    return replace(
        session,
        cycles=[c for c in session.cycles if c.at < t],
        messages=[m for m in session.messages if m[0] < t],
        memories=[m for m in session.memories if m.at < t],
        screens=[s for s in session.screens if s.at < t],
        review=session.review if session.review and session.review.at < t else None,
        settlements=[s for s in session.settlements if s.at < t],
    )


def _audit(db: Path) -> tuple[OrderRequest, str, str, int]:
    """The order tool's record of the one order refused in *db*: its request without
    the client order id, the rejection's kind, the reason and the duration."""
    (row,) = read_rows(
        db,
        "SELECT args_json, error, duration_ms FROM tool_calls "
        f"WHERE tool_name = '{RISK_REJECTION_AUDIT_TOOL}'",
    )
    args = json.loads(row["args_json"])
    order = OrderRequest.model_validate(args["order"])
    assert order.client_order_id and order.client_order_id.startswith("ptr-")
    return (
        order.model_copy(update={"client_order_id": None}),
        args["rejection_kind"],
        row["error"],
        row["duration_ms"],
    )


def _broker_answer(request: OrderRequest) -> Order:
    """The broker's answer to an order: accepted, nothing filled yet."""
    return Order(
        id="accepted-1",
        symbol=request.symbol,
        qty=request.qty or ZERO,
        filled_qty=ZERO,
        side=request.side,
        order_type=request.order_type,
        time_in_force=request.time_in_force,
        status=OrderStatus.ACCEPTED,
        limit_price=request.limit_price,
    )


class TestRefusal:
    async def test_the_order_tool_refuses_the_first_order_as_shown_and_sends_the_second(
        self, seeded_demo: SeededDemo, tmp_path: Path
    ) -> None:
        """The stock order tool, run on the session's book as it stood when the cycle
        started and under the limits the cycle recorded, refuses the first order in
        the words the demo shows and writes the record the demo holds, then sends
        the smaller one to the broker."""
        session, cycle, refused, placed = _refusal(build_story(seeded_demo.now))
        db = seeded_demo.files.db
        (shown,) = read_rows(
            db,
            "SELECT t.cycle_id, t.error, c.config_snapshot FROM tool_calls t "
            "JOIN cycles_full c ON c.id = t.cycle_id "
            "WHERE t.tool_name = 'place_stock_order' AND t.error IS NOT NULL",
        )
        (logged,) = read_rows(
            db,
            "SELECT content FROM cycle_events "
            f"WHERE run_id = '{shown['cycle_id']}' AND event_type = 'tool_error'",
        )
        limits = RiskLimits.model_validate(json.loads(shown["config_snapshot"])["risk_limits"])
        broker = MagicMock()
        broker.error_types = ()
        broker.format_error = str
        broker.estimate_fee = lambda **_kw: ZERO
        broker.classify_market = AlpacaBroker.classify_market
        broker.submit_order = AsyncMock(side_effect=_broker_answer)

        then = tmp_path / "then.db"
        async with await TrackingStore.create(then) as store:
            await seed(store, Story(cycle.at, [_until(session, cycle.at)], []))
            base = await make_base_state_kwargs(
                store,
                limits,
                session_id=session.id,
                settings_factory=DemoSettings,
                capital_allocation=session.allocation,
            )
            state = StockServerState(
                **base, broker=broker, market_data=AsyncMock(), market=MarketType.STOCKS
            )
            with pytest.raises(ToolError) as refusal:
                await place_stock_order(**cast(dict[str, Any], refused.args), ctx=make_ctx(state))
            await place_stock_order(**cast(dict[str, Any], placed.args), ctx=make_ctx(state))

        assert str(refusal.value) == shown["error"] == logged["content"]
        assert _audit(then) == _audit(db)
        (sent,) = [call.args[0] for call in broker.submit_order.await_args_list]
        assert (sent.symbol, sent.side, sent.qty) == ("HD", OrderSide.BUY, placed.args["qty"])

    async def test_the_newest_cycle_with_an_order_shows_the_refusal_and_the_fill(
        self, seeded_demo: SeededDemo
    ) -> None:
        """The stock session's latest cycle that traded: its agent log and tool calls
        carry the refusal, and its orders hold only the one the broker took."""
        db = seeded_demo.files.db
        (stock,) = read_rows(
            db, "SELECT id FROM sessions WHERE strategy_name = 'example-stock-trader'"
        )
        (newest,) = read_rows(
            db,
            f"SELECT cycle_id FROM orders WHERE session_id = '{stock['id']}' "
            "ORDER BY created_at DESC LIMIT 1",
        )
        (refused,) = read_rows(
            db,
            "SELECT cycle_id, error FROM tool_calls "
            "WHERE tool_name = 'place_stock_order' AND error IS NOT NULL",
        )
        cid = newest["cycle_id"]
        orders = read_rows(
            db, f"SELECT symbol, side, qty, status FROM orders WHERE cycle_id = '{cid}'"
        )
        async with demo_app(seeded_demo.files) as app, dashboard_client(app, loopback=True) as c:
            page = (await c.get(f"/cycles/{cid}")).text

        message = html.escape(refused["error"])
        log_errors = re.findall(r'<div class="out-error">.*?</div>', page, re.S)
        assert refused["cycle_id"] == cid
        assert [tuple(o) for o in orders] == [("HD", "buy", "4", "filled")]
        assert "Orders (1)" in page
        assert len(log_errors) == 1 and message in log_errors[0]
        assert f'<pre class="negative">{message}</pre>' in page
        assert "filled 4 @ 402.00" in page


@pytest.mark.usefixtures("cli_stubs")
class TestCommand:
    @pytest.mark.parametrize("case", ["other_files", "foreign_reset", "state_dir"])
    def test_refuses_before_it_says_it_is_seeding(self, tmp_path: Path, case: str) -> None:
        demo, args = tmp_path / "demo", []
        match case:
            case "other_files":
                demo.mkdir()
                (demo / "notes.txt").write_text("mine")
            case "foreign_reset":
                demo.mkdir()
                asyncio.run(_foreign_database(demo / "printer.db", "live"))
                args = ["--reset"]
            case "state_dir":
                demo = PRINTER_DIR / "demo"
            case _:
                raise ValueError(case)

        result = CliRunner().invoke(app, ["demo", "--dir", str(demo), *args])

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "Seeding" not in result.output

    @pytest.mark.skipif(os.geteuid() == 0, reason="root writes any directory")
    @pytest.mark.parametrize("case", ["read_only", "read_only_reset"])
    def test_a_directory_it_cannot_write_gets_one_line(
        self, tmp_path: Path, seeded_demo: SeededDemo, case: str
    ) -> None:
        demo, args = tmp_path / "demo", []
        match case:
            case "read_only":
                demo.mkdir(mode=0o500)
            case "read_only_reset":
                shutil.copytree(seeded_demo.files.root, demo)
                demo.chmod(0o500)
                args = ["--reset"]
            case _:
                raise ValueError(case)

        try:
            run = subprocess.run(
                [sys.executable, "-c", _CLI, "demo", "--dir", str(demo), *args],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=60,
            )
        finally:
            demo.chmod(0o700)

        assert run.returncode == 1
        assert f"Error: Can't write the demo data in {demo}" in run.stdout
        assert "Traceback" not in run.stdout + run.stderr


class TestServer:
    @pytest.mark.parametrize(
        "now",
        [
            datetime(2026, 12, 16, 17, 0, tzinfo=UTC),
            datetime(2026, 12, 17, 7, 30, tzinfo=UTC),
            datetime(2026, 12, 13, 15, 0, tzinfo=UTC),
        ],
        ids=["market_open", "overnight", "weekend"],
    )
    async def test_every_chart_ends_on_the_figure_beside_it(
        self, tmp_path: Path, now: datetime
    ) -> None:
        """Whenever the demo is seeded, each session's last snapshot reads its header's
        P&L, and the last account-wide one the home page's Total P&L."""
        files = DemoFiles(tmp_path / "demo")
        await files.prepare(now)
        last = {
            row["session_id"]: Decimal(row["total_pnl"])
            for row in read_rows(
                files.db,
                "SELECT session_id, total_pnl FROM portfolio_snapshots ps WHERE rowid = "
                "(SELECT rowid FROM portfolio_snapshots WHERE session_id = ps.session_id "
                "ORDER BY timestamp DESC, rowid DESC LIMIT 1)",
            )
        }
        async with demo_app(files) as app, dashboard_client(app, loopback=True) as client:
            home = (await client.get("/")).text
            shown = {AGGREGATE_SESSION_ID: summary_tiles(home)["Total P&L"].split()[0]}
            for sid in last.keys() - {AGGREGATE_SESSION_ID}:
                page = (await client.get(f"/sessions/{sid}")).text
                shown[sid] = _HEADER_PNL.findall(page)[0]

        assert shown.keys() == last.keys()
        off = {sid: (figure, last[sid]) for sid, figure in shown.items()}
        assert {sid: abs(money(f) - p) <= Decimal("0.005") for sid, (f, p) in off.items()} == (
            dict.fromkeys(off, True)
        ), off

    async def test_home_says_demo(self, seeded_demo: SeededDemo) -> None:
        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, browser=True, loopback=True) as c,
        ):
            home = await c.get("/")

        assert home.status_code == 200
        assert "<title>DEMO · " in home.text
        assert "mode-demo" in home.text and "demo · synthetic data" in home.text
        assert "Demo: synthetic sessions" in home.text
        assert "Setup needed" not in home.text and 'id="setup"' not in home.text

    async def test_positions_are_priced_where_the_story_ends(self, seeded_demo: SeededDemo) -> None:
        files = seeded_demo.files
        held = read_rows(
            files.db,
            "SELECT session_id, symbol FROM session_positions WHERE CAST(qty AS REAL) != 0",
        )
        marks = files.read_marks()
        assert held
        async with demo_app(files) as app, dashboard_client(app, loopback=True) as client:
            for session_id, symbol in held:
                positions = await client.get(f"/partials/sessions/{session_id}/positions")
                assert f"${marks[symbol]:,.2f}" in positions.text, symbol

    async def test_every_change_is_refused_with_one_line(self, seeded_demo: SeededDemo) -> None:
        db = seeded_demo.files.db
        sid = read_rows(db, "SELECT id FROM sessions WHERE status = 'stopped'")[0][0]
        before = [tuple(r) for r in read_rows(db, "SELECT id, status FROM sessions ORDER BY id")]
        attempts = [
            ("POST", "/api/strategies/start", {"strategy_name": "example-stock-trader"}),
            ("POST", f"/api/sessions/{sid}/resume", None),
            ("POST", f"/api/sessions/{sid}/liquidate", None),
            ("POST", f"/api/sessions/{sid}/message", {"message": "Buy everything"}),
            ("DELETE", f"/api/sessions/{sid}", None),
        ]
        async with demo_app(seeded_demo.files) as app:
            async with dashboard_client(app, loopback=True) as htmx:
                for method, path, form in attempts:
                    resp = await htmx.request(method, path, data=form)
                    assert resp.status_code == 403, path
                    assert resp.text == f'<div class="toast negative">{READ_ONLY}</div>'
            async with dashboard_client(app, browser=True, loopback=True) as ctl:
                resp = await ctl.post("/api/ctl/strategies/example-stock-trader/start")
                assert (resp.status_code, resp.json()) == (403, {"detail": READ_ONLY})
                resp = await ctl.post("/api/ctl/tools/place_stock_order/call", json={})
                assert resp.status_code == 403

        assert [tuple(r) for r in read_rows(db, "SELECT id, status FROM sessions ORDER BY id")] == (
            before
        )

    async def test_a_downloaded_csv_says_it_is_the_demo_in_its_name(
        self, seeded_demo: SeededDemo
    ) -> None:
        """A file that leaves the page can't pass for a trading record; its rows keep
        the format a real export promises, header first."""
        sid = read_rows(
            seeded_demo.files.db,
            "SELECT id FROM sessions WHERE strategy_name = 'example-stock-trader'",
        )[0][0]
        day = f"{datetime.now(UTC):%Y-%m-%d}"
        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, browser=True, loopback=True) as client,
        ):
            downloads = {
                path: await client.get(path)
                for path in ("/activity/fills.csv", f"/sessions/{sid}/trades.csv")
            }
        names = [
            re.findall(r'filename="(.+)"', resp.headers["content-disposition"])
            for resp in downloads.values()
        ]
        assert names == [
            [f"printer-demo-fills-{day}.csv"],
            [f"example-stock-trader-{sid[:8]}-demo-trades-{day}.csv"],
        ]
        assert [resp.text.splitlines()[0] for resp in downloads.values()] == [
            ",".join(FILL_COLUMNS),
            ",".join(TRADE_COLUMNS),
        ]

    async def test_the_tools_tab_lists_the_catalog_and_calls_nothing(
        self, seeded_demo: SeededDemo
    ) -> None:
        """A visitor sees what the agent can call, the tools its story used among them;
        none of them can be called from the demo."""
        used = {
            row[0]
            for row in read_rows(
                seeded_demo.files.db,
                "SELECT DISTINCT tool_name FROM tool_calls WHERE role = 'agent'",
            )
        } - {RISK_REJECTION_AUDIT_TOOL}
        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, browser=True, loopback=True) as client,
        ):
            listed = {tool["name"] for tool in (await client.get("/api/tools")).json()}
            page = (await client.get("/tools")).text
            call = await client.post("/api/ctl/tools/get_portfolio/call", json={})
            served = (await client.post("/mcp/", json={})).status_code
            host = dashboard_state(app).running.mcp_host.mcp

        assert {"place_stock_order", "save_note", "submit_output"} <= listed
        assert used <= listed, used - listed
        assert f"Catalog ({len(listed)})" in page
        assert (call.status_code, served, host) == (403, 403, None)

    async def test_a_strategys_tool_list_says_the_demo_serves_no_tools(
        self, seeded_demo: SeededDemo
    ) -> None:
        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, loopback=True) as client,
        ):
            resp = await client.get("/api/ctl/tools?strategy=example-stock-trader")

        assert (resp.status_code, resp.json()) == (503, {"detail": NO_TOOL_SERVER})

    async def test_nothing_behind_it_can_trade(
        self, seeded_demo: SeededDemo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No MCP server, no broker keys or password from the environment, no session
        loop, and a database opened read-only."""
        for key in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "KALSHI_API_KEY_ID"):
            monkeypatch.setenv(key, "real-looking-key")
        monkeypatch.setenv("PRINTER_PASSWORD", "pbkdf2:secret")
        monkeypatch.setenv("TRADING_MODE", "live")

        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, loopback=True) as client,
        ):
            state = dashboard_state(app)
            assert (await client.post("/mcp/", json={})).status_code == 403
            assert (await client.get("/mcp/")).status_code == 404
            assert not state.settings.has_password and state.settings.is_paper
            assert not any(spec.creds_ok(state.settings) for spec in BROKERS.values())
            assert state.manager.list_active() == []
            assert state.running.mcp_host.mcp is None
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                await state.running.store.claim_for_demo()

    async def test_no_page_asks_claude_codes_cli_about_its_login(
        self, seeded_demo: SeededDemo, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Asking runs `claude auth status`, which writes ~/.claude and ~/.claude.json;
        the demo signs in to nothing, so it lists no Claude sign-in without asking."""
        ask = AsyncMock(return_value=True)
        monkeypatch.setattr("printer.harnesses.claude_agent_sdk.ClaudeCodeLogin._ask", ask)

        async with (
            demo_app(seeded_demo.files) as app,
            dashboard_client(app, browser=True, loopback=True) as client,
        ):
            pages = [await client.get(path) for path in ("/", "/ops", "/tools", "/runs")]
            tools = await client.get("/api/ctl/tools")

        assert [page.status_code for page in pages] == [200] * len(pages)
        assert tools.status_code == 200
        assert "Claude Code's own login" not in "".join(page.text for page in pages)
        ask.assert_not_awaited()

    def test_its_settings_open_no_env_file(self, tmp_path: Path) -> None:
        """The demo's settings take nothing from a .env, and don't open one."""
        (tmp_path / ".env").write_text("ALPACA_API_KEY=real-looking-key\n")
        run = subprocess.run(
            [sys.executable, "-c", _SETTINGS_OPENS],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        assert run.stdout.splitlines()[-1] == "[]"

    async def test_refuses_to_serve_a_database_it_did_not_seed(self, tmp_path: Path) -> None:
        files = DemoFiles(tmp_path)
        async with await TrackingStore.create(files.db) as store:
            await store.claim_trading_mode(TradingMode.PAPER)
        app = create_demo_app(files, port=18080)

        with pytest.raises(DemoRefusedError, match="the demo didn't create"):
            async with app.router.lifespan_context(app):
                pass
