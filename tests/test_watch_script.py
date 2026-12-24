"""The watch script: a workspace Python file a watcher runs on a timer during the
agent's sleep, whose ``WAKE:`` line wakes the agent. Driven through
``sleep_with_watcher`` with real subprocesses, as the cycle hook's tests run theirs."""

import asyncio
import contextlib
import itertools
import json
import subprocess
import textwrap
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest

from printer.agents.sleep.numeric_triggers import OptimizedWatcher
from printer.agents.sleep.trigger_eval import StockSessionState
from printer.agents.sleep.watcher import WatcherConfig, sleep_with_watcher
from printer.agents.sleep.watcher_spec import (
    ScriptSkip,
    WatcherSleepSummary,
    WatcherSpec,
    WatcherTriggerContext,
)
from printer.config import RiskLimits, Settings
from printer.harnesses.noop import NoOpHarness
from printer.mcp.run_context import RunContextRegistry, build_watcher_context
from printer.support.paths import ensure_session_workspace, seed_mcp_tools
from printer.support.types import AgentRole
from printer.tracking.models import AgentRunRow, WatcherStatus
from printer.tracking.store import TrackingStore
from tests.helpers import (
    harness_mock,
    loopback_socket,
    make_services,
    make_settings,
    make_strategy,
    production_mcp,
    running_mcp_server,
    sandbox_layout,
    session_watchers,
)

SESSION = "s1"
_MCP_URL = "http://127.0.0.1:9/mcp"
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def printer_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace tree of this test's own, so parallel tests never share watch.py."""
    return sandbox_layout(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def tier_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """No broker: the fast path's clients are a stub."""
    clients = AsyncMock()
    clients.stock_tradeable_state.return_value = StockSessionState(True, False, None)

    @contextlib.asynccontextmanager
    async def _clients(_settings: object, _feeds: object) -> AsyncIterator[AsyncMock]:
        yield clients

    monkeypatch.setattr("printer.agents.sleep.watcher.tier_one_clients", _clients)


@pytest.fixture(autouse=True)
def optimizer(monkeypatch: pytest.MonkeyPatch) -> list[WatcherSpec]:
    """The optimizer extracts nothing; returns the specs it was asked to read."""
    asked: list[WatcherSpec] = []

    async def _optimize(**kwargs: Any) -> tuple[OptimizedWatcher, str | None]:
        asked.append(kwargs["watcher"])
        return OptimizedWatcher(), None

    monkeypatch.setattr("printer.agents.sleep.watcher.optimize_watcher", _optimize)
    return asked


@pytest.fixture
def registry() -> MagicMock:
    reg = MagicMock()
    reg.register.return_value = "watch-token"
    return reg


async def _cycle(store: TrackingStore) -> str:
    await store.create_session(SESSION, "test", "claude_agent_sdk", "opus")
    return await store.create_cycle(
        harness="claude_agent_sdk", model="opus", agent_role=AgentRole.AGENT, session_id=SESSION
    )


def _spec(prompt: str = "", script: str = "watch.py", seconds: int = 0) -> WatcherSpec:
    """A watch on *script*; *seconds* below the floor, so tests needn't wait it out."""
    spec = WatcherSpec(prompt=prompt, symbols=[], baseline="", script=script)
    return spec.model_copy(update={"script_seconds": seconds})


def _write(body: str) -> None:
    (ensure_session_workspace(SESSION) / "watch.py").write_text(textwrap.dedent(body))


async def _sleep(
    store: TrackingStore,
    cycle_id: str,
    spec: WatcherSpec,
    seconds: float,
    registry: RunContextRegistry | MagicMock,
    *,
    settings: Settings | None = None,
    wake: asyncio.Event | None = None,
    stop: asyncio.Event | None = None,
    mcp_url: str = _MCP_URL,
) -> WatcherTriggerContext | WatcherSleepSummary | None:
    """sleep_with_watcher on *spec*, built as the sleep phase builds it."""
    strategy = make_strategy()
    harness = harness_mock()
    config = WatcherConfig(
        spec=spec,
        run_context=build_watcher_context(
            cycle_id=cycle_id,
            session_id=SESSION,
            strategy=strategy,
            risk_overrides=RiskLimits(),
            harness_inst=harness,
        ),
        harness=harness,
        advisor_harness=NoOpHarness(),
        optimizer_harness=NoOpHarness(),
        strategy=strategy,
    )
    return await sleep_with_watcher(
        config,
        seconds,
        make_services(
            store,
            settings or make_settings(unrestricted=True),
            run_context_registry=registry,  # type: ignore[arg-type]
            mcp_http_url=mcp_url,
        ),
        log=MagicMock(),
        stop_requested=stop or asyncio.Event(),
        wake=wake,
    )


async def _runs(store: TrackingStore, cycle_id: str) -> list[AgentRunRow]:
    runs = await store.list_agent_runs_started(AgentRole.WATCH_SCRIPT, _EPOCH, datetime.now(UTC))
    return [r for r in runs if r["cycle_id"] == cycle_id]


async def _until(done: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.02)


def _alive(pid: int) -> bool:
    """Whether *pid* runs: not gone and not a zombie."""
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


# A script that counts its runs in a file and prints WAKE on run *n*.
_WAKE_ON_RUN = """
    import pathlib, sys
    counter = pathlib.Path("runs.txt")
    run = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(run))
    print(f"SPY 5m close {{598 + run}}")
    if run == {n}:
        print("WAKE: SPY closed above 600")
        print("mcp_tools: 1 of 3 tool calls failed (first: x)", file=sys.stderr)
"""


async def test_wake_line_fires_with_reason_and_output(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    cycle_id = await _cycle(tracking_store)
    _write(_WAKE_ON_RUN.format(n=3))

    fire = await _sleep(tracking_store, cycle_id, _spec(), 30, registry)

    assert isinstance(fire, WatcherTriggerContext)
    assert fire.trigger_reason == "`watch.py` printed: WAKE: SPY closed above 600"
    assert fire.market_summary == (
        "SPY 5m close 601\nWAKE: SPY closed above 600\n"
        "mcp_tools: 1 of 3 tool calls failed (first: x)"
    )
    [watcher] = await session_watchers(tracking_store, SESSION)
    assert watcher["status"] == WatcherStatus.TRIGGERED
    assert watcher["trigger_details"] == fire.trigger_reason
    runs = await _runs(tracking_store, cycle_id)
    assert [json.loads(r["result_json"] or "")["wake"] for r in runs] == [False, False, True]


async def test_first_run_wake_fires_and_says_so(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    cycle_id = await _cycle(tracking_store)
    _write(_WAKE_ON_RUN.format(n=1))

    fire = await _sleep(tracking_store, cycle_id, _spec(), 30, registry)

    assert isinstance(fire, WatcherTriggerContext)
    assert fire.trigger_reason == (
        "`watch.py` printed on its first run, as you fell asleep: WAKE: SPY closed above 600"
    )


async def test_resumed_sleep_first_run_reads_plain_and_counts_span(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    """A restart re-arms the same cycle's sleep: counts span both arms, and the
    resumed arm's first run isn't the sleep's."""
    cycle_id = await _cycle(tracking_store)
    _write('print("quiet")')

    async def completed() -> int:
        return sum(r["status"] == "completed" for r in await _runs(tracking_store, cycle_id))

    await _sleep(tracking_store, cycle_id, _spec(), 2, registry)
    first_arm = await completed()

    summary = await _sleep(tracking_store, cycle_id, _spec(), 2, registry)

    assert isinstance(summary, WatcherSleepSummary) and summary.script is not None
    assert summary.script.completed == await completed() > first_arm > 0
    assert summary.script.failed == 0
    _write(_WAKE_ON_RUN.format(n=1))
    fire = await _sleep(tracking_store, cycle_id, _spec(), 30, registry)
    assert isinstance(fire, WatcherTriggerContext)
    assert fire.trigger_reason == "`watch.py` printed: WAKE: SPY closed above 600"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        pytest.param(
            'print("WAKE: now")\nraise KeyError("bars")',
            "exited 1\nKeyError: 'bars'",
            id="nonzero",
        ),
        pytest.param(
            # Far past the cap, so the script is still writing when it is killed.
            'print("WAKE: now")\nprint("x" * 500_000)',
            "exited -9\n[stdout exceeded 65536 bytes — process killed]",
            id="over-the-output-cap",
        ),
    ],
)
async def test_a_failed_run_never_wakes_and_says_why(
    tracking_store: TrackingStore, registry: MagicMock, body: str, error: str
) -> None:
    cycle_id = await _cycle(tracking_store)
    _write(body)

    summary = await _sleep(tracking_store, cycle_id, _spec(), 2.5, registry)

    assert isinstance(summary, WatcherSleepSummary) and summary.script is not None
    assert summary.script.completed == 0
    assert summary.script.failed >= 1
    assert summary.script.last_error == error
    statuses = [r["status"] for r in await _runs(tracking_store, cycle_id)]
    assert set(statuses) <= {"failed", "cancelled"}


async def test_a_wake_as_the_run_row_commits_records_it_cancelled(
    tracking_store: TrackingStore, registry: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wake's cancel lands on the commit of a run's new row, which the commit
    still writes: the row is closed as cancelled, not left running."""
    cycle_id = await _cycle(tracking_store)
    _write('print("never runs")')
    wake = asyncio.Event()
    execute = tracking_store._conn.execute
    inserted = False

    async def wake_on_the_row_commit(sql: str, parameters: Any = None) -> Any:
        nonlocal inserted
        cursor = await execute(sql, parameters)
        if sql.startswith("INSERT INTO agent_runs") and parameters[1] == AgentRole.WATCH_SCRIPT:
            inserted = True
        elif sql == "COMMIT" and inserted:
            inserted = False
            # Committed, with the await on the commit still out when the cancel comes.
            wake.set()
            await asyncio.Event().wait()
        return cursor

    monkeypatch.setattr(tracking_store._conn, "execute", wake_on_the_row_commit)
    fire = await _sleep(tracking_store, cycle_id, _spec(), 30, registry, wake=wake)

    assert isinstance(fire, WatcherTriggerContext)
    assert fire.trigger_reason == "Manual wake requested"
    [run] = await _runs(tracking_store, cycle_id)
    assert run["status"] == "cancelled" and run["ended_at"] is not None


# Writes its own pid and its child's, then outwaits any test.
_LINGERS = """
    import os, subprocess, time
    child = subprocess.Popen(["sleep", "300"])
    open("pids.tmp", "w").write(f"{os.getpid()} {child.pid}")
    os.replace("pids.tmp", "pids")
    time.sleep(300)
"""


@pytest.mark.parametrize("ending", ["wake", "shutdown"])
async def test_wake_mid_run_kills_the_group_and_records_cancelled(
    tracking_store: TrackingStore, registry: MagicMock, ending: Literal["wake", "shutdown"]
) -> None:
    """A wake, or a shutdown's cancel (a force-stop sets no stop), ends the run in
    flight: the script and the child it started are killed, and the run is
    cancelled."""
    cycle_id = await _cycle(tracking_store)
    _write(_LINGERS)
    pids = ensure_session_workspace(SESSION) / "pids"
    wake = asyncio.Event()
    sleeping = asyncio.create_task(
        _sleep(tracking_store, cycle_id, _spec(), 120, registry, wake=wake)
    )
    await _until(pids.exists)
    script_pid, child_pid = map(int, pids.read_text().split())
    assert _alive(script_pid) and _alive(child_pid)

    match ending:
        case "wake":
            wake.set()
            result = await asyncio.wait_for(sleeping, 10)
            assert isinstance(result, WatcherTriggerContext)
            assert result.trigger_reason == "Manual wake requested"
        case "shutdown":
            sleeping.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sleeping
        case _:
            raise ValueError(ending)

    await _until(lambda: not _alive(script_pid) and not _alive(child_pid))
    [run] = await _runs(tracking_store, cycle_id)
    assert run["status"] == "cancelled"


async def test_window_end_stops_the_loop(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    """The window ends mid-run: that run is cancelled, none starts after it, and
    the summary counts no run."""
    cycle_id = await _cycle(tracking_store)
    _write('import time\nopen("starts", "a").write("x")\ntime.sleep(5)')

    summary = await _sleep(tracking_store, cycle_id, _spec(), 1.5, registry)
    await asyncio.sleep(0.5)

    assert [r["status"] for r in await _runs(tracking_store, cycle_id)] == ["cancelled"]
    starts = ensure_session_workspace(SESSION) / "starts"
    assert (starts.read_text() if starts.exists() else "") in ("", "x")
    assert isinstance(summary, WatcherSleepSummary) and summary.script is not None
    assert (summary.script.completed, summary.script.failed) == (0, 0)


async def test_runs_start_an_interval_after_the_last_ends(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    """Each run starts script_seconds after the last one ended, failed or not:
    no overlap and no backoff."""
    cycle_id = await _cycle(tracking_store)
    _write(_WAKE_ON_RUN.format(n=0) + "    import time; time.sleep(0.4)\n    sys.exit(run % 2)\n")

    await _sleep(tracking_store, cycle_id, _spec(seconds=1), 6, registry)

    runs = [r for r in await _runs(tracking_store, cycle_id) if r["status"] != "cancelled"]
    assert [r["status"] for r in runs[:3]] == ["failed", "completed", "failed"]
    for done, after in itertools.pairwise(runs):
        assert done["ended_at"] is not None and after["started_at"] is not None
        gap = datetime.fromisoformat(after["started_at"]) - datetime.fromisoformat(done["ended_at"])
        assert timedelta(seconds=1) <= gap < timedelta(seconds=2)


async def test_script_only_runs_no_optimizer_and_no_check(
    tracking_store: TrackingStore,
    registry: MagicMock,
    optimizer: list[WatcherSpec],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = AsyncMock()
    monkeypatch.setattr("printer.agents.sleep.watcher.run_role_agent", checks)
    monkeypatch.setattr("printer.agents.sleep.watcher._MIN_REMAINING_FOR_CHECK", 0.0)
    cycle_id = await _cycle(tracking_store)
    _write('print("quiet")')
    spec = _spec().model_copy(update={"poll_seconds": 0})

    summary = await _sleep(tracking_store, cycle_id, spec, 1, registry)

    assert optimizer == []
    checks.assert_not_called()
    window = await tracking_store.get_watch_window(SESSION, cycle_id)
    assert window.first_armed_at is not None and window.checks == []
    assert isinstance(summary, WatcherSleepSummary) and not summary.prompt_watched
    # A prompt beside the script is still read by the optimizer.
    await _sleep(tracking_store, cycle_id, _spec(prompt="Wake on Fed news"), 0.2, registry)
    assert [s.prompt for s in optimizer] == ["Wake on Fed news"]


async def test_a_run_past_its_call_limit_is_refused_over_mcp() -> None:
    """Through the production server: the run's calls land under its own run id,
    off the cycle, and the 21st is refused."""
    async with production_mcp() as (mcp, registry, store):
        cycle_id = await _cycle(store)
        seed_mcp_tools(ensure_session_workspace(SESSION))
        _write(
            """
            import asyncio
            from mcp_tools import connect

            async def main():
                refused = 0
                async with connect() as client:
                    for _ in range(25):
                        try:
                            await client.call_tool("get_notes", {})
                        except Exception:
                            refused += 1
                print(f"refused {refused}")
                print("WAKE: done")

            asyncio.run(main())
            """
        )
        sock, port = loopback_socket()
        async with running_mcp_server(mcp, sock):
            fire = await _sleep(
                store,
                cycle_id,
                _spec(seconds=60),
                60,  # a run's own limit: 21 calls take over 30 s on a loaded machine
                registry,
                mcp_url=f"http://127.0.0.1:{port}/mcp",
            )

        assert isinstance(fire, WatcherTriggerContext)
        assert fire.market_summary.startswith("refused 5\nWAKE: done\nmcp_tools: 5 of 25 ")
        [run] = await _runs(store, cycle_id)
        assert (run["budget_calls"], run["budget_refusals"]) == (20, 5)
        cursor = await store._conn.execute(
            "SELECT run_id, cycle_id, role, from_script FROM tool_calls"
        )
        calls = {tuple(row) for row in await cursor.fetchall()}
        assert calls == {(run["id"], None, "watch_script", 1)}


@pytest.mark.parametrize(
    ("script", "unrestricted", "skipped"),
    [
        ("watch.py", False, "no_scripts"),
        ("../watch.py", True, "outside_workspace"),
        ("/etc/watch.py", True, "outside_workspace"),
    ],
)
async def test_restricted_deployment_and_outside_path_do_not_run(
    tracking_store: TrackingStore,
    registry: MagicMock,
    script: str,
    unrestricted: bool,
    skipped: ScriptSkip,
) -> None:
    cycle_id = await _cycle(tracking_store)
    _write('print("WAKE: should never run")')

    summary = await _sleep(
        tracking_store,
        cycle_id,
        _spec(script=script),
        0.3,
        registry,
        settings=make_settings(unrestricted=unrestricted),
    )

    assert isinstance(summary, WatcherSleepSummary) and summary.script is not None
    assert summary.script.skipped == skipped
    assert await _runs(tracking_store, cycle_id) == []
    registry.register.assert_not_called()


async def test_summary_keeps_the_last_output_in_whole_lines(
    tracking_store: TrackingStore, registry: MagicMock
) -> None:
    """A script that exits 0 while wrong still shows the agent what it printed:
    the closing whole lines, up to 2,000 chars."""
    cycle_id = await _cycle(tracking_store)
    _write('for i in range(300):\n    print(f"bar {i:03d} close 599.{i % 100:02d}")')

    summary = await _sleep(tracking_store, cycle_id, _spec(seconds=60), 2, registry)

    assert isinstance(summary, WatcherSleepSummary) and summary.script is not None
    kept = summary.script.last_output
    assert kept is not None and len(kept) <= 2000
    lines = kept.splitlines()
    assert lines[-1] == "bar 299 close 599.99"
    assert len(lines) == 2001 // len("bar 000 close 599.00\n")
    assert lines[0] == f"bar {300 - len(lines):03d} close 599.{(300 - len(lines)) % 100:02d}"
