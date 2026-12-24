"""Tests for the capped subprocess drain."""

import asyncio
import contextlib
import os
import signal
import sys
from collections.abc import Callable
from typing import cast

import pytest

from printer.support.proc import _has_exited, drain_capped, run_capped

_CAP = 1024


class _RacyWriter:
    """A stream whose writer has ``total`` bytes to deliver but hands over the
    next one only while still alive — the scheduling window a SIGKILL can win
    against a descheduled child."""

    def __init__(self, total: int) -> None:
        self.remaining = total
        self.killed = False

    def kill(self) -> None:
        self.killed = True

    async def read(self, n: int) -> bytes:
        if self.killed or self.remaining == 0:
            return b""
        n = min(n, self.remaining)
        self.remaining -= n
        return b"x" * n


@pytest.mark.parametrize(("total", "over"), [(_CAP + 1, True), (_CAP, False)])
async def test_drain_capped_kills_only_on_confirmed_overflow(total: int, over: bool) -> None:
    """Killing before the probe let a real overflow read as an exact-cap exit
    whenever the child had not yet written its next byte, and killed exact-cap
    output that never overflowed."""
    writer = _RacyWriter(total=total)

    out, was_over = await drain_capped(
        cast(asyncio.StreamReader, writer), _CAP, writer.kill, into=bytearray()
    )

    assert was_over is over
    assert len(out) == total
    assert writer.killed is over


async def _spawn(*argv: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )


async def test_overflow_drains_pipe_to_eof() -> None:
    """A killed overflow left the pipe paused on a full buffer, so the stdlib
    loop's proc.wait() — which waits on every pipe — could block to the timeout."""
    proc = await _spawn(sys.executable, "-c", "import sys; sys.stdout.write('y' * 500_000)")

    out = await run_capped(proc, timeout=30, stdout_cap=_CAP, stderr_cap=_CAP)

    assert out.stdout_over and not out.timed_out
    assert len(out.stdout) == _CAP + 1  # probe first, then kill; the discard doesn't keep
    assert proc.stdout is not None and proc.stdout.at_eof()


async def test_overflow_survives_escaped_pipe_holder() -> None:
    """A child in its own session outlives the group kill and holds the pipe, so
    the drain runs into the timeout — the overflow must still be reported."""
    script = (
        "import subprocess, sys\n"
        "holder = subprocess.Popen(['sleep', '5'], start_new_session=True)\n"
        "print(holder.pid, file=sys.stderr, flush=True)\n"
        "sys.stdout.write('y' * 500_000)\n"
    )
    proc = await _spawn(sys.executable, "-c", script)

    out = await run_capped(proc, timeout=2, stdout_cap=_CAP, stderr_cap=_CAP)

    assert out.timed_out and out.stdout_over
    assert out.exited_before_timeout
    # The holder outlives the run by design; end it so the pipes close with the test.
    os.kill(int(out.stderr), signal.SIGKILL)
    assert proc.stdout is not None and proc.stderr is not None
    await proc.stdout.read()
    await proc.stderr.read()


@pytest.mark.parametrize("pipe", ["stdout", "stderr"])
async def test_a_cancel_while_a_pipe_is_paused_still_reaps(
    monkeypatch: pytest.MonkeyPatch, pipe: str
) -> None:
    """Cancelled while output is buffered past the reader's pause point and the
    child still runs: the stdlib loop's proc.wait() waits for an EOF that a paused
    pipe never reads."""
    started = 0
    both_waiting = asyncio.Event()

    async def counted(
        stream: asyncio.StreamReader | None,
        cap: int,
        on_overflow: Callable[[], None] | None = None,
        *,
        into: bytearray,
    ) -> tuple[bytes, bool]:
        nonlocal started
        started += 1
        if started == 2:
            both_waiting.set()
        return await drain_capped(stream, cap, on_overflow, into=into)

    monkeypatch.setattr("printer.support.proc.drain_capped", counted)
    proc = await _spawn("sleep", "30")
    run = asyncio.create_task(
        run_capped(proc, timeout=30, stdout_cap=_CAP, stderr_cap=_CAP, reap_stragglers=True)
    )
    await both_waiting.wait()  # the child writes nothing: both drains wait for data
    stream = proc.stdout if pipe == "stdout" else proc.stderr
    assert stream is not None
    # A burst past twice the reader's limit pauses the pipe; the cancel lands before
    # a drain reads any of it.
    stream.feed_data(b"y" * (2 * 2**16 + 1))
    run.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run, 5)
    assert proc.returncode == -signal.SIGKILL


async def test_has_exited_before_the_loop_notices() -> None:
    """returncode stays None until the loop handles the exit; the kernel knows first."""
    gate_r, gate_w = os.pipe()
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", "read _; exit 3", stdin=gate_r, start_new_session=True
    )
    os.close(gate_r)
    os.close(gate_w)  # the child exits only now, and the loop can't run until the next await
    with contextlib.suppress(ChildProcessError):  # the loop's watcher may reap first
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)

    assert proc.returncode is None
    assert _has_exited(proc)
    assert await proc.wait() == 3
