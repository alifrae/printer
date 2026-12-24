"""Subprocess helpers shared by agent-facing process runners."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass

from printer.support.utils import cancel_and_gather

# Process-group tree-kill is POSIX-only.
POSIX = sys.platform != "win32"


async def drain_capped(
    stream: asyncio.StreamReader | None,
    cap: int,
    on_overflow: Callable[[], None] | None = None,
    *,
    into: bytearray,
) -> tuple[bytes, bool]:
    """Read up to ``cap`` bytes into ``into``; second value is True if more was available.

    Overflow is confirmed by a one-byte probe *before* ``on_overflow`` runs. The
    caller uses that hook to kill the process, and killing first races the
    writer: a descheduled child dies with its next byte unwritten, so a real
    overflow reads as a clean exact-cap exit.

    ``into`` (must start empty) is the sole accumulator, so a caller that
    cancels the drain (e.g. on timeout) still sees the partial output.
    """
    if stream is None:
        return b"", False
    while len(into) < cap:
        chunk = await stream.read(min(65536, cap - len(into)))
        if not chunk:
            return bytes(into), False
        into.extend(chunk)
    extra = await stream.read(1)
    if not extra:
        return bytes(into), False
    into.extend(extra)
    if on_overflow is not None:
        on_overflow()
        # The caller's timeout bounds this if a process outside the killed group
        # still holds the pipe.
        await _discard(stream)
    return bytes(into), True


async def _discard(stream: asyncio.StreamReader | None) -> None:
    """Read *stream* to EOF, keeping nothing: a pipe paused on a full buffer never
    reads its EOF, and the stdlib loop's ``proc.wait()``, begun before the exit is
    handled, waits for every pipe's (uvloop's returns at the exit)."""
    while stream is not None and await stream.read(65536):
        pass


def kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill *proc*'s process group (POSIX callers spawn with ``start_new_session``).

    ``start_new_session`` makes the group id equal ``proc.pid``, so the group
    is addressable even after the leader exited and was reaped — ``getpgid``
    would raise there, silently stranding backgrounded children.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if POSIX:
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()


def _has_exited(proc: asyncio.subprocess.Process) -> bool:
    """Whether *proc* has exited — ``returncode`` lags until the loop handles the exit."""
    if proc.returncode is not None:
        return True
    if not POSIX:
        return False
    try:
        return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:  # already reaped by the loop's child watcher
        return True


@dataclass(frozen=True, slots=True)
class CappedProcOutput:
    stdout: bytes
    stderr: bytes
    stdout_over: bool
    stderr_over: bool
    timed_out: bool
    # The leader exited but a pipe-holding child kept EOF from arriving —
    # distinguishes "script ran long" from "script left a background child".
    exited_before_timeout: bool


async def run_capped(
    proc: asyncio.subprocess.Process,
    *,
    timeout: float,
    stdout_cap: int,
    stderr_cap: int,
    reap_stragglers: bool = False,
) -> CappedProcOutput:
    """Drain *proc*'s pipes under byte caps and a wall-clock timeout.

    Overflowing a cap kills the process tree so the sibling pipe EOFs promptly.
    On timeout the tree is killed and partial output returned. With
    ``reap_stragglers`` the tree is also killed on success and cancellation —
    for runners whose children must not outlive the run (default off: an
    agent's own shell may background processes deliberately).
    """
    timed_out = exited_before_timeout = False
    # The drains accumulate directly into these, so the output survives
    # cancellation on timeout; a byte past the cap is the overflow probe.
    stdout_partial = bytearray()
    stderr_partial = bytearray()

    def _on_overflow() -> None:
        kill_process_tree(proc)

    async def _kill_and_reap() -> None:
        kill_process_tree(proc)
        # Beside the wait, not before it: once the exit is handled the wait returns at
        # once, and a discard would wait on any process outside the group holding a pipe.
        readers = [
            asyncio.create_task(_discard(proc.stdout)),
            asyncio.create_task(_discard(proc.stderr)),
        ]
        try:
            with contextlib.suppress(Exception):
                await proc.wait()
        finally:
            await cancel_and_gather(*readers)

    try:
        async with asyncio.timeout(timeout):
            await asyncio.gather(
                drain_capped(proc.stdout, stdout_cap, _on_overflow, into=stdout_partial),
                drain_capped(proc.stderr, stderr_cap, _on_overflow, into=stderr_partial),
            )
            await proc.wait()
    except TimeoutError:
        timed_out = True
        exited_before_timeout = _has_exited(proc)
        if not reap_stragglers:
            await _kill_and_reap()
    finally:
        if reap_stragglers:
            await _kill_and_reap()

    return CappedProcOutput(
        stdout=bytes(stdout_partial),
        stderr=bytes(stderr_partial),
        stdout_over=len(stdout_partial) > stdout_cap,
        stderr_over=len(stderr_partial) > stderr_cap,
        timed_out=timed_out,
        exited_before_timeout=exited_before_timeout,
    )
