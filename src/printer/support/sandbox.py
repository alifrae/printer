"""Landlock policy for agent and parser spawns: each role's grants and the env it runs with.

In the container (``Settings.agent_sandbox``) every spawn runs through ``landlock_exec.py``
with a per-session HOME and a private ``$TMPDIR``; no row may write ``/tmp``. In dev
nothing changes: macOS has no Landlock.

A *row* is one policy: an arm of ``agent_spawn``'s match, or ``parser_spawn``. It names
the paths a process may write (``rw``), read (``ro``) and list. The custom harness's
file tools run in the server instead, not under a row, behind ``paths.open_beneath``;
for the ops monitor they read the same directories a process of its row reads
(``file_reads``).
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import structlog

from printer.config import Settings
from printer.support import paths
from printer.support.landlock_exec import POLICY_ENV
from printer.support.types import AgentRole

logger = structlog.get_logger()

SHIM = Path(__file__).with_name("landlock_exec.py")
COMPLETIONS_HOME = "__completions__"
# Told to confined agents with a shell. The fallback keeps their scripts working in dev
# and after a rollback, where TMPDIR is unset.
TMP_GUIDANCE = (
    "Put temporary files in `${TMPDIR:-/tmp}` (shell) or `tempfile.gettempdir()` (Python);"
    " `/tmp` itself isn't writable."
)


@dataclass(frozen=True)
class Spawn:
    """One spawn's grants and the env it adds; unconfined, ``command`` and ``cli`` hand
    back their input unchanged."""

    confined: bool
    rw: tuple[Path, ...] = ()
    ro: tuple[Path, ...] = ()
    listable: tuple[Path, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    # Unconfined, where a restricted agent's file tools read besides its working
    # directory, as no Landlock row bounds them.
    reads: tuple[Path, ...] = ()

    def with_rw(self, *run_dirs: Path) -> Spawn:
        """This spawn plus read-write on fresh codex run dirs (``CODEX_RUNS_DIR``'s
        children); any other path raises."""
        for run_dir in run_dirs:
            if ".." in run_dir.parts or run_dir.parent != paths.CODEX_RUNS_DIR:
                raise ValueError(f"{run_dir} is not a codex run dir")
        return replace(self, rw=(*self.rw, *run_dirs))

    def command(self, argv: Sequence[str]) -> tuple[list[str], dict[str, str]]:
        """The argv to run in place of ``argv``, and the env vars to add for it."""
        if not self.confined:
            return list(argv), {}
        # The shim execs an absolute path; PATH lookup happens here.
        program = shutil.which(argv[0])
        if program is None:
            raise FileNotFoundError(errno.ENOENT, "no such program", argv[0])
        policy = {
            "exec": program,
            "rw": [str(p) for p in self.rw],
            # Printer's install (source and venv): every spawn runs or imports from it.
            "ro": [str(paths.PROJECT_ROOT), *(str(p) for p in self.ro)],
            "list": [str(p) for p in self.listable],
        }
        return [str(SHIM), *argv[1:]], {**self.env, POLICY_ENV: json.dumps(policy)}

    def cli(self, real_cli: Path | None) -> tuple[str | None, dict[str, str]]:
        """The SDK's ``cli_path`` and the env vars to add. Unconfined, ``None`` keeps the
        SDK's own CLI lookup; confined, the real CLI must be known."""
        if not self.confined:
            return (None if real_cli is None else str(real_cli)), {}
        if real_cli is None:
            raise ValueError("a confined CLI spawn needs the CLI's path")
        argv, env = self.command([str(real_cli)])
        return argv[0], env


@dataclass(frozen=True)
class _Row:
    """A role's grants (see ``Spawn``), and the HOME its confined process gets."""

    home: Path
    rw: tuple[Path, ...]
    ro: tuple[Path, ...] = ()
    listable: tuple[Path, ...] = ()
    reads: tuple[Path, ...] = field(default_factory=lambda: paths.SOURCE_DIRS)


def _row(role: AgentRole, session_id: str, run_workspace: Path | None) -> _Row:
    home = paths.AGENT_HOMES_DIR / session_id
    match role:
        case AgentRole.AGENT | AgentRole.HOOK | AgentRole.WATCH_SCRIPT:
            return _Row(home, rw=(paths.ensure_session_workspace(session_id), home))
        case (
            AgentRole.WATCHER
            | AgentRole.ADVISOR
            | AgentRole.OPTIMIZER
            | AgentRole.LIGHT_DREAMER
            | AgentRole.DREAMER_SCREEN
            | AgentRole.DREAMER
            | AgentRole.SCRIPT_AGENT
        ):
            session = paths.ensure_session_workspace(session_id)
            return _Row(
                home,
                rw=(_run_workspace(role, run_workspace), home),
                ro=(session,),
                reads=(*paths.SOURCE_DIRS, session),
            )
        case AgentRole.OPS_MONITOR:
            return _Row(
                home,
                rw=(_run_workspace(role, run_workspace), home),
                ro=(paths.LOG_DIR, *_db_files(), paths.WORKSPACES_DIR),
                listable=(Path("/"),),
                reads=(*paths.SOURCE_DIRS, paths.LOG_DIR),
            )
        case AgentRole.SUMMARIZE | AgentRole.WEB_PROBE:
            completions = paths.AGENT_HOMES_DIR / COMPLETIONS_HOME
            return _Row(completions, rw=(completions,))
        case _:
            raise ValueError(f"{role} spawns no process")


def agent_spawn(
    settings: Settings, role: AgentRole, *, session_id: str, run_workspace: Path | None = None
) -> Spawn:
    """The spawn for a ``role`` process of session ``session_id``. Role and ops runs pass
    their own workspace as ``run_workspace``. Confined, creates the run's HOME."""
    row = _row(role, session_id, run_workspace)
    if not settings.agent_sandbox:
        return Spawn(confined=False, rw=row.rw, ro=row.ro, listable=row.listable, reads=row.reads)
    _make_home(row.home)
    tmp = str(row.home / "tmp")
    env = {
        "HOME": str(row.home),
        "TMPDIR": tmp,
        "CLAUDE_CODE_TMPDIR": tmp,
        "SQLITE_TMPDIR": tmp,
        # The server's own value would start agent-run Playwright through the shim,
        # with no policy left to apply.
        "PLAYWRIGHT_NODEJS_PATH": _bundled_node(),
    }
    return Spawn(confined=True, rw=row.rw, ro=row.ro, listable=row.listable, env=env)


def file_reads(
    settings: Settings, role: AgentRole, *, session_id: str, run_workspace: Path | None = None
) -> tuple[Path, ...]:
    """The directories a ``role`` process's file tools read besides its working
    directory: confined, its row's (Printer's install among them, as ``Spawn.command``
    grants every spawn); unconfined, the ones it names (``Spawn.reads``), never the
    checkout's root, which holds ``.env`` from source."""
    row = _row(role, session_id, run_workspace)
    roots = (paths.PROJECT_ROOT, *row.ro) if settings.agent_sandbox else row.reads
    return tuple(path for path in roots if path.is_dir())


def parser_spawn(settings: Settings, rw_dir: Path) -> Spawn:
    """The spawn for a parser of untrusted input, which may write only ``rw_dir``, its
    ``$TMPDIR``."""
    return Spawn(confined=settings.agent_sandbox, rw=(rw_dir,), env={"TMPDIR": str(rw_dir)})


def driver_env(settings: Settings) -> dict[str, str]:
    """Server env that starts the Playwright driver, and the Chromium it launches,
    through the shim with the parser row on ``BROWSER_TMP_DIR``. Empty in dev."""
    if not settings.agent_sandbox:
        return {}
    argv, env = parser_spawn(settings, paths.BROWSER_TMP_DIR).command([_bundled_node()])
    return {**env, "PLAYWRIGHT_NODEJS_PATH": argv[0]}


def prepare_server(settings: Settings) -> None:
    """Confined, give the server's own temp files and the Playwright driver's separate
    dirs under a freshly wiped ``~/.printer/tmp``, and start the driver through the
    shim. Run once, under the server's lock; logs the mode either way."""
    if settings.agent_sandbox:
        if paths.SERVER_TMP_DIR.parent.exists():
            shutil.rmtree(paths.SERVER_TMP_DIR.parent)
        for tmp in (paths.SERVER_TMP_DIR, paths.BROWSER_TMP_DIR):
            tmp.mkdir(mode=0o700, parents=True)
        tempfile.tempdir = str(paths.SERVER_TMP_DIR)
        os.environ.update(driver_env(settings))
    logger.info("agent_sandbox", confined=settings.agent_sandbox)


def _run_workspace(role: AgentRole, run_workspace: Path | None) -> Path:
    if run_workspace is None:
        raise ValueError(f"a {role} spawn needs its run workspace")
    return run_workspace


def _db_files() -> tuple[Path, ...]:
    """The DB, plus its WAL and shm files when they exist (the shim refuses missing ones)."""
    sidecars = (paths.DB_PATH.with_name(paths.DB_PATH.name + s) for s in ("-wal", "-shm"))
    return (paths.DB_PATH, *(p for p in sidecars if p.exists()))


def _make_home(home: Path) -> None:
    """Create ``home`` (0700) with ``tmp/`` and a ``.printer`` link to the real one,
    whose reach the domain still decides."""
    paths.AGENT_HOMES_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    home.mkdir(mode=0o700, exist_ok=True)
    (home / "tmp").mkdir(mode=0o700, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        (home / ".printer").symlink_to(paths.PRINTER_DIR)


def _bundled_node() -> str:
    import playwright

    return str(Path(playwright.__file__).parent / "driver" / "node")
