"""The Landlock policy table and spawn env (support/sandbox.py), the shim's refusals, and
the confinement mode that only the container entrypoint turns on."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from printer.agents.background.ops_monitor import OPS_SESSION_ID
from printer.config import Settings
from printer.support import paths
from printer.support.landlock_exec import POLICY_ENV, REFUSED_EXIT
from printer.support.sandbox import (
    COMPLETIONS_HOME,
    SHIM,
    Spawn,
    agent_spawn,
    driver_env,
    parser_spawn,
    prepare_server,
)
from printer.support.sandbox_denials import DenialKind, DenialSource, classify
from printer.support.types import AgentRole
from tests.helpers import confined_settings, make_settings, sandbox_layout

_SESSION_ROLES = [AgentRole.AGENT, AgentRole.HOOK, AgentRole.WATCH_SCRIPT]
_ROLE_ROWS = [
    AgentRole.WATCHER,
    AgentRole.ADVISOR,
    AgentRole.OPTIMIZER,
    AgentRole.LIGHT_DREAMER,
    AgentRole.DREAMER_SCREEN,
    AgentRole.DREAMER,
    AgentRole.SCRIPT_AGENT,
]
_COMPLETION_ROLES = [AgentRole.SUMMARIZE, AgentRole.WEB_PROBE]


@pytest.fixture
def printer_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return sandbox_layout(tmp_path, monkeypatch)


@pytest.fixture
def confined() -> Settings:
    return confined_settings()


def _grants(spawn: Spawn) -> tuple[list[str], list[str], list[str]]:
    """The policy's rw, ro and list grants, with the install every policy reads left out."""
    _, env = spawn.command(["/bin/sh"])
    policy = json.loads(env[POLICY_ENV])
    install, *ro = policy["ro"]
    assert install == str(paths.PROJECT_ROOT)
    return policy["rw"], ro, policy["list"]


def _run_dir() -> Path:
    run_dir = paths.WORKSPACES_DIR / "run1"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# --- The table ---------------------------------------------------------------------


def test_the_table_covers_every_role() -> None:
    assert {*_SESSION_ROLES, *_ROLE_ROWS, AgentRole.OPS_MONITOR, *_COMPLETION_ROLES} == set(
        AgentRole
    )


@pytest.mark.parametrize("role", _SESSION_ROLES)
def test_session_row_writes_its_workspace_and_home(
    confined: Settings, printer_dir: Path, role: AgentRole
) -> None:
    spawn = agent_spawn(confined, role, session_id="S1")
    ws, home = paths.WORKSPACES_DIR / "S1", paths.AGENT_HOMES_DIR / "S1"
    assert _grants(spawn) == ([str(ws), str(home)], [], [])
    assert ws.is_dir()


@pytest.mark.parametrize("role", _ROLE_ROWS)
def test_role_row_writes_its_run_and_home_and_reads_the_session_workspace(
    confined: Settings, printer_dir: Path, role: AgentRole
) -> None:
    spawn = agent_spawn(confined, role, session_id="S1", run_workspace=_run_dir())
    ws, home = paths.WORKSPACES_DIR / "S1", paths.AGENT_HOMES_DIR / "S1"
    assert _grants(spawn) == ([str(_run_dir()), str(home)], [str(ws)], [])


def test_role_runs_need_their_workspace(confined: Settings, printer_dir: Path) -> None:
    with pytest.raises(ValueError, match="run workspace"):
        agent_spawn(confined, AgentRole.WATCHER, session_id="S1")


@pytest.mark.parametrize("sidecars", [(), ("-wal", "-shm")])
def test_ops_row_reads_logs_db_and_workspaces_and_lists_everything(
    confined: Settings, printer_dir: Path, sidecars: tuple[str, ...]
) -> None:
    """The DB's WAL and shared-memory files are listed only when they exist."""
    db_files = [paths.DB_PATH, *(printer_dir / f"printer.db{s}" for s in sidecars)]
    for db_file in db_files:
        db_file.touch()
    spawn = agent_spawn(
        confined, AgentRole.OPS_MONITOR, session_id=OPS_SESSION_ID, run_workspace=_run_dir()
    )
    assert _grants(spawn) == (
        [str(_run_dir()), str(paths.AGENT_HOMES_DIR / OPS_SESSION_ID)],
        [str(paths.LOG_DIR), *map(str, db_files), str(paths.WORKSPACES_DIR)],
        ["/"],
    )


@pytest.mark.parametrize("role", _COMPLETION_ROLES)
def test_completion_row_writes_only_the_shared_completions_home(
    confined: Settings, printer_dir: Path, role: AgentRole
) -> None:
    spawn = agent_spawn(confined, role, session_id="S1")
    assert _grants(spawn) == ([str(paths.AGENT_HOMES_DIR / COMPLETIONS_HOME)], [], [])
    assert spawn.env["HOME"] == str(paths.AGENT_HOMES_DIR / COMPLETIONS_HOME)


@pytest.mark.parametrize(
    "role", [*_SESSION_ROLES, *_ROLE_ROWS, AgentRole.OPS_MONITOR, *_COMPLETION_ROLES]
)
def test_no_row_reaches_the_openai_sign_in(
    confined: Settings, printer_dir: Path, role: AgentRole
) -> None:
    """The ChatGPT sign-in record stays the server's: no row reads or writes AUTH_DIR
    or anything holding it. The ops row's ``list /`` shows names, not contents."""
    paths.DB_PATH.touch()
    spawn = agent_spawn(confined, role, session_id="S1", run_workspace=_run_dir())
    rw, ro, _ = _grants(spawn)
    auth = paths.AUTH_DIR.resolve()
    for granted in (Path(g).resolve() for g in (*rw, *ro)):
        assert not auth.is_relative_to(granted) and not granted.is_relative_to(auth)


# --- Spawn env ---------------------------------------------------------------------


def test_confined_agent_env_moves_home_and_tmpdir_and_resets_the_driver(
    confined: Settings, printer_dir: Path
) -> None:
    argv, env = agent_spawn(confined, AgentRole.AGENT, session_id="S1").command(
        ["sh", "-c", "true"]
    )
    home = paths.AGENT_HOMES_DIR / "S1"
    assert argv == [str(SHIM), "-c", "true"]
    assert json.loads(env.pop(POLICY_ENV))["exec"] == shutil.which("sh")  # found on PATH
    node = env.pop("PLAYWRIGHT_NODEJS_PATH")
    assert node.endswith("/playwright/driver/node")
    assert env == {
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "CLAUDE_CODE_TMPDIR": str(home / "tmp"),
        "SQLITE_TMPDIR": str(home / "tmp"),
    }


def test_confined_home_is_private_with_tmp_and_a_printer_link(
    confined: Settings, printer_dir: Path
) -> None:
    agent_spawn(confined, AgentRole.AGENT, session_id="S1")
    home = paths.AGENT_HOMES_DIR / "S1"
    assert home.stat().st_mode & 0o777 == 0o700
    assert (home / "tmp").is_dir()
    assert (home / ".printer").readlink() == printer_dir


def test_an_existing_printer_entry_in_home_is_left_alone(
    confined: Settings, printer_dir: Path
) -> None:
    home = paths.AGENT_HOMES_DIR / "S1"
    home.mkdir(parents=True)
    (home / ".printer").mkdir()
    agent_spawn(confined, AgentRole.AGENT, session_id="S1")
    assert not (home / ".printer").is_symlink()


def test_confined_cli_runs_the_shim_with_the_real_cli_as_its_program(
    confined: Settings, printer_dir: Path
) -> None:
    spawn = agent_spawn(confined, AgentRole.AGENT, session_id="S1")
    cli_path, env = spawn.cli(Path("/bin/sh"))
    assert cli_path == str(SHIM)
    assert json.loads(env[POLICY_ENV])["exec"] == "/bin/sh"
    with pytest.raises(ValueError, match="CLI's path"):
        spawn.cli(None)
    with pytest.raises(FileNotFoundError):
        spawn.cli(Path("/nonexistent/claude"))


def test_dev_spawns_change_nothing(printer_dir: Path) -> None:
    dev = make_settings()
    spawn = agent_spawn(dev, AgentRole.AGENT, session_id="S1")
    assert spawn.command(["codex", "exec"]) == (["codex", "exec"], {})
    assert spawn.cli(None) == (None, {})
    assert spawn.cli(Path("/usr/bin/claude")) == ("/usr/bin/claude", {})
    assert parser_spawn(dev, printer_dir / "x").command(["/usr/bin/python3"]) == (
        ["/usr/bin/python3"],
        {},
    )
    assert driver_env(dev) == {}
    assert not paths.AGENT_HOMES_DIR.exists()


@pytest.mark.parametrize(
    "role", [*_SESSION_ROLES, *_ROLE_ROWS, AgentRole.OPS_MONITOR, *_COMPLETION_ROLES]
)
def test_dev_reads_are_what_prompts_name_never_the_checkout_root_or_state(
    printer_dir: Path, role: AgentRole
) -> None:
    """From source, a restricted agent's file tools read these beside its working
    directory: the source and the checkout directories the prompts and design doc name,
    the logs for the ops monitor, and its session's workspace for a role run."""
    spawn = agent_spawn(make_settings(), role, session_id="S1", run_workspace=_run_dir())
    checkout = [paths.PROJECT_ROOT / name for name in ("docs", "docker", "strategies")]
    logs = [paths.LOG_DIR] if role is AgentRole.OPS_MONITOR else []
    # A role run reads its session's workspace, as its row grants in the container.
    session = [paths.WORKSPACES_DIR / "S1"] if role in _ROLE_ROWS else []
    assert list(spawn.reads) == [paths.PACKAGE_DIR, *checkout, *logs, *session]
    secrets = [paths.PROJECT_ROOT / ".env", paths.DB_PATH, paths.AUTH_DIR, Path.home() / ".codex"]
    assert not [s for s in secrets for root in spawn.reads if s.is_relative_to(root)]


def test_parser_row_writes_only_its_dir_which_is_its_tmpdir(
    confined: Settings, printer_dir: Path
) -> None:
    work = printer_dir / "tmp" / "server" / "pdf1"
    spawn = parser_spawn(confined, work)
    assert _grants(spawn) == ([str(work)], [], [])
    assert dict(spawn.env) == {"TMPDIR": str(work)}


def test_driver_env_starts_the_playwright_driver_through_the_shim(
    confined: Settings, printer_dir: Path
) -> None:
    env = driver_env(confined)
    policy = json.loads(env.pop(POLICY_ENV))
    assert env == {
        "PLAYWRIGHT_NODEJS_PATH": str(SHIM),
        "TMPDIR": str(paths.BROWSER_TMP_DIR),
    }
    assert policy["exec"].endswith("/playwright/driver/node")
    assert (policy["rw"], policy["ro"], policy["list"]) == (
        [str(paths.BROWSER_TMP_DIR)],
        [str(paths.PROJECT_ROOT)],
        [],
    )


def test_the_image_points_the_servers_sqlite_at_its_private_temp_dir() -> None:
    """SQLite reads it once, at import, so it is image env and must track the constant."""
    dockerfile = (paths.PROJECT_ROOT / "Dockerfile").read_text()
    pinned = re.search(r"^ENV SQLITE_TMPDIR=(\S+)$", dockerfile, re.MULTILINE)
    server_tmp = paths.SERVER_TMP_DIR.relative_to(paths.PRINTER_DIR)
    assert pinned is not None and pinned[1] == f"/home/printer/.printer/{server_tmp}"


# --- Codex run dirs ----------------------------------------------------------------


def test_with_rw_adds_a_codex_run_dir(confined: Settings, printer_dir: Path) -> None:
    run_dir = paths.CODEX_RUNS_DIR / "printer-codex-abc"
    spawn = agent_spawn(confined, AgentRole.AGENT, session_id="S1").with_rw(run_dir)
    rw, _, _ = _grants(spawn)
    assert rw[-1] == str(run_dir)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: paths.CODEX_RUNS_DIR,
        lambda: paths.CODEX_RUNS_DIR / "..",
        lambda: paths.CODEX_RUNS_DIR / "run-a" / "evil" / "..",
        lambda: paths.CODEX_RUNS_DIR / ".." / "codex-runs" / "x",
        lambda: paths.CODEX_RUNS_DIR / "a" / "b",
        lambda: paths.WORKSPACES_DIR / "run1" / ".codex-home",
    ],
)
def test_with_rw_refuses_anything_but_a_codex_run_dir(
    confined: Settings, printer_dir: Path, bad: Callable[[], Path]
) -> None:
    spawn = agent_spawn(confined, AgentRole.AGENT, session_id="S1")
    with pytest.raises(ValueError, match="not a codex run dir"):
        spawn.with_rw(bad())


# --- The mode ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["AGENT_SANDBOX", "_AGENT_SANDBOX"])
def test_no_setting_turns_confinement_on_or_off(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "true")
    settings = make_settings()
    assert settings.agent_sandbox is False
    settings.enable_agent_sandbox()
    assert settings.agent_sandbox is True
    assert settings.model_copy().agent_sandbox is True


# --- The shim's refusals (it confines nothing before them, so they run anywhere) -----


def _run_shim(policy: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != POLICY_ENV}
    if policy is not None:
        env[POLICY_ENV] = policy
    return subprocess.run(
        [str(SHIM), "-c", "true"], env=env, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        (None, "no PRINTER_LANDLOCK policy"),
        ("not json", "malformed PRINTER_LANDLOCK"),
        ('["/bin/sh"]', "malformed PRINTER_LANDLOCK"),
        ('{"exec": "sh"}', "malformed PRINTER_LANDLOCK"),
        ('{"exec": "/bin/sh", "rw": "/x"}', "malformed PRINTER_LANDLOCK"),
        ('{"exec": "/bin/sh", "ro": ["relative"]}', "malformed PRINTER_LANDLOCK"),
    ],
)
def test_the_shim_refuses_a_missing_or_malformed_policy(policy: str | None, reason: str) -> None:
    result = _run_shim(policy)
    assert result.returncode == REFUSED_EXIT
    assert result.stderr == f"landlock: {reason}; refusing to run unconfined\n"
    assert result.stdout == ""


def test_the_detector_reads_the_shims_refusal_as_one() -> None:
    refusal = classify(DenialSource(None, "agent", None, _run_shim(None).stderr))
    assert refusal is not None
    assert refusal.kind is DenialKind.REFUSED


@pytest.mark.skipif(sys.platform == "linux", reason="Linux confines; see the integration suite")
def test_the_shim_refuses_off_linux() -> None:
    result = _run_shim('{"exec": "/bin/sh"}')
    assert result.returncode == REFUSED_EXIT
    assert result.stderr.startswith("landlock: Landlock needs Linux")


# --- Server boot -------------------------------------------------------------------


def test_a_confined_server_splits_its_temp_from_the_drivers_and_confines_the_driver(
    confined: Settings, printer_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setenv("SQLITE_TMPDIR", str(paths.SERVER_TMP_DIR))  # as the image sets it
    stale = paths.BROWSER_TMP_DIR / "stale-profile"
    stale.mkdir(parents=True)
    prepare_server(confined)
    assert tempfile.gettempdir() == str(paths.SERVER_TMP_DIR)
    assert sorted(p.name for p in paths.SERVER_TMP_DIR.parent.iterdir()) == ["browser", "server"]
    assert not stale.exists()
    assert os.environ["PLAYWRIGHT_NODEJS_PATH"] == str(SHIM)
    assert os.environ["TMPDIR"] == str(paths.BROWSER_TMP_DIR)
    # The driver setup leaves the server's own SQLite temp dir alone.
    assert os.environ["SQLITE_TMPDIR"] == str(paths.SERVER_TMP_DIR)


def test_a_dev_server_keeps_its_temp_and_driver(
    printer_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.delenv("PLAYWRIGHT_NODEJS_PATH", raising=False)
    prepare_server(make_settings())
    assert tempfile.tempdir is None
    assert "PLAYWRIGHT_NODEJS_PATH" not in os.environ
    assert not paths.SERVER_TMP_DIR.exists()
