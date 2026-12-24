"""Every place Printer starts a process is listed here as confined or trusted, so a new
spawn site can't bypass the Landlock sandbox unnoticed: it fails this test until it's
routed through support/sandbox.py (or argued trusted)."""

import ast
from collections.abc import Iterator
from pathlib import Path

import printer

_SRC = Path(printer.__file__).parent

# Calls that start a process, by canonical name (imports and aliases resolved): the
# stdlib's spawns and the Agent SDK's CLI (spawned per client or query).
_SPAWNS = frozenset(
    {
        *(f"subprocess.{name}" for name in ("run", "Popen", "call", "check_call", "check_output")),
        *("subprocess.getoutput", "subprocess.getstatusoutput"),
        *(f"os.{name}" for name in ("system", "popen", "posix_spawn", "posix_spawnp", "fork")),
        *("os.forkpty", "pty.spawn", "pty.fork", "multiprocessing.Process"),
        *("asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell"),
        *("anyio.open_process", "anyio.run_process"),
        *("claude_agent_sdk.ClaudeSDKClient", "claude_agent_sdk.query"),
    }
)
_SPAWN_PREFIXES = ("os.exec", "os.spawn")
# Methods on objects no import names: asyncio's and anyio's subprocesses (module or
# loop) and Playwright's browser launch.
_SPAWN_METHODS = frozenset(
    {
        "create_subprocess_exec",
        "create_subprocess_shell",
        "subprocess_exec",
        "subprocess_shell",
        "open_process",
        "run_process",
        "launch",
    }
)

_SITES = {
    # Confined: each runs through agent_spawn, parser_spawn or driver_env.
    "core/cycle_hook.py:run_workspace_script": "confined",
    "harnesses/claude_agent_sdk.py:ClaudeAgentSdkHarness._run_agent": "confined",
    "harnesses/claude_agent_sdk.py:ClaudeAgentSdkHarness.complete": "confined",
    "harnesses/codex.py:CodexHarness.complete": "confined",
    "harnesses/codex.py:CodexHarness._run_json_streaming": "confined",
    "mcp/tools/meta/agent_builtins.py:bash": "confined",
    "mcp/tools/research/playwright_fetch.py:_launch_browser": "confined",
    "support/documents.py:DocumentConverter._spawn": "confined",
    "support/landlock_exec.py:main": "the shim's own exec",
    # Trusted: operator commands and fixed probes, with no agent input.
    "cli_ctl.py:_launch_inspector": "trusted",
    "cli_setup.py:_setup_codex_auth": "trusted",
    "cli_setup.py:_setup_playwright": "trusted",
    "harnesses/claude_agent_sdk.py:_cli_version_of": "trusted",
    "harnesses/claude_agent_sdk.py:ClaudeCodeLogin._ask": "trusted",
}


def _sites_in(
    node: ast.AST, rel: str, names: dict[str, str], scope: tuple[str, ...] = ()
) -> Iterator[str]:
    """The ``file:Qual.name`` of each spawn call under ``node``, nested functions named
    through their parents; ``names`` maps each imported name to what it imports."""
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            inner = (*scope, child.name)
        elif isinstance(child, ast.Call) and _is_spawn_call(child, names):
            yield f"{rel}:{'.'.join(scope)}"
        yield from _sites_in(child, rel, names, inner)


def _imported_names(tree: ast.AST) -> dict[str, str]:
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update({alias.asname: alias.name for alias in node.names if alias.asname})
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _dotted(func: ast.expr, names: dict[str, str]) -> str | None:
    """*func*'s canonical dotted name, imports and aliases resolved; None when it isn't
    a name or an attribute of one."""
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    return ".".join([names.get(func.id, func.id), *reversed(parts)])


def _is_spawn(func: ast.expr, names: dict[str, str]) -> bool:
    if isinstance(func, ast.Attribute) and func.attr in _SPAWN_METHODS:
        return True
    dotted = _dotted(func, names)
    return dotted is not None and (dotted in _SPAWNS or dotted.startswith(_SPAWN_PREFIXES))


def _is_spawn_call(call: ast.Call, names: dict[str, str]) -> bool:
    """A spawn called, or bound by ``functools.partial`` to be called later."""
    if _is_spawn(call.func, names):
        return True
    return (
        _dotted(call.func, names) == "functools.partial"
        and bool(call.args)
        and _is_spawn(call.args[0], names)
    )


def _sites(source: str, rel: str) -> set[str]:
    tree = ast.parse(source)
    return set(_sites_in(tree, rel, _imported_names(tree)))


def test_every_spawn_site_is_listed() -> None:
    sites = set[str]()
    for path in _SRC.rglob("*.py"):
        sites |= _sites(path.read_text(), path.relative_to(_SRC).as_posix())
    assert sites == set(_SITES)


# Spawn forms an import or alias would hide from a name match: each must be found.
_PLANTED = """
import anyio, asyncio, functools, multiprocessing, os, pty
import subprocess as sp
import claude_agent_sdk
from anyio import run_process as run_x
from asyncio import create_subprocess_exec as start
from subprocess import Popen, run
from claude_agent_sdk import ClaudeSDKClient as Client
from functools import partial

async def f1(): await start("x")
def f2(): sp.run(["x"])
def f3(): run(["x"])
def f4(): Popen(["x"])
def f5(): os.posix_spawn("x", ["x"], {})
def f6(): os.system("x")
def f7(): os.popen("x")
def f8(): os.execl("x", "x")
def f9(): pty.spawn("x")
def f10(): multiprocessing.Process(target=print)
async def f11(loop): await loop.subprocess_exec(object, "x")
def f12(): Client()
def f13(): claude_agent_sdk.query(prompt="x")
async def f14(): await anyio.open_process(["x"])
async def f15(): await run_x(["x"])
def f16(pw): return partial(pw.chromium.launch, headless=True)
def f17(): return functools.partial(sp.run, ["x"])
"""


def test_aliased_and_less_common_spawns_are_found() -> None:
    assert _sites(_PLANTED, "p.py") == {f"p.py:f{i}" for i in range(1, 18)}
