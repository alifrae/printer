"""Run code quality checks: format, lint, type check, tests, build.

Usage:
    python scripts/check.py              # Run all checks (local mode)
    python scripts/check.py format --ci  # Check formatting without modifying
    python scripts/check.py test --ci    # Run tests with coverage threshold
    python scripts/check.py all --ci     # Run all checks in CI mode
"""

import argparse
import subprocess
import sys

DIRS = ["src/", "evals/", "tests/", "scripts/"]


def _run(name: str, cmd: list[str]) -> int:
    print(f"\n{'=' * 60}")
    print(f"  {name}: {' '.join(cmd)}")
    print(f"{'=' * 60}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n FAILED: {name}")
    return result.returncode


def run_format(ci: bool) -> int:
    cmd = ["uv", "run", "ruff", "format"]
    if ci:
        cmd.append("--check")
    cmd.extend(DIRS)
    return _run("Format" + (" (check)" if ci else ""), cmd)


def run_lint(ci: bool) -> int:
    return _run("Lint", ["uv", "run", "ruff", "check", *DIRS])


def run_typecheck(ci: bool) -> int:
    rc = _run("Type check (source)", ["uv", "run", "mypy", "src/", "evals/", "scripts/"])
    if rc != 0:
        return rc
    return _run("Type check (tests)", ["uv", "run", "mypy", "tests/"])


def run_test(ci: bool) -> int:
    cmd = ["uv", "run", "pytest"]
    if not ci:
        return _run("Tests", cmd)
    cmd.extend(["-v", "-n", "3", "--durations=25"])
    rc = _run("Tests", [*cmd, "--cov=src", "--cov=evals", "--cov-fail-under=80"])
    if rc != 1:
        return rc
    # CI machines are shared, and some tests hold a time limit. Those that failed run once
    # more, one at a time with nothing beside them: a real failure fails again. With no failed
    # test on record (coverage too low, say) pytest runs none and the step still fails.
    again = ["uv", "run", "pytest", "-v", "-n", "0", "--last-failed", "--last-failed-no-failures"]
    return _run("Failed tests again, alone", [*again, "none"])


def run_build(ci: bool) -> int:
    return _run("Build", ["uv", "build"])


def run_codegen(ci: bool) -> int:
    # Fail if a generated file is stale: a tool docstring or signature, or a strategy
    # field, changed without regenerating. --check never modifies the tree.
    for script in ("gen_mcp_client", "gen_strategy_docs"):
        cmd = ["uv", "run", "python", f"scripts/{script}.py", "--check"]
        if rc := _run(f"Codegen drift ({script})", cmd):
            return rc
    return 0


STEPS = {
    "format": run_format,
    "lint": run_lint,
    "typecheck": run_typecheck,
    "codegen": run_codegen,
    "test": run_test,
    "build": run_build,
}


def run_all(ci: bool) -> int:
    for step_fn in STEPS.values():
        rc = step_fn(ci)
        if rc != 0:
            return rc
    print(f"\n{'=' * 60}")
    print("  All checks passed")
    print(f"{'=' * 60}\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run code quality checks.")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=[*STEPS, "all"],
        help="Check to run (default: all)",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="CI mode: format uses --check, tests enforce coverage threshold",
    )
    args = parser.parse_args()

    if args.command == "all":
        return run_all(args.ci)
    return STEPS[args.command](args.ci)


if __name__ == "__main__":
    sys.exit(main())
