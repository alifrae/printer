# Printer

LLM-powered automated trading system. How it works: @docs/architecture.md. Setup: README.md. Running and deploying an instance: docs/operations.md.

## Setting up an instance for someone

- Follow the README Quickstart's order (Requirements has the `uv` install): the demo, configure, `printer start`, then `noop` and a dry run.
- `printer demo` and `printer start` run until interrupted: background them with output to a file, read the URL there, stop by pid.
- Broker keys, model sign-ins and the Docker dashboard password are the person's: ask them to run `uv run printer setup` in their own terminal, and wait. If they have none yet, the README's Requirements says where to get each: a free Alpaca paper account covers the broker side. Never ask for a key or put one in a command or your output. `printer start` confirms the keys: `Alpaca connected (PAPER)`. For ChatGPT in a container: [this command](docs/operations.md#signing-in-with-chatgpt-on-a-server).
- Start only `noop` and `test: true` strategies unless asked to trade (`uv run printer ctl tools --strategy <name>` shows whether one has order tools). Stop a dry run after a cycle: it uses the model while it sleeps. From source with no Claude key or token, a `claude_agent_sdk` strategy (`dry-run-claude` too) runs on the person's own Claude Code login: ask before starting one.
- After the log's first `reconciliation_pass` line (about a minute after `printer start`), check it for `position_drift` (positions the account already held). Tell the person and ask whether to go on before starting anything.

## Commands

```bash
uv sync --all-extras                            # Install all deps (Python 3.14+)
uv run ruff format src/ evals/ tests/ scripts/  # Format
uv run ruff check src/ evals/ tests/ scripts/   # Lint
uv run mypy src/ evals/ scripts/                # Type check (strict mode)
uv run mypy tests/                              # Type check the tests
uv run pytest                                   # Run tests
uv run s check                                  # All checks (format, lint, typecheck, test, build, codegen drift)
uv run printer --help                           # CLI usage
```

## Git

Stage files by name (not `git add -A`) so unrelated working-tree changes aren't swept in.

Code, tests and commit messages are public: keep operator facts, real hosts and accounts, and trading results out of them.

## Architecture Principles

- **One unified agent per cycle**: No separate research/trade/monitor phases. The agent decides what to do
- **MCP server is the stable contract**: Harnesses are swappable. All broker interaction goes through MCP tools over HTTP
- **Bearer token per run**: Orchestrator registers an AgentRunContext, gets a token. MCP server resolves per-request context from the token. No global run state
- **Risk checks are mandatory**: Every tool that places or replaces an order (`place_stock_order`, `place_option_spread`, `place_prediction_order`, …) runs through RiskManager before submission. Close tools apply no limit, so nothing blocks an exit: they run the restricted-symbol check and refuse to sell an option that covers a short still held
- **VirtualBook isolates positions**: Each session has its own position ledger within the shared broker account. Background reconciliation syncs with the broker
- **Agent controls its schedule**: Agent returns how long to sleep via structured output. Orchestrator reads it
- **Previous output injection**: Each cycle receives the prior cycle's output automatically. Combined with MCP tools for live state, the agent has full context
- **The product stays environment-agnostic**: `src/printer` ships in the image and never knows hosts, GitHub, or the git repo. Operator tooling lives outside it: the eval harness in `evals/`, and whatever scripts you deploy with
- **Let the agent cook**: The system provides context and constraints; the agent decides what to do. Strategies are principles, not procedures. Don't add prescriptive logic that overrides agent judgment

## Engineering Philosophy

- **Right-sized engineering**: Follow best practices and write clean, well-structured code. Don't build for *hypothetical* futures: no speculative abstractions, premature configurability, or unnecessary indirection. But the test is likelihood, not possibility: when a future need is genuinely expected and the structure for it is clean, cheap, and localized, build it now rather than retrofitting later
- **Whether before how**: Settle that the need is real and matters, with the harm or gain in numbers, before designing. If it is, build the best end state. If it isn't shown yet, take the cheapest step that would show it. Don't shrink a real fix to look lean, and don't grow a design to cover failures nobody has seen
- **Ideal end state over short-term patches**: When something is worth doing, design the best final shape and build that. Churn to get there (refactors, migrations, test rewrites) is an accepted cost. Never pick a worse architecture to avoid it
- **Read before writing**: Understand existing patterns before adding code. Reuse what's already there (helpers, utilities, conventions) rather than inventing new approaches
- **Refactor freely**: When adding features, refactor and improve existing code as needed so new work integrates cleanly into the codebase
- **Don't weaken prod code for tests**: Write code that's easy to test (DI, pure functions), but don't soften invariants because the test harness passes empty/garbage values. Update the tests instead

## Coding Conventions

- **Decimal for money**: All monetary values use `Decimal`. Never `float` for prices, quantities, or P&L. Convert at boundaries: `Decimal(str(float_value))`
- **Pydantic at boundaries**: Config, API inputs/outputs, domain models use Pydantic. Internal logic uses plain Python
- **Constructor injection**: Classes take `Settings` as a constructor arg. No settings, services or session state in module globals
- **structlog**: All logging via `structlog.get_logger()`. Bind context: `logger.bind(component="name")`
- **Exhaustive match**: Every `match` ends in `case _:`. When the match is meant to be exhaustive, the default raises (`ValueError`, or `assert_never` over an enum or `Literal` so mypy catches a missing member). A default that handles everything else on purpose (events to ignore, a fallback) is fine
- **UTC timestamps**: All `datetime` values use `datetime.now(UTC)`. No naive datetimes
- **Type safety**: mypy strict mode. Use `Any` only for untyped third-party library boundaries (ex. MCP). Prefer explicit attribute access over `getattr`/string-based patterns. Add type annotations to all functions
- **Fail fast, don't silently degrade**: If something is required, let it crash. Don't wrap in try/except returning None/defaults, and don't add error handling for cases that can't occur by design. Only use try/except for genuinely optional post-hoc work (snapshots after a completed cycle, audit logging after a successful tool call)
- **Agent-writable paths**: Server code opening a path in a workspace, an agent HOME, a codex run dir or `tmp/browser` uses `open_beneath`/`makedirs_beneath` (`support/paths.py`), which never follow a symlink an agent swapped in. A new subprocess spawn goes through `support/sandbox.py`; `tests/test_spawn_sites.py` fails on one that doesn't
- **No `assert` in prod code**: stripped under `python -O`. Raise explicit exceptions for invariants; restructure control flow for type-narrowing. Tests are fine
- **Comments sparingly**: Default to none; only add when the *why* is non-obvious. Never restate what well-named code already says. When you do write one, be terse: state the WHY, don't expand into rationale, alternatives considered, or history
- **Docstrings describe contract, not callers**: Say what the function does and what it returns; skip "called by X" cross-references that go stale on refactors
- **Agent-visible docs**: Tool docstrings, `Field(description=...)`, and Pydantic classes used as LLM structured output serialize into JSON schemas the agent reads. Write them as agent-facing behavior: no internal terms (`Tier 1`, `dreamer`), no cost framing (`no LLM call per poll`), no dev-maintenance notes (`add to the FEED_POLLERS registry`). Frame positively where you can ("scan for X" beats "don't ignore X") and reserve "don't" for hard guardrails (risk, safety, settlement mechanics) where the line really matters. Every word ships in the agent's context window on every call, so weigh each one: cut restated field names, obvious-from-the-name descriptions, hedging, and repetition; keep only what changes what the agent does. Terse and complete beats thorough and padded. Dev notes go in a code comment above the class
- **The design doc is prompt text**: the ops monitor and the codebase subagent read `docs/architecture.md` whole, so it holds present-tense facts about how the system behaves. Internal names (Tier 1, dreamer) are fine there: it is where they are defined. Setup steps, version pins and legal text go in README.md or docs/operations.md
- **Changes live agents rely on**: Changes that alter what live agents rely on go in the tool description or prompt; message affected sessions only to correct saved notes or scripts
- **No `__all__`**: import directly from source modules. For the rare legitimate re-export (public facade over a genuinely private helper), use `from X import Y as Y`
- **Migrations are generic**: Every schema migration is product-level, in the one numbered chain in `tracking/migrations/`.
- **Data fixes for one database are never migrations**: Repair its rows with a one-off script. A product bug's data repair that every install needs (m0096, m0100) is a normal migration. Test fixtures are synthetic or public
- **Auto-generated files**: `src/printer/scripted/typed_tools.py` is generated by `scripts/gen_mcp_client.py`: edit source MCP tool files, then run `uv run s gen_mcp_client`. `docs/strategies.md` is generated by `scripts/gen_strategy_docs.py` from the field docstrings of the strategy models: edit those, then run `uv run s gen_strategy_docs`
- **Format and check after changes**: Run `uv run s check` (or individually: ruff format, ruff check, mypy, pytest). Fix issues before moving on
- **Review before you call it done**: After a non-trivial change, review your own work before telling the user it's finished, as deep as the change's reach calls for

## Strategy System

Strategies live in `strategies/**/*.yml`; every field is in `docs/strategies.md`. How their risk overrides and percentage limits resolve is in `docs/architecture.md`, under Risk Management.

Strategies can be LLM-driven (the default) or **scripted**: Python classes referenced from YAML for rule-based / quantitative trading.

## Testing

Tests are in `tests/`, named `test_<area>.py` and organized flat by functional area.

- Broker clients are mocked. Never hit real APIs in tests
- When adding features, add tests

## Debugging & Log Investigation

### Dashboard
The web dashboard URL depends on the environment:
- **dev:** `http://127.0.0.1:8080`
- **local:** `http://127.0.0.1:8081`
- **prod:** `http://127.0.0.1:9090`

Use the browser tools (Playwright MCP) to visually inspect or troubleshoot. If the dashboard has a password set, authenticate for Playwright by posting to the session endpoint with `PRINTER_API_TOKEN`, or with none set the password hash from `PRINTER_PASSWORD`:

    fetch('/api/auth/session', {method: 'POST', headers: {'Authorization': 'Bearer ' + token}})

Then refresh: the session cookie is now set. If no password is configured, no auth is needed.

### Log locations
- **dev:** `~/.printer/logs/printer.log` (rotated at 10 MB, 20 gzipped backups: search them with `zgrep`, not `grep`)
- **local:** `docker compose logs --tail 200 printer` or `/home/printer/.printer/logs/printer.log` inside the container
- **prod:** as for local, on the server that runs it
- **One-off container commands:** use `exec -T`. An interactive `exec -u printer` shell gets a terminal that confined agents can read and write
- **Database (container):** The DB is inside the container at `/home/printer/.printer/printer.db`. No `sqlite3` CLI. Use `docker compose exec -T -u printer printer python3 -c "import sqlite3; ..."` to query it (as `printer`: a root process can leave DB files the server can't write).

### Log format
Structured plaintext via structlog:
```
2026-03-03T02:38:51.783958Z [info     ] cycle_completed                component=tracking_store cycle_id=68a4 session_id=fcf7 strategy=noop
```
Key fields: `strategy`, `session_id`, `cycle_id`, `component`, `role` (agent/watcher)

The level is padded (`[error    ]`), so grep for `\[error` or `\[warning`. A crash loop shows as rapid `cycle_starting` lines.

### Database debugging
Logs show system-level events; the DB shows what the agent actually did and why. The DB (`~/.printer/printer.db`, or inside the Docker container) is often more useful for understanding agent behavior. Key tables:
- **cycles**: Full agent output per cycle, including structured output (JSON with summary, next plan, wait time, watcher config). Start here to understand what the agent decided and why
- **tool_calls**: Every MCP tool call an agent makes, with arguments, results, errors, and duration. Essential for tracing what the agent did during a cycle (e.g. what orders it placed, what data it fetched)
- **notes**: The agent's persistent notes (saved via `save_note`). Agents store strategy context, lessons learned, and position tracking here. Check this to understand why an agent is behaving a certain way
- **running_memory_history**: Running memory maintained by the light dream (captures discoveries, market mechanics, and accumulated knowledge after each cycle). The agent can read this but cannot edit or delete it. Check this alongside notes to understand the full context the agent sees
- **orders** / **fill_events** / **session_positions**: Trade execution history and current position state per session
- **operator_messages**: Messages sent to sessions via the dashboard

Dump the current schema (tables, views, query gotchas) with `uv run s db_schema` before querying so you don't guess column names; for prod/local, run the equivalent introspection inside the container.

Query the DB via Python (see "Database (container)" above for the container command).
