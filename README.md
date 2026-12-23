# Printer

Printer runs LLM agents that trade stocks, options, and crypto through Alpaca and prediction markets through Kalshi. A strategy is a trading mandate written in plain language. It runs as a long-lived session in which an agent researches markets, places orders through risk-checked tools, and decides when to wake up next.

The name is a joke, not a promise. Printer runs strategies. It isn't a strategy itself. It enforces risk limits in code instead of relying on the model and keeps a separate book for each session on a shared broker account. The agent can set a watcher on a cheaper model to poll while the agent sleeps. Printer records every cycle, agent tool call, and order.

![22 seconds of the demo dashboard. Three sessions sleep between cycles. In one of the stock trader's cycles, the agent checks economic data, then its portfolio. It asks to buy 5 HD. The risk manager refuses because the order exceeds the session's position limit. The agent buys 4. It reports and chooses when to wake next. While it sleeps, the session page shows its watcher and its long-term memory.](docs/images/printer-demo.gif)

The demo recorded above runs on made-up sessions, and nothing in it can trade. You can [click through a snapshot](https://naton1.github.io/printer/) in your browser or run the same dashboard with `uv run printer demo` after [installing](#quickstart) (no broker keys or model sign-in).

I built Printer as a research project to find out how well LLM agents can trade on their own. I've run sessions on my own money for months without approving individual trades. It's the system I run myself. It isn't a product, and nothing paid is attached to it.

> [!WARNING]
> Printer trades on paper unless you switch it to live trading. A live agent can lose everything you allocate to it (or more, depending on the positions it opens). It is provided as is, without warranty of any kind, and nothing it does is financial advice. Read [SECURITY.md](SECURITY.md) before trading live.

**Status:** Printer is experimental, and configuration and internals change often. AI coding agents wrote most of Printer's code under my direction (see [How this was built](#how-this-was-built)).

[Quickstart](#quickstart) · [Common questions](#common-questions) · [Documentation](#documentation)

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/printer-loop-dark.svg">
    <img src="docs/images/printer-loop-light.svg" width="640" alt="How Printer works. Your strategy is a mandate in plain language and a set of risk limits. The mandate goes into the agent's prompt. The limits go to the risk manager, which enforces them in code. Each cycle, the agent wakes with context, researches, and decides. It sends its orders to the risk manager, which checks every order before it reaches the broker. Orders that pass go to the broker for stocks, options, crypto, and prediction markets. The agent says how long to sleep. It sleeps until the time it chose, then wakes. While it sleeps, a watcher can wake it early, and dream agents keep its memory and review its cycles.">
  </picture>
</p>

- A **strategy** is a YAML file with a mandate in plain language, the markets it trades, its model, and its risk limits. Starting one creates a **session**, which keeps its history and survives restarts and deploys.
- Each **cycle**, one agent gets the session's context (positions, market state, its own notes and memory), researches and trades through tools on Printer's MCP server, and says how long to sleep.
- Every order an agent places or replaces first passes the **risk manager**. Each session keeps its own **virtual book** of positions, reconciled against the broker.
- While a session sleeps, a **watcher** can wake it early, and **dream** agents maintain its long-term memory and review its recent cycles. An **ops monitor** periodically reviews all sessions for problems.
- You can **message** a running agent, and it reads the message at its next cycle. Agents can file **feedback** about the platform, which lands on the dashboard.
- Agents run on pluggable **harnesses**: Printer's own loop on OpenAI's Responses API, the Claude Agent SDK, the Codex CLI, or a scripted Python class.

The full design, including what Printer verifies and what it only estimates, is in [docs/architecture.md](docs/architecture.md).

## Requirements

- **macOS or Linux.** On Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install). It should work there, though I haven't tried it.
- **[uv](https://docs.astral.sh/uv/)**, which installs the Python version Printer needs: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **A broker account.** A strategy only needs keys for the markets it trades. Use an account that holds nothing else, paper ones included. Printer's sessions manage only positions they opened, and the dashboard flags all others as drift.
  - [Alpaca](https://app.alpaca.markets/) for stocks, options, and crypto. Alpaca's free paper account comes with separate keys from the live account. Options strategies need options approval: Level 2 to buy calls and puts, Level 3 for spreads.
  - [Kalshi](https://kalshi.com/) for prediction markets. Paper trading runs on Kalshi's demo exchange and needs a [demo account](https://help.kalshi.com/en/articles/13823775-creating-and-using-a-demo-account) with separate keys.
- **A model sign-in** for agent strategies. For GPT, use a ChatGPT plan or an OpenAI API key. For Claude, use an Anthropic API key or a Claude subscription token. [Model sign-ins](docs/operations.md#model-sign-ins) has the steps for each.
- **Optional:**
  - The Codex CLI (`npm install -g @openai/codex`) for the `codex` harness, which uses the CLI's own login.
  - Docker, to run agents with code execution in a sandboxed container.

## Quickstart

Paste this into Claude Code, Codex, or another coding agent to have it set up Printer:

```text
Clone https://github.com/Naton1/printer and set it up for me, following
"Setting up an instance for someone" in its AGENTS.md. Start with the demo,
then a dry run that can't trade. I'll run setup myself to enter my
broker keys and sign in, so tell me when.
```

When the agent asks, run `uv run printer setup` in your own terminal to enter your broker keys (Alpaca paper keys for paper trading) and sign in to the model.

The same steps by hand:

```bash
# Clone and install (about 1 GB of dependencies)
git clone https://github.com/Naton1/printer.git && cd printer
uv sync --all-extras

# Explore the dashboard with made-up sessions. It runs until Ctrl+C. Nothing in it can trade
uv run printer demo

# Create .env with a dashboard password, broker keys, and model sign-ins
uv run printer setup

# Start the dashboard. It runs until Ctrl+C: use a second terminal for the rest
uv run printer start

# Watch the loop run with Alpaca paper keys and no model
uv run printer ctl start noop
# Run an agent that researches but can't trade
uv run printer ctl start dry-run-custom-openai
```

When you want one that trades on paper, start `example-etf-portfolio-custom-openai`, a small ETF portfolio that looks once a trading day (`uv run printer ctl start example-etf-portfolio-custom-openai`).

You can also start strategies from the dashboard at `http://localhost:8080`. Tick "Show test" to list `noop` and the dry-run strategies. The dry run and the ETF example run on a ChatGPT plan or an OpenAI API key. With a Claude sign-in, use `dry-run-claude` and `example-etf-portfolio` instead.

A dry-run strategy can't trade. Its agent gets no tool that places an order, which `uv run printer ctl tools --strategy <name>` shows. A dry run keeps going until you stop it and uses your model even while it sleeps. Once you've seen a cycle on the session's dashboard page, stop it with `uv run printer ctl stop <name>`.

Printer trades on paper unless you set `TRADING_MODE=live` for the whole instance. Read [Going live](docs/operations.md#going-live) first.

When you run Printer from source, Claude and `custom_openai` agents get no shell by default. Their file tools can read only Printer's source and the agent's working folder. A `codex` agent's shell can read any file you can, so run `codex` strategies in the container.

## Running it in Docker

Run Printer in Docker before you trade with real money, give agents a shell to write and run code, or leave Printer running unattended. Running from source is fine for your first tests. In the container, a kernel sandbox confines each session's agents. No agent process holds a broker key or can read `.env` ([SECURITY.md](SECURITY.md)).

1. Install Docker and keep the host install from the Quickstart. `printer setup`, `printer demo`, `ctl`, and `s docker` all run on the host.
2. Run `uv run printer setup` and set a dashboard password when setup offers one. The container requires it.
3. The container starts with its own empty database, so sessions you ran from source stay in `~/.printer` and won't show up in the container. Their positions stay at the broker, so stop those sessions and liquidate their positions before you move.
4. Run `uv run s docker start` to build and start the container. The first build takes a few minutes, and the image is about 5 GB.
5. A ChatGPT plan sign-in from setup stays on the host, so follow [Sign-ins in the container](docs/operations.md#sign-ins-in-the-container) to sign the container in.
6. Open the dashboard at `http://localhost:8081`.
7. Put `--local` right after `ctl` in every command, as in `uv run printer ctl --local start noop`. Without it, `ctl` looks for Printer running from source.

See [docs/operations.md](docs/operations.md#docker) for sign-ins, where the sandbox holds, and day-to-day commands.

## Strategies

Strategies are YAML files in `strategies/` that define trading mandates:

```yaml
name: my-dip-buyer
description: Buy recent dips in quality stocks
markets: [stocks]
harness: claude_agent_sdk
model: claude-opus-5-5
capital_allocation: 15000
strategy: |
  You are a dip-buying specialist...
risk:
  allowed_symbols: ["AAPL", "MSFT", "GOOG", "ADBE"]
```

Printer puts the plain-language trading mandate from the `strategy` field into the agent's prompt. The `risk` block overrides only the global limits it names.

Start with the ETF portfolio in `strategies/examples/`. The directory also has one strategy per market, variants built with `extends`, and two scripted strategies, one of which asks a model one question before each buy.

To write your own, see [docs/writing-strategies.md](docs/writing-strategies.md), which covers what makes a good mandate, what a strategy costs to run, and how to write a scripted strategy for rule-based trading. [docs/strategies.md](docs/strategies.md) lists every field.

## Common questions

### Does it make money?

What a session earns depends on the mandate you write, the market it trades, and luck. The example strategies are starting points, not recommendations.

For what an anecdote is worth, my own live sessions are up overall since spring 2026, led by a prediction-market strategy on Kalshi. That's a handful of sessions, not evidence of an edge.

An agent can lose everything you allocate to it. Run in paper mode first, and give a live strategy only money you can afford to lose. Nothing here is financial advice.

### Why is there no backtest?

A language model has already read about the period a backtest would replay. You'd be testing what it remembers about that period rather than what it would decide at the time.

The agent's research tools can't go back in time either. When it searches the web, reads the news, or fetches a page, it sees what's online today. That research drives a lot of its decisions, so you'd be judging them on information it couldn't have had at the time.

Test an agent forward instead. Run the strategy in paper mode, then read on the dashboard what it did and why.

Paper trading can tell you whether a mandate behaves sensibly, but it won't tell you what it would earn ([What paper didn't test](docs/operations.md#what-paper-didnt-test)).

### What does it cost to run?

Printer is free. Your model costs depend on how often the agent wakes, which model it runs on, and how you pay for it.

- **With an API key,** you pay per token. As a rough guide, one cycle on Opus, the default Claude model, averaged about $3 to $4 at list prices in my own sessions in late 2026, and the agents around it added about 40% on top. On gpt-6.2-sol, the default GPT model, a cycle averaged about $0.90.
- **On a subscription,** you don't pay per token. Each run counts toward the plan's usage limits, and a busy session can use most of a plan.

The dashboard estimates run and session costs at list prices. See [Cost](docs/writing-strategies.md#cost) in the strategy guide for the range per cycle, what the ETF example costs to run, and how to bring costs down.

## CLI

The most commonly used commands:

| Command | Description |
|---------|-------------|
| `uv run printer start` | Start the dashboard at :8080 |
| `uv run printer setup` | Create `.env` with a dashboard password, broker keys, and model sign-ins |
| `uv run printer demo` | Start the dashboard over made-up sessions, with no keys and nothing that trades |
| `uv run printer ctl status` | Show all sessions |
| `uv run printer ctl session <target>` | Show one session's details, P&L, positions, and orders |
| `uv run printer ctl start <strategy>` | Start a strategy |
| `uv run printer ctl stop <target>` | Stop a session |
| `uv run printer ctl stop-all` | Stop every session (`--force` kills cycles in flight) |
| `uv run printer ctl drain` | Wait for the cycles in flight to finish before a restart |
| `uv run printer ctl resume <target>` | Resume a stopped session, with its history and positions |
| `uv run printer ctl liquidate <target>` | Cancel a stopped session's open orders and send an order to close each position |
| `uv run printer ctl wake <target>` | Wake a sleeping session |
| `uv run printer ctl msg <target> "..."` | Send a message to a running agent |

For the full list, including ops, feedback, tool testing, and backup commands, run `uv run printer --help` or `uv run printer ctl --help`. To point `ctl` at a container or a VPS, see [docs/operations.md](docs/operations.md#pointing-the-cli-at-an-environment).

## Stopping in a hurry

1. Stop every session at once, killing any cycle in flight, with the command for how you run Printer:

   ```bash
   uv run printer ctl stop-all --force          # from source
   uv run printer ctl --local stop-all --force  # the local container
   uv run printer ctl --prod stop-all --force   # a server, through its SSH tunnel
   ```

2. Run `uv run printer ctl liquidate <session>`, with the same flag, for each session with open orders or positions. It asks for confirmation, then cancels the session's open orders and sends an order to close each position. The session keeps its history and stays stopped. `uv run printer ctl session <session>`, with the same flag, shows a session's positions and its recent orders. On a session that holds nothing, `liquidate` sends no orders.

If Printer itself doesn't answer, stop it (Ctrl+C, or `docker compose down` for the container). Then cancel orders and, if you must, close positions on the broker's own site or app, which works whatever state Printer is in.

Before you start Printer again or resume a session, read [Stopping in a hurry](docs/operations.md#stopping-in-a-hurry): sessions resume by themselves on start, and a position you closed at the broker is still in its session's book.

## Configuration

All config is via environment variables in `.env`. Run `uv run printer setup` to create the file interactively, or copy `.env.example` and fill in your credentials.

`.env.example` lists the settings, with a comment on what each one does.

Each sign-in is your own account with that provider, used under that provider's terms. Those terms and the provider's usage policies have clauses on financial use and on automated access, so read them for the account you use. An API key is the option every provider documents for automated use.

## Documentation

- [docs/architecture.md](docs/architecture.md): sessions and cycles, agent memory, watchers and dreams, subagents, the ops monitor, risk, position isolation, the sandbox, and how strategy settings resolve.
- [docs/writing-strategies.md](docs/writing-strategies.md): writing a mandate, choosing an allocation and limits, and what cadence, model, effort, and the background agents cost.
- [docs/strategies.md](docs/strategies.md): every field of a strategy file.
- [docs/operations.md](docs/operations.md): the dev, local, and prod environments, model sign-ins, running in Docker and on a server, pointing the CLI at each, testing MCP tools by hand, and removing Printer.
- [SECURITY.md](SECURITY.md): what Printer defends and what it doesn't, a checklist for operators, and how to report a vulnerability.
- [evals/README.md](evals/README.md): comparing a prompt or agent change against the current code before shipping it.
- [AGENTS.md](AGENTS.md): conventions for changing the code, and debugging a running instance.

## How this was built

Most of Printer's code was written by AI coding agents (Claude Code, some Codex) under my direction since early 2026. I designed it and reviewed the work. Reviewer agents, an eval harness, and golden prompt snapshots are how I checked it.

Printer started in my private repository, which holds its history: over 2,000 commits, the first on 22 February 2026. I haven't published that history because it's full of my own deployment's hosts, accounts, and trading results, so this repository starts from a single commit built from the private one. You can still trace some of how Printer changed through the 100+ schema migrations and the reasons written next to dependency pins and CI settings.

## Development

```bash
# Install with dev dependencies
uv sync --all-extras

# Format
uv run ruff format src/ evals/ tests/ scripts/

# Lint
uv run ruff check src/ evals/ tests/ scripts/

# Type check
uv run mypy src/ evals/ scripts/
uv run mypy tests/

# Test
uv run pytest

# All checks: format, lint, type check, test, build, generated files current
uv run s check

# Update all packages
uv lock --upgrade && uv sync --all-extras
```

`uv run s` is a script runner that auto-discovers Python scripts in `scripts/`. Run `uv run s` with no arguments to list available scripts, or `uv run s <script> --help` for usage.

## Contributing

Issues and pull requests are welcome. I maintain Printer on my own, so replies may take a while. For anything larger than a small fix, open an issue first so we can agree on the approach. [CONTRIBUTING.md](CONTRIBUTING.md) covers what makes a useful report and what never to paste (keys, settings files, or logs that show positions). For security issues, see [SECURITY.md](SECURITY.md).

## Acknowledgements

Printer reads market, economic, and research data from these services:

- [Alpaca](https://alpaca.markets/): stock, option, and crypto market data, and news
- [Kalshi](https://kalshi.com/): prediction markets
- [FRED](https://fred.stlouisfed.org/): macroeconomic series, when a FRED key is configured
- [Financial Modeling Prep](https://site.financialmodelingprep.com/): earnings and economic calendars, company fundamentals, and insider and congressional trades, when a key is configured
- [Semantic Scholar](https://www.semanticscholar.org/): academic paper search, when a key is configured
- Reddit, Google News, and Truth Social: posts and headlines

Printer isn't affiliated with or endorsed by any of the brokers, data services, or model providers it works with.

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.

## Privacy

Printer has no telemetry of its own. It turns off usage reporting for onnxruntime, Claude Code, and the Codex CLI in the agent runs it starts. Prompts, which include your positions, orders, and notes, go to the model provider you sign in with. Research queries go to the services above, and agents fetch the web pages they choose to read.

## License

[Apache License 2.0](LICENSE).
