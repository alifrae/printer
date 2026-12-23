# Operations

See [architecture.md](architecture.md) for how Printer works and [AGENTS.md](../AGENTS.md#debugging--log-investigation) for help debugging a running instance (logs and the database).

## Environments

| Environment | What it is | Start | Dashboard |
|-------------|------------|-------|-----------|
| `dev` | Source on your host, no container (the fast loop) | `uv run printer start` | `http://localhost:8080` |
| `local` | The production container, run locally (validate the image + sandbox agent code) | `uv run s docker start` | `http://localhost:8081` |
| `prod` | The production container on a server, reached over an SSH tunnel | Your deploy | `http://localhost:9090` through the tunnel |

## Docker

Running in Docker gives the agent full code execution (Bash, Write, Edit) inside a sandboxed container with read-only source code. The MCP server's risk checks still gate every order. The dashboard is at `http://localhost:8081`.

To start one:

1. Create `.env` on the host first. Compose mounts it into the container and refuses to start without it. `uv run printer setup` creates it, or you can copy `.env.example` to `.env` and run `chmod 600 .env`.
2. Set a dashboard password in `PRINTER_PASSWORD`. Setup generates one, or takes one of at least 15 characters, and writes a `PRINTER_API_TOKEN` for `ctl` beside it. The container listens on all its interfaces, so without a password the server exits at startup and Docker keeps restarting it. Run `docker compose logs printer` to see why.
3. Add your broker keys. Setup takes them and checks them against the broker, or you can add them to `.env` by hand.
4. Build and start the container with `docker compose up -d --build` or `uv run s docker start`.
5. If `custom_openai` runs on your ChatGPT plan, sign the container in ([Sign-ins in the container](#sign-ins-in-the-container)).

Docker copies strategies into the image at build time. After adding or editing one, rebuild with `docker compose up -d --build`.

Building the image downloads Google Chrome, Anthropic's Claude Code CLI and OpenAI's Codex CLI, each under its maker's own terms.

See [architecture.md](architecture.md#docker-deployments-workspaces-and-sandbox) for what agents can reach inside the container.

Working with a running container:

- Restart the container after editing `.env`. The container reads it at each start, and its values override Compose `environment:` entries.
- `docker compose exec` runs as root by default. Run commands as `printer` with `-u printer` so `~/.printer` resolves correctly and the server can still write to files you create.
- Pass any settings you need with `-e`. Commands you run with exec don't see `.env`.
- Run `ctl` from the host with `--local` right after `ctl`.
- As root, never run code from or write to `/home/printer` or `/tmp`. The server can write both, and agents can write their own workspaces and home folders under `/home/printer` (no agent can write `/tmp`).

```bash
# View logs (the file is ~/.printer/logs/printer.log inside the container)
docker compose logs -f printer

# Stop, keep all data (DB + workspace + credentials)
docker compose down

# Stop and wipe everything (fresh start)
docker compose down -v
```

Run one-off commands with `exec -T`, which doesn't open a terminal. An interactive shell's terminal belongs to `printer`, so confined agents can read and write it while it's open.

### Sign-ins in the container

At every start, the container reads the same `.env` as the host, so everything in it works as it is. A ChatGPT plan sign-in is the one exception because it's a self-renewing login record in Printer's data folder, and the container has its own.

- For a ChatGPT plan, setup's **Continue with ChatGPT (this machine)** signs you in on the host only. To sign in inside the container, follow the three steps in [Signing in with ChatGPT on a server](#signing-in-with-chatgpt-on-a-server), running the container's commands with `docker compose exec -T -u printer printer …`, and use `ctl --local` where that section says `ctl --prod`. Setup's **Continue with ChatGPT for another machine** prints the same steps for a machine you reach over SSH.
- Add a line to the host's `.env` for an Anthropic API key (`ANTHROPIC_API_KEY`) or a Claude subscription token (`CLAUDE_CODE_OAUTH_TOKEN`). Generate the token yourself with Claude Code's `claude setup-token` on any machine with Claude Code and a browser. It doesn't have to be the server. Paste the token into `uv run printer setup` on the host or add the line by hand. Restart the container after adding the line. With neither line, Claude runs have no way to sign in inside the container.
- The `codex` harness signs in with a copy of the Codex CLI's login in `.env` (`PRINTER_CODEX_CLI_AUTH`), which setup asks before making. The container restores that copy at each start. Without it, the `codex` harness has no sign-in in the container.

### Where the sandbox holds

In the container, every agent process, the document worker and the headless browser start through a sandbox that uses Landlock, a Linux kernel feature. If the kernel can't confine a process, that process refuses to start. Agent cycles fail, and the session stops itself after a run of failures.

- I run Printer on an x86-64 Linux server (kernel 6.8, Landlock ABI 4). I've also run it on Docker Desktop on an Apple-silicon Mac (kernel 6.12, Landlock ABI 6). Every kind of process ran confined on both.
- On a Linux host, you need kernel 6.2 or later with Landlock enabled (Landlock ABI 3 or above).
- I haven't tried Docker Desktop on Intel Macs or WSL2, which runs containers on its own kernel.

In the startup log, `agent_sandbox confined=True` means the sandbox is switched on. It doesn't tell you whether the kernel supports it. Run `uv run s docker smoke` to build the image and check that every kind of process runs confined.

## Going live

Live trading starts on a fresh database with the live account's keys. Each database belongs to one trading mode. Its books, open orders and account totals describe one broker account, and Printer refuses to start on it if `TRADING_MODE` differs. Nothing from paper carries over ([why](#what-carries-over-and-why)).

### Before you start

- **Use a broker account that holds nothing else.** Printer reconciles every position the broker reports against its sessions' books. If no session opened a position, Printer reports it as drift and no session manages or closes it.
- **Get separate live keys.** Alpaca uses different keys for live and paper accounts. Kalshi's live exchange is kalshi.com, where you need a separate account from the one you use on the demo exchange for paper trading. The broker refuses the other mode's keys, so nothing trades. The startup check tells you which keys it expected.
- **Give each strategy a small allocation and the limits you want live.** In live mode, a strategy needs a `capital_allocation` to start or resume. Use its `overrides.live` block to set a smaller allocation or tighter limits in live mode (see [`overrides`](strategies.md#overrides)). A session's allocation caps what it has invested at the allocation plus its realized P&L ([details](architecture.md#risk-management)). If the strategy or the global settings specify a `max_exposure` or `max_exposure_pct` limit, that limit replaces the cap, even when it allows more. After a session's first cycle, its Risk tab shows the limits in force.
- **List anything you may not trade** in `PORTFOLIO_RISK__RESTRICTED_SYMBOLS`. Printer refuses orders in those symbols and their options in both directions, even if a strategy allows them.
- **Set `ALERT_WEBHOOK_URL`** (Slack, Discord, ntfy, Telegram, or any URL that takes JSON). Without it, alerts go nowhere. If a session stops itself, a circuit breaker trips, a session fails to resume after a restart or a position turns up that no session opened, it shows on the dashboard or only in the log, and you find out only if you look.
- **Run in Docker, with a dashboard password.** From source, only each agent runtime's own check keeps an agent away from `.env`, and a `codex` agent's shell can read it, so assume your live keys there are readable ([SECURITY.md](../SECURITY.md)).

### From a paper run from source to live in Docker

This is the usual path. There's nothing to move because the container keeps its database in a separate Docker volume and starts fresh.

1. Stop Printer. The paper database stays in `~/.printer`, untouched.
2. In `.env`, set `TRADING_MODE=live`, `PRINTER_PASSWORD` and `ALERT_WEBHOOK_URL`. Then run `uv run printer setup` to replace the paper keys. In live mode, setup asks for the live account's keys and checks them against the live endpoint. It never changes `TRADING_MODE`.
3. Bring the container up as described in [Docker](#docker). If a container on this machine ran paper before, its volume holds a paper database and Printer won't start on it. Go live [in place](#in-place) instead.
4. Start each strategy from the dashboard at `http://localhost:8081` or with `uv run printer ctl --local start <strategy>`.

Once `.env` holds live keys, don't run anything from source on this machine. Run your paper instance on another machine ([paper beside live](#paper-beside-live)).

### In place

- **From source** (SECURITY.md advises Docker once live keys are in `.env`). Stop Printer and move the paper database and its backups out of the state directory with `mkdir ~/paper-printer && mv ~/.printer/printer.db* ~/.printer/backups ~/paper-printer/`. Otherwise, Printer will prune the paper backups as live backups accumulate. Then set `TRADING_MODE=live` in `.env`, run `uv run printer setup` for the live keys, start Printer, and start each strategy.
- **In Docker**, `docker compose down -v` deletes the container's volumes. This wipes its database and backups, every session's workspace files and its ChatGPT sign-in. Then set `TRADING_MODE=live` in `.env` and run `uv run printer setup` for the live keys. Bring the container up, sign it in to ChatGPT again if you use it, and start each strategy.

### What carries over, and why

| | From source (files moved) | Docker (`down -v`) |
|---|---|---|
| Sessions, cycles, orders, fills, P&L history | In the moved database; viewable by going back to paper on it | Deleted |
| Agents' notes, running memory, reviews, watcher history | Same | Deleted |
| Ops findings, agent feedback, operator messages, run costs | Same | Deleted |
| Workspace files, an agent's `on_cycle_start.py` included | Left in `~/.printer/workspaces` under the old session IDs; new sessions don't see them | Deleted |
| `.env`, strategy files, the Claude subscription token | Kept | Kept |
| ChatGPT sign-in | Kept | Deleted: sign in again |
| Codex login | Kept | Restored from `.env` at start, when setup mirrored it there |

Nothing carries into live because paper state describes the paper account. If a lesson is worth keeping, put it in the strategy's mandate, which reads the same in both modes.

### What paper didn't test

- **Fills.** Alpaca's paper account fills orders without checking their size against the quote, and doesn't model market impact, queue position, slippage from latency, price improvement, regulatory fees or dividends ([Alpaca's list](https://docs.alpaca.markets/docs/paper-trading)). Live fills come out worse in ways paper never showed.
- **Prediction markets.** In paper mode, Printer trades on Kalshi's demo exchange using a [demo account](https://help.kalshi.com/en/articles/13823775-creating-and-using-a-demo-account) with separate keys. The demo exchange has different markets, prices and fills from the live exchange. [Kalshi](https://docs.kalshi.com/getting_started/demo_env) says they "may not be reflective of those in real markets". A paper run there shows the plumbing works. It doesn't tell you how a strategy would do live.
- **What the live account allows.** Your options approval level, access to short selling and margin, and whether crypto trading is available where you live can all affect which orders go through. The live account can refuse an order the paper account accepted.

### After

- **Sessions resume on every start.** Each session you didn't stop resumes when Printer starts, so starting it to look around restarts live trading. Stop a session to keep it stopped.
- **Restart Printer after editing a strategy.** Printer reads each strategy file once. In Docker, rebuild the image ([Docker](#docker)).
- **To stop everything at once** and close positions, see [Stopping in a hurry](../README.md#stopping-in-a-hurry).

Printer sets the cap at the start of each cycle. If a session sells a position at a loss during that cycle, it frees up the position's full cost for new buys within the same cycle.

The cap doesn't limit slippage past the price Printer checked the order at. With `allow_short`, it also doesn't limit how much a short can lose beyond its entry value. From the moment they're placed, unfilled buys and short sales (the part of each sell that goes past the shares the session holds) count toward the cap at the price Printer checked them at.

If a session can't resume when Printer restarts, it stays stopped and sends a "Session Not Resumed" alert. This happens, for example, when its strategy has no allocation in live mode. Fix the cause (restart Printer after a strategy edit), then resume the session from the dashboard or with `uv run printer ctl resume <session>`. Restarting Printer alone won't bring it back.

To go back to paper, first liquidate the live sessions with `TRADING_MODE=live`, then follow the same process to switch modes. Otherwise the fresh database leaves their positions and orders open at the broker with nothing managing them. You also need fresh state if you switch to another broker account in the same mode or reset the paper account. Printer doesn't check either case for you.

### Paper beside live

The simplest setup is to run paper on one machine and live on another. As shipped, Printer runs one instance per machine.

From source, Printer keeps state in `~/.printer` and reads `.env` from the working directory. A second instance needs a separate home directory and clone. Its agents would run unconfined on the same machine as the live keys.

In Docker, the Compose file fixes the container name (`printer-agent`) and the dashboard port (8081). A second container needs a second clone with both changed. Give the clone's directory a different name too, since Compose names the volumes after it. `uv run s docker` controls only the first instance.

## Running on a server

The container runs the same on a server. Its dashboard only listens on the server's loopback interface, so use an SSH tunnel to reach it on local port 9090. With this repo's `docker-compose.yml`, for example, run `ssh -N -L 9090:localhost:8081 <host>`.

Point the CLI at the server with `--prod`. Create `.env.prod` in the directory you run `ctl` from and copy that server's `PRINTER_API_TOKEN` line into the file, or its `PRINTER_PASSWORD` line if it has no token. Keep `.env.prod` only on a machine where no agent runs from source. Anyone who can read it can control that server's dashboard, including starting, stopping and messaging its sessions.

## Updating a running instance

Restarting Printer cuts off any cycle in flight. The session starts a new cycle when Printer's back. Before you restart for an update, run `uv run printer ctl drain` (with your flag) and restart when it prints "Drained". This waits until no session is in a cycle, for up to 20 minutes (`--timeout` takes seconds, up to 3600). If it times out, it names the sessions still in a cycle and exits with code 3. Restarting at that point cuts off their cycles just as it would without the drain. Note that the drain doesn't prevent new cycles from starting. If a cycle starts in the seconds between "Drained" and the restart, the restart still cuts it off.

## Model sign-ins

Each sign-in is your own account with that provider, used under that provider's terms (see [Configuration](../README.md#configuration) in the README).

### custom_openai: a ChatGPT plan or an API key

`CUSTOM_OPENAI__AUTH_MODE` picks how Printer's own loop signs its requests. It takes two values, `chatgpt` (the default) and `api_key`.

- **Signing in with `chatgpt`.** Run `uv run printer setup` and choose Continue with ChatGPT to use your ChatGPT plan. Setup asks "Allow background use?" (default No) because Printer runs its agents on a schedule in the background, even when you're away. OpenAI calls Sign in with ChatGPT a preview.
- **Plan usage.** Every `custom_openai` run counts toward the same plan limits as your own ChatGPT and Codex use. You can set a limit for Printer and track usage at [chatgpt.com/settings/usage](https://chatgpt.com/settings/usage). The dashboard's Ops page links there too.
- **When your plan hits a limit.** Printer pauses all GPT requests across all sessions for 5 minutes, then lets them through again. If your plan's still at the limit, Printer doubles the wait each time, up to 60 minutes. Sessions wait it out, and hitting the limit doesn't count toward the failures that stop a session. Printer sends a "Session Rate-Limited" alert after several attempts in a row hit the limit, and a session waiting out the limit stops itself only after more than a week without a report.
- **Keeping your sign-in.** If Printer doesn't run for 30 days, your sign-in lapses and you'll need to sign in again. Whenever Printer loses your sign-in, it sends the critical alert "ChatGPT Sign-in Lost".
- **Containers and remote servers.** To sign in on a container or a remote server (a VPS), use SSH or `docker compose exec` and follow the three steps in [Signing in with ChatGPT on a server](#signing-in-with-chatgpt-on-a-server). They follow [OpenAI's guide for self-hosted VMs](https://developers.openai.com/siwc/token-sharing-open-source/self-hosted-vms).
- **Signing in with `api_key`.** Printer uses `CUSTOM_OPENAI__API_KEY` for billed requests to `CUSTOM_OPENAI__BASE_URL`. You can point that URL at OpenAI or another endpoint that implements the Responses API ([Other OpenAI-compatible endpoints](#other-openai-compatible-endpoints)). Printer never reads `OPENAI_API_KEY`. It estimates your bill at list prices and uses that estimate for `DAILY_API_SPEND_ALERT_USD` alerts. The estimate leaves out the extra charges for hosted web search and requests over 272k input tokens.

### claude_agent_sdk: three ways to sign in

It signs in one of three ways:

- **An API key.** Set `ANTHROPIC_API_KEY` in `.env` for billed usage. When you set it, every Claude run uses the key and ignores a subscription token. `DAILY_API_SPEND_ALERT_USD` sets a dollar threshold for the combined billed spend on this key and a `custom_openai` key. Once spend passes that threshold for the UTC day, Printer sends one alert that day to `ALERT_WEBHOOK_URL`.
- **A Claude subscription token.** Run Claude Code's `claude setup-token` yourself. It signs you in through your browser and prints the token. Paste it into `uv run printer setup` or add it to `.env` as `CLAUDE_CODE_OAUTH_TOKEN`. Every Claude run, including background agents, counts toward the subscription's usage limits.
- **Claude Code's own login (from source only).** With neither a key nor a token set, Claude runs use whatever login Claude Code already has on the machine (a subscription, a team or enterprise seat, or a Console login billed per use). That covers the session's background agents too. By default, a scheduled ops review doesn't use this login. A review you start by hand can. The container has no such login.

**When your plan hits a limit.** Claude refuses the run, and that doesn't count as a failure. The session backs off and retries by itself, and stops itself only after more than a week rate-limited. The dashboard's Ops page and `uv run printer ctl status` show your Claude account as Capped, with the limit and reset time Claude gave (`weekly limit reached · resets … (provider)`) and when Printer tries next. Wait for the reset, set `ANTHROPIC_API_KEY`, or run the strategy on another harness you're signed in to.

### codex: the Codex CLI's own sign-in

`codex` runs OpenAI's Codex CLI, so you'll need to install it (`npm install -g @openai/codex`). `custom_openai` runs Printer's own loop against the Responses API, while `codex` gives the agent the CLI's own tools, including a shell.

- **Signing in.** `codex login` signs you in with a ChatGPT subscription (Plus or Pro), and `uv run printer setup` offers to run it. You can also sign in with an OpenAI API key (`codex login --with-api-key`). Printer uses whichever login the CLI holds.
- **Where the sign-in lives.** Run from source, Printer reads the CLI's sign-in from `~/.codex/auth.json`. Each run works from a copy and writes the refreshed token back. The container and a server need a copy in `.env` (`PRINTER_CODEX_CLI_AUTH`), and setup asks before it makes one. The CLI replaces its refresh token every time it refreshes, so two copies of one sign-in in use at once can sign each other out.
- **Usage.** On a subscription, every `codex` run counts toward its usage limits. The dashboard estimates a `codex` run's cost at list prices from the token counts the CLI reports, and shows none for a model Printer has no price for.
- **From source.** The Codex harness's shell can't write files, but it can read any file you can, including your `.env`, SSH keys and the run's copy of the Codex login. Run `codex` strategies in the container.

## Signing in with ChatGPT on a server

With `CUSTOM_OPENAI__AUTH_MODE=chatgpt` (the default), the server needs a separate ChatGPT sign-in. Since it has no browser, sign in for it from a machine that does.

1. In the container, `printer openai-auth host-id` prints the server's host ID and its registration's client ID as JSON.
2. On the machine with the browser, `uv run printer openai-auth sign-in-for --host-id <id> --client-id <client id>` runs the sign-in for that host ID and writes the record to stdout. Leave out `--client-id` if the host-id command didn't print one.
3. Pipe that record into the container's `printer openai-auth import`, for example over SSH, so it never lands in a file.

For a container on this machine, steps 2 and 3 are one command:

```bash
uv run printer openai-auth sign-in-for --host-id <id> [--client-id <client id>] | docker compose exec -T -u printer printer printer openai-auth import
```

`<id>` is the `ext_agent_host_id` that `docker compose exec -T -u printer printer printer openai-auth host-id` prints.

Run the container's commands as `printer` with `exec -T` (`docker compose exec -T -u printer printer printer openai-auth …`).

The running server picks up the record without a restart the next time it signs a request or shows its status. Run `uv run printer ctl --prod status` right after the import to make that happen immediately. The log then shows `openai_startup_proof` and `openai_refresh_success`. From then on, the server renews it automatically.

Run `uv run printer ctl --prod wake <session>` for each GPT session to start a cycle with the new sign-in now instead of waiting for its next scheduled wake.

Sign in again when the critical alert "ChatGPT Sign-in Lost" fires. GPT runs fail with `auth` until you import the new record. By default, a session stops automatically after 10 failed runs in a row. After the import, run `uv run printer ctl --prod resume <session>` for each GPT session that stopped.

`docker compose down -v` wipes the host ID along with the volume. You can accept a new registration or pass `--client-id` with the old registration's ID to reuse it. The host-id command printed that ID, and the machine you signed in from keeps it in `~/.printer/auth/openai-remote-*.json`.

To sign the server out (revoking its sign-in, keeping its registration), run `docker compose exec -T -u printer printer printer openai-auth sign-out`.

Keep a separate sign-in on each machine. Never copy `openai.json` between machines. If two hosts renew the same record, they lose it.

## Other OpenAI-compatible endpoints

The `custom_openai` harness can use a hosted gateway or a server such as Ollama, LM Studio or vLLM serving a model on your own hardware. You don't need an OpenAI account or sign-in. Set `CUSTOM_OPENAI__AUTH_MODE=api_key`, `CUSTOM_OPENAI__BASE_URL` and `CUSTOM_OPENAI__API_KEY`. Even if the server doesn't check keys, give the API key a placeholder value.

Run `uv run printer setup` and choose **Use an API key or another endpoint** to write all three settings. I only test Printer against OpenAI's API, so you'll need to check any other endpoint yourself.

The server must support the streaming Responses API with function calls. Printer sends `POST <base URL>/responses` with `stream: true` and needs function tools with their `function_call` and `function_call_output` items. The server also needs to report token usage in `response.completed` so Printer can measure how much context the run has used and when to compact it.

If the server only supports Chat Completions, you can put a gateway such as [LiteLLM's proxy](https://docs.litellm.ai/docs/response_api) in front of it to serve the Responses API. Point `CUSTOM_OPENAI__BASE_URL` at the gateway.

What another endpoint needs set:

- **`CUSTOM_OPENAI__CONTEXT_WINDOW`** sets the context window in tokens for every `custom_openai` model. Set it whenever you aren't running OpenAI's own models. A run compacts its conversation at 75% of the window, so use the window the server actually runs the model with, which can be smaller than the model's maximum. Ollama, for example, defaults to as little as 4k on a small GPU, and agents want at least 64k.
- **Effort `none`** works only for `custom_openai`. With `none`, Printer omits the reasoning field from requests to other endpoints. Ollama, for example, refuses that field for a model that doesn't reason. Printer sends other effort values as set, and a server may not accept all of them (`max` especially).
- **Set a model for every role.** Each role defaults to an OpenAI model that another server doesn't have. `CUSTOM_OPENAI__MODEL` and `CUSTOM_OPENAI__EFFORT` set the model and effort for every `custom_openai` role, including the agent. `.env.example` lists the settings that override these. [Background agents](writing-strategies.md#background-agents) says which sign-in the ops monitor runs on.
- **Hosted web search** is an OpenAI feature, so `CUSTOM_OPENAI__WEB_SEARCH` defaults to off on other endpoints. Agents keep `fetch_webpage` and the other research tools, but can't search the web for news they have no link to. Set it to `true` only for a gateway that serves OpenAI's `web_search` tool.

Example with Ollama on the same machine and one model for everything:

```bash
CUSTOM_OPENAI__AUTH_MODE=api_key
CUSTOM_OPENAI__BASE_URL=http://localhost:11434/v1
# Ollama doesn't check keys: any placeholder does.
CUSTOM_OPENAI__API_KEY=ollama
# The window Ollama runs models with (OLLAMA_CONTEXT_LENGTH=65536).
CUSTOM_OPENAI__CONTEXT_WINDOW=65536
# The model and effort of every custom_openai role, the agent's included. Give the id
# exactly as the server lists it, tag included (`ollama list`).
CUSTOM_OPENAI__MODEL=mistral-small3.2:latest
CUSTOM_OPENAI__EFFORT=none
```

```yaml
# The strategy, beside its name, markets, mandate and risk block.
harness: custom_openai
# Optional, over CUSTOM_OPENAI__MODEL and __EFFORT:
model: mistral-small3.2:latest
effort: none
```

Inside Printer's container, `localhost` refers to the container. Use `http://host.docker.internal:11434/v1` to reach a server on the host. That works without changes on Docker Desktop.

On Linux, add `extra_hosts: ["host.docker.internal:host-gateway"]` to the service. Ollama only listens on loopback by default, so start it with `OLLAMA_HOST` set to an address the container can reach, such as `0.0.0.0` behind a firewall.

Then run `uv run printer openai-auth check` (same as **Check** in setup). For each model and effort your roles use, it sends the same requests Printer sends during a run (a tool call, then the final report) and reports whether the server accepted them, whether it returned token usage, and whether Printer knows the model's context window and price. On failure, it shows the server's response, explains in plain English what to change for common errors (e.g., no Responses API or a rejected field), and exits non-zero for scripts.

If you're using anything short of a frontier model, run it on paper (`TRADING_MODE=paper`, the default) with percentage limits such as `RISK__MAX_ORDER_VALUE_PCT` and `RISK__MAX_LOSS_PCT` set until it has a track record. The risk checks limit the size of an order. They can't tell whether it's a good trade.

## Stopping in a hurry

The commands to stop every session and liquidate, and what to do if Printer doesn't answer, are in the README's [Stopping in a hurry](../README.md#stopping-in-a-hurry).

Orders to close positions may not fill right away. Alpaca closes are market orders, so outside regular hours a stock or option close waits for the market to open. Kalshi closes are immediate-or-cancel at the extreme price, so you may get a partial fill in a thin market.

Stopping a session without liquidating leaves its resting orders and open positions at the broker. A resting order can still fill.

To bring a stopped session back later, use `uv run printer ctl resume <session>`, with the same flag. Running `ctl start` on the same strategy begins a new session with its own full allocation and leaves the stopped session's positions and orders with nothing managing them.

You can also do both steps from the dashboard. **Force Stop All** is in the menu on the sessions page, and **Liquidate** is in a stopped session's menu while it holds positions or resting orders.

When Printer comes back, stop every session before anything else (`uv run printer ctl stop-all --force`, with your flag), because sessions resume by themselves when Printer starts. Printer books the cancels at its next reconciliation, but it doesn't see a position you closed at the broker: that session's book still holds it.

So before you liquidate or resume that session, run `uv run printer ctl record-close <session> <symbol> --price <price>` for each position you closed there (add `--qty <qty>` for part of one), and expect a drift alert until you have. Otherwise a close sent from Printer sells shares the account no longer holds, which on a margin account opens a short.

## Correcting a session's book

During reconciliation, Printer compares the broker's quantity for each symbol with the total across all session books and raises a drift alert if they differ. When they differ, reconciliation changes no book to close the gap. [Position isolation](architecture.md#position-isolation) lists the changes Printer makes to session books automatically.

- `uv run printer ctl adjust-position <session> <symbol> --old-rate <a> --new-rate <b>` rescales a whole position, for example after a split the broker didn't announce. It multiplies the quantity by b/a and the average entry price by a/b, so the cost stays the same.
- `uv run printer ctl record-close <session> <symbol> --price <price> [--fee <fee>] [--qty <qty>]` records that you closed a position at the broker: the whole position, or `--qty` of it. `--price` is the fill price as the broker shows it, per share for an option and at most $1 for a prediction contract, and `--fee` is what the broker charged for that close, in dollars (0 if you leave it out). It sends no order. Before it books anything, it shows the quantity, price, fee and the realized P&L it will record, and asks you to confirm, because it can't be undone. Printer refuses the command if the session is running or doesn't hold the symbol. It also refuses if the session has a working order in that symbol or you specify a quantity larger than the session holds.

Corrections are journaled. Never edit the database directly: the ledger's replay check flags direct edits.

## Pointing the CLI at an environment

By default `ctl` talks to the `dev` dashboard (localhost:8080). To target another environment (see the table above), add a flag right after `ctl`:

- `--dev` - local dev instance from source (the default), credential read from `.env`
- `--local` - local container, credential read from `.env`
- `--prod` - production via SSH tunnel, credential read from `.env.prod`
- `--url <url>` / `--password <pw>` - point at an explicit dashboard (also `PRINTER_URL` / `PRINTER_API_TOKEN` or `PRINTER_PASSWORD`)

Whichever target flag you use, `ctl` takes the first credential it finds. It checks `--password`, then an exported `PRINTER_API_TOKEN`, then an exported `PRINTER_PASSWORD` and finally the env file. Unset those variables before you point `ctl` at another instance.

For example, `uv run printer ctl --local status` or `uv run printer ctl --prod session <target>`.

## Testing MCP Tools

You can test individual MCP tools without running a full agent cycle. The dashboard needs to be running (`uv run printer start`).

```bash
# List all available tools
uv run printer ctl tools

# List tools filtered by what a strategy would see
uv run printer ctl tools --strategy noop

# Call a tool directly
uv run printer ctl tool fetch_webpage --arg url=https://example.com
uv run printer ctl tool get_stock_quote --arg symbol=AAPL --strategy noop

# Launch MCP Inspector in the browser with auto-connect
uv run printer ctl test-session --inspect

# Or get a token for manual use with external MCP clients
uv run printer ctl test-session
```

In paper mode, `POST /api/ctl/test-session` also accepts `read_only`, `ensure_session`, and `session_id` (requires `strategy` with `ensure_session`) so an authenticated local MCP gateway can obtain a token bound to a persistent `STOPPED` strategy session (`ext-<hash>`) with full risk checks and virtual-book isolation, without invoking any LLM harness or requiring a model API key. Use the `external-paper` strategy for it: its `risk` block caps every order the external client places. Writable or persistent sessions are refused with `403` outside paper mode. Replacing or deleting the test token invalidates the prior bearer immediately; external clients renew by calling `POST /api/ctl/test-session` again.

## Removing Printer

If anything trades live, [stop every session and liquidate first](../README.md#stopping-in-a-hurry). Otherwise, positions and resting orders stay at the broker.

If you signed in to ChatGPT, run `uv run printer openai-auth sign-out` to revoke the sign-in (in the container, `docker compose exec -T -u printer printer printer openai-auth sign-out`). Deleting `.env` doesn't revoke a Claude subscription token in it.

### Docker

Before you delete the clone, run `docker compose down -v --rmi local` from it. That removes the container, its volume (database, workspaces and sign-in) and the image Compose built.

### From source

1. Delete `~/.printer` (database, logs, backups, workspaces and sign-in record) and `~/.printer-demo` (the demo's data).
2. Delete the clone. It holds `.env` and `.venv` (about 1 GB).

Runs on a Claude subscription token or API key in `.env` keep the Claude CLI's files in `~/.printer/claude-home`, which step 1 removes. With neither in `.env`, `printer setup` and the dashboard ask Claude Code's CLI whether it's signed in, which writes your own `~/.claude` and `~/.claude.json` even if no agent ever runs on Claude. If agents did run on Claude Code's own login, Printer's runs also show up as folders under `~/.claude/projects/` with `printer-workspaces` in their names. Delete those folders, or both paths entirely if you don't otherwise use Claude Code.

### What stays

- Google Chrome if setup installed it
- The Codex CLI's own login in `~/.codex` if you ran `codex login`
- Any CLIs you installed with `npm install -g`
- The Python version uv installed for Printer under `~/.local/share/uv/python`
- If you ran Printer from source, the embedding model (about 200 MB) that fastembed caches as `fastembed_cache` in your system's temp folder and the small `~/.cache/huggingface/` folder the download leaves behind
- A small log the Claude CLI keeps for each run (tool names, timing and the workspace path, with the token redacted) in its cache directory, `~/Library/Caches/claude-cli-nodejs/` on macOS, in folders with the workspace path in their names
