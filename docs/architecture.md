# How Printer works

LLM-powered automated trading system. Uses AI agents to research markets, execute trades, and manage risk.

## Core Concepts

### The Loop: Strategy → Session → Cycle

A **strategy** is a YAML file (`strategies/**/*.yml`) defining a trading mandate: what to trade, how to trade it, and risk limits. It's a static document.

A **session** is a long-lived instance of a strategy. Starting a strategy creates a session with its own ID, P&L tracking, and position book. Sessions are meant to persist: when you stop one, you resume it rather than starting a new one. This preserves the full history of positions, trades, and context. Multiple strategies run concurrently, each in its own session.

A **cycle** is one agent turn. Each cycle, the orchestrator:
1. Injects context: previous cycle output, positions, account, market state, notes, running memory
2. Spawns a single unified agent (it handles research, trading, and monitoring)
3. Agent calls tools via MCP (place orders, get quotes, check news, etc.)
4. Agent returns structured output: what it did, what it plans next, and how long to wait
5. Orchestrator sleeps for the requested duration, then repeats

The agent controls its own schedule. It decides when to wake up based on market conditions, open positions, and its strategy.

### Session Durability

Sessions are designed to survive crashes, deploys, and forced restarts without losing history. When the Printer process shuts down for any reason, sessions that haven't been explicitly stopped get marked for restart. Even a SIGKILL or container crash doesn't lose them. On the next boot, Printer sweeps in-flight sessions back to a clean state, auto-resumes the marked ones from the last completed cycle's structured output, and honors any remaining sleep window. A session it can't resume (its start is refused, say) stays stopped until an operator resumes it, and alerts once.

A sleeping session resumes as if nothing happened: its next cycle reads the same context. A cycle in flight gets 15 seconds to finish on a clean shutdown (none on a crash), then is cut off and recorded as failed, and orders it placed stay placed. The resumed session starts a new cycle at once. If the cut-off attempt made a tool call, the new cycle's prompt says the last attempt stopped before it produced a report. Otherwise the prompt says nothing about it, or notes a late start if the cycle starts at least five minutes after it was due.

A failing session backs off and retries. It stops itself after a run of failures (10 in a row by default, though provider outages such as server errors only alert at that point and stop a session after 24 hours without a report) or after more than a week rate-limited, and then stays stopped until an operator resumes it.

A strategy can name a `fallback` harness on another provider. A cycle its own provider refuses at a usage limit then runs again at once on the fallback, and so do the supporting roles until the next cycle, which tries the strategy's own provider first.

### Agent Memory Layers

Each cycle the agent works with several layers of context, from most-immediate to deepest-history:

- **Live state**: positions, P&L, account, market clock, broad market context. Snapshot at cycle start; the agent can re-fetch current values via tools during the cycle.
- **Cycle output**: the previous cycle's structured summary and forward plan. Carries the agent's most recent thinking into the next cycle.
- **Notes**: the agent's primary working memory. Editable key-value store for theses, sell triggers, watchlists, plans, learnings, and research. The agent saves what matters to it and updates or deletes stale entries. Notes always render in full, within a character budget enforced on save (`MAX_NOTES_CHARS`, overridable per strategy): a write that would exceed it is refused with every note's size, so the agent consolidates on the spot instead of the prompt trimming silently.
- **Running memory**: a read-only digest of cross-cycle observations that the light dream rewrites each run toward a size target, so older detail gets condensed or dropped. Catches important things the agent didn't capture in notes: recurring patterns, learned mechanics, mistakes worth not repeating.
- **Workspace files**: on unrestricted (Docker) deployments, a persistent directory for scripts, downloaded sources, and long reference material. Files aren't searched or injected (the output of a cycle-start or watch script is the exception, see Docker and Watchers), so the agent keeps a one-line pointer in notes and opens the file when it needs it.
- **History search**: every past version of the agent's notes (overwritten and deleted ones are archived, not lost), its cycle reports, running-memory revisions, and review findings, full-text searchable on demand. Nothing from it is injected, and results come back dated: what the agent saw or believed then, not current state.
- **Cycle event logs**: raw past-cycle transcripts (thinking, tool calls, results). Not auto-injected; the main agent reaches them via the introspection subagent. Dream agents have direct access for their reviews.

Notes are primary: the working set the agent controls and sees every cycle, so anything it needs on hand belongs there. Running memory is a lossy catch-net for what notes missed; history search recovers what either dropped; raw event logs are the source of truth when something needs reconstructing in full.

Operator messages arrive as one-time deliveries the agent can fold into notes if worth keeping. The latest deep-dream review stands in every cycle's prompt until the next review replaces it, or for at most a week after first delivery, when a fresh one is due.

### Context & Tools

Each cycle, Printer pushes a snapshot of relevant context into the agent's prompt:

- The agent's own state: positions, P&L, account, recent orders, performance
- Market context: broad market, movers, multi-timeframe technicals for held names and indices, option Greeks for held contracts
- Macro context: yields curve, inflation, jobs, credit spreads, VIX, dollar (from FRED, when a FRED key is configured)
- Forward-looking: upcoming earnings and economic events, recent world headlines

That snapshot is point-in-time; the agent's notes, running memory, and prior-cycle output round it out (see Agent Memory Layers above).

For anything the agent needs to verify or expand on, it has tools: trading and order management, fresh market data and option chains, prediction-market orderbooks, web research (with a browser render for pages that need JavaScript; a page that refuses Printer is left alone), Reddit search, academic paper search, and fundamental data (earnings calendars, economic events, insider trades). The general split: push for orientation, pull for action.

### Watchers (Early Wake)

Before sleeping, the agent can request a **watcher**, a lightweight agent that polls market conditions at a set interval. If the watcher detects a trigger condition (e.g., price drop, news event), it wakes the main agent early with context about what changed. If nothing triggers, the main agent wakes naturally and gets a summary of what was monitored. The agent writes the conditions itself, so what's worth a wake (including news that breaks while its market is closed) is its call. A wake is a cue to reassess, not an order to trade: a woken cycle that decides to hold is working as intended.

Watchers run on two tiers:

- **Tier 1 (Python fast path)**: At watcher creation, an **optimizer** LLM pass extracts structured triggers from the freeform prompt: price-level crosses, order-fill events, and feed-poll watches (Truth Social accounts, Alpaca news). Feed-poll triggers can carry a natural-language `relevance_query`: new items are filtered locally via a fastembed gate (BGE-base, ~5ms) so only relevant ones escalate to the advisor.
- **Tier 2 (LLM watcher, agent-paced)**: Polls the full original prompt at the agent's chosen cadence. Catches everything Tier 1 can't extract (news, macro, compound conditions) and acts as the safety net for optimizer mistakes.

The watcher LLM runs on a cheap fast model by default to keep per-check cost low. Before any proposed fire wakes the trading agent, an **advisor** (a stronger model) verifies it, either by the watcher proactively calling a `consult_advisor` tool when uncertain, or by automatic pre-wake verification. The advisor can override false positives without escalating to a full agent cycle. Both model choices are configurable per role.

On deployments with code execution, a watcher can also name a **watch script**: a Python file in the session workspace that runs every `script_seconds` (5 minutes by default, 30 seconds at the least, counted from the end of the last run) with the cycle-start hook's read-only tools, sandbox row and 60-second limit, and at most 20 tool calls a run. A run that exits 0 and prints a line starting `WAKE:` wakes the agent with that run's output and no advisor check, while a failed run never wakes it; with an empty `prompt` the script watches alone, with no optimizer pass or judgment checks, and the natural wake's summary counts its runs and failures.

### Sleep Agents (Light Dream + Deep Dream)

Two background agents maintain context and surface learnings:

**Light dream (after every cycle)**: A cheap, fast agent that captures what the main agent learned, discovered, and researched after every cycle. It maintains a persistent **running memory**, an accumulated knowledge base of discoveries, market mechanics, and lessons from experience. The agent sees this memory every cycle but cannot edit or delete it. This captures knowledge the agent might not save to its own notes. It runs to completion even when the agent wakes first, one run at a time per session; a cycle whose run doesn't finish (a timeout, a stop) or doesn't start (one still running) is folded into a later run, oldest first, so capture is delayed rather than lost. Switched off instance-wide, it doesn't run, the agent's prompt neither carries nor mentions a running memory, and no role is handed `get_running_memory`; past revisions stay searchable in history.

**Deep dream (occasional)**: A full-weight agent that performs in-depth trading journal review. A cheap screening agent decides each long sleep whether recent activity warrants a review before the standing one lapses; once it lapses, or after a week without a fill while mostly in cash, a review runs without asking. Either way, the deep dreamer investigates the agent's reasoning, tool calls, and trade outcomes across multiple cycles to surface actionable learnings. Findings are injected into the next cycle's prompt and stand there until the next review supersedes them, or for at most a week. The deep dreamer has read-only access to the full session history, including the running memory maintained by the light dream. Switched off instance-wide, no review runs and none stands in the prompt.

### Subagents

During a cycle the main agent can call **subagents** (specialized helpers with their own focused tool sets) for things like primary-source research and discovery, deep analysis on a single name or market, adversarial thesis stress-testing, reviewing the agent's own past behavior, and exploring Printer's own source when context demands it. A general-purpose delegate is available by default, scoped to whatever its parent can see. Strategies tell the agent when to reach for them and when to skip.

Each subagent runs under its own MCP identity, and its own tools neither trade nor write state: no orders, no saved notes, no cycle report. On unrestricted (Docker) deployments they keep code execution in the shared session workspace, with the main agent's rights (see Docker), which on the Claude and Codex CLIs include the run's MCP token. Each gets its own MCP token, audit trail, and a curated subset of tools. They return findings to the main agent, which decides what to do with them.

### Ops Monitor (System-Level Analysis)

The **ops monitor** is a periodic background agent that reviews all sessions' recent activity, a system-level counterpart to the per-session dreamer. Unless `MODELS__OPS__HARNESS` names its harness, it runs on the first sign-in given to Printer: Claude, then `custom_openai`, then `codex`; from source with none of them, only a review started by hand runs, on the machine's own Claude Code login. With no sign-in, no review runs and the Ops page says so. It runs on a configurable interval (daily by default), skipping a scheduled run while no session has been live since the last completed review (a manual run, from `printer ctl ops-run` or the dashboard, runs whatever the sessions; switched off, the monitor runs only those), and analyzes agent behavior, tool usage patterns, error rates, and system health across all active sessions. Findings are surfaced on the `/ops` dashboard page with severity levels (critical, warning) and trigger webhook alerts. Each finding carries an operator outcome (resolved or dismissed, with an optional one-line note) set with one click on the dashboard or `printer ctl triage <id> resolve|dismiss`. The monitor sees every outcome on its next run: a resolved issue that recurs is filed as a regression, and a dismissed one isn't re-filed. The ops agent observes and reports: its tools read the database, logs and source code, and it keeps its harness's web search unless the research tools are blocked. None of them trades or changes a session. Its shell, there for log and database queries, reads the database, the logs and every workspace, and writes only its own scratch space (see Docker).

Webhooks auto-detect Slack, Discord, ntfy, Telegram (a Bot API `sendMessage` URL carrying its `chat_id`), or generic JSON from the URL. Beyond ops findings, the alert system also fires on circuit-breaker trips, session crashes, urgent agent feedback, and other system-level events, with per-event cooldowns to prevent spam. With `ALERT_ON_FILLS` on, it also posts each booked fill, a few seconds' fills per message and outside the cooldowns; settlements send nothing.

### Operator Control & Feedback

The operator can steer running agents at any time. A text directive sent from the dashboard or CLI gets auto-injected into the agent's next cycle prompt and marked acknowledged so it isn't re-delivered. Wake forces an early cycle. A session can be stopped (graceful waits for the current cycle to finish; force-stop kills it immediately) and later resumed without losing history.

Agents talk back via a dedicated MCP feedback tool: when the agent finds a missing capability, hits an unexpected platform behavior, or surfaces something the operator should know, it submits a structured entry that lands in the dashboard. Entries also trigger webhook alerts, under the same cooldowns, critical for entries in the issue category and a warning for all others.

Each feedback entry takes an operator outcome, as an ops finding does (resolved or dismissed, with an optional one-line note) set on the dashboard or with `printer ctl feedback <id> resolve|dismiss`.

### Dashboard

Every running Printer instance ships with a web UI, the operator's main view into the system. The home page lists active sessions with P&L, capital, and controls. Drilling into a session surfaces everything the agent has done and seen: cycle output, trades and positions, the agent's notes and running memory, reviews from the dream agents, feedback it's submitted, and any operator-message exchanges.

System-level views cover every background run with token and cost tracking, tool usage stats over a rolling window, ops findings, Claude account status, structured logs, and a portfolio view across sessions. Live cycle output streams in real time.

From the dashboard the operator can start, stop, force-stop, resume, wake, or message any session, the same actions also available via the CLI.

### Position Isolation

Multiple strategies share one broker account, but each session has its own **virtual book**, an isolated position ledger. The virtual book tracks per-session positions, fills, and P&L. Background reconciliation continuously syncs virtual positions against the broker: any gap between a symbol's broker quantity and the sum of its session books is detected (a share booked to the wrong session isn't, when the totals match); broker-announced corporate actions (stock splits) are applied to the books automatically, with the affected agents notified; cash dividends and fund distributions are credited the same way, to the sessions that held the shares at the record date; positions in finalized Kalshi markets are settled at their payout, and an option past expiry that the broker no longer holds is booked as expired at intrinsic value; anything else raises an operator alert and changes no book. A position closed outside Printer, on the broker's own site, is recorded at its fill price with `printer ctl record-close`; `printer ctl adjust-position` rescales a whole position (a split the broker didn't announce) and can't close one. Both are journaled corrections: never edit the database directly, the ledger replay check flags it.

**Caveat:** The account holds one position and one order book per symbol, so opposite directions in two strategies collide: Alpaca refuses an order opposite another strategy's working order as a wash trade, and an exit larger than the account's net position (one strategy long, another short), the operator's liquidation included. Avoid overlapping symbols across strategies in opposite directions. Kalshi goes further: it nets YES against NO per account, so two strategies holding opposite contracts of one market would cancel each other out at the exchange. Keep each market in one strategy. Kalshi holds cash per exchange index; an order on a market in an unfunded index is rejected with `insufficient_shard_balance`, which is expected and needs no fix.

### Risk Management

Paper vs live trading is set per-environment, not per-strategy: it applies to the entire broker account. The same risk checks gate both modes. The database records the mode its state belongs to, and Printer refuses to start when `TRADING_MODE` differs. In live mode a strategy needs a capital allocation to start or resume.

Every order an agent places or replaces passes through the risk manager before submission. An order is checked, and counts toward the limits while it works, at the most it can fill at, slippage aside. Option positions count toward the value limits at their max loss. The close tools apply no limit, so nothing blocks an exit. They run the restricted-symbol check below and won't sell a long option that covers a short still held. Available checks: symbol allowlist/blocklist, max order value, max position value, max exposure, max positions, max loss circuit breaker, and max drawdown circuit breaker. Each limit is opt-in: an unset limit means that check doesn't apply, so a session is bounded only by the limits its strategy or the global config actually sets, except that a capital allocation with no exposure limit caps exposure at the allocation plus realized P&L. Circuit breakers block orders that open or add to a position and always allow ones that reduce it (recovery mechanism). Limits can be set globally or overridden per-strategy, and an account-level backstop (`PORTFOLIO_RISK__*`) adds the same idea across every session sharing the broker account. Its `MAX_TOTAL_EXPOSURE` is a dollar ceiling on everything all sessions hold or have on order, at cost, independent of the account's balance; while it is set no session opens a short.

A strategy's `risk` block replaces only the global limits it sets, and percentage limits resolve at each cycle start: against the session's capital allocation plus realized P&L, or, when the strategy sets no allocation, against the total equity of the broker accounts it trades.

One check works differently: `PORTFOLIO_RISK__RESTRICTED_SYMBOLS` (empty by default) is a compliance hard block. Orders in a restricted symbol or its options are rejected in both directions (sells and position closes included), and strategies cannot override it. A held restricted position can only be cleared by operator liquidation (`ctl liquidate`), which bypasses risk checks by design.

### Architecture

Three layers:
1. **Orchestrator**: Cycle loop. Injects previous output, reads sleep duration from agent
2. **Agent Harnesses**: Pluggable AI runtimes that drive each cycle
3. **MCP Server**: Broker tools over HTTP. Risk checks gate every order

```mermaid
flowchart LR
    subgraph CTRL["Control"]
        direction TB
        DASH["Dashboard\nWeb UI"]
        MGR["Strategy Manager"]
        DASH -->|"start / stop / wake"| MGR
    end

    subgraph SESSION["Session Loop"]
        direction TB
        ORCH["Orchestrator\nreconcile → cycle → sleep"]

        subgraph SLEEP["After a cycle  (concurrent)"]
            direction LR
            WATCH["Watcher\npolls for triggers\n→ early wake"]
            LD["Light Dream\nupdates running memory"]
            DD["Deep Dream\njournal review · occasional"]
        end

        ORCH -->|spawns| WATCH & LD & DD
    end

    subgraph HARNESSES["Agent Harnesses  (pluggable)"]
        direction TB
        BE["Harnesses"]
        SA["Subagents"]
        BE -->|may spawn| SA
    end

    subgraph MCPSRV["MCP Server"]
        direction TB
        TOOLS["Tools\nnotes · portfolio · trading\nweb / news / research"]
        RISK["Risk Manager\nvalue limits · circuit breakers"]
        VB["Virtual Book\nposition isolation"]
        TOOLS -->|orders| RISK --> VB
    end

    BROKERS["Broker APIs\nstocks · crypto · prediction markets"]
    OPS["Ops Monitor\nperiodic · all sessions"]
    ALERT["Alert Manager\nwebhooks"]
    DB[("SQLite DB")]

    DASH -->|reads| DB
    MGR -->|spawns| ORCH
    DB -->|"session context"| ORCH
    ORCH -->|prompt + MCP config| BE
    BE -->|MCP tool calls| TOOLS
    SA -->|MCP tool calls| TOOLS
    VB --> BROKERS
    BROKERS -->|fills| VB
    WATCH & LD & DD -->|MCP calls| TOOLS
    WATCH -->|early wake| ORCH
    VB --> DB
    TOOLS -->|audit log| DB
    WATCH & LD & DD --> DB
    ORCH --> DB
    MGR -->|triggers| OPS
    OPS -->|reads + writes findings| DB
    OPS -->|alerts| ALERT
    RISK -->|circuit breaker| ALERT
```

The MCP server is the stable contract: harnesses are swappable. Each cycle gets a bearer token that resolves per-request context (strategy, risk limits, market types). No global run state.

Every cycle, agent tool call, reasoning summary, and order is persisted: the dashboard, dream agents, and ops monitor all read from this same audit record. Saving a record never blocks the call it records: a failed save is logged, and for an order the broker accepted it also alerts the operator. That order gets its row back from the broker at the next full reconcile that covers its session (a session with no position or working order is covered only when a cycle starts), but the exit orders attached to a bracket, OTO or OCO don't: a fill on one shows as drift. Printer doesn't record what an agent's shell sends over the network or the pages a provider's built-in web search reads. On Claude, it records the query and the full result the tool returns. On the OpenAI harnesses, it records only the query and the fact that the search ran.

### Agent Harnesses

A **harness** is the pluggable runtime that drives each cycle. The orchestrator hands it a prompt and MCP config; the harness runs the model, lets it call MCP tools, and returns structured output (what it did, what's next, how long to sleep). Swapping harnesses changes the model and its tool-calling style without touching strategies or the MCP contract.

Available harnesses:
- `claude_agent_sdk`: Anthropic's Claude Agent SDK (bundles its own runtime)
- `codex`: OpenAI's Codex CLI
- `custom_openai`: Printer's own agent loop on OpenAI's Responses API (or any endpoint that implements it), signed with a ChatGPT plan sign-in or an API key (`CUSTOM_OPENAI__AUTH_MODE`). The sign-in lives in the server process, renewed there and shared by every run; a plan usage limit pauses every GPT request for 5 minutes, doubling to 60 while it holds.
- `scripted`: Python class for rule-based / quantitative strategies (no LLM except through the `run_agent` tool)
- `noop`: Stub harness for testing

### Broker Adapters

A **broker adapter** translates MCP trading tools (`place_stock_order`, `get_stock_quote`, etc.) into broker-specific API calls. Each adapter implements one or more capability protocols (`StockBroker`, `CryptoBroker`, `PredictionBroker`) and handles transport, fee math, and broker-specific quirks exposed to the agent. Strategies declare which markets they need via the `markets:` field.

Supported brokers:
- **Alpaca**: stocks, crypto, options
- **Kalshi**: prediction markets

### Agent Philosophy

The system is designed around a simple principle: give the agent the information it needs, set hard constraints, and let it think. Each cycle, the orchestrator injects full context (previous output, positions, account state, market data, notes), and the agent decides what to do with it. Strategies are written as narratives and principles ("you are a dip-buying specialist, here's what to think about") rather than step-by-step procedures. The agent decides what to research, what to trade, when to act, and when to sleep. Risk management is the only hard guardrail on what it trades. Everything else is the agent's judgment.

### Accuracy: what's verified vs estimated

- **Cost figures:** cost numbers in the dashboard, logs, and DB are token-based estimates at list API prices, not billed amounts. The `codex` harness signs in with a ChatGPT subscription (Plus/Pro), `custom_openai` with a ChatGPT plan, and `claude_agent_sdk` with an Anthropic API key when one is configured, otherwise a Claude subscription token or, from source with neither, the machine's own Claude Code login; on a subscription the real limit is its usage quota. With an Anthropic API key configured, every Claude run bills that key, and with `CUSTOM_OPENAI__AUTH_MODE=api_key` every `custom_openai` run bills its key (marked billed in the dashboard).
- **Verified:** position quantities, summed across sessions for each symbol, against the broker on every full reconcile pass (every five minutes); the internal ledger replay-checked against the fill/settlement/dividend journals on the same passes (divergence alerts); crypto sell fees, charged in dollars, trued to broker actuals; cash dividends and fund distributions credited from the broker's payment records to the sessions that held the shares at the record date (a share count the books don't match alerts; cash for shares no session held stays unowned).
- **Estimated:** equity and options fees (the broker reports only daily aggregates); crypto buy fees, which the broker takes in the coin, booked at the taker rate, so a resting limit buy, which it charges the lower maker rate, leaves the difference in the account outside every book; LLM costs (the Claude CLI reports a list-price cost; for `custom_openai` and Codex CLI runs Printer prices the reported token counts from its own list-price table, and a model missing from it gets no estimate).
- **Not checked:** snapshots can be partially price-stale during quote outages (the drawdown breaker reads them); account equity vs the summed virtual books; how an option left the account: one past expiry that the broker no longer holds is booked as expired at intrinsic value at the underlying's expiry-day close, whatever happened to it (a broker sale on expiry day, an early assignment), and shares an exercise or assignment delivers belong to no session (they alert as drift); the benchmark's dividends: alpha (a session's return minus the benchmark's on the same capital, however much of it the session had invested) compares a total return, dividends included, with the benchmark's price return, so it reads high by roughly the benchmark's dividend yield (about 1% a year for SPY).

## Docker deployments: workspaces and sandbox

Running in Docker gives the agent full code execution (Bash, Write, Edit) inside a sandboxed container with read-only source code. The MCP server's risk checks still gate every order.

Each session runs against its own persistent workspace directory (under the Printer state dir). Files the agent writes, scripts it builds, generated helper code: all persist across cycles inside that workspace. A script the agent saves as `on_cycle_start.py` there runs automatically at each cycle start with read-only tool access, and its stdout is injected into the cycle prompt: self-authored context (screens, indicators) present every wake. On a fresh container (`docker compose down -v`) the workspaces go too. Each session's agents also get a HOME of their own in the container layer, with `$TMPDIR` inside it for scratch files: agents can't write `/tmp`, and a redeploy starts the HOMEs fresh.

Agents run as the server's `printer` user, so secrets stay out of their reach: compose mounts the host `.env` read-only at `/etc/printer/env` (root-only), and the root entrypoint hands it to the server over a pipe (its docstring explains why). No broker key or operator credential sits in any process environment; model tokens and per-run MCP tokens go to the agent processes that use them. PDFs, Office documents, images and fetched web pages are parsed in a worker process with no credentials, never in the server. The server and agents hold no Linux capabilities and run with `no-new-privileges`.

Every agent process (the CLI with its shells and subagents, the custom harness's shell, the cycle hook and watch script, role runs), the document worker and the Playwright driver start through a Landlock shim, confined to their row in `src/printer/support/sandbox.py`. A session's agents write only its workspace and HOME, and a role run writes its own run workspace and reads the session's; none reach the database, logs, stored credentials, backups, other sessions' files, `/tmp`, or another process's environment or memory. The ops monitor's row adds reads of the database, logs and every workspace. The startup log says `agent_sandbox confined=True`; dev confines nothing. What a confined process can still do: kill, stop, renice or `prlimit` the server or a sibling (a kill restarts the container, and sessions resume); share `/dev/shm`; read its own run's credentials (its MCP bearer, its Claude subscription token or the Anthropic API key when one is set, a codex run's copy of the Codex login), with egress open; read other processes' command lines; and change any file's mode or timestamps, which Landlock has no right for, so a `chmod 000` of the database outlives a restart until an operator restores the mode. Confined agents can also read and write the terminal of an operator's interactive `docker compose exec -u printer` shell while it is open, which is why operators use `exec -T`.

## Scripted strategies

For rule-based or quantitative trading, set `harness: scripted` and point `script_class` at a Python class. Scripts call MCP tools through the same path as LLM agents: risk checks and audit logging apply unchanged.

## Strategy overrides

Strategies can override most global defaults: model, effort, risk limits, and the supporting roles (the watcher, advisor, and dream agents) can each have their own model and effort. Only explicitly-set fields override; the rest fall through to global defaults, then to hardcoded fallbacks. So a strategy that wants its watcher on a cheaper model can set just that, without touching anything else. The screening agent runs on the deep dreamer's harness unless its own harness is set.
