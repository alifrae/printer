# Writing a strategy

A strategy is one YAML file under `strategies/`. [strategies.md](strategies.md) lists every field, and `.env.example` lists instance settings.

## The file

```yaml
name: my-portfolio            # the file's name: strategies/my-portfolio.yml
description: A small, slow portfolio of broad ETFs
markets: [stocks]
harness: claude_agent_sdk
effort: medium                # unset: the instance default
capital_allocation: 1000      # dollars this session may use
risk:                         # checked on every order
  allowed_symbols: [VTI, VXUS, BND, SGOV, GLD]
  max_position_value_pct: 40
strategy: |                   # the mandate, in the agent's prompt every cycle
  You manage a small, diversified portfolio of broad ETFs for the long run...
```

To write your own, copy a file from `strategies/examples/` to a new name and set its `name:` line to that name without `.yml`. Printer refuses a file whose `name` doesn't match its filename exactly, including case. A name can only use letters, digits, `-` and `_`, and must start with a letter or digit. Start from `example-etf-portfolio-custom-openai.yml`, which runs on a ChatGPT plan or an OpenAI API key, or from `example-etf-portfolio.yml` for the same strategy on Claude.

Printer reads a strategy file once. If you edit a file Printer has already loaded, restart Printer (in Docker, rebuild the image). Sessions resume with the new text.

## The mandate

The mandate tells the agent its job: what it trades, what it looks for, how to think about size and exits, and how often to look. Write it as you would brief a capable trader.

- **Describe the job and how to make decisions.** If you give an agent a list of steps, it follows them literally and stops using its judgment. A long list of rules freezes it, because each rule is one more reason to pass on a trade. Tell it what to do rather than what to avoid.
- **Put hard limits in `risk`.** The mandate is advice. Printer enforces the limits on every order.
- **Keep it short.** Every word is in the prompt on every cycle. When the agent does something you don't want, change the sentence behind it instead of adding rules. For a one-off, send a message with `uv run printer ctl msg my-portfolio "..."`.
- **Leave out return targets.** A target pushes an agent to take more risk to reach it.

Printer already tells every agent how its notes, tools and sleep work. The Prompt tab of any cycle shows the whole prompt, including your mandate.

## Allocation and limits

`capital_allocation` is the money the session may use, and live trading requires one. Sessions share the broker account, so keep the total allocation of the sessions you run within what the account holds.

Printer only checks the limits you set. Pick the few that express the strategy, such as a symbol list or a cap on any one position. Prefer the `_pct` forms. Printer measures them against the allocation plus realized profit or loss, so they still fit when the allocation changes. If you set an allocation without an exposure limit, the allocation caps exposure.

## Cost

To figure out what a session costs, multiply the cost of a cycle by how often the agent wakes up. Then add the agents that run around it: the memory update after each cycle, watchers and the occasional review.

- **Cadence** is the agent's choice each cycle, up to a week. Set it in the mandate: say how often the strategy needs a look and when a watcher should wake the agent early. `default_interval_seconds` only applies when the agent doesn't specify a wake time.
- **Model and effort** set what a cycle costs. Set `model` and `effort` for the trading agent and use `roles` for the agents around it. If you don't set them, each uses the instance default. Out of the box, a Claude trading agent runs Opus at `xhigh` effort.

What that comes to depends on how you pay:

- **On an API key,** you pay per token. As a guide from my instance, at list prices and the default effort, a cycle on Opus cost about $1 when things were quiet and $4 to $10 when the agent researched heavily. The average was $3 to $4 a cycle, and the agents around it added about 40%. On gpt-6.2-sol, in my sessions since 1 November 2026, a cycle cost about $0.40 when things were quiet and $1.50 when the agent researched heavily, and the average was about $0.90. `example-etf-portfolio`, which looks once a trading day at medium effort, comes to roughly $2 to $3 a trading day.
- **On a subscription,** each run counts toward the plan's usage limits. That includes runs by the agents around the trading agent. A busy session can use most of a plan.

[Background agents](#background-agents) below covers the ops monitor and the other agents that run in the background.

Each session's dashboard page shows what it has cost, estimated at list prices.

### Background agents

Background agents run alongside the trading agents and use model time too. I measured their costs over a week of my Claude sessions, and the rough figures below are relative to what the trading agents spent.

- **Light dream** (about +8%) updates a running memory after each cycle with what the agent learned. The agent reads it every cycle. Without light dream, the agent still carries forward its notes, its last report and any standing deep-dream review. It has no running memory, but its history stays searchable.
- **Deep dream** (about +18%) occasionally reviews the agent's recent cycles during long sleeps. Its findings stay in the prompt for up to a week. Without it, nothing reviews the agent's habits.
- **Ops monitor** costs about as much as one trading cycle a day for the whole instance. It reviews every session once a day for errors and odd behavior and files what it finds on the dashboard's Ops page. It skips days when no session was live. It runs on the sign-in you gave Printer, Claude first if you gave more than one. Set `MODELS__OPS__HARNESS` to choose. With no sign-in it doesn't run.

Set `LIGHT_DREAM_ENABLED=false`, `DREAMER_ENABLED=false` and `OPS_MONITOR_ENABLED=false` to turn them off. These settings take effect when Printer restarts. Even with the ops monitor off, you can run it with **Run Now** on the Ops page or `uv run printer ctl ops-run`. To keep a role but spend less, give it a cheaper model or lower its effort (`MODELS__<ROLE>__*` in `.env.example`).

There's no switch for the watcher that can wake a sleeping agent early, or for its advisor and optimizer. Together they added about 15% to what the trading agents spent that week, most of it for the advisor.

## Watchers

Before it sleeps, an agent can set a watcher: a small, cheap agent that checks conditions the trading agent wrote and wakes it early when one comes true. A mandate only needs to say what is worth waking for.

## Paper first

Printer trades on paper unless you switch the whole instance to live ([Going live](operations.md#going-live)). Run a new mandate on paper until what it does makes sense to you. Paper trading shows you how the agent behaves. It doesn't show you what the strategy would earn.

## Reading what it did

`uv run printer ctl session my-portfolio` prints a session's positions, orders and P&L. On the session's dashboard page, you'll find:

- Each cycle's Agent Log (the agent's reasoning and tool calls as they happened), Orders and Prompt
- The agent's Notes
- Dreams, where you can read reviews of the agent's recent cycles
- Risk, which shows the limits in force

The **Trades** tab has **Fills CSV** and **Trades CSV** downloads: the session's fills and its closed round trips. The **Activity** page has both for every session, with each row tagged by session and strategy.

## Scripted strategies

When a rule says exactly what to do, such as buying a fixed amount every week, a scripted strategy runs that rule as Python code each cycle in place of an agent. Set `harness: scripted` and point `script_class` at a Python class (`module.path:ClassName`) with an async `cycle` method. The strategy's `config` block goes to that class.

`example-dollar-cost-average.yml` and its class, `src/printer/scripted/dollar_cost_average.py`, show the four things most scripts need:

- typed tool calls through `ctx.tools`, which pass the same risk checks as an agent's orders;
- state kept across cycles with `ctx.save_state` and `ctx.load_state`, since a fresh instance runs each cycle;
- `config` validated when the strategy loads, so a bad value fails before the first cycle;
- a `CycleReport` whose `wake_at` sets when the next cycle runs.

A script can also hand a judgment call to a model with the `run_agent` tool, so the rules decide when and with what brief and the model does the judging. The run uses `MODELS__AGENT__HARNESS` if you set it, else the sign-in you gave Printer (Claude first if you gave more than one), with that harness's default model unless the script names one. It gets the script's tools unless the script names fewer, so any order it places passes the session's own risk checks, and it returns its text, or a payload checked against a JSON Schema the script supplies. Before each weekly buy, the class for `example-news-checked-buy.yml` (`src/printer/scripted/news_checked_buy.py`) gives a model the week's news, an empty tool list and a 60-second timeout, asks whether a named event happened, and buys unless the answer is a clear yes.

To write your own, copy an example's YAML file and its class, rename them, and point `script_class` at your class.
