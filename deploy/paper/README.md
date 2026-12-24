# Paper-only deployment

Paper trading only, subscription sign-ins only, long only, at most EUR 2,000 (fixed at
1 EUR = 1.0707 USD) across every session. Secrets live in
`/var/lib/printer-paper-config/.env` (mode 600), whose values override `compose.paper.yml`.

- **New strategy:** add a file under `strategies/`, commit it, `printerctl start <name>`.
- **Edited strategy:** Printer keeps the file it first loaded, so run
  `docker restart printer-paper`. Sessions resume with their positions and wake times.
- **New code:** test it, then
  `git archive <sha> | docker build --build-arg BUILD_SHA=<sha> -t printer-paper:<tag> -`
  and `deploy/paper/deploy.sh <tag>`. An older tag rolls back.
- **Operator commands:** `install -m 0755 deploy/paper/printerctl ~/.local/bin/`.

`research-desk` writes ideas as notes and can't trade. An idea is backtested outside
Printer, and a person approves it before it gets a paper strategy. 
**Models:** Haiku watches prices, Sonnet runs the daily portfolio check, and Opus does the
rare work that needs judgement (the news forecast, new ideas, the weekly review). When the
Claude plan is at its limit, `paper-etf` and `research-desk` run that cycle on the ChatGPT
plan and try Claude again at the next one. `news-forecast` waits instead, so that one model
makes every forecast. The `-chatgpt` variants run a mandate on the ChatGPT plan throughout.

`news-forecast` writes ten predictions a trading day from the news and can't trade.
`deploy/paper/score-forecasts.py` scores them; its docstring holds the rules, fixed before
the first forecast.

**Optional data keys** (`FRED_API_KEY`, free, adds rates, inflation and jobs to every
prompt; `FMP_API_KEY` adds the earnings calendar and insider trades): append the line to
the env file yourself, then `docker restart printer-paper`. Append, don't replace the
file: the container holds on to the one it started with.
