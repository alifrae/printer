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
Printer, and a person approves it before it gets a paper strategy. The `-chatgpt` variants
run the same mandates on the ChatGPT plan; nothing switches provider on its own.

`news-forecast` writes ten predictions a trading day from the news and can't trade.
`deploy/paper/score-forecasts.py` scores them; its docstring holds the rules, fixed before
the first forecast.

**Optional data keys** (`FRED_API_KEY`, free, adds rates, inflation and jobs to every
prompt; `FMP_API_KEY` adds the earnings calendar and insider trades): append the line to
the env file yourself, then `docker restart printer-paper`. Append, don't replace the
file: the container holds on to the one it started with.
