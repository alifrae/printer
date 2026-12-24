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
- **Test a commit:** push it, then start the Jenkins job `printer-ci` with its full id as
  `COMMIT_SHA`. It runs every check of `uv run s check` on this machine (`printer-ci.groovy` is
  the job's definition). Tests that failed run once more at the end, alone, because the
  machine is shared and some tests hold a time limit.
- **Operator commands:** `install -m 0755 deploy/paper/printerctl ~/.local/bin/`.

## Open the dashboard without typing a password

On a trusted laptop with the Printer checkout, its locked dependencies, Google Chrome,
Tailscale, and SSH access to the paper host as the owner of the protected configuration:

    uv run --locked python deploy/paper/open-dashboard.py user@paper-host

The helper finds the single private HTTPS Tailscale Serve route to the paper dashboard.
Over SSH, it exchanges the protected API credential for a signed session cookie using
the existing dashboard authentication endpoint. It never writes the credential or
cookie to a file, prints it locally, or changes the server. It opens a separate,
temporary Chrome window; close it to discard the local browser session. Use
`--channel chromium` if Playwright's Chromium is installed instead.

Keep the application password and API token configured. Container agents can reach
the dashboard, so making the server itself passwordless would give them operator
access. The helper refuses a Funnel route and needs no server restart or new public port.
It is intended for a trusted operator laptop, not for autonomous agents.

## Research

`research-desk` (Claude) and `research-desk-chatgpt` (ChatGPT plan) look for ideas on their
own, about once a day and whenever a verdict arrives, with a shell, the web and Quantlab's data. They can't trade, and they
can't judge themselves. `lab.py judge`, run by cron every 15 minutes on the host, takes what
they submit to Quantlab's referee, logs the verdict and sends it back. Its rules are in
Quantlab: `research/stock/LAB.md` for the authors, `referee.py` for costs and pass marks.

`news-forecast-v2` rates stocks from the news each trading day and can't trade. It is scored
from the 2026-12-28 session, at 60 and at 130 forecast days only.

**SEC filings.** `sec-gateway` is the only way from here to the SEC, for the agents and for
Quantlab's scripts (`research/stock/sec.py`). It sends your contact, keeps to four requests a
second for everybody together, stores each filing, and stops by itself when the SEC refuses.
Without a contact it sends nothing. Set it with one line, a name and an address you read:

    echo "Name name@domain" > /var/lib/printer-paper-config/sec/contact

It works from the next request on. `printerlab` shows whether it is ready.

**What is enforced, and what is only asked.** Enforced: no order tools, no direct connection to
the SEC, one honest name for Printer's own fetching with no second try in a browser after a
refusal, the referee and the prices from 2020 on out of reach. Found within 15 minutes: a
command that poses as a browser or names a contact address; that researcher's submissions wait
until you delete its entry in Quantlab's `data/lab-disguises.json`. Only asked: not to fetch the
held-back 2018 to 2022 prices elsewhere.

How an idea gets to paper trading:

1. A rule a program can apply passes on 2016 to 2019, then once on 2020 to 2022. An idea that
   needs an AI's judgement skips this: it remembers those years.
2. It passes a forward test, on notes saved before the market opened.
3. A person writes a paper strategy for it and starts it. Nothing automatic does this step.

**See how it stands:** `printerlab` shows sessions, portfolio against its index, trades, every
verdict, the forward tests and subscription use. The dashboard is at `127.0.0.1:8097`.

    ln -s "$PWD/deploy/paper/lab.py" ~/.local/bin/printerlab
    crontab -e   # */15 * * * * PATH=$HOME/.local/bin:/usr/bin:/bin nice printerlab judge >> $HOME/lab.log 2>&1

`QUANTLAB` names Quantlab's checkout, by default beside this one.

**Models:** Haiku watches prices, Sonnet runs the daily portfolio check, and Opus does the
rare work that needs judgement (research, the news ratings, the weekly review). When the
Claude plan is at its limit, `paper-etf` and `research-desk` run that cycle on the ChatGPT
plan and try Claude again at the next one. `news-forecast-v2` waits instead, so that one
model makes every rating.

**Optional data keys** (`FRED_API_KEY`, free, adds rates, inflation and jobs to every
prompt; `FMP_API_KEY` adds the earnings calendar and insider trades): append the line to
the env file yourself, then `docker restart printer-paper`. Append, don't replace the
file: the container holds on to the one it started with.
