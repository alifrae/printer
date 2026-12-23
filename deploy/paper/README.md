# Paper-only deployment

One instance, reachable on loopback (publish it on your private network), that can
only paper trade, signs in with model subscriptions only, and holds at most
EUR 2,000 (fixed at 1 EUR = 1.0707 USD) across every session, long only.

## Files

| File | What it does |
| --- | --- |
| `compose.paper.yml` | Overlay on `docker-compose.yml`: image, port, env file and policy settings |
| `paper-only-entrypoint.py` | Refuses to start outside paper mode, with any model API key, or without the capital cap |
| `printer-ci.groovy` | The Jenkins job: all checks, the image build and the confinement smoke test |
| `deploy.sh` | Backs up the database and recreates the container on a built image |
| `printerctl` | `printer ctl` against this instance, no password prompt |

## Env file

`/var/lib/printer-paper-config/.env`, mode 600: `TRADING_MODE=paper`, the Alpaca paper
keys, `PRINTER_PASSWORD`, `PRINTER_API_TOKEN` and `CLAUDE_CODE_OAUTH_TOKEN` (from
`claude setup-token`). Its values override the overlay's `environment`, so keep
policy settings out of it. The ChatGPT sign-in lives in the data volume
([how to renew it](../../docs/operations.md#signing-in-with-chatgpt-on-a-server)).

## Release

1. Test the commit: the test files it touches, or `printer-ci` for every check.
2. `git archive <sha> | docker build --build-arg BUILD_SHA=<sha> -t printer-paper:<sha7> -`
3. `sudo deploy/paper/deploy.sh <sha>`
4. `install -m 0755 deploy/paper/printerctl ~/.local/bin/printerctl`, then `printerctl status`.

## Sessions

| Strategy | Role | Orders |
| --- | --- | --- |
| `research-desk` | Forms hypotheses, keeps them as versioned notes | None |
| `paper-etf` | Forward paper test, broad ETFs | Paper |
| `paper-round-trip` | Execution qualification, no model | Paper |

`research-desk-chatgpt` and `paper-etf-chatgpt` run the same mandates on the ChatGPT
plan. Nothing switches provider on its own: stop the one session and start the other.
A Claude usage limit pauses the session with a growing cooldown, then resumes it.

## From idea to paper

1. **Hypothesis.** `research-desk` writes it as `hypothesis-<id>-v<n>`.
2. **Historical validation.** Deterministic backtest outside Printer, on point-in-time
   data with costs, slippage, an out-of-sample window and a passive benchmark. A
   model replaying history is not evidence: it may know the outcome.
3. **Approval.** A person turns the accepted version into a strategy file and commits
   it. That commit, and the image built from it, is the approval and the version.
4. **Forward paper test.** Compare with the benchmark on the session page.

`paper-round-trip` shows that orders, fills, exits and reconciliation work. It says
nothing about whether a strategy makes money.
