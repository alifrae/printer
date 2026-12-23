#!/usr/bin/env python3
"""Score the news-forecast session's predictions against market prices.

Run on the host: `deploy/paper/score-forecasts.py`. It reads the notes and daily bars
through the container and changes nothing.

Fixed before the first forecast:
- Each forecast note counts in the first version saved. Its first session is the first
  one that opens (09:30 New York) after that save.
- A prediction runs from that open to the close of the fifth session, against SPY,
  dividends included. Above 50 it says the stock wins, below 50 that it loses.
- Forecasts count from FIRST_DAY. The ones before were pilots of a thinner mandate.
- Skipped and counted: repeated tickers, lines past the tenth, no prices, and stocks
  under $10 or $20M a day over the 20 sessions before.
- Score: the return over SPY in the predicted direction, minus 0.2% for trading.
  Errors allow for overlapping days (Newey-West on daily means, 4 lags).
- After 40 forecast days: stop if the mean before costs is not above zero; t >= 3 after
  costs is an early pass. After 130: an edge needs a mean after costs above zero with
  t >= 2, and the stocks predicted to win must beat SPY after costs on their own, since
  the account can only buy. Otherwise the idea is dropped.
"""

import json
import re
import subprocess
import sys
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

CONTAINER = "printer-paper"
STRATEGY = "news-forecast"
NEW_YORK = ZoneInfo("America/New_York")
FIRST_DAY = "2026-12-28"
HOLD, COST, FIRST_LOOK, FINAL_LOOK = 5, 0.002, 40, 130
LINE = re.compile(r"^\W*([A-Z][A-Z.]{0,6})\W*\|\s*(\d{1,2})\s*%?\s*\|")

NOTES = """
import json, sqlite3, sys
db = sqlite3.connect("file:/home/printer/.printer/printer.db?mode=ro", uri=True)
mine = "session_id IN (SELECT id FROM sessions WHERE strategy_name = ?) AND key LIKE 'forecast-%'"
rows = db.execute(
    f"SELECT session_id || key, content, updated_at FROM notes WHERE {mine} UNION ALL "
    f"SELECT session_id || key, content, updated_at FROM notes_history WHERE {mine}",
    (sys.argv[1], sys.argv[1]),
)
print(json.dumps(rows.fetchall()))
"""

BARS = """
import json, sys, urllib.parse, urllib.request
from dotenv import dotenv_values
env = dotenv_values("/etc/printer/env")
headers = {
    "APCA-API-KEY-ID": env["ALPACA_API_KEY"],
    "APCA-API-SECRET-KEY": env["ALPACA_SECRET_KEY"],
}
symbols, start, end = json.loads(sys.argv[1])
out = {}
for adjustment in ("raw", "all"):
    for i in range(0, len(symbols), 100):
        token = None
        while True:
            query = {"symbols": ",".join(symbols[i:i + 100]), "timeframe": "1Day", "start": start,
                     "end": end, "adjustment": adjustment, "feed": "sip", "limit": 10000}
            if token:
                query["page_token"] = token
            url = "https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(query)
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                page = json.load(response)
            for symbol, bars in (page.get("bars") or {}).items():
                for b in bars:
                    day = out.setdefault(symbol, {}).setdefault(b["t"][:10], {})
                    day[adjustment] = [b["o"], b["c"], b["v"]]
            token = page.get("next_page_token")
            if not token:
                break
print(json.dumps(out))
"""

Bars = dict[str, dict[str, dict[str, list[float]]]]


def parse(content: str) -> list[tuple[str, int]]:
    """The (ticker, probability) pairs of one note; a later repeat of a ticker is dropped."""
    found: dict[str, int] = {}
    for line in content.splitlines():
        if (match := LINE.match(line)) and int(match[2]) not in (0, 50):
            found.setdefault(match[1], int(match[2]))
    return list(found.items())[:10]


def first_versions(rows: list[list[str]]) -> list[tuple[datetime, str]]:
    """Each note's earliest saved version, oldest first."""
    first: dict[str, tuple[datetime, str]] = {}
    for key, content, saved in rows:
        version = (datetime.fromisoformat(saved), content)
        first[key] = min(first.get(key, version), version)
    return sorted(first.values())


def score(notes: list[tuple[datetime, str]], bars: Bars, today: str) -> dict[str, Any]:
    """Every finished prediction, plus counts of the open and skipped ones."""
    days = sorted(d for d in bars["SPY"] if d < today)
    opens = [datetime.combine(datetime.fromisoformat(d), time(9, 30), NEW_YORK) for d in days]
    done: list[dict[str, Any]] = []
    waiting = skipped = 0
    scored_days: set[str] = set()
    for saved, content in notes:
        at = next((i for i, moment in enumerate(opens) if moment > saved), None)
        if at is not None and days[at] < FIRST_DAY:
            continue
        picks = parse(content)
        if at is None or at + HOLD > len(days):
            waiting += len(picks)
            continue
        if days[at] in scored_days:
            skipped += len(picks)
            continue
        scored_days.add(days[at])
        first, last, before = days[at], days[at + HOLD - 1], days[max(0, at - 20) : at]
        spy = bars["SPY"][last]["all"][1] / bars["SPY"][first]["all"][0] - 1
        for symbol, probability in picks:
            own = bars.get(symbol, {})
            if len(before) < 20 or any(d not in own for d in [*before, first]):
                skipped += 1
                continue
            dollars = sum(own[d]["raw"][1] * own[d]["raw"][2] for d in before) / len(before)
            if own[before[-1]]["raw"][1] < 10 or dollars < 20e6:
                skipped += 1
                continue
            held = [d for d in days[at : at + HOLD] if d in own]
            excess = own[held[-1]]["all"][1] / own[first]["all"][0] - 1 - spy
            side = 1 if probability > 50 else -1
            done.append({"day": first, "symbol": symbol, "p": probability, "side": side,
                         "excess": excess, "gross": side * excess})  # fmt: skip
    return {"done": done, "waiting": waiting, "skipped": skipped}


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def t_value(daily: list[float], lags: int = HOLD - 1) -> float | None:
    """Newey-West t of the mean; None below ten days."""
    n = len(daily)
    if n < 10:
        return None
    e = [x - mean(daily) for x in daily]
    variance = sum(x * x for x in e) / n
    for lag in range(1, lags + 1):
        overlap = sum(a * b for a, b in zip(e[lag:], e[:-lag], strict=True)) / n
        variance += 2 * (1 - lag / (lags + 1)) * overlap
    return mean(daily) / (variance / n) ** 0.5 if variance > 0 else None


def verdict(days: int, gross: float, net: float, t: float | None, winners_net: float) -> str:
    strong = t is not None and net > 0 and winners_net > 0
    if days < FIRST_LOOK:
        return f"too early: {days} of {FIRST_LOOK} forecast days"
    if strong and t is not None and t >= (3 if days < FINAL_LOOK else 2):
        return "EDGE"
    if gross <= 0 or days >= FINAL_LOOK:
        return "DROP"
    return f"continue: {days} of {FINAL_LOOK} forecast days"


def report(result: dict[str, Any]) -> str:
    done = result["done"]
    tail = f"{result['waiting']} still running, {result['skipped']} skipped"
    if not done:
        return f"No finished predictions yet; {tail}."
    by_day: dict[str, list[float]] = {}
    for x in done:
        by_day.setdefault(x["day"], []).append(x["gross"] - COST)
    daily = [mean(v) for _, v in sorted(by_day.items())]
    winners = [x["excess"] - COST for x in done if x["side"] > 0]
    gross, net, t = mean([x["gross"] for x in done]), mean(daily), t_value(daily)
    winners_net = mean(winners) if winners else 0.0
    brier = mean([(x["p"] / 100 - (x["excess"] > 0)) ** 2 for x in done])
    return "\n".join([
        f"{len(done)} finished predictions on {len(daily)} days; {tail}",
        f"right:                    {mean([float(x['gross'] > 0) for x in done]):.1%}",
        f"mean before costs:        {gross:+.2%}",
        f"mean after costs:         {net:+.2%}  (t {'n/a' if t is None else f'{t:.2f}'})",
        f"predicted winners only:   {winners_net:+.2%} after costs, {len(winners)} predictions",
        f"Brier score:              {brier:.3f}  (0.250 is guessing)",
        f"verdict:                  {verdict(len(daily), gross, net, t, winners_net)}",
    ])  # fmt: skip


def inside(user: str, code: str, argument: str) -> Any:
    command = ["docker", "exec", "-i", "-u", user, CONTAINER, "python3", "-I", "-", argument]
    out = subprocess.run(command, input=code, capture_output=True, text=True, check=False)
    if out.returncode:
        sys.exit(out.stderr.strip().splitlines()[-1])
    return json.loads(out.stdout)


def main() -> None:
    notes = first_versions(inside("printer", NOTES, STRATEGY))
    if not notes:
        sys.stdout.write("No forecasts saved yet.\n")
        return
    symbols = sorted({s for _, content in notes for s, _ in parse(content)} | {"SPY"})
    start = datetime.fromtimestamp(notes[0][0].timestamp() - 45 * 86400, UTC).date()
    today = datetime.now(NEW_YORK).date()
    # The free data plan refuses a range that reaches into the last 15 minutes.
    bars = inside("root", BARS, json.dumps([symbols, str(start), str(today - timedelta(days=1))]))
    sys.stdout.write(report(score(notes, bars, str(today))) + "\n")


if __name__ == "__main__":
    main()
