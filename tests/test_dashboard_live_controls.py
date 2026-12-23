"""Every control that needs the server once a page has loaded carries data-live.

base.html states the convention. This test opens up to five demo pages of each
kind in Chrome, uses each control outside data-live, and holds every page to three
rules:

- a request attribute that writes (hx-post, hx-put, hx-patch, hx-delete), and an
  hx-get on a control (a link, button, input, select, textarea or form), sits on or
  inside an element carrying data-live; an hx-get anywhere else is content the page
  loads by itself;
- so does every form: a form submits to the server;
- using a control outside data-live (a click, a tick, a changed value) asks the
  server only for content one of the page's own hx-get regions names, or for chart
  data, and never navigates.

It can't see controls the demo never renders (a running cycle's stream, a
password's Logout, a real instance's strategy list), handlers on other events (keys,
hover, timers), or what data-live marks that isn't a control (the update stamp, the
polling script). Skips where Chrome can't launch, as the other browser tests do.
"""

import asyncio
import re
import time
from collections import Counter
from urllib.parse import urlsplit

import pytest
from playwright.async_api import BrowserContext, Error, Request, async_playwright

from printer.demo.server import create_demo_app
from printer.mcp.serve import serving
from tests.conftest import SeededDemo
from tests.helpers import loopback_socket

# The charts read their data by range, which a copy of the page can ship in full.
_CHART_DATA = "/api/equity/"
_WORKERS = 4
# Pages of one kind differ by what their record holds: a session its markets, a
# watcher its checks, a cycle its orders.
_PER_KIND = 5
# A path segment naming a record rather than a kind of page.
_RECORD_ID = re.compile(r"^[0-9a-f]{8,}$")

_UNMARKED = """() => [...document.querySelectorAll(
    '[hx-post], [hx-put], [hx-patch], [hx-delete], form, ' +
    ':is(a, button, input, select, textarea)[hx-get]'
)].filter(el => !el.closest('[data-live]')).map(el => el.outerHTML.slice(0, 200))"""

_CONTENT = """() => [...document.querySelectorAll(
    '[hx-get]:not(a, button, input, select, textarea, form)'
)].filter(el => !el.closest('[data-live]'))
    .map(el => new URL(el.getAttribute('hx-get'), location.href).href)"""

# Uses each control outside data-live once: clicks buttons, summaries, labels, radios,
# boxes and anything with an inline click handler, and changes selects and fields.
# Returns how many it used, so the caller repeats until a pass reveals nothing new.
_USE_CONTROLS = """() => {
    let used = 0;
    const controls = document.querySelectorAll('button, summary, label[for], ' +
        'input:not([type=hidden]), select, textarea, [onclick], [onchange], [oninput]');
    for (const el of controls) {
        if (el._used || el.disabled || !el.isConnected || el.closest('[data-live]')) continue;
        el._used = true;
        used++;
        if (el.matches('select')) {
            el.selectedIndex = (el.selectedIndex + 1) % Math.max(el.options.length, 1);
            el.dispatchEvent(new Event('change', {bubbles: true}));
        } else if (el.matches('textarea, input:not([type=checkbox], [type=radio])')) {
            el.dispatchEvent(new Event('input', {bubbles: true}));
            el.dispatchEvent(new Event('change', {bubbles: true}));
        } else {
            el.click();
        }
    }
    return used;
}"""

_LINKS = """() => [...document.querySelectorAll('a[href^="/"]')]
    .map(a => a.getAttribute('href').split('#')[0]).filter(h => h && !h.includes('?'))"""


def _kind(path: str) -> str:
    return "/".join("*" if _RECORD_ID.match(part) else part for part in path.split("/"))


async def _quiet(inflight: set[Request]) -> None:
    """Until no request has been in flight for half a second: a debounced chart
    fetch starts 300 ms after its click."""
    deadline = time.monotonic() + 30
    still = 0.0
    while still < 0.5 and time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        still = 0.0 if inflight else still + 0.1


async def _check(context: BrowserContext, base: str, path: str) -> tuple[list[str], list[str]]:
    """What breaks the rules on *path* once each control outside data-live has been
    used, and the local links it holds."""
    page = await context.new_page()
    inflight: set[Request] = set()
    asked: list[Request] = []

    def sent(r: Request) -> None:
        asked.append(r)
        if r.resource_type != "eventsource":  # a stream stays open
            inflight.add(r)

    page.on("request", sent)
    page.on("requestfinished", inflight.discard)
    page.on("requestfailed", inflight.discard)
    try:
        await page.goto(base + path)
        await _quiet(inflight)
        content: set[str] = set()
        asked.clear()
        for _ in range(5):
            content |= set(await page.evaluate(_CONTENT))
            if page.url != base + path or not await page.evaluate(_USE_CONTROLS):
                break
            await _quiet(inflight)
        problems = [f"{path}: unmarked {html}" for html in await page.evaluate(_UNMARKED)]
        links: list[str] = await page.evaluate(_LINKS)
    finally:
        await page.close()
    for r in asked:
        known = urlsplit(r.url).path.startswith(_CHART_DATA) or r.url in content
        if r.is_navigation_request() or r.method != "GET" or not known:
            problems.append(f"{path}: a control outside data-live sent {r.method} {r.url}")
        if r.is_navigation_request():
            break  # the rest is the next page loading
    return problems, links


async def test_every_control_that_needs_the_server_is_marked_live(seeded_demo: SeededDemo):
    sock, port = loopback_socket()
    base = f"http://127.0.0.1:{port}"
    queue: asyncio.Queue[str] = asyncio.Queue()
    seen: set[str] = set()
    kinds: Counter[str] = Counter()
    checked: set[str] = set()
    problems: list[str] = []

    def offer(path: str) -> None:
        if path not in seen and kinds[_kind(path)] < _PER_KIND:
            seen.add(path)
            kinds[_kind(path)] += 1
            queue.put_nowait(path)

    async def worker(context: BrowserContext) -> None:
        while True:
            path = await queue.get()
            try:
                head = await context.request.get(base + path)
                if head.headers.get("content-type", "").startswith("text/html"):
                    found, links = await _check(context, base, path)
                    checked.add(_kind(path))
                    problems.extend(found)
                    for link in links:
                        offer(link)
            except Exception as exc:  # every page's failure, not just the first
                problems.append(f"{path}: {exc!r}")
            finally:
                queue.task_done()

    app = create_demo_app(seeded_demo.files, port=port)
    async with serving(app, sock), async_playwright() as pw:
        try:
            browser = await pw.chromium.launch(channel="chrome")
        except Error as exc:
            pytest.skip(f"Chrome can't launch here: {exc.message.splitlines()[0]}")
        try:
            context = await browser.new_context(viewport={"width": 1512, "height": 945})
            offer("/")
            workers = [asyncio.create_task(worker(context)) for _ in range(_WORKERS)]
            await queue.join()
            for w in workers:
                w.cancel()
        finally:
            await browser.close()
    kinds_seen = {
        "/",
        "/ops",
        "/logs",
        "/sessions/*",
        "/cycles/*",
        "/dreams/*",
        "/watcher-checks/*",
    }
    assert kinds_seen <= checked, checked
    assert problems == [], "\n".join(problems)
