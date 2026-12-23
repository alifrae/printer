"""Freeze a running ``printer demo`` into a static site that any subpath can serve.

    uv run s demo_snapshot site/printer --from http://127.0.0.1:8080   # build it
    uv run s demo_snapshot site/printer --check   # serve it at /printer/ and check it

The build crawls the demo from / by following links. On each page, with the page's own
requests held off, it loads every region the page loads by itself (each hx-get outside
data-live, a paged one at its largest page), then saves the page with htmx's attributes
stripped, so nothing asks the server again; everything marked data-live switched off (a
control disabled, a script removed, anything else hidden); links made relative; and a
banner. Charts read their data, saved per range, through SHIM.

Beside data-live and htmx's attributes, it knows the dashboard's paging parameter
(per_page), its chart API (paths, ranges and compare shape: SHIM, save_charts), that
sessions live at /sessions/<id>, and what START_HERE looks for.
"""

import argparse
import asyncio
import functools
import mimetypes
import re
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from playwright.async_api import Page, Request, async_playwright

REPO = "https://github.com/Naton1/printer"
RANGES = ("1D", "1W", "1M", "all")
# The banner's "start here": the one page under this path holding this text, the stock
# trader's cycle where the risk manager refuses an order.
START_HERE = ("/cycles/", "max_position_value")
WORKERS = 6
OFF = "This needs Printer to be running, so it's disabled in this snapshot."
BANNER = (
    "Printer runs LLM agents that use risk-checked tools to trade stocks, options, crypto, "
    "and prediction markets. This is a static snapshot of the demo dashboard (captured "
    '{captured}), so nothing here is live. <a href="{root}@start@">Start here</a> to see a '
    "cycle where the risk manager refuses an order, or take a look at "
    f'<a href="{REPO}">the code on GitHub</a>.'
)
STYLE = """.snapshot-banner { margin: .75rem 0; padding: .5rem .75rem; font-size: .85rem;
  border: 1px solid var(--pico-muted-border-color); border-radius: 6px; }
[data-live]:is(a, button, input, select, textarea), [data-live] :is(a, button, input,
  select, textarea) { opacity: .5; cursor: not-allowed; pointer-events: auto; }"""

# While the build has a page open, the page's own htmx requests are cancelled and only
# LOAD's go out: a region's delayed first load would otherwise swap its first view back
# over what LOAD loaded into it.
QUIET = "document.addEventListener('htmx:beforeRequest', e => window.loading || e.preventDefault())"

# Loads, until none is left, each region the page loads by itself, a paged one at its
# largest page. htmx takes the target and swap from the region, as its own trigger would,
# and fires htmx:beforeRequest before this call returns, while window.loading is set.
LOAD = r"""async () => {
    const asked = new Set();
    for (let round = 0; round < 10; round++) {
        const todo = [];
        for (const el of document.querySelectorAll(
                '[hx-get]:not(a, button, input, select, textarea, form)')) {
            const url = new URL(el.getAttribute('hx-get'), location.href);
            if (url.searchParams.has('per_page')) {
                url.searchParams.set('per_page', '1000000');
                url.searchParams.set('page', '1');
            }
            if (el.closest('[data-live]') || asked.has(url.href)) continue;
            asked.add(url.href);
            window.loading = true;
            todo.push(htmx.ajax('GET', url.href, {source: el}));
            window.loading = false;
        }
        if (!todo.length) return;
        await Promise.all(todo);
    }
    throw new Error('its regions kept asking for new content');
}"""
SETTLED = "() => !document.querySelector('.htmx-request, .htmx-swapping, .htmx-settling')"

# Every same-site URL the page refers to, outside what data-live switches off.
REFS = r"""() => [...document.querySelectorAll('[href], [src]')]
    .filter(el => !el.closest('[data-live]'))
    .map(el => new URL(el.getAttribute('href') ?? el.getAttribute('src'), location.href))
    .filter(u => u.origin === location.origin).map(u => u.pathname + u.search)"""

# Turns the settled page into a static one and returns its HTML.
FREEZE = r"""({root, files, off, banner, style}) => {
    for (const el of document.querySelectorAll('*'))
        for (const name of el.getAttributeNames())
            if (/^(hx|sse)-/.test(name)) el.removeAttribute(name);
    const control = 'a[href], button, input, select, textarea';
    for (const el of document.querySelectorAll('[data-live]')) {
        const controls = [el, ...el.querySelectorAll(control)].filter(c => c.matches(control));
        if (!controls.length) el.matches('script') ? el.remove() : (el.hidden = true);
        else el.title = off;
        for (const c of controls) c.matches('a') ? c.removeAttribute('href') : (c.disabled = true);
    }
    // A page becomes its folder, a file its saved name, each relative to this page.
    for (const el of document.querySelectorAll('[href], [src]')) {
        const attr = el.hasAttribute('href') ? 'href' : 'src';
        const url = new URL(el.getAttribute(attr), location.href);
        if (url.origin !== location.origin) continue;
        const path = files[url.pathname] ?? url.pathname.slice(1).replace(/[^/]$/, '$&/');
        el.setAttribute(attr, (root + path || './') + url.search + url.hash);
    }
    const note = Object.assign(document.createElement('p'), {className: 'snapshot-banner'});
    note.innerHTML = banner.replaceAll('{root}', root);
    document.querySelector('main').prepend(note);
    // SHIM goes first, ahead of the chart code, and into the copy only.
    const head = `<head><script src="${root}snapshot.js" data-root="${root}"></script>` +
        `<style>${style}</style>`;
    return '<!DOCTYPE html>\n' + document.documentElement.outerHTML.replace('<head>', () => head);
}"""

# Answers the chart code's requests from the data saved beside the pages, merging the
# compare chart's from each session's slice as the API merges them.
SHIM = r"""(() => {
    const root = document.currentScript.dataset.root, fetchFile = window.fetch.bind(window);
    const load = (path, signal) => fetchFile(root + path, {signal}).then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status} for ${path}`);
        return r.json();
    });
    window.fetch = (url, opts) => {
        const m = typeof url === 'string' && /^\/api\/equity\/([^?]+)\?(.*)$/.exec(url);
        if (!m) return fetchFile(url, opts);
        const q = new URLSearchParams(m[2]), file = `/${q.get('range')}.json`;
        const data = m[1] !== 'compare' ? load(`api/equity/${m[1]}${file}`, opts?.signal)
            : Promise.all(q.get('session_ids').split(',').map(id =>
                load(`api/equity/compare/${id}${file}`, opts?.signal))).then(parts => ({
                series: Object.assign({}, ...parts.map(p => p.series)),
                labels: Object.assign({}, ...parts.map(p => p.labels)),
            }));
        return data.then(d => new Response(JSON.stringify(d)));
    };
})();
"""


def page_file(site: Path, path: str) -> Path:
    return site / path.strip("/") / "index.html"


@asynccontextmanager
async def browser_tabs(init_script: str | None = None) -> AsyncIterator[list[Page]]:
    """WORKERS tabs of a laptop-sized Chrome, each running *init_script* on every page."""
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome")
        context = await browser.new_context(viewport={"width": 1512, "height": 945})
        await context.grant_permissions(["clipboard-read", "clipboard-write"])  # the log's Copy
        if init_script:
            await context.add_init_script(init_script)
        yield [await context.new_page() for _ in range(WORKERS)]
        await browser.close()


async def visit_all(
    tabs: list[Page], paths: asyncio.Queue[str], visit: Callable[[Page, str], Awaitable[None]]
) -> list[str]:
    """Visit each path *paths* holds or gains, a tab to a path; returns what went wrong
    on each, the errors its tab showed and the requests that failed included."""
    problems: list[str] = []

    async def work(tab: Page) -> None:
        seen: list[str] = []

        def failed(r: Request) -> None:  # a chart drops a request for a range no longer wanted
            if r.failure != "net::ERR_ABORTED":
                seen.append(f"{r.failure} {r.url}")

        tab.on("pageerror", lambda e: seen.append(str(e)))
        tab.on("console", lambda m: seen.append(m.text) if m.type == "error" else None)
        tab.on(
            "response", lambda r: seen.append(f"{r.status} {r.url}") if r.status >= 400 else None
        )
        tab.on("requestfailed", failed)
        while True:
            path, started = await paths.get(), time.monotonic()
            try:
                await visit(tab, path)
            except Exception as exc:  # every page that went wrong, not just the first
                seen.append(repr(exc))
            problems.extend(f"{path}: {e}" for e in seen)
            seen.clear()
            print(f"{time.monotonic() - started:5.1f}s {path}", flush=True)
            paths.task_done()

    workers = [asyncio.create_task(work(tab)) for tab in tabs]
    await paths.join()
    for worker in workers:
        worker.cancel()
    return problems


async def build(base: str, site: Path) -> list[str]:
    """Save every page reachable from / and each file they refer to; returns the pages."""
    banner = BANNER.replace("{captured}", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))
    files: dict[str, str] = {}  # a file's path on the demo -> its name in the site
    sorting: dict[str, asyncio.Task[None]] = {}
    pages: list[str] = []
    queue: asyncio.Queue[str] = asyncio.Queue()

    async def sort(ref: str) -> None:
        """Queue *ref* if it is a page, else save it as a file."""
        resp = (await http.get(ref)).raise_for_status()
        url, kind = urlsplit(ref), resp.headers["content-type"].split(";")[0]
        if kind == "text/html":
            if not url.query:  # a static host serves one file whatever the query
                queue.put_nowait(url.path)
            return
        name = url.path.lstrip("/")
        if not Path(name).suffix:  # a static host types a file by its name
            name += mimetypes.guess_extension(kind) or ""
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(resp.content)
        files[url.path] = name

    async def visit(tab: Page, path: str) -> None:
        await tab.goto(base + path)
        await tab.evaluate(LOAD)
        await tab.wait_for_function(SETTLED)
        refs: list[str] = await tab.evaluate(REFS)
        for ref in refs:
            if ref not in sorting:
                sorting[ref] = asyncio.create_task(sort(ref))
        await asyncio.gather(*(sorting[ref] for ref in refs))
        root = "../" * path.count("/") if path != "/" else ""
        args = {"root": root, "files": files, "off": OFF, "banner": banner, "style": STYLE}
        page_file(site, path).parent.mkdir(parents=True, exist_ok=True)
        page_file(site, path).write_text(await tab.evaluate(FREEZE, args))
        pages.append(path)

    async with browser_tabs(QUIET) as tabs, httpx.AsyncClient(base_url=base, timeout=60) as http:
        sorting["/"] = asyncio.create_task(sort("/"))
        await sorting["/"]
        if problems := await visit_all(tabs, queue, visit):
            sys.exit("The build failed:\n" + "\n".join(problems))
        sessions = [p.split("/")[2] for p in pages if re.fullmatch(r"/sessions/[^/]+", p)]
        await save_charts(http, site, sorted(sessions))
    (site / "snapshot.js").write_text(SHIM)
    return pages


async def save_charts(http: httpx.AsyncClient, site: Path, sessions: list[str]) -> None:
    """Each chart's data at every range: the portfolio's, each session's, and each
    session's slice of the compare chart."""
    for r in RANGES:
        wanted = {f"{c}/{r}": (f"/api/equity/{c}", {"range": r}) for c in ("aggregate", *sessions)}
        for s in sessions:
            wanted[f"compare/{s}/{r}"] = ("/api/equity/compare", {"session_ids": s, "range": r})
        for name, (path, params) in wanted.items():
            (site / f"api/equity/{name}.json").parent.mkdir(parents=True, exist_ok=True)
            resp = (await http.get(path, params=params)).raise_for_status()
            (site / f"api/equity/{name}.json").write_bytes(resp.content)


def link_start_here(site: Path, pages: list[str]) -> str:
    """Point each banner's link at the one page START_HERE finds; returns its path."""
    prefix, text = START_HERE
    found = [p for p in pages if p.startswith(prefix) and text in page_file(site, p).read_text()]
    if len(found) != 1:
        sys.exit(f"{len(found)} pages under {prefix} hold {text!r}, where one should: {found}")
    for page in (page_file(site, p) for p in pages):
        page.write_text(page.read_text().replace("@start@", found[0].strip("/") + "/"))
    return found[0]


# Returns what a frozen page holds that a static copy mustn't (an htmx attribute, a form
# that can submit, a region still loading, a tab that shows nothing), having used each
# control a visitor can see once, each tab's while it is open: a radio through its label,
# and one element per inline handler that isn't a control's (a log line's copy mark). A box
# is ticked, never cleared, and once one is the rest are used again, since a tick changes
# what they do (a chart's range then compares the ticked sessions, 300 ms after a change).
INSPECT = r"""async () => {
    const wrong = [], handlers = new Set();
    let ticked = 0;
    const say = (what, el) => wrong.push(`${what}: ${el.outerHTML.slice(0, 100)}`);
    for (const el of document.querySelectorAll('*'))
        if (el.getAttributeNames().some(n => /^(hx|sse)-/.test(n))) say('an htmx attribute', el);
    for (const form of document.forms)
        if ([...form.elements].some(c => !c.disabled)) say('a form that can submit', form);
    const text = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (text.nextNode()) {
        const node = text.currentNode;
        if (/Loading(…|\.\.\.)/.test(node.data) && !node.parentElement.closest('script'))
            say('still loading', node.parentElement);
    }
    const shown = () => new Set([...document.body.querySelectorAll('*')]
        .filter(e => e.checkVisibility()));
    const all = [...document.querySelectorAll('button, summary, label[for], input, select, ' +
        'textarea, [onclick], [onchange], [oninput]')];
    const tab = el => el.matches('label') && document.getElementById(el.htmlFor)?.type === 'radio';
    const use = async el => {
        if (el.matches('select, textarea, input:not([type=checkbox])'))
            ['input', 'change'].forEach(t => el.dispatchEvent(new Event(t, {bubbles: true})));
        else el.click();
        // A changed field, or anything once a box is ticked, can ask the server 300 ms on.
        const field = el.matches('input, select, textarea');
        await new Promise(resolve => setTimeout(resolve, field || ticked ? 400 : 30));
    };
    const useInView = async () => {
        for (let again = true; again; ) {
            again = false;
            for (const el of all) {
                if (el.used || tab(el) || el.type === 'radio' || el.disabled) continue;
                if (!el.checkVisibility()) continue;
                el.used = true;
                const handler = ['onclick', 'onchange', 'oninput']
                    .map(a => el.getAttribute(a)).join();
                if (!el.matches('button, summary, label, input, select, textarea')) {
                    if (handlers.has(handler)) continue;
                    handlers.add(handler);
                }
                if (el.type === 'checkbox') {
                    if (el.checked) continue;
                    again = true;
                    ticked++;
                }
                await use(el);
            }
            if (again) for (const el of all) if (el.type !== 'checkbox') el.used = false;
        }
    };
    const open = label => document.getElementById(label.htmlFor).checked;
    for (const label of all.filter(tab).sort((a, b) => open(a) - open(b))) {  // open one last
        const before = shown();
        label.click();
        if (![...shown()].some(e => !before.has(e) && e.innerText.trim()))
            say('a tab that shows nothing', label);
        await useInView();
    }
    await useInView();
    return wrong;
}"""

# Anything that looks like it came from a real machine or account: the demo's data is
# made up, and the only address it shows is the loopback one it served on.
PRIVATE = {
    "an email address": r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b",
    "an IP address": r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b",
    "a local path": r"(?:/Users|/home|/private|/tmp|/var/folders|/root)/|\b[A-Z]:\\",
    "a private host": r"\blocalhost\b|\b[\w-]+\.(?:local|internal|lan|home\.arpa|ts\.net)\b",
    "a key": r"\b(?:sk-[\w-]{20,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}"
    r"|xox[abposr]-[\w-]{10,}|AIza[\w-]{35}|PK[0-9A-Z]{18})\b|Bearer\s+[\w.~+/-]{20,}|PRIVATE KEY",
}


class _Quietly(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


async def check(site: Path) -> list[str]:
    """Serve *site* under /<its name>/, inspect each page as a visitor would, follow
    every local link, and scan the pages' text; returns what's wrong."""
    handler = functools.partial(_Quietly, directory=site.parent)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/{site.name}/"
    queue: asyncio.Queue[str] = asyncio.Queue()
    for index in sorted(site.rglob("index.html")):
        queue.put_nowait(index.parent.relative_to(site).as_posix().removeprefix(".") + "/")
    links: set[str] = set()

    async def visit(tab: Page, path: str) -> None:
        await tab.goto(base + path.lstrip("/"))
        await tab.wait_for_load_state("networkidle")
        wrong: list[str] = await tab.evaluate(INSPECT)
        links.update(await tab.evaluate("() => [...document.links].map(a => a.href)"))
        if wrong:
            raise RuntimeError("; ".join(wrong))

    async with browser_tabs() as tabs:
        problems = await visit_all(tabs, queue, visit)
    server.shutdown()
    for link in sorted(links):
        url, home = urlsplit(link), urlsplit(base)
        rel = url.path.removeprefix(home.path)
        target = site / rel / "index.html" if rel.endswith("/") or not rel else site / rel
        page_with_query = url.query and target.name == "index.html"  # a static host ignores it
        local = url.netloc == home.netloc
        if local and (not link.startswith(base) or not target.is_file() or page_with_query):
            problems.append(f"a link to nothing the site holds: {link}")
    for file in sorted(site.rglob("*")):
        if file.suffix in (".html", ".json", ".csv", ".txt") and "static" not in file.parts:
            for kind, pattern in PRIVATE.items():
                for match in sorted(set(re.findall(pattern, file.read_text()))):
                    problems.append(f"{file.relative_to(site)}: {kind}: {match}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("site", type=Path, help="the site's folder; --check serves it by name")
    parser.add_argument("--from", dest="demo", metavar="URL", help="build it from this demo")
    parser.add_argument("--check", action="store_true", help="check it as a visitor would")
    args = parser.parse_args()
    if not args.demo and not args.check:
        parser.error("give --from, --check or both")
    if args.demo:
        if args.site.exists() and any(args.site.iterdir()):
            sys.exit(f"{args.site} isn't empty")
        started = time.monotonic()
        pages = asyncio.run(build(args.demo.rstrip("/"), args.site))
        start = link_start_here(args.site, pages)
        size = sum(f.stat().st_size for f in args.site.rglob("*") if f.is_file()) / 1e6
        took = time.monotonic() - started
        print(f"Built {len(pages)} pages, {size:.1f} MB, in {took:.0f}s; start here: {start}")
    if args.check:
        started = time.monotonic()
        problems = asyncio.run(check(args.site))
        took = time.monotonic() - started
        print(*problems, f"Checked in {took:.0f}s: {len(problems)} problems", sep="\n")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
