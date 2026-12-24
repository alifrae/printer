"""Optional Playwright-based browser fetch — the fallback for pages that need a browser."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING

import structlog

from printer.config import sanitized_env
from printer.mcp.tools.research.url_guard import validate_fetch_url
from printer.support import paths
from printer.support.http import USER_AGENT
from printer.support.task_registry import log_dead_task
from printer.support.utils import error_text

if TYPE_CHECKING:
    from playwright.async_api import Browser, BrowserContext, Page, Playwright

logger = structlog.get_logger()

_BROWSER_TIMEOUT_MS = 60_000

# Wall-clock bound on one fetch: slot wait, launch, navigation, and content.
# goto is the only Playwright call with its own timeout — a wedged renderer
# hangs new_page/content/close indefinitely, holding its page slot meanwhile.
_FETCH_TIMEOUT_SECONDS = 180.0

# A page that won't close in this long is stuck in a renderer Chromium can't
# reclaim; the browser is torn down rather than trusted.
_PAGE_CLOSE_TIMEOUT_SECONDS = 10.0

# Bound on each close/stop step of a teardown, so a wedged browser can't turn
# its own cleanup into the next hang.
_TEARDOWN_STEP_TIMEOUT_SECONDS = 30.0

# A parked Chrome tree costs ~400 MB across its processes, and most days no
# fetch ever hits the bot-blocked path.
_IDLE_SHUTDOWN_SECONDS = 600.0

# Process-wide cap on concurrent pages. Heavy pages run to hundreds of MB
# each, so an uncapped burst can exhaust a small host's memory, and this client
# is the only choke point — per-harness dispatch caps can't see each other.
# Queued fetches wait inside their own fetch deadline.
_MAX_CONCURRENT_PAGES = 2


class PlaywrightFetchClient:
    """Headless Chromium client. Use ``create()`` to instantiate.

    The browser is launched on the first fetch and torn down after an idle
    period, so an instance that is never used costs nothing. Teardown is not
    terminal — a later fetch relaunches.
    """

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._lock = asyncio.Lock()
        self._page_slots = asyncio.Semaphore(_MAX_CONCURRENT_PAGES)
        self._reaper: asyncio.Task[None] | None = None
        self._in_flight = 0
        self._last_used = time.monotonic()
        self._closed = False

    @classmethod
    async def create(cls) -> PlaywrightFetchClient | None:
        """Return a client, or None when Playwright isn't installed.

        Launches nothing — the browser starts on the first fetch.
        """
        try:
            import playwright.async_api  # noqa: F401
        except ImportError:
            logger.debug("playwright_unavailable", reason="not installed")
            return None
        return cls()

    async def _launch(self) -> None:
        """Start Playwright, the browser, and the shared context. Caller holds the lock."""
        from playwright.async_api import async_playwright

        pw = await async_playwright().start()
        browser: Browser | None = None
        # A partial launch strands the driver and Chrome tree as unreachable
        # locals, and _acquire retries every fetch — so the leak is unbounded.
        # BaseException: a fetch deadline firing mid-launch must clean up too.
        try:
            browser = await _launch_browser(pw)
            context = await browser.new_context(user_agent=USER_AGENT)
        except BaseException:
            if browser is not None:
                await _close_quietly(browser.close, "playwright_browser_close_failed")
            await _close_quietly(pw.stop, "playwright_stop_failed")
            raise
        self._playwright = pw
        self._browser = browser
        self._context = context
        # The constructor's stamp can be hours old; the window starts at launch.
        self._last_used = time.monotonic()
        if self._reaper is None:
            self._reaper = asyncio.create_task(self._reap_idle(), name="playwright-idle-reaper")
            # A dead reaper would park the browser forever, silently.
            self._reaper.add_done_callback(
                lambda t: log_dead_task(t, logger, "playwright_reaper_died")
            )
        logger.info("playwright_browser_started")

    @contextlib.asynccontextmanager
    async def _leased_context(self) -> AsyncIterator[BrowserContext]:
        """Lease the live context, launching or relaunching as needed.

        The in-flight count is what stops the reaper tearing down mid-fetch, so
        the pairing is structural rather than left to each caller's finally.
        """
        async with self._lock:
            if self._closed:
                raise RuntimeError("PlaywrightFetchClient is closed")
            # is_connected() catches a browser the kernel killed out from under
            # us — without it a dead process disables the fallback for good.
            if self._browser is None or not self._browser.is_connected():
                await self._teardown()
                await self._launch()
            if self._context is None:
                raise RuntimeError("Playwright context unavailable after launch")
            self._in_flight += 1
            self._last_used = time.monotonic()
            context = self._context
        try:
            yield context
        finally:
            self._in_flight -= 1
            self._last_used = time.monotonic()

    async def fetch(self, url: str) -> tuple[str, str]:
        """Navigate to url and return ``(rendered_html, final_url)``.

        ``final_url`` is where navigation landed after any redirects. Raises
        ``RuntimeError`` when the fetch exceeds ``_FETCH_TIMEOUT_SECONDS``.
        """
        validate_fetch_url(url)
        deadline = asyncio.timeout(_FETCH_TIMEOUT_SECONDS)
        try:
            async with deadline, self._page_slots, self._leased_context() as context:
                page = await context.new_page()
                try:
                    await page.goto(url, timeout=_BROWSER_TIMEOUT_MS, wait_until="domcontentloaded")
                    return await page.content(), page.url
                finally:
                    # Shielded so a deadline firing mid-close can't abandon the
                    # page half-closed; _close_page bounds itself.
                    await asyncio.shield(self._close_page(page))
        except TimeoutError:
            if not deadline.expired():
                raise
            raise RuntimeError(
                f"Browser fetch exceeded {_FETCH_TIMEOUT_SECONDS:.0f}s: {url}"
            ) from None

    async def _close_page(self, page: Page) -> None:
        """Close *page*, bounded. Chromium can't reclaim a renderer that won't
        close, so a failed or hung close tears the whole browser down — the
        next fetch relaunches a clean one."""
        try:
            async with asyncio.timeout(_PAGE_CLOSE_TIMEOUT_SECONDS):
                await page.close()
        except Exception as e:
            logger.warning("playwright_page_close_failed", error=error_text(e))
            async with self._lock:
                await self._teardown()

    async def _reap_idle(self) -> None:
        """Tear the browser down once it has gone unused, then exit.

        Sleeps the remaining idle window (floored at 1s) rather than polling,
        and lets ``_launch`` start a fresh reaper next time there's a browser
        to watch.
        """
        while True:
            await asyncio.sleep(
                max(1.0, _IDLE_SHUTDOWN_SECONDS - (time.monotonic() - self._last_used))
            )
            async with self._lock:
                if self._browser is None:
                    # Torn down elsewhere — exit rather than spin with nothing
                    # to watch; _launch starts a fresh reaper.
                    self._reaper = None
                    return
                if self._in_flight > 0:
                    continue
                if time.monotonic() - self._last_used < _IDLE_SHUTDOWN_SECONDS:
                    continue
                logger.info("playwright_browser_idle_shutdown")
                await self._teardown()
                self._reaper = None
                return

    async def _teardown(self) -> None:
        """Close context/browser/playwright, leaving the client reusable."""
        context, self._context = self._context, None
        browser, self._browser = self._browser, None
        pw, self._playwright = self._playwright, None
        if context is not None:
            await _close_quietly(context.close, "playwright_context_close_failed")
        if browser is not None:
            await _close_quietly(browser.close, "playwright_browser_close_failed")
        if pw is not None:
            await _close_quietly(pw.stop, "playwright_stop_failed")

    async def close(self) -> None:
        self._closed = True
        reaper, self._reaper = self._reaper, None
        if reaper is not None:
            reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reaper
        # Under the lock so a launch already in flight finishes and lands on
        # self before teardown, instead of orphaning its browser afterwards.
        async with self._lock:
            await self._teardown()


async def _launch_browser(pw: Playwright) -> Browser:
    """Real Chrome if available, else bundled Chromium."""
    launch = partial(pw.chromium.launch, headless=True, env=_browser_env())
    try:
        return await launch(channel="chrome")
    except Exception as e:
        logger.warning("playwright_chrome_unavailable_using_chromium", error=error_text(e))
        return await launch()


def _browser_env() -> dict[str, str | float | bool]:
    """Chrome's env: the server's, less any secret, with its HOME, config, cache and
    SQLite temp dirs in its own ``BROWSER_TMP_DIR``. Branded Chrome's crash handler won't
    start without a writable HOME, and no sandbox row grants the server's."""
    home = paths.BROWSER_TMP_DIR / "home"
    paths.BROWSER_TMP_DIR.mkdir(parents=True, exist_ok=True)
    paths.makedirs_beneath(paths.BROWSER_TMP_DIR, home, mode=0o700)
    return dict(
        sanitized_env(
            {
                "HOME": str(home),
                "XDG_CONFIG_HOME": str(home / ".config"),
                "XDG_CACHE_HOME": str(home / ".cache"),
                "SQLITE_TMPDIR": str(paths.BROWSER_TMP_DIR),
            }
        )
    )


async def _close_quietly(closer: Callable[[], Awaitable[None]], event: str) -> None:
    """Await a close/stop, bounded, downgrading its failure to a warning."""
    try:
        async with asyncio.timeout(_TEARDOWN_STEP_TIMEOUT_SECONDS):
            await closer()
    except Exception as e:
        logger.warning(event, error=error_text(e))
