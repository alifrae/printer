"""World-news headline injection for cycle prompts.

Pulls Google News BUSINESS + WORLD topic RSS feeds, dedupes by title, and
returns the most recent headlines. Best-effort: returns ``None`` on failure
(network error, parse error). Cached in-memory with a short TTL because
headlines move fast and many sessions may wake within the same minute.

Lifecycle is independent of the FRED macro snapshot — different cadence,
different shape, different failure mode.
"""

from __future__ import annotations

import asyncio
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx
import structlog
from pydantic import BaseModel, ConfigDict

from printer.support.cache import TtlCache
from printer.support.http import USER_AGENT
from printer.support.retry import AsyncHttpClient
from printer.support.utils import error_text

logger = structlog.get_logger(__name__)

_FEEDS: tuple[str, ...] = (
    "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en",
    "https://news.google.com/rss/headlines/section/topic/WORLD?hl=en-US&gl=US&ceid=US:en",
)
_CACHE_TTL_SECONDS = 10 * 60
_FETCH_TIMEOUT_SECONDS = 15.0
_MAX_HEADLINES = 10
_MAX_AGE = timedelta(hours=24)
_HTTPX_TIMEOUT = httpx.Timeout(connect=5.0, read=10.0, write=3.0, pool=3.0)


class WorldHeadline(BaseModel):
    """A single news headline with publish time."""

    model_config = ConfigDict(frozen=True)

    published_at: datetime
    title: str


# ── Feed fetcher ───────────────────────────────────────────────────────────


class _RssClient(AsyncHttpClient):
    """Minimal async RSS fetcher. No retries — best-effort, single attempt."""

    def __init__(self) -> None:
        self._http = httpx.AsyncClient(
            timeout=_HTTPX_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )

    async def fetch(self, url: str) -> list[WorldHeadline]:
        response = await self._http.get(url)
        response.raise_for_status()
        return _parse_rss(response.content)


def _parse_rss(data: bytes) -> list[WorldHeadline]:
    """Parse RSS 2.0 ``<item>`` elements into headlines. Skips malformed items."""
    root = ET.fromstring(data)
    out: list[WorldHeadline] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        if not title or not pub_raw:
            continue
        try:
            published_at = parsedate_to_datetime(pub_raw)
        except TypeError, ValueError:
            continue
        if published_at.tzinfo is None:
            published_at = published_at.replace(tzinfo=UTC)
        out.append(WorldHeadline(published_at=published_at, title=title))
    return out


def _normalize_title(title: str) -> str:
    """Title key for dedup: strip the ``" - Source"`` suffix and lowercase."""
    return title.rsplit(" - ", 1)[0].strip().lower()


def _merge_and_rank(
    feeds: list[list[WorldHeadline] | BaseException], now: datetime
) -> list[WorldHeadline]:
    """Merge per-feed results, drop stale, dedupe by title, take newest N."""
    cutoff = now - _MAX_AGE
    seen: set[str] = set()
    merged: list[WorldHeadline] = []
    for result in feeds:
        if isinstance(result, BaseException):
            logger.warning("world_news_feed_failed", error=error_text(result))
            continue
        for h in result:
            if h.published_at < cutoff:
                continue
            key = _normalize_title(h.title)
            if key in seen:
                continue
            seen.add(key)
            merged.append(h)
    merged.sort(key=lambda h: h.published_at, reverse=True)
    return merged[:_MAX_HEADLINES]


# Process-global cache — headlines are global, shared across sessions.
# Tests reset via ``_cache.clear()``.
_cache: TtlCache[list[WorldHeadline]] = TtlCache(_CACHE_TTL_SECONDS, name="world_news")


# ── Top-level fetcher ──────────────────────────────────────────────────────


async def fetch_world_headlines() -> list[WorldHeadline] | None:
    """Return cached headlines if fresh; otherwise fetch from RSS feeds.

    Returns the last cached list on fetch failure (even if stale), or ``None``
    if no cache exists. Best-effort: never raises.
    """

    async def _fetch() -> list[WorldHeadline] | None:
        async with asyncio.timeout(_FETCH_TIMEOUT_SECONDS):
            async with _RssClient() as client:
                results: list[list[WorldHeadline] | BaseException] = await asyncio.gather(
                    *(client.fetch(url) for url in _FEEDS),
                    return_exceptions=True,
                )
        # Empty merge → None so the cache keeps serving the prior (non-empty) list.
        return _merge_and_rank(results, datetime.now(UTC)) or None

    return await _cache.get(_fetch)
