"""The HTTP sessions the research clients fetch through."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from curl_cffi.requests import AsyncSession

from printer.support.retry import is_retryable_http, retry_async

# Plain libcurl sends no User-Agent, which sites with a UA policy refuse.
USER_AGENT = "printer/1.0"
_HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"}


def http_session(
    *, timeout: float, base_url: str | None = None, proxy: str | None = None
) -> AsyncSession:
    """A session under Printer's own User-Agent, through *proxy* when given."""
    return AsyncSession(timeout=timeout, base_url=base_url, proxy=proxy, headers=_HEADERS)


class RetryingSession:
    """Runs requests on one session, retrying transient errors. Builds an
    ``http_session`` unless handed *session*."""

    def __init__(
        self,
        *,
        timeout: float,
        base_url: str | None = None,
        proxy: str | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        self._session = session or http_session(timeout=timeout, base_url=base_url, proxy=proxy)

    async def request[T](self, do_request: Callable[[AsyncSession], Awaitable[T]]) -> T:
        """Run ``do_request(session)``, retrying transient errors; re-raises the
        curl_cffi error for the caller to map."""
        return await retry_async(
            do_request, self._session, is_retryable=is_retryable_http, event_name="request_retry"
        )

    async def close(self) -> None:
        await self._session.close()
