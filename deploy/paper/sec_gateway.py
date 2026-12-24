"""The one way from this deployment to the SEC's servers, for agents and host scripts alike.

  GET http://sec-gateway:8080/www.sec.gov/Archives/edgar/data/...   the SEC's answer
  GET http://sec-gateway:8080/status                                 ready or not, and why

The SEC asks automated clients to name a real contact and to stay under ten requests a second
(https://www.sec.gov/os/accessing-edgar-data). Here that isn't left to the caller: every request
goes out under the operator's own contact, at most four a second for everybody together, and
callers' headers are never passed on. Without a contact nothing is sent. Answers are kept on
disk, so a filing is fetched once. When the SEC says no, everything stops for a while, longer
each time, and the pause survives a restart.

CONTACT is a file with one line, a name and an email address. Standard library only.
"""

import gzip
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException, HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO
from urllib.parse import unquote

# The documented addresses for programs. The search pages under /cgi-bin are for people.
ALLOWED = {
    "www.sec.gov": ("/Archives/edgar/", "/files/"),
    "data.sec.gov": ("/submissions/", "/api/xbrl/"),
    "efts.sec.gov": ("/LATEST/search-index",),
}
# A filed document never changes; listings and searches do.
FILED = re.compile(r"/www\.sec\.gov/Archives/edgar/data/\d+/[^?]+\.\w+")
FRESH_SECONDS = 900
GAP_SECONDS = 0.25
LARGEST = 80_000_000
PAUSE_SECONDS, LONGEST_PAUSE = 600, 86_400
TRIES = 3

EMAIL = re.compile(r"[\w.+-]+@([\w-]+\.)+[a-zA-Z]{2,}")
MADE_UP = re.compile(
    r"@(.*\.)?(example|test|invalid|localhost|domain|yourdomain|company|sec)\.\w+$"
    r"|\.(example|test|invalid|local)$|^(no-?reply|test|your|you|user|name|email)[\w.+-]*@",
    re.IGNORECASE,
)


def contact(text: str) -> tuple[str, str]:
    """The User-Agent the operator's line gives, or "" and what is wrong with it."""
    line = " ".join(text.split())
    found = [m[0] for m in EMAIL.finditer(line)]
    if len(found) != 1:
        return "", "the operator has not set a contact (one line: name and email address)"
    if MADE_UP.search(found[0]):
        return "", "the contact address is a placeholder, not a real one"
    name = line.replace(found[0], "").strip(" <>()")
    if len(re.findall(r"[^\W\d_]", name)) < 2 or not line.isascii() or "/" in line:
        return "", "the contact needs a plain name before the email address"
    return f"{name} {found[0]}", ""


def refusal(path: str) -> str:
    """Why this address is not fetched, or ""."""
    host, _, rest = path.lstrip("/").partition("/")
    place = "/" + rest.partition("?")[0]
    if host not in ALLOWED:
        return "only www.sec.gov, data.sec.gov and efts.sec.gov are served"
    if ".." in unquote(place) or not re.fullmatch(r"/[\x21-\x7e]+", "/" + rest):
        return "malformed address"
    if not place.startswith(ALLOWED[host]):
        return f"on {host} only {', '.join(ALLOWED[host])} is served"
    return ""


def wait_named(value: str | None, now: float) -> float | None:
    """The seconds a Retry-After header asks for."""
    if not value:
        return None
    if value.strip().isdigit():
        return float(value)
    try:
        return max(parsedate_to_datetime(value).timestamp() - now, 0.0)
    except ValueError:
        return None


class PausedError(Exception):
    """Nothing is sent now. `seconds` until it is worth asking again."""

    def __init__(self, why: str, seconds: float) -> None:
        super().__init__(why)
        self.seconds = int(seconds) + 1


class RefusedError(Exception):
    """An answer other than the document: the status to pass on, and why."""

    def __init__(self, status: int, why: str) -> None:
        super().__init__(why)
        self.status = status


class _StayAtTheSec(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an address served here: the contact goes nowhere else."""

    def redirect_request(
        self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
        headers: HTTPMessage, newurl: str,
    ) -> urllib.request.Request | None:  # fmt: skip
        if not newurl.startswith("https://") or refusal(newurl.removeprefix("https:/")):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Gateway:
    def __init__(
        self, contact_file: Path, cache: Path, cache_bytes: int, *, gap: float = GAP_SECONDS
    ) -> None:
        self._open = urllib.request.build_opener(_StayAtTheSec()).open
        self._contact_file, self._cache, self._cache_bytes = contact_file, cache, cache_bytes
        self._gap, self._lock, self._next = gap, threading.Lock(), 0.0
        self._cache.mkdir(parents=True, exist_ok=True)
        self._state = self._cache / "state.json"
        saved = json.loads(self._state.read_text()) if self._state.exists() else {}
        self._until, self._refusals = saved.get("until", 0.0), saved.get("refusals", 0)
        self._held = sum(p.stat().st_size for p in self._cache.glob("*/*.gz"))
        self._day, self._sent = "", 0

    def who(self) -> tuple[str, str]:
        try:
            return contact(self._contact_file.read_text())
        except FileNotFoundError:
            return contact("")
        except PermissionError:
            return "", "the contact file can't be read here; make it readable (chmod 644)"

    def status(self) -> dict[str, object]:
        why = self.who()[1]
        paused = self._until > time.time()
        if paused and not why:
            why = "the SEC refused; pausing until " + _utc(self._until)
        today = self._sent if self._day == _utc(time.time())[:10] else 0
        return {
            "ready": not why, "why": why, "requests_today": today,
            "cached_mb": self._held // 1_000_000,
        }  # fmt: skip

    def get(self, path: str) -> tuple[bytes, str, bool]:
        """The gzipped body, its type, and whether it came from disk."""
        if why := refusal(path):
            raise RefusedError(400, why)
        key = hashlib.sha256(path.encode()).hexdigest()
        kept = self._cache / key[:2] / f"{key}.gz"
        kind = kept.with_suffix(".type")
        try:
            if FILED.fullmatch(path) or time.time() - kept.stat().st_mtime < FRESH_SECONDS:
                return kept.read_bytes(), kind.read_text(), True
        except FileNotFoundError:
            pass
        packed, content_type = self._fetch(path)
        self._keep(kept, kind, packed, content_type)
        return packed, content_type, False

    def _fetch(self, path: str) -> tuple[bytes, str]:
        """The gzipped body, as the SEC sent it when it came gzipped, and its type."""
        for attempt in range(1, TRIES + 1):
            agent = self._turn()
            headers = {"User-Agent": agent, "Accept-Encoding": "gzip"}
            request = urllib.request.Request("https:/" + path, headers=headers)
            wait = 2.0**attempt
            try:
                with self._open(request, timeout=60) as reply:
                    body = reply.read(LARGEST + 1)
                    named_size = reply.headers.get("Content-Length")
                    if named_size and len(body) < min(int(named_size), LARGEST):
                        raise ConnectionError("cut off")
                    if reply.headers.get("Content-Encoding") == "gzip":
                        packed, size = body, len(gzip.decompress(body))
                    else:
                        packed, size = gzip.compress(body, 5), len(body)
                    if size > LARGEST:
                        raise RefusedError(502, "larger than 80 MB")
                    self._answered()
                    _log(path, reply.status, size)
                    return packed, reply.headers.get("Content-Type", "application/octet-stream")
            except urllib.error.HTTPError as error:
                _log(path, error.code, 0)
                named = wait_named(error.headers.get("Retry-After"), time.time())
                if error.code == 404:
                    self._answered()
                    raise RefusedError(404, "the SEC has nothing at this address") from error
                if error.code in (401, 403, 429):
                    raise self._stop(error.code, named) from error
                if error.code < 500:
                    raise RefusedError(502, f"the SEC answered {error.code}") from error
                if named is not None and named > 60:
                    raise self._stop(error.code, named) from error
                wait = max(wait, named or 0)
            except (OSError, HTTPException, EOFError, zlib.error) as error:
                _log(path, type(error).__name__, 0)
            if attempt < TRIES:
                time.sleep(wait)
        raise RefusedError(502, f"no usable answer from the SEC after {TRIES} tries")

    def _turn(self) -> str:
        """Wait for this request's place in the queue; returns the contact it goes out under."""
        agent, why = self.who()
        if why:
            raise PausedError(why, 3600)
        with self._lock:
            now = time.time()
            if now < self._until:
                raise PausedError(
                    "the SEC refused; pausing until " + _utc(self._until), self._until - now
                )
            at = max(now, self._next)
            self._next = at + self._gap
            today = _utc(now)[:10]
            self._sent = self._sent + 1 if today == self._day else 1
            self._day = today
        time.sleep(at - now)
        return agent

    def _stop(self, code: int, named: float | None) -> PausedError:
        with self._lock:
            now = time.time()
            if now >= self._until:  # not once more for each request already under way
                self._refusals += 1
                pause = PAUSE_SECONDS * 2 ** (self._refusals - 1)
                self._until = now + min(max(pause, named or 0), LONGEST_PAUSE)
                self._save()
            return PausedError(
                f"the SEC answered {code}; pausing until {_utc(self._until)}", self._until - now
            )

    def _answered(self) -> None:
        with self._lock:
            if self._refusals and time.time() >= self._until:
                self._refusals = 0
                self._save()

    def _save(self) -> None:
        self._state.write_text(json.dumps({"until": self._until, "refusals": self._refusals}))

    def _keep(self, kept: Path, kind: Path, packed: bytes, content_type: str) -> None:
        with self._lock:
            kept.parent.mkdir(exist_ok=True)
            self._held += len(packed) - (kept.stat().st_size if kept.exists() else 0)
            kind.write_text(content_type)
            partial = kept.with_suffix(".partial")
            partial.write_bytes(packed)
            partial.replace(kept)
            if self._held > self._cache_bytes:
                oldest = sorted((p.stat().st_mtime, p) for p in self._cache.glob("*/*.gz"))
                for _, path in oldest:
                    if self._held <= 0.9 * self._cache_bytes:
                        break
                    self._held -= path.stat().st_size
                    path.with_suffix(".type").unlink(missing_ok=True)
                    path.unlink()


def _utc(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).strftime("%Y-%m-%d %H:%M UTC")


def _log(path: str, status: object, size: int) -> None:
    sys.stdout.write(f"{_utc(time.time())} {status} {size} {path[:200]}\n")
    sys.stdout.flush()


def handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        timeout = 120

        def do_GET(self) -> None:
            if self.path == "/status":
                self._send(200, json.dumps(gateway.status()).encode(), "application/json")
                return
            try:
                packed, content_type, _ = gateway.get(self.path)
            except PausedError as pause:
                text = f"No SEC requests now: {pause}. Don't look for a way around this."
                # 429 rather than 503: with a wait named, clients give up at once.
                self._send(429, text.encode(), "text/plain", {"Retry-After": str(pause.seconds)})
            except RefusedError as no:
                self._send(no.status, str(no).encode(), "text/plain")
            else:
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    self._send(200, packed, content_type, {"Content-Encoding": "gzip"})
                else:
                    self._send(200, gzip.decompress(packed), content_type)

        def _send(
            self, status: int, body: bytes, content_type: str, more: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
            for name, value in (headers | (more or {})).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return Handler


if __name__ == "__main__":
    main = Gateway(
        Path(os.environ.get("CONTACT", "/etc/sec/contact")),
        Path(os.environ.get("CACHE", "/cache")),
        int(os.environ.get("CACHE_MB", "5000")) * 1_000_000,
    )
    ThreadingHTTPServer(("0.0.0.0", 8080), handler(main)).serve_forever()
