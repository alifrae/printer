"""The SEC gateway: a real contact or nothing, one shared pace, and a stop when refused."""

import gzip
import importlib.util
import io
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from http.client import IncompleteRead
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PATH = Path(__file__).resolve().parent.parent / "deploy" / "paper" / "sec_gateway.py"
FILING = "/www.sec.gov/Archives/edgar/data/1/000000000126000001/report.htm"
LISTING = "/data.sec.gov/submissions/CIK0000000001.json"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sec_gateway", PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sec = _load()


class _Reply(io.BytesIO):
    status = 200

    def __init__(self, body: bytes, **headers: str) -> None:
        super().__init__(body)
        self.headers = Message()
        for name, value in headers.items():
            self.headers[name.replace("_", "-")] = value


def _refused(code: int, **headers: str) -> urllib.error.HTTPError:
    named = Message()
    for name, value in headers.items():
        named[name.replace("_", "-")] = value
    return urllib.error.HTTPError("https://www.sec.gov/", code, "no", named, None)


class _Sec:
    """Stands in for the SEC: gives the queued answers in order and keeps the requests."""

    def __init__(self, *answers: Any) -> None:
        self.answers, self.requests = list(answers), list[urllib.request.Request]()

    def __call__(self, request: urllib.request.Request, timeout: float) -> Any:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def gateway(tmp_path: Path) -> Callable[..., Any]:
    (tmp_path / "contact").write_text("Jane Doe jane.doe@janedoe-research.net\n")

    def make(*answers: Any, cache_bytes: int = 10**9, gap: float = 0.0) -> Any:
        made = sec.Gateway(tmp_path / "contact", tmp_path / "cache", cache_bytes, gap=gap)
        made._open = _Sec(*answers)
        return made

    return make


@pytest.mark.parametrize(
    "line",
    [
        "",
        "Jane Doe",
        "jane.doe@janedoe-research.net",
        "Jane Doe jane@example.com",
        "Jane Doe jane@mail.example.org",
        "Jane Doe noreply@janedoe-research.net",
        "Jane Doe your-email@janedoe-research.net",
        "Jane Doe jane@research.invalid",
        "Jane Doe someone@sec.gov",
        "Jane a@janedoe-research.net b@janedoe-research.net",
        "Mozilla/5.0 Chrome/140 jane.doe@janedoe-research.net",
    ],
)
def test_no_usable_contact_means_no_request(
    line: str, tmp_path: Path, gateway: Callable[..., Any]
) -> None:
    made = gateway(_Reply(b"x"))
    (tmp_path / "contact").write_text(line)
    with pytest.raises(sec.PausedError):
        made.get(FILING)
    assert made._open.requests == []
    assert made.status()["ready"] is False


def test_requests_carry_the_operators_contact(gateway: Callable[..., Any]) -> None:
    made = gateway(_Reply(b"<p>filing</p>", Content_Type="text/html"))
    packed, kind, cached = made.get(FILING)
    assert (gzip.decompress(packed), kind, cached) == (b"<p>filing</p>", "text/html", False)
    [request] = made._open.requests
    assert request.full_url == "https:/" + FILING
    assert request.get_header("User-agent") == "Jane Doe jane.doe@janedoe-research.net"


def test_a_filing_is_fetched_once_and_a_listing_again_when_stale(
    gateway: Callable[..., Any], tmp_path: Path
) -> None:
    made = gateway(_Reply(b"filing"), _Reply(b"old"), _Reply(b"new"))
    made.get(FILING)
    made.get(LISTING)
    for kept in (tmp_path / "cache").glob("*/*.gz"):
        os.utime(kept, (1, 1))
    assert made.get(FILING)[2] is True
    assert gzip.decompress(made.get(LISTING)[0]) == b"new"
    assert made.get(LISTING)[2] is True
    assert len(made._open.requests) == 3


def test_an_answer_that_came_gzipped_is_kept_as_it_came(gateway: Callable[..., Any]) -> None:
    sent = gzip.compress(b"<p>filing</p>", 9, mtime=1)
    made = gateway(_Reply(sent, Content_Encoding="gzip", Content_Length=str(len(sent))))
    assert made.get(FILING)[0] == sent
    assert made.get(FILING)[::2] == (sent, True)


def test_a_broken_gzip_answer_is_asked_for_again(gateway: Callable[..., Any]) -> None:
    broken = _Reply(gzip.compress(b"whole")[:-6], Content_Encoding="gzip")
    assert gzip.decompress(gateway(broken, _Reply(b"whole")).get(FILING)[0]) == b"whole"


@pytest.mark.parametrize("code", [403, 429])
def test_a_refusal_stops_everything_and_outlives_a_restart(
    code: int, gateway: Callable[..., Any], tmp_path: Path
) -> None:
    made = gateway(_refused(code))
    with pytest.raises(sec.PausedError) as stop:
        made.get(FILING)
    assert 590 < stop.value.seconds < 610
    again = gateway(_Reply(b"x"))
    with pytest.raises(sec.PausedError):
        again.get(LISTING)
    assert len(made._open.requests) == 1 and again._open.requests == []


def test_each_refusal_doubles_the_pause_and_an_answer_resets_it(
    gateway: Callable[..., Any],
) -> None:
    made = gateway(_refused(403), _refused(403), _Reply(b"x"), _refused(403))
    waits = []
    for path in (FILING, FILING, FILING, LISTING):
        made._until = 0.0
        try:
            made.get(path)
        except sec.PausedError as stop:
            waits.append(round(stop.seconds, -2))
    assert waits == [600, 1200, 600]


def test_the_wait_the_sec_names_is_kept(gateway: Callable[..., Any]) -> None:
    made = gateway(_refused(429, Retry_After="7200"))
    with pytest.raises(sec.PausedError) as stop:
        made.get(FILING)
    assert 7100 < stop.value.seconds < 7300


def test_a_server_error_is_tried_again_after_a_growing_wait(
    gateway: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(sec.time, "sleep", waits.append)
    made = gateway(_refused(503, Retry_After="9"), TimeoutError(), _Reply(b"x"))
    made.get(FILING)
    assert [w for w in waits if w > 0] == [9, 4]


def test_a_cut_off_answer_is_never_kept(
    gateway: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sec.time, "sleep", lambda _: None)
    made = gateway(*[_Reply(b"half", Content_Length="8") for _ in range(3)])
    with pytest.raises(sec.RefusedError):
        made.get(FILING)
    assert made.status()["cached_mb"] == 0
    assert not list(made._cache.glob("*/*.gz"))


@pytest.mark.parametrize("broken", [IncompleteRead(b"ha"), EOFError(), ConnectionResetError()])
def test_a_broken_answer_is_tried_again(broken: Exception, gateway: Callable[..., Any]) -> None:
    made = gateway(broken, _Reply(b"whole"))
    assert gzip.decompress(made.get(FILING)[0]) == b"whole"


def test_an_unreadable_contact_file_says_what_to_do(
    gateway: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = gateway()

    def denied(self: Path) -> str:
        raise PermissionError

    monkeypatch.setattr(Path, "read_text", denied)
    assert "chmod 644" in made.status()["why"]


def test_the_days_count_starts_again_at_midnight(
    gateway: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    made = gateway(_Reply(b"x"))
    made.get(FILING)
    assert made.status()["requests_today"] == 1
    tomorrow = sec.time.time() + 86_400
    monkeypatch.setattr(sec.time, "time", lambda: tomorrow)
    assert made.status()["requests_today"] == 0


def test_answers_over_http(gateway: Callable[..., Any]) -> None:
    made = gateway(_Reply(b"<p>filing</p>", Content_Type="text/html"), _refused(404), _refused(403))
    server = ThreadingHTTPServer(("127.0.0.1", 0), sec.handler(made))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    here = f"http://127.0.0.1:{server.server_port}"

    def ask(path: str, **headers: str) -> tuple[int, bytes, Message]:
        try:
            with urllib.request.urlopen(urllib.request.Request(here + path, headers=headers)) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as error:
            return error.code, error.read(), error.headers

    try:
        assert ask(FILING)[:2] == (200, b"<p>filing</p>")
        packed = ask(FILING, **{"Accept-Encoding": "gzip"})
        assert packed[2]["Content-Encoding"] == "gzip"
        assert gzip.decompress(packed[1]) == b"<p>filing</p>"
        assert ask("/data.sec.gov/submissions/none.json")[0] == 404
        assert ask("/example.com/x")[0] == 400
        status, why, headers = ask(LISTING)
        assert status == 429 and b"the SEC answered 403" in why
        assert 590 < int(headers["Retry-After"]) < 610
        assert b"pausing until" in ask("/status")[1]
    finally:
        server.shutdown()
        server.server_close()


def test_requests_keep_their_distance(
    gateway: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(sec.time, "sleep", waits.append)
    made = gateway(*[_Reply(b"x") for _ in range(4)], gap=10.0)
    for i in range(4):
        made.get(FILING.replace("report", f"report{i}"))
    assert [round(w, -1) for w in waits] == [0, 10, 20, 30]


def test_the_cache_stays_within_its_size(gateway: Callable[..., Any]) -> None:
    made = gateway(*[_Reply(os.urandom(1000)) for _ in range(6)], cache_bytes=3500)
    for i in range(6):
        made.get(FILING.replace("report", f"report{i}"))
    assert sum(p.stat().st_size for p in made._cache.glob("*/*.gz")) <= 3500


@pytest.mark.parametrize(
    "path",
    [
        "/example.com/",
        "/www.sec.gov/cgi-bin/browse-edgar?action=getcompany",
        "/www.sec.gov/Archives/edgar/../../cgi-bin/x",
        "/www.sec.gov/Archives/edgar/%2e%2e/%2e%2e/cgi-bin/x",
        "/www.sec.gov@example.com/Archives/edgar/x",
        "/data.sec.gov",
    ],
)
def test_other_addresses_are_refused(path: str, gateway: Callable[..., Any]) -> None:
    made = gateway(_Reply(b"x"))
    with pytest.raises(sec.RefusedError):
        made.get(path)
    assert made._open.requests == []


def test_a_redirect_never_takes_the_contact_elsewhere() -> None:
    follow = sec._StayAtTheSec().redirect_request
    request = urllib.request.Request("https:/" + FILING)
    given = (request, io.BytesIO(), 302, "Found", Message())
    assert follow(*given, "https://example.com/Archives/edgar/data/1/x.htm") is None
    assert follow(*given, "http://www.sec.gov/Archives/edgar/data/1/x.htm") is None
    assert follow(*given, "https://www.sec.gov/Archives/edgar/data/1/x.htm") is not None
