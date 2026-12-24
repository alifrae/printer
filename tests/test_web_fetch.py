"""Tests for the web_fetch module — WebFetchClient and fetch_webpage MCP tool."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import gc
import gzip
import io
import json
import os
import re
import select
import shlex
import signal
import sys
import threading
import time
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import curl_cffi
import pytest
import structlog
from curl_cffi.const import CurlECode
from curl_cffi.curl import CurlError
from curl_cffi.requests import AsyncSession
from curl_cffi.requests import exceptions as ce
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image
from structlog.testing import capture_logs

from printer.config import secret_env_keys
from printer.harnesses.base import CompletionResult
from printer.mcp.fetch_cache import CachedPage, FetchCache
from printer.mcp.run_context import RunContextRegistry
from printer.mcp.state import UnifiedResources
from printer.mcp.tools.research.playwright_fetch import PlaywrightFetchClient
from printer.mcp.tools.research.web_fetch import (
    _MAX_HTML_CHARS,
    _MAX_IMAGE_BYTES,
    _MAX_WEBPAGE_CHARS,
    FetchResult,
    WebFetchClient,
    WebpageContent,
    _coerce_probe_answer,
    _FetchBlockedError,
    _format_fetch_error,
    _get_web_fetch,
    _image_media_type,
    _image_tool_result,
    _ImageContentError,
    _parse_verdict,
    _probe_content_quality,
    _redirect_target,
    _summarize_content,
    _Window,
    _window,
    fetch_webpage,
    summarize_prompt,
)
from printer.support import paths
from printer.support.documents import (
    _HTML_MEMORY_CAP,
    _WORKER_ENV_KEYS,
    _WORKER_MEMORY_CAP,
    DocumentConverter,
    NotReadError,
    OfficeKind,
    PageSpan,
    _assemble,
    _is_image_only,
    _looks_corrupted,
    _Page,
    _quality_note,
    detect_kind,
)
from printer.support.landlock_exec import POLICY_ENV
from printer.support.model_config import DEFAULTS
from printer.support.ocr import OcrEngine, OcrUnavailableError
from printer.support.paths import PROJECT_ROOT
from printer.support.sandbox import SHIM
from printer.support.text import html_to_markdown
from printer.support.types import AgentHarnessType, AgentRole
from tests.helpers import (
    confined_settings,
    curl_transport_error,
    fake_playwright,
    make_ctx,
    make_settings,
    sandbox_layout,
)
from tests.pdf_fixtures import image_pdf, image_png, joined_pdf, text_pdf


def _client(**kwargs: Any) -> WebFetchClient:
    """A fetch client with the dev document converter: workers run unconfined."""
    return WebFetchClient(documents=DocumentConverter(make_settings()), **kwargs)


_ENVELOPE_RE = re.compile(r"<webpage ([^>]*)>\n(.*)\n</webpage>\Z", re.DOTALL)


class _RecordingTracker:
    """The tracking store's ``agent_run``, recording each run as
    ``SimpleNamespace(kwargs=..., handle=...)`` in ``runs``."""

    def __init__(self) -> None:
        self.runs: list[SimpleNamespace] = []

    @asynccontextmanager
    async def agent_run(self, **kwargs: object) -> AsyncIterator[SimpleNamespace]:
        handle = SimpleNamespace(
            id="run-test",
            writer=None,
            status="completed",
            result_json=None,
            token_metrics=None,
            error=None,
        )
        try:
            yield handle
        finally:
            self.runs.append(SimpleNamespace(kwargs=kwargs, handle=handle))


def _resources(
    harness: object = None, *, tracker: object = None, **fields: Any
) -> UnifiedResources:
    """The server's shared resources, every harness lookup answering *harness*.
    The tracker records runs (``tracker.runs``) unless one is given."""
    res = UnifiedResources(
        settings=make_settings(),
        tracker=tracker or _RecordingTracker(),
        virtual_book=MagicMock(),
        registry=RunContextRegistry(),
        mcp_http_url="http://test",
        **fields,
    )
    res.get_harness = MagicMock(return_value=harness)
    return res


def _parse_webpage_envelope(result: object) -> tuple[str, dict[str, str]]:
    """Split a full-page ``<webpage>`` envelope into (body, attrs); assert it is one."""
    assert isinstance(result, str), f"expected str envelope, got {type(result).__name__}"
    m = _ENVELOPE_RE.match(result)
    assert m, f"not a webpage envelope: {result[:120]!r}"
    return m.group(2), dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))


def _webpage_body(result: object) -> str:
    return _parse_webpage_envelope(result)[0]


def _webpage_attrs(result: object) -> dict[str, str]:
    return _parse_webpage_envelope(result)[1]


class TestFormatFetchError:
    def test_read_timeout_empty_string(self) -> None:
        """ReadTimeout('') must not produce an empty message."""
        assert _format_fetch_error(ce.ReadTimeout("")) == "Request timed out"

    def test_read_timeout_with_message(self) -> None:
        assert _format_fetch_error(ce.ReadTimeout("pool timeout")) == "Request timed out"

    def test_connect_timeout(self) -> None:
        assert _format_fetch_error(ce.ConnectTimeout("")) == "Connection timed out"

    def test_dns_error_with_message(self) -> None:
        assert _format_fetch_error(ce.DNSError("Name or service not known")) == (
            "Name or service not known"
        )

    def test_dns_error_empty(self) -> None:
        assert _format_fetch_error(ce.DNSError("")) == "DNS lookup failed"

    def test_connection_error_with_message(self) -> None:
        assert _format_fetch_error(ce.ConnectionError("Connection refused")) == (
            "Connection refused"
        )

    def test_connection_error_empty(self) -> None:
        assert _format_fetch_error(ce.ConnectionError("")) == "Connection failed"

    def test_fallback_never_empty(self) -> None:
        """Unknown RequestException subclass still produces a non-empty message."""
        err = ce.RequestException("")
        result = _format_fetch_error(err)
        assert result  # Never empty

    def test_curl_boilerplate_stripped(self) -> None:
        err = curl_transport_error(CurlECode.COULDNT_RESOLVE_HOST, "Could not resolve host: x.test")
        assert _format_fetch_error(err) == "curl 6: Could not resolve host: x.test"

    def test_curl_resolver_reason_kept(self) -> None:
        """libcurl 8.23 appends the resolver's reason to a DNS failure."""
        err = curl_transport_error(
            CurlECode.COULDNT_RESOLVE_HOST, "Could not resolve host: x.test (Domain name not found)"
        )
        assert _format_fetch_error(err) == (
            "curl 6: Could not resolve host: x.test (Domain name not found)"
        )


def test_bundled_brotli_is_at_least_1_2_1() -> None:
    """curl-cffi decodes Brotli bodies in-process with its own copy (GHSA-9v8h-qqgm-4m35)."""
    version = re.search(r"brotli/(\d+)\.(\d+)\.(\d+)", curl_cffi.__curl_version__)
    assert version is not None
    assert tuple(map(int, version.groups())) >= (1, 2, 1)


class TestDetectKind:
    """Pure-function tests for content classification."""

    def test_text_html(self) -> None:
        assert detect_kind("text/html; charset=utf-8", b"<html></html>") == "html"

    def test_xhtml(self) -> None:
        assert detect_kind("application/xhtml+xml", b"<html></html>") == "html"

    def test_plain_text(self) -> None:
        assert detect_kind("text/plain", b"hello") == "text"

    def test_json(self) -> None:
        assert detect_kind("application/json", b"{}") == "text"

    def test_json_subtype(self) -> None:
        assert detect_kind("application/vnd.api+json", b"{}") == "text"

    def test_csv_content_types(self) -> None:
        # Servers vary: text/csv is the standard, application/(x-)csv common.
        assert detect_kind("text/csv", b"a,b\n1,2") == "text"
        assert detect_kind("application/csv", b"a,b\n1,2") == "text"
        assert detect_kind("application/x-csv", b"a,b\n1,2") == "text"

    def test_textual_body_under_binary_content_type(self) -> None:
        # Data portals mislabel CSV/JSON exports; allowlisting each mislabel
        # doesn't generalize — the sniff does.
        assert detect_kind("application/octet-stream", b"a,b\n1,2\n3,4") == "text"
        assert detect_kind("binary/octet-stream", b'{"k": [1, 2]}') == "text"
        bom_csv = b"\xef\xbb\xbfa,b\n1,2"
        assert detect_kind("application/octet-stream", bom_csv) == "text"

    def test_real_binary_under_unknown_type_still_rejected(self) -> None:
        with pytest.raises(ToolError, match="unsupported content"):
            detect_kind("application/octet-stream", b"\x00\x01\x02binary")
        # NUL-free but control-heavy (woff2-like) — not text.
        control_heavy = bytes([1, 2, 3, 4] * 300)
        with pytest.raises(ToolError, match="unsupported content"):
            detect_kind("font/woff2", control_heavy)
        # Non-UTF-8 bytes.
        with pytest.raises(ToolError, match="unsupported content"):
            detect_kind("application/octet-stream", b"\xff\xfe\xfd" * 100)

    def test_xml(self) -> None:
        assert detect_kind("application/xml", b"<root/>") == "text"

    def test_pdf_by_content_type(self) -> None:
        assert detect_kind("application/pdf", b"") == "pdf"

    def test_docx_by_content_type(self) -> None:
        assert (
            detect_kind(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                b"",
            )
            == "docx"
        )

    def test_pptx_by_content_type(self) -> None:
        assert (
            detect_kind(
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                b"",
            )
            == "pptx"
        )

    def test_xlsx_by_content_type(self) -> None:
        assert (
            detect_kind(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                b"",
            )
            == "xlsx"
        )

    def test_pdf_by_magic_bytes(self) -> None:
        """Octet-stream + %PDF magic → pdf."""
        assert detect_kind("application/octet-stream", b"%PDF-1.7\n...") == "pdf"

    def test_docx_by_magic_bytes(self) -> None:
        """Octet-stream + ZIP magic + word/ entry → docx."""
        body = _build_office_zip("word/document.xml")
        assert detect_kind("application/octet-stream", body) == "docx"

    def test_pptx_by_magic_bytes(self) -> None:
        body = _build_office_zip("ppt/presentation.xml")
        assert detect_kind("application/octet-stream", body) == "pptx"

    def test_xlsx_by_magic_bytes(self) -> None:
        body = _build_office_zip("xl/workbook.xml")
        assert detect_kind("application/octet-stream", body) == "xlsx"

    def test_generic_zip_rejected(self) -> None:
        body = _build_office_zip("readme.txt")
        with pytest.raises(ToolError, match="generic ZIP"):
            detect_kind("application/octet-stream", body)

    def test_malformed_zip_rejected(self) -> None:
        with pytest.raises(ToolError, match="malformed ZIP"):
            detect_kind("application/octet-stream", b"PK\x03\x04not-a-real-zip")

    def test_image_rejected(self) -> None:
        with pytest.raises(ToolError, match="image/png"):
            detect_kind("image/png", b"\x89PNG\r\n\x1a\n")

    def test_video_rejected(self) -> None:
        with pytest.raises(ToolError, match="video/mp4"):
            detect_kind("video/mp4", b"\x00\x00\x00\x18ftypmp42")

    def test_legacy_office_rejected(self) -> None:
        with pytest.raises(ToolError, match="legacy Office"):
            detect_kind("application/msword", b"")

    def test_legacy_excel_rejected(self) -> None:
        with pytest.raises(ToolError, match="legacy Office"):
            detect_kind("application/vnd.ms-excel", b"")

    def test_no_content_type_text_body_treated_as_html(self) -> None:
        """Pre-fix behavior: empty Content-Type with a text body falls back to HTML."""
        assert detect_kind("", b"<!DOCTYPE html>\n<html>...</html>") == "html"
        assert detect_kind("", b"<html></html>") == "html"
        assert detect_kind("", b"<p>Content</p>") == "html"
        assert detect_kind("", b"plain old text content") == "html"

    def test_no_content_type_utf8_multibyte_at_512_boundary(self) -> None:
        """Body where a 3-byte UTF-8 char straddles byte 512 must still classify as HTML.

        Regression test for the prior `body[:512].decode("utf-8")` bug, which
        raised UnicodeDecodeError on non-ASCII pages with no Content-Type.
        """
        body = b"a" * 510 + "日本語".encode()  # bytes 510, 511 = first 2 bytes of 日
        assert detect_kind("", body) == "html"

    def test_no_content_type_binary_rejected(self) -> None:
        with pytest.raises(ToolError, match="unsupported content"):
            detect_kind("", b"\x00\x01\x02\x03\xff\xfe\xfd\xfc")

    def test_unknown_content_type_rejected(self) -> None:
        with pytest.raises(ToolError, match="unsupported content"):
            detect_kind("application/x-something-weird", b"\x00\x01\x02")

    def test_octet_stream_with_text_body_sniffs_as_text(self) -> None:
        """Mislabeled text under a binary type is served as text, never HTML —
        the old hard reject kept recurring as new mislabels appeared."""
        assert detect_kind("application/octet-stream", b"text-looking content") == "text"

    def test_multibyte_char_split_by_sample_boundary_still_text(self) -> None:
        """A UTF-8 char at or straddling the 4096-byte sniff sample must decode,
        not read as invalid — a large mislabeled CSV with a non-ASCII char near
        the boundary is exactly the class the sniff exists to accept."""
        for cut in (4090, 4093, 4094, 4095):
            body = b"a" * cut + "€".encode() + b",more,csv,data\n" * 20
            assert detect_kind("application/octet-stream", body) == "text", cut

    def test_invalid_utf8_still_rejected(self) -> None:
        """Buffering split chars must not swallow genuinely invalid bytes —
        including ones landing inside the boundary window itself."""
        for offset in (2000, 4094):
            body = b"a" * offset + b"\xff" + b"b" * 3000
            with pytest.raises(ToolError):
                detect_kind("application/octet-stream", body)


def _build_office_zip(member_name: str) -> bytes:
    """Build a minimal ZIP with the named member — enough for _identify_office_zip."""
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(member_name, "x")
    return buf.getvalue()


class TestQualityNote:
    def test_corrupted_output_rejected(self) -> None:
        """Null bytes in the output → ToolError (catches a parser's silent passthrough)."""
        with pytest.raises(ToolError, match=r"Failed to parse docx: extracted content looks"):
            _quality_note("valid start\x00binary leak from a malformed doc", "docx")

    def test_high_nonprintable_ratio_rejected(self) -> None:
        """≥5% binary control chars in first 2 KB → ToolError."""
        # 1880 spaces + 120 control bytes = 6% non-printable, just above threshold
        with pytest.raises(ToolError, match=r"corrupted"):
            _quality_note(" " * 1880 + "\x01\x02\x03\x04\x05\x06" * 20, "docx")

    def test_image_only_deck_gets_a_note(self) -> None:
        ms_outlook_shape = (
            "<!-- Slide number: 1 -->\n\n![](Picture6.jpg)\n\n"
            "<!-- Slide number: 2 -->\n\n![](Picture2.jpg)\n"
        )
        assert _quality_note(ms_outlook_shape, "pptx").startswith(
            "[NOTE: this document appears to be image-only"
        )

    def test_deck_with_prose_gets_none(self) -> None:
        deck = (
            "<!-- Slide number: 1 -->\n\n# Q3 Earnings\n\n![](title.jpg)\n\n"
            "Revenue grew 18% year-over-year, driven by AI cloud services. "
            "Operating margin expanded to 47%, reflecting cost discipline.\n"
        )
        assert _quality_note(deck, "pptx") == ""

    def test_pure_text_gets_none(self) -> None:
        """Document with no image refs is never labeled, even if very short."""
        assert _quality_note("Q3 revenue was $82.9B.", "docx") == ""


async def _convert_office(body: bytes, kind: OfficeKind = "docx", budget_s: float = 60.0) -> str:
    deadline = asyncio.get_running_loop().time() + budget_s
    return await DocumentConverter(make_settings()).office(body, kind, deadline=deadline)


class TestOfficeConverter:
    """Runs the real worker process."""

    async def test_extracts_docx_text(self) -> None:
        assert "Hello world from docx" in await _convert_office(
            _build_minimal_docx("Hello world from docx")
        )

    async def test_image_only_deck_is_labeled(self) -> None:
        deck = "<!-- Slide number: 1 -->\n\n![](Picture6.jpg)\n"
        with _stand_in_workers(office=_writes({"document": deck})):
            text = await _convert_office(b"PK\x03\x04", "pptx")

        assert text.startswith("[NOTE: this document appears to be image-only")
        assert text.endswith(deck)

    async def test_parser_error_is_a_tool_error(self) -> None:
        with (
            _stand_in_workers(office=_writes({"fatal": "BadZipFile: bad"})),
            pytest.raises(ToolError) as raised,
        ):
            await _convert_office(b"PK\x03\x04")

        assert str(raised.value) == "Failed to parse docx: BadZipFile: bad"

    async def test_crash_is_a_clean_error(self) -> None:
        with (
            _stand_in_workers(office="kill -SEGV $$"),
            pytest.raises(ToolError) as raised,
        ):
            await _convert_office(b"PK\x03\x04", "xlsx")

        assert str(raised.value) == (
            "Failed to parse xlsx: the XLSX reader crashed — the document may be malformed. "
            "Try a different source."
        )

    @pytest.mark.parametrize(
        ("script", "cap"),
        [
            ("""yes '{"page_count": 1, "marker": "m"}' | head -c 2000""", "stdout"),
            ("yes x | head -c 2000 >&2", "stderr"),
        ],
        ids=["stdout", "stderr"],
    )
    async def test_a_worker_killed_at_an_output_cap_logs_which(self, script: str, cap: str) -> None:
        with (
            patch("printer.support.documents._WORKER_STDOUT_CAP", 1000),
            patch("printer.support.documents._WORKER_STDERR_CAP", 1000),
            _stand_in_workers(office=f"{script}; exec sleep 60"),
            capture_logs() as logs,
            pytest.raises(ToolError, match="the DOCX reader crashed"),
        ):
            await _convert_office(b"PK\x03\x04")

        [failed] = [log for log in logs if log["event"] == "document_worker_failed"]
        assert failed["over_cap"] == cap

    async def test_hang_is_killed_at_the_deadline(self) -> None:
        with (
            _stand_in_workers(office="exec sleep 60") as spawned,
            pytest.raises(ToolError) as raised,
        ):
            await _convert_office(b"PK\x03\x04", budget_s=0.5)

        assert spawned[0].returncode == -signal.SIGKILL
        assert str(raised.value) == (
            "Failed to parse docx: reading its text timed out — the document may be "
            "malformed. Try a different source."
        )

    async def test_a_reader_that_cannot_start_says_so(self) -> None:
        async def no_processes(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            raise BlockingIOError(11, "Resource temporarily unavailable")

        with (
            capture_logs() as logs,
            patch("asyncio.create_subprocess_exec", no_processes),
            pytest.raises(NotReadError) as raised,
        ):
            await _convert_office(b"PK\x03\x04")

        assert str(raised.value) == ("The reader couldn't start. Try again shortly.")
        [failed] = [log for log in logs if log["event"] == "document_worker_spawn_failed"]
        assert failed["mode"] == "office"
        assert "Resource temporarily unavailable" in failed["error"]

    async def test_a_wait_for_the_reader_that_runs_out_says_it_was_busy(self) -> None:
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 0.5

        with capture_logs() as logs:
            async with converter._quick_slot:  # another read holds it
                with pytest.raises(NotReadError) as raised:
                    await converter.office(b"PK\x03\x04", "docx", deadline=deadline)

        assert loop.time() >= deadline
        assert str(raised.value) == ("The reader was busy with other documents. Try again shortly.")
        [busy] = [log for log in logs if log["event"] == "document_worker_busy"]
        assert busy["mode"] == "office"
        assert busy["worker_wait_s"] > 0
        assert not [log for log in logs if log["event"] == "document_worker_timed_out"]


async def _convert_html(
    html: str, budget_s: float = 60.0, converter: DocumentConverter | None = None
) -> str:
    converter = converter or DocumentConverter(make_settings())
    deadline = asyncio.get_running_loop().time() + budget_s
    return await converter.html(html, deadline=deadline)


async def _convert_page(converter: DocumentConverter, html: str, *, deadline: float) -> str:
    return await converter.html(html, deadline=deadline)


_linux_only = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")


def _hold_before_exec() -> None:
    """In a spawned child before its exec: let the spawn call return (its error pipe is
    among these fds), then stay a copy of the parent for half a second (by select: the
    tests' time.sleep returns at once)."""
    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    select.select([], [], [], 0.5)


class TestHtmlConverter:
    """Runs the real worker process."""

    async def test_converts_html_as_the_server_did(self) -> None:
        html = '<h1>Title</h1><p>Text with <a href="https://example.org/a">a link</a>.</p>'

        assert await _convert_html(html) == html_to_markdown(html)

    async def test_carriage_returns_come_back_as_they_went(self) -> None:
        html = "<h1>Prices  \r\n</h1><pre>code a\r\n  code b\rcode c\r\n</pre>\r\n<p>a\rb</p>"

        text = await _convert_html(html)

        assert text == html_to_markdown(html)
        assert "code a\r\n  code b\rcode c" in text

    async def test_text_no_encoding_holds_comes_back_as_it_went(self) -> None:
        html = "<p>caf\u00e9 \U0001f600 lone \ud800 surrogate</p>"

        assert await _convert_html(html) == html_to_markdown(html)

    async def test_the_server_never_parses_the_html(self) -> None:
        def refuse(html: str) -> str:
            raise AssertionError("parsed in the server")

        with patch("printer.support.text.html_to_markdown", refuse):
            assert await _convert_html("<p>Worker text.</p>") == "Worker text."

    async def test_a_page_the_parser_cannot_take_is_a_tool_error(self) -> None:
        nested = "<div>" * 20_000 + "deep" + "</div>" * 20_000

        with pytest.raises(ToolError, match=r"^Failed to parse html: RecursionError"):
            await _convert_html(nested)

    async def test_a_page_whose_budget_ends_its_read_was_kept_waiting(self) -> None:
        """Its budget, less than its own cap, ran out mostly in the queue ahead of it."""
        with (
            capture_logs() as logs,
            _stand_in_workers(html="exec sleep 60") as spawned,
            pytest.raises(NotReadError) as raised,
        ):
            await _convert_html("<p>Never read.</p>", budget_s=1)

        assert spawned[0].returncode == -signal.SIGKILL
        assert str(raised.value) == ("The reader was busy with other documents. Try again shortly.")
        [busy] = [log for log in logs if log["event"] == "document_worker_busy"]
        assert busy["read_s"] > 0
        assert not [log for log in logs if log["event"] == "document_worker_timed_out"]

    async def test_a_page_read_runs_out_at_its_own_cap_not_the_whole_budget(self) -> None:
        started = time.monotonic()
        with (
            patch("printer.support.documents._HTML_RUN_S", 0.5),
            _stand_in_workers(html="exec sleep 60") as spawned,
            pytest.raises(ToolError, match="reading its text timed out"),
        ):
            await _convert_html("<p>Never read.</p>", budget_s=30)

        assert time.monotonic() - started < 5
        assert spawned[0].returncode == -signal.SIGKILL

    async def test_a_page_reads_its_cap_in_full_after_waiting_for_the_reader(self) -> None:
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()
        document = _writes({"document": "Read."})

        async def hold_the_reader() -> None:
            async with converter._html_slot:
                await asyncio.sleep(0.5)

        with (
            patch("printer.support.documents._HTML_RUN_S", 1.0),
            _stand_in_workers(html=f"sleep 0.8; {document}"),
        ):
            holder = asyncio.create_task(hold_the_reader())
            await asyncio.sleep(0)
            read = await _convert_page(converter, "<p>x</p>", deadline=loop.time() + 30)
            await holder

        assert read == "Read."

    async def test_other_documents_do_not_wait_behind_a_page(self) -> None:
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()

        with _stand_in_workers(
            html="exec sleep 60",
            office=_writes({"document": "Sheet."}),
            image=_writes({"document": "Text."}),
        ):
            page = asyncio.create_task(
                _convert_page(converter, "<p>x</p>", deadline=loop.time() + 30)
            )
            await asyncio.sleep(0.3)  # the page's read holds its reader
            office = await converter.office(b"PK\x03\x04", "xlsx", deadline=loop.time() + 1)
            image = await converter.image(b"img", deadline=loop.time() + 1)
            page.cancel()
            with pytest.raises(asyncio.CancelledError):
                await page

        assert (office, image) == ("Sheet.", "Text.")

    async def test_a_page_read_past_its_own_memory_cap_is_too_large(self) -> None:
        held = _HTML_MEMORY_CAP + 1
        assert held < _WORKER_MEMORY_CAP  # what another document's read may hold
        with (
            patch("printer.support.documents.process_memory_bytes", return_value=held),
            _stand_in_workers(html="exec sleep 60") as spawned,
            pytest.raises(ToolError) as raised,
        ):
            await _convert_html("<p>Never read.</p>", budget_s=30)

        assert spawned[0].returncode == -signal.SIGKILL
        assert not isinstance(raised.value, NotReadError)  # the same page fails the same way
        assert str(raised.value) == (
            "Failed to parse html: the page is too large for the reader. Fetch a narrower URL."
        )

    @_linux_only
    async def test_a_worker_still_a_copy_of_its_parent_is_not_read_as_the_page(self) -> None:
        # Until its exec a spawned worker is a copy of the server, which can be past the cap.
        cap = 100_000_000
        parent = b"x" * (2 * cap)
        spawn = asyncio.create_subprocess_exec

        async def spawn_held_before_exec(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            return await spawn(*args, preexec_fn=_hold_before_exec, **kwargs)

        with (
            patch("printer.support.documents._HTML_MEMORY_CAP", cap),
            patch("printer.support.documents._MEMORY_POLL_S", 0.02),
            patch("asyncio.create_subprocess_exec", spawn_held_before_exec),
        ):
            text = await _convert_html("<p>Read whole.</p>")

        assert len(parent) > cap
        assert text == html_to_markdown("<p>Read whole.</p>")

    @_linux_only
    async def test_a_worker_past_the_cap_after_its_exec_is_killed(self) -> None:
        cap = 100_000_000
        grow = f"import time; held = b'x' * {2 * cap}; time.sleep(60)"
        with (
            patch("printer.support.documents._HTML_MEMORY_CAP", cap),
            _stand_in_workers(
                html=f"exec {shlex.quote(sys.executable)} -c {shlex.quote(grow)}"
            ) as spawned,
            capture_logs() as logs,
            pytest.raises(ToolError, match="too large for the reader"),
        ):
            await _convert_html("<p>Never read.</p>", budget_s=30)

        assert spawned[0].returncode == -signal.SIGKILL
        [over] = [log for log in logs if log["event"] == "document_worker_over_memory"]
        assert over["memory_mb"] > over["cap_mb"]

    async def test_a_cancelled_conversion_leaves_no_worker_running(self) -> None:
        with _stand_in_workers(html="exec sleep 60") as spawned:
            task = asyncio.create_task(_convert_html("<p>Never read.</p>"))
            async with asyncio.timeout(10):
                while not spawned:
                    assert not task.done(), task
                    await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert spawned[0].returncode == -signal.SIGKILL


async def _read_image(body: bytes, budget_s: float = 60.0) -> str:
    deadline = asyncio.get_running_loop().time() + budget_s
    return await DocumentConverter(make_settings()).image(body, deadline=deadline)


class TestImageConverter:
    """How each way an image worker ends reaches the caller; tests/test_ocr.py reads
    real images."""

    async def test_model_load_failure_is_ocr_unavailable(self) -> None:
        with (
            _stand_in_workers(image=_writes({"unavailable": "ImportError: no onnxruntime"})),
            pytest.raises(OcrUnavailableError, match="no onnxruntime"),
        ):
            await _read_image(b"img")

    async def test_crash_is_a_clean_error(self) -> None:
        with (
            _stand_in_workers(image="kill -SEGV $$"),
            pytest.raises(ToolError) as raised,
        ):
            await _read_image(b"img")

        assert str(raised.value) == (
            "Failed to parse image: the IMAGE reader crashed — the document may be malformed. "
            "Try a different source."
        )

    async def test_hang_is_killed_at_the_deadline(self) -> None:
        with (
            _stand_in_workers(image="exec sleep 60") as spawned,
            pytest.raises(ToolError, match="reading its text timed out"),
        ):
            await _read_image(b"img", budget_s=0.5)

        assert spawned[0].returncode == -signal.SIGKILL


class _SpawnedError(Exception):
    """Stops a test at the worker's spawn."""


def _marked(pages: str) -> str:
    """The start of the reader's marker before *pages* that didn't get the full read."""
    return f"[{pages} below:"


async def _convert(
    body: bytes, *, max_chars: int = 100_000, budget_s: float = 60.0
) -> tuple[str, PageSpan]:
    deadline = asyncio.get_running_loop().time() + budget_s
    return await DocumentConverter(make_settings()).pdf(
        body, max_chars=max_chars, deadline=deadline
    )


def _writes(*records: dict[str, Any]) -> str:
    """A stand-in worker script that writes *records* as the worker does."""
    lines = "".join(json.dumps(record) + "\n" for record in records)
    return f"printf %s {shlex.quote(lines)}"


def _page_record(
    number: int, text: str, error: str | None = None, *, full: bool = True
) -> dict[str, Any]:
    """What a full read writes for page *number* (0-based)."""
    return {"page": number, "text": text, "full": full, "seconds": 0.1, "error": error}


def _pdf_then(then: str, page_count: int, *texts: str) -> str:
    """A stand-in worker script: write what a full read writes for a document of
    *page_count* pages through *texts*, then run *then*."""
    pages = (_page_record(n, t) for n, t in enumerate(texts))
    opened = {"page_count": page_count, "marker": "[{pages} marked.]"}
    return f"{_writes(opened, *pages)}; {then}"


@contextmanager
def _stand_in_workers(**scripts: str) -> Iterator[list[asyncio.subprocess.Process]]:
    """Run a shell script in place of the worker of each named mode (pdf, pdf_text,
    office, image); the others run for real. Yields every worker spawned, in order."""
    spawned: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec

    async def spawn_worker(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        script = scripts.get(args[4])
        if script is not None:
            args = ("/bin/sh", "-c", script)
        proc = await spawn(*args, **kwargs)
        spawned.append(proc)
        return proc

    with patch("asyncio.create_subprocess_exec", spawn_worker):
        yield spawned


_PARSER_MODULES = (
    "pypdfium2",
    "pypdfium2_raw",
    "markitdown",
    "rapidocr",
    "onnxruntime",
    "cv2",
    "PIL",
)


def _imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


class TestPdfConverter:
    """Runs the real worker process; tests/test_pdf_reader.py covers the reader itself."""

    async def test_the_full_reads_slot_is_held_through_the_text_read(self) -> None:
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()
        text_read = _writes(
            {"page_count": 2, "marker": "[{pages} marked.]"},
            _page_record(1, "Second page.", full=False),
        )
        with _stand_in_workers(
            pdf=_pdf_then("true", 2, "First page."), pdf_text=f"sleep 0.5; {text_read}"
        ) as spawned:
            task = asyncio.create_task(
                converter.pdf(text_pdf("x"), max_chars=1_000, deadline=loop.time() + 30)
            )
            async with asyncio.timeout(10):
                while len(spawned) < 2:
                    assert not task.done(), task
                    await asyncio.sleep(0.01)
            held_through_the_text_read = converter._pdf_slot.locked()
            text, span = await task

        assert held_through_the_text_read
        assert not converter._pdf_slot.locked()
        assert span == PageSpan(2, 2)
        assert "Second page." in text

    @pytest.mark.parametrize("cancelled_in", ["full read", "text read"])
    async def test_a_cancelled_read_leaves_no_worker_running(self, cancelled_in: str) -> None:
        scripts = (
            {"pdf": "exec sleep 60"}
            if cancelled_in == "full read"
            else {"pdf": _pdf_then("true", 2, "First page."), "pdf_text": "exec sleep 60"}
        )
        with _stand_in_workers(**scripts) as spawned:
            task = asyncio.create_task(_convert(text_pdf("x"), max_chars=1_000))
            async with asyncio.timeout(10):
                while len(spawned) < len(scripts):
                    assert not task.done(), task
                    await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert spawned[-1].returncode == -signal.SIGKILL

    async def test_full_document(self) -> None:
        text, span = await _convert(text_pdf("Alpha page.", "Bravo page.", "Charlie page."))

        assert span == PageSpan(3, 3)
        assert not span.truncated
        assert text.index("Alpha") < text.index("Bravo") < text.index("Charlie")
        assert " below:" not in text

    async def test_stops_once_pages_reach_max_chars(self) -> None:
        body = text_pdf(*(f"Page {n} " + "lorem ipsum " * 80 for n in range(1, 7)))

        text, span = await _convert(body, max_chars=2_000)

        assert span == PageSpan(3, 6)
        assert span.describe() == "pages 1\u20133 of 6"
        assert "Page 3" in text
        assert "Page 4" not in text

    async def test_scanned_page_is_read_by_ocr(self) -> None:
        body = joined_pdf(text_pdf("Typed cover page."), image_pdf("QUARTERLY REVENUE"))

        text, span = await _convert(body)

        assert span == PageSpan(2, 2)
        assert text.index("Typed cover page.") < text.index("QUARTERLY REVENUE")
        assert " below:" not in text

    async def test_deadline_kills_worker_and_keeps_finished_pages(self) -> None:
        # A stand-in worker finishes two pages and stalls, so the deadline lands
        # after page 2 however slow the real worker's cold start is.
        body = text_pdf("Intro page.", "Summary page.", "Dense page.", "Appendix page.")
        stalls = _pdf_then("exec sleep 60", 4, "Intro page.", "Summary page.")

        with _stand_in_workers(pdf=stalls) as spawned:
            text, span = await _convert(body, budget_s=3.0)

        assert spawned[0].returncode == -signal.SIGKILL
        assert span == PageSpan(4, 4)
        before, marker, after = text.partition(_marked("Pages 3\u20134"))
        assert marker
        assert "Intro page." in before
        assert "Summary page." in before
        assert "Appendix page." in after

    async def test_blank_document_is_an_error(self) -> None:
        with pytest.raises(ToolError, match=r"no extractable text — it may be scanned"):
            await _convert(text_pdf("", ""))

    async def test_deadline_passing_in_queue_gives_the_text_read(self) -> None:
        converter = DocumentConverter(make_settings())
        body = text_pdf("Queued first page.", "Queued second page.")
        loop = asyncio.get_running_loop()

        async with converter._pdf_slot:  # another conversion holds the worker
            text, span = await converter.pdf(body, max_chars=100_000, deadline=loop.time() + 0.2)

        assert span == PageSpan(2, 2)
        marker, _, pages = text.partition("\n\n")
        assert marker.startswith(_marked("Pages 1\u20132"))
        assert pages.startswith("Queued first page.")

    async def test_unreadable_pdf_is_an_error_naming_no_path(self) -> None:
        with pytest.raises(ToolError) as raised:
            await _convert(b"not a pdf at all")

        assert str(raised.value).startswith("Failed to parse pdf: ")
        assert "document.pdf" not in str(raised.value)
        assert "printer-pdf-" not in str(raised.value)

    async def test_server_process_never_loads_a_parser(self) -> None:
        """Every document and image is parsed in a worker: this process holds the broker
        keys. Nor does it load the PDF reader."""
        full = joined_pdf(text_pdf("Read page."), image_pdf("OCR PAGE"))
        queued = text_pdf("Queued page.")
        docx = _build_minimal_docx("Office text.")
        png = image_png("Image text")
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()

        blocked = (*_PARSER_MODULES, "printer.support.pdf_reader")
        with patch.dict(sys.modules, dict.fromkeys(blocked)):
            text, _ = await converter.pdf(full, max_chars=100_000, deadline=loop.time() + 60)
            assert "Read page." in text and "OCR PAGE" in text
            async with converter._pdf_slot:
                text, _ = await converter.pdf(queued, max_chars=100_000, deadline=loop.time() + 0.2)
            assert "Queued page." in text
            with pytest.raises(ToolError, match="Failed to parse pdf: "):
                await converter.pdf(b"%PDF-1.4 junk", max_chars=100, deadline=loop.time() + 60)
            office = await converter.office(docx, "docx", deadline=loop.time() + 60)
            assert "Office text." in office
            assert await OcrEngine(converter).transcribe(png) == "Image text"

    def test_only_the_worker_and_the_reader_import_a_parser(self) -> None:
        src = PROJECT_ROOT / "src"
        importers = {
            path.relative_to(src).as_posix()
            for path in src.rglob("*.py")
            for node in ast.walk(ast.parse(path.read_text()))
            if any(name.split(".")[0] in _PARSER_MODULES for name in _imported_modules(node))
        }

        assert importers == {"printer/support/document_worker.py", "printer/support/pdf_reader.py"}

    async def test_worker_opens_its_file_by_name_with_no_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ALPACA_SECRET_KEY", "sentinel-secret")
        real = asyncio.create_subprocess_exec

        with patch("asyncio.create_subprocess_exec", wraps=real) as spawn:
            await _convert(text_pdf("Only page."))

        spawn.assert_called_once()
        assert spawn.call_args.args == (
            sys.executable,
            "-I",
            "-m",
            "printer.support.document_worker",
            "pdf",
            "document.pdf",
            "0",
            "100000",
        )
        assert spawn.call_args.kwargs["cwd"].name.startswith("printer-pdf-")
        env = spawn.call_args.kwargs["env"]
        allowed = {
            "PATH",
            "HOME",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "TESSDATA_PREFIX",
            "MALLOC_ARENA_MAX",
            "ORT_DISABLE_TELEMETRY",
        }
        assert set(env) <= allowed
        assert "sentinel-secret" not in env.values()
        # Importing printer set it; the worker's onnxruntime must not upload telemetry.
        assert env["ORT_DISABLE_TELEMETRY"] == "1"

    async def test_a_confined_worker_execs_through_the_shim_granted_its_own_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """In the container the worker starts through the Landlock shim, granted only
        its per-call dir (its cwd and TMPDIR), with its env still the allowlist's."""
        sandbox_layout(tmp_path / "home", monkeypatch)
        spawned: dict[str, Any] = {}

        async def capture(*argv: str, **kwargs: Any) -> None:
            spawned.update(kwargs, argv=argv)
            raise _SpawnedError

        converter = DocumentConverter(confined_settings())
        deadline = asyncio.get_running_loop().time() + 30
        with (
            patch("asyncio.create_subprocess_exec", side_effect=capture),
            pytest.raises(_SpawnedError),
        ):
            await converter.pdf(text_pdf("x"), max_chars=100, deadline=deadline)

        argv, env, work = spawned["argv"], spawned["env"], spawned["cwd"]
        assert argv[:3] == (str(SHIM), "-I", "-m")
        policy = json.loads(env.pop(POLICY_ENV))
        assert (policy["exec"], policy["rw"]) == (sys.executable, [str(work)])
        assert env["TMPDIR"] == str(work)
        assert set(env) <= set(_WORKER_ENV_KEYS)

    async def test_full_read_crash_falls_back_to_the_text_read(self) -> None:
        body = text_pdf("Cover page.", "Second page.", "Third page.")
        crashes = _pdf_then("kill -SEGV $$", 3, "Cover page.")

        with _stand_in_workers(pdf=crashes) as spawned:
            text, span = await _convert(body)

        assert spawned[0].returncode == -signal.SIGSEGV
        assert span == PageSpan(3, 3)
        before, marker, after = text.partition(_marked("Pages 2\u20133"))
        assert marker
        assert "Cover page." in before
        assert "Second page." in after
        assert "Third page." in after

    async def test_reader_crash_is_a_clean_error(self) -> None:
        with (
            _stand_in_workers(pdf="kill -SEGV $$", pdf_text="kill -SEGV $$"),
            pytest.raises(ToolError) as raised,
        ):
            await _convert(text_pdf("Never read."))

        assert str(raised.value) == (
            "Failed to parse pdf: the PDF reader crashed — the document may be malformed. "
            "Try a different source."
        )

    async def test_reader_hang_is_killed_with_a_clean_error(self) -> None:
        body = text_pdf("Never read.")
        with (
            patch("printer.support.documents._TEXT_TIMEOUT_S", 0.5),
            _stand_in_workers(pdf="exec sleep 60", pdf_text="exec sleep 60") as spawned,
            pytest.raises(ToolError) as raised,
        ):
            await _convert(body, budget_s=0.5)

        assert [proc.returncode for proc in spawned] == [-signal.SIGKILL, -signal.SIGKILL]
        assert str(raised.value) == (
            "Failed to parse pdf: reading its text timed out — the document may be malformed. "
            "Try a different source."
        )

    async def test_the_text_read_reads_in_the_slot_the_full_read_held(self) -> None:
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()

        with (
            patch("printer.support.documents._TEXT_TIMEOUT_S", 5),
            _stand_in_workers(pdf=_writes({"page_count": 1, "marker": "[{pages} marked.]"})),
        ):
            async with converter._quick_slot:  # an Office file's read holds it
                text, span = await converter.pdf(
                    text_pdf("Plain page."), max_chars=1000, deadline=loop.time() + 30
                )

        assert "Plain page." in text
        assert span == PageSpan(1, 1)

    async def test_text_read_waiting_past_its_timeout_says_the_reader_was_busy(self) -> None:
        """The wait for the quick slot counts toward the text read's one timeout."""
        converter = DocumentConverter(make_settings())
        loop = asyncio.get_running_loop()

        with (
            patch("printer.support.documents._TEXT_TIMEOUT_S", 0.3),
            pytest.raises(NotReadError, match="The reader was busy"),
        ):
            async with converter._pdf_slot, converter._quick_slot:
                await converter.pdf(text_pdf("Never read."), max_chars=100, deadline=loop.time())

    async def test_worker_over_the_memory_cap_is_killed_with_a_clean_error(self) -> None:
        over_cap = _WORKER_MEMORY_CAP + 1
        started = time.monotonic()
        with (
            patch("printer.support.documents.process_memory_bytes", return_value=over_cap),
            _stand_in_workers(pdf="exec sleep 60", pdf_text="exec sleep 60") as spawned,
            pytest.raises(ToolError) as raised,
        ):
            await _convert(text_pdf("Never read."), budget_s=30)

        assert time.monotonic() - started < 10  # the cap, not the deadline, ended both
        assert [proc.returncode for proc in spawned] == [-signal.SIGKILL, -signal.SIGKILL]
        assert str(raised.value) == (
            "Failed to parse pdf: the PDF reader crashed — the document may be malformed. "
            "Try a different source."
        )

    async def test_conversion_log_names_what_went_wrong_on_each_page(self) -> None:
        worker = _writes(
            {"page_count": 3, "marker": "[{pages} marked.]"},
            _page_record(0, "Cover page."),
            _page_record(1, "Week 1.1", "RuntimeError: picture OCR failed"),
            _page_record(2, "Week 1.1", "MemoryError: page render failed", full=False),
        )
        with _stand_in_workers(pdf=worker), capture_logs() as logs:
            text, _ = await _convert(text_pdf("Never read."))

        assert text.endswith("[Page 3 marked.]\n\nWeek 1.1")
        [converted] = [log for log in logs if log["event"] == "pdf_converted"]
        assert converted["page_errors"] == {
            2: "RuntimeError: picture OCR failed",
            3: "MemoryError: page render failed",
        }

    async def test_conversion_log_bounds_the_errors_it_names(self) -> None:
        pages = (_page_record(n, "Page.", "x" * 1_000) for n in range(25))
        with (
            _stand_in_workers(
                pdf=_writes({"page_count": 25, "marker": "[{pages} marked.]"}, *pages)
            ),
            capture_logs() as logs,
        ):
            await _convert(text_pdf("Never read."))

        [converted] = [log for log in logs if log["event"] == "pdf_converted"]
        assert converted["page_errors"] == dict.fromkeys(range(1, 21), "x" * 300)
        assert converted["more_page_errors"] == 5

    async def test_conversion_log_reports_the_highest_memory_reading(self) -> None:
        readings = iter([200_000_000, 500_000_000, 300_000_000])
        with (
            patch(
                "printer.support.documents.process_memory_bytes", lambda pid: next(readings, None)
            ),
            patch("printer.support.documents._MEMORY_POLL_S", 0.01),
            _stand_in_workers(pdf=_pdf_then("sleep 0.5", 1, "Read in full.")),
            structlog.testing.capture_logs() as logs,
        ):
            await _convert(text_pdf("Never read."))

        [converted] = [log for log in logs if log["event"] == "pdf_converted"]
        assert converted["peak_mb"] == 500


class TestAssemble:
    def test_empty_pages_are_dropped_but_counted_in_runs(self) -> None:
        text = _assemble(
            [
                _Page("Full one", True, None),
                _Page("", False, None),
                _Page("Text three", False, None),
                _Page("  \n", False, None),
            ],
            "[{pages} marked.]",
        )

        assert text == "Full one\n\n[Page 3 marked.]\n\nText three"

    def test_a_run_of_marked_pages_gets_one_marker(self) -> None:
        text = _assemble(
            [_Page("One", False, None), _Page("Two", False, None), _Page("Three", True, None)],
            "[{pages} marked.]",
        )

        assert text == "[Pages 1\u20132 marked.]\n\nOne\n\nTwo\n\nThree"

    def test_corrupted_text_is_rejected(self) -> None:
        with pytest.raises(ToolError, match=r"corrupted"):
            _assemble([_Page("valid start\x00binary leak", True, None)], "[{pages}]")


class TestLooksCorrupted:
    def test_clean_markdown_passes(self) -> None:
        assert not _looks_corrupted("# Title\n\nNormal prose with punctuation.")

    def test_null_byte_caught(self) -> None:
        assert _looks_corrupted("hello\x00world")

    def test_high_control_char_ratio_caught(self) -> None:
        # 1880 + 120 = 2000 sample chars, 6% non-printable → over 5% threshold
        text = " " * 1880 + "\x01\x02\x03\x04\x05\x06" * 20
        assert _looks_corrupted(text)

    def test_low_control_char_ratio_passes(self) -> None:
        # ~1% control chars — under threshold
        text = "x" * 1990 + "\x01" * 10
        assert not _looks_corrupted(text)

    def test_empty_passes(self) -> None:
        assert not _looks_corrupted("")

    def test_tabs_and_newlines_dont_count(self) -> None:
        text = "line one\nline two\tcolumn\n" * 100
        assert not _looks_corrupted(text)


class TestIsImageOnly:
    def test_ms_outlook_shape_detected(self) -> None:
        text = (
            "<!-- Slide number: 1 -->\n\n![](Picture6.jpg)\n\n"
            "<!-- Slide number: 2 -->\n\n![](Picture2.jpg)\n"
        )
        assert _is_image_only(text)

    def test_deck_with_prose_not_detected(self) -> None:
        text = (
            "<!-- Slide number: 1 -->\n\n# Q3 Earnings\n\n![](title.jpg)\n\n"
            "Revenue grew 18% year-over-year, driven by AI cloud services."
        )
        assert not _is_image_only(text)

    def test_no_images_not_detected(self) -> None:
        """Pure-text doc with no image refs is never image-only."""
        assert not _is_image_only("short")
        assert not _is_image_only("")

    def test_lightly_captioned_not_detected(self) -> None:
        """An image with a real caption (>50 chars of prose) is not image-only."""
        text = "![](chart.jpg)\n\nRevenue by segment: cloud $30B (+25%), productivity $25B (+12%)."
        assert not _is_image_only(text)


def _build_minimal_docx(text: str) -> bytes:
    """Build a minimal valid .docx containing one paragraph with `text`."""
    import zipfile

    document_xml = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    content_types = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        "<?xml version='1.0' encoding='UTF-8' standalone='yes'?>"
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def _read_whole_page(html: str, *, whole: bool) -> tuple[str, None]:
    """``WebFetchClient.markdown`` for a mocked client: the page converted whole."""
    return html_to_markdown(html), None


def _served(response: Any) -> AsyncMock:
    """A session ``get`` that writes *response*'s body through the request's
    ``content_callback``, as curl does, and returns *response*."""
    body = response.content if isinstance(response.content, bytes) else b""
    if not body and isinstance(response.text, str):
        body = response.text.encode()

    async def get(url: str, **kwargs: Any) -> Any:
        if body:
            kwargs["content_callback"](body)
        return response

    return AsyncMock(side_effect=get)


@contextmanager
def _serving_locally(
    body: bytes, *, gzipped: bool = False, content_type: str = "text/plain; charset=utf-8"
) -> Iterator[str]:
    """A loopback server that sends *body* chunked, or gzip-encoded (its unpacked size
    unknown until read); yields its URL."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            if gzipped:
                packed = gzip.compress(body)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(packed)))
                self.end_headers()
                self.wfile.write(packed)
                return
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                for at in range(0, len(body), 65_536):
                    chunk = body[at : at + 65_536]
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


class TestBodyLimit:
    """Runs the real curl session against a loopback server."""

    @pytest.mark.parametrize("gzipped", [False, True], ids=["chunked", "gzip"])
    async def test_a_body_past_the_limit_is_kept_to_it_and_the_transfer_stops(
        self, gzipped: bool
    ) -> None:
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 100_000),
            _serving_locally(b"x" * 5_000_000, gzipped=gzipped) as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})

        assert download.cut
        assert download.resp.status_code == 200
        assert download.resp.content == b"x" * 100_000
        assert download.resp.text == "x" * 100_000

    async def test_an_image_cut_at_the_limit_is_an_error(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 5_000_000
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 2_000_000),
            _serving_locally(png, content_type="image/png") as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})
            with pytest.raises(ToolError, match=r"the image runs past 2 MB, more than fetch"):
                await _client()._process(download)

    async def test_a_cut_response_is_freed_with_the_fetch(self) -> None:
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 100_000),
            _serving_locally(b"x" * 5_000_000) as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})
                response = weakref.ref(download.resp)
                del download
                gc.collect()

                assert response() is None  # not held by the session until its next request

    async def test_a_body_within_the_limit_is_read_whole(self) -> None:
        with _serving_locally(b"y" * 300_000) as url:
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})

        assert not download.cut
        assert download.resp.content == b"y" * 300_000

    async def test_a_text_page_cut_at_the_limit_says_how_much_it_read(self) -> None:
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 2_000_000),
            _serving_locally(b"z" * 5_000_000) as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})
            fetched = await _client()._process(download)

        assert fetched.content == "z" * 2_000_000
        assert fetched.cut == "the page's first 2 MB"

    async def test_a_document_cut_at_the_limit_is_an_error(self) -> None:
        pdf = text_pdf("Annual report.") + b" " * 5_000_000
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 2_000_000),
            _serving_locally(pdf, content_type="application/pdf") as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})
            with pytest.raises(ToolError, match=r"the pdf runs past 2 MB, more than fetch_webpage"):
                await _client()._process(download)


class TestHtmlLimit:
    async def test_html_past_the_limit_is_read_to_it_and_says_what_it_read(self) -> None:
        html = "<p>" + "word " * 5_000 + "</p>"

        with patch("printer.mcp.tools.research.web_fetch._MAX_HTML_CHARS", 1_000):
            text, cut = await _client().markdown(html, whole=True)

        assert text == html_to_markdown(html[:1_000])
        assert cut == "the page's first 1,000 of 25,007 characters of HTML"

    async def test_html_up_to_the_limit_is_read_whole(self) -> None:
        html = "<p>" + "word " * 199 + "</p>"

        with patch("printer.mcp.tools.research.web_fetch._MAX_HTML_CHARS", len(html)):
            read = await _client().markdown(html, whole=True)

        assert read == (html_to_markdown(html), None)

    async def test_a_page_of_the_widest_characters_comes_back_whole_at_the_limit(self) -> None:
        html = "<p>" + "\U0001f600" * (_MAX_HTML_CHARS - 3)

        assert await _client().markdown(html, whole=True) == (html_to_markdown(html), None)

    async def test_a_page_cut_at_the_body_limit_says_how_much_it_read(self) -> None:
        html = b"<p>" + b"word " * 1_000_000 + b"</p>"
        with (
            patch("printer.mcp.tools.research.web_fetch._MAX_BODY_BYTES", 2_000_000),
            patch("printer.mcp.tools.research.web_fetch._MAX_HTML_CHARS", 1_000_000),
            _serving_locally(html, content_type="text/html; charset=utf-8") as url,
        ):
            async with AsyncSession(timeout=30) as session:
                download = await WebFetchClient._checked_get(session, url, {})
            fetched = await _client()._process(download)

        assert download.cut
        assert fetched.content == html_to_markdown(html[:1_000_000].decode())
        assert fetched.cut == "the page's first 1,000,000 characters of HTML"


_CUT = "the page's first 4,000,000 of 4,600,000 characters of HTML"


class TestCutPages:
    """A page read in part says so in the envelope, the coverage and the answer."""

    def test_a_short_cut_page_is_truncated_and_covers_the_text_read(self) -> None:
        window = _window("Results", None, _CUT)

        assert window == _Window(
            "Results",
            f"the text of {_CUT}",
            f"[TRUNCATED \u2014 covers the text of {_CUT}. Fetch a narrower URL for the rest.]",
        )

    def test_a_cut_page_past_the_window_says_both_in_one_statement(self) -> None:
        window = _window("x" * 1_806_052, None, _CUT)

        assert window.text == "x" * _MAX_WEBPAGE_CHARS
        assert window.truncation_marker == (
            "[TRUNCATED \u2014 covers the first 100,000 of 1,806,052 characters of text from "
            f"{_CUT}. Fetch a narrower URL for the rest.]"
        )

    async def test_the_envelope_counts_the_text_and_marks_it_truncated(self) -> None:
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "Results", "https://cut.example/p", cut=_CUT)
        )

        with (
            _cache_env(run_ctx, mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._web_completion",
                AsyncMock(return_value="relevant"),
            ),
        ):
            result = await fetch_webpage("https://cut.example/p", ctx)

        body, attrs = _parse_webpage_envelope(result)
        assert attrs["chars"] == "7"
        assert attrs["truncated"] == "true"
        assert body == (
            f"Results\n\n[TRUNCATED \u2014 covers the text of {_CUT}. "
            "Fetch a narrower URL for the rest.]"
        )

    async def test_an_answer_from_a_cut_page_says_what_it_covers(self) -> None:
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "Results", "https://cut.example/p", cut=_CUT)
        )
        completion = AsyncMock(return_value="VERDICT: relevant\nNot in the portion read.")

        with (
            _cache_env(run_ctx, mock_client),
            patch("printer.mcp.tools.research.web_fetch._web_completion", completion),
        ):
            result = await fetch_webpage("https://cut.example/p", ctx, query="Q3 revenue?")

        assert isinstance(result, WebpageContent)
        assert result.truncated
        assert result.content_length == 7
        assert result.content == (
            f"[Answer covers the text of {_CUT}; the rest of the document was not read.]\n\n"
            "Not in the portion read."
        )
        assert f"The content below is only the text of {_CUT}" in completion.call_args.args[3]


class TestWebFetchClient:
    async def test_fetch_converts_html_to_markdown(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "<h1>Title</h1><p>Content here.</p>"
        mock_response.headers = {"content-type": "text/html; charset=utf-8"}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com/article"

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        fetched = await client.fetch("https://example.com/article")
        kind, content, final_url = fetched.kind, fetched.content, fetched.final_url

        assert kind == "html"
        assert "Title" in content
        assert final_url == "https://example.com/article"
        assert "Content here." in content
        # Fetched the URL itself
        mock_http.get.assert_called_once_with(
            "https://example.com/article", headers={}, content_callback=ANY
        )

    async def test_fetch_returns_plain_text_as_is(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "Plain text content"
        mock_response.headers = {"content-type": "text/plain"}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com/data.txt"

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        assert await client.fetch("https://example.com/data.txt") == FetchResult(
            "text",
            "Plain text content",
            "https://example.com/data.txt",
        )

    async def test_fetch_converts_xhtml_to_markdown(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "<p>XHTML content</p>"
        mock_response.headers = {"content-type": "application/xhtml+xml; charset=utf-8"}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com/page.xhtml"

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        fetched = await client.fetch("https://example.com/page.xhtml")
        kind, content, final_url = fetched.kind, fetched.content, fetched.final_url

        assert kind == "html"
        assert "XHTML content" in content
        assert final_url == "https://example.com/page.xhtml"

    async def test_fetch_treats_no_content_type_as_html(self) -> None:
        mock_response = MagicMock()
        mock_response.text = "<p>Content</p>"
        mock_response.headers = {}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com"

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        fetched = await client.fetch("https://example.com")
        kind, content, final_url = fetched.kind, fetched.content, fetched.final_url

        assert kind == "html"
        assert "Content" in content
        assert final_url == "https://example.com"

    async def test_fetch_429_without_retry_after_is_blocked_not_throttled(self) -> None:
        """A 429 naming no wait is a refusal: one request, no sleeps.

        Deliberately runs without a patched ``asyncio.sleep`` — if an in-place
        retry is ever reintroduced this test slows down instead of passing.
        """
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "blocked",
                response=MagicMock(
                    url="https://example.com", status_code=429, headers={}, text="challenge"
                ),
            )
        )

        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError) as exc:
            await client.fetch("https://example.com")

        assert exc.value.status == 429
        assert "rate limit" not in str(exc.value).lower()
        assert mock_http.get.await_count == 1

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_fetch_429_short_retry_after_is_waited_out(self, sleep: AsyncMock) -> None:
        """A named short wait is a genuine throttle — honored in place."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "slow down",
                response=MagicMock(
                    url="https://example.com",
                    status_code=429,
                    headers={"retry-after": "2"},
                    text="",
                ),
            )
        )

        client = _client(http=mock_http)
        with pytest.raises(ToolError) as exc:
            await client.fetch("https://example.com")

        assert not isinstance(exc.value, _FetchBlockedError)  # terminal
        assert mock_http.get.await_count == 3
        assert 2.0 <= sleep.await_args_list[0].args[0] <= 2.5

    async def test_fetch_429_long_retry_after_fails_fast(self) -> None:
        """A long wait is handed back to the agent rather than slept on."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "slow down",
                response=MagicMock(
                    url="https://example.com",
                    status_code=429,
                    headers={"retry-after": "900"},
                    text="",
                ),
            )
        )

        client = _client(http=mock_http)
        with pytest.raises(ToolError, match=r"wait at least 60s") as exc:
            await client.fetch("https://example.com")

        assert not isinstance(exc.value, _FetchBlockedError)  # terminal
        assert mock_http.get.await_count == 1

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_fetch_http_server_error(self, _sleep: AsyncMock) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "server error", response=MagicMock(url="https://example.com", status_code=500)
            )
        )

        client = _client(http=mock_http)
        with pytest.raises(ToolError, match=r"HTTP 500 \(Internal Server Error\)"):
            await client.fetch("https://example.com")

    async def test_fetch_http_not_found_error(self) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "not found", response=MagicMock(url="https://example.com", status_code=404)
            )
        )

        client = _client(http=mock_http)
        with pytest.raises(ToolError, match=r"HTTP 404 \(Not Found\)"):
            await client.fetch("https://example.com")

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_fetch_http2_reset_retried_then_succeeds(self, _sleep: AsyncMock) -> None:
        """An HTTP/2 connection-reuse break clears on a fresh attempt."""
        # Plain text: the patched asyncio.sleep would spin a document worker's memory watch.
        ok = MagicMock(text="Recovered", headers={"content-type": "text/plain"})
        ok.url = "https://example.com"
        served = _served(ok)
        attempts = [curl_transport_error(CurlECode.HTTP2, "HTTP/2 stream 1 was not closed cleanly")]

        async def get(url: str, **kwargs: Any) -> Any:
            if attempts:
                raise attempts.pop()
            return await served(url, **kwargs)

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(side_effect=get)

        fetched = await _client(http=mock_http).fetch("https://example.com")

        assert "Recovered" in fetched.content
        assert mock_http.get.await_count == 2

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_fetch_persistent_transport_failure(self, _sleep: AsyncMock) -> None:
        """A transport failure is retried, then reported as one — never "HTTP 0"."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=curl_transport_error(
                CurlECode.HTTP2, "HTTP/2 stream 1 was not closed cleanly: PROTOCOL_ERROR (err 1)"
            )
        )

        with pytest.raises(ToolError) as exc:
            await _client(http=mock_http).fetch("https://example.com")

        assert str(exc.value) == (
            "Failed to fetch webpage: the connection failed before a complete response "
            "(curl 16: HTTP/2 stream 1 was not closed cleanly: PROTOCOL_ERROR (err 1))."
        )
        assert mock_http.get.await_count == 3

    @patch("printer.support.retry.asyncio.sleep", new_callable=AsyncMock)
    async def test_fetch_truncated_200_is_not_an_http_status(self, _sleep: AsyncMock) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=curl_transport_error(
                CurlECode.PARTIAL_FILE, "end of response with 5120 bytes missing", status=200
            )
        )

        with pytest.raises(ToolError, match=r"failed before a complete response") as exc:
            await _client(http=mock_http).fetch("https://example.com")

        assert "HTTP 200" not in str(exc.value)

    async def test_fetch_certificate_failure_not_retried(self) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=curl_transport_error(
                CurlECode.PEER_FAILED_VERIFICATION,
                "SSL certificate problem: unable to get local issuer certificate",
            )
        )

        with pytest.raises(ToolError) as exc:
            await _client(http=mock_http).fetch("https://example.com")

        assert str(exc.value) == (
            "Failed to fetch webpage: the site's TLS certificate couldn't be verified — "
            "fetches from this host will keep failing; use another source."
        )
        assert mock_http.get.await_count == 1

    async def test_fetch_url_libcurl_rejects_is_a_fetch_failure(self) -> None:
        """libcurl reports a URL it rejects as curl_cffi's base error, not a request error."""
        async with _client() as client:
            with pytest.raises(ToolError, match=r"^Failed to fetch webpage: URL rejected: "):
                await client.fetch("http://x.test:99999/")

    async def test_curl_error_without_curl_frame_reads_as_raised(self) -> None:
        """A base error that carries no curl code frame is reported as its own text."""

        async def get() -> None:
            raise CurlError("Cannot perform request on closed handle.")

        with pytest.raises(
            ToolError, match=r"^Failed to fetch webpage: Cannot perform request on closed handle\.$"
        ):
            await WebFetchClient._mapped_get(get(), url="http://x.test/")

    async def test_a_403_is_a_refusal(self) -> None:
        body_text = "Just a moment... cloudflare challenge"
        response = MagicMock(status_code=403, text=body_text)
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(side_effect=ce.HTTPError("forbidden", response=response))

        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError, match=r"HTTP 403") as raised:
            await client.fetch("https://example.com")
        assert raised.value.status == 403

    async def test_fetch_timeout_not_retried(self) -> None:
        """Timeouts fail immediately without retrying."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(side_effect=ce.ReadTimeout(""))

        client = _client(http=mock_http)
        with pytest.raises(ToolError, match="timed out"):
            await client.fetch("https://example.com")

        # Called exactly once — no retries for timeouts
        assert mock_http.get.call_count == 1

    async def test_fetch_routes_pdf_to_converter(self) -> None:
        mock_response = MagicMock()
        mock_response.content = b"%PDF-1.7\nfake-pdf-bytes"
        mock_response.headers = {"content-type": "application/pdf"}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com/report.pdf"
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)
        converter = AsyncMock(spec=DocumentConverter)
        converter.pdf = AsyncMock(return_value=("# Parsed PDF", PageSpan(10, 20)))
        loop = asyncio.get_running_loop()

        client = WebFetchClient(http=mock_http, documents=converter)
        before = loop.time()
        result = await client.fetch("https://example.com/report.pdf")

        (body,), kwargs = converter.pdf.await_args
        assert body == b"%PDF-1.7\nfake-pdf-bytes"
        assert kwargs["max_chars"] == _MAX_WEBPAGE_CHARS
        assert before + 120 <= kwargs["deadline"] <= loop.time() + 120
        assert result == FetchResult(
            "pdf", "# Parsed PDF", "https://example.com/report.pdf", pages=PageSpan(10, 20)
        )

    async def test_fetch_parses_pptx_via_magic_bytes(self) -> None:
        """Octet-stream + ZIP magic + ppt/ entry → routed to pptx parser."""
        body = _build_office_zip("ppt/presentation.xml")
        mock_response = MagicMock()
        mock_response.content = body
        mock_response.headers = {"content-type": "application/octet-stream"}
        mock_response.raise_for_status = MagicMock()
        mock_response.url = "https://example.com/deck.pptx"

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)
        converter = AsyncMock(spec=DocumentConverter)
        converter.office = AsyncMock(return_value="slide text")
        loop = asyncio.get_running_loop()

        client = WebFetchClient(http=mock_http, documents=converter)
        before = loop.time()
        result = await client.fetch("https://example.com/deck.pptx")

        (office_body, kind), kwargs = converter.office.await_args
        assert (office_body, kind) == (body, "pptx")
        assert before + 120 <= kwargs["deadline"] <= loop.time() + 120
        assert result == FetchResult("pptx", "slide text", "https://example.com/deck.pptx")

    async def test_fetch_image_signals_image_content(self) -> None:
        """Image responses raise the internal _ImageContentError carrying bytes."""
        png = b"\x89PNG\r\n\x1a\n" + b"rest"
        mock_response = MagicMock()
        mock_response.content = png
        mock_response.headers = {"content-type": "image/png"}
        mock_response.raise_for_status = MagicMock()

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        with pytest.raises(_ImageContentError) as exc:
            await client.fetch("https://example.com/logo.png")
        assert exc.value.media_type == "image/png"
        assert exc.value.data == png

    async def test_fetch_image_sniffed_from_octet_stream(self) -> None:
        """A mislabeled octet-stream image is detected by magic bytes."""
        jpeg = b"\xff\xd8\xff" + b"jpegbody"
        mock_response = MagicMock()
        mock_response.content = jpeg
        mock_response.headers = {"content-type": "application/octet-stream"}
        mock_response.raise_for_status = MagicMock()

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        with pytest.raises(_ImageContentError) as exc:
            await client.fetch("https://example.com/blob")
        assert exc.value.media_type == "image/jpeg"

    async def test_a_refused_page_raises_its_403(self) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "forbidden",
                response=MagicMock(url="https://blocked.example.com", status_code=403, text="x"),
            )
        )
        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError):
            await client.fetch("https://blocked.example.com")
        assert mock_http.get.await_count == 1

    async def test_a_429_naming_no_wait_fails_after_one_request(self) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "blocked",
                response=MagicMock(
                    url="https://blocked.example.com", status_code=429, headers={}, text="x"
                ),
            )
        )
        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError) as raised:
            await client.fetch("https://blocked.example.com")
        assert mock_http.get.await_count == 1
        assert str(raised.value).startswith(
            "Failed to fetch webpage: HTTP 429 — the page wasn't served on this attempt. "
            "Try a different source.\n<blocked_response"
        )

    async def test_block_body_is_wrapped_for_the_agent(self) -> None:
        """The refusal body stays visible (misclassification check) but delimited."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "forbidden",
                response=MagicMock(
                    url="https://blocked.example.com",
                    status_code=403,
                    text="Just a moment... cloudflare",
                ),
            )
        )
        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError) as exc:
            await client.fetch("https://blocked.example.com")
        message = str(exc.value)
        assert '<blocked_response url="https://blocked.example.com" status="403">' in message
        assert "Just a moment... cloudflare" in message
        assert "</blocked_response>" in message

    async def test_blocked_after_redirect_names_the_refusing_host(self) -> None:
        """A shortener that redirects into a wall reports where the refusal came from."""
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = AsyncMock(
            side_effect=ce.HTTPError(
                "forbidden",
                response=MagicMock(
                    url="https://login.example.com/auth", status_code=403, text="denied"
                ),
            )
        )
        client = _client(http=mock_http)
        with pytest.raises(_FetchBlockedError) as exc:
            await client.fetch("https://short.link/x")
        assert (
            '<blocked_response url="https://short.link/x" '
            'final_url="https://login.example.com/auth" status="403">' in str(exc.value)
        )

    async def test_fetch_legacy_office_raises_tool_error(self) -> None:
        mock_response = MagicMock()
        mock_response.content = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # OLE compound doc magic
        mock_response.headers = {"content-type": "application/msword"}
        mock_response.raise_for_status = MagicMock()

        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(mock_response)

        client = _client(http=mock_http)
        with pytest.raises(ToolError, match="legacy Office"):
            await client.fetch("https://example.com/old.doc")

    async def test_close(self) -> None:
        mock_http = AsyncMock(spec=AsyncSession)
        client = _client(http=mock_http)
        await client.close()
        mock_http.close.assert_called_once()

    async def test_summarized_field_defaults_false(self) -> None:
        result = WebpageContent(url="https://example.com", content="test", content_length=4)
        assert result.summarized is False


# ── _get_web_fetch helper ────────────────────────────────────────────────


class TestGetWebFetch:
    def test_returns_the_configured_client(self) -> None:
        mock_client = MagicMock(spec=WebFetchClient)
        assert _get_web_fetch(make_ctx(_resources(web_fetch=mock_client))) is mock_client

    def test_unconfigured_raises(self) -> None:
        with pytest.raises(ToolError, match="not configured"):
            _get_web_fetch(make_ctx(_resources()))


# ── Summarization ────────────────────────────────────────────────────────


class TestSummarizeContent:
    async def test_returns_summary_from_harness(self) -> None:
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(
                text="VERDICT: relevant\nRevenue was $5B, up 12% YoY.",
                metadata={"cost_usd": "0.0123", "input_tokens": "1500", "output_tokens": "40"},
            )
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_session.model = "opus"
        mock_session.effort = "max"

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "Long article content here.", "What was revenue?", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body == "Revenue was $5B, up 12% YoY."
        mock_resources.get_harness.assert_called_once_with(
            "claude_agent_sdk", "claude-sonnet-5-5", "low"
        )
        # Verify the query appears in the prompt sent to the harness
        prompt_arg = mock_harness.complete.call_args[0][0]
        assert "What was revenue?" in prompt_arg

    async def test_truncated_input_marks_coverage(self) -> None:
        """The summarizer reads a 100k prefix; the answer says so and the
        prompt tells the model to phrase absence as "not in the portion read"."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(
                text="VERDICT: relevant\nNo 8-K in the portion read.", metadata={}
            )
        )
        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_ctx = make_ctx(_resources(mock_harness))
        big = "x" * 161_219

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, big, "Any 8-K this week?", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body.startswith("[Answer covers the first 100,000 of 161,219 characters")
        assert body.endswith("No 8-K in the portion read.")
        prompt_arg = mock_harness.complete.call_args[0][0]
        assert "first 100,000 of 161,219 characters" in prompt_arg
        assert "not in the portion read" in prompt_arg

    def test_the_coverage_rule_has_a_line_of_its_own(self) -> None:
        prompt, _ = summarize_prompt("p" * 10, "Any guidance?", pages=PageSpan(10, 20), cut=None)

        assert "rather than guessing\n- The content below is only pages 1\u201310 of 20" in prompt

    async def test_partial_pdf_coverage_names_pages(self) -> None:
        """A PDF arrives cut at a page boundary: read whole, coverage in pages."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(text="VERDICT: relevant\nNot in the portion read.")
        )
        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_ctx = make_ctx(_resources(mock_harness))
        pdf_text = "p" * (_MAX_WEBPAGE_CHARS + 2_000)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            _, body = await _summarize_content(
                mock_ctx, pdf_text, "Any guidance?", pages=PageSpan(10, 20), cut=None
            )

        assert body == (
            "[Answer covers pages 1\u201310 of 20; the rest of the document was not read.]\n\n"
            "Not in the portion read."
        )
        prompt_arg = mock_harness.complete.call_args[0][0]
        assert "The content below is only pages 1\u201310 of 20" in prompt_arg
        assert pdf_text in prompt_arg

    async def test_records_child_agent_run_with_cost(self) -> None:
        """Summarize spend is recorded as a child agent_run of the caller."""
        from printer.support.types import AgentRole

        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(
                text="VERDICT: relevant\nSummary.",
                metadata={"cost_usd": "0.0123", "input_tokens": "1500", "output_tokens": "40"},
            )
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_session.run_id = "parent-run-123"
        mock_session.session_id = "sess-1"
        mock_session.cycle_id = "cycle-1"

        mock_resources = _resources(mock_harness)
        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            await _summarize_content(mock_ctx, "content", "q", pages=None, cut=None)

        assert len(mock_resources.tracker.runs) == 1
        rec = mock_resources.tracker.runs[0]
        assert rec.kwargs["agent_type"] == AgentRole.SUMMARIZE
        assert rec.kwargs["parent_run_id"] == "parent-run-123"
        assert rec.kwargs["session_id"] == "sess-1"
        assert rec.kwargs["cycle_id"] == "cycle-1"
        assert rec.handle.status == "completed"
        assert rec.handle.token_metrics is not None
        assert str(rec.handle.token_metrics.cost_usd) == "0.0123"

    async def test_failed_summary_records_failed_run_and_fails_open(self) -> None:
        """A harness error fails open (raw content) and records a failed run."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(side_effect=RuntimeError("boom"))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_session.run_id = "parent-run-123"

        mock_resources = _resources(mock_harness)
        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "Original content.", "q", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body == "Original content."
        assert len(mock_resources.tracker.runs) == 1
        rec = mock_resources.tracker.runs[0]
        assert rec.handle.status == "failed"
        assert rec.handle.error == "boom"
        assert rec.handle.token_metrics is None

    async def test_tracking_failure_does_not_break_fetch(self) -> None:
        """Audit recording is best-effort — a tracking-store error fails open."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(text="VERDICT: relevant\nSummary.")
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None

        def _boom(**kwargs: object) -> object:
            raise RuntimeError("tracking store wedged")

        mock_ctx = make_ctx(_resources(mock_harness, tracker=SimpleNamespace(agent_run=_boom)))

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "raw page content", "q", pages=None, cut=None
            )

        # The fetch must not raise; it falls open to raw content.
        assert verdict == "relevant"
        assert body == "raw page content"

    async def test_tracking_exit_failure_preserves_summary(self) -> None:
        """If the audit write fails on exit, the agent still gets the summary."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(text="VERDICT: relevant\nSummary.")
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None

        @asynccontextmanager
        async def _exit_boom(**kwargs: object) -> AsyncIterator[SimpleNamespace]:
            yield SimpleNamespace(status="completed", token_metrics=None)
            raise RuntimeError("complete_agent_run write failed")

        tracker = SimpleNamespace(agent_run=_exit_boom)
        mock_ctx = make_ctx(_resources(mock_harness, tracker=tracker))

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "raw content", "q", pages=None, cut=None
            )

        # Summary survives even though the audit write blew up on exit.
        assert verdict == "relevant"
        assert body == "Summary."

    async def test_falls_back_on_empty_summary(self) -> None:
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(return_value=CompletionResult(text=""))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_session.model = "opus"
        mock_session.effort = "max"

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "Original content.", "summarize", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body == "Original content."

    async def test_falls_back_on_error(self) -> None:
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(side_effect=RuntimeError("boom"))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_session.model = "opus"
        mock_session.effort = "max"

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "Original content.", "summarize", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body == "Original content."

    async def test_falls_back_when_no_session(self) -> None:
        """No run context on the request: the page comes back unsummarized."""
        resources = _resources()

        verdict, body = await _summarize_content(
            make_ctx(resources), "Original content.", "summarize", pages=None, cut=None
        )

        assert verdict == "relevant"
        assert body == "Original content."
        resources.get_harness.assert_not_called()

    async def test_substitutes_scripted_harness(self) -> None:
        """SCRIPTED parent must resolve to an LLM harness for summarization."""
        from printer.support.types import AgentHarnessType

        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(text="VERDICT: relevant\nSummary.")
        )

        mock_session = MagicMock()
        mock_session.harness = AgentHarnessType.SCRIPTED
        mock_session.strategy_roles = None
        mock_session.model = ""
        mock_session.effort = ""

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "Long article.", "What's the gist?", pages=None, cut=None
            )

        assert verdict == "relevant"
        assert body == "Summary."
        # Harness type passed to get_harness must be the substituted LLM, not SCRIPTED.
        called_harness = mock_resources.get_harness.call_args[0][0]
        assert called_harness == AgentHarnessType.CLAUDE_AGENT_SDK

    async def test_parses_blocked_verdict(self) -> None:
        """When the model reports VERDICT: blocked, return raw content with verdict."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(
                text="VERDICT: blocked\nThe provided content does not contain..."
            )
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(
                mock_ctx, "<html>blocked</html>", "q", pages=None, cut=None
            )

        assert verdict == "blocked"
        # On bad verdict, the original raw content is preserved so the caller
        # can re-fetch via Playwright.
        assert body == "<html>blocked</html>"

    async def test_malformed_verdict_treated_as_relevant(self) -> None:
        """If the model forgets the VERDICT line, fail-safe to relevant."""
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(
            return_value=CompletionResult(text="Just a summary, no verdict line.")
        )

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            verdict, body = await _summarize_content(mock_ctx, "raw", "q", pages=None, cut=None)

        assert verdict == "relevant"
        assert body == "Just a summary, no verdict line."


# ── fetch_webpage tool ──────────────────────────────────────────────────


class TestImageHelpers:
    def test_media_type_from_content_type(self) -> None:
        assert _image_media_type("image/png; charset=binary", b"") == "image/png"

    def test_media_type_sniffed_from_magic(self) -> None:
        assert _image_media_type("application/octet-stream", b"\xff\xd8\xffrest") == "image/jpeg"
        assert _image_media_type("", b"\x89PNG\r\n\x1a\n") == "image/png"
        assert _image_media_type("", b"GIF89a...") == "image/gif"
        assert _image_media_type("", b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"

    def test_non_image_returns_none(self) -> None:
        assert _image_media_type("text/html", b"<html>") is None
        assert _image_media_type("", b"%PDF-1.7") is None

    def test_tool_result_builds_image(self) -> None:
        img = _image_tool_result("image/jpeg", b"\xff\xd8\xffbody")
        assert isinstance(img, Image)
        assert img.to_image_content().mime_type == "image/jpeg"

    def test_tool_result_rejects_oversize(self) -> None:
        with pytest.raises(ToolError, match="too large"):
            _image_tool_result("image/png", b"x" * (_MAX_IMAGE_BYTES + 1))


class TestUrlFailureBudget:
    """Same-URL failures short-circuit after the per-run budget."""

    async def test_blocked_429_counts_against_the_budget(self) -> None:
        """The blocked error stays a ToolError, so a challenge-429 still counts —
        without that, a permanently-blocked URL is retryable without bound."""
        run_ctx, mock_client, ctx = _wired()
        mock_client.fetch.side_effect = _FetchBlockedError("blocked", status=403)

        with _cache_env(run_ctx, mock_client):
            for _ in range(3):
                with pytest.raises(_FetchBlockedError):
                    await fetch_webpage("https://blocked.example/x", ctx)
            assert run_ctx.url_failures["https://blocked.example/x"] == 3
            with pytest.raises(ToolError, match="already failed 3 times"):
                await fetch_webpage("https://blocked.example/x", ctx)

    async def test_a_page_the_reader_never_got_to_does_not_count(self) -> None:
        run_ctx, mock_client, ctx = _wired()
        mock_client.fetch.side_effect = NotReadError("Failed to parse html: busy")

        with _cache_env(run_ctx, mock_client):
            for _ in range(4):
                with pytest.raises(NotReadError):
                    await fetch_webpage("https://busy.example/x", ctx)

        assert run_ctx.url_failures == {}

    async def test_budget_exhaustion_short_circuits(self) -> None:
        run_ctx, mock_client, ctx = _wired()
        mock_client.fetch.side_effect = ToolError("Failed to fetch webpage: HTTP 404")

        with _cache_env(run_ctx, mock_client):
            # First three attempts hit the network and fail normally.
            for _ in range(3):
                with pytest.raises(ToolError, match="HTTP 404"):
                    await fetch_webpage("https://dead.example/x", ctx)
            assert run_ctx.url_failures["https://dead.example/x"] == 3
            # Fourth is short-circuited without touching the client.
            with pytest.raises(ToolError, match="already failed 3 times"):
                await fetch_webpage("https://dead.example/x", ctx)
            assert mock_client.fetch.await_count == 3
            # A different URL is unaffected.
            with pytest.raises(ToolError, match="HTTP 404"):
                await fetch_webpage("https://alive.example/y", ctx)

    async def test_no_run_context_disables_budget(self) -> None:
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(side_effect=ToolError("Failed to fetch webpage: HTTP 404"))
        # No HTTP request, so no run context.
        ctx = make_ctx(_resources(web_fetch=mock_client))

        for _ in range(5):
            with pytest.raises(ToolError, match="HTTP 404"):
                await fetch_webpage("https://dead.example/x", ctx)
        assert mock_client.fetch.await_count == 5


class TestFetchWebpage:
    def _mock_ctx(
        self, raw: str, kind: str = "html", final_url: str = "https://example.com"
    ) -> MagicMock:
        """Build a mock Context whose _get_web_fetch returns a mock client."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(return_value=FetchResult(kind, raw, final_url))
        ctx = MagicMock()
        ctx.lifespan_context.web_fetch = mock_client
        return ctx

    async def test_image_url_returns_image(self) -> None:
        """An image URL yields an Image content block, not a WebpageContent."""
        png = b"\x89PNG\r\n\x1a\n" + b"body"
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            side_effect=_ImageContentError(media_type="image/png", data=png)
        )
        ctx = MagicMock()
        ctx.lifespan_context.web_fetch = mock_client

        with patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client):
            result = await fetch_webpage("https://example.com/logo.png", ctx)

        assert isinstance(result, Image)
        assert result.to_image_content().mime_type == "image/png"

    async def test_short_content_not_truncated(self) -> None:
        content = "Short article."
        ctx = self._mock_ctx(content)

        with patch(
            "printer.mcp.tools.research.web_fetch._get_web_fetch",
            return_value=ctx.lifespan_context.web_fetch,
        ):
            result = await fetch_webpage("https://example.com", ctx)

        assert _webpage_body(result) == "Short article."
        attrs = _webpage_attrs(result)
        assert attrs["chars"] == str(len(content))
        assert attrs["truncated"] == "false"

    async def test_long_content_truncated(self) -> None:
        content = "x" * (_MAX_WEBPAGE_CHARS + 500)
        ctx = self._mock_ctx(content)

        with patch(
            "printer.mcp.tools.research.web_fetch._get_web_fetch",
            return_value=ctx.lifespan_context.web_fetch,
        ):
            result = await fetch_webpage("https://example.com", ctx)

        attrs = _webpage_attrs(result)
        assert attrs["truncated"] == "true"
        assert attrs["chars"] == str(len(content))
        body = _webpage_body(result)
        assert len(body) < len(content)
        assert "[TRUNCATED" in body

    async def _fetch_pdf(self, content: str, pages: PageSpan) -> str | WebpageContent | Image:
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("pdf", content, "https://example.com/r.pdf", pages=pages)
        )
        ctx = MagicMock()
        with patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client):
            return await fetch_webpage("https://example.com/r.pdf", ctx)

    async def test_partial_pdf_marks_pages_covered(self) -> None:
        """A PDF ends on a page boundary, so it isn't cut again at the char limit."""
        content = "p" * (_MAX_WEBPAGE_CHARS + 500)

        result = await self._fetch_pdf(content, PageSpan(10, 20))

        attrs = _webpage_attrs(result)
        assert attrs["truncated"] == "true"
        assert attrs["chars"] == str(len(content))
        assert _webpage_body(result) == f"{content}\n\n[TRUNCATED — covers pages 1\u201310 of 20]"

    async def test_complete_pdf_is_not_truncated(self) -> None:
        content = "p" * (_MAX_WEBPAGE_CHARS + 500)

        result = await self._fetch_pdf(content, PageSpan(20, 20))

        assert _webpage_attrs(result)["truncated"] == "false"
        assert _webpage_body(result) == content

    async def test_redirect_surfaces_final_url_in_envelope(self) -> None:
        """A fetch that landed elsewhere carries final_url; url stays as requested."""
        ctx = self._mock_ctx("Article body.", final_url="https://news.site/story-42")

        with patch(
            "printer.mcp.tools.research.web_fetch._get_web_fetch",
            return_value=ctx.lifespan_context.web_fetch,
        ):
            result = await fetch_webpage("https://short.link/x", ctx)

        attrs = _webpage_attrs(result)
        assert attrs["url"] == "https://short.link/x"
        assert attrs["final_url"] == "https://news.site/story-42"

    async def test_no_redirect_omits_final_url(self) -> None:
        ctx = self._mock_ctx("Article body.")

        with patch(
            "printer.mcp.tools.research.web_fetch._get_web_fetch",
            return_value=ctx.lifespan_context.web_fetch,
        ):
            result = await fetch_webpage("https://example.com", ctx)

        assert "final_url" not in _webpage_attrs(result)

    async def test_curl_path_normalization_is_not_a_redirect(self) -> None:
        """curl reports a bare-domain fetch as landing on url + "/" — no final_url."""
        ctx = self._mock_ctx("Article body.", final_url="https://example.com/")

        with patch(
            "printer.mcp.tools.research.web_fetch._get_web_fetch",
            return_value=ctx.lifespan_context.web_fetch,
        ):
            result = await fetch_webpage("https://example.com", ctx)

        assert "final_url" not in _webpage_attrs(result)

    async def test_redirect_surfaces_final_url_in_summary(self) -> None:
        ctx = self._mock_ctx("Article body.", final_url="https://news.site/story-42")

        with (
            patch(
                "printer.mcp.tools.research.web_fetch._get_web_fetch",
                return_value=ctx.lifespan_context.web_fetch,
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._summarize_content",
                return_value=("relevant", "Summary."),
            ),
        ):
            result = await fetch_webpage("https://short.link/x", ctx, query="anything")

        assert isinstance(result, WebpageContent)
        assert result.url == "https://short.link/x"
        assert result.final_url == "https://news.site/story-42"

    async def test_summarize_success(self) -> None:
        content = "x" * (_MAX_WEBPAGE_CHARS + 500)
        ctx = self._mock_ctx(content)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch._get_web_fetch",
                return_value=ctx.lifespan_context.web_fetch,
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._summarize_content",
                return_value=("relevant", "Key takeaway: revenue up 12%."),
            ),
        ):
            result = await fetch_webpage("https://example.com", ctx, query="revenue?")

        assert result.summarized is True
        assert result.truncated is True
        assert result.content_length == len(content)
        assert result.content == "Key takeaway: revenue up 12%."

    async def test_summarize_fallback_truncates(self) -> None:
        """When summarization returns original content, falls through to truncation."""
        content = "x" * (_MAX_WEBPAGE_CHARS + 500)
        ctx = self._mock_ctx(content)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch._get_web_fetch",
                return_value=ctx.lifespan_context.web_fetch,
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._summarize_content",
                return_value=("relevant", content),
            ),
        ):
            result = await fetch_webpage("https://example.com", ctx, query="extract key points")

        attrs = _webpage_attrs(result)
        assert attrs["truncated"] == "true"
        assert attrs["chars"] == str(len(content))
        assert "[TRUNCATED" in _webpage_body(result)

    @pytest.mark.parametrize("status", [403, 429])
    async def test_a_refused_page_is_not_tried_in_a_browser(self, status: int) -> None:
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.fetch = AsyncMock(side_effect=_FetchBlockedError("refused", status=status))
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            pytest.raises(_FetchBlockedError),
        ):
            await fetch_webpage("https://blocked.com", MagicMock())

        mock_pw.fetch.assert_not_awaited()

    async def test_an_error_page_is_not_tried_in_a_browser(self) -> None:
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            side_effect=ToolError("Failed to fetch webpage: HTTP 404 (Not Found)")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)

        ctx = MagicMock()

        with (
            patch(
                "printer.mcp.tools.research.web_fetch._get_web_fetch",
                return_value=mock_client,
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch",
                return_value=mock_pw,
            ),
            pytest.raises(ToolError, match="404"),
        ):
            await fetch_webpage("https://missing.com", ctx)

        mock_pw.fetch.assert_not_awaited()

    async def test_empty_verdict_in_query_mode_renders_the_page(self) -> None:
        """Summarizer reporting VERDICT: empty renders the page in the browser."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "Loading", "https://app.example.com")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=(
                "<html><body><p>Real article</p></body></html>",
                "https://app.example.com",
            )
        )

        ctx = MagicMock()
        # First summarize call: empty. Second call (after Playwright): relevant.
        summarize_mock = AsyncMock(
            side_effect=[
                ("empty", "Loading"),
                ("relevant", "Article gist: revenue up 5%."),
            ]
        )

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize_mock),
        ):
            result = await fetch_webpage("https://app.example.com", ctx, query="what is the story")

        assert result.summarized is True
        assert result.content == "Article gist: revenue up 5%."
        mock_pw.fetch.assert_awaited_once_with("https://app.example.com")
        assert summarize_mock.await_count == 2

    async def test_empty_verdict_on_large_page_is_overridden(self) -> None:
        """An "empty" verdict on substantial content is a classifier misfire —
        no Playwright re-fetch, no empty-page note, raw content delivered.
        (Prod: a 20.8k-char article and a 4.2k EDGAR index marked empty.)"""
        big_page = "Filing index row. " * 200  # ~3.6k chars
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", big_page, "https://www.sec.gov/big-index")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)

        ctx = MagicMock()

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._summarize_content",
                return_value=("empty", big_page),
            ),
        ):
            result = await fetch_webpage("https://www.sec.gov/big-index", ctx, query="the filing")

        assert isinstance(result, str)
        assert "Filing index row." in result
        assert "appears to be" not in result
        mock_pw.fetch.assert_not_awaited()

    async def test_empty_verdict_on_small_page_still_falls_back(self) -> None:
        """A genuinely bare page (true empties ran well under 1k in prod) keeps
        the Playwright re-fetch and the empty-page note."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "thestreet.com", "https://thestreet.com/x")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=("<html><body>thestreet.com</body></html>", "https://thestreet.com/x")
        )

        ctx = MagicMock()
        summarize_mock = AsyncMock(
            side_effect=[("empty", "thestreet.com"), ("empty", "thestreet.com")]
        )

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize_mock),
        ):
            result = await fetch_webpage("https://thestreet.com/x", ctx, query="the story")

        assert isinstance(result, str)
        assert "appears to be empty after a browser render" in result
        mock_pw.fetch.assert_awaited_once()

    async def test_relevant_verdict_skips_playwright(self) -> None:
        """Summarizer reporting VERDICT: relevant returns the summary directly."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "real article content", "https://example.com")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)

        ctx = MagicMock()

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch(
                "printer.mcp.tools.research.web_fetch._summarize_content",
                return_value=("relevant", "Summary here."),
            ),
        ):
            result = await fetch_webpage("https://example.com", ctx, query="anything")

        assert result.summarized is True
        assert result.content == "Summary here."
        mock_pw.fetch.assert_not_awaited()

    async def test_a_page_that_reads_as_blocked_is_not_tried_in_a_browser(self) -> None:
        """A 200 that is really a refusal is left alone, with a note."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "Just a moment...", "https://blocked.com")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)

        ctx = MagicMock()
        probe_mock = AsyncMock(return_value="blocked")

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
        ):
            result = await fetch_webpage("https://blocked.com", ctx)

        assert "[NOTE: page appears to be blocked" in _webpage_body(result)
        mock_pw.fetch.assert_not_awaited()

    async def test_blocked_verdict_without_playwright_marks_with_note(self) -> None:
        """When Playwright is unavailable, blocked content is returned with a warning note."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "Access denied", "https://blocked.com")
        )

        ctx = MagicMock()
        probe_mock = AsyncMock(return_value="blocked")

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch("printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=None),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
        ):
            result = await fetch_webpage("https://blocked.com", ctx)

        assert "[NOTE: page appears to be blocked" in _webpage_body(result)
        assert "try a different source" in _webpage_body(result)
        # Raw page, not an AI summary → str envelope, not a WebpageContent.
        assert isinstance(result, str)

    async def test_empty_verdict_no_query_mode_triggers_playwright(self) -> None:
        """Probe reporting empty triggers Playwright re-fetch."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "<nav>only chrome</nav>", "https://empty.com")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=("<html><body><p>Real article body</p></body></html>", "https://empty.com")
        )

        ctx = MagicMock()
        probe_mock = AsyncMock(side_effect=["empty", "relevant"])

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
        ):
            result = await fetch_webpage("https://empty.com", ctx)

        assert "Real article body" in _webpage_body(result)
        mock_pw.fetch.assert_awaited_once_with("https://empty.com")

    async def test_query_mode_blocked_without_playwright_marks_with_note(self) -> None:
        """Query mode, blocked verdict, no Playwright: returns raw+note, summarized=False."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "Just a moment...", "https://blocked.com")
        )

        ctx = MagicMock()
        summarize_mock = AsyncMock(return_value=("blocked", "Just a moment..."))

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch("printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=None),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize_mock),
        ):
            result = await fetch_webpage("https://blocked.com", ctx, query="anything")

        assert "[NOTE: page appears to be blocked" in _webpage_body(result)
        assert "try a different source" in _webpage_body(result)
        assert isinstance(result, str)

    async def test_probe_skipped_and_no_playwright_for_non_html(self) -> None:
        """Non-HTML kinds (PDF/Office/text) skip the probe entirely in no-query mode."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult(
                "pdf",
                "# Original PDF text\n\nReal content.",
                "https://example.com/report.pdf",
            )
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=("<html>browser viewer chrome</html>", "https://example.com/report.pdf")
        )

        ctx = MagicMock()
        probe_mock = AsyncMock(return_value="empty")  # would-be bad verdict — never invoked

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
        ):
            result = await fetch_webpage("https://example.com/report.pdf", ctx)

        probe_mock.assert_not_awaited()
        mock_pw.fetch.assert_not_awaited()
        assert "Original PDF text" in _webpage_body(result)
        assert "Real content." in _webpage_body(result)
        assert "[NOTE:" not in _webpage_body(result)
        assert isinstance(result, str)

    async def test_query_mode_skips_probe(self) -> None:
        """When query is provided, only summarize runs — probe must not be called."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "article body", "https://example.com")
        )

        ctx = MagicMock()
        probe_mock = AsyncMock(return_value="empty")
        summarize_mock = AsyncMock(return_value=("relevant", "Summary."))

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch("printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=None),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize_mock),
        ):
            await fetch_webpage("https://example.com", ctx, query="anything")

        probe_mock.assert_not_awaited()
        summarize_mock.assert_awaited_once()

    async def test_a_failed_render_returns_the_raw_page_with_a_note(self) -> None:
        """If the render of an empty page fails, still return raw+note."""
        mock_client = AsyncMock(spec=WebFetchClient)
        mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
        mock_client.fetch = AsyncMock(
            return_value=FetchResult("html", "App shell", "https://app.example.com")
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(side_effect=RuntimeError("browser crashed"))

        ctx = MagicMock()
        probe_mock = AsyncMock(return_value="empty")

        with (
            patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
            patch(
                "printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=mock_pw
            ),
            patch("printer.mcp.tools.research.web_fetch._probe_content_quality", probe_mock),
        ):
            result = await fetch_webpage("https://app.example.com", ctx)

        assert "[NOTE: page appears to be empty" in _webpage_body(result)
        mock_pw.fetch.assert_awaited_once()
        assert "try a different source" in _webpage_body(result)
        assert "App shell" in _webpage_body(result)
        assert isinstance(result, str)


# ── Verdict parsing & probe ─────────────────────────────────────────────


class TestRedirectTarget:
    def test_identical_is_not_a_redirect(self) -> None:
        assert _redirect_target("https://a.com/x", "https://a.com/x") is None

    def test_trailing_slash_normalization_is_not_a_redirect(self) -> None:
        assert _redirect_target("https://a.com", "https://a.com/") is None

    def test_empty_final_is_not_a_redirect(self) -> None:
        assert _redirect_target("https://a.com/x", "") is None

    def test_real_redirect_is_reported(self) -> None:
        assert _redirect_target("http://a.com/x", "https://b.com/y") == "https://b.com/y"


class TestParseVerdict:
    def test_parses_relevant(self) -> None:
        verdict, body = _parse_verdict("VERDICT: relevant\nThe summary follows.")
        assert verdict == "relevant"
        assert body == "The summary follows."

    def test_parses_blocked(self) -> None:
        verdict, body = _parse_verdict("VERDICT: blocked\nbody text")
        assert verdict == "blocked"
        assert body == "body text"

    def test_parses_empty(self) -> None:
        verdict, body = _parse_verdict("VERDICT: empty")
        assert verdict == "empty"
        assert body == ""

    def test_case_insensitive(self) -> None:
        verdict, body = _parse_verdict("verdict: RELEVANT\nbody")
        assert verdict == "relevant"
        assert body == "body"

    def test_missing_verdict_treated_as_relevant(self) -> None:
        verdict, body = _parse_verdict("No verdict line here.\nbody continues")
        assert verdict == "relevant"
        # Original text preserved so the caller sees what the model returned.
        assert body == "No verdict line here.\nbody continues"

    def test_empty_input(self) -> None:
        verdict, body = _parse_verdict("")
        assert verdict == "relevant"
        assert body == ""

    def test_handles_leading_whitespace(self) -> None:
        verdict, body = _parse_verdict("\n\nVERDICT: blocked\nbody")
        assert verdict == "blocked"
        assert body == "body"


class TestCoerceProbeAnswer:
    def test_relevant(self) -> None:
        assert _coerce_probe_answer("relevant") == "relevant"

    def test_blocked(self) -> None:
        assert _coerce_probe_answer("blocked") == "blocked"

    def test_empty_verdict(self) -> None:
        assert _coerce_probe_answer("empty") == "empty"

    def test_trailing_punctuation(self) -> None:
        assert _coerce_probe_answer("blocked.") == "blocked"

    def test_extra_words(self) -> None:
        assert _coerce_probe_answer("blocked - the page is a cloudflare stub") == "blocked"

    def test_case_insensitive(self) -> None:
        assert _coerce_probe_answer("BLOCKED") == "blocked"

    def test_unrecognized_falls_back_to_relevant(self) -> None:
        assert _coerce_probe_answer("idk lol") == "relevant"

    def test_empty_string_falls_back(self) -> None:
        assert _coerce_probe_answer("") == "relevant"


class TestProbeContentQuality:
    async def test_returns_blocked_when_model_says_blocked(self) -> None:
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(return_value=CompletionResult(text="blocked"))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            result = await _probe_content_quality(mock_ctx, "Just a moment...")

        assert result == "blocked"
        model, effort = DEFAULTS[AgentRole.WEB_PROBE][AgentHarnessType.CLAUDE_AGENT_SDK]
        mock_resources.get_harness.assert_called_once_with("claude_agent_sdk", model, effort)

    async def test_falls_back_to_relevant_on_harness_error(self) -> None:
        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(side_effect=RuntimeError("boom"))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = None
        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            result = await _probe_content_quality(mock_ctx, "content")

        assert result == "relevant"
        [rec] = mock_resources.tracker.runs
        assert (rec.handle.status, rec.handle.error) == ("failed", "boom")

    async def test_falls_back_when_no_session(self) -> None:
        """No run context on the request: relevant, with no model call."""
        resources = _resources()

        assert await _probe_content_quality(make_ctx(resources), "content") == "relevant"
        resources.get_harness.assert_not_called()

    async def test_substitutes_scripted_harness(self) -> None:
        """SCRIPTED parent must resolve to an LLM harness for the probe."""
        from printer.support.types import AgentHarnessType

        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(return_value=CompletionResult(text="relevant"))

        mock_session = MagicMock()
        mock_session.harness = AgentHarnessType.SCRIPTED
        mock_session.strategy_roles = None
        mock_session.model = ""
        mock_session.effort = ""

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            result = await _probe_content_quality(mock_ctx, "Some content body")

        assert result == "relevant"
        # Harness substitution: SCRIPTED → CLAUDE_AGENT_SDK (web_probe is not a sleep role).
        called_harness = mock_resources.get_harness.call_args[0][0]
        assert called_harness == AgentHarnessType.CLAUDE_AGENT_SDK

    async def test_strategy_override_passes_through(self) -> None:
        """Per-strategy roles.webprobe override on the session should reach resolve_role."""
        from printer.support.model_config import RoleConfig

        mock_harness = AsyncMock()
        mock_harness.complete = AsyncMock(return_value=CompletionResult(text="relevant"))

        mock_session = MagicMock()
        mock_session.harness = "claude_agent_sdk"
        mock_session.strategy_roles = {"webprobe": RoleConfig(model="opus")}

        mock_resources = _resources(mock_harness)

        mock_ctx = make_ctx(mock_resources)

        with (
            patch(
                "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
                return_value=mock_session,
            ),
        ):
            await _probe_content_quality(mock_ctx, "content")

        # The override model wins over the haiku default for AgentRole.WEB_PROBE.
        called_args = mock_resources.get_harness.call_args[0]
        assert called_args[1] == "opus"


class TestPlaywrightLifecycle:
    """Browser launches on demand, is reaped when idle, and relaunches after."""

    async def test_create_launches_nothing(self) -> None:
        factory, chromium, _ = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
        assert client is not None
        chromium.launch.assert_not_called()
        assert client._browser is None

    async def test_concurrent_fetches_launch_once(self) -> None:
        factory, chromium, _ = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            results = await asyncio.gather(
                client.fetch("https://example.com/a"),
                client.fetch("https://example.com/b"),
            )
            await client.close()

        expected = ("<html>ok</html>", "https://example.com/final")
        assert list(results) == [expected, expected]
        assert chromium.launch.call_count == 1
        # Chrome's HOME, config, cache and SQLite temp dirs are its own, never the server's:
        # its crash handler dies without a writable HOME.
        env = chromium.launch.call_args.kwargs["env"]
        tmp_dir = paths.BROWSER_TMP_DIR
        own = {key: Path(env[key]) for key in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")}
        assert all(path.is_relative_to(tmp_dir) for path in own.values()), own
        assert own["HOME"].stat().st_mode & 0o777 == 0o700
        assert env["SQLITE_TMPDIR"] == str(tmp_dir)

    async def test_browser_env_holds_no_secret(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A page's JavaScript runs in Chrome, which gets no secret even from an unsealed env.
        secrets = {*secret_env_keys(), "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"}
        for name in secrets:
            monkeypatch.setenv(name, f"secret-{name}")
        monkeypatch.setenv("TMPDIR", "/srv/browser-tmp")
        factory, chromium, _ = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")
            await client.close()

        env = chromium.launch.call_args.kwargs["env"]
        assert not secrets & env.keys()
        assert not [v for v in env.values() if str(v).startswith("secret-")]
        assert env["PATH"] == os.environ["PATH"]
        assert env["TMPDIR"] == "/srv/browser-tmp"
        assert env["HOME"] == str(paths.BROWSER_TMP_DIR / "home")
        assert env["SQLITE_TMPDIR"] == str(paths.BROWSER_TMP_DIR)

    async def test_why_chrome_failed_is_logged_before_falling_back(self) -> None:
        factory, chromium, browser = fake_playwright()
        chromium.launch = AsyncMock(side_effect=[RuntimeError("chrome: no HOME"), browser])
        with patch("playwright.async_api.async_playwright", factory), capture_logs() as logs:
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")
            await client.close()
        (fallback,) = [
            e for e in logs if e["event"] == "playwright_chrome_unavailable_using_chromium"
        ]
        assert fallback["error"] == "chrome: no HOME"

    async def test_concurrent_pages_capped(self) -> None:
        """A fetch burst never holds more than _MAX_CONCURRENT_PAGES pages open —
        an uncapped Chromium burst can exhaust the container's memory."""
        from printer.mcp.tools.research.playwright_fetch import _MAX_CONCURRENT_PAGES

        factory, _, browser = fake_playwright()
        context = browser.new_context.return_value
        page = context.new_page.return_value
        in_flight = 0
        peak = 0

        async def _tracked_goto(*_args: object, **_kwargs: object) -> None:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.005)
            in_flight -= 1

        page.goto = AsyncMock(side_effect=_tracked_goto)

        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await asyncio.gather(*(client.fetch(f"https://example.com/{i}") for i in range(6)))
            await client.close()

        assert peak == _MAX_CONCURRENT_PAGES

    async def test_idle_reaper_tears_down_then_fetch_relaunches(self) -> None:
        factory, chromium, browser = fake_playwright()
        with (
            patch("playwright.async_api.async_playwright", factory),
            patch("printer.mcp.tools.research.playwright_fetch._IDLE_SHUTDOWN_SECONDS", 0.0),
        ):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")
            assert chromium.launch.call_count == 1

            async with asyncio.timeout(5):
                while client._browser is not None:
                    await asyncio.sleep(0.01)
            browser.close.assert_awaited()

            # The reaper exits with the browser it was watching.
            assert client._reaper is None
            # Teardown is not terminal — the next fetch brings it back.
            await client.fetch("https://example.com/b")
            assert chromium.launch.call_count == 2
            await client.close()

    async def test_dead_browser_is_relaunched(self) -> None:
        factory, chromium, browser = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")

            # Simulate the kernel killing Chrome out from under us.
            browser.is_connected.return_value = False
            await client.fetch("https://example.com/b")
            await client.close()

        assert chromium.launch.call_count == 2

    async def test_hung_navigation_hits_fetch_deadline_and_frees_slot(self) -> None:
        """A navigation the browser never answers is cut at the fetch deadline:
        the page is closed, the slot comes back, and the browser stays up."""
        factory, chromium, browser = fake_playwright()
        page = browser.new_context.return_value.new_page.return_value

        async def hang(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(3600)

        page.goto = AsyncMock(side_effect=hang)
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            with (
                patch("printer.mcp.tools.research.playwright_fetch._FETCH_TIMEOUT_SECONDS", 0.05),
                pytest.raises(RuntimeError, match="exceeded"),
            ):
                await client.fetch("https://example.com/hung")
            page.close.assert_awaited_once()

            # Under the real deadline: a loaded loop can take 50 ms over a healthy fetch.
            page.goto = AsyncMock()
            html, final_url = await client.fetch("https://example.com/ok")
            await client.close()

        assert (html, final_url) == ("<html>ok</html>", "https://example.com/final")
        assert chromium.launch.call_count == 1

    async def test_slot_wait_counts_against_fetch_deadline(self) -> None:
        """A fetch queued behind occupied slots fails at its own deadline
        instead of waiting indefinitely."""
        from printer.mcp.tools.research.playwright_fetch import _MAX_CONCURRENT_PAGES

        factory, chromium, browser = fake_playwright()
        context = browser.new_context.return_value
        with (
            patch("playwright.async_api.async_playwright", factory),
            patch("printer.mcp.tools.research.playwright_fetch._FETCH_TIMEOUT_SECONDS", 0.05),
        ):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            for _ in range(_MAX_CONCURRENT_PAGES):
                await client._page_slots.acquire()
            with pytest.raises(RuntimeError, match="exceeded"):
                await client.fetch("https://example.com/queued")
            for _ in range(_MAX_CONCURRENT_PAGES):
                client._page_slots.release()
            await client.close()

        chromium.launch.assert_not_called()
        context.new_page.assert_not_awaited()

    async def test_hung_close_tears_down_browser_for_relaunch(self) -> None:
        """A page that won't close is a wedged renderer: the fetch still returns
        its content, the browser is torn down, and the next fetch relaunches."""
        factory, chromium, browser = fake_playwright()
        pw = factory.return_value.start.return_value
        page = browser.new_context.return_value.new_page.return_value

        async def hang(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(3600)

        page.close = AsyncMock(side_effect=hang)
        with (
            patch("playwright.async_api.async_playwright", factory),
            patch("printer.mcp.tools.research.playwright_fetch._PAGE_CLOSE_TIMEOUT_SECONDS", 0.05),
        ):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            html, _ = await client.fetch("https://example.com/a")
            assert html == "<html>ok</html>"
            browser.close.assert_awaited_once()
            pw.stop.assert_awaited_once()
            assert client._browser is None

            page.close = AsyncMock()
            await client.fetch("https://example.com/b")
            await client.close()

        assert chromium.launch.call_count == 2

    async def test_deadline_mid_launch_closes_what_it_started(self) -> None:
        """A fetch deadline firing during launch must not strand the driver."""
        factory, chromium, _browser = fake_playwright()
        pw = factory.return_value.start.return_value

        async def hang(**_kwargs: object) -> MagicMock:
            await asyncio.sleep(3600)
            return MagicMock()

        chromium.launch = AsyncMock(side_effect=hang)
        with (
            patch("playwright.async_api.async_playwright", factory),
            patch("printer.mcp.tools.research.playwright_fetch._FETCH_TIMEOUT_SECONDS", 0.05),
        ):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            with pytest.raises(RuntimeError, match="exceeded"):
                await client.fetch("https://example.com/a")

        pw.stop.assert_awaited_once()
        assert client._browser is None
        assert client._playwright is None

    async def test_close_cancels_reaper(self) -> None:
        factory, _, _ = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")
            reaper = client._reaper
            assert reaper is not None
            await client.close()

        assert reaper.cancelled() or reaper.done()
        assert client._reaper is None
        assert client._browser is None

    async def test_failed_launch_closes_what_it_started(self) -> None:
        """A launch that dies partway must not strand the driver or the browser.

        _acquire retries on the very next fetch, so a leak here is unbounded.
        """
        factory, _chromium, browser = fake_playwright()
        pw = factory.return_value.start.return_value
        context_error = RuntimeError("no /dev/shm")
        browser.new_context = AsyncMock(side_effect=context_error)

        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            for _ in range(3):
                with pytest.raises(RuntimeError, match="no /dev/shm"):
                    await client.fetch("https://example.com/a")

        assert browser.close.await_count == 3
        assert pw.stop.await_count == 3
        assert client._browser is None
        assert client._playwright is None

    async def test_close_rejects_further_fetches(self) -> None:
        factory, _, _ = fake_playwright()
        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            await client.fetch("https://example.com/a")
            await client.close()
            with pytest.raises(RuntimeError, match="closed"):
                await client.fetch("https://example.com/b")

    async def test_close_waits_for_an_in_flight_launch(self) -> None:
        """Shutdown mid-launch must still reap the browser that launch produced."""
        factory, chromium, browser = fake_playwright()
        pw = factory.return_value.start.return_value
        started = asyncio.Event()

        async def slow_launch(**_kwargs: object) -> MagicMock:
            started.set()
            await asyncio.sleep(0.05)
            return browser

        chromium.launch = AsyncMock(side_effect=slow_launch)

        with patch("playwright.async_api.async_playwright", factory):
            client = await PlaywrightFetchClient.create()
            assert client is not None
            fetching = asyncio.create_task(client.fetch("https://example.com/a"))
            await started.wait()
            await client.close()
            await asyncio.gather(fetching, return_exceptions=True)

        browser.close.assert_awaited()
        pw.stop.assert_awaited()
        assert client._browser is None


# ── Revalidation cache ───────────────────────────────────────────────────


def _cached_run_ctx() -> SimpleNamespace:
    return SimpleNamespace(url_failures={}, soft_deadline=None, fetch_cache=FetchCache())


@contextmanager
def _cache_env(
    run_ctx: SimpleNamespace, mock_client: object, pw_client: object = None
) -> Iterator[None]:
    """Patch fetch_webpage's collaborators so *run_ctx* (and its cache) resolve."""
    with (
        patch("printer.mcp.tools.research.web_fetch._get_web_fetch", return_value=mock_client),
        patch("printer.mcp.tools.research.web_fetch._get_playwright_fetch", return_value=pw_client),
        patch(
            "printer.mcp.tools.research.web_fetch.resolve_run_context_from_request",
            return_value=run_ctx,
        ),
    ):
        yield


def _page(content: str = "body", *, etag: str | None = '"v1"') -> CachedPage:
    return CachedPage(FetchResult("html", content, "https://example.com", etag, None))


def _wired(*fetch_results: object) -> tuple[SimpleNamespace, AsyncMock, MagicMock]:
    """A cache-enabled run context, a fetch mock fed *fetch_results*, and a ctx."""
    run_ctx = _cached_run_ctx()
    mock_client = AsyncMock(spec=WebFetchClient)
    mock_client.markdown = AsyncMock(side_effect=_read_whole_page)
    if fetch_results:
        mock_client.fetch = AsyncMock(side_effect=list(fetch_results))
    return run_ctx, mock_client, make_ctx(_resources())


def _gated_fetch(release: asyncio.Event) -> AsyncMock:
    """A client-fetch stand-in that blocks on *release*, then returns a PDF page."""

    async def fetch(url: str, **kw: object) -> FetchResult:
        await release.wait()
        return FetchResult("pdf", "# Doc", url)

    return AsyncMock(side_effect=fetch)


class TestFetchCache:
    def test_store_and_get(self) -> None:
        cache = FetchCache()
        cache.store("u", _page("hello"))
        page = cache.page("u")
        assert page is not None and page.result.content == "hello"
        assert cache.page("other") is None

    def test_lru_eviction_respects_budget(self) -> None:
        cache = FetchCache(max_chars=10)
        cache.store("a", _page("aaaa"))
        cache.store("b", _page("bbbb"))
        cache.store("c", _page("cccc"))  # evicts "a" (oldest)
        assert cache.page("a") is None
        assert cache.page("b") is not None
        assert cache.page("c") is not None

    def test_get_refreshes_recency(self) -> None:
        cache = FetchCache(max_chars=10)
        cache.store("a", _page("aaaa"))
        cache.store("b", _page("bbbb"))
        cache.page("a")  # bump — "b" becomes the eviction candidate
        cache.store("c", _page("cccc"))
        assert cache.page("a") is not None
        assert cache.page("b") is None

    def test_oversized_entry_not_stored(self) -> None:
        cache = FetchCache(max_chars=10)
        cache.store("big", _page("x" * 100))
        assert cache.page("big") is None

    def test_replacing_identical_content_keeps_summaries(self) -> None:
        cache = FetchCache()
        cache.store("u", _page("same"))
        cache.store_summary("u", "q", "the summary", content="same")
        cache.store("u", _page("same", etag='"v2"'))
        assert cache.summary("u", "q", content="same") == "the summary"
        page = cache.page("u")
        assert page is not None and page.result.etag == '"v2"'

    def test_replacing_changed_content_drops_summaries(self) -> None:
        cache = FetchCache()
        cache.store("u", _page("old"))
        cache.store_summary("u", "q", "stale summary", content="old")
        cache.store("u", _page("new"))
        assert cache.summary("u", "q", content="new") is None

    def test_store_summary_noop_when_page_not_cached(self) -> None:
        cache = FetchCache()
        cache.store_summary("u", "q", "orphan", content="anything")
        assert cache.summary("u", "q", content="anything") is None

    def test_store_summary_content_mismatch_noop(self) -> None:
        """A summary computed from other content never attaches to the entry."""
        cache = FetchCache()
        cache.store("u", _page("cached content"))
        cache.store_summary("u", "q", "foreign summary", content="rendered content")
        assert cache.summary("u", "q", content="cached content") is None

    def test_summary_growth_cannot_exceed_budget(self) -> None:
        """Even a lone entry is dropped rather than sit over budget."""
        cache = FetchCache(max_chars=10)
        cache.store("u", _page("12345678"))
        cache.store_summary("u", "q", "123456789", content="12345678")
        assert cache.page("u") is None


class TestConditionalFetch:
    """WebFetchClient conditional requests and validator capture."""

    def _response(self, **kw: object) -> MagicMock:
        resp = MagicMock()
        resp.text = "<p>Fresh body</p>"
        resp.headers = {"content-type": "text/html"}
        resp.raise_for_status = MagicMock()
        resp.url = "https://example.com"
        resp.status_code = 200
        for k, v in kw.items():
            setattr(resp, k, v)
        return resp

    async def test_validators_captured_from_response(self) -> None:
        resp = self._response(
            headers={
                "content-type": "text/html",
                "etag": '"abc"',
                "last-modified": "Tue, 11 Aug 2026 14:42:15 GMT",
            }
        )
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(resp)

        client = _client(http=mock_http)
        result = await client.fetch("https://example.com")

        assert result is not None
        assert result.etag == '"abc"'
        assert result.last_modified == "Tue, 11 Aug 2026 14:42:15 GMT"
        # No validators supplied → no conditional headers.
        mock_http.get.assert_called_once_with(
            "https://example.com", headers={}, content_callback=ANY
        )

    async def test_conditional_headers_sent_and_304_returns_none(self) -> None:
        resp = self._response(status_code=304)
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(resp)

        client = _client(http=mock_http)
        result = await client.fetch(
            "https://example.com",
            etag='"abc"',
            last_modified="Tue, 11 Aug 2026 14:42:15 GMT",
        )

        assert result is None
        mock_http.get.assert_called_once_with(
            "https://example.com",
            headers={
                "If-None-Match": '"abc"',
                "If-Modified-Since": "Tue, 11 Aug 2026 14:42:15 GMT",
            },
            content_callback=ANY,
        )

    async def test_conditional_200_returns_fresh_content(self) -> None:
        resp = self._response(headers={"content-type": "text/html", "etag": '"v2"'})
        mock_http = AsyncMock(spec=AsyncSession)
        mock_http.get = _served(resp)

        client = _client(http=mock_http)
        result = await client.fetch("https://example.com", etag='"v1"', last_modified=None)

        assert result is not None
        assert "Fresh body" in result.content
        assert result.etag == '"v2"'


class TestRevalidation:
    """fetch_webpage reuses cached content only after the origin's 304."""

    async def test_304_reuses_cached_content(self) -> None:
        run_ctx, mock_client, ctx = _wired(
            FetchResult("pdf", "# Report", "https://example.com/r.pdf", etag='"v1"'),
            None,  # 304
        )

        with _cache_env(run_ctx, mock_client):
            first = await fetch_webpage("https://example.com/r.pdf", ctx)
            second = await fetch_webpage("https://example.com/r.pdf", ctx)

        assert _webpage_body(first) == _webpage_body(second) == "# Report"
        # Every call still hits the origin — the second one conditionally.
        assert mock_client.fetch.await_count == 2
        assert mock_client.fetch.await_args_list[1].kwargs["etag"] == '"v1"'

    async def test_304_keeps_pdf_page_coverage(self) -> None:
        run_ctx, mock_client, ctx = _wired(
            FetchResult(
                "pdf", "# Report", "https://example.com/r.pdf", etag='"v1"', pages=PageSpan(10, 20)
            ),
            None,  # 304
        )

        with _cache_env(run_ctx, mock_client):
            await fetch_webpage("https://example.com/r.pdf", ctx)
            second = await fetch_webpage("https://example.com/r.pdf", ctx)

        assert _webpage_attrs(second)["truncated"] == "true"
        assert _webpage_body(second) == "# Report\n\n[TRUNCATED — covers pages 1\u201310 of 20]"

    async def test_no_validators_never_cached(self) -> None:
        """A validator-less page (live feed) is re-fetched in full every time."""
        run_ctx, mock_client, ctx = _wired(
            FetchResult("text", "posting v1", "https://feed.example"),
            FetchResult("text", "posting v2", "https://feed.example"),
        )

        with _cache_env(run_ctx, mock_client):
            first = await fetch_webpage("https://feed.example", ctx)
            second = await fetch_webpage("https://feed.example", ctx)

        assert _webpage_body(first) == "posting v1"
        assert _webpage_body(second) == "posting v2"
        # Both calls unconditional — nothing was cached.
        for call in mock_client.fetch.await_args_list:
            assert call.kwargs.get("etag") is None
            assert call.kwargs.get("last_modified") is None

    async def test_playwright_content_not_cached(self) -> None:
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "Loading", "https://app.example.com", etag='"v1"')
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=("<html><body>Rendered</body></html>", "https://app.example.com")
        )

        with (
            _cache_env(run_ctx, mock_client, pw_client=mock_pw),
            patch(
                "printer.mcp.tools.research.web_fetch._probe_content_quality",
                AsyncMock(side_effect=["empty", "relevant"]),
            ),
        ):
            result = await fetch_webpage("https://app.example.com", ctx)

        assert "Rendered" in _webpage_body(result)
        assert run_ctx.fetch_cache.page("https://app.example.com") is None

    async def test_revalidated_bad_verdict_returns_full_text_without_note(self) -> None:
        """A 304 proved the content unchanged since it cached as relevant — a
        bad summarize verdict on it is a misfire, not a block."""
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "long article body", "https://example.com", etag='"v1"'),
            None,  # 304
        )
        summarize = AsyncMock(
            side_effect=[
                ("relevant", "First answer."),
                ("blocked", "long article body"),  # misfire on unchanged content
            ]
        )

        with (
            _cache_env(run_ctx, mock_client),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize),
        ):
            await fetch_webpage("https://example.com", ctx, query="First?")
            second = await fetch_webpage("https://example.com", ctx, query="Second?")

        assert _webpage_body(second) == "long article body"
        assert "[NOTE:" not in _webpage_body(second)


def _memo_wired() -> tuple[SimpleNamespace, AsyncMock, MagicMock]:
    return _wired(
        FetchResult("html", "long article body", "https://example.com", etag='"v1"'),
        None,  # 304
        None,  # 304
    )


class TestSummaryMemo:
    """Summaries are reused only against the exact content they came from."""

    async def test_304_with_same_query_skips_summarize(self) -> None:
        run_ctx, mock_client, ctx = _memo_wired()
        summarize = AsyncMock(return_value=("relevant", "The summary."))

        with (
            _cache_env(run_ctx, mock_client),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize),
        ):
            first = await fetch_webpage("https://example.com", ctx, query="Q3 revenue?")
            second = await fetch_webpage("https://example.com", ctx, query="Q3 revenue?")

        assert isinstance(first, WebpageContent) and first.content == "The summary."
        assert isinstance(second, WebpageContent) and second.content == "The summary."
        assert second.summarized is True
        summarize.assert_awaited_once()

    async def test_304_with_new_query_summarizes_cached_content(self) -> None:
        run_ctx, mock_client, ctx = _memo_wired()
        summarize = AsyncMock(
            side_effect=[("relevant", "Revenue answer."), ("relevant", "Guidance answer.")]
        )

        with (
            _cache_env(run_ctx, mock_client),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize),
        ):
            await fetch_webpage("https://example.com", ctx, query="Q3 revenue?")
            second = await fetch_webpage("https://example.com", ctx, query="Guidance?")

        assert isinstance(second, WebpageContent) and second.content == "Guidance answer."
        assert summarize.await_count == 2
        # The new query summarized the revalidated cached content.
        assert summarize.await_args_list[1].args[1] == "long article body"

    async def test_rendered_content_summary_not_memoized(self) -> None:
        """A Playwright render mid-run must not poison the cached entry's memo."""
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "direct content", "https://example.com", etag='"v1"'),
            FetchResult("html", "Loading", "https://example.com"),
            None,  # 304 — memo must serve the direct-content summary
        )
        mock_pw = AsyncMock(spec=PlaywrightFetchClient)
        mock_pw.fetch = AsyncMock(
            return_value=("<html><body>rendered, different</body></html>", "https://example.com")
        )
        summarize = AsyncMock(
            side_effect=[
                ("relevant", "good summary"),
                ("empty", "Loading"),
                ("relevant", "summary of rendered content"),
            ]
        )

        with (
            _cache_env(run_ctx, mock_client, pw_client=mock_pw),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize),
        ):
            await fetch_webpage("https://example.com", ctx, query="Q?")
            await fetch_webpage("https://example.com", ctx, query="Q?")
            third = await fetch_webpage("https://example.com", ctx, query="Q?")

        assert isinstance(third, WebpageContent)
        assert third.content == "good summary"
        assert summarize.await_count == 3

    async def test_changed_content_reruns_summarize(self) -> None:
        """A conditional 200 with new content drops the old memo end-to-end."""
        run_ctx, mock_client, ctx = _wired(
            FetchResult("html", "content v1", "https://example.com", etag='"v1"'),
            FetchResult("html", "content v2", "https://example.com", etag='"v2"'),
            None,  # 304 against v2
        )
        summarize = AsyncMock(side_effect=[("relevant", "S1"), ("relevant", "S2")])

        with (
            _cache_env(run_ctx, mock_client),
            patch("printer.mcp.tools.research.web_fetch._summarize_content", summarize),
        ):
            await fetch_webpage("https://example.com", ctx, query="Q?")
            second = await fetch_webpage("https://example.com", ctx, query="Q?")
            third = await fetch_webpage("https://example.com", ctx, query="Q?")

        assert isinstance(second, WebpageContent) and second.content == "S2"
        assert isinstance(third, WebpageContent) and third.content == "S2"
        assert summarize.await_count == 2
        # The second summarize saw the fresh content, not the stale cache.
        assert summarize.await_args_list[1].args[1] == "content v2"


class TestSingleFlight:
    """Concurrent fetches of one URL within a run share a single download."""

    async def test_concurrent_calls_share_one_fetch(self) -> None:
        run_ctx, mock_client, ctx = _wired()
        release = asyncio.Event()
        mock_client.fetch = _gated_fetch(release)

        with _cache_env(run_ctx, mock_client):
            tasks = [
                asyncio.create_task(fetch_webpage("https://example.com/d.pdf", ctx))
                for _ in range(3)
            ]
            await asyncio.sleep(0)  # let all three reach the flight
            release.set()
            results = await asyncio.gather(*tasks)

        assert mock_client.fetch.await_count == 1
        assert all(_webpage_body(r) == "# Doc" for r in results)
        assert run_ctx.fetch_cache._inflight == {}

    async def test_flight_failure_shared_with_waiters(self) -> None:
        run_ctx, mock_client, ctx = _wired()
        release = asyncio.Event()

        async def failing_fetch(url: str, **kw: object) -> FetchResult:
            await release.wait()
            raise ToolError("Failed to fetch webpage: HTTP 404 (Not Found)")

        mock_client.fetch = failing_fetch

        with _cache_env(run_ctx, mock_client):
            tasks = [
                asyncio.create_task(fetch_webpage("https://dead.example/x", ctx)) for _ in range(2)
            ]
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)

        assert all(isinstance(r, ToolError) for r in results)
        # Both callers charge the failure budget, as they would fetching alone.
        assert run_ctx.url_failures["https://dead.example/x"] == 2
        assert run_ctx.fetch_cache._inflight == {}

    async def test_waiter_takes_over_when_leader_cancelled(self) -> None:
        run_ctx, mock_client, ctx = _wired()
        started = asyncio.Event()
        calls = 0

        async def fetch(url: str, **kw: object) -> FetchResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await asyncio.Event().wait()  # blocks until cancelled
            return FetchResult("pdf", "# Doc", url)

        mock_client.fetch = fetch

        with _cache_env(run_ctx, mock_client):
            leader = asyncio.create_task(fetch_webpage("https://example.com/d.pdf", ctx))
            await started.wait()
            waiter = asyncio.create_task(fetch_webpage("https://example.com/d.pdf", ctx))
            await asyncio.sleep(0)  # waiter joins the flight
            leader.cancel()
            result = await waiter

        assert _webpage_body(result) == "# Doc"
        assert calls == 2
        assert run_ctx.fetch_cache._inflight == {}

    async def test_waiter_cancellation_leaves_flight_intact(self) -> None:
        """Cancelling a waiter must reach only the waiter — the shared flight
        keeps running and the leader still gets its result."""
        run_ctx, mock_client, ctx = _wired()
        release = asyncio.Event()
        mock_client.fetch = _gated_fetch(release)

        with _cache_env(run_ctx, mock_client):
            leader = asyncio.create_task(fetch_webpage("https://example.com/d.pdf", ctx))
            await asyncio.sleep(0)  # leader registers the flight
            waiter = asyncio.create_task(fetch_webpage("https://example.com/d.pdf", ctx))
            await asyncio.sleep(0)  # waiter joins it
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            release.set()
            result = await leader

        assert _webpage_body(result) == "# Doc"
        assert mock_client.fetch.await_count == 1
        assert run_ctx.fetch_cache._inflight == {}
