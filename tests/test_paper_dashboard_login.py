"""The SSH dashboard helper exchanges a credential without returning it."""

import importlib.util
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

path = Path(__file__).resolve().parents[1] / "deploy/paper/open-dashboard.py"
spec = importlib.util.spec_from_file_location("open_dashboard", path)
assert spec is not None and spec.loader is not None
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class _Dashboard(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/api/auth/session" or self.headers.get("Authorization") != "Bearer test":
            self.send_response(401)
        else:
            self.send_response(200)
            self.send_header("Set-Cookie", "printer_session=signed:cookie; HttpOnly; Path=/")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


class TestPaperDashboardLogin(unittest.TestCase):
    def test_https_origin_only(self) -> None:
        self.assertEqual(
            helper.dashboard_origin("https://example.tailnet.ts.net:8452/"),
            "https://example.tailnet.ts.net:8452",
        )
        for url in (
            "http://example.tailnet.ts.net",
            "https://example.com",
            "https://example.tailnet.ts.net/login",
            "https://example.tailnet.ts.net@evil.com",
            "https://example.tailnet.ts.net/?secret=1",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                helper.dashboard_origin(url)

    def test_private_route_only(self) -> None:
        address = "example.tailnet.ts.net:8452"
        config: dict[str, Any] = {
            "Web": {address: {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8097"}}}},
            "TCP": {"8452": {"HTTPS": True}},
            "AllowFunnel": {},
        }
        self.assertEqual(helper.private_dashboard_url(config, 8097), f"https://{address}")
        config["AllowFunnel"] = {address: True}
        with self.assertRaises(RuntimeError):
            helper.private_dashboard_url(config, 8097)

    def test_session_exchange(self) -> None:
        with TemporaryDirectory() as directory:
            env = Path(directory) / ".env"
            env.write_text("PRINTER_PASSWORD=ignored\nPRINTER_API_TOKEN='test'\n")
            env.chmod(0o600)
            with ThreadingHTTPServer(("127.0.0.1", 0), _Dashboard) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    self.assertEqual(
                        helper.mint_session(env, server.server_port), "signed:cookie"
                    )
                    env.write_text("PRINTER_API_TOKEN=wrong\n")
                    with self.assertRaisesRegex(RuntimeError, "401"):
                        helper.mint_session(env, server.server_port)
                    env.chmod(0o644)
                    with self.assertRaises(ValueError):
                        helper.mint_session(env, server.server_port)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
