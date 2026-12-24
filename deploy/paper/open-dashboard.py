"""Open the paper dashboard using an SSH-authenticated browser session."""

import argparse
import http.client
import json
import subprocess
import sys
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ENV_FILE = Path("/var/lib/printer-paper-config/.env")
DASHBOARD_PORT = 8097
COOKIE_NAME = "printer_session"


def _credential(env_file: Path) -> str:
    if env_file.stat().st_mode & 0o077:
        raise ValueError("Printer configuration must not be readable by other users.")
    values: dict[str, str] = {}
    for line in env_file.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip().upper()
        if sep and key in ("PRINTER_API_TOKEN", "PRINTER_PASSWORD"):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            values[key] = value
    credential = values.get("PRINTER_API_TOKEN") or values.get("PRINTER_PASSWORD")
    if not credential:
        raise ValueError("No Printer dashboard credential is configured.")
    return credential


def mint_session(env_file: Path, port: int) -> str:
    """Exchange the host's protected credential for a signed session cookie."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(
            "POST",
            "/api/auth/session",
            headers={"Authorization": f"Bearer {_credential(env_file)}"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Printer refused session authentication ({response.status}).")
        cookie = SimpleCookie()
        for name, value in response.getheaders():
            if name.lower() == "set-cookie":
                cookie.load(value)
        session = cookie.get(COOKIE_NAME)
        if session is None or not session.value or not session["httponly"]:
            raise RuntimeError("Printer did not return an authenticated session.")
        return session.value
    finally:
        connection.close()


def dashboard_origin(url: str) -> str:
    """Limit the helper to a private HTTPS Tailscale Serve origin."""
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".ts.net")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Supply the HTTPS Tailscale dashboard origin (without a path).")
    # Validate an explicitly supplied port as well.
    port = parsed.port
    return f"https://{parsed.hostname}" + (f":{port}" if port is not None else "")


def private_dashboard_url(config: dict[str, Any], port: int) -> str:
    """Find exactly one HTTPS Serve route to the paper dashboard, never Funnel."""
    routes = []
    for address, web in config.get("Web", {}).items():
        if (
            config.get("AllowFunnel", {}).get(address)
            or web.get("Handlers") != {"/": {"Proxy": f"http://127.0.0.1:{port}"}}
            or not config.get("TCP", {}).get(address.rpartition(":")[2], {}).get("HTTPS")
        ):
            continue
        routes.append(dashboard_origin(f"https://{address}"))
    if len(routes) != 1:
        raise RuntimeError("Expected exactly one private HTTPS Serve route to Printer.")
    return routes[0]


def open_dashboard(host: str, channel: str) -> None:
    from playwright.sync_api import sync_playwright

    if not host or host.startswith("-") or any(char.isspace() for char in host):
        raise ValueError("Supply an SSH destination (user@host).")
    # Send the helper itself over SSH. Only the signed cookie, never the API
    # token or password hash, comes back from the VPS.
    receipt = subprocess.run(
        ["ssh", "-T", host, "python3 - --mint-session"],
        input=Path(__file__).read_text(),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    ).stdout.strip()
    result = json.loads(receipt)
    origin = dashboard_origin(result["url"])
    session = result["session"]
    if not session or any(char.isspace() for char in session):
        raise RuntimeError("SSH did not return a valid session cookie.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=False,
            channel=None if channel == "chromium" else channel,
            args=["--start-maximized"],
        )
        try:
            context = browser.new_context(no_viewport=True)
            context.add_cookies(
                [
                    {
                        "name": COOKIE_NAME,
                        "value": session,
                        "url": origin,
                        "httpOnly": True,
                        "secure": True,
                        "sameSite": "Lax",
                    }
                ]
            )
            page = context.new_page()
            page.goto(origin)
            if urlsplit(page.url).path == "/login":
                raise RuntimeError("Printer did not accept the session from this VPS.")
            sys.stderr.write("Printer is open. Close the browser window to end this session.\n")
            page.wait_for_event("close", timeout=0)
        finally:
            browser.close()


def main() -> None:
    if sys.argv[1:] == ["--mint-session"]:
        config = json.loads(
            subprocess.run(
                ["tailscale", "serve", "status", "--json"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
        )
        url = private_dashboard_url(config, DASHBOARD_PORT)
        session = mint_session(ENV_FILE, DASHBOARD_PORT)
        sys.stdout.write(json.dumps({"url": url, "session": session}) + "\n")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ssh_host", help="SSH destination for the paper VPS")
    parser.add_argument("--channel", choices=("chrome", "chromium"), default="chrome")
    args = parser.parse_args()
    open_dashboard(args.ssh_host, args.channel)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Printer dashboard: {error}")
