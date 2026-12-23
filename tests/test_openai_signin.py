"""Sign in with ChatGPT: authorize, callback checks, ID-token verification, import, CLI."""

import http.client
import json
import logging
import re
import socket
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
import structlog
from cryptography.hazmat.primitives.asymmetric import rsa
from typer.testing import CliRunner

from printer.cli import app
from printer.harnesses.custom import openai_signin
from printer.harnesses.custom.openai_record import (
    PLAN_SCOPE,
    AuthFiles,
    HostIdentity,
    SignInRecord,
    load_host,
    load_record,
    save_record,
)
from printer.harnesses.custom.openai_signin import (
    AuthorizeRequest,
    SignInError,
    authorize_request,
    build_record,
    check_callback,
    import_record,
    sign_in,
    sign_out,
    verify_id_token,
    wait_for_callback,
)

ISSUER = "https://auth.openai.com"
NOW = 1_800_000_000.0
_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_JWKS = {
    "keys": [jwt.algorithms.RSAAlgorithm.to_jwk(_KEY.public_key(), as_dict=True) | {"kid": "k1"}]
}


def _id_token(**overrides: Any) -> str:
    claims = {
        "iss": ISSUER,
        "aud": "app_issued",
        "sub": "user-1",
        "email": "me@example.com",
        "nonce": "the-nonce",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
    } | overrides
    return jwt.encode(claims, _KEY, algorithm="RS256", headers={"kid": "k1"})


def _tokens(**overrides: Any) -> dict[str, Any]:
    return {
        "access_token": "access-1",
        "refresh_token": "refresh-1",
        "id_token": _id_token(),
        "expires_in": 3600,
        "earliest_refresh_at": NOW + 3240,
        "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
        "token_type": "Bearer",
    } | overrides


@pytest.fixture
def files(tmp_path: Path) -> AuthFiles:
    return AuthFiles(tmp_path / "auth")


def _record(files: AuthFiles, **overrides: Any) -> SignInRecord:
    host = load_host(files).ext_agent_host_id
    record = build_record(
        _tokens(),
        {"sub": "user-1", "email": "me@example.com"},
        client_id="app_issued",
        host_id=host,
        consented_at=NOW - 5,
        now=NOW,
    )
    return SignInRecord(**(record.__dict__ | overrides))


# ── Authorize and callback ──────────────────────────────────────────────────


def test_a_first_registration_asks_for_a_dynamic_client_named_printer() -> None:
    request = authorize_request(HostIdentity("urn:uuid:host-1"), 1455)
    url = urllib.parse.urlsplit(request.url)
    params = dict(urllib.parse.parse_qsl(url.query))
    assert f"{url.scheme}://{url.netloc}{url.path}" == f"{ISSUER}/api/accounts/authorize"
    challenge = params.pop("code_challenge")
    assert params == {
        "client_id": "dynamic_agent_client",
        "response_type": "code",
        "redirect_uri": "http://127.0.0.1:1455/auth/callback",
        "scope": f"openid profile email offline_access resource.invoke {PLAN_SCOPE}",
        "resource": "https://api.openai.com/v1",
        "state": request.state,
        "nonce": request.nonce,
        "code_challenge_method": "S256",
        "ext_agent_host_id": "urn:uuid:host-1",
        "agent_name_hint": "Printer",
    }
    assert challenge and challenge != request.verifier
    assert len({request.state, request.nonce, request.verifier}) == 3
    assert "the-" not in repr(request) and request.verifier not in repr(request)


def test_a_saved_registration_is_reused_without_a_name_hint() -> None:
    request = authorize_request(HostIdentity("urn:uuid:host-1", "app_saved"), 50123)
    params = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.url).query))
    assert params["client_id"] == "app_saved"
    assert "agent_name_hint" not in params
    assert params["redirect_uri"] == "http://127.0.0.1:50123/auth/callback"


def _request(client_id: str | None = None) -> AuthorizeRequest:
    return AuthorizeRequest(
        url="u", redirect_uri="r", state="s", nonce="n", verifier="v", client_id=client_id
    )


@pytest.mark.parametrize(
    ("query", "client_id", "reason"),
    [
        ({"error": "access_denied", "state": "s"}, None, "refused: access_denied"),
        ({"code": "c", "iss": "https://evil.example", "client_id": "a"}, None, "another issuer"),
        ({"code": "c", "client_id": "app_other"}, "app_saved", "another registration"),
        ({"code": "c"}, None, "no client_id"),
        ({"client_id": "app_issued"}, None, "no authorization code"),
    ],
)
def test_a_bad_callback_is_refused(
    query: dict[str, str], client_id: str | None, reason: str
) -> None:
    with pytest.raises(SignInError, match=reason):
        check_callback(query, _request(client_id))


def test_a_good_callback_gives_the_code_and_the_issued_client() -> None:
    query = {"code": "c", "iss": ISSUER, "client_id": "app_issued", "state": "s"}
    assert check_callback(query, _request()) == ("c", "app_issued")
    assert check_callback({"code": "c"}, _request("app_saved")) == ("c", "app_saved")


def test_the_callback_server_ignores_another_state() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    got: dict[str, str] = {}
    thread = threading.Thread(target=lambda: got.update(wait_for_callback(port, "s1", 10)))
    thread.start()

    def get(path: str) -> int:
        for _ in range(100):
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", path)
                return conn.getresponse().status
            except ConnectionRefusedError:
                time.sleep(0.01)
        raise AssertionError("the callback server never listened")

    assert get("/auth/callback?state=other&code=x") == 400
    assert get("/auth/callback?state=s1&code=c1") == 200
    thread.join(5)
    assert got == {"state": "s1", "code": "c1"}


# ── Verification ────────────────────────────────────────────────────────────


def test_a_valid_id_token_verifies() -> None:
    claims = verify_id_token(_id_token(), _JWKS, client_id="app_issued", nonce="the-nonce")
    assert claims["sub"] == "user-1"


@pytest.mark.parametrize(
    ("token", "reason"),
    [
        (_id_token(aud="app_other"), "InvalidAudienceError"),
        (_id_token(iss="https://evil.example"), "InvalidIssuerError"),
        (_id_token(exp=int(time.time()) - 60), "ExpiredSignatureError"),
        (_id_token(nonce="replayed"), "nonce doesn't match"),
    ],
)
def test_a_bad_id_token_is_refused(token: str, reason: str) -> None:
    with pytest.raises(SignInError, match=reason):
        verify_id_token(token, _JWKS, client_id="app_issued", nonce="the-nonce")


def test_an_id_token_signed_by_another_key_is_refused() -> None:
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = jwt.encode({"sub": "x"}, other, algorithm="RS256", headers={"kid": "k1"})
    with pytest.raises(SignInError, match="InvalidSignatureError") as caught:
        verify_id_token(forged, _JWKS, client_id="app_issued", nonce="n")
    assert forged not in str(caught.value)


def test_a_record_needs_the_plan_scope() -> None:
    with pytest.raises(SignInError, match="plan usage wasn't granted"):
        build_record(
            _tokens(scope="openid email"),
            {"sub": "s"},
            client_id="c",
            host_id="h",
            consented_at=NOW,
            now=NOW,
        )


# ── The whole flow, against a fake issuer ───────────────────────────────────


class FakeIssuer:
    """auth.openai.com as the flow sees it: discovery, keys, token and revocation."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.nonces: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "auth.openai.com"
        path = request.url.path
        if path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "token_endpoint": f"{ISSUER}/api/accounts/oauth/token",
                    "revocation_endpoint": f"{ISSUER}/api/accounts/oauth/revoke",
                    "jwks_uri": f"{ISSUER}/.well-known/jwks.json",
                },
            )
        if path == "/.well-known/jwks.json":
            return httpx.Response(200, json=_JWKS)
        form = dict(urllib.parse.parse_qsl(request.content.decode()))
        self.events.append(f"{path} {form.get('grant_type') or form.get('token_type_hint')}")
        if path == "/api/accounts/oauth/revoke":
            return httpx.Response(200)
        assert form["code_verifier"] and form["resource"] == "https://api.openai.com/v1"
        return httpx.Response(200, json=_tokens(id_token=_id_token(nonce=self.nonces[-1])))


@pytest.fixture
def fake_flow(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Route sign-in's HTTP to a fake issuer and answer the callback with its state."""
    issuer = FakeIssuer()
    transport = httpx.MockTransport(issuer.handle)
    monkeypatch.setattr(openai_signin, "_http", lambda: httpx.AsyncClient(transport=transport))
    monkeypatch.setattr(openai_signin, "callback_port", lambda registered: 1455)
    real_authorize = openai_signin.authorize_request

    def authorize(host: HostIdentity, port: int) -> AuthorizeRequest:
        request = real_authorize(host, port)
        issuer.nonces.append(request.nonce)
        return request

    def callback(port: int, state: str, timeout: float) -> dict[str, str]:
        issuer.events.append("callback")
        return {"code": "c1", "state": state, "iss": ISSUER, "client_id": "app_issued"}

    monkeypatch.setattr(openai_signin, "authorize_request", authorize)
    monkeypatch.setattr(openai_signin, "wait_for_callback", callback)
    return issuer.events


async def test_sign_in_saves_a_new_client_id_before_the_exchange(fake_flow: list[str]) -> None:
    def save(client_id: str) -> None:
        fake_flow.append(f"save {client_id}")

    record = await sign_in(
        HostIdentity("urn:uuid:h"),
        consented_at=NOW,
        save_client_id=save,
        on_url=lambda url: None,
        open_browser=False,
    )
    assert fake_flow == [
        "callback",
        "save app_issued",
        "/api/accounts/oauth/token authorization_code",
    ]
    assert (record.client_id, record.ext_agent_host_id, record.email) == (
        "app_issued",
        "urn:uuid:h",
        "me@example.com",
    )
    assert record.refreshed_at is None and record.background_use_consented_at == NOW


# ── Import and sign-out ─────────────────────────────────────────────────────


def test_import_saves_the_record_and_its_client_id(files: AuthFiles) -> None:
    record = _record(files)
    import_record(files, json.dumps(record.to_json()).encode())
    assert load_record(files) == record
    assert load_host(files).client_id == "app_issued"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"ext_agent_host_id": "urn:uuid:elsewhere"}, "is for host urn:uuid:elsewhere"),
        ({"scopes": ["openid"]}, "scope wasn't granted"),
        ({"background_use_consented_at": 0}, "no consent"),
    ],
)
def test_import_refuses_a_foreign_or_incomplete_record(
    files: AuthFiles, change: dict[str, Any], reason: str
) -> None:
    raw = json.dumps(_record(files).to_json() | change).encode()
    with pytest.raises(SignInError, match=reason):
        import_record(files, raw)
    assert load_record(files) is None


def test_import_refuses_a_record_no_newer_than_the_current_one(files: AuthFiles) -> None:
    save_record(files, _record(files, signed_in_at=NOW + 10))
    with pytest.raises(SignInError, match="no newer"):
        import_record(files, json.dumps(_record(files).to_json()).encode())


async def test_sign_out_revokes_and_keeps_the_registration(
    files: AuthFiles, fake_flow: list[str]
) -> None:
    save_record(files, _record(files))
    host = load_host(files)
    assert await sign_out(files) is True
    assert fake_flow == ["/api/accounts/oauth/revoke refresh_token"]
    assert load_record(files) is None
    assert load_host(files) == host
    assert await sign_out(files) is False


# ── CLI ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def cli_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AuthFiles:
    files = AuthFiles(tmp_path / "auth")
    monkeypatch.setattr("printer.cli_openai.default_auth_files", lambda: files)
    return files


def test_host_id_prints_the_ids_as_json(cli_files: AuthFiles) -> None:
    result = CliRunner().invoke(app, ["openai-auth", "host-id"])
    assert result.exit_code == 0, result.output
    shown = json.loads(result.stdout)
    assert shown == {"ext_agent_host_id": load_host(cli_files).ext_agent_host_id, "client_id": None}


def test_sign_in_for_writes_the_record_only_to_stdout(
    cli_files: AuthFiles, fake_flow: list[str]
) -> None:
    result = CliRunner().invoke(
        app, ["openai-auth", "sign-in-for", "--host-id", "urn:uuid:vps"], input="y\n"
    )
    assert result.exit_code == 0, result.output
    # The runner echoes the typed consent into stdout; a terminal echoes it itself.
    record = SignInRecord.from_json(json.loads(result.stdout.splitlines()[-1]))
    assert record.ext_agent_host_id == "urn:uuid:vps"
    assert not cli_files.record.exists()
    # The registration is stashed for that host (non-secret), and reused next time.
    stash = json.loads(cli_files.stash("urn:uuid:vps").read_text())
    assert stash == {"ext_agent_host_id": "urn:uuid:vps", "client_id": "app_issued"}
    assert "access-1" not in result.stderr


def test_openai_auth_logs_to_stderr(cli_files: AuthFiles, monkeypatch: pytest.MonkeyPatch) -> None:
    """stdout is the record's pipe: a log line there would corrupt the import."""

    def noisy_host(files: AuthFiles) -> HostIdentity:
        structlog.get_logger().warning("noise")
        return load_host(files)

    monkeypatch.setattr("printer.cli_openai.load_host", noisy_host)
    result = CliRunner().invoke(app, ["openai-auth", "host-id"])
    assert result.exit_code == 0, result.output
    assert "noise" in result.stderr
    json.loads(result.stdout)


def test_sign_in_needs_consent(cli_files: AuthFiles, fake_flow: list[str]) -> None:
    result = CliRunner().invoke(
        app, ["openai-auth", "sign-in-for", "--host-id", "urn:uuid:vps"], input="n\n"
    )
    assert result.exit_code == 1
    assert result.stdout.strip() == "n" and fake_flow == []


def test_import_reads_stdin_and_echoes_nothing_of_the_record(cli_files: AuthFiles) -> None:
    record = _record(cli_files)
    result = CliRunner().invoke(app, ["openai-auth", "import"], input=json.dumps(record.to_json()))
    assert result.exit_code == 0, result.output
    assert load_record(cli_files) == record
    assert "access-1" not in result.output and "refresh-1" not in result.output


def test_sign_out_runs_without_a_prompt(cli_files: AuthFiles, fake_flow: list[str]) -> None:
    save_record(cli_files, _record(cli_files))
    result = CliRunner().invoke(app, ["openai-auth", "sign-out"])
    assert result.exit_code == 0, result.output
    assert fake_flow == ["/api/accounts/oauth/revoke refresh_token"]
    assert load_record(cli_files) is None
    again = CliRunner().invoke(app, ["openai-auth", "sign-out"])
    assert (again.exit_code, again.stderr.strip()) == (0, "Not signed in")


LOCAL = "http://127.0.0.1:11434/v1"


@pytest.mark.parametrize(
    ("base_url", "prompt", "saved"),
    [
        ("", "OpenAI API key", "custom_openai runs now bill this key"),
        (
            LOCAL,
            "Its API key (any placeholder for a server that doesn't check keys)",
            f"custom_openai runs now go to {LOCAL}",
        ),
    ],
)
def test_setup_asks_for_the_endpoint_before_its_key(
    tmp_path: Path, base_url: str, prompt: str, saved: str
) -> None:
    from dotenv import dotenv_values

    from printer.cli_openai import setup_menu

    env_file = tmp_path / ".env"
    env_file.touch()
    runner = CliRunner()
    with runner.isolation(input=f"3\n{base_url}\nplaceholder\n6\n") as (_out, err, _both):
        setup_menu(str(env_file))
        shown = " ".join(err.getvalue().decode().split())
    assert shown.index("Responses API base URL") < shown.index(prompt)
    assert saved in shown
    values = dotenv_values(env_file)
    assert (values["CUSTOM_OPENAI__AUTH_MODE"], values["CUSTOM_OPENAI__API_KEY"]) == (
        "api_key",
        "placeholder",
    )
    assert values.get("CUSTOM_OPENAI__BASE_URL") == (base_url or None)


@pytest.mark.parametrize("choice", ["1", "3"], ids=["chatgpt", "openai-key"])
def test_setup_removes_no_base_url_that_isnt_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    choice: str,
) -> None:
    """.env.example leaves the base URL commented out: choosing OpenAI's endpoint
    removes nothing and warns of nothing."""
    from printer.cli_openai import setup_menu

    monkeypatch.setattr("printer.cli_openai.sign_in_here", lambda: None)
    env_file = tmp_path / ".env"
    env_file.write_text("# CUSTOM_OPENAI__BASE_URL=\n")
    answers = {"1": "1\n6\n", "3": "3\n\nplaceholder\n6\n"}[choice]
    with caplog.at_level(logging.WARNING), CliRunner().isolation(input=answers):
        setup_menu(str(env_file))

    assert not [r for r in caplog.records if "not removed" in r.getMessage()]
    assert env_file.read_text().startswith("# CUSTOM_OPENAI__BASE_URL=\n")


@pytest.mark.parametrize(
    ("configured", "defaults"),
    [(False, ["[1]", "[6]"]), (True, ["[6]"])],
    ids=["nothing-yet", "a-key-set"],
)
def test_setup_offers_the_sign_in_first_until_one_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: bool, defaults: list[str]
) -> None:
    """With nothing configured, Enter at the menu starts the ChatGPT sign-in, which asks
    for consent first; once that's answered, Enter means Done."""
    from printer.cli_openai import setup_menu

    if configured:
        monkeypatch.setenv("CUSTOM_OPENAI__AUTH_MODE", "api_key")
        monkeypatch.setenv("CUSTOM_OPENAI__API_KEY", "placeholder")
    monkeypatch.setattr("printer.support.paths.AUTH_DIR", tmp_path / "auth")
    env_file = tmp_path / ".env"
    env_file.touch()
    with CliRunner().isolation(input="\n" * 3) as (_out, err, _both):
        setup_menu(str(env_file))
        shown = err.getvalue().decode()
    assert re.findall(r"\[6\] Done (\[\d\]):", shown) == defaults
    assert ("Allow background use?" in shown) is not configured
    assert env_file.read_text() == ""
    assert not (tmp_path / "auth").exists()


@pytest.mark.parametrize(
    ("answers", "advised"), [("6\n", False), ("1\n6\n", True)], ids=["done", "this-machine"]
)
def test_setup_says_which_chatgpt_choice_a_container_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: str, advised: bool
) -> None:
    """The menu comes first. A sign-in for this machine is followed by the choice a
    container needs instead."""
    from printer.cli_openai import setup_menu

    monkeypatch.setattr("printer.cli_openai.sign_in_here", lambda: None)
    env_file = tmp_path / ".env"
    env_file.touch()
    with CliRunner().isolation(input=answers) as (_out, err, _both):
        setup_menu(str(env_file))
        shown = " ".join(err.getvalue().decode().split())
    assert shown.startswith("custom_openai: ")
    assert (
        "For Printer in a container, sign in with [2], the container being the other machine "
        "(docs/operations.md, Signing in with ChatGPT on a server): a sign-in from [1] stays "
        "on this machine." in shown
    ) is advised


def test_setup_points_another_machine_choice_at_the_container_command(tmp_path: Path) -> None:
    from printer.cli_openai import setup_menu

    env_file = tmp_path / ".env"
    env_file.touch()
    with CliRunner().isolation(input="2\n6\n") as (_out, err, _both):
        setup_menu(str(env_file))
        shown = " ".join(err.getvalue().decode().split())
    assert "here: uv run printer openai-auth sign-in-for --host-id <its id> " in shown
    assert (
        "The record goes down the pipe and is never saved on this machine. For a container, "
        "docs/operations.md (Signing in with ChatGPT on a server) has the command." in shown
    )
