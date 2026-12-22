"""Slice 7 module 3: GitHub App authentication (JWT → installation token).

A throwaway RSA key is generated per test session; GitHub is an httpx.MockTransport.
"""

import json

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from githubtriage.config import settings
from githubtriage.github_app import (
    JWT_BACKDATE_SECONDS,
    JWT_LIFETIME_SECONDS,
    TOKEN_PERMISSIONS,
    AppCredentials,
    AppNotConfigured,
    GitHubApp,
    load_app_credentials,
    make_app_jwt,
)
from githubtriage.github_client import NotFoundError

NOW = 1_800_000_000.0  # a fixed clock
EXPIRES = "2027-01-15T09:00:00Z"  # = NOW + 1 hour


@pytest.fixture(scope="session")
def rsa_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def pem(rsa_key):
    return rsa_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


@pytest.fixture
def credentials(pem):
    from pydantic import SecretStr

    return AppCredentials(app_id="12345", private_key=SecretStr(pem))


class FakeGitHub:
    """Answers the three App endpoints and records every request."""

    def __init__(self, *, installed=True, slug="githubtriage-test"):
        self.requests: list[httpx.Request] = []
        self.installed = installed
        self.slug = slug
        self.issued = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/app":
            return httpx.Response(200, json={"slug": self.slug, "id": 12345})
        if path.endswith("/installation"):
            if not self.installed:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(200, json={"id": 777})
        if path.endswith("/access_tokens"):
            self.issued += 1
            return httpx.Response(
                201, json={"token": f"ghs_token{self.issued}", "expires_at": EXPIRES}
            )
        return httpx.Response(404)

    def paths(self):
        return [(r.method, r.url.path) for r in self.requests]


class Clock:
    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def github():
    return FakeGitHub()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def app(credentials, github, clock):
    return GitHubApp(
        credentials, transport=httpx.MockTransport(github.handler), clock=clock
    )


# --- credentials ---


def test_missing_settings_say_what_to_set(monkeypatch):
    monkeypatch.setattr(settings, "github_app_id", None)
    monkeypatch.setattr(settings, "github_app_private_key_path", None)
    with pytest.raises(AppNotConfigured, match="GITHUB_APP_ID"):
        load_app_credentials(settings)


def test_unreadable_key_names_the_path(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "github_app_id", "1")
    monkeypatch.setattr(settings, "github_app_private_key_path", tmp_path / "nope.pem")
    with pytest.raises(AppNotConfigured, match="nope.pem"):
        load_app_credentials(settings)


def test_a_file_that_isnt_a_key_is_refused(monkeypatch, tmp_path):
    not_a_key = tmp_path / "app.pem"
    not_a_key.write_text("hello", encoding="ascii")
    monkeypatch.setattr(settings, "github_app_id", "1")
    monkeypatch.setattr(settings, "github_app_private_key_path", not_a_key)
    with pytest.raises(AppNotConfigured, match="PEM"):
        load_app_credentials(settings)


def test_key_loads_and_never_prints(monkeypatch, tmp_path, pem):
    key_file = tmp_path / "app.pem"
    key_file.write_text(pem, encoding="ascii")
    monkeypatch.setattr(settings, "github_app_id", "12345")
    monkeypatch.setattr(settings, "github_app_private_key_path", key_file)
    creds = load_app_credentials(settings)
    assert creds.private_key.get_secret_value() == pem
    assert "PRIVATE KEY" not in repr(creds) and "PRIVATE KEY" not in str(creds)


# --- step 1: the App JWT ---


def test_jwt_is_rs256_signed_by_the_app_key(credentials, rsa_key):
    token = make_app_jwt(credentials, NOW).get_secret_value()
    claims = jwt.decode(
        token,
        rsa_key.public_key(),
        algorithms=["RS256"],
        options={"verify_exp": False, "verify_iat": False},
    )
    assert claims["iss"] == "12345"
    assert claims["iat"] == NOW - JWT_BACKDATE_SECONDS  # tolerate a slow clock
    assert claims["exp"] == NOW + JWT_LIFETIME_SECONDS
    assert claims["exp"] - NOW < 10 * 60  # GitHub's maximum


def test_jwt_signed_with_another_key_does_not_verify(credentials):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = make_app_jwt(credentials, NOW).get_secret_value()
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(
            token,
            other.public_key(),
            algorithms=["RS256"],
            options={"verify_exp": False, "verify_iat": False},
        )


# --- step 2: installation tokens ---


def test_token_is_requested_with_the_jwt_and_narrowed_to_one_repo(app, github):
    token = app.token_for("owner/repo")
    assert token.get_secret_value() == "ghs_token1"
    assert github.paths() == [
        ("GET", "/repos/owner/repo/installation"),
        ("POST", "/app/installations/777/access_tokens"),
    ]
    for request in github.requests:
        scheme, value = request.headers["authorization"].split(" ", 1)
        assert scheme == "Bearer" and value.count(".") == 2  # a JWT, not a token
    body = json.loads(github.requests[1].content)
    assert body == {"repositories": ["repo"], "permissions": TOKEN_PERMISSIONS}


def test_webhook_installation_id_skips_the_lookup(app, github):
    app.token_for("owner/repo", installation_id=999)
    assert github.paths() == [("POST", "/app/installations/999/access_tokens")]


def test_token_is_cached_while_fresh(app, github, clock):
    first = app.token_for("owner/repo")
    clock.now = NOW + 50 * 60  # 10 minutes left: still more than the 5-min margin
    assert app.token_for("owner/repo") is first
    assert github.issued == 1


def test_token_is_replaced_before_it_expires(app, github, clock):
    app.token_for("owner/repo")
    clock.now = NOW + 56 * 60  # 4 minutes left: inside the margin
    assert app.token_for("owner/repo").get_secret_value() == "ghs_token2"
    # The installation id was remembered: no second lookup.
    assert github.paths().count(("GET", "/repos/owner/repo/installation")) == 1


def test_repo_names_are_case_insensitive_for_the_cache(app, github):
    app.token_for("Owner/Repo")
    app.token_for("owner/repo")
    assert github.issued == 1


def test_each_repo_gets_its_own_token(app, github):
    app.token_for("owner/one")
    app.token_for("owner/two")
    assert github.issued == 2


def test_not_installed_is_not_found_and_leaks_no_jwt(credentials, clock):
    fake = FakeGitHub(installed=False)
    app = GitHubApp(
        credentials, transport=httpx.MockTransport(fake.handler), clock=clock
    )
    with pytest.raises(NotFoundError) as e:
        app.token_for("owner/elsewhere")
    jwt_value = fake.requests[0].headers["authorization"].split(" ", 1)[1]
    assert jwt_value not in str(e.value)


def test_bad_repo_name_never_reaches_github(app, github):
    with pytest.raises(ValueError):
        app.token_for("../etc/passwd")
    assert github.requests == []


# --- identity ---


def test_bot_login_is_slug_plus_bot_and_cached(app, github):
    assert app.bot_login() == "githubtriage-test[bot]"
    assert app.bot_login() == "githubtriage-test[bot]"
    assert github.paths() == [("GET", "/app")]
