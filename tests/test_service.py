"""Slice 7 module 1: the FastAPI app skeleton and its health checks."""

import pytest
from fastapi.testclient import TestClient

from githubtriage import db
from githubtriage.config import settings
from githubtriage.service import app as service_app

SECRET_URL = "postgresql://user:SUPER-SECRET@db.example:5432/x"


@pytest.fixture
def client():
    # `with` runs the lifespan (startup/shutdown), like a real server.
    with TestClient(service_app.create_app()) as c:
        yield c


def fake_ping(error=None):
    def ping(**kwargs):
        if error:
            raise error

    return ping


def test_liveness_checks_nothing_else(client, monkeypatch):
    # Even with the database down, the process is alive: no restart.
    monkeypatch.setattr(db, "ping", fake_ping(db.DatabaseUnavailable("down")))
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_when_database_reachable(client, monkeypatch):
    monkeypatch.setattr(db, "ping", fake_ping())
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "checks": {"database": "ok"}}


def test_not_ready_when_database_down(client, monkeypatch):
    monkeypatch.setattr(db, "ping", fake_ping(db.DatabaseUnavailable("down")))
    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["checks"] == {"database": "unavailable"}


def test_database_not_configured_is_not_a_failure_yet(client, monkeypatch):
    monkeypatch.setattr(settings, "database_url", None)
    r = client.get("/readyz")
    assert r.status_code == 200
    assert r.json()["checks"] == {"database": "not_configured"}


def test_readiness_never_leaks_the_database_url(client, monkeypatch):
    # The real ping, against an unreachable host with a password in the URL.
    from pydantic import SecretStr

    monkeypatch.setattr(settings, "database_url", SecretStr(SECRET_URL))

    def unreachable(url, **kwargs):
        import psycopg

        raise psycopg.OperationalError(f"connection to {url} failed")

    monkeypatch.setattr(db.psycopg, "connect", unreachable)
    r = client.get("/readyz")
    assert r.status_code == 503
    assert "SUPER-SECRET" not in r.text and "db.example" not in r.text


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_no_public_api_docs(client, path):
    assert client.get(path).status_code == 404


def test_startup_configures_tracing(monkeypatch):
    calls = []
    monkeypatch.setattr(service_app, "configure_tracing", calls.append)
    with TestClient(service_app.create_app()):
        pass
    assert calls == [settings]


def test_each_call_builds_a_fresh_app():
    assert service_app.create_app() is not service_app.create_app()
