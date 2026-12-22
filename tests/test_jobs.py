"""Slice 7 module 4: the Postgres job queue — enqueue is the dedupe.

Real-database tests, opt-in (GITHUBTRIAGE_DB_TESTS=1, docker compose up -d),
each inside a transaction that is always rolled back.
"""

import os

import psycopg
import pytest

from githubtriage import db, jobs
from githubtriage.service.webhooks import WebhookJob

needs_db = pytest.mark.skipif(
    os.environ.get("GITHUBTRIAGE_DB_TESTS") != "1",
    reason="needs a running database: docker compose up -d, GITHUBTRIAGE_DB_TESTS=1",
)


def job(delivery="d-1", repo="owner/repo", number=42, action="opened"):
    return WebhookJob(
        delivery_id=delivery,
        event="issues",
        action=action,
        repo=repo,
        issue_number=number,
        installation_id=777,
        sender_login="u1",
        sender_type="User",
    )


@pytest.fixture
def conn():
    db.migrate()
    with db.connect() as c, c.transaction(force_rollback=True):
        yield c


@needs_db
def test_new_job_is_queued(conn):
    assert jobs.insert_job(conn, job()) is True
    status, attempts = conn.execute(
        "SELECT status, attempts FROM webhook_jobs WHERE delivery_id = 'd-1'"
    ).fetchone()
    assert (status, attempts) == ("queued", 0)


@needs_db
def test_same_delivery_is_a_duplicate(conn):
    assert jobs.insert_job(conn, job()) is True
    assert jobs.insert_job(conn, job()) is False


@needs_db
def test_same_event_other_delivery_is_a_duplicate(conn):
    assert jobs.insert_job(conn, job("d-1")) is True
    assert jobs.insert_job(conn, job("d-2")) is False


@needs_db
def test_repo_case_doesnt_make_a_new_job(conn):
    assert jobs.insert_job(conn, job("d-1", repo="Owner/Repo")) is True
    assert jobs.insert_job(conn, job("d-2", repo="owner/repo")) is False
    stored = conn.execute("SELECT repo FROM webhook_jobs").fetchone()[0]
    assert stored == "owner/repo"


@needs_db
def test_other_issue_is_a_new_job(conn):
    assert jobs.insert_job(conn, job("d-1", number=1)) is True
    assert jobs.insert_job(conn, job("d-2", number=2)) is True


@needs_db
def test_table_refuses_uppercase_repo_written_by_other_code(conn):
    # The CHECK is the backstop if code ever forgets to lower-case.
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        conn.execute(
            "INSERT INTO webhook_jobs (delivery_id, event, action, repo,"
            " issue_number, sender_login) VALUES ('x','issues','opened',"
            "'Owner/Repo', 1, 'u')"
        )


def test_enqueue_without_database_raises_not_configured(monkeypatch):
    from githubtriage.config import settings

    monkeypatch.setattr(settings, "database_url", None)
    with pytest.raises(db.DatabaseNotConfigured):
        jobs.enqueue_job(job())
