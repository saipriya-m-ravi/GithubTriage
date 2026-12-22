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
    # Only our row: the real table may hold real jobs (a test must not assume
    # it's empty — found once the live test left a `done` job in it).
    stored = conn.execute(
        "SELECT repo FROM webhook_jobs WHERE delivery_id = 'd-1'"
    ).fetchone()[0]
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


# --- module 5: claim, SKIP LOCKED, fencing, retry, leases -------------------
# These functions commit (as the worker needs), so they can't run inside the
# rolled-back transaction above. They use real rows under a test-only repo
# name, deleted afterwards, and run_after far in the past so they sort first.
# If REAL jobs are waiting, the tests skip: a test must never claim real work.

TEST_REPO = "zz-test/queue"


@pytest.fixture
def queue():
    db.migrate()
    with db.connect(autocommit=True) as c:
        real = c.execute(
            "SELECT count(*) FROM webhook_jobs WHERE repo <> %s"
            " AND status IN ('queued', 'running')",
            (TEST_REPO,),
        ).fetchone()[0]
        if real:
            pytest.skip(f"{real} real job(s) queued/running; not touching the queue")
        c.execute("DELETE FROM webhook_jobs WHERE repo = %s", (TEST_REPO,))

        def add(
            number,
            *,
            run_after="2000-01-01",
            status="queued",
            attempts=0,
            locked_until=None,
        ):
            return c.execute(
                "INSERT INTO webhook_jobs (delivery_id, event, action, repo,"
                " issue_number, sender_login, run_after, status, attempts,"
                " locked_until) VALUES (%s,'issues','opened',%s,%s,'u',%s,%s,%s,%s)"
                " RETURNING id",
                (
                    f"zz-{number}",
                    TEST_REPO,
                    number,
                    run_after,
                    status,
                    attempts,
                    locked_until,
                ),
            ).fetchone()[0]

        def row(job_id):
            return c.execute(
                "SELECT status, attempts, run_after > now(), locked_until,"
                " last_error, thread_id FROM webhook_jobs WHERE id = %s",
                (job_id,),
            ).fetchone()

        try:
            yield add, row
        finally:
            c.execute("DELETE FROM webhook_jobs WHERE repo = %s", (TEST_REPO,))


@needs_db
def test_claim_takes_the_oldest_and_leases_it(queue):
    add, row = queue
    first = add(1, run_after="2000-01-01")
    add(2, run_after="2000-01-02")
    with db.connect() as c:
        claimed = jobs.claim_job(c)
    assert (claimed.id, claimed.attempts) == (first, 1)
    status, attempts, _, locked_until, _, _ = row(first)
    assert (status, attempts) == ("running", 1) and locked_until is not None


@needs_db
def test_job_waiting_for_its_retry_time_is_not_claimed(queue):
    add, row = queue
    later = add(1, run_after="2999-01-01")
    with db.connect() as c:
        claimed = jobs.claim_job(c)
    assert claimed is None or claimed.id != later
    assert row(later)[0] == "queued"


@needs_db
def test_skip_locked_two_workers_never_get_the_same_job(queue):
    add, _ = queue
    one, two = add(1, run_after="2000-01-01"), add(2, run_after="2000-01-02")
    # Worker A is in the middle of claiming job one (row locked, not committed).
    with db.connect() as a, db.connect() as b:
        a.execute("SELECT id FROM webhook_jobs WHERE id = %s FOR UPDATE", (one,))
        claimed_by_b = jobs.claim_job(b)  # doesn't wait for A: skips the locked row
        a.rollback()
    assert claimed_by_b.id == two


@needs_db
def test_done_records_the_run(queue):
    add, row = queue
    add(1)
    with db.connect() as c:
        job = jobs.claim_job(c)
        assert jobs.mark_done(c, job, "owner/repo#1@20261222T000000.000000Z")
    status, _, _, locked_until, _, thread = row(job.id)
    assert status == "done" and locked_until is None and thread.endswith("Z")


@needs_db
def test_stale_worker_result_is_fenced_off(queue):
    add, row = queue
    add(1)
    with db.connect() as c:
        stale = jobs.claim_job(c)
        # Its lease expired; the job was re-claimed (attempt 2) by another worker.
        c.execute("UPDATE webhook_jobs SET status='queued' WHERE id=%s", (stale.id,))
        c.commit()
        fresh = jobs.claim_job(c)
        assert fresh.attempts == 2
        assert jobs.mark_done(c, stale, "late") is False  # ignored
        assert jobs.mark_done(c, fresh, "ok") is True
    assert row(fresh.id)[5] == "ok"


@needs_db
def test_retry_goes_back_to_the_queue_later(queue):
    add, row = queue
    add(1)
    with db.connect() as c:
        job = jobs.claim_job(c)
        assert (
            jobs.mark_retry_or_failed(c, job, "RuntimeError", retry_in=60) == "queued"
        )
    status, attempts, waits, locked_until, error, _ = row(job.id)
    assert (status, attempts, waits, locked_until, error) == (
        "queued",
        1,
        True,
        None,
        "RuntimeError",
    )


@needs_db
def test_last_attempt_fails_for_good(queue):
    add, row = queue
    add(1, attempts=jobs.MAX_ATTEMPTS - 1)
    with db.connect() as c:
        job = jobs.claim_job(c)
        assert job.attempts == jobs.MAX_ATTEMPTS
        assert (
            jobs.mark_retry_or_failed(c, job, "RuntimeError", retry_in=60) == "failed"
        )
    assert row(job.id)[0] == "failed"


@needs_db
def test_permanent_error_fails_on_the_first_attempt(queue):
    add, row = queue
    add(1)
    with db.connect() as c:
        job = jobs.claim_job(c)
        assert (
            jobs.mark_retry_or_failed(c, job, "NotFoundError", retry_in=None)
            == "failed"
        )
    status, attempts, _, _, error, _ = row(job.id)
    assert (status, attempts, error) == ("failed", 1, "NotFoundError")


@needs_db
def test_expired_lease_goes_back_to_the_queue(queue):
    add, row = queue
    dead = add(1, status="running", attempts=1, locked_until="2000-01-01")
    alive = add(2, status="running", attempts=1, locked_until="2999-01-01")
    with db.connect() as c:
        assert jobs.requeue_expired(c) == 1
    assert row(dead)[0] == "queued" and "lease expired" in row(dead)[4]
    assert row(alive)[0] == "running"


@needs_db
def test_expired_lease_on_the_last_attempt_fails(queue):
    add, row = queue
    dead = add(
        1, status="running", attempts=jobs.MAX_ATTEMPTS, locked_until="2000-01-01"
    )
    with db.connect() as c:
        jobs.requeue_expired(c)
    assert row(dead)[0] == "failed"
