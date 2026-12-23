"""The durable job queue (slice 7 modules 4–5): a table in the existing Postgres.

Module 4: enqueue with dedupe. Module 5: claim, finish, retry, recover.

A job's life:  queued ──claim──► running ──► done
                  ▲                 │
                  └── retry later ◄─┤ (attempts left)
                                    └──► failed (permanent error, or out of attempts)
A running job whose lease ran out (its worker died) goes back to queued.

Every transaction here is SHORT: claim and commit, then do the slow work (LLM
calls, minutes) outside any transaction, then record the outcome in another
short one. Holding a transaction open for minutes would keep row locks and
an open snapshot the whole time.
"""

from dataclasses import dataclass

import psycopg

from githubtriage import db
from githubtriage.service.webhooks import WebhookJob

MAX_ATTEMPTS = 3
# A claim is valid this long. Longer than any job should take (the slowest
# step is a few LLM calls with timeouts), so only a dead worker's job expires.
LEASE_SECONDS = 15 * 60


@dataclass(frozen=True)
class ClaimedJob:
    id: int
    delivery_id: str
    repo: str
    issue_number: int
    installation_id: int | None
    attempts: int  # including this one — also the claim's fencing token


def insert_job(conn: psycopg.Connection, job: WebhookJob) -> bool:
    """Insert the job unless it's a repeat. True = new job, False = duplicate.

    ON CONFLICT DO NOTHING (no target) covers BOTH unique keys — the delivery
    id and the event itself — and is atomic: two copies arriving at the same
    moment can't both get in (the database decides, not our code).
    """
    row = conn.execute(
        """
        INSERT INTO webhook_jobs
            (delivery_id, event, action, repo, issue_number, installation_id,
             sender_login)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT DO NOTHING
        RETURNING id
        """,
        (
            job.delivery_id,
            job.event,
            job.action,
            job.repo.lower(),  # GitHub names are case-insensitive
            job.issue_number,
            job.installation_id,
            job.sender_login,
        ),
    ).fetchone()
    return row is not None


def enqueue_job(job: WebhookJob) -> bool:
    """The service's enqueue: one short transaction, committed before we answer
    202 — once GitHub hears "accepted", the job survives any crash.

    Raises db.DatabaseNotConfigured / DatabaseUnavailable; the endpoint turns
    them into 503 so the delivery shows as failed in GitHub (and can be
    redelivered) instead of being silently lost.
    """
    with db.connect() as conn:
        is_new = insert_job(conn, job)
        conn.commit()
    return is_new


def claim_job(
    conn: psycopg.Connection, *, lease_seconds: int = LEASE_SECONDS
) -> ClaimedJob | None:
    """Take the oldest runnable job, or None. Commits, so the claim is visible
    to other workers at once.

    FOR UPDATE SKIP LOCKED: the inner SELECT locks the row it picks, and other
    workers running the same query at the same moment SKIP locked rows instead
    of waiting for them — so N workers take N different jobs, never the same
    one, without any coordination of their own.
    """
    row = conn.execute(
        """
        UPDATE webhook_jobs
        SET status = 'running',
            attempts = attempts + 1,
            started_at = now(),
            locked_until = now() + make_interval(secs => %s),
            last_error = NULL
        WHERE id = (
            SELECT id FROM webhook_jobs
            WHERE status = 'queued' AND run_after <= now()
            ORDER BY run_after, id
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING id, delivery_id, repo, issue_number, installation_id, attempts
        """,
        (lease_seconds,),
    ).fetchone()
    conn.commit()
    return ClaimedJob(*row) if row else None


# The outcome updates all say `AND status = 'running' AND attempts = %s`: the
# attempt number is a fencing token. If this worker was so slow that its lease
# expired and another worker re-claimed the job (attempts went up), this
# worker's late result changes nothing. Returns whether it applied.


def mark_done(conn: psycopg.Connection, job: ClaimedJob, thread_id: str | None) -> bool:
    applied = conn.execute(
        """
        UPDATE webhook_jobs
        SET status = 'done', finished_at = now(), locked_until = NULL,
            thread_id = %s, last_error = NULL
        WHERE id = %s AND status = 'running' AND attempts = %s
        """,
        (thread_id, job.id, job.attempts),
    ).rowcount
    conn.commit()
    return applied == 1


def mark_retry_or_failed(
    conn: psycopg.Connection,
    job: ClaimedJob,
    error: str,
    *,
    retry_in: float | None,
) -> str | None:
    """Back to the queue after `retry_in` seconds, or `failed` when retry_in is
    None (a permanent error) or this was the last attempt. Returns the new
    status, or None if the claim was no longer ours."""
    status = "failed" if retry_in is None or job.attempts >= MAX_ATTEMPTS else "queued"
    applied = conn.execute(
        """
        UPDATE webhook_jobs
        SET status = %s, last_error = %s, locked_until = NULL,
            run_after = now() + make_interval(secs => %s),
            finished_at = CASE WHEN %s THEN now() END
        WHERE id = %s AND status = 'running' AND attempts = %s
        """,
        (status, error[:200], retry_in or 0, status == "failed", job.id, job.attempts),
    ).rowcount
    conn.commit()
    return status if applied == 1 else None


def requeue_expired(conn: psycopg.Connection) -> int:
    """Running jobs whose lease ran out belong to a worker that died: back to
    the queue — or `failed` if they've used all attempts (a job that kills its
    worker every time must not loop forever). Returns how many."""
    changed = conn.execute(
        """
        UPDATE webhook_jobs
        SET status = CASE WHEN attempts >= %s THEN 'failed' ELSE 'queued' END,
            locked_until = NULL,
            last_error = 'lease expired (worker stopped?)',
            finished_at = CASE WHEN attempts >= %s THEN now() END
        WHERE status = 'running' AND locked_until < now()
        """,
        (MAX_ATTEMPTS, MAX_ATTEMPTS),
    ).rowcount
    conn.commit()
    return changed


def recent_runs(limit: int = 50) -> list[str]:
    """Runs the worker produced, newest first — what the approval page lists.
    (Runs started from the CLI aren't here; they're decided in the CLI.)"""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT thread_id FROM webhook_jobs"
            " WHERE status = 'done' AND thread_id IS NOT NULL"
            " ORDER BY finished_at DESC LIMIT %s",
            (limit,),
        ).fetchall()
    return [row[0] for row in rows]


def job_counts() -> dict[str, int]:
    """How many jobs are in each state (for `githubtriage status`)."""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT status, count(*) FROM webhook_jobs GROUP BY status ORDER BY status"
        ).fetchall()
    return dict(rows)


def job_latency(days: int = 7) -> dict[str, float | int | None]:
    """p50 / p95 seconds for jobs finished in the last `days` (for `status`):
    waiting = received → claimed (queue), working = claimed → finished
    (GitHub fetch + LLM calls). Measured on real jobs, not estimated."""
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT count(*),
              percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM started_at - received_at)),
              percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM started_at - received_at)),
              percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM finished_at - started_at)),
              percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM finished_at - started_at))
            FROM webhook_jobs
            WHERE status = 'done' AND finished_at > now() - make_interval(days => %s)
            """,
            (days,),
        ).fetchone()
    keys = ("jobs", "wait_p50", "wait_p95", "work_p50", "work_p95")
    return dict(zip(keys, row, strict=True))
