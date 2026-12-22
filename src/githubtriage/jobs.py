"""The durable job queue (slice 7 modules 4–5): a table in the existing Postgres.

Module 4: enqueue with dedupe. Module 5 adds the worker that claims jobs.
"""

import psycopg

from githubtriage import db
from githubtriage.service.webhooks import WebhookJob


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
