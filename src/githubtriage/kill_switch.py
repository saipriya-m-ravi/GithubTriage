"""The kill switch (slice 7 module 11): pause all processing, at runtime.

    githubtriage pause --reason "bad drafts after the prompt change"
    githubtriage resume
    githubtriage status

While paused:
- webhooks are STILL ACCEPTED and queued (202) — nothing is lost; the queue
  simply waits. Refusing them would lose events: GitHub doesn't retry.
- the worker claims no jobs (it checks before every claim).
- nothing is posted: post() refuses; the run stays at that step with the
  decision saved, so `githubtriage retry` posts it after resuming.
- the public demo is off.

Stored in Postgres (service_flags), so every process sees it within a few
seconds and no restart is needed. Without a configured database (local CLI
use) there is nothing to pause. With one configured but unreachable, callers
that are about to do something public treat that as paused (fail closed).
"""

from dataclasses import dataclass
from datetime import datetime

import psycopg

from githubtriage import db
from githubtriage.config import settings

PAUSED = "paused"


class PausedError(RuntimeError):
    """The kill switch is on: no public action (posting) now."""


@dataclass(frozen=True)
class PauseState:
    paused: bool
    reason: str | None = None
    updated_by: str | None = None
    updated_at: datetime | None = None


def database_configured() -> bool:
    return bool(settings.database_url and settings.database_url.get_secret_value())


def pause_state() -> PauseState:
    """Raises db.DatabaseUnavailable if the database can't be reached."""
    if not database_configured():
        return PauseState(False)
    with db.connect() as conn:
        try:
            row = conn.execute(
                "SELECT value, reason, updated_by, updated_at FROM service_flags"
                " WHERE name = %s",
                (PAUSED,),
            ).fetchone()
        except psycopg.errors.UndefinedTable:
            # Migration 0007 not applied yet: the switch was never set.
            return PauseState(False)
    return PauseState(*row) if row else PauseState(False)


def is_paused() -> bool:
    return pause_state().paused


def set_paused(paused: bool, *, by: str, reason: str | None = None) -> PauseState:
    db.migrate()  # the CLI may be the first to touch a fresh database
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO service_flags (name, value, reason, updated_by)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (name) DO UPDATE
            SET value = EXCLUDED.value, reason = EXCLUDED.reason,
                updated_by = EXCLUDED.updated_by, updated_at = now()
            """,
            (PAUSED, paused, reason, by),
        )
        conn.commit()
    return pause_state()


def ensure_not_paused() -> None:
    """For public actions: raise PausedError if paused — or if we can't tell
    (database configured but down): fail closed, never post blind."""
    try:
        state = pause_state()
    except db.DatabaseUnavailable as e:
        raise PausedError("can't check the kill switch (database down)") from e
    if state.paused:
        raise PausedError(f"processing is paused: {state.reason or 'no reason given'}")
