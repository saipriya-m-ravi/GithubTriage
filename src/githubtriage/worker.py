"""The worker (slice 7 module 5): takes jobs from the queue and triages them.

    uv run githubtriage-worker

A separate process from the web service: the service only accepts webhooks
(fast, must answer in ~10 s); the worker does the slow part (GitHub + LLM
calls). More throughput = start more workers — `SKIP LOCKED` makes sure each
job goes to exactly one. Default: one, since Groq allows 8k tokens a minute.

Per job: claim → fetch the issue with a fresh installation token (never the
webhook payload) → run the graph until it pauses for approval → record the
outcome. Errors are sorted into "try again later" and "trying again won't help".
"""

import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from githubtriage import db, jobs, kill_switch
from githubtriage.checkpointing import open_checkpointer
from githubtriage.config import settings
from githubtriage.github_app import GitHubApp, load_app_credentials
from githubtriage.github_client import (
    AuthError,
    GitHubClient,
    NotFoundError,
    RateLimitError,
)
from githubtriage.github_issues import NotAnIssueError, state_from_github
from githubtriage.graph import build_graph
from githubtriage.jobs import ClaimedJob
from githubtriage.logging_setup import bind, configure_logging
from githubtriage.models import TriageState
from githubtriage.observability import configure_tracing
from githubtriage.runs import start_run

logger = logging.getLogger(__name__)

POLL_SECONDS = 2.0  # idle wait between "any job?" checks
PAUSED_POLL_SECONDS = 5.0  # while the kill switch is on: "still paused?"
REAP_EVERY_SECONDS = 60.0  # how often to look for expired leases
# Backoff after attempt 1, 2 (attempt 3 is the last: MAX_ATTEMPTS).
RETRY_DELAYS = (60.0, 300.0)
# A soft deadline: Python can't safely kill a thread mid-call, so each external
# call has its own timeout (GitHub 30 s, LLM 60 s with 2 retries) and a job
# over this is logged. A hard limit would need a process per job.
SOFT_DEADLINE_SECONDS = 10 * 60

# "Trying again won't help": the issue is gone or private to us, it's a pull
# request, or the App lost its permission. Recorded as failed at once.
PERMANENT_ERRORS = (NotFoundError, NotAnIssueError, AuthError)


@dataclass(frozen=True)
class Outcome:
    status: str  # "done" | "retry" | "failed"
    thread: str | None = None
    error: str | None = None  # exception TYPE only (messages can hold issue text)
    retry_in: float | None = None


FetchState = Callable[[ClaimedJob], TriageState]
Triage = Callable[[TriageState, ClaimedJob], str]  # returns the run's thread id


def handle(job: ClaimedJob, *, fetch_state: FetchState, triage: Triage) -> Outcome:
    """One job, start to finish. Never raises: every failure becomes an Outcome,
    so one bad job can't stop the worker."""
    started = time.monotonic()
    try:
        state = fetch_state(job)
        thread = triage(state, job)
    except PERMANENT_ERRORS as e:
        return Outcome("failed", error=type(e).__name__)
    except RateLimitError as e:
        # GitHub said when: wait at least that long.
        return Outcome("retry", error=type(e).__name__, retry_in=max(e.retry_after, 60))
    except Exception as e:
        logger.exception("job %s (%s#%d) failed", job.id, job.repo, job.issue_number)
        delay = RETRY_DELAYS[min(job.attempts, len(RETRY_DELAYS)) - 1]
        return Outcome("retry", error=type(e).__name__, retry_in=delay)
    elapsed = time.monotonic() - started
    if elapsed > SOFT_DEADLINE_SECONDS:
        logger.warning(
            "job %s took %.0f s (soft deadline %d s)",
            job.id,
            elapsed,
            SOFT_DEADLINE_SECONDS,
        )
    return Outcome("done", thread=thread)


def record(conn, job: ClaimedJob, outcome: Outcome) -> None:
    if outcome.status == "done":
        applied = jobs.mark_done(conn, job, outcome.thread)
        new_status = "done" if applied else None
    else:
        new_status = jobs.mark_retry_or_failed(
            conn,
            job,
            outcome.error or "error",
            retry_in=outcome.retry_in if outcome.status == "retry" else None,
        )
    if new_status is None:
        # Our lease expired and someone else re-claimed the job: our result is
        # stale, and the fencing token made the database ignore it.
        logger.warning("job %s: result ignored (claim no longer ours)", job.id)
    else:
        logger.info(
            "job %s %s#%d → %s%s",
            job.id,
            job.repo,
            job.issue_number,
            new_status,
            f" ({outcome.error})" if outcome.error else "",
        )


def run_once(*, fetch_state: FetchState, triage: Triage) -> bool:
    """Claim and handle at most one job. False = the queue had nothing to run."""
    with db.connect() as conn:
        job = jobs.claim_job(conn)
    if job is None:
        return False
    # Every line logged while handling this job — ours, the GitHub client's,
    # the graph's — carries the job and the delivery that caused it.
    with bind(delivery=job.delivery_id, job=job.id):
        logger.info(
            "job %s: %s#%d (attempt %d)",
            job.id,
            job.repo,
            job.issue_number,
            job.attempts,
        )
        # The slow part runs with NO connection or transaction open.
        outcome = handle(job, fetch_state=fetch_state, triage=triage)
        with db.connect() as conn:
            record(conn, job, outcome)
    return True


def run_forever(
    stop: threading.Event, *, fetch_state: FetchState, triage: Triage
) -> None:
    """Until `stop` is set: reap expired leases now and then, take jobs, idle
    between. Stopping lets the current job finish — no half-done jobs."""
    next_reap = 0.0
    was_paused = False
    while not stop.is_set():
        try:
            if time.monotonic() >= next_reap:
                with db.connect() as conn:
                    if n := jobs.requeue_expired(conn):
                        logger.warning("requeued %d job(s) with an expired lease", n)
                next_reap = time.monotonic() + REAP_EVERY_SECONDS
            # The kill switch, checked before every claim: a paused worker
            # takes nothing; jobs keep waiting safely in the queue.
            paused = kill_switch.is_paused()
            if paused != was_paused:  # log changes, not every poll
                logger.warning(
                    "kill switch %s",
                    "ON: not taking jobs" if paused else "off: resuming",
                )
                was_paused = paused
            if paused:
                stop.wait(PAUSED_POLL_SECONDS)
                continue
            if not run_once(fetch_state=fetch_state, triage=triage):
                stop.wait(POLL_SECONDS)
        except (db.DatabaseUnavailable, db.DatabaseNotConfigured):
            # The queue itself is down: nothing to do but wait and try again.
            logger.error("job queue unavailable; retrying in %d s", 10)
            stop.wait(10)


# --- wiring for the real process ------------------------------------------------


def github_fetcher(app: GitHubApp) -> FetchState:
    def fetch_state(job: ClaimedJob) -> TriageState:
        token = app.token_for(job.repo, installation_id=job.installation_id)
        with GitHubClient(token, settings.github_api_url) as gh:
            return state_from_github(gh.get_issue(job.repo, job.issue_number))

    return fetch_state


def main() -> int:
    configure_logging()  # same format, redaction, one line per event
    # Fail at startup, not on the first job: everything a job needs.
    app = GitHubApp(load_app_credentials(settings), settings.github_api_url)
    configure_tracing(settings)
    # Compose runs migrations first as their own step (module 10); this stays
    # for `uv run githubtriage-worker` and is harmless there (applied ones skip).
    applied = db.migrate()
    if applied:
        logger.info("applied migrations: %s", applied)

    stop = threading.Event()

    def request_stop(signum, frame):
        logger.info("stopping after the current job...")
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)  # what platforms send on shutdown

    if settings.checkpointer != "postgres":
        logger.warning(
            "CHECKPOINTER=%s: drafts are saved in a local file, so only processes "
            "on this machine can see or approve them. Use postgres for the service.",
            settings.checkpointer,
        )
    with open_checkpointer() as saver:
        graph = build_graph(checkpointer=saver)

        def triage(state: TriageState, job: ClaimedJob) -> str:
            thread, result, cancelled = start_run(
                graph,
                saver,
                state,
                source="worker",
                trigger=f"webhook delivery {job.delivery_id} (job {job.id})",
            )
            for old in cancelled:
                logger.info("cancelled previous draft %s", old)
            for error in result.errors:
                logger.warning("run %s degraded: %s", thread, error)
            logger.info("run %s waiting for approval", thread)
            return thread

        logger.info("worker started as %s; waiting for jobs", app.bot_login())
        run_forever(stop, fetch_state=github_fetcher(app), triage=triage)
    logger.info("worker stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
