"""Slice 7 module 5: the worker — error sorting, the graph run, the loop.

Queue SQL (claim, SKIP LOCKED, fencing, leases) is in test_jobs.py against a
real database; here the queue and GitHub are faked.
"""

import threading

import pytest
from test_graph import classified, make_input

from githubtriage import db, jobs, worker
from githubtriage.checkpointing import memory_checkpointer, thread_config, waiting_runs
from githubtriage.github_client import AuthError, NotFoundError, RateLimitError
from githubtriage.github_issues import NotAnIssueError
from githubtriage.graph import build_graph
from githubtriage.jobs import ClaimedJob
from githubtriage.runs import start_run
from githubtriage.worker import RETRY_DELAYS, Outcome, handle


def claimed(attempts=1):
    return ClaimedJob(
        id=1,
        delivery_id="d-1",
        repo="owner/repo",
        issue_number=7,
        installation_id=777,
        attempts=attempts,
    )


def fetch_ok(job):
    return make_input()


def raising(error):
    def fail(*args):
        raise error

    return fail


# --- handle(): sorting errors ---


def test_success_is_done_with_the_run():
    outcome = handle(claimed(), fetch_state=fetch_ok, triage=lambda state, job: "run-1")
    assert outcome == Outcome("done", thread="run-1")


@pytest.mark.parametrize(
    "error",
    [
        NotFoundError("gone or private", 404),
        NotAnIssueError("a pull request"),
        AuthError("App lost permission", 403),
    ],
)
def test_errors_retrying_cant_fix_fail_at_once(error):
    outcome = handle(claimed(), fetch_state=raising(error), triage=lambda s, job: "x")
    assert outcome.status == "failed"
    assert outcome.error == type(error).__name__


@pytest.mark.parametrize(("retry_after", "expected"), [(5, 60), (900, 900)])
def test_github_rate_limit_waits_at_least_what_github_said(retry_after, expected):
    error = RateLimitError("limited", retry_after)
    outcome = handle(claimed(), fetch_state=raising(error), triage=lambda s, job: "x")
    assert outcome.status == "retry"
    assert outcome.retry_in == expected


@pytest.mark.parametrize(
    ("attempts", "delay"), [(1, RETRY_DELAYS[0]), (2, RETRY_DELAYS[1])]
)
def test_other_errors_retry_with_growing_backoff(attempts, delay):
    outcome = handle(
        claimed(attempts),
        fetch_state=fetch_ok,
        triage=raising(RuntimeError("boom")),
    )
    assert outcome == Outcome("retry", error="RuntimeError", retry_in=delay)


def test_error_message_is_never_recorded_only_its_type():
    secret_text = "issue body says: my password is hunter2"
    outcome = handle(
        claimed(),
        fetch_state=raising(ValueError(secret_text)),
        triage=lambda s, job: "x",
    )
    assert outcome.error == "ValueError"
    assert "hunter2" not in repr(outcome)


# --- the real graph, as the worker runs it ---


def test_worker_run_pauses_for_approval_like_the_cli(use_fake_llm):
    use_fake_llm(result=classified("question"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)

    thread, result, cancelled = start_run(graph, saver, make_input(), source="worker")

    assert graph.get_state(thread_config(thread)).next == ("approval",)
    assert result.draft
    assert cancelled == []


def test_second_job_for_the_same_issue_replaces_the_waiting_draft(use_fake_llm):
    use_fake_llm(result=classified("question"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    state = make_input()

    first, _, _ = start_run(graph, saver, state, source="worker")
    second, _, cancelled = start_run(graph, saver, state, source="worker")

    assert cancelled == [first]
    assert waiting_runs(graph, saver, state.repo, state.issue_number) == [second]


# --- record(): writing the outcome ---


def test_lost_claim_result_is_ignored_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(jobs, "mark_done", lambda conn, job, thread: False)
    worker.record(None, claimed(), Outcome("done", thread="run-1"))
    assert "claim no longer ours" in caplog.text


def test_failed_outcome_never_gets_a_retry_delay(monkeypatch):
    seen = {}

    def fake(conn, job, error, *, retry_in):
        seen.update(error=error, retry_in=retry_in)
        return "failed"

    monkeypatch.setattr(jobs, "mark_retry_or_failed", fake)
    worker.record(None, claimed(), Outcome("failed", error="NotFoundError"))
    assert seen == {"error": "NotFoundError", "retry_in": None}


# --- the loop ---


def test_loop_stops_when_asked_and_survives_a_database_outage(monkeypatch):
    stop = threading.Event()
    calls = []

    def connect(**kwargs):
        calls.append(1)
        if len(calls) >= 3:
            stop.set()
        raise db.DatabaseUnavailable("down")

    monkeypatch.setattr(db, "connect", connect)
    monkeypatch.setattr(stop, "wait", lambda seconds: None)  # don't really sleep

    worker.run_forever(stop, fetch_state=fetch_ok, triage=lambda s, job: "x")

    assert len(calls) >= 3  # kept trying instead of crashing


def test_idle_loop_waits_between_polls(monkeypatch):
    stop = threading.Event()
    waits = []
    monkeypatch.setattr(worker, "run_once", lambda **kw: False)
    monkeypatch.setattr(jobs, "requeue_expired", lambda conn: 0)

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(db, "connect", lambda **kw: Conn())

    def wait(seconds):
        waits.append(seconds)
        stop.set()

    monkeypatch.setattr(stop, "wait", wait)
    worker.run_forever(stop, fetch_state=fetch_ok, triage=lambda s, job: "x")
    assert waits == [worker.POLL_SECONDS]
