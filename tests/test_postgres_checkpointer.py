"""Slice 7 module 6: checkpoints in Postgres, and the posting lock.

Real-database tests, opt-in (GITHUBTRIAGE_DB_TESTS=1, docker compose up -d).
Runs use a test-only repo name and are deleted afterwards.
"""

import os
import threading
import time
from datetime import UTC, datetime

import pytest

from githubtriage.checkpointing import (
    issue_threads,
    new_thread_id,
    postgres_checkpointer,
    thread_config,
    waiting_runs,
)
from githubtriage.config import settings
from githubtriage.graph import build_graph
from githubtriage.models import (
    Classification,
    Decision,
    Issue,
    TriageState,
)
from githubtriage.nodes.post import posting_lock
from githubtriage.runs import start_run

pytestmark = pytest.mark.skipif(
    os.environ.get("GITHUBTRIAGE_DB_TESTS") != "1",
    reason="needs a running database: docker compose up -d, GITHUBTRIAGE_DB_TESTS=1",
)

REPO = "zz-test/checkpoints"


def state(number=7):
    return TriageState(
        repo=REPO,
        issue_number=number,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
    )


@pytest.fixture
def pg(use_fake_llm):
    use_fake_llm(result=Classification(type="feature", confidence=0.9, reasoning="x"))
    with postgres_checkpointer() as saver:
        try:
            yield saver
        finally:
            for number in (7, 8):
                for thread in issue_threads(saver, REPO, number):
                    saver.delete_thread(thread)


def test_run_saved_by_one_connection_is_restored_by_another(pg):
    graph = build_graph(checkpointer=pg)
    thread, _, _ = start_run(graph, pg, state(), source="test")

    # A different process would open its own connection: do the same.
    with postgres_checkpointer() as other:
        values = build_graph(checkpointer=other).get_state(thread_config(thread)).values
        restored = TriageState.model_validate(values)
        # The allowlist works with the Postgres saver too: real classes back.
        assert isinstance(values["classification"], Classification)
        assert restored.draft
        assert waiting_runs(build_graph(checkpointer=other), other, REPO, 7) == [thread]


def test_issue_lookup_uses_metadata_and_keeps_issues_apart(pg):
    graph = build_graph(checkpointer=pg)
    seven, _, _ = start_run(graph, pg, state(7), source="test")
    eight, _, _ = start_run(graph, pg, state(8), source="test")
    assert issue_threads(pg, REPO, 7) == {seven}
    assert issue_threads(pg, REPO, 8) == {eight}


def test_newer_triage_cancels_by_marking_in_postgres(pg):
    graph = build_graph(checkpointer=pg)
    old, _, _ = start_run(graph, pg, state(), source="test")
    new, _, cancelled = start_run(graph, pg, state(), source="test")

    assert cancelled == [old]
    assert waiting_runs(graph, pg, REPO, 7) == [new]
    kept = TriageState.model_validate(graph.get_state(thread_config(old)).values)
    assert isinstance(kept.decision, Decision)
    assert kept.decision.action == "cancel"
    assert kept.decision.reason == f"superseded by {new}"
    assert issue_threads(pg, REPO, 7) == {old, new}  # marked, not deleted


# --- the posting lock ---


def _timed_holders(threads_runs, monkeypatch, hold=0.4):
    monkeypatch.setattr(settings, "checkpointer", "postgres")
    spans = {}

    def hold_lock(name, run):
        with posting_lock(run):
            start = time.monotonic()
            time.sleep(hold)
            spans[name] = (start, time.monotonic())

    workers = [
        threading.Thread(target=hold_lock, args=(name, run))
        for name, run in threads_runs
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return spans


def test_two_posters_of_the_same_run_take_turns(monkeypatch):
    run = new_thread_id(REPO, 7)
    spans = _timed_holders([("a", run), ("b", run)], monkeypatch)
    (a_start, a_end), (b_start, b_end) = spans["a"], spans["b"]
    # No overlap: one finished before the other began.
    assert a_end <= b_start or b_end <= a_start


def test_posters_of_different_runs_dont_wait_for_each_other(monkeypatch):
    spans = _timed_holders(
        [("a", new_thread_id(REPO, 7)), ("b", new_thread_id(REPO, 8))], monkeypatch
    )
    (a_start, a_end), (b_start, b_end) = spans["a"], spans["b"]
    assert a_start < b_end and b_start < a_end  # they overlapped


def test_lock_is_released_after_an_error(monkeypatch):
    monkeypatch.setattr(settings, "checkpointer", "postgres")
    run = new_thread_id(REPO, 7)
    with pytest.raises(RuntimeError), posting_lock(run):
        raise RuntimeError("post failed")
    # If it weren't released, this would wait for the 30 s lock timeout.
    started = time.monotonic()
    with posting_lock(run):
        pass
    assert time.monotonic() - started < 5
