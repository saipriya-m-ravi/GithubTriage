"""Slice 7 module 11: the kill switch — what stops, what keeps going."""

import contextlib
import os
import threading
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from langgraph.types import Command
from test_graph import classified, make_input

from githubtriage import db, kill_switch, worker
from githubtriage.checkpointing import memory_checkpointer, thread_config
from githubtriage.cli import main
from githubtriage.config import settings
from githubtriage.graph import build_graph
from githubtriage.kill_switch import PausedError, PauseState, ensure_not_paused
from githubtriage.kill_switch import pause_state as real_pause_state
from githubtriage.models import Decision, TriageState
from githubtriage.nodes.post import outbox_path
from githubtriage.runs import start_run
from githubtriage.service import app as service_app


@pytest.fixture
def paused(monkeypatch):
    """Switch on (conftest has it off for every other test)."""
    monkeypatch.setattr(
        kill_switch,
        "pause_state",
        lambda: PauseState(True, "testing", "tester", datetime.now(UTC)),
    )


# --- the rule ---


def test_paused_refuses_public_actions(paused):
    with pytest.raises(PausedError, match="testing"):
        ensure_not_paused()


def test_cant_tell_means_paused(monkeypatch):
    # Database configured but down: never post blind (fail closed).
    def down():
        raise db.DatabaseUnavailable("down")

    monkeypatch.setattr(kill_switch, "pause_state", down)
    with pytest.raises(PausedError, match="can't check"):
        ensure_not_paused()


def test_no_database_configured_means_nothing_to_pause(monkeypatch):
    monkeypatch.setattr(kill_switch, "pause_state", real_pause_state)
    monkeypatch.setattr(settings, "database_url", None)
    assert kill_switch.pause_state() == PauseState(False)


# --- posting ---


def approved_run(use_fake_llm):
    use_fake_llm(result=classified("question"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    thread, _, _ = start_run(graph, saver, make_input(), source="test")
    decision = Decision(action="approve", approver="m", decided_at=datetime.now(UTC))
    return graph, thread, Command(resume=decision.model_dump(mode="json"))


def test_paused_post_keeps_the_decision_and_retry_posts_after_resume(
    use_fake_llm, monkeypatch
):
    graph, thread, approve = approved_run(use_fake_llm)
    monkeypatch.setattr(
        kill_switch, "pause_state", lambda: PauseState(True, "incident", "me")
    )
    with pytest.raises(PausedError):
        graph.invoke(approve, config=thread_config(thread))
    snapshot = graph.get_state(thread_config(thread))
    assert snapshot.next == ("post",)  # stuck at post, decision saved
    assert TriageState.model_validate(snapshot.values).decision.action == "approve"
    assert not outbox_path(thread).exists()

    monkeypatch.setattr(kill_switch, "pause_state", lambda: PauseState(False))
    graph.invoke(None, config=thread_config(thread))  # what `retry` does
    assert outbox_path(thread).exists()


# --- the worker ---


def test_paused_worker_takes_no_jobs_and_logs_once(monkeypatch, caplog):
    stop = threading.Event()
    claims, waits = [], []
    monkeypatch.setattr(
        kill_switch, "pause_state", lambda: PauseState(True, "incident", "me")
    )
    monkeypatch.setattr(worker, "run_once", lambda **kw: claims.append(1))
    monkeypatch.setattr(db, "connect", lambda **kw: contextlib.nullcontext())
    monkeypatch.setattr(worker.jobs, "requeue_expired", lambda conn: 0)

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stop.set()

    monkeypatch.setattr(stop, "wait", wait)
    worker.run_forever(stop, fetch_state=None, triage=None)

    assert claims == []
    assert waits == [worker.PAUSED_POLL_SECONDS] * 3
    assert caplog.text.count("kill switch ON") == 1  # changes, not every poll


# --- the service ---


def make_client(**kw):
    return TestClient(
        service_app.create_app(
            checkpointer_factory=lambda: contextlib.nullcontext(memory_checkpointer()),
            list_recent_runs=list,
            **kw,
        )
    )


def test_webhooks_are_still_queued_while_paused(paused, monkeypatch):
    # Refusing them would lose events: GitHub doesn't retry.
    import hashlib
    import hmac
    import json

    from pydantic import SecretStr

    monkeypatch.setattr(settings, "github_webhook_secret", SecretStr("s"))
    queued = []
    body = json.dumps(
        {
            "action": "opened",
            "issue": {"number": 1},
            "repository": {"full_name": "o/r"},
            "sender": {"login": "u", "type": "User"},
        }
    ).encode()
    signature = "sha256=" + hmac.new(b"s", body, hashlib.sha256).hexdigest()
    with make_client(enqueue=lambda job: queued.append(job) or True) as c:
        r = c.post(
            "/webhook",
            content=body,
            headers={
                "x-github-event": "issues",
                "x-github-delivery": "d1",
                "x-hub-signature-256": signature,
            },
        )
    assert r.status_code == 202 and len(queued) == 1


def test_demo_is_off_while_paused(paused, monkeypatch):
    monkeypatch.setattr(settings, "demo_enabled", True)
    with make_client(demo_budget=lambda cap: True) as c:
        r = c.post("/demo/run", data={"title": "t", "body": "b"})
    assert r.status_code == 503 and "paused" in r.text


# --- the CLI against the real database (opt-in) ---


@pytest.mark.skipif(
    os.environ.get("GITHUBTRIAGE_DB_TESTS") != "1",
    reason="needs a running database: docker compose up -d, GITHUBTRIAGE_DB_TESTS=1",
)
def test_cli_pause_status_resume_round_trip(monkeypatch, capsys):
    monkeypatch.setattr(kill_switch, "pause_state", real_pause_state)
    before = real_pause_state()
    try:
        assert main(["pause", "--reason", "test incident"]) == 0
        assert kill_switch.is_paused()
        main(["status"])
        out = capsys.readouterr().out
        assert "kill switch: ON" in out and "test incident" in out
        assert main(["resume"]) == 0
        assert not kill_switch.is_paused()
    finally:
        # Never leave the real service paused because of a test — and leave no
        # audit entry claiming "test" set it when no switch existed before.
        if before.updated_by is None:
            with db.connect(autocommit=True) as conn:
                conn.execute("DELETE FROM service_flags WHERE name = 'paused'")
        else:
            kill_switch.set_paused(
                before.paused, by=before.updated_by, reason=before.reason
            )
