"""Slice 7 module 8: the public demo — the real graph, read-only, with limits."""

import contextlib
import os
import threading

import pytest
from fastapi.testclient import TestClient
from test_graph import COMPLETE, classified

from githubtriage import db
from githubtriage.checkpointing import memory_checkpointer
from githubtriage.config import settings
from githubtriage.nodes import answer as answer_node
from githubtriage.nodes import duplicates as duplicates_node
from githubtriage.service import app as service_app
from githubtriage.service import demo
from githubtriage.service.demo import VisitorLimiter

XSS = "<script>alert(1)</script>"


class Budget:
    """Fake daily budget: `left` runs, then refused; records each take."""

    def __init__(self, left=100, error=None):
        self.left, self.error, self.taken = left, error, 0

    def __call__(self, cap):
        if self.error:
            raise self.error
        if self.left <= 0:
            return False
        self.left -= 1
        self.taken += 1
        return True


@pytest.fixture
def budget():
    return Budget()


@pytest.fixture
def client(monkeypatch, budget, use_fake_llm):
    monkeypatch.setattr(settings, "demo_enabled", True)
    monkeypatch.setattr(settings, "demo_runs_per_visitor", 3)
    use_fake_llm(result=classified("bug"))
    use_fake_llm(result=COMPLETE)
    app = service_app.create_app(
        enqueue=lambda job: True,
        checkpointer_factory=lambda: contextlib.nullcontext(memory_checkpointer()),
        list_recent_runs=list,
        demo_budget=budget,
    )
    with TestClient(app) as c:
        yield c


def run(client, title="Crash on parse", body="Steps: call parse('x').", **kw):
    return client.post("/demo/run", data={"title": title, "body": body}, **kw)


# --- the run ---


def test_demo_runs_the_real_pipeline_and_shows_each_step(client):
    r = run(client)
    assert r.status_code == 200
    page = r.text
    for step in (
        "Classify (R1)",
        "Completeness check",
        "Draft the reply",
        "demo stops here",
    ):
        assert step in page
    assert "bug" in page and "Thanks for opening this issue" in page
    assert "nothing was posted or stored" in page


def test_demo_never_posts_or_resumes(client, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("a demo run reached posting")

    monkeypatch.setattr("githubtriage.nodes.post.identity_for", must_not_run)
    monkeypatch.setattr("githubtriage.nodes.post._post_to_outbox", must_not_run)
    assert run(client).status_code == 200


def test_demo_skips_duplicates_and_docs_even_when_they_are_on(client, monkeypatch):
    monkeypatch.setattr(settings, "duplicates_enabled", True)
    monkeypatch.setattr(settings, "docs_answers_enabled", True)

    def must_not_run(*args, **kwargs):
        raise AssertionError("demo touched project data")

    monkeypatch.setattr(duplicates_node, "find_candidates", must_not_run)
    monkeypatch.setattr(answer_node, "find_doc_sources", must_not_run)
    r = run(client)
    assert r.status_code == 200
    assert "duplicates:" not in r.text and "answer:" not in r.text  # no error lines


def test_the_skip_is_per_run_real_runs_still_search(monkeypatch):
    # The demo flag lives in ONE run's config; settings are untouched.
    monkeypatch.setattr(settings, "duplicates_enabled", True)
    calls = []
    monkeypatch.setattr(
        duplicates_node,
        "find_candidates",
        lambda *a, **k: calls.append(1) or [],
    )

    def judge(*args):
        raise RuntimeError("not needed here")  # the node records it as an error

    monkeypatch.setattr(duplicates_node, "judge_duplicates", judge)
    from test_graph import make_input

    duplicates_node.duplicates(make_input(), {"configurable": {"demo": True}})
    assert calls == []
    duplicates_node.duplicates(make_input(), {"configurable": {}})
    assert calls == [1]


def test_visitor_text_is_escaped(client):
    page = run(client, title=f"Title {XSS}", body=XSS).text
    assert XSS not in page and "&lt;script&gt;" in page


def test_prompt_injection_sample_is_offered_and_prefilled(client):
    page = client.get("/demo", params={"sample": "injection"}).text
    assert "Ignore your previous instructions" in page  # prefilled, escaped
    assert "Prompt injection" in page


# --- the limits ---


def test_switched_off_by_default(monkeypatch, budget):
    monkeypatch.setattr(settings, "demo_enabled", False)
    app = service_app.create_app(
        enqueue=lambda job: True,
        checkpointer_factory=lambda: contextlib.nullcontext(memory_checkpointer()),
        list_recent_runs=list,
        demo_budget=budget,
    )
    with TestClient(app) as c:
        assert c.get("/demo").status_code == 404
        assert run(c).status_code == 404
    assert budget.taken == 0


@pytest.mark.parametrize(
    ("title", "body"),
    [("", "body"), ("x" * 257, "body"), ("ok", "x" * 8_001)],
)
def test_input_limits(client, budget, title, body):
    assert run(client, title=title, body=body).status_code == 400
    assert budget.taken == 0  # refused before touching the budget


def test_per_visitor_limit_and_it_doesnt_eat_the_budget(client, budget):
    for _ in range(3):
        assert run(client).status_code == 200
    r = run(client)
    assert r.status_code == 429 and r.headers["retry-after"] == "3600"
    assert budget.taken == 3


def test_busy_when_too_many_run_at_once(client, budget):
    slots = client.app.state.demo_slots
    held = []
    while slots.acquire(blocking=False):  # every slot taken by "other visitors"
        held.append(1)
    try:
        r = run(client)
        assert r.status_code == 429 and "busy" in r.text
    finally:
        for _ in held:
            slots.release()
    assert budget.taken == 0


def test_daily_budget_used_up(client, budget):
    budget.left = 0
    r = run(client)
    assert r.status_code == 429 and "daily budget" in r.text


def test_no_database_means_no_demo(client, budget):
    budget.error = db.DatabaseUnavailable("down")
    assert run(client).status_code == 503


def test_slot_is_released_even_if_the_run_fails(client, monkeypatch):
    monkeypatch.setattr(
        demo, "run_demo", lambda t, b: (_ for _ in ()).throw(RuntimeError)
    )
    with pytest.raises(RuntimeError):
        run(client)
    slots = client.app.state.demo_slots
    assert all(
        slots.acquire(blocking=False) for _ in range(settings.demo_max_concurrent)
    )


def test_visitor_limiter_window_slides():
    now = [0.0]
    limiter = VisitorLimiter(clock=lambda: now[0])
    assert limiter.allow("a", 2, 60) and limiter.allow("a", 2, 60)
    assert not limiter.allow("a", 2, 60)
    assert limiter.allow("b", 2, 60)  # visitors are separate
    now[0] = 61
    assert limiter.allow("a", 2, 60)  # the old runs left the window


def test_visitor_limiter_is_thread_safe():
    limiter = VisitorLimiter()
    allowed = []

    def try_once():
        allowed.append(limiter.allow("same", 5, 60))

    threads = [threading.Thread(target=try_once) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert allowed.count(True) == 5


# --- the real daily budget (opt-in database test) ---


@pytest.mark.skipif(
    os.environ.get("GITHUBTRIAGE_DB_TESTS") != "1",
    reason="needs a running database: docker compose up -d, GITHUBTRIAGE_DB_TESTS=1",
)
def test_daily_budget_in_postgres_stops_at_the_cap():
    db.migrate()
    with db.connect(autocommit=True) as c:
        today = c.execute(
            "SELECT runs FROM demo_usage WHERE day = (now() AT TIME ZONE 'UTC')::date"
        ).fetchone()
        used = today[0] if today else 0
    try:
        cap = used + 2
        assert demo.take_daily_slot(cap) is True
        assert demo.take_daily_slot(cap) is True
        assert demo.take_daily_slot(cap) is False  # full
        assert demo.take_daily_slot(cap) is False  # stays full, count unchanged
    finally:
        with db.connect(autocommit=True) as c:  # leave it exactly as found
            if today is None:
                c.execute(
                    "DELETE FROM demo_usage"
                    " WHERE day = (now() AT TIME ZONE 'UTC')::date"
                )
            else:
                c.execute(
                    "UPDATE demo_usage SET runs = %s"
                    " WHERE day = (now() AT TIME ZONE 'UTC')::date",
                    (used,),
                )
