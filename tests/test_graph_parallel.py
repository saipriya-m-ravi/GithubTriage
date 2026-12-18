"""Slice 5 module 6: R1 ∥ R2 — fan-out, fan-in, failure isolation, checkpoints.

Stage 1 (database + embeddings) is faked by replacing find_candidates; Stage 2's
LLM call goes through the shared fake LLM (tests/conftest.py).
"""

from datetime import UTC, datetime, timedelta

import pytest
from test_graph import COMPLETE, CONFIG, classified, make_input, run_graph

from githubtriage import graph as graph_module
from githubtriage.checkpointing import memory_checkpointer, sqlite_checkpointer
from githubtriage.config import settings
from githubtriage.db import DatabaseUnavailable
from githubtriage.github_issues import state_from_github
from githubtriage.graph import build_graph
from githubtriage.models import DuplicateCheck, DuplicateVerdict, TriageState
from githubtriage.nodes import duplicates as dup_node
from githubtriage.nodes.duplicates import CandidateText

CANDIDATES = [
    CandidateText(
        number=3,
        title="Login page blank",
        body="Same crash.",
        state="open",
        state_reason=None,
        html_url="https://github.com/owner/repo/issues/3",
    ),
    CandidateText(
        number=5,
        title="Sign-in slow",
        body="Takes 10 s.",
        state="closed",
        state_reason="completed",
        html_url="https://github.com/owner/repo/issues/5",
    ),
]
VERDICT = DuplicateVerdict(duplicate_of=3, related=[5], reasoning="Same blank page.")


@pytest.fixture
def r2_on(monkeypatch):
    """R2 enabled with a fake Stage 1; returns the list of calls it received."""
    monkeypatch.setattr(settings, "duplicates_enabled", True)
    calls = []

    def fake_find(repo, title, body, *, before, exclude_number):
        calls.append({"repo": repo, "before": before, "exclude": exclude_number})
        return CANDIDATES

    monkeypatch.setattr(dup_node, "find_candidates", fake_find)
    return calls


@pytest.fixture
def draft_calls(monkeypatch):
    """Counts how often draft runs (patched before build_graph picks it up)."""
    calls = []
    real = graph_module.draft

    def counting(state):
        calls.append(1)
        return real(state)

    monkeypatch.setattr(graph_module, "draft", counting)
    return calls


def test_classify_and_duplicates_both_start_from_start():
    edges = {(e.source, e.target) for e in build_graph().get_graph().edges}
    assert ("__start__", "classify") in edges
    assert ("__start__", "duplicates") in edges
    assert ("duplicates", "join") in edges and ("classify", "join") in edges


def test_r2_result_lands_in_state_and_draft_runs_once(use_fake_llm, r2_on, draft_calls):
    use_fake_llm(result=classified("feature"))
    use_fake_llm(result=VERDICT)

    result = run_graph(make_input())

    assert result.classification.type == "feature"
    assert result.duplicates.verdict == VERDICT
    assert [c.number for c in result.duplicates.candidates] == [3, 5]
    assert result.duplicates.candidates[0].html_url.endswith("/issues/3")
    assert len(draft_calls) == 1  # the join waited for both branches
    assert result.errors == []


def test_bug_with_r2_runs_completeness_and_draft_once(use_fake_llm, r2_on, draft_calls):
    use_fake_llm(result=classified("bug"))
    use_fake_llm(result=COMPLETE)
    use_fake_llm(result=VERDICT)

    result = run_graph(make_input())

    assert result.completeness == COMPLETE
    assert result.duplicates is not None
    assert len(draft_calls) == 1
    assert result.errors == []


def test_stage1_gets_the_time_travel_rule(use_fake_llm, r2_on):
    use_fake_llm(result=classified("feature"))
    use_fake_llm(result=VERDICT)
    created = datetime(2025, 3, 1, tzinfo=UTC)
    state = make_input()
    state.issue.created_at = created

    run_graph(state)

    assert r2_on == [{"repo": "owner/repo", "before": created, "exclude": 7}]


def test_local_file_without_created_at_searches_up_to_now(use_fake_llm, r2_on):
    use_fake_llm(result=classified("feature"))
    use_fake_llm(result=VERDICT)

    run_graph(make_input())

    assert datetime.now(UTC) - r2_on[0]["before"] < timedelta(minutes=1)


def test_database_down_never_blocks_triage(use_fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "duplicates_enabled", True)

    def down(*args, **kwargs):
        raise DatabaseUnavailable("no database")

    monkeypatch.setattr(dup_node, "find_candidates", down)
    use_fake_llm(result=classified("feature"))

    result = run_graph(make_input())

    assert result.duplicates is None
    assert result.classification.type == "feature"
    assert result.draft
    assert result.errors == ["duplicates: DatabaseUnavailable"]


def test_verdict_llm_failure_never_blocks_triage(use_fake_llm, r2_on):
    use_fake_llm(result=classified("feature"))
    use_fake_llm(error=RuntimeError("boom"), schema=DuplicateVerdict)

    result = run_graph(make_input())

    assert result.duplicates is None
    assert result.draft
    assert result.errors == ["duplicates: RuntimeError"]


def test_both_branches_failing_keeps_both_errors(use_fake_llm, r2_on):
    # `errors` has a reducer (operator.add), so parallel writes are combined.
    use_fake_llm(error=RuntimeError("boom"))  # classify
    use_fake_llm(error=RuntimeError("boom"), schema=DuplicateVerdict)

    result = run_graph(make_input())

    assert sorted(result.errors) == [
        "classify: RuntimeError",
        "duplicates: RuntimeError",
    ]


def test_disabled_r2_does_no_search(use_fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "duplicates_enabled", False)

    def must_not_run(*args, **kwargs):
        raise AssertionError("Stage 1 ran while R2 is disabled")

    monkeypatch.setattr(dup_node, "find_candidates", must_not_run)
    use_fake_llm(result=classified("feature"))

    result = run_graph(make_input())

    assert result.duplicates is None
    assert result.errors == []


def test_no_candidates_means_no_llm_call(use_fake_llm, monkeypatch):
    # No DuplicateVerdict fake registered: a call would raise and show in errors.
    monkeypatch.setattr(settings, "duplicates_enabled", True)
    monkeypatch.setattr(dup_node, "find_candidates", lambda *a, **k: [])
    use_fake_llm(result=classified("feature"))

    result = run_graph(make_input())

    assert result.duplicates.verdict.duplicate_of is None
    assert result.duplicates.candidates == []
    assert result.errors == []


def test_paused_run_restores_duplicate_check_as_a_model(
    use_fake_llm, r2_on, isolated_data_dir
):
    # Not in CHECKPOINT_CLASSES → it would come back as a plain dict.
    use_fake_llm(result=classified("feature"))
    use_fake_llm(result=VERDICT)
    path = isolated_data_dir / "cp.sqlite"
    with sqlite_checkpointer(path) as saver:
        build_graph(checkpointer=saver).invoke(make_input(), config=CONFIG)
    with sqlite_checkpointer(path) as saver:
        values = build_graph(checkpointer=saver).get_state(CONFIG).values

    restored = values["duplicates"]
    assert isinstance(restored, DuplicateCheck)
    assert restored.verdict == VERDICT


def test_memory_checkpointer_also_works(use_fake_llm, r2_on):
    use_fake_llm(result=classified("feature"))
    use_fake_llm(result=VERDICT)
    graph = build_graph(checkpointer=memory_checkpointer())
    state = TriageState.model_validate(graph.invoke(make_input(), config=CONFIG))
    assert state.duplicates.verdict.duplicate_of == 3


def test_github_issue_keeps_created_at():
    raw = {
        "number": 9,
        "repository_url": "https://api.github.com/repos/owner/repo",
        "title": "t",
        "body": None,
        "user": {"login": "alice"},
        "created_at": "2025-01-02T03:04:05Z",
        "updated_at": "2025-01-03T03:04:05Z",
        "html_url": "https://github.com/owner/repo/issues/9",
    }
    assert state_from_github(raw).issue.created_at == datetime(
        2025, 1, 2, 3, 4, 5, tzinfo=UTC
    )
