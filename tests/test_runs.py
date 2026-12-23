"""Run identity helpers: thread ids, parsing, waiting runs, cancellation."""

import logging
from datetime import UTC, datetime

import pytest

from githubtriage.checkpointing import (
    CANCELLED_BY,
    cancel_waiting_runs,
    issue_threads,
    memory_checkpointer,
    new_thread_id,
    parse_issue_key,
    parse_thread_id,
    sqlite_checkpointer,
    thread_config,
    waiting_runs,
)
from githubtriage.graph import build_graph
from githubtriage.models import Classification, Issue, TriageState


def test_new_thread_id_format_and_round_trip():
    thread = new_thread_id(
        "owner/repo", 7, now=datetime(2026, 11, 4, 10, 15, tzinfo=UTC)
    )

    assert thread == "owner/repo#7@20261104T101500.000000Z"
    assert parse_thread_id(thread) == ("owner/repo", 7)


def test_consecutive_runs_get_different_ids():
    assert new_thread_id("owner/repo", 7) != new_thread_id("owner/repo", 7)


@pytest.mark.parametrize("bad", ["owner/repo#7", "x#7@1Z/../..", "owner/repo#x@1Z"])
def test_parse_thread_id_rejects_non_run_ids(bad):
    with pytest.raises(ValueError, match="invalid run id"):
        parse_thread_id(bad)


def test_parse_issue_key():
    assert parse_issue_key("owner/repo#7") == ("owner/repo", 7)
    with pytest.raises(ValueError, match="invalid issue reference"):
        parse_issue_key("owner/repo")


def test_waiting_runs_and_cancellation(use_fake_llm, caplog):
    use_fake_llm(result=Classification(type="feature", confidence=0.9, reasoning="x"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    state = TriageState(
        repo="owner/repo",
        issue_number=7,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
    )
    run_a = new_thread_id("owner/repo", 7)
    run_other_issue = new_thread_id("owner/repo", 8)
    graph.invoke(state, config=thread_config(run_a))
    graph.invoke(
        state.model_copy(update={"issue_number": 8}),
        config=thread_config(run_other_issue),
    )

    with caplog.at_level(logging.WARNING):
        assert waiting_runs(graph, saver, "owner/repo", 7) == [run_a]
    # Listing runs loads every stored checkpoint, including the invoke() input
    # (a whole TriageState). Regression: it was missing from the allowlist.
    assert not [r for r in caplog.records if "deserializ" in r.getMessage().lower()]

    newer = new_thread_id("owner/repo", 7)
    assert cancel_waiting_runs(graph, saver, "owner/repo", 7, superseded_by=newer) == [
        run_a
    ]
    assert waiting_runs(graph, saver, "owner/repo", 7) == []
    # Other issues' runs are untouched.
    assert waiting_runs(graph, saver, "owner/repo", 8) == [run_other_issue]


def test_cancelled_draft_is_marked_and_kept_not_deleted(use_fake_llm):
    # Slice 7 module 6: the record of what was drafted survives the cancel.
    use_fake_llm(result=Classification(type="feature", confidence=0.9, reasoning="x"))
    saver = memory_checkpointer()
    graph = build_graph(checkpointer=saver)
    state = TriageState(
        repo="owner/repo",
        issue_number=7,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
    )
    old, newer = new_thread_id("owner/repo", 7), new_thread_id("owner/repo", 7)
    graph.invoke(state, config=thread_config(old))

    cancel_waiting_runs(graph, saver, "owner/repo", 7, superseded_by=newer)

    snapshot = graph.get_state(thread_config(old))
    assert snapshot.next == ()  # ended: can't be approved any more
    kept = TriageState.model_validate(snapshot.values)
    assert kept.draft  # the draft is still readable
    assert kept.decision.action == "cancel"
    assert kept.decision.approver == CANCELLED_BY  # the system, not a person
    assert kept.decision.reason == f"superseded by {newer}"
    assert kept.posted_comment_id is None  # cancel never posts


def test_runs_are_found_by_metadata_on_sqlite_too(use_fake_llm, isolated_data_dir):
    # The lookup relies on each saver filtering by checkpoint metadata.
    use_fake_llm(result=Classification(type="feature", confidence=0.9, reasoning="x"))
    state = TriageState(
        repo="owner/repo",
        issue_number=7,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
    )
    run = new_thread_id("owner/repo", 7)
    with sqlite_checkpointer(isolated_data_dir / "cp.sqlite") as saver:
        graph = build_graph(checkpointer=saver)
        graph.invoke(state, config=thread_config(run))
        assert issue_threads(saver, "owner/repo", 7) == {run}
        assert issue_threads(saver, "owner/repo", 8) == set()


def test_thread_config_carries_the_lookup_metadata():
    run = new_thread_id("owner/repo", 7)
    assert thread_config(run)["metadata"] == {"repo": "owner/repo", "issue_number": 7}


def test_run_config_merges_tracing_and_lookup_metadata():
    from githubtriage.runs import run_config_for

    config = run_config_for("owner/repo", 7, new_thread_id("owner/repo", 7), "cli")
    # Neither half replaced the other.
    assert {"repo", "issue_number", "model", "prompt_versions"} <= set(
        config["metadata"]
    )


# --- slice 7 module 11: provenance saved with every run ---


def test_every_run_records_what_produced_it(use_fake_llm, isolated_data_dir):
    from githubtriage.config import settings
    from githubtriage.models import Provenance
    from githubtriage.runs import start_run

    use_fake_llm(result=Classification(type="feature", confidence=0.9, reasoning="x"))
    state = TriageState(
        repo="owner/repo",
        issue_number=7,
        issue=Issue(title="t", body="b", author="a", updated_at=datetime.now(UTC)),
    )
    with sqlite_checkpointer(isolated_data_dir / "cp.sqlite") as saver:
        graph = build_graph(checkpointer=saver)
        thread, _, _ = start_run(graph, saver, state, source="worker")
    # A new connection, like a later process reading the run.
    with sqlite_checkpointer(isolated_data_dir / "cp.sqlite") as saver:
        values = build_graph(checkpointer=saver).get_state(thread_config(thread)).values
    restored = values["provenance"]
    assert isinstance(restored, Provenance)  # a real class back (allowlist)
    assert restored.model == settings.groq_model
    assert restored.source == "worker"
    assert restored.prompts == {
        "classify": "classify-v1",
        "completeness": "completeness-v1",
        "duplicates": "duplicates-v1",
        "answer": "answer-v1",
        "repro": "repro-v2",  # slice 8
    }


def test_provenance_follows_the_prompt_setting(monkeypatch):
    from githubtriage.config import settings
    from githubtriage.runs import provenance

    monkeypatch.setattr(settings, "classify_prompt_version", "classify-v2")
    assert provenance("cli").prompts["classify"] == "classify-v2"
