"""Slice 6 module 5: R5 in the graph and the maintainer view — never in the reply.

The docs search (database + embeddings) is faked by replacing find_doc_sources;
the answer's LLM call goes through the shared fake LLM (tests/conftest.py).
"""

import pytest
from test_graph import CONFIG, classified, make_input, run_graph

from githubtriage import cli
from githubtriage import graph as graph_module
from githubtriage.checkpointing import sqlite_checkpointer
from githubtriage.config import settings
from githubtriage.db import DatabaseUnavailable
from githubtriage.graph import build_graph
from githubtriage.models import (
    AnswerPoint,
    DocsAnswer,
    DocsAnswerCheck,
    DocSource,
)
from githubtriage.nodes import answer as answer_node
from githubtriage.nodes.approval import (
    ANSWER_NOTE,
    POINTS_HIDDEN_NOTE,
    build_approval_request,
    build_docs_answer_review,
)
from githubtriage.nodes.draft import TYPE_MESSAGES

ESC = "\x1b"
TEXT = "Use `mode='before'` to run the validator before parsing the input."


def source(number=1, text=TEXT, headings=("Validators", "Field validators")):
    return DocSource(
        number=number,
        source_id=f"docs:concepts/validators#v{number}",
        headings=list(headings),
        url=f"https://docs.pydantic.dev/latest/concepts/validators/#v{number}",
        text=text,
        distance=0.2,
    )


SOURCES = [source(1), source(2, text="Something about serialization modes.")]
ANSWER = DocsAnswer(
    covered=True,
    points=[
        AnswerPoint(
            text="UNIQUE-POINT-TEXT: pass `mode='before'`.",
            source=1,
            quote="to run the validator before parsing",
        )
    ],
)


@pytest.fixture
def r5_on(monkeypatch):
    """R5 enabled with a fake docs search; returns the calls it received."""
    monkeypatch.setattr(settings, "docs_answers_enabled", True)
    calls = []

    def fake_find(repo, title, body):
        calls.append(repo)
        return SOURCES

    monkeypatch.setattr(answer_node, "find_doc_sources", fake_find)
    return calls


@pytest.fixture
def draft_calls(monkeypatch):
    calls = []
    real = graph_module.draft

    def counting(state):
        calls.append(1)
        return real(state)

    monkeypatch.setattr(graph_module, "draft", counting)
    return calls


# --- graph ---


def test_question_gets_a_docs_answer_and_draft_runs_once(
    use_fake_llm, r5_on, draft_calls
):
    use_fake_llm(result=classified("question"))
    use_fake_llm(result=ANSWER, schema=DocsAnswer)

    result = run_graph(make_input(title="How do before validators work?"))

    assert result.docs_answer.status == "answered"
    assert result.docs_answer.answer == ANSWER
    assert r5_on == ["owner/repo"]  # searched the triaged repo's own docs
    assert len(draft_calls) == 1
    assert result.errors == []


@pytest.mark.parametrize("issue_type", ["bug", "feature", "docs", "unclear"])
def test_only_questions_get_a_docs_answer(use_fake_llm, r5_on, issue_type):
    # No DocsAnswer fake registered: a call would raise and show in errors.
    use_fake_llm(result=classified(issue_type))
    if issue_type == "bug":
        from test_graph import COMPLETE

        use_fake_llm(result=COMPLETE)

    result = run_graph(make_input())

    assert result.docs_answer is None
    assert r5_on == []
    assert result.errors == []


def test_disabled_r5_does_no_search(use_fake_llm, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("docs search ran while R5 is disabled")

    monkeypatch.setattr(answer_node, "find_doc_sources", must_not_run)
    use_fake_llm(result=classified("question"))

    result = run_graph(make_input())

    assert result.docs_answer is None
    assert result.errors == []
    assert TYPE_MESSAGES["question"] in result.draft


def test_database_down_never_blocks_triage(use_fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "docs_answers_enabled", True)

    def down(*args, **kwargs):
        raise DatabaseUnavailable("no database")

    monkeypatch.setattr(answer_node, "find_doc_sources", down)
    use_fake_llm(result=classified("question"))

    result = run_graph(make_input())

    assert result.docs_answer is None
    assert result.draft
    assert result.errors == ["answer: DatabaseUnavailable"]


def test_answer_llm_failure_never_blocks_triage(use_fake_llm, r5_on):
    use_fake_llm(result=classified("question"))
    use_fake_llm(error=RuntimeError("boom"), schema=DocsAnswer)

    result = run_graph(make_input())

    assert result.docs_answer is None
    assert result.draft
    assert result.errors == ["answer: RuntimeError"]


def test_repo_without_docs_is_not_checked_and_costs_no_call(use_fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "docs_answers_enabled", True)
    monkeypatch.setattr(answer_node, "find_doc_sources", lambda *a: [])
    use_fake_llm(result=classified("question"))

    result = run_graph(make_input())

    assert result.docs_answer.status == "no_sources"
    assert result.docs_answer.attempts == 0
    assert result.errors == []


def test_answer_never_reaches_the_public_draft(use_fake_llm, r5_on):
    use_fake_llm(result=classified("question"))
    use_fake_llm(result=ANSWER, schema=DocsAnswer)

    result = run_graph(make_input())

    for leaked in ("UNIQUE-POINT-TEXT", "docs.pydantic.dev", "mode='before'"):
        assert leaked not in result.draft
    assert TYPE_MESSAGES["question"] in result.draft


def test_paused_run_restores_docs_answer_as_a_model(
    use_fake_llm, r5_on, isolated_data_dir
):
    use_fake_llm(result=classified("question"))
    use_fake_llm(result=ANSWER, schema=DocsAnswer)
    path = isolated_data_dir / "cp.sqlite"
    with sqlite_checkpointer(path) as saver:
        build_graph(checkpointer=saver).invoke(make_input(), config=CONFIG)
    with sqlite_checkpointer(path) as saver:
        values = build_graph(checkpointer=saver).get_state(CONFIG).values

    restored = values["docs_answer"]
    assert isinstance(restored, DocsAnswerCheck)
    assert isinstance(restored.answer.points[0], AnswerPoint)
    assert isinstance(restored.sources[0], DocSource)


# --- the view model ---


def check(status="answered", answer=ANSWER, sources=SOURCES, attempts=1):
    return DocsAnswerCheck(
        status=status,
        answer=answer if status in ("answered", "not_covered") else None,
        sources=sources,
        attempts=attempts,
        prompt_version="answer-v1",
    )


def test_no_check_means_no_section():
    assert build_docs_answer_review(None) is None


def test_points_are_hidden_by_default_after_module_6_failed():
    # answer-v1 failed its pre-registered bar (dev support 40%): sections only.
    review = build_docs_answer_review(check())
    assert review.status == "answered"
    assert review.points == []
    assert len(review.sources) == 2


def test_cli_says_why_points_are_hidden(capsys):
    cli._print_docs_answer(build_docs_answer_review(check()))
    out = capsys.readouterr().out
    assert POINTS_HIDDEN_NOTE in out
    assert "UNIQUE-POINT-TEXT" not in out
    assert "[1] Validators > Field validators" in out


def test_review_has_points_and_links_from_stored_sources():
    review = build_docs_answer_review(check(), show_points=True)
    assert review.status == "answered"
    assert review.points[0].source == 1
    assert [s.url for s in review.sources] == [s.url for s in SOURCES]
    assert review.sources[0].section == "Validators > Field validators"


def test_failed_checks_shows_sources_only():
    review = build_docs_answer_review(check(status="failed_checks", attempts=2))
    assert review.points == []
    assert len(review.sources) == 2


def test_model_text_and_headings_are_cleaned_for_display():
    hostile = DocsAnswer(
        covered=True,
        points=[
            AnswerPoint(
                text=f"ok{ESC}[2J",
                source=1,
                quote=f"to run the validator{ESC}[1A before parsing",
            )
        ],
    )
    review = build_docs_answer_review(
        check(answer=hostile, sources=[source(headings=(f"Val{ESC}]0;x\x07",))]),
        show_points=True,
    )
    assert ESC not in review.points[0].text and ESC not in review.points[0].quote
    assert ESC not in review.sources[0].section


def test_approval_request_carries_the_review(use_fake_llm, r5_on):
    use_fake_llm(result=classified("question"))
    use_fake_llm(result=ANSWER, schema=DocsAnswer)
    req = build_approval_request(run_graph(make_input()))
    assert req.docs_answer.status == "answered"


# --- CLI output ---


def test_cli_prints_points_sources_and_note_when_points_are_shown(capsys):
    cli._print_docs_answer(build_docs_answer_review(check(), show_points=True))
    out = capsys.readouterr().out
    assert "1. UNIQUE-POINT-TEXT" in out and "[1]" in out
    assert 'quote: "to run the validator before parsing"' in out
    assert "https://docs.pydantic.dev/latest/concepts/validators/#v1" in out
    assert ANSWER_NOTE in out


def test_cli_not_covered_shows_closest_sections(capsys):
    cli._print_docs_answer(
        build_docs_answer_review(
            check(status="not_covered", answer=DocsAnswer(covered=False, points=[]))
        )
    )
    out = capsys.readouterr().out
    assert "don't seem to cover this" in out
    assert "[1] Validators > Field validators" in out
    assert ANSWER_NOTE not in out  # no model claims to warn about


def test_cli_failed_checks_says_withheld(capsys):
    cli._print_docs_answer(build_docs_answer_review(check(status="failed_checks")))
    assert "withheld" in capsys.readouterr().out


def test_cli_no_sources_says_not_checked(capsys):
    cli._print_docs_answer(
        build_docs_answer_review(check(status="no_sources", sources=[], attempts=0))
    )
    out = capsys.readouterr().out
    assert "not checked" in out and "cover" not in out


def test_cli_prints_nothing_when_r5_did_not_run(capsys):
    cli._print_docs_answer(None)
    assert capsys.readouterr().out == ""
