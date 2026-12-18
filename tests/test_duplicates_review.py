"""Slice 5 module 7: R2's suggestion in the maintainer view — never in the reply.

Also the display cleaner: untrusted text (titles, model output) must not carry
terminal control or bidi-override characters onto the maintainer's screen.
"""

import pytest
from test_graph import classified, make_input, run_graph

from githubtriage import cli
from githubtriage.config import settings
from githubtriage.display import clean_line
from githubtriage.models import CandidateRef, DuplicateCheck, DuplicateVerdict
from githubtriage.nodes import duplicates as dup_node
from githubtriage.nodes.approval import (
    REASON_CHARS,
    UNVERIFIED_NOTE,
    build_approval_request,
    build_duplicates_review,
)
from githubtriage.nodes.duplicates import CandidateText

ESC = "\x1b"


def ref(number, title="t", state="closed", reason="completed"):
    return CandidateRef(
        number=number,
        title=title,
        state=state,
        state_reason=reason,
        html_url=f"https://github.com/owner/repo/issues/{number}",
    )


def check(duplicate_of=None, related=(), reasoning="why", candidates=None):
    return DuplicateCheck(
        verdict=DuplicateVerdict(
            duplicate_of=duplicate_of, related=list(related), reasoning=reasoning
        ),
        candidates=candidates if candidates is not None else [ref(3), ref(5), ref(8)],
    )


# --- display cleaner ---


@pytest.mark.parametrize(
    "raw, shown",
    [
        (f"{ESC}[2K{ESC}[1A#999 approved", "[2K[1A#999 approved"),  # ESC removed
        ("fine\rFAKE LINE", "fine FAKE LINE"),  # carriage return can't overwrite
        ("a\u202eevil\u202c b", "aevil b"),  # bidi override removed
        ("bell\x07 and null\x00", "bell and null"),
        ("multi\n\nline\ttext  ", "multi line text"),
        ("ünïcode ✓ 中文", "ünïcode ✓ 中文"),  # ordinary text untouched
    ],
)
def test_clean_line(raw, shown):
    assert clean_line(raw) == shown


def test_clean_line_caps_with_ellipsis():
    assert clean_line("x" * 50, 10) == "x" * 9 + "…"
    assert clean_line("short", 10) == "short"


# --- the view model ---


def test_no_check_means_no_section():
    assert build_duplicates_review(None) is None


def test_only_picked_candidates_shown_same_problem_first():
    review = build_duplicates_review(check(duplicate_of=5, related=[8]))
    assert [(m.kind, m.number) for m in review.matches] == [
        ("same_problem", 5),
        ("related", 8),
    ]
    assert review.checked == 3
    assert review.matches[0].state == "closed, completed"
    assert review.matches[0].url.endswith("/issues/5")


def test_none_picked_says_checked_not_found():
    review = build_duplicates_review(check())
    assert review.matches == [] and review.checked == 3


def test_unknown_number_is_never_shown():
    # enforce_choice prevents this; the view doesn't rely on it.
    review = build_duplicates_review(check(duplicate_of=42, related=[99]))
    assert review.matches == []


def test_untrusted_text_is_cleaned_and_reason_capped():
    review = build_duplicates_review(
        check(
            duplicate_of=3,
            reasoning=f"{ESC}[31m" + "r" * 1000,
            candidates=[ref(3, title=f"{ESC}]0;pwned\x07Title")],
        )
    )
    assert ESC not in review.matches[0].title and "\x07" not in review.matches[0].title
    assert ESC not in review.reasoning
    assert len(review.reasoning) == REASON_CHARS


def test_issue_title_and_classify_reasoning_are_cleaned_too():
    state = make_input(title=f"Crash {ESC}[2J").model_copy(
        update={
            "classification": classified("bug").model_copy(
                update={"reasoning": f"bug{ESC}[1A"}
            )
        }
    )
    req = build_approval_request(state)
    assert ESC not in req.issue_title and ESC not in req.reasoning


# --- never in the public reply ---


def test_r2_suggestion_never_reaches_the_draft(use_fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "duplicates_enabled", True)
    candidates = [
        CandidateText(
            number=4242,
            title="UNIQUE-CANDIDATE-TITLE",
            body="b",
            state="open",
            state_reason=None,
            html_url="https://github.com/owner/repo/issues/4242",
        )
    ]
    monkeypatch.setattr(dup_node, "find_candidates", lambda *a, **k: candidates)
    use_fake_llm(result=classified("feature"))
    use_fake_llm(
        result=DuplicateVerdict(
            duplicate_of=4242, related=[], reasoning="UNIQUE-MODEL-REASON"
        )
    )

    result = run_graph(make_input())

    assert result.duplicates.verdict.duplicate_of == 4242  # R2 did run
    for leaked in ("4242", "UNIQUE-CANDIDATE-TITLE", "UNIQUE-MODEL-REASON"):
        assert leaked not in result.draft
    assert "duplicate" not in result.draft.lower()
    assert build_approval_request(result).duplicates.matches[0].number == 4242


# --- CLI output ---


def test_cli_prints_suggestion_with_unverified_note(capsys):
    cli._print_duplicates(build_duplicates_review(check(duplicate_of=3, related=[5])))
    out = capsys.readouterr().out
    assert "possibly the same problem: #3 [closed, completed] t" in out
    assert "also related: #5" in out
    assert "https://github.com/owner/repo/issues/3" in out
    assert "model's reason: why" in out
    assert UNVERIFIED_NOTE in out


def test_cli_prints_checked_none_found(capsys):
    cli._print_duplicates(build_duplicates_review(check()))
    assert (
        "no likely duplicates among 3 earlier issues checked" in capsys.readouterr().out
    )


def test_cli_says_not_checked_when_nothing_is_indexed(capsys):
    # 0 candidates is not "none found": nothing was compared.
    cli._print_duplicates(build_duplicates_review(check(candidates=[])))
    out = capsys.readouterr().out
    assert "not checked" in out and "no likely duplicates" not in out


def test_cli_prints_nothing_when_r2_did_not_run(capsys):
    cli._print_duplicates(None)
    assert capsys.readouterr().out == ""
