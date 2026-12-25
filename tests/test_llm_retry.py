"""invoke_structured: one retry on Groq's tool_use_failed, nothing else."""

import groq
import httpx
import pytest

from githubtriage.llm import invoke_structured


def bad_request(code: str) -> groq.BadRequestError:
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.groq.com/x")
    )
    return groq.BadRequestError(
        f"Error code: 400 - {{'error': {{'code': '{code}'}}}}",
        response=response,
        body=None,
    )


class Flaky:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_tool_use_failed_is_retried_once():
    flaky = Flaky(bad_request("tool_use_failed"), "answer")
    assert invoke_structured(flaky, []) == "answer"
    assert flaky.calls == 2


def test_second_tool_use_failed_raises():
    flaky = Flaky(bad_request("tool_use_failed"), bad_request("tool_use_failed"))
    with pytest.raises(groq.BadRequestError):
        invoke_structured(flaky, [])
    assert flaky.calls == 2  # never a third call


def test_other_errors_are_not_retried():
    flaky = Flaky(bad_request("context_length_exceeded"), "answer")
    with pytest.raises(groq.BadRequestError):
        invoke_structured(flaky, [])
    assert flaky.calls == 1


def test_output_parse_failed_is_the_same_failure_and_retried():
    # Found in the slice 8 eval: text instead of the tool call, other code.
    flaky = Flaky(bad_request("output_parse_failed"), "answer")
    assert invoke_structured(flaky, []) == "answer"
    assert flaky.calls == 2


# --- every structured call uses it (R3's open item, plus R1 and R2) ---


class FakeModel:
    """get_chat_groq_model() stand-in: with_structured_output → the flaky runnable."""

    def __init__(self, runnable):
        self.runnable = runnable

    def with_structured_output(self, schema):
        return self.runnable


def test_r3_completeness_retries_a_format_failure(monkeypatch):
    from test_graph import COMPLETE

    from githubtriage.nodes import completeness

    flaky = Flaky(bad_request("tool_use_failed"), COMPLETE)
    monkeypatch.setattr(completeness, "get_chat_groq_model", lambda: FakeModel(flaky))
    assert completeness.check_completeness("t", "b").version.status == "ok"
    assert flaky.calls == 2


def test_r1_classify_retries_a_format_failure(monkeypatch):
    from test_graph import classified

    from githubtriage.nodes import classify

    flaky = Flaky(bad_request("output_parse_failed"), classified("bug"))
    monkeypatch.setattr(classify, "get_chat_groq_model", lambda: FakeModel(flaky))
    assert classify.classify_issue("t", "b").type == "bug"
    assert flaky.calls == 2


def test_r2_verdict_retries_a_format_failure(monkeypatch):
    from githubtriage.models import DuplicateVerdict
    from githubtriage.nodes import duplicates
    from githubtriage.nodes.duplicates import CandidateText

    verdict = DuplicateVerdict(duplicate_of=None, related=[], reasoning="different")
    flaky = Flaky(bad_request("tool_use_failed"), verdict)
    monkeypatch.setattr(duplicates, "get_chat_groq_model", lambda: FakeModel(flaky))
    candidate = CandidateText(
        number=3, title="x", body="y", state="open", state_reason=None
    )
    assert duplicates.judge_duplicates("t", "b", [candidate]).duplicate_of is None
    assert flaky.calls == 2
