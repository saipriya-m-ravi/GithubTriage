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
