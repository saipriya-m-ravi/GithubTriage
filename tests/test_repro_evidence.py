"""Slice 8 module 5: the agent's verdict is checked against the recorded runs."""

import pytest

from githubtriage.models import ReproAttempt, SandboxRun, SubmittedVerdict
from githubtriage.repro_evidence import check_verdict, failure_names

REPORT = "Passing None fails: `Input should be ... [type=model_type, input_value=None]`"


def run(run_id="r1", exit_code=1, stdout="", stderr="", timed_out=False):
    return SandboxRun(
        run_id=run_id,
        code="User(address=None)",
        pydantic_version="2.14.4",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=1.0,
        timed_out=timed_out,
        truncated=False,
    )


def attempt(status, evidence="r1", runs=(), stop_reason="verdict", verdict=True):
    return ReproAttempt(
        verdict=SubmittedVerdict(
            status=status, evidence_run_id=evidence, explanation="x"
        )
        if verdict
        else None,
        runs=list(runs),
        turns=2,
        tokens=100,
        stop_reason=stop_reason,
        prompt_version="repro-v2",
    )


MODEL_TYPE_ERROR = (
    "Traceback (most recent call last):\n...\npydantic_core._pydantic_core.ValidationError: "
    "1 validation error for User\naddress\n  Input should be ... [type=model_type, ...]"
)


# --- made-up evidence ---


def test_a_cited_run_that_was_never_made_is_rejected():
    result = check_verdict(
        attempt("reproduced", evidence="invented", runs=[run()]), REPORT
    )
    assert result.status == "inconclusive"
    assert "'invented' isn't one of the 1 run(s) made" in result.reason
    assert result.evidence is None


def test_no_evidence_at_all_is_rejected():
    result = check_verdict(attempt("reproduced", evidence=None, runs=[run()]), REPORT)
    assert result.status == "inconclusive"


def test_a_timed_out_run_proves_nothing():
    r = run(exit_code=None, timed_out=True)
    result = check_verdict(attempt("reproduced", runs=[r]), REPORT)
    assert result.status == "inconclusive" and "timed out" in result.reason


# --- reproduced: the output must show the REPORTED failure ---


def test_reported_error_in_stderr_is_a_reproduction():
    r = run(stderr=MODEL_TYPE_ERROR)
    result = check_verdict(attempt("reproduced", runs=[r]), REPORT)
    assert result.status == "reproduced" and "model_type" in result.reason
    assert result.evidence == r  # the maintainer sees this run


def test_caught_and_printed_error_counts_exit_code_zero_or_not():
    # Seen live in module 3: the agent wrapped the call in try/except.
    r = run(exit_code=0, stdout="Error: 1 validation error ... [type=model_type, ...]")
    assert check_verdict(attempt("reproduced", runs=[r]), REPORT).status == "reproduced"


def test_a_different_error_is_not_a_reproduction():
    # "Forcing the result": the agent changed the code until SOMETHING failed.
    r = run(stderr="Traceback ...\nNameError: name 'Address' is not defined")
    result = check_verdict(attempt("reproduced", runs=[r]), REPORT)
    assert result.status == "inconclusive"
    assert "NameError" in result.reason and "model_type" in result.reason


def test_a_clean_run_cannot_back_reproduced_when_an_error_was_reported():
    r = run(exit_code=0, stdout="created fine")
    assert (
        check_verdict(attempt("reproduced", runs=[r]), REPORT).status == "inconclusive"
    )


def test_wrong_value_bugs_are_left_to_the_maintainer():
    report = "model_dump() returns 3 instead of 4 for this field"  # names no error
    r = run(exit_code=0, stdout="3")
    result = check_verdict(attempt("reproduced", runs=[r]), report)
    assert result.status == "reproduced"
    assert "check the run's output against the report" in result.reason


# --- not_reproduced: the run must have finished cleanly ---


def test_clean_run_backs_not_reproduced():
    r = run(exit_code=0, stdout="created fine")
    result = check_verdict(attempt("not_reproduced", runs=[r]), REPORT)
    assert result.status == "not_reproduced" and result.evidence == r


@pytest.mark.parametrize(
    ("exit_code", "stdout", "stderr"),
    [
        (1, "", "Traceback ...\nTypeError: bad"),  # crashed
        (0, "caught: ValueError: oops", ""),  # caught an error and printed it
    ],
)
def test_not_reproduced_on_a_failing_run_is_rejected(exit_code, stdout, stderr):
    r = run(exit_code=exit_code, stdout=stdout, stderr=stderr)
    result = check_verdict(attempt("not_reproduced", runs=[r]), REPORT)
    assert result.status == "inconclusive" and "failed" in result.reason


# --- no claim to check ---


def test_inconclusive_stays_inconclusive_with_its_explanation():
    result = check_verdict(attempt("inconclusive", evidence=None), REPORT)
    assert (result.status, result.reason) == ("inconclusive", "x")


def test_no_verdict_says_why_it_stopped():
    result = check_verdict(
        attempt("inconclusive", verdict=False, stop_reason="turn_limit"), REPORT
    )
    assert result.status == "inconclusive" and "turn_limit" in result.reason


def test_failure_names_reads_classes_and_pydantic_types():
    assert failure_names(MODEL_TYPE_ERROR) == {"ValidationError", "model_type"}
