"""Check the reproduction agent's verdict against the runs (slice 8 module 5).

    result = check_verdict(attempt, issue_body)

The agent's word is a claim. Code turns it into a result — or downgrades it
to inconclusive and says why. Each check closes a risk from DESIGN R4:

    claim            must hold                                     risk closed
    ---------------  --------------------------------------------  --------------------
    any (with run)   the cited run exists in OUR records           made-up success
    any (with run)   the cited run didn't time out                 ambiguous evidence
    reproduced       the run's OUTPUT shows the failure the report forcing the result:
                     names (error class or pydantic error type)    a DIFFERENT error is
                                                                   not a reproduction
    not_reproduced   the run finished cleanly: exit 0, no error    "no bug" claimed on
                     in its output                                 a run that crashed

"Output", not only the exit code: in the first live run the agent caught the
exception and printed it — exit 0, the reported error in stdout. That's valid
evidence, so both streams are read.

A report that names no error (a wrong-value bug) can't be matched by code: a
"reproduced" claim then stands, and the reason says the maintainer must judge
it from the run's output.
"""

import re

from githubtriage.models import ReproAttempt, ReproResult, SandboxRun

# Things a report or a run can name: exception classes and pydantic's error
# types (`[type=model_type, ...]`, `type=int_parsing`).
ERROR_CLASS = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception))\b")
ERROR_TYPE = re.compile(r"\btype=([a-z][a-z0-9_]+)")
# Any sign of an error in a run's output.
ERROR_SIGN = re.compile(
    r"Traceback \(most recent call last\)|\b\w+(?:Error|Exception)\b|validation error"
)


def failure_names(text: str) -> set[str]:
    return set(ERROR_CLASS.findall(text or "")) | set(ERROR_TYPE.findall(text or ""))


def output_of(run: SandboxRun) -> str:
    return f"{run.stdout}\n{run.stderr}"


def last_line(run: SandboxRun) -> str:
    lines = [ln for ln in output_of(run).strip().splitlines() if ln.strip()]
    return lines[-1][:160] if lines else "(no output)"


def check_verdict(attempt: ReproAttempt, issue_body: str) -> ReproResult:
    def result(status, reason, evidence=None) -> ReproResult:
        return ReproResult(
            status=status, reason=reason, attempt=attempt, evidence=evidence
        )

    verdict = attempt.verdict
    if verdict is None:
        return result(
            "inconclusive",
            f"the agent stopped without a verdict ({attempt.stop_reason})",
        )
    if verdict.status == "inconclusive":
        return result("inconclusive", verdict.explanation)

    run = next((r for r in attempt.runs if r.run_id == verdict.evidence_run_id), None)
    if run is None:
        return result(
            "inconclusive",
            f"claimed {verdict.status}, but the cited run {verdict.evidence_run_id!r} "
            f"isn't one of the {len(attempt.runs)} run(s) made",
        )
    if run.timed_out:
        return result(
            "inconclusive",
            f"claimed {verdict.status}, but the cited run timed out",
            run,
        )

    shown = failure_names(output_of(run))
    if verdict.status == "reproduced":
        reported = failure_names(issue_body)
        if reported:
            matched = reported & shown
            if not matched:
                return result(
                    "inconclusive",
                    f"claimed reproduced, but the run shows {sorted(shown) or 'no error'} "
                    f"and the report names {sorted(reported)}",
                    run,
                )
            return result(
                "reproduced",
                f"the run shows {', '.join(sorted(matched))}, as reported",
                run,
            )
        if not ERROR_SIGN.search(output_of(run)) and run.exit_code == 0:
            # A wrong-value bug: nothing for code to match. The claim stands;
            # the maintainer judges it from the output.
            return result(
                "reproduced",
                "the report names no error to match; check the run's output against the report",
                run,
            )
        return result(
            "reproduced",
            f"the report names no specific error; the run fails with: {last_line(run)}",
            run,
        )

    # not_reproduced
    if run.exit_code != 0 or ERROR_SIGN.search(output_of(run)):
        return result(
            "inconclusive",
            f"claimed not reproduced, but the cited run failed: {last_line(run)}",
            run,
        )
    return result(
        "not_reproduced", "the reporter's code ran without the reported behaviour", run
    )
