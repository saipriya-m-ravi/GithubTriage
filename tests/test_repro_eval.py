"""Slice 8 module 7b: the eval's own logic — selection, baseline rule, scoring,
the pre-registered decision. A wrong formula here would silently invalidate
the result, so it's tested like production code."""

from githubtriage.evaluation.repro_eval import (
    Score,
    baseline_status,
    decision,
    matches,
    score,
    select_set,
)
from githubtriage.models import SandboxRun

SNIPPET = (
    "```python\nfrom pydantic import BaseModel\nclass M(BaseModel):\n    x: int\n```"
)
NEEDS_HTTPX = "```python\nimport httpx\nfrom pydantic import BaseModel\n```"


def run(exit_code=0, stdout="", stderr="", timed_out=False):
    return SandboxRun(
        run_id="r",
        code="x",
        pydantic_version="2.14.4",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=1,
        timed_out=timed_out,
        truncated=False,
    )


def test_selection_takes_the_newest_eligible_bugs_and_splits_them_evenly():
    rows = [(n, SNIPPET, ["bug V2"]) for n in range(100, 50, -1)]
    rows.insert(3, (999, NEEDS_HTTPX, ["bug V2"]))  # fails the code checks
    rows.insert(5, (998, SNIPPET, ["question"]))  # not a bug
    items = select_set(rows)
    numbers = {i.number for i in items}
    assert len(items) == 40 and 999 not in numbers and 998 not in numbers
    assert numbers == set(range(100, 60, -1))  # the 40 newest eligible
    assert sum(i.split == "dev" for i in items) == 20


def test_split_is_deterministic():
    rows = [(n, SNIPPET, ["bug V2"]) for n in range(100, 50, -1)]
    assert select_set(rows) == select_set(rows)


def test_baseline_rule():
    report = "raises `ValidationError ... [type=int_parsing]`"
    assert (
        baseline_status(run(1, stderr="ValidationError [type=int_parsing]"), report)
        == "reproduced"
    )
    assert baseline_status(run(0, stdout="M(x=1)"), report) == "not_reproduced"
    assert baseline_status(run(1, stderr="NameError: y"), report) == "inconclusive"
    assert baseline_status(run(None, timed_out=True), report) == "inconclusive"


def test_matches():
    assert matches("reproduced", "yes") and matches("not_reproduced", "no")
    assert not matches("reproduced", "no") and not matches("inconclusive", "yes")


def test_score_counts_only_decidable_items_and_separates_coverage():
    labels = {1: "yes", 2: "no", 3: "yes", 4: "unclear", 5: "no"}
    statuses = {
        1: "reproduced",
        2: "reproduced",
        3: "inconclusive",
        4: "reproduced",
        5: "not_reproduced",
    }
    s = score(statuses, labels)
    # decidable: 1,2,3,5 (4 is unclear); covered: 1,2,5; correct: 1,5; wrong: 2
    assert (s.decidable, s.covered, s.correct, s.wrong) == (4, 3, 2, 1)
    assert s.coverage == 0.75 and round(s.accuracy, 3) == 0.667


def test_decision_applies_all_three_pre_registered_checks():
    baseline = Score(decidable=10, covered=8, correct=6, wrong=2)  # 80% cov, 75% acc
    assert decision(Score(10, 9, 8, 1), baseline).startswith("PASS")
    assert decision(Score(10, 9, 7, 2), baseline).startswith("FAIL")  # 78% < 80%
    assert decision(Score(10, 5, 5, 0), baseline).startswith(
        "FAIL"
    )  # coverage below baseline


def test_empty_scores_dont_divide_by_zero():
    s = score({}, {})
    assert s.coverage == 0.0 and s.accuracy == 0.0
