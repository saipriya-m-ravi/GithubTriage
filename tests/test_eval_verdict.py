"""Stage 2 eval: negatives sampling and scoring, checked by hand."""

from datetime import UTC, datetime

import pytest

from githubtriage.evaluation.verdict import (
    VerdictPrediction,
    sample_negatives,
    score_verdicts,
)

D = datetime(2025, 3, 1, tzinfo=UTC)


def pred(number, duplicate_of=None):
    return VerdictPrediction(
        repo="o/r",
        number=number,
        run=1,
        duplicate_of=duplicate_of,
        related=[],
        candidates=[1, 2, 3],
        input_tokens=1,
        output_tokens=1,
        latency_s=0.1,
    )


def test_negatives_exclude_duplicates_pairs_and_out_of_range():
    candidates = {
        1: (D, "completed"),  # eligible
        2: (D, "duplicate"),  # closed as duplicate → never a negative
        3: (D, None),  # in a pair → excluded
        4: (datetime(2020, 1, 1, tzinfo=UTC), None),  # before the range
        5: (D, "not_planned"),  # eligible
    }
    negs = sample_negatives(
        "o/r",
        candidates,
        used=[3],
        start=datetime(2024, 1, 1, tzinfo=UTC),
        end=datetime(2026, 1, 1, tzinfo=UTC),
        per_split=1,
    )
    assert sorted(n.number for n in negs) == [1, 5]
    assert sorted(n.split for n in negs) == ["dev", "test"]


def test_negative_sample_is_deterministic():
    candidates = {n: (D, None) for n in range(100)}
    args = {
        "used": [],
        "start": datetime(2024, 1, 1, tzinfo=UTC),
        "end": datetime(2026, 1, 1, tzinfo=UTC),
        "per_split": 10,
    }
    first = sample_negatives("o/r", candidates, **args)
    again = sample_negatives("o/r", dict(reversed(candidates.items())), **args)
    assert [(n.number, n.split) for n in first] == [(n.number, n.split) for n in again]


def test_scoring_by_hand():
    positives = [
        (10, pred(100, duplicate_of=10)),  # correct
        (11, pred(101, duplicate_of=99)),  # wrong target
        (12, pred(102, duplicate_of=None)),  # missed
    ]
    negatives = [pred(200, duplicate_of=7), pred(201), pred(202), pred(203)]

    s = score_verdicts(positives, negatives)

    assert (s.correct, s.wrong_target, s.missed, s.false_duplicates) == (1, 1, 1, 1)
    assert s.precision == pytest.approx(1 / 3)  # 3 "duplicate" answers, 1 right
    assert s.recall == pytest.approx(1 / 3)
    assert s.false_duplicate_rate == pytest.approx(1 / 4)


def test_a_model_that_never_says_duplicate_has_no_precision_and_no_false_dups():
    s = score_verdicts([(10, pred(100))], [pred(200)])
    assert s.precision is None and s.recall == 0 and s.false_duplicate_rate == 0
