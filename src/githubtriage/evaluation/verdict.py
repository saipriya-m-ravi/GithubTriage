"""Evaluating R2 Stage 2 (the duplicate verdict) — slice 5 module 5.

Positives: dev duplicate pairs whose true target Stage 1 actually retrieved
(Stage 2 can't name a target it was never shown — that miss belongs to Stage 1).
Negatives: issues that were NOT closed as duplicates. Without them, a model
that always says "duplicate of candidate 1" would look fine, and the costly
mistake — calling a normal issue a duplicate — would never be measured.

Metrics:
- precision: of all "duplicate of #N" answers (positives AND negatives), the
  share that named the right issue;
- false-duplicate rate: share of negatives called a duplicate of anything;
- recall: share of positives whose true target was named.
Caveat: a "negative" may be an unmarked duplicate (maintainers don't always
close them) — a few false duplicates might be the label's fault; read them.
"""

import hashlib
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel

from githubtriage.nodes.duplicates import CandidateText

Split = Literal["dev", "test"]


class Negative(BaseModel):
    repo: str
    number: int
    created_at: AwareDatetime
    split: Split


def _order(repo: str, number: int) -> str:
    # Its own salt — never reuse another sample's hash order.
    return hashlib.sha256(f"negatives:{repo}#{number}".encode()).hexdigest()


def sample_negatives(
    repo: str,
    candidates: dict[int, tuple[datetime, str | None]],  # number -> (created, reason)
    used: Iterable[int],  # numbers in any duplicate pair (either side)
    *,
    start: datetime,
    end: datetime,
    per_split: int,
) -> list[Negative]:
    """Issues not closed as duplicates, not in any pair, created in [start, end],
    in a fixed random order; the first `per_split` are dev, the next test."""
    used = set(used)
    pool = sorted(
        (
            n
            for n, (created, reason) in candidates.items()
            if reason != "duplicate" and n not in used and start <= created <= end
        ),
        key=lambda n: _order(repo, n),
    )
    chosen = pool[: 2 * per_split]
    return [
        Negative(
            repo=repo,
            number=n,
            created_at=candidates[n][0],
            split="dev" if i < per_split else "test",
        )
        for i, n in enumerate(chosen)
    ]


class VerdictPrediction(BaseModel):
    repo: str
    number: int
    run: int
    duplicate_of: int | None
    related: list[int]
    candidates: list[int]  # what Stage 1 showed it, in order
    input_tokens: int
    output_tokens: int
    latency_s: float


class VerdictScores(BaseModel):
    positives: int
    negatives: int
    correct: int  # positives: named the true target
    wrong_target: int  # positives: named a different candidate
    missed: int  # positives: said "no duplicate"
    false_duplicates: int  # negatives: called a duplicate of anything

    @property
    def precision(self) -> float | None:
        said = self.correct + self.wrong_target + self.false_duplicates
        return self.correct / said if said else None

    @property
    def recall(self) -> float | None:
        return self.correct / self.positives if self.positives else None

    @property
    def false_duplicate_rate(self) -> float | None:
        return self.false_duplicates / self.negatives if self.negatives else None


def score_verdicts(
    positives: Sequence[tuple[int, VerdictPrediction]],  # (true target, prediction)
    negatives: Sequence[VerdictPrediction],
) -> VerdictScores:
    correct = sum(p.duplicate_of == t for t, p in positives)
    wrong = sum(
        p.duplicate_of is not None and p.duplicate_of != t for t, p in positives
    )
    return VerdictScores(
        positives=len(positives),
        negatives=len(negatives),
        correct=correct,
        wrong_target=wrong,
        missed=len(positives) - correct - wrong,
        false_duplicates=sum(p.duplicate_of is not None for p in negatives),
    )


def score_reviewed(
    positives: Sequence[tuple[int, VerdictPrediction]],
    negatives: Sequence[VerdictPrediction],
    review: dict[tuple[int, int], str],
    *,
    unsure_as: str = "no",
) -> VerdictScores:
    """Score against the answer key CORRECTED by the blinded review
    (verdict_review.csv, dev only), fixed 2026-12-25 before duplicates-v2 ran.

    - A pair the review judged "yes" is a real duplicate even if GitHub never
      marked it: a negative with such a pair becomes a positive whose accepted
      targets are those candidates; a positive's other target judged "yes"
      counts as correct.
    - "unsure" counts as `unsure_as` ("no" = conservative: claiming it is a
      false duplicate).
    - A claim about a pair the review never saw counts by the original key
      (a false duplicate on a negative). Claims are not reviewed after the
      run: that would be labelling with the model's answer in view.
    """

    def accepted(answer: str | None) -> bool:
        return answer == "yes" or (answer == "unsure" and unsure_as == "yes")

    pos = neg = correct = wrong = missed = false_dups = 0
    for target, p in positives:
        pos += 1
        if p.duplicate_of is None:
            missed += 1
        elif p.duplicate_of == target or accepted(
            review.get((p.number, p.duplicate_of))
        ):
            correct += 1
        else:
            wrong += 1
    for p in negatives:
        real = {c for (n, c), a in review.items() if n == p.number and accepted(a)}
        if real:  # an unmarked duplicate: scored as a positive
            pos += 1
            if p.duplicate_of is None:
                missed += 1
            elif p.duplicate_of in real:
                correct += 1
            else:
                wrong += 1
        else:
            neg += 1
            false_dups += p.duplicate_of is not None
    return VerdictScores(
        positives=pos,
        negatives=neg,
        correct=correct,
        wrong_target=wrong,
        missed=missed,
        false_duplicates=false_dups,
    )


__all__ = [
    "CandidateText",
    "Negative",
    "VerdictPrediction",
    "VerdictScores",
    "sample_negatives",
    "score_reviewed",
    "score_verdicts",
]
