"""The reproduction eval (slice 8 module 7b) — method pre-registered in
DESIGN R4 before this file was written.

Question: does the behaviour the reporter describes happen on pydantic 2.14.4?
Two systems on the same issues:
- baseline: run the reporter's snippet verbatim; judge it with the same rule
  the evidence check uses;
- agent: repro-v2 + the evidence check, as in production.
Scored against labels (yes / no / unclear) written before any agent run.
"""

import hashlib
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from githubtriage.models import ReproResult, SandboxRun
from githubtriage.nodes.repro import missing_packages, pick_snippet
from githubtriage.repro_evidence import ERROR_SIGN, failure_names, output_of

SET_SIZE = 40
SPLIT_SALT = "repro-split:"
Status = Literal["reproduced", "not_reproduced", "inconclusive"]
Label = Literal["yes", "no", "unclear"]
ACCURACY_BAR = 0.80
BASELINE_MARGIN = 0.05


class SetItem(BaseModel):
    number: int
    split: Literal["dev", "test"]


class BaselineRecord(BaseModel):
    number: int
    split: str
    status: Status
    run: SandboxRun | None
    error: str | None = None


class AgentRecord(BaseModel):
    number: int
    split: str
    result: ReproResult | None
    error: str | None = None


class ReproLabel(BaseModel):
    number: int
    label: Label
    note: str
    labeller: str


def eligible(body: str) -> bool:
    """The gate's code checks (R3 isn't part of this eval)."""
    snippet = pick_snippet(body or "")
    return snippet is not None and not missing_packages(snippet)


def select_set(rows: list[tuple[int, str, list[str] | None]]) -> list[SetItem]:
    """rows: (number, body, labels), newest first. The SET_SIZE newest bug V2
    issues passing the code checks; split half/half by a salted hash."""
    chosen = [
        n for n, body, labels in rows if "bug V2" in (labels or []) and eligible(body)
    ][:SET_SIZE]
    ordered = sorted(
        chosen, key=lambda n: hashlib.sha256(f"{SPLIT_SALT}{n}".encode()).hexdigest()
    )
    half = len(ordered) // 2
    return [
        SetItem(number=n, split="dev" if i < half else "test")
        for i, n in enumerate(ordered)
    ]


def baseline_status(run: SandboxRun, issue_body: str) -> Status:
    """The evidence check's rule, applied to a verbatim run — no agent."""
    if run.timed_out:
        return "inconclusive"
    reported, shown = failure_names(issue_body), failure_names(output_of(run))
    if reported & shown:
        return "reproduced"
    if run.exit_code == 0 and not ERROR_SIGN.search(output_of(run)):
        return "not_reproduced"
    return "inconclusive"


def matches(status: str, label: str) -> bool:
    return (status, label) in {("reproduced", "yes"), ("not_reproduced", "no")}


@dataclass(frozen=True)
class Score:
    decidable: int  # items labelled yes/no with a record
    covered: int  # ... with a verdict other than inconclusive
    correct: int
    wrong: int

    @property
    def coverage(self) -> float:
        return self.covered / self.decidable if self.decidable else 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.covered if self.covered else 0.0


def score(statuses: dict[int, str], labels: dict[int, str]) -> Score:
    decidable = [
        n for n, label in labels.items() if label in ("yes", "no") and n in statuses
    ]
    covered = [n for n in decidable if statuses[n] != "inconclusive"]
    correct = sum(matches(statuses[n], labels[n]) for n in covered)
    return Score(len(decidable), len(covered), correct, len(covered) - correct)


def decision(agent: Score, baseline: Score) -> str:
    """The pre-registered rule (DESIGN R4, module 7b)."""
    checks = {
        f"accuracy on covered {agent.accuracy:.0%} >= {ACCURACY_BAR:.0%}": agent.accuracy
        >= ACCURACY_BAR,
        f"coverage {agent.coverage:.0%} >= baseline {baseline.coverage:.0%}": agent.coverage
        >= baseline.coverage,
        f"accuracy >= baseline {baseline.accuracy:.0%} - 5 pts": agent.accuracy
        >= baseline.accuracy - BASELINE_MARGIN,
    }
    failed = [name for name, ok in checks.items() if not ok]
    verdict = "PASS" if not failed else "FAIL"
    lines = [f"{'ok ' if ok else 'NO '} {name}" for name, ok in checks.items()]
    return verdict + "\n" + "\n".join(lines)
