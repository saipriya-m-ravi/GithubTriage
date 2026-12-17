"""Hand review of R2 Stage 2 dev disagreements — is the answer key wrong?

    uv run python debug_helper_scripts/verdict_review.py --create   # once
    uv run python debug_helper_scripts/verdict_review.py --check
    uv run python debug_helper_scripts/verdict_review.py --score

The dev run (duplicates-v1) called 17 of 30 negatives duplicates and named a
different target on 5 positives. "Not closed as duplicate" doesn't prove "not a
duplicate", so a reviewer judges each disputed pair: same root cause?

Blinding: the sheet also holds control pairs — correct positives (known
duplicates) and negatives the model said "no" to, paired with Stage 1's top
candidate — in a fixed shuffled order, and never says which row is which or
what the model answered. Otherwise every row is a model claim, and the review
measures agreement with the model (anchoring).

Dev only. The test negatives stay unreviewed until the final measurement.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

from githubtriage.config import settings
from githubtriage.db import connect
from githubtriage.evaluation.duplicates import DuplicatePair
from githubtriage.evaluation.runner import PredictionStore
from githubtriage.evaluation.verdict import Negative, VerdictPrediction

REPO = "pydantic/pydantic"
EVALS = Path("evals/pydantic")
PAIRS = EVALS / "duplicates.jsonl"
NEGATIVES = EVALS / "duplicate_negatives.jsonl"
SHEET = EVALS / "verdict_review.csv"
KIT = settings.data_dir / "eval" / "verdict_review.md"  # local only
CONFIG = "openai-gpt-oss-120b__low__duplicates-v1"
CONTROLS_EACH = 4
BODY_CHARS = 1500
FIELDS = [
    "repo",
    "number",
    "candidate",
    "link",
    "candidate_link",
    "same_root_cause",
    "note",
]
ANSWERS = {"yes", "no", "unsure"}


def read(path: Path, model):
    return [model.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]


def _order(*parts: object) -> str:
    return hashlib.sha256(("review:" + ":".join(map(str, parts))).encode()).hexdigest()


def classify() -> dict[tuple[int, int], str]:
    """(issue, candidate) -> kind, rebuilt from the cache — never written to the sheet."""
    store = PredictionStore(
        settings.data_dir / "eval" / "predictions" / f"{CONFIG}.jsonl",
        VerdictPrediction,
    )
    kinds: dict[tuple[int, int], str] = {}
    correct, said_no = [], []
    for p in read(PAIRS, DuplicatePair):
        if p.split != "dev" or not (pred := store.get(REPO, p.duplicate, 1)):
            continue
        if p.target not in pred.candidates:
            continue  # Stage 1 miss: never shown to Stage 2
        if pred.duplicate_of == p.target:
            correct.append((p.duplicate, p.target))
        elif pred.duplicate_of is not None:
            kinds[(p.duplicate, pred.duplicate_of)] = "wrong_target"
    for n in read(NEGATIVES, Negative):
        if n.split != "dev" or not (pred := store.get(REPO, n.number, 1)):
            continue
        if pred.duplicate_of is not None:
            kinds[(n.number, pred.duplicate_of)] = "false_duplicate"
        elif pred.candidates:
            said_no.append((n.number, pred.candidates[0]))
    for kind, pool in (("control_positive", correct), ("control_negative", said_no)):
        for pair in sorted(pool, key=lambda x: _order(kind, *x))[:CONTROLS_EACH]:
            kinds[pair] = kind
    return kinds


def create() -> int:
    if SHEET.exists():
        print(f"{SHEET} exists: not overwriting.", file=sys.stderr)
        return 1
    pairs = sorted(classify(), key=lambda x: _order(*x))
    url = f"https://github.com/{REPO}/issues/"
    with connect() as conn:

        def row(n: int):
            return conn.execute(
                "SELECT title, body, state, state_reason, created_at FROM issues"
                " WHERE repo = %s AND number = %s",
                (REPO, n),
            ).fetchone()

        parts = [
            "# R2 verdict review — local only, do not commit\n",
            (
                "For each pair: would fixing one fix the other (same root cause)? "
                "Answer in the CSV: yes / no / unsure.\n"
            ),
        ]
        for i, (a, b) in enumerate(pairs, 1):
            ra, rb = row(a), row(b)
            parts.append(f"\n---\n\n## {i}. #{a} vs #{b}\n")
            for n, r in ((a, ra), (b, rb)):
                status = r[2] + (f", {r[3]}" if r[3] else "")
                body = (r[1] or "")[:BODY_CHARS]
                parts.append(
                    f"\n### #{n} [{status}, {r[4]:%Y-%m-%d}] {r[0]}\n{url}{n}\n\n"
                    f"````\n{body}\n````\n"
                )
    KIT.parent.mkdir(parents=True, exist_ok=True)
    KIT.write_text("".join(parts), "utf-8")
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for a, b in pairs:
            w.writerow(
                {
                    "repo": REPO,
                    "number": a,
                    "candidate": b,
                    "link": f"{url}{a}",
                    "candidate_link": f"{url}{b}",
                    "same_root_cause": "",
                    "note": "",
                }
            )
    print(f"{len(pairs)} pairs → {SHEET}\nreading kit → {KIT}")
    return 0


def answers() -> dict[tuple[int, int], str]:
    with SHEET.open(encoding="utf-8") as f:
        return {
            (int(r["number"]), int(r["candidate"])): r["same_root_cause"]
            .strip()
            .lower()
            for r in csv.DictReader(f)
        }


def check() -> int:
    got = answers()
    bad = {k: v for k, v in got.items() if v and v not in ANSWERS}
    done = sum(v in ANSWERS for v in got.values())
    print(f"{done}/{len(got)} answered")
    for (a, b), v in bad.items():
        print(f"  #{a} vs #{b}: '{v}' is not yes/no/unsure")
    return 1 if bad else 0


def score() -> int:
    got, kinds = answers(), classify()
    if set(got) != set(kinds):
        print(
            "sheet and cache disagree on the pairs — was the cache changed?",
            file=sys.stderr,
        )
        return 1
    if any(v not in ANSWERS for v in got.values()):
        print("not finished — run --check", file=sys.stderr)
        return 1

    def count(kind: str, answer: str) -> int:
        return sum(1 for k, v in got.items() if kinds[k] == kind and v == answer)

    print("controls (does the review agree with the answer key?):")
    print(
        f"  known duplicates judged yes: {count('control_positive', 'yes')}/{CONTROLS_EACH}"
    )
    print(
        f"  model-said-no pairs judged no: {count('control_negative', 'no')}/{CONTROLS_EACH}"
    )

    # As labelled (dev, duplicates-v1): from the logged dev run.
    pos, correct, wrong, negs, fdup = 31, 25, 5, 30, 17
    fd_yes, fd_uns = count("false_duplicate", "yes"), count("false_duplicate", "unsure")
    wt_yes, wt_uns = count("wrong_target", "yes"), count("wrong_target", "unsure")
    print("\n                       precision   false-dup rate   recall")

    def line(name: str, fd_fixed: int, wt_fixed: int) -> None:
        c = (
            correct + fd_fixed + wt_fixed
        )  # unmarked duplicates become correct positives
        n = negs - fd_fixed
        f = fdup - fd_fixed
        w = wrong - wt_fixed
        p = pos + fd_fixed
        print(
            f"  {name:<20} {100 * c / (c + w + f):>8.1f}%  {100 * f / n:>12.1f}%  {100 * c / p:>8.1f}%"
        )

    line("as labelled", 0, 0)
    line("reviewed, unsure=no", fd_yes, wt_yes)
    line("reviewed, unsure=yes", fd_yes + fd_uns, wt_yes + wt_uns)
    print("\ncriteria: false-dup rate <= 10%, precision >= 80% (dev, anchoring caveat)")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--create", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--score", action="store_true")
    args = parser.parse_args()
    return create() if args.create else check() if args.check else score()


if __name__ == "__main__":
    sys.exit(main())
