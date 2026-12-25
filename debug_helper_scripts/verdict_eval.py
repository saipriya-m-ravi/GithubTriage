"""Evaluate R2 Stage 2 — the duplicate verdict — on positives and negatives.

    uv run python debug_helper_scripts/verdict_eval.py --build-negatives   # once
    uv run python debug_helper_scripts/verdict_eval.py --split dev
    uv run python debug_helper_scripts/verdict_eval.py --split dev --show-errors
    uv run python debug_helper_scripts/verdict_eval.py --split test        # final, logged

Positives: duplicate pairs whose target Stage 1 (vector top 5) retrieved.
Negatives: issues not closed as duplicates (evals/pydantic/duplicate_negatives
.jsonl, frozen). Each issue: Stage 1 runs locally, then ONE Groq call. Cached
per configuration (model, effort, prompt version); paced; failures reported,
never scored. Success criteria (fixed 2026-12-11, before any run):
false-duplicate rate <= 10% and precision >= 80%; recall reported, not gated.

The version measured follows DUPLICATES_PROMPT_VERSION (duplicates-v1 is the
live one). On dev, the score on the key corrected by the blinded review
(verdict_review.csv) is printed too: duplicates-v2 is decided on it.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

from githubtriage.config import settings
from githubtriage.db import connect
from githubtriage.evaluation.dataset import IssueText
from githubtriage.evaluation.duplicates import DuplicatePair
from githubtriage.evaluation.runner import PredictionStore, TokenBudget, run_predictions
from githubtriage.evaluation.verdict import (
    Negative,
    VerdictPrediction,
    sample_negatives,
    score_reviewed,
    score_verdicts,
)
from githubtriage.issue_index import FastEmbedder, IssueRecord, embed_text
from githubtriage.nodes import duplicates as dup_node
from githubtriage.nodes.duplicates import CandidateText
from githubtriage.search import ranked_lists

REPO = "pydantic/pydantic"
EVALS = Path("evals/pydantic")
PAIRS = EVALS / "duplicates.jsonl"
NEGATIVES = EVALS / "duplicate_negatives.jsonl"
TEST_LOG = EVALS / "verdict_test_runs.jsonl"
PREDICTIONS = settings.data_dir / "eval" / "predictions"
PER_SPLIT = 30
K = 5  # Stage 1 candidates shown to Stage 2
REVIEW = EVALS / "verdict_review.csv"  # blinded review of dev pairs (2026-12-24)


def review_answers() -> dict[tuple[int, int], str]:
    import csv

    with REVIEW.open(encoding="utf-8") as f:
        return {
            (int(r["number"]), int(r["candidate"])): r["same_root_cause"].strip()
            for r in csv.DictReader(f)
        }


def config_id() -> str:
    effort = settings.groq_reasoning_effort or "default"
    raw = f"{settings.groq_model}__{effort}__{dup_node.prompt_version()}"
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in raw)


def read(path: Path, model):
    if not path.exists():
        return []
    return [model.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]


def build_negatives() -> int:
    if NEGATIVES.exists():
        print(f"{NEGATIVES} exists: frozen.", file=sys.stderr)
        return 1
    pairs = read(PAIRS, DuplicatePair)
    used = {p.duplicate for p in pairs} | {p.target for p in pairs}
    start = min(p.duplicate_created_at for p in pairs)
    end = max(p.duplicate_created_at for p in pairs)
    with connect() as conn:
        rows = conn.execute(
            "SELECT number, created_at, state_reason FROM issues WHERE repo = %s",
            (REPO,),
        ).fetchall()
    candidates = {n: (created, reason) for n, created, reason in rows}
    negatives = sample_negatives(
        REPO, candidates, used, start=start, end=end, per_split=PER_SPLIT
    )
    NEGATIVES.write_text(
        "".join(n.model_dump_json() + "\n" for n in negatives), "utf-8"
    )
    print(
        f"{len(negatives)} negatives ({PER_SPLIT} dev / {PER_SPLIT} test) → {NEGATIVES}"
    )
    return 0


def issue_row(conn, number: int):
    return conn.execute(
        "SELECT title, body, state, state_reason, created_at FROM issues"
        " WHERE repo = %s AND number = %s",
        (REPO, number),
    ).fetchone()


def query_text(row) -> str:
    stub = IssueRecord(
        repo=REPO,
        number=0,
        title=row[0],
        body=row[1],
        state="open",
        state_reason=None,
        labels=[],
        html_url="x",
        created_at=row[4],
        updated_at=row[4],
        closed_at=None,
    )
    return embed_text(stub)


def evaluate(split: str, show_errors: bool, max_calls: int | None) -> int:
    pairs = [p for p in read(PAIRS, DuplicatePair) if p.split == split]
    negatives = [n for n in read(NEGATIVES, Negative) if n.split == split]
    if not pairs or not negatives:
        print(
            "missing pairs or negatives — run duplicate_eval --build / --build-negatives",
            file=sys.stderr,
        )
        return 1

    embedder = FastEmbedder()
    stage1: dict[int, list[CandidateText]] = {}
    texts: dict[int, IssueText] = {}
    targets: dict[int, int] = {}
    with connect() as conn:
        queries = [(p.duplicate, p.duplicate_created_at, p.target) for p in pairs]
        queries += [(n.number, n.created_at, None) for n in negatives]
        for number, created, target in queries:
            row = issue_row(conn, number)
            _, vector = ranked_lists(
                conn,
                embedder,
                repo=REPO,
                text=query_text(row),
                before=created,
                exclude_number=number,
                per_list=K,
            )
            if target is not None:
                if target not in vector:
                    continue  # Stage 1 missed it: not Stage 2's to find
                targets[number] = target
            stage1[number] = [
                CandidateText(
                    number=c, title=r[0], body=r[1], state=r[2], state_reason=r[3]
                )
                for c in vector
                if (r := issue_row(conn, c)) is not None
            ]
            texts[number] = IssueText(
                repo=REPO, number=number, title=row[0], body=row[1]
            )

    cfg = config_id()
    store = PredictionStore(PREDICTIONS / f"{cfg}.jsonl", VerdictPrediction)
    print(
        f"config: {cfg}\nsplit: {split} — {len(targets)} positives (of {len(pairs)} "
        f"pairs; Stage 1 found the rest's target? no) + {len(negatives)} negatives\n"
    )

    def predict(text: IssueText, run: int) -> VerdictPrediction:
        usage = UsageMetadataCallbackHandler()
        started = time.monotonic()
        cands = stage1[text.number]
        v = dup_node.judge_duplicates(text.title, text.body, cands, callbacks=[usage])
        totals = list(usage.usage_metadata.values())
        return VerdictPrediction(
            repo=REPO,
            number=text.number,
            run=run,
            duplicate_of=v.duplicate_of,
            related=v.related,
            candidates=[c.number for c in cands],
            input_tokens=sum(u.get("input_tokens", 0) for u in totals),
            output_tokens=sum(u.get("output_tokens", 0) for u in totals),
            latency_s=round(time.monotonic() - started, 3),
        )

    report = run_predictions(
        [texts[n] for n in stage1],
        1,
        store,
        budget=TokenBudget(7000),
        max_calls=max_calls,
        predict_fn=predict,
    )
    print(
        f"new calls: {report.called}, cached: {report.cached}, failed: {len(report.failures)}"
    )
    for f in report.failures:
        print(f"  FAILED (not scored): {f}")
    if report.stopped:
        print(f"STOPPED: {report.stopped}")

    pos = [(targets[n], p) for n in targets if (p := store.get(REPO, n, 1))]
    neg = [
        p
        for n in negatives
        if n.number in stage1 and (p := store.get(REPO, n.number, 1))
    ]
    complete = len(pos) == len(targets) and len(neg) == len(negatives)
    if not complete:
        print("⚠ INCOMPLETE: numbers cover what exists")
    s = score_verdicts(pos, neg)

    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    print(f"\n=== {split}: Stage 2 verdict ===")
    print(
        f"positives {s.positives}: correct {s.correct}, wrong target {s.wrong_target}, "
        f"missed {s.missed}"
    )
    print(f"negatives {s.negatives}: called a duplicate {s.false_duplicates}")
    print(f"precision {pct(s.precision)}   (criterion >= 80%)")
    print(f"false-duplicate rate {pct(s.false_duplicate_rate)}   (criterion <= 10%)")
    print(f"recall {pct(s.recall)}   (reported, not gated)")
    if split == "dev" and REVIEW.exists():
        # duplicates-v2's decision is made on these (pre-registered 2026-12-25):
        # the key corrected by the blinded review, "unsure" counted both ways.
        review = review_answers()
        for unsure_as in ("no", "yes"):
            r = score_reviewed(pos, neg, review, unsure_as=unsure_as)
            print(
                f"reviewed key, unsure={unsure_as}: precision {pct(r.precision)}, "
                f"false-duplicate rate {pct(r.false_duplicate_rate)} "
                f"({r.false_duplicates}/{r.negatives}), recall {pct(r.recall)}"
                + ("   ← decides duplicates-v2" if unsure_as == "no" else "")
            )
    preds = [p for _, p in pos] + neg
    if preds:
        tin = sum(p.input_tokens for p in preds)
        tout = sum(p.output_tokens for p in preds)
        print(
            f"tokens in/out {tin:,}/{tout:,} (mean {(tin + tout) // len(preds):,} per call)"
        )

    if show_errors:
        print("\nerrors (dev only):")
        for t, p in pos:
            if p.duplicate_of != t:
                print(
                    f"  positive #{p.number}: true #{t}, said {p.duplicate_of}, "
                    f"candidates {p.candidates}  https://github.com/{REPO}/issues/{p.number}"
                )
        for p in neg:
            if p.duplicate_of is not None:
                print(
                    f"  NEGATIVE #{p.number} called duplicate of #{p.duplicate_of}  "
                    f"https://github.com/{REPO}/issues/{p.number}"
                )

    if split == "test" and complete and not report.stopped:
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": cfg,
            **s.model_dump(),
            "precision": s.precision,
            "recall": s.recall,
            "false_duplicate_rate": s.false_duplicate_rate,
        }
        with TEST_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"\ntest run logged in {TEST_LOG}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-negatives", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--show-errors", action="store_true")
    parser.add_argument("--max-calls", type=int)
    args = parser.parse_args()
    if args.build_negatives:
        return build_negatives()
    if not args.split:
        parser.error("use --build-negatives or --split dev|test")
    if args.show_errors and args.split == "test":
        print("--show-errors is dev-only.", file=sys.stderr)
        return 1
    return evaluate(args.split, args.show_errors, args.max_calls)


if __name__ == "__main__":
    sys.exit(main())
