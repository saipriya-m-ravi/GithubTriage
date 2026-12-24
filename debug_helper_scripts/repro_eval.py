"""Run the reproduction eval (slice 8 module 7b; method in DESIGN R4).

    uv run python debug_helper_scripts/repro_eval.py --build-set
    uv run python debug_helper_scripts/repro_eval.py --baseline            # all 40, verbatim
    uv run python debug_helper_scripts/repro_eval.py --label-sheet         # for the labeller
    uv run python debug_helper_scripts/repro_eval.py --split dev           # agent, then report
    uv run python debug_helper_scripts/repro_eval.py --split test          # ONCE, aggregate

Needs Docker (sandbox image), the database (issue texts from the slice 5
index) and Groq. Results are cached per issue, so a stopped run resumes.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import groq

from githubtriage import db
from githubtriage.config import settings
from githubtriage.evaluation.repro_eval import (
    AgentRecord,
    BaselineRecord,
    ReproLabel,
    SetItem,
    baseline_status,
    decision,
    score,
    select_set,
)
from githubtriage.logging_setup import configure_logging, redact
from githubtriage.models import SandboxRun
from githubtriage.nodes.repro import pick_snippet
from githubtriage.repro_agent import PROMPT_VERSION, reproduce
from githubtriage.repro_evidence import check_verdict
from githubtriage.sandbox import run_python

EVALS = Path("evals/pydantic")
SET_FILE = EVALS / "repro_set.jsonl"
BASELINE_FILE = EVALS / "repro_baseline.jsonl"
LABELS_FILE = EVALS / "repro_labels.jsonl"
TEST_LOG = EVALS / "repro_test_runs.jsonl"
SHEET = settings.data_dir / "eval" / "repro_label_sheet.md"
TOKENS_PER_MINUTE = 7000


def agent_file(split: str) -> Path:
    return EVALS / f"repro_agent_{split}.jsonl"


def read(path: Path, model) -> list:
    if not path.exists():
        return []
    return [
        model.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def issues(numbers: list[int]) -> dict[int, tuple[str, str]]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT number, title, body FROM issues WHERE repo = 'pydantic/pydantic' AND number = ANY(%s)",
            (numbers,),
        ).fetchall()
    return {n: (t, b or "") for n, t, b in rows}


def build_set() -> None:
    if SET_FILE.exists():
        sys.exit(f"{SET_FILE} exists: the set is frozen")
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT number, body, labels FROM issues WHERE repo = 'pydantic/pydantic' ORDER BY created_at DESC"
        ).fetchall()
    items = select_set(rows)
    for item in items:
        append(SET_FILE, item)
    print(
        f"froze {len(items)} issues: {sum(i.split == 'dev' for i in items)} dev / "
        f"{sum(i.split == 'test' for i in items)} test"
    )


def run_baseline(items: list[SetItem]) -> None:
    done = {r.number for r in read(BASELINE_FILE, BaselineRecord)}
    texts = issues([i.number for i in items])
    for item in items:
        if item.number in done:
            continue
        _, body = texts[item.number]
        result = run_python(pick_snippet(body))
        run = SandboxRun(
            run_id=result.run_id,
            code=pick_snippet(body),
            pydantic_version="2.14.4",
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_seconds=result.duration_seconds,
            timed_out=result.timed_out,
            truncated=result.truncated,
        )
        status = baseline_status(run, body)
        append(
            BASELINE_FILE,
            BaselineRecord(
                number=item.number, split=item.split, status=status, run=run
            ),
        )
        print(f"#{item.number} [{item.split}] baseline: {status}")


def label_sheet(items: list[SetItem]) -> None:
    """Issue text + the verbatim run, per issue — NO agent output exists yet."""
    texts = issues([i.number for i in items])
    base = {r.number: r for r in read(BASELINE_FILE, BaselineRecord)}
    parts = [
        "# Reproduction labels — does the reported behaviour happen on pydantic 2.14.4?\n"
    ]
    for item in sorted(items, key=lambda i: i.number):
        title, body = texts[item.number]
        run = base[item.number].run
        parts.append(
            f"\n---\n## #{item.number} ({item.split}) {title}\n\n### Issue\n{body[:4000]}\n\n"
            f"### Verbatim run (exit {run.exit_code})\n```\n{(run.stdout + chr(10) + run.stderr).strip()[:2500]}\n```\n"
        )
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {SHEET}")


def run_agent(items: list[SetItem], split: str) -> None:
    path = agent_file(split)
    done = {r.number for r in read(path, AgentRecord)}
    todo = [i for i in items if i.split == split and i.number not in done]
    texts = issues([i.number for i in todo])
    for item in todo:
        title, body = texts[item.number]
        started = time.monotonic()
        record = None
        # A per-minute rate limit retries the SAME issue after a wait (the
        # first dev run skipped it instead: #14041 went missing).
        for _ in range(3):
            try:
                attempt = reproduce(title, body)
                record = AgentRecord(
                    number=item.number, split=split, result=check_verdict(attempt, body)
                )
                break
            except groq.RateLimitError as e:
                if "per day" in str(e) or "TPD" in str(e) or "RPD" in str(e):
                    print("Daily Groq limit reached — progress saved; run again later.")
                    sys.exit(3)
                time.sleep(60)
            except Exception as e:  # noqa: BLE001 — recorded, like the graph node
                # Type + the start of the message (redacted): a bare type name
                # wasn't enough to tell two kinds of Groq 400 apart.
                detail = redact(str(e))[:300].replace("\n", " ")
                record = AgentRecord(
                    number=item.number,
                    split=split,
                    result=None,
                    error=f"{type(e).__name__}: {detail}",
                )
                break
        if record is None:
            print(f"#{item.number}: still rate limited after 3 tries; run again later.")
            sys.exit(3)
        append(path, record)
        tokens = (
            record.result.attempt.tokens
            if record.result and record.result.attempt
            else 0
        )
        status = record.result.status if record.result else f"error {record.error}"
        print(
            f"#{item.number} agent: {status} ({tokens} tokens, {time.monotonic() - started:.0f}s)"
        )
        # Pace under Groq's per-minute token limit.
        time.sleep(
            max(0, tokens / TOKENS_PER_MINUTE * 60 - (time.monotonic() - started))
        )


def report(split: str) -> dict:
    labels = {lab.number: lab.label for lab in read(LABELS_FILE, ReproLabel)}
    base = {
        r.number: r.status
        for r in read(BASELINE_FILE, BaselineRecord)
        if r.split == split
    }
    agent_records = read(agent_file(split), AgentRecord)
    agent = {
        r.number: (r.result.status if r.result else "inconclusive")
        for r in agent_records
    }
    b, a = score(base, labels), score(agent, labels)
    attempts = [
        r.result.attempt for r in agent_records if r.result and r.result.attempt
    ]
    summary = {
        "split": split,
        "prompt_version": PROMPT_VERSION,
        "labels": {
            k: sum(1 for n in base if labels.get(n) == k)
            for k in ("yes", "no", "unclear")
        },
        "baseline": vars(b)
        | {"coverage": round(b.coverage, 3), "accuracy": round(b.accuracy, 3)},
        "agent": vars(a)
        | {"coverage": round(a.coverage, 3), "accuracy": round(a.accuracy, 3)},
        "agent_errors": sum(1 for r in agent_records if r.error),
        "mean_runs": round(sum(len(x.runs) for x in attempts) / len(attempts), 2)
        if attempts
        else 0,
        "mean_tokens": round(sum(x.tokens for x in attempts) / len(attempts))
        if attempts
        else 0,
        "decision": decision(a, b),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    configure_logging(level="WARNING")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-set", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--label-sheet", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"])
    args = parser.parse_args()
    if args.build_set:
        build_set()
        return 0
    items = read(SET_FILE, SetItem)
    if args.baseline:
        run_baseline(items)
    if args.label_sheet:
        label_sheet(items)
    if args.split:
        if not LABELS_FILE.exists():
            sys.exit(
                "label first: no agent run before the labels exist (pre-registered)"
            )
        if args.split == "test" and TEST_LOG.exists():
            sys.exit("the test split was already run once")
        run_agent(items, args.split)
        summary = report(args.split)
        if args.split == "test":
            append_line = json.dumps({"at": datetime.now(UTC).isoformat(), **summary})
            TEST_LOG.write_text(append_line + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
