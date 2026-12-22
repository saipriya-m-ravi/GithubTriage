"""Answer quality with an LLM judge (slice 6 module 6, DESIGN R5 — pre-registered).

    uv run python debug_helper_scripts/answer_eval.py --split dev            # all phases
    uv run python debug_helper_scripts/answer_eval.py --split dev --phase report
    uv run python debug_helper_scripts/answer_eval.py --split dev --label-sheet
    uv run python debug_helper_scripts/answer_eval.py --split test           # once, logged

Phases (each resumes: questions already done are skipped):
  answers  run the answer node as built → evals/pydantic/docs_answers_<split>.jsonl
  judge    one judge call per answered / not-covered question
           → evals/pydantic/docs_answer_judgements_<split>.jsonl
  report   the pre-registered numbers + judge agreement with hand labels
           (evals/pydantic/docs_answer_labels.jsonl). Test: aggregate only,
           appended to docs_answer_test_runs.jsonl.

Groq limits on this account: 8k tokens/minute and 100 requests/day per model.
Calls are paced; a daily-limit error stops cleanly (exit 3) — run again later.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import groq
from langchain_core.callbacks import UsageMetadataCallbackHandler

from githubtriage.config import settings
from githubtriage.db import connect
from githubtriage.docs_ingest import DOCS_REPO
from githubtriage.evaluation.answer_judge import (
    AnswerRecord,
    HandLabel,
    JudgementRecord,
    agreement,
    decision,
    judge,
    summarize,
)
from githubtriage.evaluation.docs_retrieval import DocsQuestion, page_of
from githubtriage.nodes.answer import PROMPT_VERSION, answer_question, find_doc_sources

EVALS = Path("evals/pydantic")
KEY = EVALS / "docs_retrieval.jsonl"
LABELS = EVALS / "docs_answer_labels.jsonl"
TEST_LOG = EVALS / "docs_answer_test_runs.jsonl"
TOKENS_PER_MINUTE = 7000  # under the 8k limit, with margin
LABEL_ITEMS = 20
EXIT_DAILY_LIMIT = 3


class DailyLimit(Exception):
    pass


def answers_path(split: str) -> Path:
    return EVALS / f"docs_answers_{split}.jsonl"


def judgements_path(split: str) -> Path:
    return EVALS / f"docs_answer_judgements_{split}.jsonl"


def read_jsonl(path: Path, model):
    if not path.exists():
        return []
    return [model.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]


def append_jsonl(path: Path, record) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def questions(split: str) -> list[DocsQuestion]:
    return [q for q in read_jsonl(KEY, DocsQuestion) if q.split == split]


def issue_text(number: int) -> tuple[str, str]:
    with connect() as conn:
        title, body = conn.execute(
            "SELECT title, body FROM issues WHERE repo = %s AND number = %s",
            (DOCS_REPO, number),
        ).fetchone()
    return title, body or ""


def tokens_of(usage: UsageMetadataCallbackHandler) -> int:
    return sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values())


def paced_call(fn):
    """Run fn(usage) and wait long enough to stay under the tokens/minute limit.
    A daily-limit error → DailyLimit; a per-minute one → wait and retry once."""
    for attempt in (1, 2):
        usage = UsageMetadataCallbackHandler()
        started = time.monotonic()
        try:
            result = fn(usage)
        except groq.RateLimitError as e:
            text = str(e).lower()
            if "per day" in text or "(tpd)" in text or "(rpd)" in text:
                raise DailyLimit(str(e)) from None
            if attempt == 2:
                raise
            print("  per-minute limit: waiting 60 s", flush=True)
            time.sleep(60)
            continue
        tokens = tokens_of(usage)
        wait = tokens / TOKENS_PER_MINUTE * 60 - (time.monotonic() - started)
        if wait > 0:
            time.sleep(wait)
        return result, tokens
    raise AssertionError("unreachable")


def run_answers(split: str) -> None:
    path = answers_path(split)
    done = {a.number for a in read_jsonl(path, AnswerRecord)}
    todo = [q for q in questions(split) if q.number not in done]
    print(f"answers: {len(done)} done, {len(todo)} to go ({PROMPT_VERSION})")
    for q in todo:
        title, body = issue_text(q.number)
        sources = find_doc_sources(DOCS_REPO, title, body)
        gold_in_sources = any(page_of(s.source_id) in q.gold_pages for s in sources)
        base = {
            "repo": DOCS_REPO,
            "number": q.number,
            "split": split,
            "gold_pages": q.gold_pages,
            "gold_in_sources": gold_in_sources,
        }
        try:
            result, tokens = paced_call(
                lambda usage, t=title, b=body, s=sources: answer_question(
                    t, b, s, callbacks=[usage]
                )
            )
        except (DailyLimit, groq.RateLimitError):
            raise  # stop: limits are about the account, not this question
        except Exception as e:  # noqa: BLE001 (counted, like the graph node)
            # What the node would do in the graph: an error, no answer. Counted.
            append_jsonl(
                path,
                AnswerRecord(result=None, tokens=0, error=type(e).__name__, **base),
            )
            print(f"  #{q.number}: ERROR {type(e).__name__}: {str(e)[:200]}")
            continue
        append_jsonl(path, AnswerRecord(result=result, tokens=tokens, **base))
        print(
            f"  #{q.number}: {result.status} ({result.attempts} call(s), {tokens} tokens)"
        )


def run_judge(split: str) -> None:
    answers = read_jsonl(answers_path(split), AnswerRecord)
    path = judgements_path(split)
    done = {j.number for j in read_jsonl(path, JudgementRecord)}
    todo = [
        a
        for a in answers
        if a.number not in done
        and a.result is not None
        and a.result.status in ("answered", "not_covered")
    ]
    print(f"judge: {len(done)} done, {len(todo)} to go ({settings.judge_model})")
    for a in todo:
        title, body = issue_text(a.number)
        try:
            record, tokens = paced_call(
                lambda usage, r=a, t=title, b=body: judge(
                    r, t, b, judge_model=settings.judge_model, callbacks=[usage]
                )
            )
        except (DailyLimit, groq.RateLimitError):
            raise
        except Exception as e:  # noqa: BLE001 (counted, like the graph node)
            record = JudgementRecord(
                repo=a.repo,
                number=a.number,
                split=a.split,
                kind="answer" if a.result.status == "answered" else "coverage",
                judge_model=settings.judge_model,
                error=f"{type(e).__name__}: {str(e)[:200]}",
            )
            tokens = 0
        record = record.model_copy(update={"tokens": tokens})
        append_jsonl(path, record)
        flag = f" — judge error: {record.error}" if record.error else ""
        print(f"  #{a.number}: {record.kind} ({tokens} tokens){flag}")


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def report(split: str) -> int:
    answers = read_jsonl(answers_path(split), AnswerRecord)
    judgements = read_jsonl(judgements_path(split), JudgementRecord)
    expected = len(questions(split))
    if len(answers) < expected:
        print(f"only {len(answers)} of {expected} answered: run the phases first")
        return 1
    s = summarize(answers, judgements)
    labels = [lab for lab in read_jsonl(LABELS, HandLabel)]
    agree, compared = agreement(labels, judgements) if split == "dev" else (0, 0)
    print(
        f"\n{split}: {s['questions']} questions, prompt {PROMPT_VERSION}, judge {settings.judge_model}"
    )
    print(f"status: {s['status']}  (retried: {s['retried']})")
    print(f"gold page among the 5 sources: {s['gold_in_sources']}/{s['questions']}")
    print(f"points: {s['points']}  verdicts: {s['verdicts']}")
    print(f"POINT SUPPORT RATE: {pct(s['support_rate'])}  (pre-registered bar: 80%)")
    print(f"addresses the question: {s['addresses_question']}")
    print(
        f"refusals judged: {s['refusals_judged']}  correct: {pct(s['correct_refusal_rate'])}"
    )
    print(f"judge errors: {s['judge_errors']}  mean answer tokens: {s['mean_tokens']}")
    if split == "dev":
        provisional = any(lab.labeller.startswith("claude") for lab in labels)
        mark = (
            " (PROVISIONAL: labels not yet confirmed by a human)" if provisional else ""
        )
        rate = pct(agree / compared) if compared else "n/a"
        print(f"judge agreement with hand labels: {agree}/{compared} = {rate}{mark}")
        print(decision(s["support_rate"], agree, compared))
    else:
        entry = {
            "at": datetime.now(UTC).isoformat(),
            "prompt_version": PROMPT_VERSION,
            "judge_model": settings.judge_model,
            **s,
        }
        with TEST_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"logged to {TEST_LOG}")
    return 0


def label_sheet() -> int:
    """LABEL_ITEMS dev items for hand labelling, in a fixed random order, with
    everything a labeller needs and NOT the judge's verdict (blind)."""
    answers = read_jsonl(answers_path("dev"), AnswerRecord)
    items = []
    for a in answers:
        r = a.result
        if r is None:
            continue  # the node raised: nothing to label
        if r.status == "answered":
            by_number = {s.number: s for s in r.sources}
            for i, p in enumerate(r.answer.points, start=1):
                items.append((a, f"point {i}", p, by_number[p.source]))
        elif r.status == "not_covered":
            items.append((a, "refusal", None, None))

    def order(item):
        return hashlib.sha256(
            f"answer-labels:{item[0].number}:{item[1]}".encode()
        ).hexdigest()

    for a, item, p, s in sorted(items, key=order)[:LABEL_ITEMS]:
        title, body = issue_text(a.number)
        print(f"\n######## #{a.number} {item}\nQUESTION: {title}\n{body[:1500]}")
        if p is not None:
            print(
                f"\nPOINT: {p.text}\nQUOTE: {p.quote}\nSOURCE [{s.number}] {' > '.join(s.headings)}:\n{s.text}"
            )
        else:
            for src in a.result.sources:
                print(
                    f"\nSOURCE [{src.number}] {' > '.join(src.headings)}:\n{src.text}"
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument(
        "--phase", choices=["all", "answers", "judge", "report"], default="all"
    )
    parser.add_argument(
        "--label-sheet", action="store_true", help="dev items to label by hand"
    )
    args = parser.parse_args()
    if args.label_sheet:
        if args.split != "dev":
            print("hand labels come from dev only", file=sys.stderr)
            return 2
        return label_sheet()
    if args.split == "test" and args.phase in ("all", "report") and TEST_LOG.exists():
        print(
            f"test already reported once ({TEST_LOG}); not repeating", file=sys.stderr
        )
        return 2
    try:
        if args.phase in ("all", "answers"):
            run_answers(args.split)
        if args.phase in ("all", "judge"):
            run_judge(args.split)
    except DailyLimit as e:
        print(f"\nDaily Groq limit reached — progress saved; run again later.\n{e}")
        return EXIT_DAILY_LIMIT
    if args.phase in ("all", "report"):
        return report(args.split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
