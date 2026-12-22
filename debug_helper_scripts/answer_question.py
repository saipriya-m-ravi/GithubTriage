"""Look at real R5 answers on DEV questions (slice 6 module 4). Not an eval:
module 6 measures; this is "read the real output" before building on it.

    uv run python debug_helper_scripts/answer_question.py            # first 3 dev
    uv run python debug_helper_scripts/answer_question.py --limit 5
    uv run python debug_helper_scripts/answer_question.py --number 9876

Dev only: reading test answers would turn test into something we tuned on.
Costs ~4-8k Groq tokens per question (two calls if the first fails checks).
"""

import argparse
import sys
import time

from langchain_core.callbacks import UsageMetadataCallbackHandler

from githubtriage.db import connect
from githubtriage.docs_ingest import DOCS_REPO
from githubtriage.evaluation.docs_retrieval import DocsQuestion, section_of
from githubtriage.nodes.answer import answer_question, find_doc_sources

KEY = "evals/pydantic/docs_retrieval.jsonl"


def dev_questions() -> list[DocsQuestion]:
    with open(KEY, encoding="utf-8") as f:
        qs = [DocsQuestion.model_validate_json(line) for line in f]
    return [q for q in qs if q.split == "dev"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--number", type=int)
    args = parser.parse_args()

    questions = dev_questions()
    if args.number is not None:
        questions = [q for q in questions if q.number == args.number]
        if not questions:
            print(f"#{args.number} is not a dev question", file=sys.stderr)
            return 2
    for q in questions[: args.limit]:
        with connect() as conn:
            title, body = conn.execute(
                "SELECT title, body FROM issues WHERE repo = %s AND number = %s",
                (DOCS_REPO, q.number),
            ).fetchone()
        sources = find_doc_sources(DOCS_REPO, title, body or "")
        usage = UsageMetadataCallbackHandler()
        started = time.monotonic()
        result = answer_question(title, body or "", sources, callbacks=[usage])
        totals = list(usage.usage_metadata.values())
        tokens = sum(u.get("total_tokens", 0) for u in totals)

        print(f"\n=== #{q.number}: {title}")
        print(f"gold pages: {', '.join(q.gold_pages)}")
        for s in sources:
            mark = "*" if section_of(s.source_id).split("#")[0] in q.gold_pages else " "
            print(f" {mark}[{s.number}] {' > '.join(s.headings)}  ({s.distance:.3f})")
        print(
            f"status: {result.status}, attempts {result.attempts}, "
            f"{tokens} tokens, {time.monotonic() - started:.1f}s"
        )
        for p in result.problems:
            print(f"  problem: {p}")
        if result.answer:
            for i, p in enumerate(result.answer.points, start=1):
                print(f"  {i}. {p.text} [{p.source}]")
                print(f'     quote: "{p.quote}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
