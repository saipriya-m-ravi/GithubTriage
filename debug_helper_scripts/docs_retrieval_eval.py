"""Docs retrieval: build the answer key, then measure recall@k (slice 6 module 3).

    uv run python debug_helper_scripts/docs_retrieval_eval.py --build        # once
    uv run python debug_helper_scripts/docs_retrieval_eval.py --split dev
    uv run python debug_helper_scripts/docs_retrieval_eval.py --split dev --show-misses
    uv run python debug_helper_scripts/docs_retrieval_eval.py --split test   # once, logged

--build: comments of every `question` issue in the issue index (cached under
DATA_DIR/cache, fetched once, read-only), plus the pinned snapshot's redirect
table → evals/pydantic/docs_retrieval.jsonl (numbers + page names only —
committed). Frozen: refuses to overwrite without --force; keeps splits.

--split: searches the docs with each issue's title + body (what the bot sees;
never the comments — they hold the answer) and scores the distinct pages
returned against the pages the maintainer linked, next to the popularity
baseline (the dev split's most-linked pages). Criteria: DESIGN R5 module 3.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from githubtriage.config import settings
from githubtriage.db import connect
from githubtriage.docs_index import (
    docs_common_words,
    docs_ranked_lists,
    fuse_ids,
    question_query,
    search_docs,
)
from githubtriage.docs_ingest import (
    DOCS_REF,
    DOCS_REPO,
    DOCS_SITE_URL,
    chunk_docs,
    read_docs,
    read_root_file,
)
from githubtriage.evaluation.docs_retrieval import (
    DocsQuestion,
    answer_key,
    distinct,
    first_rank,
    mrr,
    page_of,
    parse_redirects,
    popularity_ranking,
    recall_at,
    section_of,
    with_splits,
)
from githubtriage.github_client import GitHubClient
from githubtriage.issue_index import FastEmbedder

EVALS = Path("evals/pydantic")
KEY = EVALS / "docs_retrieval.jsonl"
TEST_LOG = EVALS / "docs_retrieval_test_runs.jsonl"
SEARCH_DEPTH = 50  # chunks fetched (per list), then collapsed to distinct pages
MAX_DF = 0.05  # E2: R2's dev-tuned values, reused unchanged (DESIGN R5 module 3)
RRF_K = 60
KS = (1, 3, 5, 10)


def comments_cache() -> Path:
    return settings.data_dir / "cache" / "question_comments.jsonl"


def read_key() -> list[DocsQuestion]:
    if not KEY.exists():
        return []
    return [
        DocsQuestion.model_validate_json(x) for x in KEY.read_text("utf-8").splitlines()
    ]


def fetch_comments(gh, numbers: list[int]) -> dict[int, list[dict]]:
    """{number: [{user, assoc, body}]}, cached: each issue is fetched once."""
    path = comments_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = {}
    if path.exists():
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            cached[row["number"]] = row["comments"]
    todo = [n for n in numbers if n not in cached]
    with path.open("a", encoding="utf-8") as f:
        for i, n in enumerate(todo, 1):
            cached[n] = [
                {
                    "user": c["user"]["login"],
                    "assoc": c["author_association"],
                    "body": c["body"] or "",
                }
                for c in gh.list_comments(DOCS_REPO, n, complete=True)
            ]
            f.write(json.dumps({"number": n, "comments": cached[n]}) + "\n")
            if i % 50 == 0:
                print(f"  comments fetched {i}/{len(todo)}", flush=True)
    return cached


def build(force: bool) -> int:
    previous = read_key()
    if previous and not force:
        print(
            f"{KEY} exists: the answer key is frozen (--force to rebuild).",
            file=sys.stderr,
        )
        return 1
    with connect() as conn:
        issues = conn.execute(
            "SELECT number, created_at, state FROM issues"
            " WHERE repo = %s AND 'question' = ANY(labels)",
            (DOCS_REPO,),
        ).fetchall()
    with GitHubClient(settings.github_token, settings.github_api_url) as gh:
        commit = gh.get_commit_sha(DOCS_REPO, DOCS_REF)
        tarball = gh.get_tarball(DOCS_REPO, DOCS_REF)
        comments = fetch_comments(gh, [n for n, _, _ in issues])
    redirects = parse_redirects(read_root_file(tarball, "mkdocs.yml") or "")
    # The pages that are actually in the index: same chunking as index_docs.py.
    chunks = chunk_docs(read_docs(tarball), site_url=DOCS_SITE_URL, commit=commit)
    questions, excluded = answer_key(
        DOCS_REPO, issues, comments, redirects, {c.page for c in chunks}
    )
    questions = with_splits(questions, previous)
    KEY.write_text(
        "".join(q.model_dump_json() + "\n" for q in questions), encoding="utf-8"
    )
    splits = Counter(q.split for q in questions)
    print(
        f"{len(issues)} question issues, {len(redirects)} redirects → "
        f"{len(questions)} usable ({splits['dev']} dev / {splits['test']} test) → {KEY}"
    )
    for reason, n in excluded.most_common():
        print(f"  excluded {n:3}: {reason}")
    return 0


def evaluate(split: str, show_misses: bool, query: str, search: str) -> int:
    key = read_key()
    questions = [q for q in key if q.split == split]
    if not questions:
        print(f"no {split} questions — run --build first", file=sys.stderr)
        return 1
    popular = popularity_ranking(q for q in key if q.split == "dev")
    embedder = FastEmbedder()
    halves = ("keyword", "vector", "hybrid") if search == "hybrid" else ("vector",)
    page_ranks = {h: [] for h in halves}
    section_ranks, baseline_ranks, misses = [], [], []
    with connect() as conn:
        common = (
            docs_common_words(conn, DOCS_REPO, embedder.model, MAX_DF)
            if search == "hybrid"
            else []
        )
        for q in questions:
            title, body = conn.execute(
                "SELECT title, body FROM issues WHERE repo = %s AND number = %s",
                (q.repo, q.number),
            ).fetchone()
            text = question_query(title, body, clean=query == "clean")
            if search == "hybrid":
                keyword, vector = docs_ranked_lists(
                    conn, embedder, repo=DOCS_REPO, text=text, common=common
                )
                lists = {"keyword": keyword, "vector": vector}
                lists["hybrid"] = fuse_ids(keyword, vector, rrf_k=RRF_K)
            else:
                hits = search_docs(
                    conn, embedder, repo=DOCS_REPO, text=text, k=SEARCH_DEPTH
                )
                lists = {"vector": [h.source_id for h in hits]}
            for half, ids in lists.items():
                page_ranks[half].append(
                    first_rank(distinct([page_of(s) for s in ids]), q.gold_pages)
                )
            used = lists[search]  # the configuration under test
            pages = distinct([page_of(s) for s in used])
            rank = first_rank(pages, q.gold_pages)
            baseline_ranks.append(first_rank(popular, q.gold_pages))
            if q.gold_sections:
                sections = distinct([section_of(s) for s in used])
                section_ranks.append(first_rank(sections, q.gold_sections))
            if rank is None or rank > 5:
                misses.append((q, title, rank, pages[:5]))

    n = len(questions)
    print(
        f"\n=== {split}: {n} questions, query {query}, search {search} — "
        "page found among the top k DISTINCT pages ==="
    )
    if search == "hybrid":
        print(
            f"(keyword query leaves out {len(common)} words in > {MAX_DF:.0%} of chunks)"
        )
    print(f"{'':24}" + "".join(f"{f'@{k}':>8}" for k in KS) + f"{'MRR':>8}")
    rows = {f"{h} (pages)": page_ranks[h] for h in halves}
    rows["popularity baseline"] = baseline_ranks
    rows[f"{search} (sections, n={len(section_ranks)})"] = section_ranks
    results = {}
    for name, ranks in rows.items():
        r = {f"@{k}": recall_at(ranks, k) for k in KS} | {"mrr": mrr(ranks)}
        results[name] = r
        print(f"{name:24}" + "".join(f"{100 * v:7.1f}%" for v in r.values()))
    tested = page_ranks[search]
    print(
        f"(depth {SEARCH_DEPTH} per list; never found: {sum(r is None for r in tested)})"
    )
    at5 = results[f"{search} (pages)"]["@5"]
    gap = at5 - results["popularity baseline"]["@5"]
    verdict = at5 >= 0.60 and gap >= 0.15
    print(
        f"\npre-registered (DESIGN R5 module 3): recall@5 ≥ 60% and ≥ 15 points over "
        f"the baseline → {'PASS' if verdict else 'FAIL'} (gap {100 * gap:+.1f} points)"
    )

    if show_misses:
        print("\nmisses at @5 (dev only):")
        for q, title, rank, top in misses:
            print(f"  #{q.number} {title[:70]!r}  rank {rank}")
            print(f"      gold: {q.gold_pages}\n      got:  {top}")
    if split == "test":
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n": n,
            "query": query,
            "search": search,
            "results": results,
            "pass": verdict,
        }
        with TEST_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"\ntest run logged in {TEST_LOG}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument(
        "--query",
        choices=["raw", "clean"],
        default="raw",
        help="raw title+body, or cleaned (experiment E1)",
    )
    parser.add_argument(
        "--search",
        choices=["vector", "hybrid"],
        default="vector",
        help="vector only, or keyword + vector fused (experiment E2)",
    )
    args = parser.parse_args()
    if args.build:
        return build(args.force)
    if not args.split:
        parser.error("use --build or --split dev|test")
    if args.show_misses and args.split == "test":
        print("--show-misses is dev-only.", file=sys.stderr)
        return 1
    return evaluate(args.split, args.show_misses, args.query, args.search)


if __name__ == "__main__":
    sys.exit(main())
