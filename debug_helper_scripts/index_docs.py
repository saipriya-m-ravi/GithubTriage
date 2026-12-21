"""Build / refresh the docs index for grounded answers (needs the database).

    docker compose up -d
    uv run python debug_helper_scripts/index_docs.py
    uv run python debug_helper_scripts/index_docs.py --query "field validator runs before type check"

Downloads the pinned docs snapshot (one tarball, read in memory), chunks it,
embeds new or changed chunks locally, and makes the index exactly this
snapshot (chunks gone from it are deleted). Re-running re-embeds nothing that
is unchanged. --query then shows what a docs search returns. Read-only on GitHub.
"""

import argparse
import sys
import time

from githubtriage.config import settings
from githubtriage.db import connect, migrate
from githubtriage.docs_index import index_docs, search_docs
from githubtriage.docs_ingest import (
    DOCS_REF,
    DOCS_REPO,
    DOCS_SITE_URL,
    chunk_docs,
    read_docs,
)
from githubtriage.github_client import GitHubClient
from githubtriage.issue_index import EMBED_MODEL, FastEmbedder


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--query", help="after indexing, search the docs for this text")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    migrate()
    with GitHubClient(settings.github_token, settings.github_api_url) as gh:
        commit = gh.get_commit_sha(DOCS_REPO, DOCS_REF)
        pages = read_docs(gh.get_tarball(DOCS_REPO, DOCS_REF))
    chunks = chunk_docs(pages, site_url=DOCS_SITE_URL, commit=commit)
    print(f"{DOCS_REPO}@{DOCS_REF} ({commit[:12]}): {len(chunks)} chunks")

    print(f"loading {EMBED_MODEL} (downloaded on first use)…", flush=True)
    embedder = FastEmbedder()
    started = time.monotonic()
    with connect(autocommit=True) as conn:
        report = index_docs(conn, DOCS_REPO, chunks, embedder)
        stored = conn.execute(
            "SELECT count(*), array_agg(DISTINCT commit_sha) FROM doc_chunks"
            " WHERE repo = %s AND model = %s",
            (DOCS_REPO, embedder.model),
        ).fetchone()
        print(
            f"embedded {report.embedded}, unchanged {report.unchanged}, "
            f"deleted {report.deleted} in {time.monotonic() - started:.0f}s"
        )
        print(f"index for {DOCS_REPO}: {stored[0]} chunks, commits {stored[1]}")

        if args.query:
            print(f"\nquery: {args.query}")
            for hit in search_docs(
                conn, embedder, repo=DOCS_REPO, text=args.query, k=args.k
            ):
                print(
                    f"  {hit.distance:.3f}  {' > '.join(hit.headings)}\n         {hit.url}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
