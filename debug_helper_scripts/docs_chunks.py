"""Inspect how a project's docs are chunked (slice 6 module 1). Read-only.

    uv run python debug_helper_scripts/docs_chunks.py
    uv run python debug_helper_scripts/docs_chunks.py --show concepts/validators
    uv run python debug_helper_scripts/docs_chunks.py --check-anchors concepts/validators

Downloads the docs at the pinned release (one tarball, read in memory), prints
chunk statistics, and optionally one page's chunks, or compares our anchors
with the ids on the live rendered page (are our citation links real?).
"""

import argparse
import re
import statistics
import sys
from collections import Counter

import httpx

from githubtriage.config import settings
from githubtriage.docs_ingest import (
    DOCS_REF,
    DOCS_REPO,
    DOCS_SITE_URL,
    chunk_docs,
    included,
    read_docs,
)
from githubtriage.github_client import GitHubClient

REPO, REF, SITE_URL = DOCS_REPO, DOCS_REF, DOCS_SITE_URL  # pinned (DESIGN R5, D1)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", metavar="PAGE")
    parser.add_argument("--check-anchors", metavar="PAGE")
    args = parser.parse_args()

    with GitHubClient(settings.github_token, settings.github_api_url) as gh:
        commit = gh.get_commit_sha(REPO, REF)
        pages = read_docs(gh.get_tarball(REPO, REF))
    chunks = chunk_docs(pages, site_url=SITE_URL, commit=commit)

    kept = [p for p in pages if included(p)]
    sizes = [len(c.text) for c in chunks]
    ids = Counter(c.source_id for c in chunks)
    print(f"{REPO}@{REF} ({commit[:12]}): {len(pages)} pages, {len(kept)} included")
    print(
        f"{len(chunks)} chunks; chars: median {statistics.median(sizes):.0f}, "
        f"max {max(sizes)}, total {sum(sizes):,}"
    )
    print(f"over {2000} chars (one uncut code block): {sum(s > 2000 for s in sizes)}")
    print(f"duplicate source_ids: {[i for i, n in ids.items() if n > 1] or 'none'}")
    per_page = Counter(c.page for c in chunks)
    print(
        "pages with no chunk:",
        [p for p in kept if p.removesuffix(".md") not in per_page] or "none",
    )

    if args.show:
        for c in (c for c in chunks if c.page == args.show):
            print(
                f"\n--- {c.source_id}  ({len(c.text)} chars)\n    {' > '.join(c.headings)}\n    {c.url}"
            )
            print("    " + c.text[:300].replace("\n", "\n    "))

    if args.check_anchors:
        page_chunks = [c for c in chunks if c.page == args.check_anchors]
        html = httpx.get(
            page_chunks[0].url.split("#")[0], follow_redirects=True, timeout=30
        ).text
        live = set(re.findall(r'id="([^"]+)"', html))
        anchors = {c.url.split("#")[1] for c in page_chunks if "#" in c.url}
        missing = sorted(a for a in anchors if a not in live)
        print(
            f"\nanchors checked on the live page: {len(anchors)}, missing: {missing or 'none'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
