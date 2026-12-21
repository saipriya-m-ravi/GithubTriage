"""Answer key + scoring for docs retrieval (slice 6 module 3, DESIGN R5 D3).

Source of truth (silver, like duplicateOf): a `question` issue on which a
MAINTAINER replied with a link to the docs. The linked page is one right
answer — not the only one, so recall is a lower bound.

Who counts as a maintainer — measured 2026-12-21:
- GitHub's author_association is the commenter's status TODAY. The person who
  posted 82 of the docs links has left the team and now shows as CONTRIBUTOR;
  filtering on it gave 10 usable issues instead of 93.
- So: anyone on pydantic's own maintainer list (docs/plugins/people.yml) in any
  release v2.6.0..v2.14.4 (the file doesn't exist earlier — maintainers who left
  before v2.6 are missed), or MEMBER/OWNER/COLLABORATOR today.

Links are mapped to the pinned snapshot's pages: version prefix dropped
(latest/, dev/, 2.4/), old URLs followed through the docs' own redirect table
(mkdocs.yml redirect_maps: usage/models → concepts/models). An issue is USABLE
if at least one linked page is in the index. Every exclusion is counted.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import AwareDatetime, BaseModel

Split = Literal["dev", "test"]

# Union of the `maintainers:` lists in docs/plugins/people.yml at v2.6.0, v2.8.0,
# v2.10.0, v2.11.0, v2.12.0, v2.13.0, v2.14.4 (fetched 2026-12-21).
PEOPLE_YML_MAINTAINERS = frozenset(
    {
        "Kludex",
        "Viicos",
        "adriangb",
        "alexmojaki",
        "davidhewitt",
        "dmontagu",
        "hramezani",
        "samuelcolvin",
        "sydney-runkle",
    }
)
MAINTAINER_ASSOCIATIONS = frozenset({"MEMBER", "OWNER", "COLLABORATOR"})

DOCS_LINK = re.compile(r"https?://docs\.pydantic\.dev/([^\s)\]>\"'`]*)")
_VERSION = re.compile(r"^(latest|dev|\d+\.\d+)$")
_REDIRECT = re.compile(r"""['"]([^'"]+\.md)['"]\s*:\s*['"]([^'"]+)['"]""")


class DocsQuestion(BaseModel):
    repo: str
    number: int
    created_at: AwareDatetime
    gold_pages: list[str]  # linked pages in the index: "concepts/models"
    gold_sections: list[str]  # linked page#anchor, where the link had an anchor
    split: Split | None = None


def is_maintainer(comment: dict) -> bool:
    return (
        comment["user"] in PEOPLE_YML_MAINTAINERS
        or comment["assoc"] in MAINTAINER_ASSOCIATIONS
    )


def parse_redirects(mkdocs_yml: str) -> dict[str, str]:
    """{"usage/models.md": "concepts/models.md", ...} from redirect_maps.

    A regex, not a YAML parser: mkdocs.yml uses !!python/name tags that
    yaml.safe_load refuses, and only the quoted 'old.md': 'new.md' pairs matter.
    """
    start = mkdocs_yml.find("redirect_maps:")
    if start < 0:
        return {}
    return dict(_REDIRECT.findall(mkdocs_yml[start:]))


def normalize_link(
    path: str, redirects: dict[str, str]
) -> tuple[str, str | None] | None:
    """URL path after docs.pydantic.dev/ → (page, anchor) in the snapshot's
    terms, or None for links to other docs versions (v1: different docs)."""
    path = path.rstrip(".,;:!?")
    page_part, _, anchor = path.partition("#")
    parts = [p for p in page_part.split("/") if p]
    if parts and _VERSION.match(parts[0]):
        if parts[0][0].isdigit() and not parts[0].startswith("2."):
            return None  # 1.10/ etc.: the V1 docs, not this snapshot
        parts = parts[1:]
    page = "/".join(parts) or "index"
    if page.endswith(".html"):
        page = page.removesuffix(".html")
    target = redirects.get(f"{page}.md") or redirects.get(f"{page}/index.md")
    if target:
        target_page, _, target_anchor = target.partition("#")
        page = target_page.removesuffix(".md")
        anchor = target_anchor or anchor
    return page.removesuffix("/index") or "index", anchor or None


def resolve_page(page: str, indexed_pages: set[str]) -> str | None:
    """Our page name for a URL page ("integrations" → "integrations/index")."""
    for candidate in (page, f"{page}/index"):
        if candidate in indexed_pages:
            return candidate
    return None


def answer_key(
    repo: str,
    issues: Iterable[tuple[int, AwareDatetime, str]],  # number, created_at, state
    comments: dict[int, list[dict]],  # number -> [{user, assoc, body}]
    redirects: dict[str, str],
    indexed_pages: set[str],
) -> tuple[list[DocsQuestion], Counter]:
    questions, excluded = [], Counter()
    for number, created_at, state in sorted(issues):
        if state != "closed":
            excluded["still open"] += 1
            continue
        links = [
            m
            for c in comments.get(number, [])
            if is_maintainer(c)
            for m in DOCS_LINK.findall(c["body"] or "")
        ]
        if not links:
            excluded["no maintainer docs link"] += 1
            continue
        pages, sections, unresolved = [], [], []
        for link in links:
            normalized = normalize_link(link, redirects)
            if normalized is None:
                unresolved.append("other-version")
                continue
            page, anchor = normalized
            ours = resolve_page(page, indexed_pages)
            if ours is None:
                unresolved.append("api" if page.startswith("api/") else "other")
                continue
            if ours not in pages:
                pages.append(ours)
            if anchor and f"{ours}#{anchor}" not in sections:
                sections.append(f"{ours}#{anchor}")
        if not pages:
            if set(unresolved) == {"api"}:
                excluded["links only to API reference stubs (not indexed)"] += 1
            else:
                excluded["links only to pages not in the snapshot"] += 1
            continue
        questions.append(
            DocsQuestion(
                repo=repo,
                number=number,
                created_at=created_at,
                gold_pages=pages,
                gold_sections=sections,
            )
        )
    return questions, excluded


def _order(q: DocsQuestion) -> str:
    # Its own salt: never reuse another split's hash order.
    return hashlib.sha256(f"docs-retrieval:{q.repo}#{q.number}".encode()).hexdigest()


def with_splits(
    questions: list[DocsQuestion], previous: Iterable[DocsQuestion] = ()
) -> list[DocsQuestion]:
    """Frozen 50/50 split: known issues keep theirs; new ones are split among
    themselves in a fixed random order (an odd one out goes to test)."""
    known = {(q.repo, q.number): q.split for q in previous if q.split}
    kept, new = [], []
    for q in questions:
        split = known.get((q.repo, q.number))
        (kept if split else new).append(q.model_copy(update={"split": split}))
    new.sort(key=_order)
    half = len(new) // 2
    out = kept + [q.model_copy(update={"split": "dev"}) for q in new[:half]]
    out += [q.model_copy(update={"split": "test"}) for q in new[half:]]
    return sorted(out, key=lambda q: q.number)


# --- scoring ---


def section_of(source_id: str) -> str:
    """ "docs:concepts/models#x~2" → "concepts/models#x" (split pieces → their section)."""
    return source_id.removeprefix("docs:").split("~")[0]


def page_of(source_id: str) -> str:
    """ "docs:concepts/models#x~2" → "concepts/models"."""
    return section_of(source_id).split("#")[0]


def distinct(items: Sequence[str]) -> list[str]:
    """First occurrences, in order: split pieces of one section count once."""
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def first_rank(ranked: Sequence[str], gold: Iterable[str]) -> int | None:
    """1-based position of the first gold item in `ranked`, or None."""
    gold = set(gold)
    for i, item in enumerate(ranked, start=1):
        if item in gold:
            return i
    return None


def recall_at(ranks: Sequence[int | None], k: int) -> float | None:
    if not ranks:
        return None
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Sequence[int | None]) -> float | None:
    """Mean reciprocal rank: 1 for rank 1, 0.5 for rank 2, ..., 0 if absent."""
    if not ranks:
        return None
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def popularity_ranking(questions: Iterable[DocsQuestion]) -> list[str]:
    """Pages by how many issues link them: the 'always answer the same pages'
    baseline. Built from dev only (building it from test would leak)."""
    counts = Counter(p for q in questions for p in q.gold_pages)
    return [page for page, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
