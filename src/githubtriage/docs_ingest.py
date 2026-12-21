"""R5 docs ingestion (slice 6 module 1): a project's Markdown docs → chunks.

1. read_docs: the docs/*.md files of one tarball, read IN MEMORY. The archive
   comes from the internet, so it is never extracted to disk (no path
   traversal via names like ../../x) and only regular .md members are read.
2. chunk_page: one chunk per heading section, with the heading path kept for
   context; long sections split at paragraph breaks; code blocks never cut.

Every chunk carries a stable `source_id` ("docs:concepts/validators#field-
validators") and its public URL — what citations will be checked against.
"""

import io
import re
import tarfile
import unicodedata
from collections.abc import Iterable

from pydantic import BaseModel

# The pinned docs snapshot (DESIGN R5, D1): one release, read from its tarball;
# links point at the live site. Changing DOCS_REF means re-indexing and
# re-checking anchors (debug_helper_scripts/docs_chunks.py --check-anchors).
DOCS_REPO = "pydantic/pydantic"
DOCS_REF = "v2.14.4"
DOCS_SITE_URL = "https://docs.pydantic.dev/latest/"

# Pages that can't answer a usage question. api/ pages are mkdocstrings stubs
# ("::: pydantic.BaseModel"): the reference text lives in source docstrings,
# which we don't index (DESIGN R5, D2 — known limit).
EXCLUDED_PREFIXES = ("api/",)
# ...except api/ pages that ARE prose. Measured 2026-12-21 (slice 6 module 3):
# 35 of 36 api/ pages are stubs, but this one is the LARGEST prose page in the
# docs (71k chars: datetimes, enums, unions…), and maintainers link to it.
# Module 1 had excluded it — it checked what was kept, never what was dropped.
API_PROSE_PAGES = {"api/standard_library_types.md"}
EXCLUDED_PAGES = {
    "contributing.md",
    "enterprise-support.md",
    "pydantic_people.md",
    "help_with_pydantic.md",
    # In v2.14.4 but gone from the live site (404, checked 2026-12-20): a
    # citation would link to nothing. Re-check when the snapshot changes
    # (debug_helper_scripts/docs_chunks.py --check-anchors).
    "integrations/hypothesis.md",
}
MAX_CHUNK_CHARS = 2000  # a split target; one code block longer than this stays whole
MIN_CHUNK_CHARS = 80  # below this (after the heading) a section is just a signpost

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")  # [text][pydantic.Foo] -> text
_INLINE_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]*\)")  # [text](url) -> text
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_ANNOTATION = re.compile(r"\s*# \(\d+\)!")  # mkdocs code annotation markers
# attr_list: "## Class not fully defined {#class-not-fully-defined}" sets the
# anchor explicitly (pydantic's error pages) — the slug rule doesn't apply.
_EXPLICIT_ID = re.compile(r"\s*\{:?\s*#([\w-]+)[^}]*\}\s*$")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


class DocChunk(BaseModel):
    source_id: str  # "docs:<page>#<anchor>", unique within a snapshot
    page: str  # "concepts/validators"
    headings: list[str]  # ["Validators", "Field validators"]
    url: str  # public page URL + anchor
    text: str  # the section, cleaned; what the LLM reads and quotes
    commit: str  # the docs snapshot it came from


def read_docs(tarball: bytes, docs_dir: str = "docs") -> dict[str, str]:
    """{path relative to docs/: text} for every .md page in the tarball.

    GitHub tarballs have one top folder ("pydantic-pydantic-<sha>/"); it is
    skipped. Members that aren't regular files (links, devices) are ignored.
    """
    pages: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".md"):
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[1] != docs_dir or ".." in parts:
                continue
            relative = "/".join(parts[2:])
            data = tar.extractfile(member)  # a file object in memory, not on disk
            if data is not None:
                pages[relative] = data.read().decode("utf-8", errors="replace")
    return pages


def read_root_file(tarball: bytes, name: str) -> str | None:
    """One regular file at the repo root (e.g. "mkdocs.yml"), read in memory."""
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 2 and parts[1] == name:
                data = tar.extractfile(member)
                return data.read().decode("utf-8", errors="replace") if data else None
    return None


def included(path: str) -> bool:
    if path in API_PROSE_PAGES:
        return True
    return path not in EXCLUDED_PAGES and not path.startswith(EXCLUDED_PREFIXES)


def slugify(heading: str) -> str:
    """The anchor the LIVE docs site gives a heading, from its rendered text.

    Measured 2026-12-20 against every page: the site (now served from
    pydantic.dev/docs) uses GitHub-style slugs, not MkDocs' — punctuation
    removed, EACH space becomes "-" (not collapsed: "Patterns / regex" →
    "patterns--regex"), repeats get "-1", "-2" (see chunk_page)."""
    text = _HTML_TAG.sub("", heading)
    text = _INLINE_LINK.sub(r"\1", _REF_LINK.sub(r"\1", text)).replace("`", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"\s", "-", text)


def page_url(site_url: str, page: str) -> str:
    """docs/concepts/models.md → <site>/concepts/models/ (MkDocs directory URLs)."""
    if page == "index":
        return site_url
    page = page.removesuffix("/index")
    return f"{site_url}{page}/"


def split_heading(heading: str) -> tuple[str, str | None]:
    """("Class not fully defined", "class-not-fully-defined") for a heading with
    an explicit {#id}; (heading, None) otherwise."""
    m = _EXPLICIT_ID.search(heading)
    if not m:
        return heading, None
    return heading[: m.start()], m.group(1)


def _strip_html_outside_code(text: str) -> str:
    """HTML tags removed (their text kept) — but never inside code blocks,
    where `<` and `>` are code."""
    out, in_fence = [], False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        out.append(line if in_fence else _HTML_TAG.sub("", line))
    return "\n".join(out)


def clean(text: str) -> str:
    """Markup a reader doesn't need: comments, HTML tags, images, link
    targets, code annotation markers. Link TEXT stays; link URLs go (answers
    may only link to our own source URLs — D4)."""
    text = _COMMENT.sub("", text)
    text = _strip_html_outside_code(text)
    text = _IMAGE.sub("", text)
    text = _REF_LINK.sub(r"\1", text)
    text = _INLINE_LINK.sub(r"\1", text)
    text = _ANNOTATION.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)  # trailing spaces left by removed tags
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _sections(lines: list[str]) -> Iterable[tuple[int, str, list[str]]]:
    """(heading level, heading text, body lines); level 0 = text before the
    first heading. Lines inside code fences are never headings."""
    level, title, body, in_fence = 0, "", [], False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading:
            yield level, title, body
            level, title, body = len(heading.group(1)), heading.group(2), []
        else:
            body.append(line)
    yield level, title, body


def _blocks(lines: list[str]) -> list[str]:
    """Paragraph-sized pieces split at blank lines OUTSIDE code fences, so a
    code block is always one piece."""
    blocks, current, in_fence = [], [], False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _pack(blocks: list[str], limit: int) -> list[str]:
    """Greedy: consecutive blocks into pieces of at most `limit` chars (a
    single larger block becomes its own piece, uncut)."""
    pieces, current = [], ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if current and len(candidate) > limit:
            pieces.append(current)
            current = block
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def page_title(page: str, text: str) -> str:
    """The page's H1, or a title made from its file name. Fence-aware: a
    `# comment` inside a code example is not a title (found 2026-12-21 —
    pages without an H1 were titled with a code comment)."""
    for level, heading, _ in _sections(text.splitlines()):
        if level == 1:
            return clean(split_heading(heading)[0]).replace("`", "").strip()
    name = page.rsplit("/", 1)[-1]
    return name.replace("_", " ").replace("-", " ").capitalize()


def chunk_page(path: str, text: str, *, site_url: str, commit: str) -> list[DocChunk]:
    """One page → chunks. `path` is relative to docs/ (e.g. "concepts/models.md")."""
    page = path.removesuffix(".md")
    text = _FRONT_MATTER.sub("", text.replace("\r\n", "\n"))
    title = page_title(page, text)
    url = page_url(site_url, page)
    chunks: list[DocChunk] = []
    stack: list[tuple[int, str]] = []  # (level, heading) of the enclosing sections
    seen: dict[str, int] = {}  # repeated anchors are made unique: x, x-1, x-2
    for level, heading, body in _sections(text.splitlines()):
        anchor = ""  # level 0 (before any heading) and the H1 title: the page itself
        if level:
            heading, explicit = split_heading(heading)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            base = explicit or slugify(heading)
            n = seen.get(base, 0)
            seen[base] = n + 1
            if level > 1:
                anchor = base if n == 0 else f"{base}-{n}"
        headings = [title] + [clean(h).replace("`", "") for lv, h in stack if lv > 1]
        pieces = _pack(_blocks(clean("\n".join(body)).splitlines()), MAX_CHUNK_CHARS)
        for i, piece in enumerate(pieces):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            base_id = f"docs:{page}" + (f"#{anchor}" if anchor else "")
            chunks.append(
                DocChunk(
                    source_id=base_id if i == 0 else f"{base_id}~{i + 1}",
                    page=page,
                    headings=headings,
                    url=url + (f"#{anchor}" if anchor else ""),
                    text=piece,
                    commit=commit,
                )
            )
    return chunks


def chunk_docs(pages: dict[str, str], *, site_url: str, commit: str) -> list[DocChunk]:
    """All included pages → chunks, in path order (deterministic)."""
    chunks = []
    for path in sorted(pages):
        if included(path):
            chunks += chunk_page(path, pages[path], site_url=site_url, commit=commit)
    return chunks
