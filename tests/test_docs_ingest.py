"""Slice 6 module 1: docs ingestion — safe tarball reading and chunking."""

import io
import tarfile

import pytest

from githubtriage.docs_ingest import (
    MAX_CHUNK_CHARS,
    chunk_docs,
    chunk_page,
    clean,
    included,
    page_url,
    read_docs,
    slugify,
    split_heading,
)

SITE = "https://docs.example.dev/latest/"
FILLER = (  # > MIN_CHUNK_CHARS, so a section holding it is kept
    "This sentence is here so the section is long enough to be kept as a chunk "
    "and not dropped as a signpost. "
)


def tarball(files: dict[str, str], symlinks: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return buf.getvalue()


def chunks_of(text: str, path: str = "concepts/demo.md"):
    return chunk_page(path, text, site_url=SITE, commit="abc123")


# --- reading the tarball ---


def test_reads_only_docs_markdown_under_the_top_folder():
    tb = tarball(
        {
            "org-repo-sha/docs/index.md": "home",
            "org-repo-sha/docs/concepts/models.md": "models",
            "org-repo-sha/docs/img/logo.png": "png",
            "org-repo-sha/README.md": "not docs",
            "org-repo-sha/src/docs/x.md": "not the docs folder",
        }
    )
    assert read_docs(tb) == {"index.md": "home", "concepts/models.md": "models"}


def test_never_follows_traversal_or_links():
    tb = tarball(
        {"org-repo-sha/docs/../../etc/evil.md": "x"},
        symlinks={"org-repo-sha/docs/link.md": "/etc/passwd"},
    )
    assert read_docs(tb) == {}


def test_nothing_is_written_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    read_docs(tarball({"org-repo-sha/docs/a.md": "a"}))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "path, keep",
    [
        ("concepts/models.md", True),
        ("api/base_model.md", False),
        ("api/standard_library_types.md", True),  # the one api/ page that is prose
        ("contributing.md", False),
        ("integrations/hypothesis.md", False),
    ],
)
def test_included(path, keep):
    assert included(path) is keep


# --- anchors and URLs ---


@pytest.mark.parametrize(
    "heading, slug",
    [
        ("Field validators", "field-validators"),
        ("Patterns / regex on strings", "patterns--regex-on-strings"),
        ("Extension — validating arguments", "extension--validating-arguments"),
        ("Customizing with `__get_core__`", "customizing-with-__get_core__"),
        ('Title <a name="x"></a>', "title"),
        ("Using [links](../x.md) here", "using-links-here"),
    ],
)
def test_slugify_matches_live_site_rule(heading, slug):
    assert slugify(heading) == slug


def test_explicit_heading_id_wins():
    assert split_heading("Class not fully defined {#class-not-fully-defined}") == (
        "Class not fully defined",
        "class-not-fully-defined",
    )
    assert split_heading("Plain heading") == ("Plain heading", None)


@pytest.mark.parametrize(
    "page, url",
    [
        ("index", SITE),
        ("concepts/models", SITE + "concepts/models/"),
        ("integrations/index", SITE + "integrations/"),
    ],
)
def test_page_url(page, url):
    assert page_url(SITE, page) == url


# --- chunking ---


def test_one_chunk_per_section_with_heading_path_and_ids():
    text = f"Intro. {FILLER}\n\n## Field validators\n\n{FILLER}\n\n### The annotated pattern\n\n{FILLER}"
    chunks = chunks_of(text)
    assert [c.source_id for c in chunks] == [
        "docs:concepts/demo",
        "docs:concepts/demo#field-validators",
        "docs:concepts/demo#the-annotated-pattern",
    ]
    assert chunks[2].headings == ["Demo", "Field validators", "The annotated pattern"]
    assert chunks[1].url == SITE + "concepts/demo/#field-validators"
    assert all(c.commit == "abc123" for c in chunks)


def test_hash_lines_inside_code_are_not_headings():
    text = f"## Example\n\n{FILLER}\n\n```python\nprint(m)\n#> name='x'\n# not a heading\n```\n"
    chunks = chunks_of(text)
    assert len(chunks) == 1
    assert "#> name='x'" in chunks[0].text


def test_repeated_headings_get_numbered_anchors():
    text = "\n\n".join(f"#### Validation\n\n{FILLER}" for _ in range(3))
    assert [c.url.split("#")[1] for c in chunks_of(text)] == [
        "validation",
        "validation-1",
        "validation-2",
    ]


def test_explicit_ids_are_used_and_not_shown_in_headings():
    chunks = chunks_of(f"## Class not defined {{#class-not-fully-defined}}\n\n{FILLER}")
    assert chunks[0].url.endswith("#class-not-fully-defined")
    assert chunks[0].headings[-1] == "Class not defined"


def test_long_section_split_at_paragraphs_with_unique_ids():
    paragraphs = "\n\n".join(FILLER * 5 for _ in range(12))  # ~4.5k chars per 12 paras
    chunks = chunks_of(f"## Big\n\n{paragraphs}")
    assert len(chunks) > 1
    assert [c.source_id for c in chunks][:2] == [
        "docs:concepts/demo#big",
        "docs:concepts/demo#big~2",
    ]
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert len({c.url for c in chunks}) == 1  # all link to the same section


def test_a_code_block_is_never_cut_even_when_too_long():
    code = "```python\n" + "\n\nx = 1  # line\n" * 300 + "```"  # blank lines inside
    chunks = chunks_of(f"## Code\n\n{FILLER}\n\n{code}")
    holding = [c for c in chunks if "```python" in c.text]
    assert len(holding) == 1 and holding[0].text.rstrip().endswith("```")


def test_signpost_sections_are_dropped():
    chunks = chunks_of(f"## Parent\n\nSee below.\n\n### Child\n\n{FILLER}")
    assert [c.headings[-1] for c in chunks] == ["Child"]


def test_front_matter_and_title_line():
    text = f"---\ndescription: x\n---\n# Models page\n\n{FILLER}\n\n## Sub\n\n{FILLER}"
    chunks = chunks_of(text)
    assert chunks[0].source_id == "docs:concepts/demo"  # the H1 is the page itself
    assert chunks[1].headings == ["Models page", "Sub"]
    assert "description:" not in chunks[0].text


def test_a_code_comment_is_never_the_page_title():
    # A page with no H1: the title comes from the file name, not from the
    # first "# ..." line, which here is a comment inside a code example.
    text = f"## Usage\n\n{FILLER}\n\n```python\n# this works, though\nx = 1\n```"
    chunks = chunks_of(text, path="errors/usage_errors.md")
    assert chunks[0].headings == ["Usage errors", "Usage"]


def test_clean_keeps_link_text_drops_targets_html_and_annotations():
    text = (
        "Use [BaseModel][pydantic.BaseModel] or [the docs](https://evil.example/x).\n"
        '<div class="grid">Card text</div> ![logo](img.png)\n'
        "<!-- hidden -->\n```python\nx: list[int] = []  # (1)!\nif a < b > c: pass\n```"
    )
    out = clean(text)
    assert "Use BaseModel or the docs." in out
    assert "https://evil.example" not in out and "img.png" not in out
    assert "Card text" in out and "<div" not in out and "hidden" not in out
    assert "# (1)!" not in out
    assert "if a < b > c: pass" in out  # code untouched


def test_chunk_docs_skips_excluded_pages_and_is_ordered():
    pages = {
        "z.md": f"## Z\n\n{FILLER}",
        "a.md": f"## A\n\n{FILLER}",
        "api/x.md": f"## X\n\n{FILLER}",
    }
    ids = [c.source_id for c in chunk_docs(pages, site_url=SITE, commit="c")]
    assert ids == ["docs:a#a", "docs:z#z"]
