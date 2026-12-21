"""Slice 6 module 2: the docs index — what is embedded, snapshot replacement, search.

The index/search tests need a real database (GITHUBTRIAGE_DB_TESTS=1) and run
inside a transaction that is rolled back.
"""

import pytest
from test_issue_index import needs_db, rollback_conn  # noqa: F401 (fixture)

from githubtriage.docs_index import embed_text, index_docs, search_docs
from githubtriage.docs_ingest import DocChunk
from githubtriage.issue_index import EMBED_DIMS, EMBED_MAX_CHARS

REPO = "t/docs"
TOPICS = ["validators", "serialization", "config", "dataclasses"]


def chunk(name: str, text: str | None = None, *, commit: str = "c1") -> DocChunk:
    return DocChunk(
        source_id=f"docs:concepts/{name}",
        page=f"concepts/{name}",
        headings=["Concepts", name.capitalize()],
        url=f"https://docs.example.dev/concepts/{name}/",
        text=text or f"All about {name}.",
        commit=commit,
    )


class TopicEmbedder:
    """Fake: one direction per topic word found in the text (no model download)."""

    model = "fake-topics"

    def __init__(self):
        self.embedded: list[str] = []

    def embed(self, texts):
        self.embedded += texts
        vectors = []
        for t in texts:
            v = [0.01] * EMBED_DIMS  # never all-zero: cosine needs a length
            for i, topic in enumerate(TOPICS):
                if topic in t.lower():
                    v[i] = 1.0
            vectors.append(v)
        return vectors


# --- what gets embedded (no database) ---


def test_embed_text_puts_the_heading_path_first():
    assert embed_text(chunk("validators", "Use mode='before'.")) == (
        "Concepts > Validators\n\nUse mode='before'."
    )


def test_embed_text_is_capped_but_the_chunk_is_not():
    c = chunk("validators", "x" * 5000)
    assert len(embed_text(c)) == EMBED_MAX_CHARS
    assert len(c.text) == 5000  # the LLM later reads all of it


ISSUE = """### Initial Checks

- [X] I confirm that I'm using Pydantic V2

### Description

Pydantic does not parse numeric timedelta strings.

### Example Code

```Python
MyClass.model_validate({'t': '100'})
# Traceback (most recent call last):
#   File "/x/pydantic/main.py", line 504, in model_validate
#     return cls.__pydantic_validator__.validate_python(
# pydantic_core._pydantic_core.ValidationError: 1 validation error for MyClass
#     For further information visit https://errors.pydantic.dev/2.3/v/time_delta_parsing
```

### Python, Pydantic & OS Version

```Text
pydantic version: 2.3.0
```
"""


def test_cleaning_keeps_the_question_and_code_drops_boilerplate():
    from githubtriage.docs_index import clean_issue_body

    out = clean_issue_body(ISSUE)
    assert "numeric timedelta strings" in out
    assert "MyClass.model_validate({'t': '100'})" in out
    assert "ValidationError: 1 validation error" in out  # the error itself stays
    for gone in (
        "Initial Checks",
        "I confirm",
        "Traceback",
        "main.py",
        "validate_python(",  # the source line under a frame
        "further information",
        "pydantic version: 2.3.0",
    ):
        assert gone not in out


def test_question_query_starts_with_the_title_and_raw_mode_is_untouched():
    from githubtriage.docs_index import question_query

    assert question_query("Timedelta?", ISSUE).startswith(
        "Timedelta?\n\n### Description"
    )
    assert "Initial Checks" in question_query("T", ISSUE, clean=False)


def test_an_empty_snapshot_is_refused_before_touching_the_db():
    # A failed download must not "successfully" wipe the index.
    with pytest.raises(ValueError, match="refusing to empty"):
        index_docs(conn=None, repo=REPO, chunks=[], embedder=TopicEmbedder())


def test_duplicate_source_ids_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        index_docs(None, REPO, [chunk("config"), chunk("config")], TopicEmbedder())


# --- with a real database (opt-in) ---


def snapshot(*names, commit="c1"):
    return [chunk(n, commit=commit) for n in names]


@needs_db
def test_reindex_embeds_only_changes_and_deletes_what_is_gone(rollback_conn):  # noqa: F811
    e = TopicEmbedder()
    first = index_docs(rollback_conn, REPO, snapshot("validators", "config"), e)
    again = index_docs(rollback_conn, REPO, snapshot("validators", "config"), e)
    new = [chunk("validators", "Changed text about validators."), chunk("dataclasses")]
    changed = index_docs(rollback_conn, REPO, new, e)

    assert first.model_dump() == {"embedded": 2, "unchanged": 0, "deleted": 0}
    assert again.model_dump() == {"embedded": 0, "unchanged": 2, "deleted": 0}
    assert changed.model_dump() == {"embedded": 2, "unchanged": 0, "deleted": 1}
    ids = rollback_conn.execute(
        "SELECT source_id FROM doc_chunks WHERE repo = %s ORDER BY 1", (REPO,)
    ).fetchall()
    assert ids == [("docs:concepts/dataclasses",), ("docs:concepts/validators",)]


@needs_db
def test_same_text_new_commit_updates_metadata_without_re_embedding(rollback_conn):  # noqa: F811
    e = TopicEmbedder()
    index_docs(rollback_conn, REPO, snapshot("config", commit="old"), e)
    report = index_docs(rollback_conn, REPO, snapshot("config", commit="new"), e)
    assert report.embedded == 0
    commit = rollback_conn.execute(
        "SELECT commit_sha FROM doc_chunks WHERE repo = %s", (REPO,)
    ).fetchone()
    assert commit == ("new",)


@needs_db
def test_search_returns_the_nearest_chunks_of_this_repo_only(rollback_conn):  # noqa: F811
    e = TopicEmbedder()
    index_docs(
        rollback_conn, REPO, snapshot("validators", "serialization", "config"), e
    )
    index_docs(rollback_conn, "t/other", snapshot("validators"), e)

    hits = search_docs(
        rollback_conn, e, repo=REPO, text="my field validators run twice", k=2
    )
    assert hits[0].source_id == "docs:concepts/validators"
    assert hits[0].distance < hits[1].distance
    assert len(hits) == 2
    assert all(h.url.startswith("https://docs.example.dev/") for h in hits)
    assert {h.commit for h in hits} == {"c1"}


@needs_db
def test_keyword_ranking_uses_headings_and_text(rollback_conn):  # noqa: F811
    from githubtriage.docs_index import docs_ranked_lists

    e = TopicEmbedder()
    chunks = [
        chunk("timedelta", "Durations can be given as ISO 8601 strings."),
        chunk("config", "Settings for a model."),
    ]
    index_docs(rollback_conn, REPO, chunks, e)
    keyword, vector = docs_ranked_lists(
        rollback_conn, e, repo=REPO, text="timedelta parsing fails"
    )
    assert keyword == ["docs:concepts/timedelta"]  # matched via its heading
    assert set(vector) == {"docs:concepts/timedelta", "docs:concepts/config"}


@needs_db
def test_other_repos_are_untouched_by_a_reindex(rollback_conn):  # noqa: F811
    e = TopicEmbedder()
    index_docs(rollback_conn, "t/other", snapshot("config"), e)
    index_docs(rollback_conn, REPO, snapshot("validators"), e)
    left = rollback_conn.execute(
        "SELECT count(*) FROM doc_chunks WHERE repo = 't/other'"
    ).fetchone()
    assert left == (1,)
