"""The docs index for grounded answers (slice 6 module 2, DESIGN R5).

Docs chunks (docs_ingest.py) -> `doc_chunks` rows with a local embedding, and
search over them. Same embedder and pgvector set-up as the issue index; three
differences:

1. What is embedded is the heading path + the chunk ("Validators > Field
   validators" says what a "use mode='before'" paragraph is ABOUT), capped at
   what the model reads. The LLM later gets the full, uncapped chunk text.
2. A docs snapshot replaces the previous one as a whole. index_docs upserts the
   current chunks and deletes the repo's chunks that are not in the new set,
   in ONE transaction: search never sees half an old and half a new snapshot,
   and never returns a section that no longer exists (its link would 404).
3. No time-travel filter: one pinned snapshot (DESIGN R5, D1). Every row keeps
   its commit, so an answer can be traced to the docs it was built from.

Search is vector-only (decision D4): keyword search lost in R2. If the module 3
retrieval eval shows misses on exact names (model_validator, error codes),
hybrid search gets its own pre-registered experiment.
"""

from collections.abc import Sequence

from pgvector.psycopg import register_vector
from pydantic import BaseModel

from githubtriage.docs_ingest import DocChunk
from githubtriage.issue_index import EMBED_DIMS, EMBED_MAX_CHARS, Embedder, text_hash
from githubtriage.repo_names import validate_repo

SEARCH_K = 5


class DocsIndexReport(BaseModel):
    embedded: int = 0  # new chunks, or chunks whose embedded text changed
    unchanged: int = 0  # same embedded text: kept vector, metadata refreshed
    deleted: int = 0  # in the index but gone from this snapshot


class DocHit(DocChunk):
    distance: float  # cosine distance to the query: 0 = same direction, 2 = opposite


def embed_text(chunk: DocChunk) -> str:
    """Heading path, then the chunk, cut to what the model reads (D2)."""
    return f"{' > '.join(chunk.headings)}\n\n{chunk.text}".strip()[:EMBED_MAX_CHARS]


def index_docs(
    conn, repo: str, chunks: Sequence[DocChunk], embedder: Embedder
) -> DocsIndexReport:
    """Make the index for `repo` exactly this snapshot (D3).

    Embedding is slow (minutes), so it happens BEFORE the write transaction:
    read the stored hashes, embed only what changed, then upsert + delete in
    one short transaction. Needs autocommit=True for that transaction to be a
    real commit (as index_issues); inside an outer transaction it is a savepoint.
    """
    repo = validate_repo(repo)
    if not chunks:
        # An empty snapshot (a failed download, a wrong docs_dir) would delete
        # the whole index. Refuse instead of "successfully" wiping it.
        raise ValueError(f"no chunks for {repo}: refusing to empty its docs index")
    ids = [c.source_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source_ids in the snapshot")

    register_vector(conn)
    stored = dict(
        conn.execute(
            "SELECT source_id, text_sha256 FROM doc_chunks WHERE repo = %s AND model = %s",
            (repo, embedder.model),
        ).fetchall()
    )
    todo, same = [], []
    for chunk in chunks:
        text = embed_text(chunk)
        digest = text_hash(text)
        (same if stored.get(chunk.source_id) == digest else todo).append(
            (chunk, text, digest)
        )
    vectors = embedder.embed([text for _, text, _ in todo]) if todo else []
    for vector in vectors:
        if len(vector) != EMBED_DIMS:
            raise ValueError(
                f"{embedder.model} gave {len(vector)} dims, schema has {EMBED_DIMS}"
            )

    report = DocsIndexReport(embedded=len(todo), unchanged=len(same))
    with conn.transaction():
        for (chunk, _, digest), vector in zip(todo, vectors, strict=True):
            conn.execute(
                UPSERT_CHUNK,
                _row(repo, chunk, embedder.model, digest) | {"vector": vector},
            )
        for chunk, _, digest in same:
            # The vector is still right; the URL, commit, or the text PAST the
            # embedding cap (not in the hash) may not be — so all are refreshed.
            conn.execute(UPDATE_METADATA, _row(repo, chunk, embedder.model, digest))
        report.deleted = conn.execute(
            "DELETE FROM doc_chunks WHERE repo = %s AND model = %s"
            " AND NOT (source_id = ANY(%s))",
            (repo, embedder.model, ids),
        ).rowcount
    return report


def search_docs(
    conn, embedder: Embedder, *, repo: str, text: str, k: int = SEARCH_K
) -> list[DocHit]:
    """The k chunks of `repo`'s docs nearest to `text`, nearest first (D4)."""
    register_vector(conn)
    vector = embedder.embed([text[:EMBED_MAX_CHARS]])[0]
    rows = conn.execute(
        SEARCH_SQL,
        {
            "repo": validate_repo(repo),
            "model": embedder.model,
            "vector": vector,
            "k": k,
        },
    ).fetchall()
    return [
        DocHit(
            source_id=r[0],
            page=r[1],
            headings=r[2],
            url=r[3],
            text=r[4],
            commit=r[5],
            distance=r[6],
        )
        for r in rows
    ]


def _row(repo: str, chunk: DocChunk, model: str, digest: str) -> dict:
    return {
        "repo": repo,
        "source_id": chunk.source_id,
        "model": model,
        "page": chunk.page,
        "headings": chunk.headings,
        "url": chunk.url,
        "text": chunk.text,
        "commit": chunk.commit,
        "digest": digest,
    }


# All values are passed as parameters — never formatted into the SQL.
UPSERT_CHUNK = """
INSERT INTO doc_chunks (repo, source_id, model, page, headings, url, text,
                        commit_sha, text_sha256, embedding)
VALUES (%(repo)s, %(source_id)s, %(model)s, %(page)s, %(headings)s, %(url)s,
        %(text)s, %(commit)s, %(digest)s, %(vector)s)
ON CONFLICT (repo, source_id, model) DO UPDATE SET
    page = EXCLUDED.page, headings = EXCLUDED.headings, url = EXCLUDED.url,
    text = EXCLUDED.text, commit_sha = EXCLUDED.commit_sha,
    text_sha256 = EXCLUDED.text_sha256, embedding = EXCLUDED.embedding,
    indexed_at = now()
"""

UPDATE_METADATA = """
UPDATE doc_chunks SET
    page = %(page)s, headings = %(headings)s, url = %(url)s, text = %(text)s,
    commit_sha = %(commit)s, indexed_at = now()
WHERE repo = %(repo)s AND source_id = %(source_id)s AND model = %(model)s
  AND text_sha256 = %(digest)s
"""

SEARCH_SQL = """
SELECT source_id, page, headings, url, text, commit_sha,
       embedding <=> %(vector)s::vector AS distance
FROM doc_chunks
WHERE repo = %(repo)s AND model = %(model)s
ORDER BY embedding <=> %(vector)s::vector
LIMIT %(k)s
"""
