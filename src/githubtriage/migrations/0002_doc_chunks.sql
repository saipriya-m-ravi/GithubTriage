-- 0002: the docs index for grounded answers (slice 6 module 2, DESIGN R5).
--
-- One row per docs chunk PER MODEL (same reason as issue_embeddings: vectors
-- from different models can't be compared). A re-index replaces a repo's
-- snapshot in one transaction — chunks that no longer exist are deleted, so
-- search can never return a section whose link would 404 (docs_index.py).

CREATE TABLE doc_chunks (
    repo        text        NOT NULL,  -- whose docs ("pydantic/pydantic")
    source_id   text        NOT NULL,  -- "docs:concepts/validators#field-validators"
    model       text        NOT NULL,
    page        text        NOT NULL,
    headings    text[]      NOT NULL,
    url         text        NOT NULL,  -- the only URLs an answer may link to (D4)
    text        text        NOT NULL,  -- the FULL chunk: what the LLM reads and quotes
    commit_sha  text        NOT NULL,  -- the docs snapshot it came from
    -- Hash of the exact text that was embedded (headings + text, capped):
    -- a re-index re-embeds only chunks whose embedded text changed.
    text_sha256 text        NOT NULL,
    embedding   vector(384) NOT NULL,
    indexed_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (repo, source_id, model)
);

CREATE INDEX doc_chunks_hnsw_idx
    ON doc_chunks USING hnsw (embedding vector_cosine_ops);
