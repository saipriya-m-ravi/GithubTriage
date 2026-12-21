-- 0003: keyword search over the docs index (slice 6 module 3, experiment E2).
--
-- The heading path is stored as text because a generated column must be
-- immutable and array_to_string(headings, ...) is not (Postgres refuses it).
-- Headings weigh more than body text ('A' > 'B'), like titles in `issues`.

ALTER TABLE doc_chunks ADD COLUMN heading_path text NOT NULL DEFAULT '';
UPDATE doc_chunks SET heading_path = array_to_string(headings, ' > ');

ALTER TABLE doc_chunks ADD COLUMN search tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', heading_path), 'A')
    || setweight(to_tsvector('english', text), 'B')
) STORED;

CREATE INDEX doc_chunks_search_idx ON doc_chunks USING gin (search);
