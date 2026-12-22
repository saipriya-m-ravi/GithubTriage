-- Slice 7 module 4: the job queue table, which is also the dedupe record.
--
-- Accepting a delivery = inserting its job. Both happen in ONE statement
-- (INSERT ... ON CONFLICT DO NOTHING), so there is no moment where a delivery
-- is marked "seen" but its job doesn't exist yet — a crash between two
-- separate steps would make GitHub's redelivery look like a duplicate and the
-- issue would never be triaged.
--
-- Two unique keys, two kinds of repeat:
--   delivery_id                    the same delivery sent again (retry, redeliver,
--                                  or a replayed captured request)
--   (repo, issue_number, event, action)  the same real event under another
--                                  delivery id — an issue is opened only once
-- The worker columns (status, attempts, ...) are used from module 5.

CREATE TABLE webhook_jobs (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    delivery_id     text NOT NULL UNIQUE,
    event           text NOT NULL,
    action          text NOT NULL,
    repo            text NOT NULL CHECK (repo = lower(repo)),
    issue_number    integer NOT NULL CHECK (issue_number > 0),
    installation_id bigint,
    sender_login    text NOT NULL,
    status          text NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts        integer NOT NULL DEFAULT 0,
    received_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (repo, issue_number, event, action)
);

-- The worker's question: "oldest queued job?" — a small partial index.
CREATE INDEX webhook_jobs_queued ON webhook_jobs (received_at) WHERE status = 'queued';
