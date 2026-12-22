-- Slice 7 module 5: what the worker needs to claim, retry and recover jobs.
--
-- run_after     a queued job waits until then (retry backoff, rate limits)
-- locked_until  the claim's lease: a 'running' job past it belongs to a worker
--               that died, and goes back to the queue
-- thread_id     the triage run the job produced (to find its draft)
-- last_error    the exception TYPE only — messages can contain issue text

ALTER TABLE webhook_jobs
    ADD COLUMN run_after    timestamptz NOT NULL DEFAULT now(),
    ADD COLUMN locked_until timestamptz,
    ADD COLUMN started_at   timestamptz,
    ADD COLUMN finished_at  timestamptz,
    ADD COLUMN thread_id    text,
    ADD COLUMN last_error   text;

-- The worker now asks "oldest queued job that may run now?".
DROP INDEX webhook_jobs_queued;
CREATE INDEX webhook_jobs_runnable ON webhook_jobs (run_after) WHERE status = 'queued';
-- The reaper asks "running jobs whose lease ran out?".
CREATE INDEX webhook_jobs_leases ON webhook_jobs (locked_until) WHERE status = 'running';
