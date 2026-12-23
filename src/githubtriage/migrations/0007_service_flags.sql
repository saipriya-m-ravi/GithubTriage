-- Slice 7 module 11: the kill switch (and any later runtime switch).
-- In the database, not in .env: a setting needs every process restarted;
-- a row is seen by the worker, the service and the CLI within seconds.
-- Who flipped it, when and why are kept with it.
CREATE TABLE service_flags (
    name       text PRIMARY KEY,
    value      boolean NOT NULL,
    reason     text,
    updated_by text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
