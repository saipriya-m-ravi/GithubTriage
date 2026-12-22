-- Slice 7 module 8: the public demo's daily budget, in the database.
-- In memory it would reset on every restart and differ per instance; here it
-- is one counter per UTC day for all instances, and taking a slot is a single
-- atomic statement (see demo.take_daily_slot).
CREATE TABLE demo_usage (
    day  date PRIMARY KEY,
    runs integer NOT NULL CHECK (runs >= 0)
);
