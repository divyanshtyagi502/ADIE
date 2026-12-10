-- Stores every query ADIE analyzes, plus its outcome once known.
-- This table is what "adaptive" actually means in this project: it's
-- the accumulating dataset that scripts/retrain_model.py trains on,
-- so the model improves as it observes more of the real workload
-- instead of staying fixed at whatever it learned offline once.

CREATE TABLE IF NOT EXISTS query_observations (
    id                  SERIAL PRIMARY KEY,
    sql_text            TEXT NOT NULL,
    template_id         TEXT,                 -- NULL for ad-hoc queries submitted via the API
    features            JSONB NOT NULL,       -- the pre-execution feature dict
    predicted_time_ms    DOUBLE PRECISION,
    actual_time_ms       DOUBLE PRECISION,     -- filled in later via /feedback, or immediately by /analyze
    risk_flag           BOOLEAN,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_observations_created_at ON query_observations(created_at);
