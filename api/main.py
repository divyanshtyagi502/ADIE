"""
main.py -- ADIE API

Endpoints:
  POST /analyze   Runs EXPLAIN ANALYZE (executes the query), returns actual +
                   estimated plan stats. Logs a labeled observation immediately
                   since ground-truth timing is available.
  POST /predict    Runs EXPLAIN ONLY (does NOT execute the query), returns the
                   model's predicted execution time and a risk flag. Safe to
                   call before running an expensive query.
  POST /suggest    Same as /predict, plus rule-based remediation suggestions.
  POST /feedback   Attaches a later-known actual execution time to a prior
                   /predict observation -- closes the adaptive feedback loop.
  GET  /history    Workload summary pulled from pg_stat_statements.
  GET  /health     Liveness check.

Run with:
    uvicorn api.main:app --reload --port 8000
"""
import json
import os
import re
import sys

# Make sibling modules (db, predictor, ...) and ../ml importable no matter
# whether uvicorn is started from the project root or from inside api/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml"))

import psycopg2  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

import optimizer  # noqa: E402
from db import get_connection, get_readonly_connection  # noqa: E402
from feature_extractor import extract_features  # noqa: E402
from predictor import predict_time_ms, make_suggestions, RISK_THRESHOLD_MS  # noqa: E402
from schemas import (  # noqa: E402
    QueryIn, AnalyzeOut, PredictOut, SuggestOut, FeedbackIn, HistoryRow, OptimizeOut,
)

_EXPLAIN_PREFIX_RE = re.compile(r"^\s*EXPLAIN\s*\([^)]*\)\s*", re.IGNORECASE)


def _strip_explain_prefix(query: str) -> str:
    """pg_stat_statements logs our EXPLAIN-wrapped queries verbatim;
    strip the wrapper for a readable history view (the wrapper itself
    is an implementation detail of how ADIE captures plans, not
    something a user of /history needs to see)."""
    return _EXPLAIN_PREFIX_RE.sub("", query)


app = FastAPI(title="ADIE API", version="0.1.0")


def _guard_select_only(sql: str) -> str:
    """Validate user-submitted SQL and return the cleaned statement.

    Layer 1 (this function): exactly ONE statement, and it must start with
    SELECT. A single trailing semicolon is tolerated and stripped. The
    multi-statement check matters: without it, "SELECT 1; DROP TABLE x"
    passes a plain starts-with-select test and the DROP really executes
    (this was a real bug in an earlier version, found by testing).
    Known limitation: a semicolon inside a string literal is also rejected.

    Layer 2 (db.get_readonly_connection): even if something slipped past
    this check, the transaction is READ ONLY, so PostgreSQL itself refuses
    writes. Layer 2 is what makes layer 1 a convenience rather than the
    only line of defense."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if ";" in cleaned:
        raise HTTPException(400, "Only a single SQL statement is allowed.")
    if not cleaned.lower().startswith("select"):
        raise HTTPException(400, "Only SELECT queries are allowed.")
    return cleaned


def _explain(sql: str, analyze: bool):
    prefix = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " if analyze else "EXPLAIN (FORMAT JSON) "
    conn = get_readonly_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(prefix + sql)
            return cur.fetchone()[0]
    except psycopg2.Error as exc:
        # Syntax errors, unknown tables, timeouts, and writes refused by the
        # READ ONLY transaction all land here: the caller's SQL is the
        # problem, so report it as a 400 with PostgreSQL's own message.
        raise HTTPException(400, f"Database rejected the query: {str(exc).splitlines()[0]}")
    finally:
        conn.rollback()  # ends the READ ONLY transaction; nothing to commit
        conn.close()


def _log_observation(sql, template_id, features, predicted_time_ms, actual_time_ms, risk_flag):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO query_observations
                    (sql_text, template_id, features, predicted_time_ms, actual_time_ms, risk_flag)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (sql, template_id, json.dumps(features), predicted_time_ms, actual_time_ms, risk_flag),
            )
            obs_id = cur.fetchone()[0]
        conn.commit()
        return obs_id
    finally:
        conn.close()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeOut)
def analyze(body: QueryIn):
    sql = _guard_select_only(body.sql)
    plan_json = _explain(sql, analyze=True)
    feats = extract_features(plan_json)

    _log_observation(
        sql=sql,
        template_id=None,
        features=feats.to_feature_dict(),
        predicted_time_ms=None,
        actual_time_ms=feats.execution_time_ms,
        risk_flag=None,
    )

    return AnalyzeOut(
        features=feats.to_feature_dict(),
        actual_execution_time_ms=feats.execution_time_ms,
        planning_time_ms=feats.planning_time_ms,
        cardinality_misestimation_ratio=feats.cardinality_misestimation_ratio,
    )


@app.post("/predict", response_model=PredictOut)
def predict(body: QueryIn):
    sql = _guard_select_only(body.sql)
    plan_json = _explain(sql, analyze=False)
    feats = extract_features(plan_json)

    predicted_ms, feature_row = predict_time_ms(feats)
    risk = predicted_ms > RISK_THRESHOLD_MS

    obs_id = _log_observation(
        sql=sql,
        template_id=None,
        features=feats.to_feature_dict(),
        predicted_time_ms=predicted_ms,
        actual_time_ms=None,
        risk_flag=risk,
    )

    return PredictOut(
        features=feats.to_feature_dict(),
        predicted_time_ms=round(predicted_ms, 3),
        risk_flag=risk,
        observation_id=obs_id,
    )


@app.post("/suggest", response_model=SuggestOut)
def suggest(body: QueryIn):
    sql = _guard_select_only(body.sql)
    plan_json = _explain(sql, analyze=False)
    feats = extract_features(plan_json)

    predicted_ms, _ = predict_time_ms(feats)
    risk = predicted_ms > RISK_THRESHOLD_MS
    suggestions = make_suggestions(feats, predicted_ms)

    obs_id = _log_observation(
        sql=sql,
        template_id=None,
        features=feats.to_feature_dict(),
        predicted_time_ms=predicted_ms,
        actual_time_ms=None,
        risk_flag=risk,
    )

    return SuggestOut(
        predicted_time_ms=round(predicted_ms, 3),
        risk_flag=risk,
        observation_id=obs_id,
        suggestions=suggestions,
    )


@app.post("/feedback")
def feedback(body: FeedbackIn):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE query_observations SET actual_time_ms = %s WHERE id = %s RETURNING id",
                (body.actual_time_ms, body.observation_id),
            )
            row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    if not row:
        raise HTTPException(404, "observation_id not found")
    return {"status": "updated", "observation_id": row[0]}


@app.get("/history", response_model=list[HistoryRow])
def history(limit: int = 10):
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT query, calls, mean_exec_time, total_exec_time
                FROM pg_stat_statements
                WHERE (query ILIKE 'SELECT%%' OR query ILIKE 'EXPLAIN%%')
                  AND query ILIKE '%%FROM%%'
                  AND query NOT ILIKE '%%pg_stat_statements%%'
                  AND query NOT ILIKE '%%FOR KEY SHARE%%'  -- FK-check noise from bulk loads
                ORDER BY total_exec_time DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    return [
        HistoryRow(query=_strip_explain_prefix(r[0]), calls=r[1], mean_exec_time_ms=r[2], total_exec_time_ms=r[3])
        for r in rows
    ]


@app.post("/optimize", response_model=OptimizeOut)
def optimize_endpoint(body: QueryIn):
    """The one endpoint that actually changes the database: measures a
    fair baseline, applies an index if (and only if) the filter is
    selective enough to benefit from one, then re-measures to prove it."""
    sql = _guard_select_only(body.sql)
    try:
        result = optimizer.optimize(sql)
    except psycopg2.Error as exc:
        raise HTTPException(400, f"Database rejected the query: {str(exc).splitlines()[0]}")
    return OptimizeOut(**result)


@app.post("/optimize/reset")
def optimize_reset():
    """Drops every index ADIE has created, so the before/after demo can
    be rerun from a clean slate."""
    dropped = optimizer.reset_adie_indexes()
    return {"dropped_indexes": dropped}
