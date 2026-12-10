"""
optimizer.py

This is the part of ADIE that actually changes the database, rather than
just describing what's wrong. Given a SELECT, it:

  1. Measures baseline actual execution time (EXPLAIN ANALYZE).
  2. Finds sequential/bitmap scans with a filter that has no matching index.
  3. For each candidate, checks whether the filter is SELECTIVE ENOUGH to be
     worth an index -- an index scan isn't automatically faster than a
     sequential scan; on a low-selectivity filter (e.g. keeps 40% of rows)
     the random I/O of an index scan can lose to a cheap sequential scan.
     This is why ADIE doesn't just index every filtered column.
  4. Applies CREATE INDEX CONCURRENTLY for the ones that clear the bar.
  5. Re-measures actual execution time and reports the before/after.

CONCURRENTLY matters here: a plain CREATE INDEX takes a lock that blocks
writes to the table for the duration of the build. CONCURRENTLY avoids
that at the cost of taking longer and requiring it run outside a
transaction block -- which is why this module forces autocommit=True
rather than using the same read-only, transactional connection pattern
as the rest of the API.
"""
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml"))

from db import get_connection, get_readonly_connection
from feature_extractor import extract_features, extract_scan_candidates

# Only index a filter that keeps fewer than this fraction of the table's
# rows. Above this, a sequential scan is often genuinely competitive or
# faster, so "just add an index" would be bad advice, not optimization.
SELECTIVITY_THRESHOLD = 0.15

# Don't bother indexing tiny tables -- a sequential scan over a few
# hundred rows is already effectively instant.
MIN_TABLE_ROWS = 1000


def _table_row_estimate(cur, relation: str) -> float:
    cur.execute("SELECT reltuples FROM pg_class WHERE relname = %s", (relation,))
    row = cur.fetchone()
    return float(row[0]) if row and row[0] and row[0] > 0 else 0.0


def _existing_index_columns(cur, relation: str) -> set:
    cur.execute(
        """
        SELECT a.attname
        FROM pg_index i
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
        JOIN pg_class t ON t.oid = i.indrelid
        WHERE t.relname = %s
        """,
        (relation,),
    )
    return {r[0] for r in cur.fetchall()}


def _run_explain(cur, sql: str, analyze: bool):
    prefix = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " if analyze else "EXPLAIN (FORMAT JSON) "
    cur.execute(prefix + sql)
    return cur.fetchone()[0]


def _measure(cur, sql: str, runs: int = 3):
    """Runs EXPLAIN ANALYZE (runs + 1) times and returns (median_ms, last_plan_json).

    The first run is discarded as a cache warm-up. Without this, a
    query's first execution can look dramatically slower than later ones
    purely because its pages aren't yet in shared_buffers/OS cache --
    that's a caching effect, not evidence anything was optimized. Taking
    the median of several warm runs (rather than a single one) also
    smooths out normal timing jitter from background system load."""
    plan_json = None
    times = []
    for i in range(runs + 1):
        plan_json = _run_explain(cur, sql, analyze=True)
        top = plan_json[0] if isinstance(plan_json, list) else plan_json
        t = top.get("Execution Time")
        if i == 0:
            continue  # warm-up -- discard
        times.append(t)
    return statistics.median(times), plan_json


def optimize(sql: str) -> dict:
    """Measure -> decide -> (maybe) create an index -> re-measure.

    Two connections on purpose:
      * ro  : READ ONLY. Every run of the user's query happens here, so a
              hostile query can't write even if it got past main.py's guard.
      * rw  : autocommit, used ONLY for CREATE INDEX CONCURRENTLY, which
              cannot run inside a transaction block. No user SQL runs here."""
    ro = get_readonly_connection()
    rw = get_connection()
    rw.autocommit = True
    try:
        with ro.cursor() as cur:
            before_time_ms, before_json = _measure(cur, sql)
            before_feats = extract_features(before_json)
            candidates = extract_scan_candidates(before_json)

            considered = []
            applied = []
            for c in candidates:
                relation, column = c["relation"], c["column"]
                if not relation:
                    continue

                total_rows = _table_row_estimate(cur, relation)
                selectivity = (c["plan_rows"] / total_rows) if total_rows else None
                existing_cols = _existing_index_columns(cur, relation)

                will_apply = False
                if total_rows < MIN_TABLE_ROWS:
                    reason = f"'{relation}' has only ~{int(total_rows)} rows -- not worth indexing"
                elif column in existing_cols:
                    reason = f"'{relation}.{column}' is already indexed"
                elif selectivity is None:
                    reason = "could not estimate selectivity"
                elif selectivity > SELECTIVITY_THRESHOLD:
                    reason = (
                        f"filter keeps ~{selectivity:.1%} of rows -- not selective "
                        f"enough for an index to reliably beat a sequential scan"
                    )
                else:
                    will_apply = True
                    reason = f"filter keeps ~{selectivity:.1%} of rows -- selective enough to benefit from an index"

                if will_apply:
                    idx_name = f"adie_idx_{relation}_{column}"
                    try:
                        with rw.cursor() as wcur:
                            wcur.execute(
                                f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{idx_name}" '
                                f'ON "{relation}" ("{column}")'
                            )
                        applied.append(idx_name)
                    except Exception as exc:  # e.g. regex picked a non-column token
                        will_apply = False
                        reason = f"index creation failed ({type(exc).__name__}); skipped"

                considered.append({
                    "relation": relation,
                    "column": column,
                    "selectivity": selectivity,
                    "reason": reason,
                    "applied": will_apply,
                })

            ro.rollback()  # fresh transaction so the after-run sees any new index
            after_time_ms, after_json = _measure(cur, sql)
            after_feats = extract_features(after_json)

        speedup = None
        if before_time_ms and after_time_ms:
            speedup = before_time_ms / max(after_time_ms, 0.001)

        return {
            "actual_time_before_ms": before_time_ms,
            "actual_time_after_ms": after_time_ms,
            "speedup_factor": speedup,
            "root_node_before": before_feats.root_node_type,
            "root_node_after": after_feats.root_node_type,
            "indexes_applied": applied,
            "candidates_considered": considered,
        }
    finally:
        ro.rollback()
        ro.close()
        rw.close()


def reset_adie_indexes() -> list:
    """Drops every index ADIE has created (name prefix adie_idx_), so the
    before/after demo can be rerun from a clean slate."""
    conn = get_connection()
    conn.autocommit = True
    dropped = []
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT indexname FROM pg_indexes WHERE indexname LIKE 'adie_idx_%'")
            names = [r[0] for r in cur.fetchall()]
            for name in names:
                cur.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{name}"')
                dropped.append(name)
    finally:
        conn.close()
    return dropped
