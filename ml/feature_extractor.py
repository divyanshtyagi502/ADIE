"""
feature_extractor.py

Turns a Postgres EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) plan into a flat
feature vector, plus separately extracts the "ground truth" actual runtime
for use as a training label.

Design note:
The feature set is split into two groups on purpose:

  1. "Pre-execution" features -- everything the planner already knows
     before running the query: its own cost/row estimates, and the
     structural shape of the plan (which operators it chose, how deep
     the tree is, how many of each join/scan type appear). These are
     the ONLY features the model is allowed to train on, because in
     production we need a prediction *before* the query runs.

  2. "Post-execution" fields -- actual rows, actual time, buffer hits.
     These are only available after the query has already run. We use
     them purely as the training LABEL (or to compute a misestimation
     ratio for offline analysis) -- never as a model input, or the
     model would be cheating by seeing the answer.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

# Node types we count individually. Anything else falls into "other_node_count"
# so the feature vector has a fixed, known width regardless of plan shape.
TRACKED_NODE_TYPES = [
    "Seq Scan",
    "Index Scan",
    "Index Only Scan",
    "Bitmap Heap Scan",
    "Bitmap Index Scan",
    "Nested Loop",
    "Hash Join",
    "Merge Join",
    "Hash",
    "Sort",
    "Aggregate",
    "HashAggregate",
    "Limit",
    "Subquery Scan",
]


@dataclass
class PlanFeatures:
    # --- pre-execution (model inputs) ---
    root_node_type: str
    total_cost: float
    startup_cost: float
    plan_rows: int
    plan_width: int
    node_count: int
    max_depth: int
    node_type_counts: dict[str, int] = field(default_factory=dict)

    # --- post-execution (label / offline diagnostics only) ---
    actual_rows: int | None = None
    actual_total_time_ms: float | None = None
    execution_time_ms: float | None = None
    planning_time_ms: float | None = None
    shared_hit_blocks: int | None = None
    shared_read_blocks: int | None = None
    cardinality_misestimation_ratio: float | None = None

    def to_feature_dict(self) -> dict[str, Any]:
        """Only the pre-execution fields -- safe to feed to the model."""
        d = {
            "root_node_type": self.root_node_type,
            "total_cost": self.total_cost,
            "startup_cost": self.startup_cost,
            "plan_rows": self.plan_rows,
            "plan_width": self.plan_width,
            "node_count": self.node_count,
            "max_depth": self.max_depth,
        }
        for nt in TRACKED_NODE_TYPES:
            key = "n_" + nt.lower().replace(" ", "_")
            d[key] = self.node_type_counts.get(nt, 0)
        d["n_other_node_count"] = self.node_type_counts.get("__other__", 0)
        return d


def _walk(node: dict, depth: int, counts: dict[str, int]) -> int:
    """Recursively walk the plan tree. Returns max depth seen."""
    node_type = node.get("Node Type", "__other__")
    key = node_type if node_type in TRACKED_NODE_TYPES else "__other__"
    counts[key] = counts.get(key, 0) + 1

    max_depth = depth
    for child in node.get("Plans", []):
        child_depth = _walk(child, depth + 1, counts)
        max_depth = max(max_depth, child_depth)
    return max_depth


def extract_features(explain_json: list | dict) -> PlanFeatures:
    """
    explain_json: the parsed result of
      EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) <query>
    (psycopg2 returns this as a Python list with one dict, matching the
    JSON array Postgres emits).
    """
    top = explain_json[0] if isinstance(explain_json, list) else explain_json
    plan = top["Plan"]

    counts: dict[str, int] = {}
    node_count_holder = {"n": 0}

    def _count_all(node):
        node_count_holder["n"] += 1
        for c in node.get("Plans", []):
            _count_all(c)

    _count_all(plan)
    max_depth = _walk(plan, 0, counts)

    feats = PlanFeatures(
        root_node_type=plan.get("Node Type", "Unknown"),
        total_cost=plan.get("Total Cost", 0.0),
        startup_cost=plan.get("Startup Cost", 0.0),
        plan_rows=plan.get("Plan Rows", 0),
        plan_width=plan.get("Plan Width", 0),
        node_count=node_count_holder["n"],
        max_depth=max_depth,
        node_type_counts=counts,
    )

    # Post-execution fields -- only present if ANALYZE was used.
    if "Actual Rows" in plan:
        feats.actual_rows = plan.get("Actual Rows")
        feats.actual_total_time_ms = plan.get("Actual Total Time")
        est = max(feats.plan_rows, 1)
        act = max(feats.actual_rows, 1)
        feats.cardinality_misestimation_ratio = act / est

    if "Execution Time" in top:
        feats.execution_time_ms = top["Execution Time"]
    if "Planning Time" in top:
        feats.planning_time_ms = top["Planning Time"]

    if "Shared Hit Blocks" in plan:
        feats.shared_hit_blocks = plan.get("Shared Hit Blocks", 0)
        feats.shared_read_blocks = plan.get("Shared Read Blocks", 0)

    return feats


# --- Everything below is used by api/optimizer.py, not by the ML model ---
# The functions above build an aggregated, fixed-width feature vector for
# prediction. These walk the SAME plan tree but pull out something
# different: which specific (table, column) pairs are being filtered by a
# sequential scan, so that a real optimization action (creating an index)
# can be considered -- something the aggregated feature vector deliberately
# throws away detail on, since a fixed-width vector can't carry a variable
# number of column names.
import re

_COLUMN_CMP_RE = re.compile(r"\(?(?:\w+\.)?(\w+)\)?\s*(?:=|<>|!=|<=|>=|<|>|~~)", re.IGNORECASE)
_NOT_COLUMNS = {"AND", "OR", "NOT", "ANY", "ALL", "IS", "NULL", "TRUE", "FALSE"}


def _extract_filter_columns(filter_text: str) -> list[str]:
    if not filter_text:
        return []
    cols = []
    for m in _COLUMN_CMP_RE.finditer(filter_text):
        col = m.group(1)
        if col.upper() not in _NOT_COLUMNS and col not in cols:
            cols.append(col)
    return cols


def _walk_scan_candidates(node: dict, out: list[dict]):
    node_type = node.get("Node Type")
    if node_type in ("Seq Scan", "Bitmap Heap Scan") and node.get("Filter"):
        relation = node.get("Relation Name")
        for col in _extract_filter_columns(node.get("Filter", "")):
            out.append({
                "relation": relation,
                "column": col,
                "plan_rows": node.get("Plan Rows"),
                "node_type": node_type,
            })
    for child in node.get("Plans", []):
        _walk_scan_candidates(child, out)


def extract_scan_candidates(explain_json: list | dict) -> list[dict]:
    """Returns [{relation, column, plan_rows, node_type}, ...] for every
    sequential/bitmap scan node that has an unindexed-looking filter.
    Used by the optimizer to decide what MIGHT be worth indexing --
    selectivity/existing-index checks happen in optimizer.py, not here."""
    top = explain_json[0] if isinstance(explain_json, list) else explain_json
    plan = top["Plan"]
    out: list[dict] = []
    _walk_scan_candidates(plan, out)
    return out
