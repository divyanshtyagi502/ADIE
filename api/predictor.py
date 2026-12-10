"""
predictor.py

Wraps the trained model for use by the API, and holds the rule-based
suggestion logic. Kept separate from main.py so the "ML decision" code
path is easy to point to and explain on its own.
"""
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
from feature_extractor import PlanFeatures  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "ml", "model.joblib")

# A query predicted to take longer than this is flagged as a risk.
# In a real system this would be workload-relative (e.g. a percentile
# of recent query times from pg_stat_statements) rather than a fixed
# constant -- called out here deliberately as a simplification.
RISK_THRESHOLD_MS = 25.0

_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict_time_ms(feats: PlanFeatures, template_id: str = "adhoc") -> tuple[float, dict]:
    bundle = _load()
    pipeline = bundle["pipeline"]
    categorical = bundle["categorical"]
    numeric = bundle["numeric"]

    row = feats.to_feature_dict()
    row["template_id"] = template_id
    X = pd.DataFrame([{k: row.get(k) for k in categorical + numeric}])
    pred = float(pipeline.predict(X)[0])
    return max(pred, 0.0), row


def make_suggestions(feats: PlanFeatures, predicted_time_ms: float) -> list[dict]:
    """Rule-based, explainable-on-its-own suggestions from plan structure.
    Deliberately simple (no black box) -- the ML model decides *risk*,
    these rules decide *what to tell the user about it*.
    """
    suggestions = []
    fd = feats.to_feature_dict()

    if predicted_time_ms > RISK_THRESHOLD_MS:
        suggestions.append({
            "severity": "high",
            "message": (
                f"Predicted execution time ({predicted_time_ms:.1f}ms) exceeds the "
                f"{RISK_THRESHOLD_MS:.0f}ms risk threshold for this workload."
            ),
        })

    if fd["n_seq_scan"] >= 1 and feats.plan_rows > 1000:
        suggestions.append({
            "severity": "warning",
            "message": (
                f"Sequential scan touching an estimated {feats.plan_rows} rows. "
                "Consider an index on the filtered column(s), or verify the "
                "predicate is actually selective enough to benefit from one."
            ),
        })

    if fd["n_nested_loop"] >= 2 and feats.plan_rows > 500:
        suggestions.append({
            "severity": "warning",
            "message": (
                "Multiple nested loop joins over a non-trivial estimated row count. "
                "Nested loops scale poorly as row counts grow -- check whether "
                "outdated statistics (run ANALYZE) are pushing the planner away "
                "from a hash/merge join, or add an index on the join key."
            ),
        })

    if feats.max_depth >= 5:
        suggestions.append({
            "severity": "info",
            "message": (
                f"Plan tree depth is {feats.max_depth}. Deeply nested plans are "
                "harder for the optimizer to cost accurately -- consider whether "
                "the query can be simplified or broken into a materialized step."
            ),
        })

    if not suggestions:
        suggestions.append({"severity": "info", "message": "No structural risk factors detected."})

    return suggestions
