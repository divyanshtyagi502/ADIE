"""
train_model.py

Trains a model that predicts a query's ACTUAL execution time from
PRE-EXECUTION plan features (Postgres's own cost/row estimates + plan
structure). This is the core ML piece of ADIE.

Two models are trained for comparison:
  1. Baseline: linear regression using ONLY Postgres's `total_cost`.
     This mimics what you get if you just trust the optimizer's cost
     estimate as a proxy for real time -- which is exactly the
     assumption that breaks down under changing workloads.
  2. ADIE model: gradient boosting using the full structural feature
     set (cost, rows, node counts, join/scan mix, template fingerprint).

Comparing the two is the whole point: it's the quantified answer to
"why not just use Postgres's cost estimate directly?"

Usage:
    python scripts/train_model.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "ml", "dataset.csv")
MODEL_PATH = os.path.join(HERE, "..", "ml", "model.joblib")

CATEGORICAL = ["root_node_type", "template_id"]
# Every pre-execution feature the model is allowed to see.
NUMERIC = [
    "total_cost", "startup_cost", "plan_rows", "plan_width",
    "node_count", "max_depth",
    "n_seq_scan", "n_index_scan", "n_index_only_scan",
    "n_bitmap_heap_scan", "n_bitmap_index_scan",
    "n_nested_loop", "n_hash_join", "n_merge_join", "n_hash",
    "n_sort", "n_aggregate", "n_hashaggregate", "n_limit",
    "n_subquery_scan", "n_other_node_count",
]
TARGET = "actual_execution_time_ms"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=[TARGET])
    return df


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("model", model)])


def main():
    df = load_data()
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Baseline: total_cost only, linear ---
    baseline = LinearRegression()
    baseline.fit(X_train[["total_cost"]], y_train)
    base_pred = baseline.predict(X_test[["total_cost"]])

    # --- ADIE model: full structural feature set, gradient boosting ---
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    adie_pred = pipe.predict(X_test)

    def report(name, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        print(f"{name:>28s}  MAE={mae:7.2f}ms  RMSE={rmse:7.2f}ms  R2={r2:.3f}")

    print("\n--- Model comparison (held-out test set) ---")
    report("Baseline (cost-only linear)", y_test, base_pred)
    report("ADIE (structural GBM)", y_test, adie_pred)

    # Feature importances (post one-hot, so map back to readable names)
    ohe = pipe.named_steps["pre"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL))
    all_names = cat_names + NUMERIC
    importances = pipe.named_steps["model"].feature_importances_
    top = sorted(zip(all_names, importances), key=lambda t: -t[1])[:12]

    print("\n--- Top feature importances (ADIE model) ---")
    for name, imp in top:
        print(f"  {name:<30s} {imp:.3f}")

    joblib.dump(
        {"pipeline": pipe, "categorical": CATEGORICAL, "numeric": NUMERIC},
        MODEL_PATH,
    )
    print(f"\nSaved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
