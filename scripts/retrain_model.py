"""
retrain_model.py

Pulls every observation from query_observations that now has a known
actual_time_ms (populated either directly by /analyze, or later via
/feedback), combines it with the original offline dataset, and retrains
the model. This is the mechanism that makes ADIE "adaptive": each time
this runs, the model has seen more of the real, current workload --
not just the fixed offline sample it started from.

Usage:
    python scripts/retrain_model.py
"""
import json
import os
import sys

import pandas as pd
import psycopg2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
from train_model import CATEGORICAL, NUMERIC, TARGET, build_pipeline  # noqa: E402
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import joblib

HERE = os.path.dirname(__file__)
DATASET_PATH = os.path.join(HERE, "..", "ml", "dataset.csv")
MODEL_PATH = os.path.join(HERE, "..", "ml", "model.joblib")
from dotenv import load_dotenv  # noqa: E402

# Read <project root>/.env if present (real environment variables win).
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

DB_DSN = dict(
    host=os.getenv("ADIE_DB_HOST", "localhost"),
    dbname=os.getenv("ADIE_DB_NAME", "adie_dev"),
    user=os.getenv("ADIE_DB_USER", "postgres"),
    password=os.getenv("ADIE_DB_PASSWORD", "postgres"),
)


def load_observations() -> pd.DataFrame:
    conn = psycopg2.connect(**DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT features, template_id, actual_time_ms
                FROM query_observations
                WHERE actual_time_ms IS NOT NULL
                """
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    records = []
    for features, template_id, actual_time_ms in rows:
        rec = dict(features)
        rec["template_id"] = template_id or "adhoc"
        rec[TARGET] = actual_time_ms
        records.append(rec)
    return pd.DataFrame(records)


def main():
    offline_df = pd.read_csv(DATASET_PATH)
    obs_df = load_observations()

    print(f"Offline dataset rows: {len(offline_df)}")
    print(f"Logged observation rows (with known outcome): {len(obs_df)}")

    combined = pd.concat([offline_df, obs_df], ignore_index=True) if len(obs_df) else offline_df
    combined = combined.dropna(subset=[TARGET])

    X = combined[CATEGORICAL + NUMERIC]
    y = combined[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = root_mean_squared_error(y_test, pred)
    print(f"\nRetrained model -- MAE={mae:.2f}ms  RMSE={rmse:.2f}ms  (on {len(combined)} total rows)")

    joblib.dump({"pipeline": pipe, "categorical": CATEGORICAL, "numeric": NUMERIC}, MODEL_PATH)
    print(f"Saved updated model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
