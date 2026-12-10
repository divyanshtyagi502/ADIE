"""
collect_dataset.py

Runs each workload template many times with randomized parameters,
captures EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) for each execution,
extracts features, and writes a labeled CSV:

    ml/dataset.csv

Each row = one query execution's pre-execution plan features, plus the
actual execution time as the label. This is the dataset the model in
train_model.py learns from.

Usage:
    python scripts/collect_dataset.py --runs-per-template 200
"""
import argparse
import csv
import os
import random
import sys
import time

import psycopg2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "db"))
from feature_extractor import extract_features  # noqa: E402
from workload_templates import TEMPLATES  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

# Read <project root>/.env if present (real environment variables win).
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

DB_DSN = dict(
    host=os.getenv("ADIE_DB_HOST", "localhost"),
    dbname=os.getenv("ADIE_DB_NAME", "adie_dev"),
    user=os.getenv("ADIE_DB_USER", "postgres"),
    password=os.getenv("ADIE_DB_PASSWORD", "postgres"),
)


def run_once(cur, template):
    params = template["params"]()
    sql = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + template["sql"]
    cur.execute(sql, params)
    plan_json = cur.fetchone()[0]
    feats = extract_features(plan_json)
    row = feats.to_feature_dict()
    row["template_id"] = template["id"]
    row["actual_execution_time_ms"] = feats.execution_time_ms
    row["cardinality_misestimation_ratio"] = feats.cardinality_misestimation_ratio
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-per-template", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "ml", "dataset.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    conn = psycopg2.connect(**DB_DSN)
    conn.autocommit = True
    cur = conn.cursor()

    rows = []
    t0 = time.time()
    for template in TEMPLATES:
        for i in range(args.runs_per_template):
            try:
                rows.append(run_once(cur, template))
            except Exception as e:
                print(f"  [skip] {template['id']} run {i}: {e}")
        print(f"  collected {args.runs_per_template} runs for {template['id']}")

    if not rows:
        print("No rows collected.")
        return

    fieldnames = list(rows[0].keys())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - t0
    print(f"\nWrote {len(rows)} rows to {args.out} in {elapsed:.1f}s")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
