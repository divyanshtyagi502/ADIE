# ADIE — Adaptive Database Intelligence Engine

An ML-assisted performance advisor for **PostgreSQL**. ADIE captures real query plans, learns to
**predict a query's runtime before it runs**, flags risky queries, and can **automatically create an
index** when a filter is selective, then verifies the change with a controlled before/after measurement.

> **Scope:** a decision-support service with one automated action (selectivity-gated, single-column
> index creation). It runs *next to* PostgreSQL and does not modify or replace the query planner.

**Stack:** Python · FastAPI · PostgreSQL (`pg_stat_statements`) · scikit-learn · psycopg2 · pytest

## Features

| Endpoint | Runs the query? | Purpose |
|---|---|---|
| `POST /predict` | No | Predicted runtime + risk flag, from the planner's estimates only |
| `POST /suggest` | No | Prediction plus plain-English remediation hints |
| `POST /analyze` | Yes | Real runtime, plan features, estimated vs actual rows |
| `POST /optimize` | Yes | Create an index if the filter is selective, then re-measure |
| `POST /optimize/reset` | — | Drop every index ADIE created |
| `POST /feedback` | — | Attach a measured runtime to a prediction (feeds retraining) |
| `GET /history` | — | Top statements from `pg_stat_statements` |

Interactive API docs are served at `/docs` (Swagger UI).

## How it works

```
 SQL query ──► FastAPI ──► EXPLAIN (FORMAT JSON) on PostgreSQL ──► feature extractor
                                                                        │
                                   risk flag + advice ◄── gradient-boosting model
 /optimize:  measure ► pick selective unindexed filters ► CREATE INDEX CONCURRENTLY ► re-measure
 feedback:   /analyze and /feedback log real runtimes ► scripts/retrain_model.py retrains the model
```

* **Features** come only from what the planner knows *before* execution (estimated cost and rows,
  plan depth, counts of each operator type). Actual runtime is used only as the training label,
  which avoids target leakage.
* **Model:** `GradientBoostingRegressor` in a scikit-learn `Pipeline`, compared against a baseline
  that linearly fits runtime to PostgreSQL's own `total_cost`.
* **Optimizer:** only indexes a filter that keeps < 15 % of a table's rows (an index scan is not
  automatically faster than a sequential scan), measures with a cache warm-up run plus the median
  of several runs, and reports *why* each candidate was or wasn't indexed.

## Results

Measured on a desktop with 4,000 generated training queries (synthetic e-commerce data, 8 query shapes):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline: linear fit on `total_cost` | 6.06 ms | 11.24 ms | 0.721 |
| **ADIE: gradient boosting on plan features** | **3.30 ms** | **10.38 ms** | **0.763** |

* Mean error is ~46 % lower than the baseline; the R² gain is modest, and errors are dominated by a
  few large misses on rare, deep plans.
* Optimizer: `orders.status = 'cancelled'` (≈0.6 % of rows) → index created, `Seq Scan → Bitmap Heap Scan`,
  roughly **10–35×** faster across runs. `products.category = 'electronics'` (≈35 %) → correctly **declined**.
* Caveat: the test split is random over the same 8 query shapes, so this measures accuracy on known
  shapes, not generalisation to unseen ones. Absolute timings depend on your machine.

## Quick start

Requires Python 3.11+ and PostgreSQL 16+.

```bash
# 1. environment
python -m venv venv
venv\Scripts\Activate.ps1            # Windows PowerShell   (macOS/Linux: source venv/bin/activate)
python -m pip install -r requirements-dev.txt

# 2. credentials: copy .env.example to .env and set ADIE_DB_PASSWORD
```

**3. Database.** Create a database named `adie_dev`. Enable `pg_stat_statements`: run
`SHOW config_file;`, add `shared_preload_libraries = 'pg_stat_statements'` and
`pg_stat_statements.track = all` to that `postgresql.conf`, restart PostgreSQL, then run
`CREATE EXTENSION pg_stat_statements;`. Execute the SQL files in this order:

```
db/schema.sql  →  db/generate_data.sql  →  db/observations_schema.sql
```

```bash
# 4. generate training data and train the model (writes ml/dataset.csv and ml/model.joblib)
python scripts/collect_dataset.py --runs-per-template 500
python scripts/train_model.py

# 5. run the API, then open http://localhost:8000/docs
uvicorn api.main:app --port 8000

# 6. tests (27; database-backed ones skip themselves if PostgreSQL is unreachable)
python -m pytest tests -q
```

The dataset and trained model are generated locally and intentionally not committed (they depend on
your hardware and scikit-learn version). After collecting feedback, `python scripts/retrain_model.py`
retrains on the combined data; restart the API to load the new model.

## Security

The service executes user-supplied SQL, so it is defended in layers: exactly one statement and it must
begin with `SELECT`; every user query runs in a **READ ONLY** transaction with a 30 s statement
timeout; and a separate write connection is used only for ADIE's own bookkeeping and index DDL. A
stacked-query bypass (`SELECT 1; DROP TABLE x`) found during testing is covered by regression tests.
There is **no authentication**, so bind to `127.0.0.1` and don't expose it publicly.

## Limitations and roadmap

* Evaluation uses synthetic data and a random split; next step is leave-one-template-out validation.
* Cardinality misestimation is measured at the root node only; per-node features would be more informative.
* The risk threshold (25 ms) is fixed; retraining is manual and the model is loaded once per process.
* The optimizer handles single-column B-tree indexes only and does not model index write cost.
* Planned: grouped cross-validation, per-node features, a retrain gate with hot reload, composite
  indexes with a `HypoPG` pre-check, and a small dashboard.

## Project layout

```
api/        FastAPI app (main.py), db.py, predictor.py, optimizer.py, schemas.py
ml/         feature_extractor.py (EXPLAIN JSON → feature vector)
scripts/    collect_dataset.py, train_model.py, retrain_model.py
db/         schema.sql, generate_data.sql, observations_schema.sql, workload_templates.py
tests/      unit, API and security regression tests
```

---
Submitted by: Divyansh Tyagi
