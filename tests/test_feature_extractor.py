"""Unit tests for ml/feature_extractor.py. No database needed: they run against
a hand-written EXPLAIN (ANALYZE, FORMAT JSON) document with a known shape."""
import pytest

from feature_extractor import (
    TRACKED_NODE_TYPES,
    _extract_filter_columns,
    extract_features,
    extract_scan_candidates,
)

# Aggregate
#   -> Hash Join
#        -> Seq Scan on orders  (Filter on status)
#        -> Hash
#             -> Seq Scan on products (Filter on category)
PLAN = [{
    "Plan": {
        "Node Type": "Aggregate", "Total Cost": 500.0, "Startup Cost": 400.0,
        "Plan Rows": 1, "Plan Width": 40, "Actual Rows": 1, "Actual Total Time": 12.5,
        "Plans": [{
            "Node Type": "Hash Join", "Total Cost": 480.0, "Startup Cost": 30.0,
            "Plan Rows": 200, "Plan Width": 20, "Actual Rows": 800,
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "orders",
                 "Filter": "(status = 'cancelled'::text)", "Plan Rows": 905, "Total Cost": 300.0},
                {"Node Type": "Hash", "Plan Rows": 1000, "Plans": [
                    {"Node Type": "Seq Scan", "Relation Name": "products",
                     "Filter": "(category = 'books'::text)", "Plan Rows": 380},
                ]},
            ],
        }],
    },
    "Planning Time": 0.3,
    "Execution Time": 13.0,
}]


def test_structure_counts_and_depth():
    f = extract_features(PLAN)
    assert f.root_node_type == "Aggregate"
    assert f.node_count == 5
    assert f.max_depth == 3
    assert f.node_type_counts["Seq Scan"] == 2
    assert f.node_type_counts["Hash Join"] == 1
    assert f.node_type_counts["Hash"] == 1


def test_root_estimates_are_copied():
    f = extract_features(PLAN)
    assert f.total_cost == 500.0
    assert f.startup_cost == 400.0
    assert f.plan_rows == 1


def test_post_execution_fields_are_captured_for_labels():
    f = extract_features(PLAN)
    assert f.execution_time_ms == 13.0
    assert f.planning_time_ms == 0.3
    assert f.actual_rows == 1


def test_model_input_never_contains_post_execution_fields():
    """The key design rule: the model may only see what the planner knows BEFORE running."""
    d = extract_features(PLAN).to_feature_dict()
    forbidden = {"actual_rows", "execution_time_ms", "actual_total_time_ms",
                 "planning_time_ms", "shared_hit_blocks", "cardinality_misestimation_ratio"}
    assert forbidden.isdisjoint(d.keys())


def test_feature_vector_has_fixed_width():
    d = extract_features(PLAN).to_feature_dict()
    for nt in TRACKED_NODE_TYPES:
        assert "n_" + nt.lower().replace(" ", "_") in d
    assert "n_other_node_count" in d


def test_plain_explain_without_analyze_still_parses():
    plan = [{"Plan": {"Node Type": "Seq Scan", "Total Cost": 10.0, "Startup Cost": 0.0,
                      "Plan Rows": 5, "Plan Width": 4}}]
    f = extract_features(plan)
    assert f.actual_rows is None and f.execution_time_ms is None


def test_unknown_node_types_go_to_other_bucket():
    plan = [{"Plan": {"Node Type": "Gather Merge", "Total Cost": 1.0, "Startup Cost": 0.0,
                      "Plan Rows": 1, "Plan Width": 1}}]
    assert extract_features(plan).to_feature_dict()["n_other_node_count"] == 1


def test_scan_candidates_find_filtered_seq_scans():
    cands = extract_scan_candidates(PLAN)
    pairs = {(c["relation"], c["column"]) for c in cands}
    assert pairs == {("orders", "status"), ("products", "category")}


@pytest.mark.parametrize("text, expected", [
    ("(status = 'cancelled'::text)", ["status"]),
    ("((status = 'x'::text) AND (total > '100'::numeric))", ["status", "total"]),
    ("(price >= '5'::numeric)", ["price"]),
    ("", []),
])
def test_filter_column_extraction(text, expected):
    assert _extract_filter_columns(text) == expected
