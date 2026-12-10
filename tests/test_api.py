"""API tests. The input-validation tests need no database (they are rejected
before any connection is opened). The integration tests are skipped
automatically when PostgreSQL / the ADIE data isn't available."""
import pytest
from fastapi.testclient import TestClient

from main import app, _guard_select_only
from fastapi import HTTPException

client = TestClient(app)


# ---------- input validation: no database required ----------

def test_guard_accepts_plain_select_and_strips_trailing_semicolon():
    assert _guard_select_only("  SELECT 1 ; ") == "SELECT 1"


@pytest.mark.parametrize("bad", [
    "SELECT 1; DROP TABLE orders",           # the multi-statement bypass found in testing
    "select * from orders; delete from orders",
    "DROP TABLE orders",
    "DELETE FROM orders",
    "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
    "",
])
def test_guard_rejects_dangerous_or_non_select(bad):
    with pytest.raises(HTTPException) as e:
        _guard_select_only(bad)
    assert e.value.status_code == 400


@pytest.mark.parametrize("endpoint", ["analyze", "predict", "suggest", "optimize"])
def test_every_query_endpoint_rejects_multi_statement(endpoint):
    r = client.post(f"/{endpoint}", json={"sql": "SELECT 1; DROP TABLE orders"})
    assert r.status_code == 400


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


# ---------- integration: needs the ADIE database ----------

def _db_ready():
    try:
        from db import get_connection
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM orders LIMIT 1")
        return True
    except Exception:
        return False


needs_db = pytest.mark.skipif(not _db_ready(), reason="ADIE database not available")


@needs_db
def test_write_hidden_inside_select_is_refused_by_postgres():
    """Passes the text guard (it is a SELECT) but must be blocked by the READ ONLY transaction."""
    r = client.post("/analyze", json={"sql": "SELECT nextval('orders_order_id_seq')"})
    assert r.status_code == 400
    assert "read-only" in r.json()["detail"].lower()


@needs_db
def test_syntax_error_is_a_clean_400():
    r = client.post("/predict", json={"sql": "SELECT FROM WHERE"})
    assert r.status_code == 400


@needs_db
def test_analyze_returns_real_timing():
    r = client.post("/analyze", json={"sql": "SELECT * FROM orders WHERE status = 'cancelled'"})
    assert r.status_code == 200
    assert r.json()["actual_execution_time_ms"] > 0
