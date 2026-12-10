"""
Workload templates for ADIE.

Each template is a query *shape*. We run each shape many times with
randomized parameters to produce a dataset of (plan features -> actual
runtime) pairs that vary in join width, filter selectivity, and
aggregation -- exactly the kind of variation a fixed cost formula
struggles to generalize across, and what a learned model can pick up on.
"""
import random
from datetime import date, timedelta

STATUSES = ["pending", "shipped", "delivered", "cancelled"]
COUNTRIES = ["US", "IN", "UK", "DE", "BR", "CA", "AU", "FR"]
CATEGORIES = ["electronics", "home", "clothing", "books", "toys", "collectibles"]

_DATE_START = date(2023, 1, 1)
_DATE_END = date(2025, 6, 18)


def _random_date():
    days = (_DATE_END - _DATE_START).days
    return _DATE_START + timedelta(days=random.randint(0, days))


def _t1_params():
    return {"status": random.choice(STATUSES)}


def _t2_params():
    d1 = _random_date()
    d2 = d1 + timedelta(days=random.randint(1, 120))
    return {"d1": d1, "d2": d2}


def _t3_params():
    return {"country": random.choice(COUNTRIES)}


def _t4_params():
    return {"category": random.choice(CATEGORIES)}


def _t5_params():
    return {"category": random.choice(CATEGORIES), "status": random.choice(STATUSES)}


def _t6_params():
    return {"country": random.choice(COUNTRIES)}


def _t7_params():
    return {"country": random.choice(COUNTRIES)}


def _t8_params():
    lo = round(random.uniform(5, 400), 2)
    hi = round(lo + random.uniform(10, 100), 2)
    return {"p1": lo, "p2": hi}


TEMPLATES = [
    {
        "id": "t1_orders_by_status",
        "name": "Filter orders by status (unindexed equality)",
        "sql": "SELECT * FROM orders WHERE status = %(status)s",
        "params": _t1_params,
    },
    {
        "id": "t2_orders_by_date_range",
        "name": "Filter orders by date range",
        "sql": "SELECT * FROM orders WHERE order_date BETWEEN %(d1)s AND %(d2)s",
        "params": _t2_params,
    },
    {
        "id": "t3_orders_join_users",
        "name": "2-way join: orders x users, filter by country + active",
        "sql": """
            SELECT o.order_id, o.total, o.status
            FROM orders o
            JOIN users u ON o.user_id = u.user_id
            WHERE u.country = %(country)s AND u.is_active = true
        """,
        "params": _t3_params,
    },
    {
        "id": "t4_items_join_products_agg",
        "name": "2-way join + aggregate: order_items x products by category",
        "sql": """
            SELECT p.category, SUM(oi.quantity) AS total_qty
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            WHERE p.category = %(category)s
            GROUP BY p.category
        """,
        "params": _t4_params,
    },
    {
        "id": "t5_three_way_join_revenue",
        "name": "3-way join + aggregate: revenue by category and status",
        "sql": """
            SELECT o.status, SUM(oi.quantity * oi.unit_price) AS revenue
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE p.category = %(category)s AND o.status = %(status)s
            GROUP BY o.status
        """,
        "params": _t5_params,
    },
    {
        "id": "t6_top_n_orders",
        "name": "Join + ORDER BY + LIMIT (top-N sort)",
        "sql": """
            SELECT o.order_id, o.total
            FROM orders o
            JOIN users u ON o.user_id = u.user_id
            WHERE u.country = %(country)s
            ORDER BY o.total DESC
            LIMIT 20
        """,
        "params": _t6_params,
    },
    {
        "id": "t7_correlated_exists",
        "name": "Correlated subquery: users with a cancelled order",
        "sql": """
            SELECT u.user_id, u.country
            FROM users u
            WHERE u.country = %(country)s
              AND EXISTS (
                  SELECT 1 FROM orders o
                  WHERE o.user_id = u.user_id AND o.status = 'cancelled'
              )
        """,
        "params": _t7_params,
    },
    {
        "id": "t8_price_range_group_count",
        "name": "Join + range filter + GROUP BY + ORDER BY + LIMIT",
        "sql": """
            SELECT p.product_id, COUNT(*) AS times_ordered
            FROM order_items oi
            JOIN products p ON oi.product_id = p.product_id
            WHERE p.price BETWEEN %(p1)s AND %(p2)s
            GROUP BY p.product_id
            ORDER BY times_ordered DESC
            LIMIT 10
        """,
        "params": _t8_params,
    },
]
