-- ADIE synthetic e-commerce schema
-- Deliberately includes an under-indexed column (orders.status) and a
-- selective-but-unindexed column (products.category) so the optimizer
-- has real chances to misestimate on the queries in workload.sql.

DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS users CASCADE;

CREATE TABLE users (
    user_id     SERIAL PRIMARY KEY,
    signup_date DATE NOT NULL,
    country     TEXT NOT NULL,
    is_active   BOOLEAN NOT NULL
);

CREATE TABLE products (
    product_id  SERIAL PRIMARY KEY,
    category    TEXT NOT NULL,
    price       NUMERIC(10, 2) NOT NULL,
    in_stock    BOOLEAN NOT NULL
);

CREATE TABLE orders (
    order_id    SERIAL PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(user_id),
    order_date  DATE NOT NULL,
    status      TEXT NOT NULL,       -- 'pending' | 'shipped' | 'delivered' | 'cancelled'
    total       NUMERIC(10, 2) NOT NULL
);

CREATE TABLE order_items (
    order_item_id SERIAL PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    NUMERIC(10, 2) NOT NULL
);

-- Indexes deliberately partial: user_id and product_id (FK join columns)
-- are indexed since that's realistic practice, but status/category/country
-- are left unindexed so plans over them are genuinely interesting to a
-- learned model (seq scan vs index scan tradeoffs, selectivity misses).
CREATE INDEX idx_orders_user_id ON orders(user_id);
CREATE INDEX idx_order_items_order_id ON order_items(order_id);
CREATE INDEX idx_order_items_product_id ON order_items(product_id);
