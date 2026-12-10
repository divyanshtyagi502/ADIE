-- ADIE synthetic data generator
-- Uses generate_series so bulk inserts happen server-side (seconds, not minutes).
-- Adjust the row counts below to scale the dataset up or down.

-- Config (edit these to change scale):
--   users: 20,000   products: 5,000   orders: 150,000   order_items: ~450,000

TRUNCATE order_items, orders, products, users RESTART IDENTITY CASCADE;

INSERT INTO users (signup_date, country, is_active)
SELECT
    (DATE '2020-01-01' + (random() * 2000)::int),
    (ARRAY['US','IN','UK','DE','BR','CA','AU','FR'])[1 + floor(random()*8)],
    (random() < 0.85)
FROM generate_series(1, 20000);

-- Category distribution is deliberately skewed. NOTE ON HOW THE SKEW ARISES:
-- every "WHEN random() < x" below draws a FRESH random number, so the
-- thresholds do not translate directly into percentages -- they cascade.
-- Measured result on a 5,000-row run (approximate, varies slightly by run):
--   home 36%, electronics 35%, clothing 20%, books 8%, toys 1%, collectibles ~0.1%
-- That is still a strongly skewed column, which is what matters here: it
-- gives /optimize both common (non-selective) and rare (selective) values.
INSERT INTO products (category, price, in_stock)
SELECT
    CASE
        WHEN random() < 0.35 THEN 'electronics'
        WHEN random() < 0.55 THEN 'home'
        WHEN random() < 0.70 THEN 'clothing'
        WHEN random() < 0.85 THEN 'books'
        WHEN random() < 0.95 THEN 'toys'
        ELSE 'collectibles'          -- rare category on purpose
    END,
    round((random() * 490 + 5)::numeric, 2),
    (random() < 0.9)
FROM generate_series(1, 5000);

-- Status distribution (same cascading-random() effect as above). Measured on
-- a 150,000-row run: delivered ~55%, shipped ~36%, pending ~8%, cancelled ~0.6%.
-- 'cancelled' is therefore a VERY selective value on an unindexed column --
-- exactly the case where a created index pays off (see /optimize).
-- To get exact percentages instead, draw ONE random number per row (e.g. in a
-- subquery: SELECT ..., random() AS r FROM generate_series(...)) and compare
-- that single value in every WHEN.
INSERT INTO orders (user_id, order_date, status, total)
SELECT
    1 + floor(random() * 20000)::int,
    (DATE '2023-01-01' + (random() * 900)::int),
    CASE
        WHEN random() < 0.55 THEN 'delivered'
        WHEN random() < 0.80 THEN 'shipped'
        WHEN random() < 0.93 THEN 'pending'
        ELSE 'cancelled'
    END,
    round((random() * 480 + 20)::numeric, 2)
FROM generate_series(1, 150000);

INSERT INTO order_items (order_id, product_id, quantity, unit_price)
SELECT
    1 + floor(random() * 150000)::int,
    1 + floor(random() * 5000)::int,
    1 + floor(random() * 5)::int,
    round((random() * 490 + 5)::numeric, 2)
FROM generate_series(1, 450000);

ANALYZE users;
ANALYZE products;
ANALYZE orders;
ANALYZE order_items;
