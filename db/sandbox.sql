-- Scenario builder (Day 8): orders a demo visitor makes up, then talks about with the agent.
-- Same columns as the Olist tables, so the views in db/views.sql read both and the order tools
-- run the real path. Written only by the sandbox role (INSERT/DELETE here, nothing else), with
-- constant parameterised SQL from app/scenario.py. One scenario = one made-up customer; deleting
-- it removes everything below it. Applied by scripts/apply_views.py before db/views.sql.

CREATE SCHEMA IF NOT EXISTS sandbox;

CREATE TABLE IF NOT EXISTS sandbox.scenarios (
    customer_unique_id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sandbox.customers (
    customer_id text PRIMARY KEY,
    customer_unique_id text NOT NULL REFERENCES sandbox.scenarios ON DELETE CASCADE,
    customer_zip_code_prefix text,
    customer_city text,
    customer_state char(2)
);

CREATE TABLE IF NOT EXISTS sandbox.orders (
    order_id text PRIMARY KEY,
    customer_id text NOT NULL REFERENCES sandbox.customers ON DELETE CASCADE,
    order_status text NOT NULL,
    order_purchase_timestamp timestamp,
    order_approved_at timestamp,
    order_delivered_carrier_date timestamp,
    order_delivered_customer_date timestamp,
    order_estimated_delivery_date timestamp
);

CREATE TABLE IF NOT EXISTS sandbox.products (
    product_id text PRIMARY KEY,
    customer_unique_id text NOT NULL REFERENCES sandbox.scenarios ON DELETE CASCADE,
    product_category_name text,
    product_name text  -- Olist has no product names; a made-up order does
);

CREATE TABLE IF NOT EXISTS sandbox.order_items (
    order_id text NOT NULL REFERENCES sandbox.orders ON DELETE CASCADE,
    order_item_id int NOT NULL,
    product_id text NOT NULL REFERENCES sandbox.products ON DELETE CASCADE,
    seller_id text,
    shipping_limit_date timestamp,
    price numeric(10, 2),
    freight_value numeric(10, 2),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE IF NOT EXISTS sandbox.order_payments (
    order_id text NOT NULL REFERENCES sandbox.orders ON DELETE CASCADE,
    payment_sequential int NOT NULL,
    payment_type text,
    payment_installments int,
    payment_value numeric(10, 2),
    PRIMARY KEY (order_id, payment_sequential)
);
