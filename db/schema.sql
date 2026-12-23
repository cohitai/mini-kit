-- Olist Brazilian E-Commerce, loaded by scripts/load_olist.py. Column names are cleaned up
-- (the CSVs spell "lenght"); COPY maps CSV columns to these by position.
DROP TABLE IF EXISTS order_reviews, order_payments, order_items, orders, customers,
    products, sellers, category_translation CASCADE;

CREATE TABLE customers (
    customer_id text PRIMARY KEY,          -- one per order
    customer_unique_id text NOT NULL,      -- the person; this is the session identity
    customer_zip_code_prefix text,
    customer_city text,
    customer_state char(2)
);
CREATE INDEX ON customers (customer_unique_id);

CREATE TABLE orders (
    order_id text PRIMARY KEY,
    customer_id text NOT NULL,
    order_status text NOT NULL,
    order_purchase_timestamp timestamp,
    order_approved_at timestamp,
    order_delivered_carrier_date timestamp,
    order_delivered_customer_date timestamp,
    order_estimated_delivery_date timestamp
);
CREATE INDEX ON orders (customer_id);

CREATE TABLE order_items (
    order_id text NOT NULL,
    order_item_id int NOT NULL,
    product_id text NOT NULL,
    seller_id text NOT NULL,
    shipping_limit_date timestamp,
    price numeric(10, 2),
    freight_value numeric(10, 2),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE order_payments (
    order_id text NOT NULL,
    payment_sequential int NOT NULL,
    payment_type text,
    payment_installments int,
    payment_value numeric(10, 2),
    PRIMARY KEY (order_id, payment_sequential)
);

-- review_id is not unique in the source data, so no primary key here.
CREATE TABLE order_reviews (
    review_id text NOT NULL,
    order_id text NOT NULL,
    review_score int,
    review_comment_title text,
    review_comment_message text,
    review_creation_date timestamp,
    review_answer_timestamp timestamp
);
CREATE INDEX ON order_reviews (order_id);

CREATE TABLE products (
    product_id text PRIMARY KEY,
    product_category_name text,
    product_name_length int,
    product_description_length int,
    product_photos_qty int,
    product_weight_g int,
    product_length_cm int,
    product_height_cm int,
    product_width_cm int
);

CREATE TABLE sellers (
    seller_id text PRIMARY KEY,
    seller_zip_code_prefix text,
    seller_city text,
    seller_state char(2)
);

CREATE TABLE category_translation (
    product_category_name text PRIMARY KEY,
    product_category_name_english text
);
