-- An onboarded shop (scripts/onboard.py load): its own schema holds its tables (the onboarding
-- format, onboarding/README.md) and, under the SAME names and columns as db/views.sql, the views
-- the order tools and the gate read. With search_path = shop_<slug>, public the tools' constant
-- SQL runs unchanged against this shop. Run with search_path already set to the shop's schema.

CREATE OR REPLACE VIEW order_summary AS
SELECT
    o.order_id,
    o.customer_id AS customer_unique_id,
    o.city AS customer_city,
    o.region AS customer_state,
    o.status AS order_status,
    CASE o.status
        WHEN 'placed' THEN 'Order placed'
        WHEN 'paid' THEN 'Payment received'
        WHEN 'preparing' THEN 'Being prepared'
        WHEN 'shipped' THEN 'On its way'
        WHEN 'delivered' THEN 'Delivered'
        WHEN 'canceled' THEN 'Canceled'
    END AS status_label,
    CASE o.status
        WHEN 'placed' THEN 'The order was placed and is waiting for payment.'
        WHEN 'paid' THEN 'Payment was received; the order has not been prepared yet.'
        WHEN 'preparing' THEN 'The order is being prepared for shipping.'
        WHEN 'shipped' THEN 'The order was handed to the carrier.'
        WHEN 'delivered' THEN 'The carrier delivered the order.'
        WHEN 'canceled' THEN 'The order was canceled. The reason is not recorded.'
    END AS status_meaning,
    o.ordered_at AS purchased_at,
    o.paid_at AS payment_approved_at,
    o.shipped_at::date AS shipped_on,
    o.delivered_at::date AS delivered_on,
    o.estimated_delivery AS estimated_delivery,
    CASE WHEN o.delivered_at IS NOT NULL AND o.estimated_delivery IS NOT NULL
        THEN greatest(0, o.delivered_at::date - o.estimated_delivery)
    END AS delivered_days_late,
    CASE WHEN o.status = 'canceled' THEN
        CASE
            WHEN o.delivered_at IS NOT NULL THEN 'delivered'
            WHEN o.shipped_at IS NOT NULL THEN 'handed to the carrier'
            WHEN o.paid_at IS NOT NULL THEN 'payment received, not shipped'
            ELSE 'payment never received'
        END
    END AS stage_reached,
    CASE
        WHEN o.status = 'delivered' AND o.delivered_at IS NULL
            THEN 'Marked delivered, but no delivery date is recorded.'
        WHEN o.status = 'canceled' AND o.delivered_at IS NOT NULL
            THEN 'Marked canceled, but a delivery is also recorded.'
        WHEN o.status = 'shipped' AND o.shipped_at IS NULL
            THEN 'Marked shipped, but no hand-over to the carrier is recorded.'
    END AS data_note
FROM orders o;

CREATE OR REPLACE VIEW all_products AS
SELECT DISTINCT ON (product_id) product_id, category AS product_category_name, product_name
FROM order_items ORDER BY product_id, line;

-- The order tools join these two Olist tables; a shop gets stand-ins with the same columns.
CREATE OR REPLACE VIEW category_translation AS
SELECT DISTINCT category AS product_category_name, category AS product_category_name_english
FROM order_items WHERE category IS NOT NULL;

CREATE OR REPLACE VIEW sellers AS
SELECT 'shop'::text AS seller_id, NULL::text AS seller_state;

CREATE OR REPLACE VIEW all_order_items AS
SELECT order_id, line AS order_item_id, product_id, 'shop'::text AS seller_id,
       round(unit_price * quantity, 2) AS price, coalesce(shipping_cost, 0) AS freight_value
FROM order_items;

CREATE OR REPLACE VIEW all_order_payments AS
SELECT order_id, row_number() OVER (PARTITION BY order_id ORDER BY seq)::int AS payment_sequential,
       method AS payment_type, coalesce(installments, 1) AS payment_installments,
       amount AS payment_value
FROM payments;

-- The gate: same short code rule as Olist (first 8 letters/digits of the order id); the
-- postcode is kept whole, upper-case, letters and digits only (app/gate.py compares that way
-- when it is not a 5-digit Brazilian prefix).
CREATE OR REPLACE VIEW order_access AS
SELECT order_id,
       upper(left(regexp_replace(order_id, '[^a-zA-Z0-9]', '', 'g'), 8)) AS short_key,
       customer_id AS customer_unique_id,
       upper(regexp_replace(postcode, '[^a-zA-Z0-9]', '', 'g')) AS postcode_prefix
FROM orders;
