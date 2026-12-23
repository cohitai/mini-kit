-- Views the order tools read, applied by scripts/apply_views.py (`make views`, and at the
-- end of `make data`). They spell out facts the agent would otherwise guess: what a status
-- means to a customer, the real delivery date, and how far a canceled order got.
-- Olist records no cancellation reason, so stage_reached is all there is to say about one.

-- Dropped first: CREATE OR REPLACE cannot rename or reorder columns.
DROP VIEW IF EXISTS order_summary;
CREATE VIEW order_summary AS
SELECT
    o.order_id,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state,
    o.order_status,
    CASE o.order_status
        WHEN 'created' THEN 'Order placed'
        WHEN 'approved' THEN 'Payment approved'
        WHEN 'invoiced' THEN 'Being prepared'
        WHEN 'processing' THEN 'Being prepared'
        WHEN 'shipped' THEN 'On its way'
        WHEN 'delivered' THEN 'Delivered'
        WHEN 'canceled' THEN 'Canceled'
        WHEN 'unavailable' THEN 'Canceled'
        ELSE o.order_status
    END AS status_label,
    CASE o.order_status
        WHEN 'created' THEN 'The order was placed and is waiting for payment approval.'
        WHEN 'approved' THEN 'Payment was approved; the seller has not started preparing it yet.'
        WHEN 'invoiced' THEN 'The seller issued the invoice and is preparing the shipment.'
        WHEN 'processing' THEN 'The seller is preparing the shipment.'
        WHEN 'shipped' THEN 'The seller handed the order to the carrier.'
        WHEN 'delivered' THEN 'The carrier delivered the order.'
        WHEN 'canceled' THEN 'The order was canceled. The reason is not recorded.'
        WHEN 'unavailable' THEN 'The order was canceled because the item was unavailable.'
    END AS status_meaning,
    o.order_purchase_timestamp AS purchased_at,
    o.order_approved_at AS payment_approved_at,
    o.order_delivered_carrier_date::date AS shipped_on,
    o.order_delivered_customer_date::date AS delivered_on,
    o.order_estimated_delivery_date::date AS estimated_delivery,
    CASE WHEN o.order_delivered_customer_date IS NOT NULL THEN greatest(0,
        o.order_delivered_customer_date::date - o.order_estimated_delivery_date::date)
    END AS delivered_days_late,
    CASE WHEN o.order_status IN ('canceled', 'unavailable') THEN
        CASE
            WHEN o.order_delivered_customer_date IS NOT NULL THEN 'delivered'
            WHEN o.order_delivered_carrier_date IS NOT NULL THEN 'handed to the carrier'
            WHEN o.order_approved_at IS NOT NULL THEN 'payment approved, not shipped'
            ELSE 'payment never approved'
        END
    END AS stage_reached,
    -- Rows whose status and timestamps disagree, so the agent answers carefully.
    CASE
        WHEN o.order_status = 'delivered' AND o.order_delivered_customer_date IS NULL
            THEN 'Marked delivered, but no delivery date is recorded.'
        WHEN o.order_status IN ('canceled', 'unavailable')
            AND o.order_delivered_customer_date IS NOT NULL
            THEN 'Marked canceled, but a delivery is also recorded.'
        WHEN o.order_status = 'shipped' AND o.order_delivered_carrier_date IS NULL
            THEN 'Marked shipped, but no hand-over to the carrier is recorded.'
    END AS data_note
-- Olist's orders plus the made-up ones from the scenario builder (db/sandbox.sql): the tools
-- read both the same way.
FROM (
    SELECT order_id, customer_id, order_status, order_purchase_timestamp, order_approved_at,
           order_delivered_carrier_date, order_delivered_customer_date,
           order_estimated_delivery_date
    FROM orders
    UNION ALL
    SELECT order_id, customer_id, order_status, order_purchase_timestamp, order_approved_at,
           order_delivered_carrier_date, order_delivered_customer_date,
           order_estimated_delivery_date
    FROM sandbox.orders
) o
JOIN (
    SELECT customer_id, customer_unique_id, customer_city, customer_state FROM customers
    UNION ALL
    SELECT customer_id, customer_unique_id, customer_city, customer_state FROM sandbox.customers
) c USING (customer_id);

DROP VIEW IF EXISTS all_order_items;
CREATE VIEW all_order_items AS
SELECT order_id, order_item_id, product_id, seller_id, price, freight_value FROM order_items
UNION ALL
SELECT order_id, order_item_id, product_id, seller_id, price, freight_value
FROM sandbox.order_items;

DROP VIEW IF EXISTS all_order_payments;
CREATE VIEW all_order_payments AS
SELECT order_id, payment_sequential, payment_type, payment_installments, payment_value
FROM order_payments
UNION ALL
SELECT order_id, payment_sequential, payment_type, payment_installments, payment_value
FROM sandbox.order_payments;

DROP VIEW IF EXISTS all_products;
CREATE VIEW all_products AS
SELECT product_id, product_category_name, NULL::text AS product_name FROM products
UNION ALL
SELECT product_id, product_category_name, product_name FROM sandbox.products;

-- The order gate (app/gate.py): the short order code a customer types (AUR-XXXX-XXXX, the first
-- 8 letters/digits of the order id) and the postcode it must come with. Read by the gate only;
-- the agent's tools never see postcodes.
DROP VIEW IF EXISTS order_access;
CREATE VIEW order_access AS
SELECT o.order_id,
       upper(left(regexp_replace(o.order_id, '[^a-zA-Z0-9]', '', 'g'), 8)) AS short_key,
       c.customer_unique_id,
       c.customer_zip_code_prefix AS postcode_prefix
FROM (
    SELECT order_id, customer_id FROM orders
    UNION ALL
    SELECT order_id, customer_id FROM sandbox.orders
) o
JOIN (
    SELECT customer_id, customer_unique_id, customer_zip_code_prefix FROM customers
    UNION ALL
    SELECT customer_id, customer_unique_id, customer_zip_code_prefix FROM sandbox.customers
) c USING (customer_id);
