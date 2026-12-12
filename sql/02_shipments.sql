-- Zip prefixes lose their leading zero in two of the CSVs, so every join pads to 5 digits.
-- One row per shipment. A shipment is an order fulfilled by a single seller
-- (98.7% of delivered orders); multi-seller orders ship as separate parcels with one
-- shared delivery timestamp, so they are left out rather than guessed.

CREATE OR REPLACE TABLE order_lines AS
SELECT oi.order_id,
       count(*)                                      AS items,
       count(DISTINCT oi.seller_id)                  AS n_sellers,
       any_value(oi.seller_id)                       AS seller_id,
       max(oi.shipping_limit_date)                   AS shipping_limit_ts,
       sum(oi.price)                                 AS goods_value,
       sum(oi.freight_value)                         AS freight_value,
       sum(p.product_weight_g) / 1000.0              AS weight_kg,
       -- parcel carriers bill the larger of actual and volumetric weight (cm^3 / 6000)
       sum(p.product_length_cm * p.product_height_cm * p.product_width_cm) / 6000.0 AS volumetric_kg,
       bool_or(p.product_weight_g IS NULL)           AS weight_missing,
       any_value(p.product_category_name)            AS category
FROM raw_order_items oi
LEFT JOIN raw_products p USING (product_id)
GROUP BY oi.order_id;

CREATE OR REPLACE TABLE payments_main AS
SELECT order_id, arg_max(payment_type, payment_value) AS payment_type
FROM raw_payments GROUP BY order_id;

CREATE OR REPLACE TABLE reviews_main AS
SELECT order_id,
       arg_max(review_score, review_answer_timestamp)         AS review_score,
       -- review_creation_date is when the survey was sent (the day after delivery, or
       -- just after the promise date if the parcel has not come); the answer time is
       -- when the customer actually wrote the review
       max(review_answer_timestamp)                            AS review_answered_ts
FROM raw_reviews GROUP BY order_id;

CREATE OR REPLACE TABLE shipments AS
WITH base AS (
    SELECT o.order_id, ol.seller_id, c.customer_unique_id,
           s.seller_state, lpad(s.seller_zip_code_prefix, 5, '0') AS seller_zip, s.seller_city,
           c.customer_state, lpad(c.customer_zip_code_prefix, 5, '0') AS customer_zip, c.customer_city,
           o.order_purchase_timestamp      AS purchase_ts,
           o.order_approved_at             AS approved_ts,
           ol.shipping_limit_ts,
           o.order_delivered_carrier_date  AS handoff_ts,
           o.order_delivered_customer_date AS delivered_ts,
           CAST(o.order_estimated_delivery_date AS DATE) AS promised_date,
           ol.items, ol.goods_value, ol.freight_value, ol.weight_kg, ol.volumetric_kg,
           greatest(ol.weight_kg, ol.volumetric_kg) AS billable_kg, ol.weight_missing, ol.category,
           pm.payment_type, rv.review_score, rv.review_answered_ts,
           zs.lat AS seller_lat, zs.lng AS seller_lng, zc.lat AS customer_lat, zc.lng AS customer_lng,
           ss.region AS seller_region, cs.region AS customer_region,
           c.customer_city = cs.capital AS customer_in_capital
    FROM raw_orders o
    JOIN order_lines ol USING (order_id)
    JOIN raw_sellers s ON s.seller_id = ol.seller_id
    JOIN raw_customers c ON c.customer_id = o.customer_id
    LEFT JOIN payments_main pm USING (order_id)
    LEFT JOIN reviews_main rv USING (order_id)
    LEFT JOIN zip_centroids zs ON zs.zip_prefix = lpad(s.seller_zip_code_prefix, 5, '0')
    LEFT JOIN zip_centroids zc ON zc.zip_prefix = lpad(c.customer_zip_code_prefix, 5, '0')
    LEFT JOIN state_info ss ON ss.state = s.seller_state
    LEFT JOIN state_info cs ON cs.state = c.customer_state
    WHERE o.order_status = 'delivered' AND ol.n_sellers = 1
)
SELECT
    *,
    seller_state || '>' || customer_state                                   AS lane,
    seller_region || '>' || customer_region                                 AS region_lane,
    2 * 6371 * asin(sqrt(
        pow(sin(radians(customer_lat - seller_lat) / 2), 2)
        + cos(radians(seller_lat)) * cos(radians(customer_lat))
          * pow(sin(radians(customer_lng - seller_lng) / 2), 2)))          AS distance_km,
    -- segment durations in days
    (epoch(approved_ts) - epoch(purchase_ts)) / 86400.0                     AS approval_d,
    (epoch(handoff_ts) - epoch(approved_ts)) / 86400.0                      AS handling_d,
    (epoch(handoff_ts) - epoch(shipping_limit_ts)) / 86400.0                AS handoff_vs_sla_d,
    (epoch(delivered_ts) - epoch(handoff_ts)) / 86400.0                     AS transit_d,
    (epoch(delivered_ts) - epoch(purchase_ts)) / 86400.0                    AS order_to_delivery_d,
    date_diff('day', CAST(purchase_ts AS DATE), promised_date)              AS promised_d,
    -- the promise is a date, so the customer is owed delivery by the end of it
    (epoch(delivered_ts) - epoch(promised_date + INTERVAL 1 DAY)) / 86400.0 AS late_vs_promise_d,
    CAST(delivered_ts AS DATE) > promised_date                              AS is_late,
    handoff_ts > shipping_limit_ts                                          AS seller_missed_sla,
    CASE
        WHEN approved_ts IS NULL OR handoff_ts IS NULL OR delivered_ts IS NULL THEN 'missing_milestone'
        WHEN handoff_ts < purchase_ts                                     THEN 'handoff_before_purchase'
        WHEN delivered_ts < handoff_ts                                    THEN 'delivered_before_handoff'
        WHEN seller_lat IS NULL OR customer_lat IS NULL                   THEN 'unknown_zip'
        ELSE NULL
    END                                                                     AS dq_issue,
    date_trunc('week', purchase_ts)::DATE                                   AS purchase_week,
    date_trunc('month', purchase_ts)::DATE                                  AS purchase_month
FROM base;
