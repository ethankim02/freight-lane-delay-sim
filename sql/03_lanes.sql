-- Lane norms and the lane scorecard (clean shipments only).

CREATE OR REPLACE VIEW clean_shipments AS
SELECT * FROM shipments WHERE dq_issue IS NULL;

-- Carrier transit per lane that delays are measured against: the median (the
-- headline benchmark) and the 90th percentile (a sensitivity check that only
-- blames the carrier for transit worse than 9 in 10 parcels on that lane).
-- Small lanes borrow the region-to-region value.
CREATE OR REPLACE TABLE lane_norms AS
WITH lane AS (
    SELECT lane, any_value(region_lane) AS region_lane, count(*) AS n,
           median(transit_d) AS lane_p50, quantile_cont(transit_d, 0.9) AS lane_p90
    FROM clean_shipments GROUP BY lane
), reg AS (
    SELECT region_lane, median(transit_d) AS reg_p50, quantile_cont(transit_d, 0.9) AS reg_p90
    FROM clean_shipments GROUP BY region_lane
)
SELECT lane.lane, lane.region_lane, lane.n,
       CASE WHEN lane.n >= 30 THEN lane_p50 ELSE reg_p50 END AS median_transit_d,
       CASE WHEN lane.n >= 30 THEN lane_p90 ELSE reg_p90 END AS p90_transit_d
FROM lane JOIN reg USING (region_lane);

CREATE OR REPLACE TABLE approval_norms AS
SELECT payment_type, median(approval_d) AS median_approval_d
FROM clean_shipments GROUP BY payment_type;

CREATE OR REPLACE TABLE lane_scorecard AS
SELECT
    lane, any_value(seller_state) AS origin, any_value(customer_state) AS dest,
    any_value(region_lane) AS region_lane,
    count(*)                                         AS shipments,
    median(distance_km)                              AS median_km,
    avg(is_late::INT)                                AS late_rate,
    avg(seller_missed_sla::INT)                      AS seller_missed_sla_rate,
    median(transit_d)                                AS transit_p50_d,
    quantile_cont(transit_d, 0.9)                    AS transit_p90_d,
    quantile_cont(transit_d, 0.9) / nullif(median(transit_d), 0) AS transit_p90_over_p50,
    median(order_to_delivery_d)                      AS lead_time_p50_d,
    quantile_cont(order_to_delivery_d, 0.95)         AS lead_time_p95_d,
    median(promised_d)                               AS promised_p50_d,
    median(-late_vs_promise_d)                       AS median_days_early,
    sum(freight_value) / nullif(sum(billable_kg), 0) AS freight_per_kg,
    avg(freight_value / nullif(goods_value, 0))      AS freight_share_of_value,
    avg(review_score)                                AS avg_review
FROM clean_shipments
GROUP BY lane;

CREATE OR REPLACE TABLE monthly_kpis AS
SELECT purchase_month AS month, count(*) AS shipments,
       avg(is_late::INT) AS late_rate, avg(seller_missed_sla::INT) AS seller_missed_sla_rate,
       median(transit_d) AS transit_p50_d, median(promised_d) AS promised_p50_d,
       avg(review_score) AS avg_review
FROM clean_shipments GROUP BY 1 ORDER BY 1;
