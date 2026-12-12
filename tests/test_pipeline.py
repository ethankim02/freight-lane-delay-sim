"""Run the real SQL on a hand-made 5-order slice of the Olist schema."""
import csv

import duckdb
import pytest

from lanedelay import ingest

HEAD = {
    "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
               "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"],
    "order_items": ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price",
                    "freight_value"],
    "sellers": ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
    "customers": ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
    "products": ["product_id", "product_category_name", "product_name_lenght", "product_description_lenght",
                 "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm",
                 "product_width_cm"],
    "payments": ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
    "reviews": ["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
                "review_creation_date", "review_answer_timestamp"],
    "geolocation": ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng", "geolocation_city",
                    "geolocation_state"],
}
ROWS = {
    "orders": [
        # on time: delivered day 8, promised day 15
        ["o1", "c1", "delivered", "2017-03-01 10:00:00", "2017-03-01 10:05:00", "2017-03-02 12:00:00",
         "2017-03-09 15:00:00", "2017-03-16 00:00:00"],
        # late: delivered 2 days after the promised date
        ["o2", "c2", "delivered", "2017-03-01 10:00:00", "2017-03-01 10:05:00", "2017-03-06 12:00:00",
         "2017-03-12 09:00:00", "2017-03-10 00:00:00"],
        # two sellers -> excluded
        ["o3", "c1", "delivered", "2017-03-01 10:00:00", "2017-03-01 10:05:00", "2017-03-02 12:00:00",
         "2017-03-05 15:00:00", "2017-03-16 00:00:00"],
        # never delivered -> excluded
        ["o4", "c2", "shipped", "2017-03-01 10:00:00", "2017-03-01 10:05:00", "2017-03-02 12:00:00",
         "", "2017-03-16 00:00:00"],
        # handed to carrier before it was bought -> data-quality flag
        ["o5", "c1", "delivered", "2017-03-05 10:00:00", "2017-03-05 10:05:00", "2017-03-04 12:00:00",
         "2017-03-09 15:00:00", "2017-03-16 00:00:00"],
    ],
    "order_items": [
        ["o1", 1, "p1", "s1", "2017-03-03 10:00:00", 100, 20],
        ["o2", 1, "p1", "s1", "2017-03-03 10:00:00", 100, 20],
        ["o3", 1, "p1", "s1", "2017-03-03 10:00:00", 100, 20],
        ["o3", 2, "p1", "s2", "2017-03-03 10:00:00", 100, 20],
        ["o4", 1, "p1", "s1", "2017-03-03 10:00:00", 100, 20],
        ["o5", 1, "p1", "s1", "2017-03-07 10:00:00", 100, 20],
    ],
    # seller zip loses its leading zero in the CSV, like the real file
    "sellers": [["s1", "1037", "sao paulo", "SP"], ["s2", "20000", "rio de janeiro", "RJ"]],
    "customers": [["c1", "u1", "20000", "rio de janeiro", "RJ"], ["c2", "u2", "20000", "niteroi", "RJ"]],
    "products": [["p1", "cama_mesa_banho", 10, 10, 1, 1500, 30, 20, 10]],
    "payments": [[o, 1, "credit_card", 1, 120] for o in ("o1", "o2", "o3", "o4", "o5")],
    "reviews": [["r1", "o1", 5, "", "", "2017-03-10", "2017-03-10 10:00:00"],
                ["r2", "o2", 1, "", "", "2017-03-13", "2017-03-13 10:00:00"]],
    "geolocation": [["01037", -23.54, -46.63, "sao paulo", "SP"], ["20000", -22.90, -43.20, "rio", "RJ"]],
}


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    for name, (fname, _) in ingest.FILES.items():
        with open(raw / fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEAD[name])
            w.writerows(ROWS[name])
    return ingest.build(raw, raw / "t.duckdb")


def q(con, sql):
    return con.sql(sql).df()


def test_only_single_seller_delivered_orders(con):
    ids = set(q(con, "SELECT order_id FROM shipments")["order_id"])
    assert ids == {"o1", "o2", "o5"}


def test_zip_padding_finds_coordinates(con):
    s = q(con, "SELECT * FROM shipments WHERE order_id = 'o1'").iloc[0]
    assert s["seller_zip"] == "01037"
    assert s["dq_issue"] is None or s["dq_issue"] != s["dq_issue"]  # NULL
    assert 300 < s["distance_km"] < 400  # Sao Paulo -> Rio


def test_late_flag_and_days(con):
    s = q(con, "SELECT order_id, is_late, late_vs_promise_d FROM shipments ORDER BY order_id").set_index("order_id")
    assert not s.loc["o1", "is_late"]
    assert s.loc["o2", "is_late"]
    # delivered 12th 09:00, promise ends 11th 00:00 -> 1.375 days late
    assert s.loc["o2", "late_vs_promise_d"] == pytest.approx(1.375)


def test_billable_weight_uses_volumetric(con):
    s = q(con, "SELECT billable_kg FROM shipments WHERE order_id = 'o1'").iloc[0]
    assert s["billable_kg"] == pytest.approx(1.5)  # 1.5 kg actual > 1.0 kg volumetric


def test_quality_flag(con):
    s = q(con, "SELECT order_id, dq_issue FROM shipments").set_index("order_id")
    assert s.loc["o5", "dq_issue"] == "handoff_before_purchase"
    clean = set(q(con, "SELECT order_id FROM clean_shipments")["order_id"])
    assert "o5" not in clean


def test_review_timing_kept(con):
    s = q(con, "SELECT order_id, review_answered_ts FROM shipments WHERE order_id = 'o2'").iloc[0]
    assert str(s["review_answered_ts"]).startswith("2017-03-13 10:00")
