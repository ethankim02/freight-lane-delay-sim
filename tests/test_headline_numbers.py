"""Pin the README's headline numbers.

Two layers:
- `results/summary.json` is committed, so the README figures are checked against
  it on every run, CI included;
- tests marked `needs_db` recompute the main figures from the full data and
  are skipped when data/olist.duckdb has not been built (`make run`).
"""
import json
from pathlib import Path

import duckdb
import pytest

from lanedelay import decompose, drivers, promise

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "olist.duckdb"
needs_db = pytest.mark.skipif(not DB.exists(), reason="run `make run` first to build data/olist.duckdb")
S = json.loads((ROOT / "results" / "summary.json").read_text())


# --- README vs committed results (always runs) ---------------------------------

def test_summary_counts_and_identity():
    assert S["shipments_clean"] == 94_542
    assert S["late_rate"] == pytest.approx(0.0685, abs=5e-4)
    assert S["decomposition_max_identity_error_d"] < 1e-9
    assert S["late_day_share"]["carrier"] == pytest.approx(0.90, abs=0.005)
    assert S["late_day_share_p90_benchmark"]["carrier"] == pytest.approx(0.66, abs=0.005)


def test_summary_transit_model():
    m = S["transit_model"]
    assert m["test_mae_days_model"] == pytest.approx(4.43, abs=0.005)
    assert m["test_r2_log_lane_median"] == pytest.approx(0.37, abs=0.005)
    assert m["test_mae_days_lane_median"] == pytest.approx(4.54, abs=0.005)
    assert m["test_r2_log"] == pytest.approx(0.46, abs=0.005)
    e = S["transit_effects_pct"]
    assert e["strike"] == pytest.approx(38, abs=0.5)
    assert e["handoff_late_week"] == pytest.approx(15, abs=0.5)
    assert e["black_friday"] == pytest.approx(11, abs=0.5)


def test_summary_promise():
    st = S["promise_chosen_on_validation"]["static lane quantile"]
    assert st["on_time"] == pytest.approx(0.924, abs=5e-4)
    assert st["days_shorter_than_olist"] == pytest.approx(0.17, abs=0.01)
    assert S["promise_chosen_on_validation"]["Olist actual"]["on_time"] == pytest.approx(0.913, abs=5e-4)


def test_summary_reviews_and_sourcing():
    assert S["reviews"]["share_of_4plus_late_reviewed_before_delivery"] == pytest.approx(0.896, abs=5e-4)
    gap = S["reviews"]["gap_vs_early_within_seller"]["written after delivery | late 1-3 d"]
    assert gap == pytest.approx([-0.40, -0.47, -0.33], abs=0.005)
    src = S["sourcing"]
    assert src["options"] == 19
    assert src["empirical"]["pooled_cycle_service"] == pytest.approx(0.934, abs=5e-4)
    assert src["normal"]["pooled_cycle_service"] == pytest.approx(0.937, abs=5e-4)
    assert src["normal_vs_empirical_total_ss"] == pytest.approx(1.10, abs=0.005)
    assert src["hindsight_cheapest_same_as_planned"]
    rj = src["ss_units_by_option"]["RJ>RJ"]
    assert (rj["normal"], rj["empirical"]) == pytest.approx((60.2, 33.8), abs=0.05)
    assert rj["normal"] / rj["empirical"] == pytest.approx(1.78, abs=0.005)
    rs = src["ss_units_by_option"]["RS>SP"]
    assert rs["empirical"] == pytest.approx(30, abs=0.5)
    assert rs["cycle_service_empirical"] == pytest.approx(0.889, abs=5e-4)
    assert rs["hindsight"] == pytest.approx(38, abs=0.5)
    for lane, lo, hi in (("MG>RJ", 0.86, 0.87), ("PR>RJ", 0.89, 0.90), ("SP>RJ", 0.92, 0.93)):
        assert lo <= src["ss_units_by_option"][lane]["cycle_service_normal"] <= hi


def test_sourcing_rows_quoted_in_readme():
    import pandas as pd
    c = pd.read_csv(ROOT / "results" / "sourcing_options.csv").set_index(["dest", "origin"])
    assert c.loc[("RS", "PR"), "freight_per_unit"] == pytest.approx(5.11, abs=0.005)
    assert c.loc[("RS", "SP"), "freight_per_unit"] == pytest.approx(5.02, abs=0.005)
    assert c.loc[("RS", "SP"), "replay_lead_time_mean_d"] - c.loc[("RS", "PR"), "replay_lead_time_mean_d"] \
        == pytest.approx(2.7, abs=0.05)
    assert c.loc[("RS", "PR"), "cycle_service_empirical"] == pytest.approx(0.848, abs=5e-4)
    sens = pd.read_csv(ROOT / "results" / "sourcing_sensitivity.csv")
    rs = sens[(sens["dest"] == "SP") & (sens["origin"] == "RS")].set_index("unit_value")
    assert rs["rank"].to_dict() == {20: 6, 50: 6, 150: 6, 500: 3, 1500: 2}
    assert rs["rank_hindsight"].to_dict() == {20: 6, 50: 6, 150: 6, 500: 5, 1500: 3}
    pr = sens[(sens["dest"] == "RS") & (sens["origin"] == "PR")].set_index("unit_value")
    assert pr["rank_hindsight"].to_dict() == {20: 2, 50: 1, 150: 1, 500: 1, 1500: 1}


def test_summary_index_and_worst_months():
    ix = S["transit_index"]
    assert (ix["2018-02"], ix["2018-03"], ix["2018-08"]) == pytest.approx((1.32, 1.37, 0.71), abs=0.006)
    assert max(v for m, v in ix.items() if m.startswith("2017")) < ix["2018-02"]
    w = S["promise_worst_month_on_time"]
    assert (w["static"], w["olist"]) == pytest.approx((0.853, 0.809), abs=5e-4)
    assert S["promise_test_undelivered_orders"]["not_delivered"] == 604
    assert S["distance_elasticity"] == pytest.approx(0.36, abs=0.005)


# --- recomputed from the full data ----------------------------------------------

@pytest.fixture(scope="module")
def df():
    return decompose.load(duckdb.connect(str(DB), read_only=True))


@needs_db
def test_counts_and_late_rate(df):
    assert len(df) == 94_542
    assert df["is_late"].mean() == pytest.approx(0.0685, abs=5e-4)


@needs_db
def test_late_day_shares(df):
    s = decompose.summarize(df, decompose.allocate(df))
    assert s["carrier"].iloc[0] == pytest.approx(0.898, abs=0.002)
    s90 = decompose.summarize(df, decompose.allocate(df, "p90_transit_d"))
    assert s90["carrier"].iloc[0] == pytest.approx(0.656, abs=0.002)


@needs_db
def test_transit_mae_recomputed(df):
    _, m, _ = drivers.fit(drivers.features(df))
    assert m["test_mae_days_model"] == pytest.approx(S["transit_model"]["test_mae_days_model"], abs=1e-6)


@needs_db
def test_promise_recomputed(df):
    chosen = promise.choose_and_test(promise.prepare(df))
    st = chosen.set_index("rule").loc["static lane quantile"]
    assert st["on_time"] == pytest.approx(
        S["promise_chosen_on_validation"]["static lane quantile"]["on_time"], abs=1e-9)


def test_lane_and_review_rows_quoted_in_readme():
    import pandas as pd
    lanes = pd.read_csv(ROOT / "results" / "late_days_by_cause_lane.csv").set_index("lane")
    assert lanes.loc["SP>RJ", "late_days_per_100"] == pytest.approx(188, abs=0.5)
    assert lanes.loc["SP>RJ", "late_rate"] == pytest.approx(0.143, abs=5e-4)
    assert lanes.loc["SP>PI", "late_days_per_100"] == pytest.approx(237, abs=0.5)
    big = lanes[lanes["shipments"] >= 1000]
    assert big["late_days_per_100"].idxmax() == "SP>RJ"
    r = pd.read_csv(ROOT / "results" / "reviews_by_lateness.csv")
    before_late = r[(~r["reviewed_after_delivery"]) & r["bucket"].str.startswith("late")]
    assert before_late["avg_review"].between(1.6, 1.75).all()
    sens = pd.read_csv(ROOT / "results" / "sourcing_sensitivity.csv")
    rs = sens[sens["dest"] == "RS"].pivot(index="unit_value", columns="origin", values="cost_per_unit_hindsight")
    assert 1 - rs.loc[150, "PR"] / rs.loc[150, "SP"] == pytest.approx(0.04, abs=0.005)
    assert 0 < 1 - rs.loc[50, "PR"] / rs.loc[50, "SP"] < 0.01
