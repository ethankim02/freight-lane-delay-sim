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
    assert m["test_mae_days_lane_median"] == pytest.approx(4.54, abs=0.005)
    assert m["test_r2_log"] == pytest.approx(0.46, abs=0.005)
    e = S["transit_effects_pct"]
    assert e["strike"] == pytest.approx(38, abs=0.5)
    assert e["handoff_late_week"] == pytest.approx(15, abs=0.5)


def test_summary_promise():
    st = S["promise_chosen_on_validation"]["static lane quantile"]
    assert st["on_time"] == pytest.approx(0.924, abs=5e-4)
    assert st["days_shorter_than_olist"] == pytest.approx(0.17, abs=0.01)
    assert S["promise_chosen_on_validation"]["Olist actual"]["on_time"] == pytest.approx(0.913, abs=5e-4)


def test_summary_reviews_and_sourcing():
    assert S["reviews"]["share_of_4plus_late_reviewed_before_delivery"] == pytest.approx(0.896, abs=5e-4)
    src = S["sourcing"]
    assert src["options"] == 19
    assert src["empirical"]["pooled_cycle_service"] == pytest.approx(0.940, abs=5e-4)
    assert src["normal"]["pooled_cycle_service"] == pytest.approx(0.941, abs=5e-4)
    assert src["hindsight_cheapest_same_as_planned"]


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
