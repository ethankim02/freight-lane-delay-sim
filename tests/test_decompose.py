import numpy as np
import pandas as pd
import pytest

from lanedelay import decompose


def frame(n=500, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "handoff_vs_sla_d": r.normal(-1, 2, n),
        "transit_d": r.gamma(3, 3, n),
        "median_transit_d": 8.0,
        "limit_vs_promise_end_d": r.normal(-15, 4, n),
        "approval_d": r.exponential(0.5, n),
        "median_approval_d": 0.1,
    })
    g = decompose.gaps(df)
    df["late_vs_promise_d"] = g[["seller_gap", "carrier_gap", "promise_gap"]].sum(axis=1)
    df["is_late"] = df["late_vs_promise_d"] > 0
    return df


def test_gaps_add_up_to_lateness():
    df = frame()
    g = decompose.gaps(df)
    total = df["handoff_vs_sla_d"] + df["transit_d"] - df["median_transit_d"] \
        + df["limit_vs_promise_end_d"] + df["median_transit_d"]
    assert np.allclose(g[["seller_gap", "carrier_gap", "promise_gap"]].sum(axis=1), total)


def test_allocation_conserves_late_days():
    df = frame()
    a = decompose.allocate(df)
    cols = [f"late_{c}_d" for c in decompose.CAUSES]
    assert np.allclose(a[cols].sum(axis=1), df["late_vs_promise_d"].clip(lower=0))
    assert (a[cols] >= 0).all().all()
    assert (a.loc[~df["is_late"], cols] == 0).all().all()


def test_single_cause_gets_everything():
    df = pd.DataFrame({"handoff_vs_sla_d": [-1.0], "transit_d": [14.0], "median_transit_d": [8.0],
                       "limit_vs_promise_end_d": [-10.0], "approval_d": [0.0], "median_approval_d": [0.0]})
    df["late_vs_promise_d"] = -1 + 6 + (-10 + 8)  # 3 days late, all from the carrier
    a = decompose.allocate(df)
    assert a["late_carrier_d"].iloc[0] == pytest.approx(3)
    assert a["dominant_cause"].iloc[0] == "carrier"


def test_summary_shares_sum_to_one():
    df = frame()
    s = decompose.summarize(df, decompose.allocate(df))
    assert s[decompose.CAUSES].sum(axis=1).iloc[0] == pytest.approx(1)


def test_identity_holds_for_any_transit_benchmark():
    df = frame()
    df["p90_transit_d"] = 14.0
    for norm in ("median_transit_d", "p90_transit_d"):
        a = decompose.allocate(df, norm)
        assert np.allclose(a[["seller_gap", "carrier_gap", "promise_gap"]].sum(axis=1), df["late_vs_promise_d"])
        cols = [f"late_{c}_d" for c in decompose.CAUSES]
        assert np.allclose(a[cols].sum(axis=1), df["late_vs_promise_d"].clip(lower=0))
    # a higher benchmark moves blame from the carrier to the promise
    s50 = decompose.summarize(df, decompose.allocate(df, "median_transit_d"))
    s90 = decompose.summarize(df, decompose.allocate(df, "p90_transit_d"))
    assert s90["carrier"].iloc[0] < s50["carrier"].iloc[0]
    assert s90["promise"].iloc[0] > s50["promise"].iloc[0]
