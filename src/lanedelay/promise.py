"""How many days should each lane promise? Safety *time* instead of safety stock.

A promise of k days is kept when the parcel arrives within k calendar days of
purchase. Setting k at the q-quantile of the lane's past order-to-delivery
times is the time version of a safety-stock rule: higher q = more buffer =
fewer broken promises but a slower-looking offer.

Two rules are scored out of sample against Olist's own promise:
- static:  quantiles fit once on 2017 purchases;
- rolling: each month refits on purchases from the 6 months that ended one
           month earlier (so every order in the fit window has had time to arrive).
Test orders are purchases from 2018-01-01 to 2018-06-30; later purchases are
dropped because the data ends on 2018-08-29 and slow ones would be missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEST_START, TEST_END = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-07-01")
FIT_START = pd.Timestamp("2017-01-01")
MIN_OBS = 50
QUANTILES = [0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["lane", "region_lane", "purchase_ts", "delivered_ts", "promised_d", "is_late"]].copy()
    x["purchase_ts"] = pd.to_datetime(x["purchase_ts"])
    x["delivery_cal_d"] = (pd.to_datetime(x["delivered_ts"]).dt.normalize()
                           - x["purchase_ts"].dt.normalize()).dt.days
    return x


def quantile_table(fit: pd.DataFrame, q: float) -> tuple[pd.Series, pd.Series, float]:
    lane = fit.groupby("lane")["delivery_cal_d"].agg(["size", lambda s: s.quantile(q)])
    lane.columns = ["n", "k"]
    reg = fit.groupby("region_lane")["delivery_cal_d"].agg(["size", lambda s: s.quantile(q)])
    reg.columns = ["n", "k"]
    return (np.ceil(lane.loc[lane["n"] >= MIN_OBS, "k"]), np.ceil(reg.loc[reg["n"] >= MIN_OBS, "k"]),
            float(np.ceil(fit["delivery_cal_d"].quantile(q))))


def promise_days(test: pd.DataFrame, fit: pd.DataFrame, q: float) -> pd.Series:
    lane_k, reg_k, glob = quantile_table(fit, q)
    k = test["lane"].map(lane_k)
    k = k.fillna(test["region_lane"].map(reg_k))
    return k.fillna(glob)


def static_rule(x: pd.DataFrame, q: float) -> pd.Series:
    fit = x[(x["purchase_ts"] >= FIT_START) & (x["purchase_ts"] < TEST_START)]
    test = x[(x["purchase_ts"] >= TEST_START) & (x["purchase_ts"] < TEST_END)]
    return promise_days(test, fit, q)


def rolling_rule(x: pd.DataFrame, q: float, window_months: int = 6, gap_months: int = 1) -> pd.Series:
    test = x[(x["purchase_ts"] >= TEST_START) & (x["purchase_ts"] < TEST_END)]
    out = []
    for month_start, part in test.groupby(test["purchase_ts"].dt.to_period("M").dt.start_time):
        fit_end = month_start - pd.DateOffset(months=gap_months)
        fit_start = fit_end - pd.DateOffset(months=window_months)
        fit = x[(x["purchase_ts"] >= fit_start) & (x["purchase_ts"] < fit_end)]
        out.append(promise_days(part, fit, q))
    return pd.concat(out).loc[test.index]


def score(test: pd.DataFrame, k: pd.Series) -> dict:
    kept = test["delivery_cal_d"] <= k
    return {"on_time": float(kept.mean()), "mean_promise_d": float(k.mean()),
            "median_promise_d": float(k.median()), "n": int(len(test))}


def frontier(x: pd.DataFrame) -> pd.DataFrame:
    test = x[(x["purchase_ts"] >= TEST_START) & (x["purchase_ts"] < TEST_END)]
    rows = [{"rule": "Olist actual", "q": np.nan, **score(test, test["promised_d"].astype(float))}]
    for q in QUANTILES:
        rows.append({"rule": "static lane quantile", "q": q, **score(test, static_rule(x, q))})
        rows.append({"rule": "rolling lane quantile", "q": q, **score(test, rolling_rule(x, q))})
    return pd.DataFrame(rows)


def matched(front: pd.DataFrame, rule: str) -> dict:
    """Average promise `rule` needs to keep Olist's on-time rate, interpolated along its frontier."""
    base = front[front["rule"] == "Olist actual"].iloc[0]
    g = front[front["rule"] == rule].sort_values("on_time")
    target = base["on_time"]
    if not (g["on_time"].min() <= target <= g["on_time"].max()):
        return {"rule": rule, "mean_promise_d": None}
    need = float(np.interp(target, g["on_time"], g["mean_promise_d"]))
    q = float(np.interp(target, g["on_time"], g["q"]))
    return {"rule": rule, "q_equivalent": q, "on_time": float(target), "mean_promise_d": need,
            "days_shorter_than_olist": float(base["mean_promise_d"] - need),
            "olist_mean_promise_d": float(base["mean_promise_d"])}


def monthly(x: pd.DataFrame, q_static: float, q_rolling: float | None = None) -> pd.DataFrame:
    test = x[(x["purchase_ts"] >= TEST_START) & (x["purchase_ts"] < TEST_END)].copy()
    test["static_k"] = static_rule(x, q_static)
    test["rolling_k"] = rolling_rule(x, q_static if q_rolling is None else q_rolling)
    test["month"] = test["purchase_ts"].dt.strftime("%Y-%m")
    g = test.groupby("month")
    return pd.DataFrame({
        "olist_on_time": g.apply(lambda t: (t["delivery_cal_d"] <= t["promised_d"]).mean()),
        "olist_promise_d": g["promised_d"].mean(),
        "static_on_time": g.apply(lambda t: (t["delivery_cal_d"] <= t["static_k"]).mean()),
        "static_promise_d": g["static_k"].mean(),
        "rolling_on_time": g.apply(lambda t: (t["delivery_cal_d"] <= t["rolling_k"]).mean()),
        "rolling_promise_d": g["rolling_k"].mean(),
        "shipments": g.size(),
    })
