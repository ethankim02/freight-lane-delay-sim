"""What makes carrier transit run long? A regression on log transit days.

The model is fit on shipments handed to the carrier in 2017 and scored on
2018, so the reported fit is out of sample. Coefficients are associations in
observational data, not causal effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Brazil's national truckers' strike blocked highways from 21 May 2018 and
# was winding down by 31 May 2018.
STRIKE = (pd.Timestamp("2018-05-21"), pd.Timestamp("2018-06-01"))
# Black Friday 2017 was 24 Nov; carriers worked through the backlog after it.
BLACK_FRIDAY = (pd.Timestamp("2017-11-24"), pd.Timestamp("2017-12-08"))
SPLIT = pd.Timestamp("2018-01-01")

_SHARED = "log_km + customer_in_capital + log_kg + handoff_late_week + surge + black_friday"
# forecasting model: origin region x destination region cells (25), plus distance
FORMULA = "log_transit ~ C(region_lane, Treatment('SE>SE')) + " + _SHARED
# all data, with lane fixed effects, the strike and a dummy per handoff month: the
# month dummies give a "mix-adjusted transit index" (how fast the network was that
# month on the same lane, for the same distance, parcel size and weekday)
INDEX_FORMULA = "log_transit ~ C(lane_fe) + " + _SHARED + " + strike + C(handoff_month)"
LANE_FE_MIN = 100  # lanes with fewer shipments share their region-to-region cell


def features(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["log_transit"] = np.log(df["transit_d"].clip(lower=0.25))
    x["log_km"] = np.log(df["distance_km"].clip(lower=5))
    x["customer_region"] = df["customer_region"]
    x["region_lane"] = df["region_lane"]
    n_lane = df["lane"].map(df["lane"].value_counts())
    x["lane_fe"] = np.where(n_lane >= LANE_FE_MIN, df["lane"], "rare:" + df["region_lane"])
    x["customer_in_capital"] = df["customer_in_capital"].astype(int)
    x["log_kg"] = np.log1p(df["billable_kg"].fillna(df["billable_kg"].median()))
    handoff = pd.to_datetime(df["handoff_ts"])
    dow = handoff.dt.day_of_week
    x["handoff_late_week"] = (dow >= 3).astype(int)  # Thu-Sun vs Mon-Wed: the parcel sits over a weekend
    # network volume this week relative to the previous 8 weeks
    week = handoff.dt.to_period("W").dt.start_time
    counts = week.value_counts().sort_index()
    full = counts.reindex(pd.date_range(counts.index.min(), counts.index.max(), freq="7D"), fill_value=0)
    base = full.shift(1).rolling(8, min_periods=4).mean()
    surge = (full / base).clip(upper=3).fillna(1.0)
    x["surge"] = week.map(surge).fillna(1.0).to_numpy()
    expected_end = handoff + pd.to_timedelta(df["median_transit_d"], unit="D")
    x["strike"] = ((handoff < STRIKE[1]) & (expected_end >= STRIKE[0])).astype(int)
    x["black_friday"] = handoff.between(*BLACK_FRIDAY).astype(int)
    x["handoff_ts"] = handoff
    x["handoff_day"] = handoff.dt.normalize()
    x["handoff_month"] = handoff.dt.strftime("%Y-%m")
    x["lane"] = df["lane"]
    x["median_transit_d"] = df["median_transit_d"]
    x["transit_d"] = df["transit_d"]
    return x


def _cluster_by_day(data: pd.DataFrame) -> dict:
    """Parcels handed over on the same day share weather, strikes and hub backlogs,
    so their errors are not independent: cluster standard errors by handoff day."""
    return {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(data["handoff_day"])[0]}}


def fit(x: pd.DataFrame):
    train = x[x["handoff_ts"] < SPLIT]
    test = x[x["handoff_ts"] >= SPLIT]
    model = smf.ols(FORMULA, data=train).fit(**_cluster_by_day(train))
    pred_median = np.exp(model.predict(test))       # exp of a log-scale mean = a median
    lane_med_train = train.groupby("lane")["transit_d"].median()
    naive = test["lane"].map(lane_med_train).fillna(train["transit_d"].median())
    smear = np.mean(np.exp(model.resid))  # Duan smearing for the log back-transform
    metrics = {
        "train_n": int(len(train)), "test_n": int(len(test)),
        "train_r2_log": float(model.rsquared),
        "test_r2_log": float(1 - np.sum((test["log_transit"] - model.predict(test)) ** 2)
                             / np.sum((test["log_transit"] - test["log_transit"].mean()) ** 2)),
        # MAE is minimised by the median, so score the median forecast (no smearing)
        "test_mae_days_model": float(np.mean(np.abs(test["transit_d"] - pred_median))),
        "test_mae_days_model_mean_forecast": float(np.mean(np.abs(test["transit_d"] - pred_median * smear))),
        "test_mae_days_lane_median": float(np.mean(np.abs(test["transit_d"] - naive))),
    }
    base_log = np.log(naive.clip(lower=0.25))
    metrics["test_r2_log_lane_median"] = float(
        1 - np.sum((test["log_transit"] - base_log) ** 2)
        / np.sum((test["log_transit"] - test["log_transit"].mean()) ** 2))
    metrics["test_median_actual_d"] = float(test["transit_d"].median())
    metrics["test_median_pred_d"] = float(pred_median.median())
    return model, metrics, test.assign(pred_median_d=pred_median, pred_mean_d=pred_median * smear)


def transit_index(x: pd.DataFrame, min_shipments: int = 300):
    """Fit INDEX_FORMULA on every month with enough shipments; return (model, index table)."""
    counts = x["handoff_month"].value_counts()
    keep = x[x["handoff_month"].isin(counts[counts >= min_shipments].index)]
    ref = sorted(keep["handoff_month"].unique())[0]
    model = smf.ols(INDEX_FORMULA.replace("C(handoff_month)", f"C(handoff_month, Treatment('{ref}'))"),
                    data=keep).fit(**_cluster_by_day(keep))
    rows = [{"month": ref, "coef": 0.0}]
    for m in sorted(keep["handoff_month"].unique())[1:]:
        rows.append({"month": m, "coef": model.params[f"C(handoff_month, Treatment('{ref}'))[T.{m}]"]})
    idx = pd.DataFrame(rows)
    base = idx.loc[idx["month"].str.startswith("2017"), "coef"].mean()
    idx["index_vs_2017"] = np.exp(idx["coef"] - base)  # 1.0 = average 2017 month
    idx["shipments"] = idx["month"].map(counts)
    idx["raw_median_transit_d"] = idx["month"].map(keep.groupby("handoff_month")["transit_d"].median())
    return model, idx


def effects(model, terms: dict[str, str]) -> pd.DataFrame:
    """Coefficient -> % change in transit days, with 95% CI."""
    ci = model.conf_int()
    rows = []
    for term, label in terms.items():
        b = model.params[term]
        lo, hi = ci.loc[term]
        rows.append({"term": term, "label": label, "pct_change": 100 * (np.exp(b) - 1),
                     "ci_low": 100 * (np.exp(lo) - 1), "ci_high": 100 * (np.exp(hi) - 1),
                     "p_value": float(model.pvalues[term])})
    return pd.DataFrame(rows)
