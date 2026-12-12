"""What a late delivery costs in customer reviews.

Olist sends its satisfaction survey the day after delivery, or just after the
promise date if the parcel has not come. So most reviews of late orders were
answered while the parcel was still missing: they measure "not received by the
promise date", not "arrived late". The analysis keeps the two apart:

- `reviewed_after_delivery`: review answered after the delivery timestamp;
  these customers had the parcel in hand when they scored it.
- before-delivery reviews of late orders are the cost of a broken promise
  while the customer is still waiting.

The adjusted gaps come from a regression with seller fixed effects (each
seller compared with itself), plus lane, category, order value, item count and
purchase month, with errors clustered by seller. Still an association: a late
parcel may also be damaged or incomplete, which the data does not record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices

BUCKETS = ["early 8+ d", "early 1-7 d", "on promise day", "late 1-3 d", "late 4-7 d", "late 8+ d"]
REF = "early 1-7 d"


def bucket(late_d: pd.Series) -> pd.Series:
    # late_vs_promise_d is delivered minus end of promise day; (-1, 0] means delivered on the day
    bins = [-np.inf, -8, -1, 0, 3, 7, np.inf]
    return pd.cut(late_d, bins=bins, labels=BUCKETS, right=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df[df["review_score"].notna() & df["review_answered_ts"].notna()].copy()
    x["bucket"] = bucket(x["late_vs_promise_d"])
    x["one_star"] = (x["review_score"] == 1).astype(float)
    x["reviewed_after_delivery"] = (pd.to_datetime(x["review_answered_ts"])
                                    > pd.to_datetime(x["delivered_ts"]))
    x["log_value"] = np.log1p(x["goods_value"])
    top_lanes = x["lane"].value_counts().index[:40]
    x["lane_g"] = np.where(x["lane"].isin(top_lanes), x["lane"], "other")
    top_cat = x["category"].value_counts().index[:30]
    x["cat_g"] = np.where(x["category"].isin(top_cat), x["category"].fillna("unknown"), "other")
    x["month"] = pd.to_datetime(x["purchase_ts"]).dt.to_period("M").astype(str)
    return x


def by_bucket(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby(["bucket", "reviewed_after_delivery"], observed=True)
    out = pd.DataFrame({"shipments": g.size(), "avg_review": g["review_score"].mean(),
                        "one_star_rate": g["one_star"].mean()}).reset_index()
    tot = x.groupby("bucket", observed=True).size()
    out["share_of_bucket"] = out["shipments"] / out["bucket"].map(tot).astype(float)
    return out


def _within_seller_ols(x: pd.DataFrame, y: str):
    f = (f"{y} ~ C(bucket, Treatment('{REF}')) + C(lane_g) + C(cat_g) + log_value + items + C(month)")
    Y, X = dmatrices(f, x, return_type="dataframe")
    X = X.drop(columns="Intercept")
    seller = x.loc[Y.index, "seller_id"]
    keep = seller.map(seller.value_counts()) > 1   # one-review sellers carry no within-seller info
    Y, X, seller = Y[keep], X[keep], seller[keep]
    Yd = Y - Y.groupby(seller.to_numpy()).transform("mean")
    Xd = X - X.groupby(seller.to_numpy()).transform("mean")
    Xd = Xd.loc[:, Xd.abs().sum() > 0]
    return sm.OLS(Yd, Xd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(seller)[0]}), int(keep.sum())


def adjusted(x: pd.DataFrame) -> pd.DataFrame:
    """Gap of each bucket vs 'early 1-7 d', within seller, for all reviews and after-delivery reviews."""
    rows = []
    for sample, data in (("all reviews", x), ("written after delivery", x[x["reviewed_after_delivery"]])):
        for y in ("review_score", "one_star"):
            m, n = _within_seller_ols(data, y)
            ci = m.conf_int()
            for b in BUCKETS:
                k = f"C(bucket, Treatment('{REF}'))[T.{b}]"
                if b == REF or k not in m.params:
                    continue
                rows.append({"sample": sample, "outcome": y, "bucket": b, "gap": m.params[k],
                             "ci_low": ci.loc[k, 0], "ci_high": ci.loc[k, 1],
                             "n_in_bucket": int((data["bucket"] == b).sum()), "n_model": n})
    return pd.DataFrame(rows)
