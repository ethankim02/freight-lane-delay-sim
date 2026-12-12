"""What a late delivery costs in customer reviews.

Raw averages by how late the parcel was, then a regression that holds lane,
product category, order value and purchase month fixed, so the late penalty
is not just "remote lanes and bulky categories get worse reviews anyway".
This is still an association: we cannot rule out that some other trait of a
late order (a bad seller, say) also drives the low score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BUCKETS = ["early 8+ d", "early 1-7 d", "on promise day", "late 1-3 d", "late 4-7 d", "late 8+ d"]


def bucket(late_d: pd.Series) -> pd.Series:
    # late_vs_promise_d is delivered minus end of promise day; (-1, 0] means delivered on the day
    bins = [-np.inf, -8, -1, 0, 3, 7, np.inf]
    return pd.cut(late_d, bins=bins, labels=BUCKETS, right=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    x = df[df["review_score"].notna()].copy()
    x["bucket"] = bucket(x["late_vs_promise_d"])
    x["one_star"] = (x["review_score"] == 1).astype(float)
    x["log_value"] = np.log1p(x["goods_value"])
    top_lanes = x["lane"].value_counts().index[:40]
    x["lane_g"] = np.where(x["lane"].isin(top_lanes), x["lane"], "other")
    top_cat = x["category"].value_counts().index[:30]
    x["cat_g"] = np.where(x["category"].isin(top_cat), x["category"].fillna("unknown"), "other")
    x["month"] = pd.to_datetime(x["purchase_ts"]).dt.to_period("M").astype(str)
    return x


def by_bucket(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby("bucket", observed=True)
    return pd.DataFrame({
        "shipments": g.size(),
        "avg_review": g["review_score"].mean(),
        "one_star_rate": g["one_star"].mean(),
    }).reset_index()


def adjusted(x: pd.DataFrame) -> pd.DataFrame:
    """Review-score gap of each bucket vs 'early 1-7 d', holding lane, category, value and month fixed."""
    f = ("{y} ~ C(bucket, Treatment('early 1-7 d')) + C(lane_g) + C(cat_g) + log_value + C(month)"
         " + items")
    rows = []
    for y in ("review_score", "one_star"):
        m = smf.ols(f.format(y=y), data=x).fit(cov_type="HC1")
        for b in BUCKETS:
            if b == "early 1-7 d":
                continue
            k = f"C(bucket, Treatment('early 1-7 d'))[T.{b}]"
            lo, hi = m.conf_int().loc[k]
            rows.append({"outcome": y, "bucket": b, "gap": m.params[k], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
