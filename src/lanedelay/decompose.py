"""Split each late delivery into the milestones that caused it.

For every shipment the lateness against the customer promise is an exact sum
of three signed gaps:

    delivered - promise_end
        = (handoff - shipping_limit)                       seller vs. its handoff deadline
        + (transit - lane median transit)                  carrier vs. the lane's normal
        + (shipping_limit + lane median transit - promise_end)   promise vs. that plan

The last term is positive when the promise was set tighter than a normal
handoff plus a normal transit allows. Part of a seller's late handoff can be
a slow payment approval (boletos clear in about a day), so that part is
split off as "approval".

A late shipment's late days are then shared out in proportion to the gaps
that were positive. Proportional sharing is a convention, not a causal
claim: it answers "which milestones ran over, and by how much".
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

CAUSES = ["approval", "seller", "carrier", "promise"]
CAUSE_LABELS = {
    "approval": "Payment approval slower than usual",
    "seller": "Seller handed off after its deadline",
    "carrier": "Carrier transit longer than the lane's median",
    "promise": "Promise tighter than a normal handoff + transit",
}


def load(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.sql("""
        SELECT s.*, n.median_transit_d, n.p90_transit_d, a.median_approval_d,
               (epoch(s.shipping_limit_ts) - epoch(s.promised_date + INTERVAL 1 DAY)) / 86400.0
                   AS limit_vs_promise_end_d
        FROM clean_shipments s
        JOIN lane_norms n USING (lane)
        LEFT JOIN approval_norms a ON a.payment_type IS NOT DISTINCT FROM s.payment_type
        ORDER BY s.order_id
    """).df()


def gaps(df: pd.DataFrame, norm: str = "median_transit_d") -> pd.DataFrame:
    """Signed gaps in days; their sum equals late_vs_promise_d exactly, whatever the transit norm."""
    out = pd.DataFrame(index=df.index)
    out["seller_gap"] = df["handoff_vs_sla_d"]
    out["carrier_gap"] = df["transit_d"] - df[norm]
    out["promise_gap"] = df["limit_vs_promise_end_d"] + df[norm]
    out["approval_excess"] = (df["approval_d"] - df["median_approval_d"].fillna(0)).clip(lower=0)
    return out


def allocate(df: pd.DataFrame, norm: str = "median_transit_d") -> pd.DataFrame:
    """Late days per cause for every shipment (zeros for on-time shipments)."""
    g = gaps(df, norm)
    seller_pos = g["seller_gap"].clip(lower=0)
    pos = pd.DataFrame({
        "approval": np.minimum(g["approval_excess"], seller_pos),
        "seller": seller_pos - np.minimum(g["approval_excess"], seller_pos),
        "carrier": g["carrier_gap"].clip(lower=0),
        "promise": g["promise_gap"].clip(lower=0),
    })
    late = df["late_vs_promise_d"].clip(lower=0)
    total = pos.sum(axis=1)
    share = pos.div(total.where(total > 0), axis=0).fillna(0.0)
    alloc = share.mul(late, axis=0)
    alloc.columns = [f"late_{c}_d" for c in CAUSES]
    alloc["dominant_cause"] = np.where(late > 0, pos.idxmax(axis=1), None)
    return pd.concat([g, alloc], axis=1)


def summarize(df: pd.DataFrame, alloc: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Share of late days by cause, overall or by a grouping column."""
    cols = [f"late_{c}_d" for c in CAUSES]
    x = pd.concat([df[[by] if isinstance(by, str) else (by or [])], alloc[cols]], axis=1)
    x["is_late"] = df["is_late"].astype(int)
    if by is None:
        tot = x[cols].sum()
        res = (tot / tot.sum()).rename(lambda c: c[5:-2]).to_frame("share_of_late_days").T
        res["late_rate"] = x["is_late"].mean()
        res["shipments"] = len(x)
        return res
    grp = x.groupby(by)
    tot = grp[cols].sum()
    res = tot.div(tot.sum(axis=1), axis=0).rename(columns=lambda c: c[5:-2])
    res["late_rate"] = grp["is_late"].mean()
    res["shipments"] = grp.size()
    res["late_days_per_100"] = 100 * tot.sum(axis=1) / grp.size()
    return res
