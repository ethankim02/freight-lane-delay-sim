"""Rebuild everything: download -> DuckDB -> analyses -> results/, figures/, app/data/.

    python scripts/run_all.py            # download if missing, then run
    python scripts/run_all.py --no-download
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lanedelay import decompose, drivers, ingest, promise, reviews, tradeoff  # noqa: E402
from lanedelay.figures import make_figures  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
RESULTS, APP_DATA = ROOT / "results", ROOT / "app" / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "olist.duckdb")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--reps", type=int, default=30, help="demand paths per sourcing option")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    APP_DATA.mkdir(parents=True, exist_ok=True)

    if not a.no_download:
        ingest.download(a.raw)
    con = ingest.build(a.raw, a.db)
    s: dict = {}

    # 1. data quality and network KPIs (SQL)
    dq = con.sql("SELECT coalesce(dq_issue,'clean') AS status, count(*) AS shipments "
                 "FROM shipments GROUP BY 1 ORDER BY 2 DESC").df()
    dq.to_csv(RESULTS / "data_quality.csv", index=False)
    s["orders_total"] = int(con.sql("SELECT count(*) FROM raw_orders").fetchall()[0][0])
    s["orders_delivered"] = int(con.sql(
        "SELECT count(*) FROM raw_orders WHERE order_status='delivered'").fetchall()[0][0])
    s["shipments_clean"] = int(dq.loc[dq.status == "clean", "shipments"].iloc[0])
    lanes = con.sql("SELECT * FROM lane_scorecard ORDER BY shipments DESC").df()
    lanes.to_csv(RESULTS / "lane_scorecard.csv", index=False)
    lanes.to_parquet(APP_DATA / "lane_scorecard.parquet", index=False)
    monthly = con.sql("SELECT * FROM monthly_kpis ORDER BY month").df()
    monthly.to_csv(RESULTS / "monthly_kpis.csv", index=False)
    monthly.to_parquet(APP_DATA / "monthly_kpis.parquet", index=False)

    df = decompose.load(con)
    s["late_rate"] = float(df["is_late"].mean())
    s["seller_missed_sla_rate"] = float(df["seller_missed_sla"].mean())

    # 2. where late days come from
    alloc = decompose.allocate(df)
    s["decomposition_max_identity_error_d"] = float(
        (alloc[["seller_gap", "carrier_gap", "promise_gap"]].sum(axis=1) - df["late_vs_promise_d"]).abs().max())
    net = decompose.summarize(df, alloc)
    net.to_csv(RESULTS / "late_days_by_cause.csv", index=False)
    s["late_day_share"] = {c: float(net[c].iloc[0]) for c in decompose.CAUSES}
    late = alloc[df["is_late"].astype(bool)]
    s["dominant_cause_share"] = late["dominant_cause"].value_counts(normalize=True).round(4).to_dict()
    by_lane = decompose.summarize(df, alloc, by="lane").query("shipments >= 300").reset_index()
    by_lane.sort_values("late_days_per_100", ascending=False).to_csv(
        RESULTS / "late_days_by_cause_lane.csv", index=False)
    by_lane.to_parquet(APP_DATA / "late_days_by_cause_lane.parquet", index=False)
    by_month = decompose.summarize(df.assign(month=df["purchase_month"].astype(str)), alloc, by="month").reset_index()
    by_month.to_csv(RESULTS / "late_days_by_cause_month.csv", index=False)
    by_month.to_parquet(APP_DATA / "late_days_by_cause_month.parquet", index=False)

    # 3. what drives carrier transit time
    x = drivers.features(df)
    model, metrics, _ = drivers.fit(x)
    s["transit_model"] = metrics
    idx_model, idx = drivers.transit_index(x)
    idx.to_csv(RESULTS / "transit_index.csv", index=False)
    idx.to_parquet(APP_DATA / "transit_index.parquet", index=False)
    eff = pd.concat([
        drivers.effects(idx_model, {"strike": "Truckers' strike (May 2018)",
                                    "black_friday": "Black Friday peak (beyond month effect)"}),
        drivers.effects(model, {"handoff_late_week": "Handed over Thu-Sun",
                                "customer_in_capital": "Customer in a state capital",
                                "surge": "Weekly volume +100% vs trailing 8 weeks",
                                "log_kg": "Billable weight x2.72"}),
    ])
    eff.to_csv(RESULTS / "transit_effects.csv", index=False)
    s["transit_effects_pct"] = dict(zip(eff["term"], eff["pct_change"].round(1)))
    s["distance_elasticity"] = float(model.params["log_km"])

    # 4. promise dates as safety time
    px = promise.prepare(df)
    front = promise.frontier(px)
    front.to_csv(RESULTS / "promise_frontier.csv", index=False)
    s["promise_matched"] = {r: promise.matched(front, r)
                            for r in ("static lane quantile", "rolling lane quantile")}
    # month by month, with each rule tuned to keep Olist's overall on-time rate
    qs = {r: s["promise_matched"][r]["q_equivalent"] for r in s["promise_matched"]}
    pm = promise.monthly(px, qs["static lane quantile"], qs["rolling lane quantile"]).reset_index()
    pm.to_csv(RESULTS / "promise_monthly.csv", index=False)
    s["promise_worst_month_on_time"] = {
        "olist": float(pm["olist_on_time"].min()),
        "static": float(pm["static_on_time"].min()),
        "rolling": float(pm["rolling_on_time"].min()),
    }

    # 5. what lateness costs in reviews
    rx = reviews.prepare(df)
    rb = reviews.by_bucket(rx)
    rb.to_csv(RESULTS / "reviews_by_lateness.csv", index=False)
    ra = reviews.adjusted(rx)
    ra.to_csv(RESULTS / "reviews_adjusted_gap.csv", index=False)
    s["review_gap_late_4plus"] = {r.bucket: round(float(r.gap), 3)
                                  for r in ra.query("outcome == 'review_score'").itertuples()}

    # 6. sourcing trade-off: freight vs safety stock, replayed on 2018 lead times
    dests = [d for d in sorted(df["customer_state"].unique()) if len(tradeoff.options(df, d)) >= 2]
    item = tradeoff.Item()
    comp = pd.concat([tradeoff.compare(df, d, item, reps=a.reps) for d in dests], ignore_index=True)
    comp.to_csv(RESULTS / "sourcing_options.csv", index=False)
    s["sourcing"] = {
        "item": item.__dict__, "destinations": dests,
        "cheapest_freight_also_cheapest_total": float(np.mean([
            g.loc[g["freight_per_unit"].idxmin(), "origin"] == g.loc[g["cost_per_unit"].idxmin(), "origin"]
            for _, g in comp.groupby("dest")])),
        "cycle_service_target": item.csl,
        "cycle_service_normal_mean": float(comp["cycle_service_normal"].mean()),
        "cycle_service_empirical_mean": float(comp["cycle_service_empirical"].mean()),
        "cycle_service_recent_mean": float(comp["cycle_service_recent"].mean()),
        **{f"options_below_93pct_{k}": int((comp[f"cycle_service_{k}"] < 0.93).sum())
           for k in ("normal", "empirical", "recent")},
        "options": int(len(comp)),
    }
    sens = []
    for v in (20, 50, 150, 500, 1500):
        for d in dests:
            c = tradeoff.compare(df, d, replace(item, unit_value=v), reps=5)
            for r in c.itertuples():
                sens.append({"unit_value": v, "dest": d, "origin": r.origin,
                             "cost_per_unit": r.cost_per_unit, "rank": r.Index + 1})
    pd.DataFrame(sens).to_csv(RESULTS / "sourcing_sensitivity.csv", index=False)

    # small slice of real shipments so the app can re-run the trade-off live
    keep = df[df["customer_state"].isin(dests)][
        ["seller_state", "customer_state", "purchase_ts", "order_to_delivery_d",
         "freight_value", "billable_kg"]]
    keep = keep.merge(comp[["origin", "dest"]].rename(
        columns={"origin": "seller_state", "dest": "customer_state"}))
    keep.to_parquet(APP_DATA / "sourcing_shipments.parquet", index=False)

    (RESULTS / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    make_figures(RESULTS, ROOT / "figures")
    print(json.dumps(s, indent=2, default=float))


if __name__ == "__main__":
    main()
