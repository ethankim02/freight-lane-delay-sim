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
    s["late_day_share"] = {c: float(net[c].iloc[0]) for c in decompose.CAUSES}
    late = alloc[df["is_late"].astype(bool)]
    alloc90 = decompose.allocate(df, norm="p90_transit_d")
    net90 = decompose.summarize(df, alloc90)
    pd.concat([net.assign(benchmark="lane median transit"), net90.assign(benchmark="lane p90 transit")]) \
        .to_csv(RESULTS / "late_days_by_cause.csv", index=False)
    s["late_day_share_p90_benchmark"] = {c: float(net90[c].iloc[0]) for c in decompose.CAUSES}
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
    s["transit_index"] = dict(zip(idx["month"], idx["index_vs_2017"].round(3)))
    idx.to_parquet(APP_DATA / "transit_index.parquet", index=False)
    eff = pd.concat([
        drivers.effects(idx_model, {"strike": "Truckers' strike (May 2018)",
                                    "black_friday": "Black Friday peak (beyond month effect)"}),
        drivers.effects(model, {"handoff_late_week": "Handed over Thu-Sun (vs Mon-Wed)",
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
    s["promise_on_test_frontier"] = {r: promise.matched(front, r) for r in promise.RULES}
    chosen = promise.choose_and_test(px)
    chosen.to_csv(RESULTS / "promise_chosen_on_validation.csv", index=False)
    s["promise_chosen_on_validation"] = chosen.set_index("rule")[
        ["q_chosen_on_validation", "on_time", "mean_promise_d", "days_shorter_than_olist",
         "on_time_vs_olist_pts"]].to_dict(orient="index")
    qs = chosen.set_index("rule")["q_chosen_on_validation"]
    pm = promise.monthly(px, qs["static lane quantile"], qs["rolling lane quantile"]).reset_index()
    pm.to_csv(RESULTS / "promise_monthly.csv", index=False)
    s["promise_worst_month_on_time"] = {
        "olist": float(pm["olist_on_time"].min()),
        "static": float(pm["static_on_time"].min()),
        "rolling": float(pm["rolling_on_time"].min()),
    }
    # orders bought in the test window that never arrived are outside the delivered set
    undelivered = con.sql("""
        SELECT count(*) FILTER (WHERE order_status NOT IN ('delivered', 'canceled', 'unavailable')),
               count(*) FILTER (WHERE order_status = 'delivered')
        FROM raw_orders
        WHERE order_purchase_timestamp >= DATE '2018-01-01' AND order_purchase_timestamp < DATE '2018-07-01'
    """).fetchall()[0]
    s["promise_test_undelivered_orders"] = {"not_delivered": int(undelivered[0]), "delivered": int(undelivered[1])}

    # 5. what lateness costs in reviews
    rx = reviews.prepare(df)
    rb = reviews.by_bucket(rx)
    rb.to_csv(RESULTS / "reviews_by_lateness.csv", index=False)
    ra = reviews.adjusted(rx).query("n_in_bucket >= 30")
    ra.to_csv(RESULTS / "reviews_adjusted_gap.csv", index=False)
    late = rx[rx["late_vs_promise_d"] > 3]
    s["reviews"] = {
        "share_of_4plus_late_reviewed_before_delivery": float(1 - late["reviewed_after_delivery"].mean()),
        "gap_vs_early_within_seller": {
            f"{r.sample} | {r.bucket}": [round(float(r.gap), 2), round(float(r.ci_low), 2), round(float(r.ci_high), 2)]
            for r in ra.query("outcome == 'review_score'").itertuples()},
    }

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
        "nearest_origin_always_cheapest": bool(all(
            g.iloc[0]["origin"] == g.iloc[0]["dest"] for _, g in comp.groupby("dest"))),
        "simulated_cycles_per_option": int(comp["cycles_empirical"].median()),
        **{k: {"pooled_cycle_service": float(1 - comp[f"stockout_cycles_{k}"].sum() / comp[f"cycles_{k}"].sum()),
               "options_below_93pct": int((comp[f"cycle_service_{k}"] < 0.93).sum()),
               "total_safety_stock_units": float(comp[f"ss_{k}_units"].sum())}
           for k in ("normal", "empirical", "recent")},
        "options": int(len(comp)),
        "normal_vs_empirical_total_ss": float(comp["ss_normal_units"].sum() / comp["ss_empirical_units"].sum()),
        "ss_units_by_option": {f"{r.origin}>{r.dest}": {"normal": round(r.ss_normal_units, 2),
                                                        "empirical": round(r.ss_empirical_units, 2),
                                                        "hindsight": round(r.ss_hindsight_units, 2),
                                                        "cycle_service_empirical": round(r.cycle_service_empirical, 4),
                                                        "cycle_service_normal": round(r.cycle_service_normal, 4)}
                               for r in comp.itertuples()},
        "hindsight_cheapest_same_as_planned": bool(all(
            g.sort_values("cost_per_unit_hindsight").iloc[0]["origin"] == g.iloc[0]["origin"]
            for _, g in comp.groupby("dest"))),
    }
    sens = []
    for v in (20, 50, 150, 500, 1500):
        for d in dests:
            c = tradeoff.compare(df, d, replace(item, unit_value=v), reps=a.reps)
            c["rank_hindsight"] = c["cost_per_unit_hindsight"].rank(method="first").astype(int)
            for r in c.itertuples():
                sens.append({"unit_value": v, "dest": d, "origin": r.origin,
                             "cost_per_unit": r.cost_per_unit, "rank": r.Index + 1,
                             "cycle_service_empirical": r.cycle_service_empirical,
                             "cost_per_unit_hindsight": r.cost_per_unit_hindsight,
                             "rank_hindsight": r.rank_hindsight})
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
