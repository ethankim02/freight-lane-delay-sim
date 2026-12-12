"""Lane delay & sourcing trade-off explorer.

    streamlit run app/streamlit_app.py

Reads only the small files in app/data/ (written by scripts/run_all.py), so it
runs without the raw Olist download.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lanedelay import tradeoff  # noqa: E402

DATA = ROOT / "app" / "data"
CAUSES = {"carrier": ("Carrier slower than lane norm", "#257de0"),
          "seller": ("Seller handed off late", "#f47230"),
          "promise": ("Promise tighter than plan", "#00b894"),
          "approval": ("Slow payment approval", "#f2a600")}
COSTS = {"freight": ("Freight", "#257de0"), "safety_stock": ("Safety stock", "#f47230"),
         "in_transit": ("In-transit stock", "#00b894"), "cycle_stock": ("Cycle stock", "#f2a600")}

st.set_page_config(page_title="Freight lane delays", layout="wide")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


st.title("Where Brazilian e-commerce parcels lose time, and what it costs")
st.caption("Real delivered orders from the Olist public dataset (2016-2018). "
           "Lane = seller state > customer state.")

tab_lanes, tab_time, tab_source = st.tabs(["Lane scorecard", "Transit over time", "Sourcing trade-off"])

with tab_lanes:
    cause = load("late_days_by_cause_lane")
    score = load("lane_scorecard")
    min_n = st.slider("Minimum shipments per lane", 300, 5000, 1000, step=100)
    c = cause[cause["shipments"] >= min_n].nlargest(15, "late_days_per_100").iloc[::-1]
    fig = go.Figure()
    for k, (label, color) in CAUSES.items():
        fig.add_bar(y=c["lane"], x=c[k] * c["late_days_per_100"], name=label, orientation="h",
                    marker_color=color,
                    hovertemplate="%{y}: %{x:.1f} late days per 100 shipments<extra>" + label + "</extra>")
    fig.update_layout(barmode="stack", height=480, xaxis_title="Late days per 100 shipments",
                      legend=dict(orientation="h", y=-0.15), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    cols = ["lane", "shipments", "median_km", "late_rate", "seller_missed_sla_rate", "transit_p50_d",
            "transit_p90_d", "lead_time_p95_d", "promised_p50_d", "freight_per_kg", "avg_review"]
    st.dataframe(score.loc[score["shipments"] >= min_n, [x for x in cols if x in score.columns]],
                 hide_index=True, width="stretch")

with tab_time:
    idx = load("transit_index")
    fig = px.line(idx, x="month", y="index_vs_2017", markers=True,
                  labels={"index_vs_2017": "Transit time vs avg 2017 month", "month": ""})
    fig.add_hline(y=1, line_dash="dot", line_color="#666666")
    fig.update_traces(line_color="#257de0")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Month effects from a log-transit regression with lane fixed effects that also holds "
               "distance, capital city, weight, weekday and volume surge fixed. 1.0 = average 2017 month.")
    m = load("late_days_by_cause_month")
    m = m[m["shipments"] >= 300]
    fig = px.line(m, x="month", y="late_rate", markers=True, labels={"late_rate": "Late rate", "month": ""})
    fig.update_traces(line_color="#f47230")
    fig.update_layout(height=300, yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

with tab_source:
    ships = load("sourcing_shipments")
    left, right = st.columns([1, 2])
    with left:
        dest = st.selectbox("Buyer's state", sorted(ships["customer_state"].unique()), index=2)
        item = tradeoff.Item()
        item = replace(
            item,
            unit_value=st.number_input("Item value (R$)", 5.0, 5000.0, item.unit_value, step=10.0),
            unit_kg=st.number_input("Billable kg per unit", 0.1, 30.0, item.unit_kg, step=0.5),
            daily_demand=st.number_input("Demand (units/day)", 0.5, 50.0, item.daily_demand, step=0.5),
            holding_rate=st.slider("Holding cost (% of value per year)", 5, 60, int(item.holding_rate * 100)) / 100,
            csl=st.slider("Target cycle service level", 0.80, 0.99, item.csl, step=0.01),
            order_cover_days=st.slider("Order every N days", 7, 60, item.order_cover_days),
        )
        st.caption("Item value, demand and holding rate are your assumptions. Lead times and freight "
                   "curves are real; safety stock is checked by replaying Jan-Jun 2018 lead times.")
    with right:
        res = tradeoff.compare(ships, dest, item, reps=8)
        annual = 365 * item.daily_demand
        fig = go.Figure()
        for k, (label, color) in COSTS.items():
            fig.add_bar(x=res["origin"], y=res[f"cost_{k}"] / annual, name=label, marker_color=color,
                        hovertemplate="%{x}: R$ %{y:.2f} per unit<extra>" + label + "</extra>")
        fig.update_layout(barmode="stack", height=380, yaxis_title="R$ per unit",
                          xaxis_title="Source from", margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
        best = res.iloc[0]
        st.markdown(f"**Cheapest origin for a buyer in {dest}: {best['origin']}**, "
                    f"R$ {best['cost_per_unit']:.2f} per unit, of which freight is "
                    f"R$ {best['freight_per_unit']:.2f}.")
        show = res[["origin", "lead_time_mean_d", "lead_time_p95_d", "replay_lead_time_mean_d",
                    "freight_per_unit", "ss_empirical_units", "cycle_service_normal",
                    "cycle_service_empirical", "cost_per_unit", "cost_per_unit_hindsight"]].rename(columns={
            "lead_time_mean_d": "lead time Jan-Nov 2017 (d)", "lead_time_p95_d": "p95 Jan-Nov 2017 (d)",
            "replay_lead_time_mean_d": "lead time 2018H1 (d)", "freight_per_unit": "freight/unit",
            "ss_empirical_units": "safety stock (units)", "cycle_service_normal": "service: normal formula",
            "cycle_service_empirical": "service: empirical", "cost_per_unit": "total/unit",
            "cost_per_unit_hindsight": "total/unit, stock that held 95% in 2018 (hindsight)"})
        st.dataframe(show.round(2), hide_index=True, width="stretch")
