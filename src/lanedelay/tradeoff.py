"""Which origin should a buyer in one state source from, once safety stock is counted?

For a destination state, every origin state with enough history is an option.
Each option has a real freight curve (Olist freight charges vs. billable kg on
that lane) and a real lead-time distribution (purchase -> delivery). A long,
erratic lane needs more safety stock and more inventory in transit, so the
cheapest-freight origin is not automatically the cheapest landed cost.

Reorder points, all aimed at the same 95% cycle service, decided before
looking at the 2018 replay:
- empirical (primary, used for costs): simulated lead-time-demand quantile on
  lead times of purchases from Jan to Nov 2017 (December is left out so that no
  order is still in transit when the 2018 replay starts);
- normal: the textbook formula on the same mean and variance;
- recent: the empirical quantile on Jul-Nov 2017 only (a sensitivity check on
  the fit window; it includes the Black Friday peak).
Each is replayed on real lead times from 2018-01-01 to 2018-06-30.

A fourth number, `s_hindsight`, is the smallest reorder point that would have
reached 95% in that same replay. It uses the test period, so it is never a
policy: it only checks whether an option looks cheap because its 2017 reorder
point turned out too small (`cost_per_unit_hindsight`).

Freight is priced as parcels of up to 30 kg on Olist's consumer rates. A real
replenishment order of 50+ kg would usually move as LTL on a weight-break
tariff, so freight levels are a proxy; lane-to-lane differences are the signal.
Item value, demand, holding rate and order size are inputs, not data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .inventory import LeadTimeReplay, reorder_point_empirical, simulate_sq, ss_normal

FIT = (pd.Timestamp("2017-01-01"), pd.Timestamp("2017-12-01"))
RECENT = (pd.Timestamp("2017-07-01"), pd.Timestamp("2017-12-01"))
REPLAY = (pd.Timestamp("2018-01-01"), pd.Timestamp("2018-07-01"))
PARCEL_MAX_KG = 30.0


@dataclass
class Item:
    unit_kg: float = 2.0
    unit_value: float = 150.0        # R$
    daily_demand: float = 4.0        # Poisson mean, units/day
    holding_rate: float = 0.25       # per year, cost of capital + storage + obsolescence
    order_cover_days: int = 7        # Q = this many days of demand (weekly replenishment)
    csl: float = 0.95                # target chance of no stockout per order cycle


def freight_curve(lane_df: pd.DataFrame) -> tuple[float, float]:
    """Least-squares freight = a + b * billable_kg on parcels up to 30 kg."""
    x = lane_df[(lane_df["billable_kg"] > 0) & (lane_df["billable_kg"] <= PARCEL_MAX_KG)]
    A = np.column_stack([np.ones(len(x)), x["billable_kg"].to_numpy()])
    (a, b), *_ = np.linalg.lstsq(A, x["freight_value"].to_numpy(), rcond=None)
    return float(max(a, 0.0)), float(max(b, 0.0))


def freight_for(kg: float, a: float, b: float) -> float:
    parcels = int(np.ceil(kg / PARCEL_MAX_KG))
    return parcels * a + b * kg


def options(df: pd.DataFrame, dest: str, min_obs: int = 150) -> list[str]:
    x = df[df["customer_state"] == dest]
    p = pd.to_datetime(x["purchase_ts"])
    fit_n = x[(p >= FIT[0]) & (p < FIT[1])].groupby("seller_state").size()
    rep_n = x[(p >= REPLAY[0]) & (p < REPLAY[1])].groupby("seller_state").size()
    rec_n = x[(p >= RECENT[0]) & (p < RECENT[1])].groupby("seller_state").size()
    ok = fit_n[fit_n >= min_obs].index.intersection(rep_n[rep_n >= min_obs].index)
    ok = ok.intersection(rec_n[rec_n >= min_obs // 2].index)
    return sorted(ok, key=lambda o: -fit_n[o])


def evaluate(df: pd.DataFrame, origin: str, dest: str, item: Item = Item(),
             reps: int = 30, seed: int = 0) -> dict:
    lane = df[(df["seller_state"] == origin) & (df["customer_state"] == dest)].copy()
    lane["purchase_ts"] = pd.to_datetime(lane["purchase_ts"])
    fit = lane[(lane["purchase_ts"] >= FIT[0]) & (lane["purchase_ts"] < FIT[1])]
    recent = lane[(lane["purchase_ts"] >= RECENT[0]) & (lane["purchase_ts"] < RECENT[1])]
    rep = lane[(lane["purchase_ts"] >= REPLAY[0]) & (lane["purchase_ts"] < REPLAY[1])]
    L = fit["order_to_delivery_d"].to_numpy()
    d = item.daily_demand
    Q = int(round(d * item.order_cover_days))
    l_mean, l_var = float(L.mean()), float(L.var(ddof=1))
    L_rec = recent["order_to_delivery_d"].to_numpy()
    means = {"normal": l_mean, "empirical": l_mean, "recent": float(L_rec.mean())}

    s_norm = d * l_mean + ss_normal(d, d, l_mean, l_var, item.csl)  # Poisson: var = mean
    s_emp = reorder_point_empirical(L, d, item.csl, seed=seed)
    s_rec = reorder_point_empirical(L_rec, d, item.csl, seed=seed)
    a, b = freight_curve(fit)
    freight_per_order = freight_for(Q * item.unit_kg, a, b)

    days = (REPLAY[1] - REPLAY[0]).days
    start_day = int(np.datetime64(REPLAY[0].date(), "D").astype(np.int64))
    policies = {"normal": s_norm, "empirical": s_emp, "recent": s_rec}
    res = {k: [] for k in policies}
    for r in range(reps):
        demand = np.random.default_rng([seed, r]).poisson(d, days)
        for name, s in policies.items():
            lt = LeadTimeReplay(rep["purchase_ts"], rep["order_to_delivery_d"], seed=r)
            res[name].append(simulate_sq(s, Q, demand, start_day, lt))

    def replay_service(s_: float) -> float:
        out = []
        for r in range(reps):
            demand = np.random.default_rng([seed, r]).poisson(d, days)
            lt = LeadTimeReplay(rep["purchase_ts"], rep["order_to_delivery_d"], seed=r)
            out.append(simulate_sq(s_, Q, demand, start_day, lt))
        return sum(x.cycles - x.stockout_cycles for x in out) / max(sum(x.cycles for x in out), 1)

    lo, hi = 0, int(np.ceil(max(policies.values()) * 2))
    while lo < hi:                      # smallest integer s reaching the target (service rises with s)
        mid = (lo + hi) // 2
        if replay_service(mid) >= item.csl:
            hi = mid
        else:
            lo = mid + 1
    s_hind = float(lo)
    rep_mean = float(rep["order_to_delivery_d"].mean())

    annual_units = 365 * d
    h = item.holding_rate * item.unit_value

    def cost(policy: str) -> dict:
        ss = max(policies[policy] - d * means[policy], 0.0)  # mean from the policy's own fit window
        return {
            "freight": annual_units / Q * freight_per_order,
            "cycle_stock": h * Q / 2,
            "safety_stock": h * ss,
            "in_transit": h * d * means[policy],  # paid at purchase, so stock on the road is yours
        }

    c = cost("empirical")
    total = sum(c.values())
    c_hind = {**c, "safety_stock": h * max(s_hind - d * rep_mean, 0.0), "in_transit": h * d * rep_mean}
    total_hind = sum(c_hind.values())
    return {
        "origin": origin, "dest": dest, "fit_n": len(fit), "replay_n": len(rep),
        "lead_time_mean_d": l_mean, "lead_time_sd_d": float(np.sqrt(l_var)),
        "lead_time_p95_d": float(np.quantile(L, 0.95)),
        "replay_lead_time_mean_d": float(rep["order_to_delivery_d"].mean()),
        "freight_a": a, "freight_b_per_kg": b, "freight_per_order": freight_per_order, "Q": Q,
        "recent_n": len(recent),
        **{f"s_{k}": v for k, v in policies.items()},
        **{f"ss_{k}_units": v - d * means[k] for k, v in policies.items()},
        **{f"cycles_{k}": int(sum(x.cycles for x in v)) for k, v in res.items()},
        **{f"stockout_cycles_{k}": int(sum(x.stockout_cycles for x in v)) for k, v in res.items()},
        **{f"cycle_service_{k}": float(np.mean([x.cycle_service for x in v])) for k, v in res.items()},
        **{f"fill_rate_{k}": float(np.mean([x.fill_rate for x in v])) for k, v in res.items()},
        **{f"avg_on_hand_{k}": float(np.mean([x.avg_on_hand for x in v])) for k, v in res.items()},
        **{f"cost_{k}": v for k, v in c.items()},
        "cost_total": total, "cost_per_unit": total / annual_units,
        "s_hindsight": s_hind, "ss_hindsight_units": s_hind - d * rep_mean,
        "cost_per_unit_hindsight": total_hind / annual_units,
        "freight_per_unit": c["freight"] / annual_units,
        **{f"item_{k}": v for k, v in asdict(item).items()},
    }


def compare(df: pd.DataFrame, dest: str, item: Item = Item(), reps: int = 30) -> pd.DataFrame:
    rows = [evaluate(df, o, dest, item, reps=reps) for o in options(df, dest)]
    return pd.DataFrame(rows).sort_values("cost_per_unit").reset_index(drop=True)
