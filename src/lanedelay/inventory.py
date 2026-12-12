"""Safety stock from real lead times, and a check of whether it actually works.

Two ways to set the reorder point s of a continuous-review (s, Q) policy:

- normal:    s = d*L + z * sqrt(L * var_d + d^2 * var_L)   (the textbook formula)
- empirical: s = the CSL-quantile of lead-time demand, simulated by drawing
             real lead times and Poisson demand over each one

Both are fit on one period's lead times and then *replayed* on a later
period: an order placed on a given calendar day takes the lead time of a real
shipment on the same lane bought on (or nearest to) that day. That keeps the
later period's seasonality and spikes, which an i.i.d. draw would smooth away.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from scipy import stats


def ss_normal(d_mean: float, d_var: float, l_mean: float, l_var: float, csl: float) -> float:
    z = stats.norm.ppf(csl)
    return float(z * np.sqrt(l_mean * d_var + d_mean ** 2 * l_var))


def reorder_point_empirical(lead_times: np.ndarray, d_mean: float, csl: float,
                            n: int = 40_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    lt = rng.choice(np.sort(np.asarray(lead_times, float)), size=n)  # sorted: result ignores input order
    ltd = rng.poisson(d_mean * lt)
    return float(np.quantile(ltd, csl))


@dataclass
class ReplayResult:
    fill_rate: float
    cycle_service: float
    avg_on_hand: float
    orders: int
    cycles: int = 0          # replenishment arrivals counted after warm-up
    stockout_cycles: int = 0


class LeadTimeReplay:
    """Look up the lead time of a real shipment bought on (or nearest to) a date."""

    def __init__(self, dates: pd.Series, lead_times_d: pd.Series, seed: int = 0):
        days = pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype(np.int64)
        lt = np.asarray(lead_times_d, float)
        order = np.lexsort((lt, days))  # by day, then lead time: same draws whatever the input order
        self.days, self.lt = days[order], lt[order]
        self.rng = np.random.default_rng(seed)

    def __call__(self, day: int) -> float:
        lo, hi = np.searchsorted(self.days, day), np.searchsorted(self.days, day, side="right")
        if hi > lo:  # shipments bought that exact day: pick one at random
            return float(self.lt[self.rng.integers(lo, hi)])
        j = min(max(lo, 0), len(self.days) - 1)
        if lo > 0 and (lo == len(self.days) or day - self.days[lo - 1] <= self.days[j] - day):
            j = lo - 1
        return float(self.lt[j])


def simulate_sq(s: float, Q: int, demand: np.ndarray, start_day: int, lead_time, warmup: int = 30) -> ReplayResult:
    """Daily (s, Q) simulation with backorders. lead_time(day) -> days.

    Timing within day t: receipts due on t arrive first, then the day's demand
    is served (unmet demand is backordered), then the inventory position is
    checked and orders are placed. An order placed on day t with lead time L
    days arrives at the start of day t + ceil(L), so a 2.3-day lead time costs
    3 days of cover, the same discreteness a daily-review planner faces.
    A cycle is the stretch between two arrivals; it counts as a stockout cycle
    if any demand went unmet in it.
    """
    n = len(demand)
    on_hand = s + Q  # start with a full order on the shelf
    backlog = 0.0
    pipeline: dict[int, int] = {}
    ip = on_hand
    served = asked = 0.0
    cycles = cycles_ok = 0
    stockout_since_arrival = False
    orders = 0
    on_hand_sum = 0.0
    for t in range(n):
        arriving = pipeline.pop(t, 0)
        if arriving:
            on_hand += arriving
            fill = min(backlog, on_hand)
            backlog -= fill
            on_hand -= fill
            if t >= warmup:
                cycles += 1
                cycles_ok += not stockout_since_arrival
            stockout_since_arrival = False
        d = demand[t]
        from_stock = min(d, on_hand)
        on_hand -= from_stock
        backlog += d - from_stock
        if d > from_stock:
            stockout_since_arrival = True
        ip -= d
        if t >= warmup:
            served += from_stock
            asked += d
            on_hand_sum += on_hand
        while ip <= s:
            arrive = t + max(1, ceil(lead_time(start_day + t)))
            pipeline[arrive] = pipeline.get(arrive, 0) + Q
            ip += Q
            orders += 1
    days = max(n - warmup, 1)
    return ReplayResult(fill_rate=served / asked if asked else 1.0,
                        cycle_service=cycles_ok / cycles if cycles else 1.0,
                        avg_on_hand=on_hand_sum / days, orders=orders,
                        cycles=cycles, stockout_cycles=cycles - cycles_ok)
