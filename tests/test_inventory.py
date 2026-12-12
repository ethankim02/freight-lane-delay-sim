import numpy as np
import pandas as pd
import pytest
from scipy import stats

from lanedelay import inventory, tradeoff


def test_ss_normal_textbook_value():
    # d=10/day, var_d=4, L=5 d, var_L=1, 95%: z*sqrt(5*4 + 100*1) = 1.645*sqrt(120)
    assert inventory.ss_normal(10, 4, 5, 1, 0.95) == pytest.approx(stats.norm.ppf(0.95) * np.sqrt(120))


def test_empirical_reorder_point_with_fixed_lead_time_is_poisson_quantile():
    s = inventory.reorder_point_empirical(np.full(100, 6.0), 4.0, 0.95, n=200_000)
    assert s == pytest.approx(stats.poisson.ppf(0.95, 24), abs=1)


def test_replay_picks_same_or_nearest_day():
    dates = pd.to_datetime(["2018-01-01", "2018-01-05", "2018-01-05"])
    lt = inventory.LeadTimeReplay(dates, pd.Series([3.0, 10.0, 10.0]))
    day = lambda s: int(np.datetime64(s, "D").astype(np.int64))  # noqa: E731
    assert lt(day("2018-01-01")) == 3.0
    assert lt(day("2018-01-02")) == 3.0
    assert lt(day("2018-01-04")) == 10.0
    assert lt(day("2018-03-01")) == 10.0


def test_simulation_service_moves_with_reorder_point():
    demand = np.random.default_rng(1).poisson(4, 400)
    fixed = lambda day: 5.0  # noqa: E731
    high = inventory.simulate_sq(60, 40, demand, 0, fixed)
    low = inventory.simulate_sq(5, 40, demand, 0, fixed)
    assert high.fill_rate > 0.999 and high.cycle_service == 1.0
    assert low.fill_rate < 0.8
    assert high.avg_on_hand > low.avg_on_hand


def test_freight_curve_recovers_line():
    kg = np.linspace(0.5, 25, 50)
    lane = pd.DataFrame({"billable_kg": kg, "freight_value": 12 + 1.5 * kg})
    a, b = tradeoff.freight_curve(lane)
    assert (a, b) == (pytest.approx(12), pytest.approx(1.5))
    assert tradeoff.freight_for(70, a, b) == pytest.approx(3 * 12 + 1.5 * 70)  # 3 parcels of <=30 kg
