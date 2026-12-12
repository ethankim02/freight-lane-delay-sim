import pandas as pd
import pytest

from lanedelay import promise


def test_lane_then_region_then_global_fallback():
    fit = pd.DataFrame({
        "lane": ["A"] * 60 + ["B"] * 10 + ["C"] * 60,
        "region_lane": ["X"] * 60 + ["X"] * 10 + ["Y"] * 60,
        "delivery_cal_d": [5] * 60 + [30] * 10 + [9] * 60,
    })
    test = pd.DataFrame({"lane": ["A", "B", "Z"], "region_lane": ["X", "X", "Q"]})
    k = promise.promise_days(test, fit, 0.9)
    assert k.tolist()[0] == 5          # lane A has enough history
    assert k.tolist()[1] >= 5          # lane B too thin -> region X
    assert k.tolist()[2] >= 9          # unknown -> global


def test_matched_interpolates():
    front = pd.DataFrame({
        "rule": ["Olist actual", "r", "r"], "q": [None, 0.9, 0.95],
        "on_time": [0.92, 0.90, 0.94], "mean_promise_d": [25.0, 20.0, 24.0]})
    m = promise.matched(front, "r")
    assert m["mean_promise_d"] == pytest.approx(22.0)
    assert m["days_shorter_than_olist"] == pytest.approx(3.0)
