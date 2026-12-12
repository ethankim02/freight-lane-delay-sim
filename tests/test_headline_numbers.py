"""Pin the README's headline numbers to the full data. Skipped when the data isn't built (e.g. CI)."""
import json
from pathlib import Path

import duckdb
import pytest

from lanedelay import decompose

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "olist.duckdb"
pytestmark = pytest.mark.skipif(not DB.exists(), reason="run `make run` first to build data/olist.duckdb")


@pytest.fixture(scope="module")
def df():
    return decompose.load(duckdb.connect(str(DB), read_only=True))


def test_counts_and_late_rate(df):
    assert len(df) == 94_542
    assert df["is_late"].mean() == pytest.approx(0.0685, abs=5e-4)


def test_late_day_shares(df):
    s = decompose.summarize(df, decompose.allocate(df))
    assert s["carrier"].iloc[0] == pytest.approx(0.898, abs=0.002)
    s90 = decompose.summarize(df, decompose.allocate(df, "p90_transit_d"))
    assert s90["carrier"].iloc[0] == pytest.approx(0.656, abs=0.002)


def test_summary_matches_committed_results():
    s = json.loads((ROOT / "results" / "summary.json").read_text())
    assert s["shipments_clean"] == 94_542
    assert s["decomposition_max_identity_error_d"] < 1e-9
