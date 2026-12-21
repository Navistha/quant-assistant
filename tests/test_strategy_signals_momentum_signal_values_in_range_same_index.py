"""Property strategy.signals.momentum_signal#values-in-range-same-index:
the result is a Series with the same index as df, and every value is exactly
-1.0, 0.0 or 1.0, never NaN, even when prices are zero or negative.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import momentum_signal  # noqa: E402

strategies = {
    "closes": st.lists(st.integers(-1000, 1000), max_size=40),
    "lookback": st.integers(1, 50),
    "threshold": st.floats(-2, 2),
}


def check(closes, lookback, threshold):
    idx = pd.date_range("2020-01-01", periods=len(closes))
    df = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], index=idx, dtype="float64")})
    out = momentum_signal(df, lookback, threshold)
    assert isinstance(out, pd.Series), (closes, lookback, threshold, type(out))
    assert out.index.equals(df.index), (closes, lookback, threshold, list(out.index))
    vals = out.tolist()
    assert all(v in (-1.0, 0.0, 1.0) for v in vals), (closes, lookback, threshold, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_values_in_range_same_index(closes, lookback, threshold):
    check(closes, lookback, threshold)
