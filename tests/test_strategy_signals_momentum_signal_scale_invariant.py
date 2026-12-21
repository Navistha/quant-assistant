"""Property strategy.signals.momentum_signal#scale-invariant:
multiplying every Close price by the same positive power of two leaves every
position unchanged, because the signal depends only on returns.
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
    "closes": st.lists(st.integers(1, 1000), max_size=40),
    "lookback": st.integers(1, 10),
    "threshold": st.sampled_from([-0.5, 0.0, 0.5, 1.0]) | st.floats(-1, 1),
    "scale": st.sampled_from([0.25, 0.5, 2.0, 4.0]),
}


def check(closes, lookback, threshold, scale):
    df = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], dtype="float64")})
    scaled = pd.DataFrame({"Close": pd.Series([float(c) * scale for c in closes], dtype="float64")})
    a = momentum_signal(df, lookback, threshold).tolist()
    b = momentum_signal(scaled, lookback, threshold).tolist()
    assert a == b, (closes, lookback, threshold, scale, a, b)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_scale_invariant(closes, lookback, threshold, scale):
    check(closes, lookback, threshold, scale)
