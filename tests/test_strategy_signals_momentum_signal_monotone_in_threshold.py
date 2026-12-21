"""Property strategy.signals.momentum_signal#monotone-in-threshold:
raising the threshold never makes any position larger: for t1 <= t2 the
position with t1 is at least the position with t2 at every date.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import momentum_signal  # noqa: E402

thr = st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0]) | st.floats(-2, 2)
strategies = {
    "closes": st.lists(st.integers(1, 1000), max_size=40),
    "lookback": st.integers(1, 10),
    "t1": thr,
    "t2": thr,
}


def check(closes, lookback, t1, t2):
    lo, hi = min(t1, t2), max(t1, t2)
    df = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], dtype="float64")})
    a = momentum_signal(df, lookback, lo).tolist()
    b = momentum_signal(df, lookback, hi).tolist()
    assert len(a) == len(b) == len(closes), (closes, lookback, lo, hi, a, b)
    assert all(x >= y for x, y in zip(a, b)), (closes, lookback, lo, hi, a, b)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_monotone_in_threshold(closes, lookback, t1, t2):
    check(closes, lookback, t1, t2)
