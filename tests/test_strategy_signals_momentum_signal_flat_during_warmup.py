"""Property strategy.signals.momentum_signal#flat-during-warmup:
for any threshold, the first min(lookback, len(df)) positions are 0 because
there is not yet a full lookback window of history.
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
    "lookback": st.integers(1, 60),
    "threshold": st.floats(-2, 2),
}


def check(closes, lookback, threshold):
    df = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], dtype="float64")})
    vals = momentum_signal(df, lookback, threshold).tolist()
    warm = vals[:min(lookback, len(closes))]
    assert all(v == 0.0 for v in warm), (closes, lookback, threshold, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_flat_during_warmup(closes, lookback, threshold):
    check(closes, lookback, threshold)
