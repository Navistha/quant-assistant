"""Property strategy.signals.mean_reversion_signal#higher-threshold-only-removes-positions:
for non-negative thresholds lo <= hi, every nonzero position at z_entry=hi
also appears with the same sign at z_entry=lo, so raising the threshold never
adds or flips a position.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import mean_reversion_signal  # noqa: E402


def _frame(xs):
    return pd.DataFrame({"Close": pd.Series(xs, dtype=float)})


strategies = {
    "df": st.lists(st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False), max_size=40).map(_frame),
    "window": st.integers(1, 10),
    "z1": st.one_of(st.just(0.0), st.floats(0, 3)),
    "z2": st.one_of(st.just(0.0), st.floats(0, 3)),
}


def check(df, window, z1, z2):
    closes = df["Close"].tolist()
    lo, hi = min(z1, z2), max(z1, z2)
    out_lo = mean_reversion_signal(df, window=window, z_entry=lo).tolist()
    out_hi = mean_reversion_signal(df, window=window, z_entry=hi).tolist()
    for i, (a, b) in enumerate(zip(out_lo, out_hi)):
        if b != 0:
            assert a == b, (closes, window, lo, hi, i, out_lo, out_hi)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_higher_threshold_only_removes_positions(df, window, z1, z2):
    check(df, window, z1, z2)
