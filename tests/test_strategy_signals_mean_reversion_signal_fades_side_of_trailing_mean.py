"""Property strategy.signals.mean_reversion_signal#fades-side-of-trailing-mean:
with z_entry >= 0, a short (-1) only appears when Close is strictly above the
mean of its trailing window, a long (+1) only when strictly below, and a Close
exactly equal to its trailing mean is always flat.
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
    "df": st.lists(st.integers(-20, 20), max_size=40).map(_frame),
    "window": st.integers(1, 10),
    "z_entry": st.one_of(st.just(0.0), st.floats(0, 3)),
}


def check(df, window, z_entry):
    closes = [int(c) for c in df["Close"].tolist()]
    vals = mean_reversion_signal(df, window=window, z_entry=z_entry).tolist()
    for i in range(window - 1, len(closes)):
        s = sum(closes[i - window + 1:i + 1])
        scaled = closes[i] * window
        if vals[i] == -1:
            assert scaled > s, (closes, window, z_entry, i, vals)
        if vals[i] == 1:
            assert scaled < s, (closes, window, z_entry, i, vals)
        if scaled == s:
            assert vals[i] == 0, (closes, window, z_entry, i, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_fades_side_of_trailing_mean(df, window, z_entry):
    check(df, window, z_entry)
