"""Property strategy.signals.mean_reversion_signal#flat-during-warmup:
the first window-1 positions are always 0, because no full rolling window
exists yet, and with window 1 every position is 0, because the sample std of
one price is undefined.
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
    closes = df["Close"].tolist()
    vals = mean_reversion_signal(df, window=window, z_entry=z_entry).tolist()
    assert all(v == 0 for v in vals[:window - 1]), (closes, window, z_entry, vals)
    if window == 1:
        assert all(v == 0 for v in vals), (closes, window, z_entry, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_flat_during_warmup(df, window, z_entry):
    check(df, window, z_entry)
