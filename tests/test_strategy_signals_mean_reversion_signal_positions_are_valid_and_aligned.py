"""Property strategy.signals.mean_reversion_signal#positions-are-valid-and-aligned:
the result is a pandas Series on exactly the same index as df, and every value
is -1.0, 0.0 or 1.0 with no NaN left over, for any window and any finite z_entry.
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
    "z_entry": st.one_of(st.just(0.0), st.floats(-3, 3)),
}


def check(df, window, z_entry):
    closes = df["Close"].tolist()
    out = mean_reversion_signal(df, window=window, z_entry=z_entry)
    assert isinstance(out, pd.Series), (closes, window, z_entry, type(out))
    assert out.index.equals(df.index), (closes, window, z_entry, list(out.index))
    vals = out.tolist()
    # NaN is never equal to -1.0, 0.0 or 1.0, so this also fails on any leftover NaN.
    assert all(v in (-1.0, 0.0, 1.0) for v in vals), (closes, window, z_entry, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_positions_are_valid_and_aligned(df, window, z_entry):
    check(df, window, z_entry)
