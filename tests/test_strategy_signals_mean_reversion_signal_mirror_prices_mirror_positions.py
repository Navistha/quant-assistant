"""Property strategy.signals.mean_reversion_signal#mirror-prices-mirror-positions:
for any non-negative z_entry, negating every Close negates every position,
so long and short swap and flat stays flat.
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
    "z_entry": st.one_of(st.just(0.0), st.floats(0, 3)),
}


def check(df, window, z_entry):
    closes = df["Close"].tolist()
    neg = pd.DataFrame({"Close": pd.Series([-c for c in closes], dtype=float)})
    out = mean_reversion_signal(df, window=window, z_entry=z_entry).tolist()
    out_neg = mean_reversion_signal(neg, window=window, z_entry=z_entry).tolist()
    assert out_neg == [-v for v in out], (closes, window, z_entry, out, out_neg)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_mirror_prices_mirror_positions(df, window, z_entry):
    check(df, window, z_entry)
