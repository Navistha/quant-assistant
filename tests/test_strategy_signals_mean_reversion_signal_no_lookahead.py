"""Property strategy.signals.mean_reversion_signal#no-lookahead:
changing Close from position k on, position k included, never changes any
position before k.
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
    "k": st.integers(0, 40),
    "shock": st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False).filter(lambda x: x != 0),
}


def check(df, window, z_entry, k, shock):
    closes = df["Close"].tolist()
    k = min(k, len(closes))
    changed = pd.DataFrame({"Close": pd.Series(closes[:k] + [c + shock for c in closes[k:]], dtype=float)})
    before = mean_reversion_signal(df, window=window, z_entry=z_entry).tolist()[:k]
    after = mean_reversion_signal(changed, window=window, z_entry=z_entry).tolist()[:k]
    assert before == after, (closes, window, z_entry, k, shock, before, after)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_mean_reversion_signal_no_lookahead(df, window, z_entry, k, shock):
    check(df, window, z_entry, k, shock)
