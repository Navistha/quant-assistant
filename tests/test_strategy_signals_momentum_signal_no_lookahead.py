"""Property strategy.signals.momentum_signal#no-lookahead:
changing Close prices from position k on, including position k itself, never
changes any position before k.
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
    "closes": st.lists(st.integers(1, 1000), max_size=30),
    "lookback": st.integers(1, 10),
    "threshold": st.floats(-1, 1),
    "k": st.integers(0, 30),
    "shock": st.integers(1, 500),
}


def check(closes, lookback, threshold, k, shock):
    k = min(k, len(closes))
    changed = closes[:k] + [c + shock for c in closes[k:]]
    df_a = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], dtype="float64")})
    df_b = pd.DataFrame({"Close": pd.Series([float(c) for c in changed], dtype="float64")})
    before = momentum_signal(df_a, lookback, threshold).tolist()[:k]
    after = momentum_signal(df_b, lookback, threshold).tolist()[:k]
    assert before == after, (closes, lookback, threshold, k, shock, before, after)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_no_lookahead(closes, lookback, threshold, k, shock):
    check(closes, lookback, threshold, k, shock)
