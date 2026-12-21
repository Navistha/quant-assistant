"""Property strategy.signals.dual_moving_average_signal#no-lookahead:
changing the closes from position k on, including position k itself, never
changes any position before k.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import dual_moving_average_signal  # noqa: E402

strategies = {
    "closes": st.lists(st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False), max_size=50),
    "fast": st.integers(1, 30),
    "slow": st.integers(1, 30),
    "k": st.integers(0, 50),
    "shock": st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False).filter(lambda x: x != 0),
}


def check(closes, fast, slow, k, shock):
    k = min(k, len(closes))
    changed = closes[:k] + [v + shock for v in closes[k:]]
    a = dual_moving_average_signal(pd.DataFrame({"Close": pd.Series(closes, dtype=float)}), fast, slow).tolist()[:k]
    b = dual_moving_average_signal(pd.DataFrame({"Close": pd.Series(changed, dtype=float)}), fast, slow).tolist()[:k]
    assert a == b, (closes, fast, slow, k, shock, a, b)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_dual_moving_average_signal_no_lookahead(closes, fast, slow, k, shock):
    check(closes, fast, slow, k, shock)
