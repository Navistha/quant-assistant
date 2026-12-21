"""Property strategy.signals.dual_moving_average_signal#swap-windows-negates:
swapping the fast and slow windows negates every position, so equal windows
always give 0.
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
    "fast": st.integers(1, 40),
    "slow": st.integers(1, 40),
}


def check(closes, fast, slow):
    df = pd.DataFrame({"Close": pd.Series(closes, dtype=float)})
    a = dual_moving_average_signal(df, fast, slow).tolist()
    b = dual_moving_average_signal(df, slow, fast).tolist()
    assert len(a) == len(b), (closes, fast, slow, a, b)
    assert all(x == -y for x, y in zip(a, b)), (closes, fast, slow, a, b)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_dual_moving_average_signal_swap_windows_negates(closes, fast, slow):
    check(closes, fast, slow)
