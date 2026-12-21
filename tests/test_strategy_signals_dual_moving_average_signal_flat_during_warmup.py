"""Property strategy.signals.dual_moving_average_signal#flat-during-warmup:
before the longer of the two windows has filled (the first max(fast, slow) - 1
rows) the position is always 0.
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
    "fast": st.integers(1, 60),
    "slow": st.integers(1, 60),
}


def check(closes, fast, slow):
    df = pd.DataFrame({"Close": pd.Series(closes, dtype=float)})
    out = dual_moving_average_signal(df, fast, slow).tolist()
    warm = out[:max(fast, slow) - 1]
    assert all(v == 0 for v in warm), (closes, fast, slow, out)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_dual_moving_average_signal_flat_during_warmup(closes, fast, slow):
    check(closes, fast, slow)
