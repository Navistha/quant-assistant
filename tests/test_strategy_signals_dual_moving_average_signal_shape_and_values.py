"""Property strategy.signals.dual_moving_average_signal#shape-and-values:
the result has the same index as the input frame, contains no NaN, and every
value is -1, 0 or 1, for any window sizes including ones longer than the data.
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
    out = dual_moving_average_signal(df, fast, slow)
    assert len(out) == len(closes), (closes, fast, slow, out.tolist())
    assert out.index.equals(df.index), (closes, fast, slow, list(out.index))
    assert not out.isna().any(), (closes, fast, slow, out.tolist())
    assert set(out.tolist()) <= {-1.0, 0.0, 1.0}, (closes, fast, slow, out.tolist())


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_dual_moving_average_signal_shape_and_values(closes, fast, slow):
    check(closes, fast, slow)
