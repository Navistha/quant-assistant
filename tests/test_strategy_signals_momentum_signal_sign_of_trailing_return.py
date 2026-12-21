"""Property strategy.signals.momentum_signal#sign-of-trailing-return:
with threshold 0 and positive prices, once there is a full lookback window
the position is 1 when Close went up over the lookback days, -1 when it went
down, and 0 when it is unchanged.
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
    "closes": st.lists(st.integers(1, 1000), max_size=40),
    "lookback": st.integers(1, 10),
}


def check(closes, lookback):
    df = pd.DataFrame({"Close": pd.Series([float(c) for c in closes], dtype="float64")})
    vals = momentum_signal(df, lookback, 0.0).tolist()
    for i in range(lookback, len(closes)):
        d = closes[i] - closes[i - lookback]
        expected = float((d > 0) - (d < 0))
        assert vals[i] == expected, (closes, lookback, i, vals[i], expected)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_momentum_signal_sign_of_trailing_return(closes, lookback):
    check(closes, lookback)
