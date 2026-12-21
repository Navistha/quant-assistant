"""Property strategy.signals.dual_moving_average_signal#trend-direction:
with fast < slow, a strictly rising close series is long (+1) and a strictly
falling one is short (-1) at every row from slow - 1 on, because the fast MA is
above or below the slow MA there.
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
    "start": st.integers(-1000, 1000),
    "steps": st.lists(st.integers(1, 100), max_size=50),
    "fast": st.integers(1, 20),
    "gap": st.integers(1, 20),
    "up": st.booleans(),
}


def check(start, steps, fast, gap, up):
    slow = fast + gap
    closes = [float(start)]
    for s in steps:
        closes.append(closes[-1] + (s if up else -s))
    df = pd.DataFrame({"Close": pd.Series(closes, dtype=float)})
    out = dual_moving_average_signal(df, fast, slow).tolist()
    want = 1.0 if up else -1.0
    assert all(v == want for v in out[slow - 1:]), (start, steps, fast, slow, up, out)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_dual_moving_average_signal_trend_direction(start, steps, fast, gap, up):
    check(start, steps, fast, gap, up)
