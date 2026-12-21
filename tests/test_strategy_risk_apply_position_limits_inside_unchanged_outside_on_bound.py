"""Property strategy.risk.apply_position_limits#inside-unchanged-outside-on-bound:
a weight already inside the band [-cap, cap] comes back unchanged, and a weight
outside it comes back exactly equal to the nearer bound, cap or -cap.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import apply_position_limits  # noqa: E402

val = st.floats(-10, 10, allow_nan=False, allow_infinity=False) | st.sampled_from([0.0, 1.0, -1.0, 2.5, -2.5])
strategies = {
    "weights": st.lists(val, max_size=50),
    "cap": st.floats(0, 5, allow_nan=False, allow_infinity=False) | st.sampled_from([0.0, 1.0, 2.5]),
}


class _Limits:
    def __init__(self, cap):
        self.max_position_weight = cap


def check(weights, cap):
    w = pd.Series(weights, dtype=float)
    out = apply_position_limits(w, _Limits(cap)).tolist()
    assert len(out) == len(weights), (weights, cap, out)
    for i, (x, y) in enumerate(zip(weights, out)):
        if -cap <= x <= cap:
            assert y == x, (weights, cap, i, x, y)
        elif x > cap:
            assert y == cap, (weights, cap, i, x, y)
        else:
            assert y == -cap, (weights, cap, i, x, y)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_position_limits_inside_unchanged_outside_on_bound(weights, cap):
    check(weights, cap)
