"""Property strategy.risk.apply_position_limits#sign-symmetry:
negating every input weight negates every output weight, so long and short
positions get the same limit.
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
    pos = apply_position_limits(pd.Series(weights, dtype=float), _Limits(cap)).tolist()
    neg = apply_position_limits(pd.Series([-x for x in weights], dtype=float), _Limits(cap)).tolist()
    assert len(pos) == len(neg) == len(weights), (weights, cap, pos, neg)
    for i, (a, b) in enumerate(zip(pos, neg)):
        assert b == -a, (weights, cap, i, a, b)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_position_limits_sign_symmetry(weights, cap):
    check(weights, cap)
