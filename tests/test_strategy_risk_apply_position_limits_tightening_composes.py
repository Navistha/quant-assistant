"""Property strategy.risk.apply_position_limits#tightening-composes:
applying the limit with a larger cap and then with a smaller cap gives the same
result as applying only the smaller cap, and applying the same cap twice
changes nothing.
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
    "extra": st.floats(0, 5, allow_nan=False, allow_infinity=False) | st.just(0.0),
}


class _Limits:
    def __init__(self, cap):
        self.max_position_weight = cap


def check(weights, cap, extra):
    big = cap + extra
    w = pd.Series(weights, dtype=float)
    direct = apply_position_limits(w, _Limits(cap))
    staged = apply_position_limits(apply_position_limits(w, _Limits(big)), _Limits(cap))
    twice = apply_position_limits(direct, _Limits(cap))
    assert staged.tolist() == direct.tolist(), (weights, cap, big, staged.tolist(), direct.tolist())
    assert twice.tolist() == direct.tolist(), (weights, cap, twice.tolist(), direct.tolist())


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_position_limits_tightening_composes(weights, cap, extra):
    check(weights, cap, extra)
