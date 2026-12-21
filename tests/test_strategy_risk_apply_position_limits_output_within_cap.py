"""Property strategy.risk.apply_position_limits#output-within-cap:
every output weight lies in [-max_position_weight, max_position_weight], and the
result keeps the input's length and index labels in the same order.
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
    idx = [10 + 3 * i for i in range(len(weights))]
    w = pd.Series(weights, index=idx, dtype=float)
    out = apply_position_limits(w, _Limits(cap))
    assert list(out.index) == idx, (weights, cap, list(out.index))
    vals = out.tolist()
    assert len(vals) == len(weights), (weights, cap, vals)
    assert all(-cap <= v <= cap for v in vals), (weights, cap, vals)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_position_limits_output_within_cap(weights, cap):
    check(weights, cap)
