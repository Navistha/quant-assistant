"""Property strategy.risk.size_position#finite-output:
for positive prices and finite signals, every position size_position returns is a
finite number (no NaN or infinity), including when the price never moves and
volatility is zero.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import size_position  # noqa: E402

price = st.floats(1.0, 1000.0) | st.just(100.0)
signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-2.0, 2.0)
strategies = {
    "rows": st.lists(st.tuples(price, signal), min_size=1, max_size=50)
    | st.lists(st.tuples(st.just(100.0), signal), min_size=1, max_size=50)
}


def check(rows):
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    price = pd.Series([p for p, _ in rows], index=idx, dtype=float)
    sig = pd.Series([s for _, s in rows], index=idx, dtype=float)
    out = size_position(sig, price).to_numpy(dtype=float)
    assert np.isfinite(out).all(), (rows, out.tolist())


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_size_position_finite_output(rows):
    check(rows)
