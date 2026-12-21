"""Property test: strategy.risk.size_position#respects-position-cap

Claim: Every non-NaN position returned has absolute value at most
limits.max_position_weight, even after the stop-loss step and for any cap
from 0 up.
"""

import dataclasses
import inspect

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from strategy.risk import size_position


# --- Hypothesis strategy (from the property spec) ---------------------------
price = st.floats(1.0, 1000.0) | st.just(100.0)
signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-2.0, 2.0)
strategies = {
    "rows": st.lists(st.tuples(price, signal), min_size=1, max_size=50)
    | st.lists(st.tuples(st.just(100.0), signal), min_size=1, max_size=50),
    "cap": st.sampled_from([0.0, 0.25, 1.0]) | st.floats(0.0, 1.0),
}


# --- Check (from the property spec) -----------------------------------------
def check(rows, cap):
    default = inspect.signature(size_position).parameters["limits"].default
    limits = dataclasses.replace(default, max_position_weight=cap)
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    price = pd.Series([p for p, _ in rows], index=idx, dtype=float)
    sig = pd.Series([s for _, s in rows], index=idx, dtype=float)
    out = size_position(sig, price, limits).to_numpy(dtype=float)
    vals = out[~np.isnan(out)]
    assert (np.abs(vals) <= cap + 1e-12).all(), (rows, cap, out.tolist())


# --- Pytest entry point -----------------------------------------------------
@settings(
    max_examples=2000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rows=strategies["rows"], cap=strategies["cap"])
def test_size_position_respects_position_cap(rows, cap):
    check(rows, cap)
