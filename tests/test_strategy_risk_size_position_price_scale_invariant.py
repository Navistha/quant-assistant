import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings, event
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import size_position  # noqa: E402


price = st.floats(1.0, 1000.0) | st.just(100.0)
signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-2.0, 2.0)
strategies = {
    "rows": st.lists(st.tuples(price, signal), min_size=1, max_size=50)
    | st.lists(st.tuples(st.just(100.0), signal), min_size=1, max_size=50),
    "scale": st.sampled_from([0.25, 0.5, 2.0, 4.0, 8.0]),
}


def check(rows, scale):
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    price = pd.Series([p for p, _ in rows], index=idx, dtype=float)
    sig = pd.Series([s for _, s in rows], index=idx, dtype=float)
    a = size_position(sig, price).to_numpy(dtype=float)
    b = size_position(sig, price * scale).to_numpy(dtype=float)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True), (rows, scale, a.tolist(), b.tolist())


@settings(max_examples=2000, deadline=None)
@given(strategies["rows"], strategies["scale"])
def test_strategy_risk_size_position_price_scale_invariant(rows, scale):
    # Bins (for coverage reporting only; they do not change the property).
    if len(rows) == 1:
        event("bin:single-row")
    if scale < 1:
        event("bin:scale-down")
    if any(b[0] < 0.9 * a[0] for a, b in zip(rows, rows[1:])):
        event("bin:big-drop")
    if len(rows) > 1 and len({p for p, _ in rows}) == 1:
        event("bin:flat-price")

    check(rows, scale)
