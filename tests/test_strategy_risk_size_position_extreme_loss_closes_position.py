import os
import sys

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from strategy.risk import size_position  # noqa: E402

strategies = {
    "wiggles": st.lists(st.floats(-0.005, 0.005), min_size=2, max_size=45),
    "side": st.sampled_from([1.0, -1.0]),
    "adverse": st.floats(0.9, 0.99),
    "tail": st.integers(2, 5),
}


def check(wiggles, side, adverse, tail):
    k = len(wiggles)
    shocked = 100.0 * (1 - adverse) if side > 0 else 100.0 / (1 - adverse)
    price = pd.Series([100.0 * (1 + w) for w in wiggles] + [shocked] * tail, dtype=float)
    signal = pd.Series([side] * len(price), dtype=float)
    out = size_position(signal, price).to_numpy(dtype=float)
    held = out[k - 1]
    if not np.isfinite(held) or held == 0:
        return
    assert np.any(out[k:k + 2] == 0), (wiggles, side, adverse, tail, out.tolist())


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_strategy_risk_size_position_extreme_loss_closes_position(wiggles, side, adverse, tail):
    check(wiggles, side, adverse, tail)
