"""Property: strategy.risk.size_position#never-opposes-signal

Scaling, limiting and stopping never turn a position against its signal:
no weight has the opposite sign to the raw signal on the same bar, and a
zero signal never yields a nonzero weight.
"""
import numpy as np
import pandas as pd
from hypothesis import event, given, settings, HealthCheck
from hypothesis import strategies as st

from strategy.risk import size_position

signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-3, 3)
strategies = {
    "rows": st.lists(st.tuples(signal, st.floats(50, 150)), min_size=1, max_size=50),
}


def check(rows):
    signal = pd.Series([s for s, _ in rows], dtype=float)
    price = pd.Series([p for _, p in rows], dtype=float)
    out = size_position(signal, price).to_numpy(dtype=float)
    for i, (s, _) in enumerate(rows):
        w = out[i]
        if np.isnan(w):
            continue
        assert w == 0 or np.sign(w) == np.sign(s), (rows, i, s, w)


def _record_bins(rows):
    if any(s == 0 for s, _ in rows):
        event("has-zero-signal")
    if any(a[0] * b[0] < 0 for a, b in zip(rows, rows[1:])):
        event("signal-flips-sign")
    if any(a[0] != 0 and b[0] == 0 for a, b in zip(rows, rows[1:])):
        event("position-goes-flat")
    if any(b[1] < 0.7 * a[1] for a, b in zip(rows, rows[1:])):
        event("large-price-drop")


@settings(
    max_examples=2000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rows=strategies["rows"])
def test_size_position_never_opposes_signal(rows):
    _record_bins(rows)
    check(rows)
