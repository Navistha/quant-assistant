"""Property strategy.risk.size_position#no-lookahead:
changing price and raw signal from position k onward, position k itself
included, never changes any position before k.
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
    "rows": st.lists(st.tuples(price, signal), min_size=1, max_size=50) | st.lists(st.tuples(st.just(100.0), signal), min_size=1, max_size=50),
    "k": st.integers(0, 49),
    "factor": st.floats(0.5, 1.5).filter(lambda x: abs(x - 1.0) > 1e-3),
    "flip": st.booleans(),
}


def check(rows, k, factor, flip):
    k = min(k, len(rows) - 1)
    changed = rows[:k] + [(p * factor, (-s if flip else s + 0.5)) for p, s in rows[k:]]
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")

    def run(rs):
        price = pd.Series([p for p, _ in rs], index=idx, dtype=float)
        sig = pd.Series([s for _, s in rs], index=idx, dtype=float)
        return size_position(sig, price).to_numpy(dtype=float)[:k]

    before, after = run(rows), run(changed)
    assert np.allclose(before, after, rtol=1e-12, atol=1e-15, equal_nan=True), (rows, k, factor, flip, before.tolist(), after.tolist())


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_size_position_no_lookahead(rows, k, factor, flip):
    check(rows, k, factor, flip)
