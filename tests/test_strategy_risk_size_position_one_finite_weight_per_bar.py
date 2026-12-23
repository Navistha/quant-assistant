"""Property: strategy.risk.size_position#one-finite-weight-per-bar

For finite signals and positive finite prices, the output has one finite weight
per input bar on the same index, so it can be fed to the execution layer, even
when prices are flat.
"""

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from strategy.risk import size_position

signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-3, 3)
strategies = {
    "rows": st.lists(st.tuples(signal, st.floats(50, 150)), max_size=50)
    | st.lists(st.tuples(signal, st.just(100.0)), max_size=50)
    | st.lists(st.tuples(signal, st.sampled_from([100.0, 101.0])), max_size=50),
}


def check(rows):
    signal = pd.Series([s for s, _ in rows], dtype=float)
    price = pd.Series([p for _, p in rows], dtype=float)
    out = size_position(signal, price)
    assert len(out) == len(rows), (rows, out.tolist())
    assert list(out.index) == list(price.index), (rows, list(out.index))
    assert np.all(np.isfinite(out.to_numpy(dtype=float))), (rows, out.tolist())


@settings(deadline=None)
@given(**strategies)
def test_size_position_one_finite_weight_per_bar(rows):
    check(rows)


def test_size_position_one_finite_weight_per_bar_empty():
    check([])
