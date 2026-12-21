"""Property strategy.risk.size_position#preserves-index:
size_position returns a pandas Series with exactly the same index and length
as the raw signal and price it is given, empty input included.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import size_position  # noqa: E402

price = st.floats(1.0, 1000.0) | st.just(100.0)
signal = st.sampled_from([-1.0, 0.0, 1.0]) | st.floats(-2.0, 2.0)
strategies = {
    "rows": st.lists(st.tuples(price, signal), max_size=50)
    | st.lists(st.tuples(st.just(100.0), signal), max_size=50)
}


def check(rows):
    idx = pd.date_range("2020-01-01", periods=len(rows), freq="D")
    price = pd.Series([p for p, _ in rows], index=idx, dtype=float)
    sig = pd.Series([s for _, s in rows], index=idx, dtype=float)
    out = size_position(sig, price)
    assert isinstance(out, pd.Series), (rows, type(out))
    assert len(out) == len(rows), (rows, out)
    assert out.index.equals(idx), (rows, out.index)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_size_position_preserves_index(rows):
    check(rows)
