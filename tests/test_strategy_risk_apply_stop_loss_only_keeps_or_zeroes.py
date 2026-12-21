"""Property strategy.risk.apply_stop_loss#only-keeps-or-zeroes:
the result has the same length and index as positions, every value is either
the original position or 0.0, and the input positions series is not changed.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np  # noqa: F401  (part of the property's check code)
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import apply_stop_loss  # noqa: E402

_price = st.one_of(st.sampled_from([50.0, 100.0]), st.floats(1.0, 200.0))
_pos = st.sampled_from([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
strategies = {
    "rows": st.lists(st.tuples(_price, _pos), max_size=40),
    "stop_loss_pct": st.floats(0.0, 0.5),
}


@dataclass
class Limits:
    stop_loss_pct: float


def _build(rows):
    idx = pd.date_range('2020-01-01', periods=len(rows), freq='D')
    price = pd.Series([r[0] for r in rows], index=idx, dtype=float)
    pos = pd.Series([r[1] for r in rows], index=idx, dtype=float)
    return price, pos


def check(rows, stop_loss_pct):
    price, pos = _build(rows)
    before = pos.copy()
    out = apply_stop_loss(price, pos, Limits(stop_loss_pct))
    assert pos.equals(before), ('input mutated', rows, stop_loss_pct)
    assert len(out) == len(pos) and out.index.equals(pos.index), (rows, stop_loss_pct, out)
    for i in range(len(rows)):
        o, p = float(out.iloc[i]), float(pos.iloc[i])
        assert o == p or o == 0.0, (rows, stop_loss_pct, i, o, p)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_stop_loss_only_keeps_or_zeroes(rows, stop_loss_pct):
    check(rows, stop_loss_pct)
