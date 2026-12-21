"""Property strategy.risk.apply_stop_loss#no-lookahead:
replacing the prices and positions from bar k on, bar k included, never
changes any output before bar k.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np  # noqa: F401
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import apply_stop_loss  # noqa: E402

_price = st.one_of(st.sampled_from([50.0, 100.0]), st.floats(1.0, 200.0))
_pos = st.sampled_from([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
_row = st.tuples(_price, _pos)
strategies = {
    "rows": st.lists(_row, max_size=30),
    "new_tail": st.lists(_row, max_size=30),
    "k": st.integers(0, 30),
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


def check(rows, new_tail, k, stop_loss_pct):
    k = min(k, len(rows))
    changed = rows[:k] + new_tail
    lim = Limits(stop_loss_pct)
    p1, q1 = _build(rows)
    p2, q2 = _build(changed)
    a = apply_stop_loss(p1, q1, lim)
    b = apply_stop_loss(p2, q2, lim)
    ha = [float(v) for v in a.iloc[:k]]
    hb = [float(v) for v in b.iloc[:k]]
    assert ha == hb, (rows, new_tail, k, stop_loss_pct, ha, hb)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_stop_loss_no_lookahead(rows, new_tail, k, stop_loss_pct):
    check(rows, new_tail, k, stop_loss_pct)
