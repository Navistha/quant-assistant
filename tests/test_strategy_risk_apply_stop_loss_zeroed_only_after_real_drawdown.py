"""Property strategy.risk.apply_stop_loss#zeroed-only-after-real-drawdown:
a nonzero position is zeroed at bar i only if, during the same unbroken
same-sign position, the price at i has moved against the position by more
than stop_loss_pct from the price at some bar at or before i.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


def _runs(vals):
    runs, i, n = [], 0, len(vals)
    while i < n:
        s, j = np.sign(vals[i]), i
        while j < n and np.sign(vals[j]) == s:
            j += 1
        if s != 0:
            runs.append((i, j, float(s)))
        i = j
    return runs


def check(rows, stop_loss_pct):
    price, pos = _build(rows)
    out = apply_stop_loss(price, pos, Limits(stop_loss_pct))
    px = [r[0] for r in rows]
    for s, e, side in _runs([r[1] for r in rows]):
        for i in range(s, e):
            if float(out.iloc[i]) == 0.0:
                worst = min((px[i] - px[j]) / px[j] * side for j in range(s, i + 1))
                assert worst < -stop_loss_pct + 1e-9, (rows, stop_loss_pct, i, worst, list(out))


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_stop_loss_zeroed_only_after_real_drawdown(rows, stop_loss_pct):
    check(rows, stop_loss_pct)
