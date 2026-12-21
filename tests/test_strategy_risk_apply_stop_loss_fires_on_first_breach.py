"""Property strategy.risk.apply_stop_loss#fires-on-first-breach:
within each unbroken same-sign position, by the first bar where the price has
moved against the position by clearly more than stop_loss_pct from its entry
price, the position has been zeroed at that bar or earlier.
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
        hits = [i for i in range(s, e) if (px[i] - px[s]) / px[s] * side < -stop_loss_pct - 1e-9]
        if hits:
            i = hits[0]
            zeroed = [float(out.iloc[m]) == 0.0 for m in range(s, i + 1)]
            assert any(zeroed), (rows, stop_loss_pct, s, i, list(out))


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_apply_stop_loss_fires_on_first_breach(rows, stop_loss_pct):
    check(rows, stop_loss_pct)
