"""Property strategy.risk.check_kill_switch#tighter-limit-fires-at-least-as-often:
for the same equity curve, if the kill switch fires with a larger
max_portfolio_drawdown it also fires with any smaller one.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import check_kill_switch  # noqa: E402

strategies = {
    "equity": st.lists(st.floats(0, 1e6, allow_nan=False, allow_infinity=False), max_size=30),
    "l1": st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False),
    "l2": st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False),
}


@dataclass
class Limits:
    max_portfolio_drawdown: float


def check(equity, l1, l2):
    lo, hi = sorted((l1, l2))
    s = pd.Series(equity, dtype=float)
    fires_hi = check_kill_switch(s, Limits(hi))
    fires_lo = check_kill_switch(s, Limits(lo))
    assert (not fires_hi) or fires_lo, (equity, lo, hi, fires_lo, fires_hi)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_check_kill_switch_tighter_limit_fires_at_least_as_often(equity, l1, l2):
    check(equity, l1, l2)
