"""Property strategy.risk.check_kill_switch#clear-breach-is-detected:
if some equity value lies clearly below (1 - max_portfolio_drawdown) times an
earlier peak, the kill switch fires, whatever comes before or after.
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
    "prefix": st.lists(st.floats(0.01, 1e6, allow_nan=False, allow_infinity=False), max_size=15),
    "peak": st.floats(1, 1e6, allow_nan=False, allow_infinity=False),
    "gap": st.lists(st.floats(0.01, 1e6, allow_nan=False, allow_infinity=False), max_size=10),
    "margin": st.floats(0.01, 1, allow_nan=False, allow_infinity=False),
    "suffix": st.lists(st.floats(0.01, 1e6, allow_nan=False, allow_infinity=False), max_size=15),
    "limit": st.floats(0, 0.99, allow_nan=False, allow_infinity=False),
}


@dataclass
class Limits:
    max_portfolio_drawdown: float


def check(prefix, peak, gap, margin, suffix, limit):
    trough = peak * (1 - limit) * (1 - margin)
    equity = prefix + [peak] + gap + [trough] + suffix
    fired = check_kill_switch(pd.Series(equity, dtype=float), Limits(limit))
    assert fired is True, (prefix, peak, gap, margin, suffix, limit, trough, fired)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_check_kill_switch_clear_breach_is_detected(prefix, peak, gap, margin, suffix, limit):
    check(prefix, peak, gap, margin, suffix, limit)
