"""Property strategy.risk.check_kill_switch#breach-latches-after-appending:
if the kill switch fires on an equity curve, it still fires after any further
equity values are appended, and the result is always a plain bool.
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
    "tail": st.lists(st.floats(0, 1e6, allow_nan=False, allow_infinity=False), max_size=20),
    "limit": st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False),
}


@dataclass
class Limits:
    max_portfolio_drawdown: float


def check(equity, tail, limit):
    lim = Limits(limit)
    before = check_kill_switch(pd.Series(equity, dtype=float), lim)
    after = check_kill_switch(pd.Series(equity + tail, dtype=float), lim)
    assert isinstance(before, bool) and isinstance(after, bool), (equity, tail, limit, before, after)
    assert (not before) or after, (equity, tail, limit, before, after)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_check_kill_switch_breach_latches_after_appending(equity, tail, limit):
    check(equity, tail, limit)
