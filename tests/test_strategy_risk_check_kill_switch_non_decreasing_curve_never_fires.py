"""Property: strategy.risk.check_kill_switch#non-decreasing-curve-never-fires

A positive equity curve that never goes down has no drawdown, so it never
fires for any max_portfolio_drawdown of zero or more.
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd
from hypothesis import event, given, settings
from hypothesis import strategies as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from strategy.risk import check_kill_switch  # noqa: E402


strategies = {
    "start": st.floats(0.01, 1e6, allow_nan=False, allow_infinity=False),
    "steps": st.lists(st.floats(0, 1e3, allow_nan=False, allow_infinity=False), max_size=30),
    "limit": st.floats(0, 1.5, allow_nan=False, allow_infinity=False),
}


@dataclass
class Limits:
    max_portfolio_drawdown: float


def check(start, steps, limit):
    equity = [start]
    for s in steps:
        equity.append(equity[-1] + s)
    fired = check_kill_switch(pd.Series(equity, dtype=float), Limits(limit))
    assert fired is False, (start, steps, limit, equity, fired)


def _record_bins(start, steps, limit):
    if len(steps) == 0:
        event("single-point")
    if limit == 0:
        event("limit-zero")
    if 0.0 in steps:
        event("flat-segment")
    if len(steps) > 0 and all(s == 0 for s in steps):
        event("all-flat")
    if limit > 1:
        event("limit-above-one")


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_check_kill_switch_non_decreasing_curve_never_fires(start, steps, limit):
    _record_bins(start, steps, limit)
    check(start, steps, limit)
