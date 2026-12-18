"""Property strategy.risk.size_position#within-position-limit:
position never exceeds the position-limit after size_position.
"""

import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import RiskLimits, size_position  # noqa: E402

DAYS = 40


def to_price(returns):
    return 100.0 * (1.0 + pd.Series(returns)).cumprod()


strategies = {
    "raw_signal": st.lists(st.floats(min_value=-1.0, max_value=1.0), min_size=DAYS, max_size=DAYS).map(pd.Series),
    "price": st.lists(st.floats(min_value=-0.1, max_value=0.1), min_size=DAYS, max_size=DAYS).map(to_price),
    "max_position_weight": st.floats(min_value=0.01, max_value=1.0),
    "stop_loss_pct": st.floats(min_value=0.01, max_value=0.5),
}


def check(raw_signal, price, max_position_weight, stop_loss_pct):
    limits = RiskLimits(max_position_weight=max_position_weight, stop_loss_pct=stop_loss_pct)
    position = size_position(raw_signal, price, limits)
    assert len(position) == len(raw_signal)
    assert (position.abs() <= max_position_weight).all(), (position.abs().max(), max_position_weight)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_size_position_within_position_limit(raw_signal, price, max_position_weight, stop_loss_pct):
    check(raw_signal, price, max_position_weight, stop_loss_pct)
