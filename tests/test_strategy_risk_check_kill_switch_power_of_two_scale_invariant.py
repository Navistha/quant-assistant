import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings, event
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass  # noqa: E402

from strategy.risk import check_kill_switch  # noqa: E402


@dataclass
class Limits:
    max_portfolio_drawdown: float


strategies = {
    "equity": st.lists(
        st.floats(1e-3, 1e6, allow_nan=False, allow_infinity=False) | st.just(0.0),
        max_size=30,
    ),
    "exp": st.integers(-10, 10),
    "limit": st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False),
}


def check(equity, exp, limit):
    c = 2.0 ** exp
    scaled = [x * c for x in equity]
    lim = Limits(limit)
    a = check_kill_switch(pd.Series(equity, dtype=float), lim)
    b = check_kill_switch(pd.Series(scaled, dtype=float), lim)
    assert a == b, (equity, exp, limit, a, b)


@settings(max_examples=2000)
@given(strategies["equity"], strategies["exp"], strategies["limit"])
def test_strategy_risk_check_kill_switch_power_of_two_scale_invariant(equity, exp, limit):
    # Bins (for coverage reporting only; they do not change the property).
    if exp == 0:
        event("bin:scale-one")
    if exp < 0:
        event("bin:shrink")
    if any(b < a for a, b in zip(equity, equity[1:])):
        event("bin:has-drawdown")
    if len(equity) > 0 and equity[0] == 0.0:
        event("bin:leading-zero")
    if len(equity) == 0:
        event("bin:empty")

    check(equity, exp, limit)
