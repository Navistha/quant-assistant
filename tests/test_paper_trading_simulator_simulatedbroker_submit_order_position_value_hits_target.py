"""Property paper_trading.simulator.SimulatedBroker.submit_order#position-value-hits-target:
after the order, the ticker's holding times price equals target_weight times equity
when price is positive, the holding is zero when price is zero or negative, and no
other ticker's holding changes.
"""

import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_trading.simulator import SimulatedBroker  # noqa: E402

T = ["AAA", "BBB", "CCC"]
strategies = {
    "cash": st.floats(-1e6, 1e6),
    "holdings": st.dictionaries(st.sampled_from(T), st.floats(-1e4, 1e4), max_size=3),
    "ticker": st.sampled_from(T),
    "target_weight": st.floats(-2, 2),
    "price": st.floats(0.01, 1e3) | st.just(0.0) | st.floats(-1e3, -0.01),
    "equity": st.floats(-1e6, 1e6),
}


def _broker(cash, holdings):
    b = SimulatedBroker.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    b.fill_log = []
    return b


def check(cash, holdings, ticker, target_weight, price, equity):
    b = _broker(cash, holdings)
    b.submit_order("2024-01-02", ticker, target_weight, price, equity)
    got = b.holdings[ticker]
    msg = (cash, holdings, ticker, target_weight, price, equity, got)
    if price > 0:
        want_value = target_weight * equity
        assert abs(got * price - want_value) <= 1e-9 * max(1.0, abs(want_value)), msg
    else:
        assert got == 0.0, msg
    for t, v in holdings.items():
        if t != ticker:
            assert b.holdings[t] == v, (msg, t, b.holdings)
    assert set(b.holdings) == set(holdings) | {ticker}, (msg, b.holdings)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_submit_order_position_value_hits_target(
    cash, holdings, ticker, target_weight, price, equity
):
    check(cash, holdings, ticker, target_weight, price, equity)
