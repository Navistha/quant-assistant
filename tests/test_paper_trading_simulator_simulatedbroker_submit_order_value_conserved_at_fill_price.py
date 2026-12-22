"""Property paper_trading.simulator.SimulatedBroker.submit_order#value-conserved-at-fill-price:
an instant fill with no slippage conserves value: cash plus the ticker's holding
times price is the same before and after the order.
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
    old = holdings.get(ticker, 0.0)
    before = cash + old * price
    b.submit_order("2024-01-02", ticker, target_weight, price, equity)
    new = b.holdings[ticker]
    after = b.cash + new * price
    tol = 1e-9 * max(1.0, abs(cash), abs(old * price), abs(new * price), abs(b.cash))
    assert abs(after - before) <= tol, (
        cash, holdings, ticker, target_weight, price, equity, b.cash, new, before, after
    )


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_submit_order_value_conserved_at_fill_price(
    cash, holdings, ticker, target_weight, price, equity
):
    check(cash, holdings, ticker, target_weight, price, equity)
