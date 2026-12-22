"""Property paper_trading.simulator.SimulatedBroker.submit_order#fill-log-consistent:
each order appends exactly one fill record whose shares_delta equals the change in
holdings, whose action matches that change's sign, and whose cash_after, date,
ticker, price and target_weight match the order and the broker's new state.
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
    "date": st.sampled_from(["2024-01-02", "2024-06-28", None]),
}


def _broker(cash, holdings):
    b = SimulatedBroker.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    b.fill_log = [{"sentinel": True}]
    return b


def check(cash, holdings, ticker, target_weight, price, equity, date):
    b = _broker(cash, holdings)
    old = holdings.get(ticker, 0.0)
    b.submit_order(date, ticker, target_weight, price, equity)
    msg = (cash, holdings, ticker, target_weight, price, equity, date, b.fill_log)
    assert len(b.fill_log) == 2 and b.fill_log[0] == {"sentinel": True}, msg
    rec = b.fill_log[-1]
    new = b.holdings[ticker]
    assert rec["shares_delta"] == new - old, msg
    d = rec["shares_delta"]
    expected_action = "buy" if d > 0 else ("sell" if d < 0 else "hold")
    assert rec["action"] == expected_action, msg
    assert rec["cash_after"] == b.cash, msg
    assert rec["date"] == date and rec["ticker"] == ticker, msg
    assert rec["price"] == price and rec["target_weight"] == target_weight, msg


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_submit_order_fill_log_consistent(
    cash, holdings, ticker, target_weight, price, equity, date
):
    check(cash, holdings, ticker, target_weight, price, equity, date)
