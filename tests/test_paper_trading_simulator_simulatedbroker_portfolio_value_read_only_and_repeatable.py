"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#read-only-and-repeatable

portfolio_value changes neither the broker's cash and holdings nor the prices
dict, and calling it twice gives the same value.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hypothesis import given, settings
from hypothesis import strategies as st

from paper_trading.simulator import SimulatedBroker

TICKERS = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE']


def fin(lo, hi):
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


strategies = {
    'cash': fin(-1e6, 1e6),
    'holdings': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
    'prices': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
}


def _broker(cash, holdings):
    b = object.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    return b


def check(cash, holdings, prices):
    h0 = dict(holdings)
    p0 = dict(prices)
    b = _broker(cash, holdings)
    v1 = b.portfolio_value(prices)
    v2 = b.portfolio_value(prices)
    assert b.cash == cash, (cash, holdings, prices, b.cash)
    assert b.holdings == h0, (cash, holdings, prices, b.holdings)
    assert prices == p0, (cash, holdings, p0, prices)
    assert v1 == v2, (cash, holdings, prices, v1, v2)


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_portfolio_value_read_only_and_repeatable(cash, holdings, prices):
    check(cash, holdings, prices)
