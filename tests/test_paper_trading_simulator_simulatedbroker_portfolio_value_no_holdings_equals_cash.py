"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#no-holdings-equals-cash

Claim: A broker with no holdings is worth exactly its cash, whatever prices are given.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hypothesis import given, settings
from hypothesis import strategies as st

from paper_trading.simulator import SimulatedBroker

# --- strategy -------------------------------------------------------------

TICKERS = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE']


def fin(lo, hi):
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


strategies = {
    'cash': fin(-1e6, 1e6),
    'prices': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
}

# --- check ----------------------------------------------------------------


def _broker(cash, holdings):
    b = object.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    return b


def check(cash, prices):
    b = _broker(cash, {})
    v = b.portfolio_value(prices)
    assert v == cash, (cash, prices, v)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(cash=strategies['cash'], prices=strategies['prices'])
def test_portfolio_value_no_holdings_equals_cash(cash, prices):
    check(cash, prices)
