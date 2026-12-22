"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#holdings-order-irrelevant

Claim: Reversing the insertion order of the holdings dict leaves the value
unchanged, within float tolerance.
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
    'holdings': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
    'prices': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
}

# --- check ----------------------------------------------------------------


def _broker(cash, holdings):
    b = object.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    return b


def check(cash, holdings, prices):
    rev = dict(reversed(list(holdings.items())))
    v1 = _broker(cash, holdings).portfolio_value(prices)
    v2 = _broker(cash, rev).portfolio_value(prices)
    scale = 1.0 + abs(cash) + sum(abs(s) * abs(prices.get(t, 0.0)) for t, s in holdings.items())
    assert abs(v1 - v2) <= 1e-9 * scale, (cash, holdings, prices, v1, v2)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    prices=strategies['prices'],
)
def test_portfolio_value_holdings_order_irrelevant(cash, holdings, prices):
    check(cash, holdings, prices)
