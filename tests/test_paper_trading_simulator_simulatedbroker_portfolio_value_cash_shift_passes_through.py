"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#cash-shift-passes-through

Claim: With the same holdings and prices, raising or lowering cash by d changes
the value by d, within float tolerance.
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
    'd': fin(-1e6, 1e6),
}

# --- check ----------------------------------------------------------------


def _broker(cash, holdings):
    b = object.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    return b


def check(cash, holdings, prices, d):
    new_cash = cash + d
    v1 = _broker(cash, holdings).portfolio_value(prices)
    v2 = _broker(new_cash, holdings).portfolio_value(prices)
    expected = new_cash - cash
    scale = 1.0 + abs(cash) + abs(d) + sum(abs(s) * abs(prices.get(t, 0.0)) for t, s in holdings.items())
    assert abs((v2 - v1) - expected) <= 1e-9 * scale, (cash, holdings, prices, d, v1, v2)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    prices=strategies['prices'],
    d=strategies['d'],
)
def test_portfolio_value_cash_shift_passes_through(cash, holdings, prices, d):
    check(cash, holdings, prices, d)
