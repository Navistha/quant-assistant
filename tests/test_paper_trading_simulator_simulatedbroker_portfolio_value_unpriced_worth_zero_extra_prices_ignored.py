"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#unpriced-worth-zero-extra-prices-ignored

Claim: A held ticker with no price counts as price 0.0, and prices for tickers
not held never change the value.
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
    b = _broker(cash, holdings)
    v = b.portfolio_value(prices)
    held_only = {t: p for t, p in prices.items() if t in holdings}
    filled = {t: prices.get(t, 0.0) for t in holdings}
    v_held = b.portfolio_value(held_only)
    v_filled = b.portfolio_value(filled)
    assert v == v_held, (cash, holdings, prices, v, v_held)
    assert v == v_filled, (cash, holdings, prices, v, v_filled)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    prices=strategies['prices'],
)
def test_portfolio_value_unpriced_worth_zero_extra_prices_ignored(cash, holdings, prices):
    check(cash, holdings, prices)
