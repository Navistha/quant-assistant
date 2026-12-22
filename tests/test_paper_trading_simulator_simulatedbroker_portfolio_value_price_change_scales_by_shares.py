"""Property test: paper_trading.simulator.SimulatedBroker.portfolio_value#price-change-scales-by-shares

Claim: Changing the price of one held ticker by some amount changes the value by
that ticker's shares times the amount, within float tolerance.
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
    'holdings': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), min_size=1, max_size=5),
    'prices': st.dictionaries(st.sampled_from(TICKERS), fin(-1e4, 1e4), max_size=5),
    'idx': st.integers(0, 10),
    'delta': fin(-1e4, 1e4),
}

# --- check ----------------------------------------------------------------


def _broker(cash, holdings):
    b = object.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    return b


def check(cash, holdings, prices, idx, delta):
    t = sorted(holdings)[idx % len(holdings)]
    b = _broker(cash, holdings)
    v1 = b.portfolio_value(prices)
    old = prices.get(t, 0.0)
    moved = dict(prices)
    moved[t] = old + delta
    v2 = b.portfolio_value(moved)
    expected = holdings[t] * (moved[t] - old)
    scale = 1.0 + abs(cash) + sum(abs(s) * (abs(prices.get(k, 0.0)) + abs(delta)) for k, s in holdings.items())
    assert abs((v2 - v1) - expected) <= 1e-9 * scale, (cash, holdings, prices, t, delta, v1, v2, expected)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    prices=strategies['prices'],
    idx=strategies['idx'],
    delta=strategies['delta'],
)
def test_portfolio_value_price_change_scales_by_shares(cash, holdings, prices, idx, delta):
    check(cash, holdings, prices, idx, delta)
