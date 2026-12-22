"""Property test: paper_trading.simulator.SimulatedBroker.submit_order#repeat-order-is-hold

Claim: Submitting the same order twice in a row leaves holdings and cash
unchanged on the second call and logs it as a hold with zero shares_delta.
"""
from hypothesis import given, settings, event, HealthCheck
from hypothesis import strategies as st

from paper_trading.simulator import SimulatedBroker

T = ['AAA', 'BBB', 'CCC']
strategies = {
    'cash': st.floats(-1e6, 1e6),
    'holdings': st.dictionaries(st.sampled_from(T), st.floats(-1e4, 1e4), max_size=3),
    'ticker': st.sampled_from(T),
    'target_weight': st.floats(-2, 2),
    'price': st.floats(0.01, 1e3) | st.just(0.0) | st.floats(-1e3, -0.01),
    'equity': st.floats(-1e6, 1e6),
}


def _broker(cash, holdings):
    b = SimulatedBroker.__new__(SimulatedBroker)
    b.cash = cash
    b.holdings = dict(holdings)
    b.fill_log = []
    return b


def check(cash, holdings, ticker, target_weight, price, equity):
    b = _broker(cash, holdings)
    b.submit_order('2024-01-02', ticker, target_weight, price, equity)
    cash1, hold1 = b.cash, dict(b.holdings)
    b.submit_order('2024-01-03', ticker, target_weight, price, equity)
    msg = (cash, holdings, ticker, target_weight, price, equity, cash1, hold1, b.cash, b.holdings, b.fill_log)
    assert b.holdings == hold1, msg
    assert b.cash == cash1, msg
    assert len(b.fill_log) == 2, msg
    assert b.fill_log[-1]['shares_delta'] == 0, msg
    assert b.fill_log[-1]['action'] == 'hold', msg


def _record_bins(target_weight, price, equity):
    if price == 0.0:
        event('price-zero')
    if price < 0:
        event('price-negative')
    if target_weight == 0:
        event('weight-zero')
    if price > 0 and abs(target_weight * equity / price) > 1e5:
        event('large-position')


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    ticker=strategies['ticker'],
    target_weight=strategies['target_weight'],
    price=strategies['price'],
    equity=strategies['equity'],
)
def test_submit_order_repeat_order_is_hold(cash, holdings, ticker, target_weight, price, equity):
    _record_bins(target_weight, price, equity)
    check(cash, holdings, ticker, target_weight, price, equity)
