"""Property test: paper_trading.simulator.SimulatedBroker.submit_order#weight-sign-mirror

Claim: Starting with no position in the ticker, negating target_weight negates
the resulting holding, swaps buy and sell (hold stays hold), and moves cash by
the same amount in the opposite direction.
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
    start = {t: v for t, v in holdings.items() if t != ticker}
    a = _broker(cash, start)
    b = _broker(cash, start)
    a.submit_order('2024-01-02', ticker, target_weight, price, equity)
    b.submit_order('2024-01-02', ticker, -target_weight, price, equity)
    msg = (cash, start, ticker, target_weight, price, equity, a.holdings, b.holdings, a.cash, b.cash)
    assert a.holdings[ticker] == -b.holdings[ticker], msg
    flip = {'buy': 'sell', 'sell': 'buy', 'hold': 'hold'}
    assert b.fill_log[-1]['action'] == flip[a.fill_log[-1]['action']], (msg, a.fill_log, b.fill_log)
    da, db = a.cash - cash, b.cash - cash
    assert abs(da + db) <= 1e-9 * max(1.0, abs(cash), abs(da), abs(db)), (msg, da, db)


def _record_bins(holdings, ticker, target_weight, price, equity):
    if target_weight == 0:
        event('weight-zero')
    if price <= 0:
        event('price-nonpositive')
    if equity < 0 and price > 0:
        event('equity-negative')
    if ticker in holdings:
        event('ticker-in-input-dropped')


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    cash=strategies['cash'],
    holdings=strategies['holdings'],
    ticker=strategies['ticker'],
    target_weight=strategies['target_weight'],
    price=strategies['price'],
    equity=strategies['equity'],
)
def test_submit_order_weight_sign_mirror(cash, holdings, ticker, target_weight, price, equity):
    _record_bins(holdings, ticker, target_weight, price, equity)
    check(cash, holdings, ticker, target_weight, price, equity)
