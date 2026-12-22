"""Property: strategy.backtest.run_backtest#flat-price-never-profits

When the close never changes, every daily return is at most zero, equity never
rises and stays at or below 1, sharpe and cagr are at most zero, and with zero
cost the equity stays exactly 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.backtest import run_backtest  # noqa: E402

strategies = {
    'price': st.floats(0.01, 1e6),
    'signals': st.lists(st.floats(-1, 1), min_size=1, max_size=40),
    'cost_bps': st.just(0.0) | st.floats(0, 100),
}


def check(price, signals, cost_bps):
    n = len(signals)
    idx = pd.date_range('2020-01-01', periods=n, freq='D')
    closes = [price] * n
    df = pd.DataFrame({'Open': closes, 'High': closes, 'Low': closes, 'Close': closes, 'Volume': [1000.0] * n}, index=idx, dtype=float)
    sig = pd.Series(signals, index=idx, dtype=float)
    res = run_backtest(df, sig, cost_bps)
    r = res.returns.to_numpy()
    eq = res.equity_curve.to_numpy()
    ctx = (price, signals, cost_bps)
    assert np.all(r <= 0.0), (ctx, r)
    assert np.all(eq <= 1.0), (ctx, eq)
    assert np.all(np.diff(eq) <= 0.0), (ctx, eq)
    assert res.sharpe <= 0.0, (ctx, res.sharpe)
    assert res.cagr <= 1e-12, (ctx, res.cagr)
    if cost_bps == 0:
        assert np.all(eq == 1.0), (ctx, eq)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_run_backtest_flat_price_never_profits(price, signals, cost_bps):
    check(price, signals, cost_bps)
