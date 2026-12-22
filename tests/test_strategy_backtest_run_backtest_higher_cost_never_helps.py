"""Property: strategy.backtest.run_backtest#higher-cost-never-helps

Raising transaction_cost_bps never raises any daily strategy return or equity
value, and leaves the trade count unchanged.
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
    'rows': st.lists(st.tuples(st.floats(0.5, 1.5), st.floats(-1, 1)), min_size=1, max_size=40),
    'c1': st.floats(0, 100),
    'c2': st.floats(0, 100),
}


def _frame(rows):
    idx = pd.date_range('2020-01-01', periods=len(rows), freq='D')
    closes, price = [], 100.0
    for step, _ in rows:
        price *= step
        closes.append(price)
    df = pd.DataFrame(
        {'Open': closes, 'High': closes, 'Low': closes, 'Close': closes, 'Volume': [1000.0] * len(rows)},
        index=idx,
        dtype=float,
    )
    sig = pd.Series([s for _, s in rows], index=idx, dtype=float)
    return df, sig


def check(rows, c1, c2):
    lo, hi = sorted((c1, c2))
    df, sig = _frame(rows)
    a = run_backtest(df, sig, lo)
    b = run_backtest(df, sig, hi)
    ra, rb = a.returns.to_numpy(), b.returns.to_numpy()
    ea, eb = a.equity_curve.to_numpy(), b.equity_curve.to_numpy()
    assert np.all(rb <= ra), (rows, lo, hi, ra, rb)
    assert np.all(eb <= ea), (rows, lo, hi, ea, eb)
    assert a.n_trades == b.n_trades, (rows, lo, hi, a.n_trades, b.n_trades)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_run_backtest_higher_cost_never_helps(rows, c1, c2):
    check(rows, c1, c2)
