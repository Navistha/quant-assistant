"""Property test: strategy.backtest.run_backtest#result-shapes-and-bounds

The equity, return and position series keep the input's length and index,
positions stay within [-1, 1], there is no trade on the first day so n_trades
is at most len(df) - 1, win_rate is in [0, 1] and max_drawdown is in [-1, 0].
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from strategy.backtest import run_backtest


strategies = {
    'rows': st.lists(st.tuples(st.floats(0.5, 1.5), st.floats(-1, 1)), min_size=1, max_size=40),
    'cost_bps': st.floats(0, 100),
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


def check(rows, cost_bps):
    df, sig = _frame(rows)
    res = run_backtest(df, sig, cost_bps)
    n = len(rows)
    ctx = (rows, cost_bps)
    for s in (res.equity_curve, res.returns, res.positions):
        assert len(s) == n and s.index.equals(df.index), (ctx, s)
    pos = res.positions.to_numpy()
    assert np.all(np.abs(pos) <= 1.0), (ctx, pos)
    assert 0 <= res.n_trades <= n - 1, (ctx, res.n_trades)
    assert 0.0 <= res.win_rate <= 1.0, (ctx, res.win_rate)
    assert -1.0 <= res.max_drawdown <= 0.0, (ctx, res.max_drawdown)
    assert np.all(res.equity_curve.to_numpy() > 0), (ctx, res.equity_curve.to_numpy())


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(rows=strategies['rows'], cost_bps=strategies['cost_bps'])
def test_run_backtest_result_shapes_and_bounds(rows, cost_bps):
    check(rows, cost_bps)
