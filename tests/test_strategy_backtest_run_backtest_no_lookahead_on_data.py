"""Property: strategy.backtest.run_backtest#no-lookahead-on-data

Changing prices and signal values from position k on never changes any
position, strategy return or equity value before position k.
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
    'rows': st.lists(st.tuples(st.floats(0.5, 1.5), st.floats(-1, 1)), min_size=0, max_size=40),
    'cost_bps': st.floats(0, 100),
    'k': st.integers(0, 40),
    'factor': st.floats(0.5, 2.0).filter(lambda x: x != 1.0),
    'new_sig': st.floats(-1, 1),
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


def check(rows, cost_bps, k, factor, new_sig):
    k = min(k, len(rows))
    changed = rows[:k] + [(step * factor, new_sig) for step, _ in rows[k:]]
    df, sig = _frame(rows)
    df2, sig2 = _frame(changed)
    a = run_backtest(df, sig, cost_bps)
    b = run_backtest(df2, sig2, cost_bps)
    for name in ('positions', 'returns', 'equity_curve'):
        x = getattr(a, name).to_numpy()[:k]
        y = getattr(b, name).to_numpy()[:k]
        assert np.array_equal(x, y), (rows, cost_bps, k, factor, new_sig, name, x, y)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_run_backtest_no_lookahead_on_data(rows, cost_bps, k, factor, new_sig):
    check(rows, cost_bps, k, factor, new_sig)
