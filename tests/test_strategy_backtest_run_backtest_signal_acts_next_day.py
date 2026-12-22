"""Property: strategy.backtest.run_backtest#signal-acts-next-day

Changing the signal at position k and after, with prices kept the same,
never changes any position, return or equity value at positions up to and
including k, because a signal only takes effect the next day.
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
    'cost_bps': st.floats(0, 100),
    'k': st.integers(0, 39),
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


def check(rows, cost_bps, k, new_sig):
    k = min(k, len(rows) - 1)
    changed = rows[:k] + [(step, new_sig) for step, _ in rows[k:]]
    df, sig = _frame(rows)
    df2, sig2 = _frame(changed)
    a = run_backtest(df, sig, cost_bps)
    b = run_backtest(df2, sig2, cost_bps)
    for name in ('positions', 'returns', 'equity_curve'):
        x = getattr(a, name).to_numpy()[:k + 1]
        y = getattr(b, name).to_numpy()[:k + 1]
        assert np.array_equal(x, y), (rows, cost_bps, k, new_sig, name, x, y)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_run_backtest_signal_acts_next_day(rows, cost_bps, k, new_sig):
    check(rows, cost_bps, k, new_sig)
