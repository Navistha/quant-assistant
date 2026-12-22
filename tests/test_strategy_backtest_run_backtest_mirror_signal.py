"""Property: strategy.backtest.run_backtest#mirror-signal

Negating the signal keeps the trade count the same and never makes the two
daily returns sum above zero, and with zero cost it negates every daily return
exactly.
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
    'cost_bps': st.just(0.0) | st.floats(0, 100),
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
    a = run_backtest(df, sig, cost_bps)
    b = run_backtest(df, -sig, cost_bps)
    ra, rb = a.returns.to_numpy(), b.returns.to_numpy()
    assert a.n_trades == b.n_trades, (rows, cost_bps, a.n_trades, b.n_trades)
    assert np.all(ra + rb <= 0.0), (rows, cost_bps, ra, rb)
    if cost_bps == 0:
        assert np.array_equal(rb, -ra), (rows, cost_bps, ra, rb)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_run_backtest_mirror_signal(rows, cost_bps):
    check(rows, cost_bps)
