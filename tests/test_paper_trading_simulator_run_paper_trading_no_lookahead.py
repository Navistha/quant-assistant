"""Property test: paper_trading.simulator.run_paper_trading#no-lookahead.

Changing prices and raw signals from date k on, date k included, never changes
any equity value before date k.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from hypothesis import assume, given, settings, HealthCheck
from hypothesis import strategies as st

from paper_trading.simulator import run_paper_trading

_ret = st.floats(-0.5, 0.5, allow_nan=False)
_sig = st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0])
strategies = {
    'paths': st.lists(st.lists(st.tuples(_ret, _sig, _ret, _sig), min_size=1, max_size=30), min_size=1, max_size=3),
    'k': st.integers(0, 29),
    'initial_capital': st.floats(1e3, 1e6),
}

_MISSING = object()


# Generated frames stand in for the price cache, the 'Sig' column is the raw signal,
# and CSV writes and prints stay in memory; sizing, kill switch and broker are real.
class _Sandbox:
    def __init__(self, frames):
        self.frames = frames
        self.msgs = []
        self.saved = {}

    def __enter__(self):
        g = run_paper_trading.__globals__
        self.g = g
        self.old = {n: g.get(n, _MISSING) for n in ('load_cached', 'get_signal', 'print')}
        self.old_csv = pd.DataFrame.to_csv
        frames, msgs, saved = self.frames, self.msgs, self.saved
        g['load_cached'] = lambda t: frames[t].copy()
        g['get_signal'] = lambda name: (lambda df: df['Sig'].astype(float))
        g['print'] = lambda *a, **k: msgs.append(' '.join(str(x) for x in a))

        def _to_csv(df, path=None, *a, **k):
            saved[str(path)] = df.copy()

        pd.DataFrame.to_csv = _to_csv
        return self

    def __exit__(self, *exc):
        pd.DataFrame.to_csv = self.old_csv
        for n, v in self.old.items():
            if v is _MISSING:
                self.g.pop(n, None)
            else:
                self.g[n] = v
        return False


def _closes(rets):
    out, p = [], 100.0
    for r in rets:
        p *= 1.0 + r
        out.append(p)
    return out


def _frame(dates, closes, sigs):
    return pd.DataFrame(
        {'Open': closes, 'High': closes, 'Low': closes, 'Close': closes,
         'Volume': [1e6] * len(closes), 'Sig': [float(s) for s in sigs]},
        index=pd.DatetimeIndex(dates, name='Date'),
    )


def check(paths, k, initial_capital):
    n = min(len(p) for p in paths)
    k = min(k, n - 1)
    dates = list(pd.bdate_range('2021-01-04', periods=n))
    orig, changed = {}, {}
    for j, p in enumerate(paths):
        p = p[:n]
        orig[f'T{j}'] = _frame(dates, _closes([a for a, _, _, _ in p]), [b for _, b, _, _ in p])
        changed[f'T{j}'] = _frame(
            dates,
            _closes([a if i < k else c for i, (a, _, c, _) in enumerate(p)]),
            [b if i < k else d for i, (_, b, _, d) in enumerate(p)],
        )
    tickers = list(orig)
    with _Sandbox(orig):
        before = run_paper_trading(tickers, 'stub', initial_capital)['equity'].tolist()
    with _Sandbox(changed):
        after = run_paper_trading(tickers, 'stub', initial_capital)['equity'].tolist()
    ctx = (paths, k, initial_capital)
    assert len(before) == len(after) == n, (ctx, before, after)
    for i in range(k):
        x, y = before[i], after[i]
        same = x == y or (x != x and y != y) or abs(x - y) <= 1e-9 * max(1.0, abs(x))
        assert same, (ctx, i, x, y)


@settings(max_examples=200, deadline=None, suppress_health_check=list(HealthCheck))
@given(**strategies)
def test_run_paper_trading_no_lookahead(paths, k, initial_capital):
    check(paths, k, initial_capital)
