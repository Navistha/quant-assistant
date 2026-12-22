"""Property test: paper_trading.simulator.run_paper_trading#index-is-sorted-common-dates

Claim: The returned frame has exactly one 'equity' column, one row per date that
every ticker has, in ascending order even when input rows are reversed, and every
equity value is finite.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from paper_trading.simulator import run_paper_trading

# --- strategy -------------------------------------------------------------

_step = st.tuples(st.floats(-0.5, 0.5, allow_nan=False), st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0]))
_ticker = st.tuples(st.integers(0, 6), st.booleans(), st.lists(_step, min_size=1, max_size=30))
strategies = {
    'series': st.lists(_ticker, min_size=1, max_size=3),
    'initial_capital': st.floats(1e3, 1e6),
}

# --- check ----------------------------------------------------------------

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


def check(series, initial_capital):
    base = pd.bdate_range('2021-01-04', periods=40)
    frames, tickers, date_sets = {}, [], []
    for j, (off, rev, steps) in enumerate(series):
        dates = list(base[off:off + len(steps)])
        f = _frame(dates, _closes([r for r, _ in steps]), [s for _, s in steps])
        if rev:
            f = f.iloc[::-1]
        frames[f'T{j}'] = f
        tickers.append(f'T{j}')
        date_sets.append(set(dates))
    common = sorted(set.intersection(*date_sets))
    assume(common)
    with _Sandbox(frames):
        out = run_paper_trading(tickers, 'stub', initial_capital)
    ctx = (series, initial_capital)
    assert list(out.index) == common, (ctx, list(out.index), common)
    assert list(out.columns) == ['equity'], (ctx, list(out.columns))
    bad = [v for v in out['equity'] if not (v == v and abs(v) != float('inf'))]
    assert not bad, (ctx, bad)


# --- test -----------------------------------------------------------------


@settings(max_examples=2000, deadline=None)
@given(
    series=strategies['series'],
    initial_capital=strategies['initial_capital'],
)
def test_run_paper_trading_index_is_sorted_common_dates(series, initial_capital):
    check(series, initial_capital)
