"""Property test for paper_trading/simulator.py::run_paper_trading.

Property id: paper_trading.simulator.run_paper_trading#kill-switch-not-before-sixth-date

Claim: The kill switch never fires on any of the first five common dates, even
after a deep early crash, and never fires at all when there are five dates or
fewer.
"""

import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from paper_trading.simulator import run_paper_trading

strategies = {
    'paths': st.lists(
        st.tuples(
            st.lists(st.floats(-0.9, 0.1, allow_nan=False), min_size=1, max_size=5),
            st.lists(st.floats(-0.5, 0.5, allow_nan=False), max_size=10),
        ),
        min_size=1, max_size=2,
    ),
    'sig': st.sampled_from([1.0, 0.5, -1.0]),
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


def check(paths, sig, initial_capital):
    rets = [list(e) + list(l) for e, l in paths]
    n = min(len(r) for r in rets)
    dates = list(pd.bdate_range('2021-01-04', periods=n))
    frames = {f'T{j}': _frame(dates, _closes(r[:n]), [sig] * n) for j, r in enumerate(rets)}
    with _Sandbox(frames) as sb:
        out = run_paper_trading(list(frames), 'stub', initial_capital)
    kills = [m for m in sb.msgs if 'Kill switch' in m]
    ctx = (paths, sig, initial_capital, kills)
    idx = list(out.index)
    if n <= 5:
        assert not kills, ctx
    for m in kills:
        day = pd.Timestamp(m[1:11])
        assert day in idx, (ctx, idx)
        h = idx.index(day)
        assert h >= 5, (ctx, h)


@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(**strategies)
def test_run_paper_trading_kill_switch_not_before_sixth_date(paths, sig, initial_capital):
    check(paths, sig, initial_capital)
