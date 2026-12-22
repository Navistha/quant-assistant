"""Property: paper_trading.simulator.run_paper_trading#kill-switch-latches-flat

Once the kill switch fires it never fires again, equity stays frozen at its
halt-date value on every later date, and no fill is logged after the halt date.
"""
import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from paper_trading.simulator import run_paper_trading

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
_step = st.tuples(st.floats(-0.6, 0.3, allow_nan=False), st.sampled_from([-1.0, 0.5, 1.0, 1.0]))
strategies = {
    'paths': st.lists(st.lists(_step, min_size=6, max_size=30), min_size=1, max_size=3),
    'initial_capital': st.floats(1e3, 1e6),
}

# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------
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


def check(paths, initial_capital):
    n = min(len(p) for p in paths)
    dates = list(pd.bdate_range('2021-01-04', periods=n))
    frames = {f'T{j}': _frame(dates, _closes([r for r, _ in p[:n]]), [s for _, s in p[:n]]) for j, p in enumerate(paths)}
    with _Sandbox(frames) as sb:
        out = run_paper_trading(list(frames), 'stub', initial_capital)
    ctx = (paths, initial_capital)
    kills = [m for m in sb.msgs if 'Kill switch' in m]
    assert len(kills) <= 1, (ctx, kills)
    if not kills:
        return
    day = pd.Timestamp(kills[0][1:11])
    idx = list(out.index)
    assert day in idx, (ctx, kills[0], idx)
    h = idx.index(day)
    eq = out['equity'].tolist()
    ref = eq[h]
    for i in range(h + 1, len(eq)):
        assert abs(eq[i] - ref) <= 1e-9 * max(1.0, abs(ref)), (ctx, day, i, ref, eq[i])
    fills = next((v for key, v in sb.saved.items() if key.endswith('paper_trading_log.csv')), None)
    if fills is not None:
        for col in fills.columns:
            if 'date' in str(col).lower():
                late = [d for d in pd.to_datetime(fills[col]) if d > day]
                assert not late, (ctx, day, col, late)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(**strategies)
def test_kill_switch_latches_flat(paths, initial_capital):
    check(paths, initial_capital)
