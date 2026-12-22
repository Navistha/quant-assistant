"""Property: paper_trading.simulator.run_paper_trading#constant-prices-no-gain

When every ticker's price never changes, equity never rises above
initial_capital and never goes up from one date to the next, however the
signal trades.
"""
import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from paper_trading.simulator import run_paper_trading

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
strategies = {
    'tickers_spec': st.lists(
        st.tuples(
            st.floats(0.01, 1e4, allow_nan=False),
            st.lists(st.sampled_from([-1.0, -0.5, 0.0, 0.5, 1.0]), min_size=1, max_size=30),
        ),
        min_size=1, max_size=3,
    ),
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


def _frame(dates, closes, sigs):
    return pd.DataFrame(
        {'Open': closes, 'High': closes, 'Low': closes, 'Close': closes,
         'Volume': [1e6] * len(closes), 'Sig': [float(s) for s in sigs]},
        index=pd.DatetimeIndex(dates, name='Date'),
    )


def check(tickers_spec, initial_capital):
    n = min(len(s) for _, s in tickers_spec)
    dates = list(pd.bdate_range('2021-01-04', periods=n))
    frames = {f'T{j}': _frame(dates, [level] * n, sigs[:n]) for j, (level, sigs) in enumerate(tickers_spec)}
    with _Sandbox(frames):
        eq = run_paper_trading(list(frames), 'stub', initial_capital)['equity'].tolist()
    ctx = (tickers_spec, initial_capital, eq)
    tol = 1e-9 * initial_capital
    assert len(eq) == n, ctx
    assert eq[0] <= initial_capital + tol, ctx
    for i in range(1, n):
        assert eq[i] <= eq[i - 1] + tol, (ctx, i)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(**strategies)
def test_constant_prices_no_gain(tickers_spec, initial_capital):
    check(tickers_spec, initial_capital)
