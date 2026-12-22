"""Property: strategy.backtest.print_report#trade-count-printed-exactly

The '# of trades' line shows result.n_trades as an exact integer, with no
rounding, scaling or percent sign, including zero, negative and large counts.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from hypothesis import event, given, settings
from hypothesis import strategies as st

from strategy.backtest import print_report

# --- Strategy (from the property) -------------------------------------------
_num = st.floats(-1e3, 1e3)
strategies = {
    "ticker": st.text(alphabet="AB.^-= ", max_size=8),
    "signal_name": st.text(alphabet="ab_/= ", max_size=8),
    "cagr": _num,
    "sharpe": _num,
    "max_drawdown": _num,
    "win_rate": _num,
    "n_trades": st.integers(-10**12, 10**12) | st.integers(-2, 2),
}


# --- Check (from the property) ----------------------------------------------
class _Res:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Buf:
    def __init__(self):
        self.parts = []

    def write(self, s):
        self.parts.append(s)
        return len(s)

    def flush(self):
        pass


def check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades):
    res = _Res(cagr=cagr, sharpe=sharpe, max_drawdown=max_drawdown, win_rate=win_rate, n_trades=n_trades)
    buf = _Buf()
    old = sys.stdout
    sys.stdout = buf
    try:
        print_report(ticker, signal_name, res)
    finally:
        sys.stdout = old
    out = ''.join(buf.parts)
    args = (ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades, out)
    texts = [line[len('# of trades:'):].strip() for line in out.split('\n') if line.startswith('# of trades:')]
    assert len(texts) == 1, (texts, args)
    assert int(texts[0]) == n_trades, (texts[0], args)


# --- Bins (recorded as events for coverage statistics) ----------------------
def _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades):
    if n_trades == 0:
        event("bin: zero-trades")
    if n_trades == 1:
        event("bin: one-trade")
    if n_trades < 0:
        event("bin: negative-count")
    if abs(n_trades) > 10**9:
        event("bin: huge-count")


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_print_report_trade_count_printed_exactly(
    ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades
):
    _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
    check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
