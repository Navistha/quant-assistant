"""Property: strategy.backtest.print_report#header-names-ticker-then-signal

The output starts with a newline and then a header holding the ticker and
signal name exactly as given, ticker first, for any text, including empty,
non-ASCII and multi-line text.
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
    "ticker": st.text(max_size=20),
    "signal_name": st.text(max_size=20),
    "cagr": _num,
    "sharpe": _num,
    "max_drawdown": _num,
    "win_rate": _num,
    "n_trades": st.integers(-10**6, 10**6),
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
    head = '\n=== Backtest: ' + ticker + ' / ' + signal_name + ' ===\n'
    assert out.startswith(head), args


# --- Bins (recorded as events for coverage statistics) ----------------------
def _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades):
    if ticker == '':
        event("bin: empty-ticker")
    if '\n' in ticker + signal_name:
        event("bin: newline-in-name")
    if '/' in ticker + signal_name:
        event("bin: separator-inside-name")
    if any(ord(c) > 127 for c in ticker + signal_name):
        event("bin: non-ascii-name")


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_print_report_header_names_ticker_then_signal(
    ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades
):
    _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
    check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
