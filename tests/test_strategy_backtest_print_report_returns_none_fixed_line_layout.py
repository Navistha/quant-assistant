"""Property: strategy.backtest.print_report#returns-none-fixed-line-layout

print_report returns None and prints a blank line, then a header, then exactly
five lines in this order: CAGR, Sharpe ratio, Max drawdown, Win rate and
# of trades, each ending with a newline.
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
_num = st.floats(-1e3, 1e3) | st.floats(-1e-4, 1e-4)
strategies = {
    "ticker": st.text(alphabet="AB.^-= :%", max_size=12),
    "signal_name": st.text(alphabet="ab_/= :%", max_size=12),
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
        ret = print_report(ticker, signal_name, res)
    finally:
        sys.stdout = old
    out = ''.join(buf.parts)
    args = (ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades, out)
    assert ret is None, (ret, args)
    lines = out.split('\n')
    assert len(lines) == 8 and lines[0] == '' and lines[-1] == '', args
    labels = ['=== Backtest:', 'CAGR:', 'Sharpe ratio:', 'Max drawdown:', 'Win rate:', '# of trades:']
    for line, label in zip(lines[1:7], labels):
        assert line.startswith(label), (label, line, args)


# --- Bins (recorded as events for coverage statistics) ----------------------
def _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades):
    if ticker == '' and signal_name == '':
        event("bin: empty-names")
    if any(c in ticker + signal_name for c in ':%'):
        event("bin: names-with-colon-or-percent")
    if cagr < 0 and sharpe < 0 and max_drawdown < 0 and win_rate < 0:
        event("bin: all-metrics-negative")
    if n_trades == 0:
        event("bin: zero-trades")


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_print_report_returns_none_fixed_line_layout(
    ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades
):
    _record_bins(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
    check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
