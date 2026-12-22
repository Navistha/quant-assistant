"""Property test: strategy.backtest.print_report#sharpe-shown-to-two-decimals.

The Sharpe ratio line shows a plain number, not a percentage, within 0.005 of
result.sharpe, with the sign kept.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hypothesis import given, settings
from hypothesis import strategies as st

from strategy.backtest import print_report

_num = st.floats(-1e3, 1e3) | st.floats(-1e-2, 1e-2)
strategies = {
    "ticker": st.text(alphabet="AB.^-= ", max_size=8),
    "signal_name": st.text(alphabet="ab_/= ", max_size=8),
    "cagr": _num,
    "sharpe": _num,
    "max_drawdown": _num,
    "win_rate": _num,
    "n_trades": st.integers(-10**6, 10**6),
}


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
    texts = [line[len('Sharpe ratio:'):].strip() for line in out.split('\n') if line.startswith('Sharpe ratio:')]
    assert len(texts) == 1, (texts, args)
    text = texts[0]
    assert not text.endswith('%'), (text, args)
    shown = float(text)
    assert abs(shown - sharpe) <= 0.0050001 + 1e-12 * abs(sharpe), (shown, sharpe, args)


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_print_report_sharpe_shown_to_two_decimals(
    ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades
):
    check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
