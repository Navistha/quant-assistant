"""Property: strategy.backtest.print_report#percent-fields-round-to-value

The CAGR, Max drawdown and Win rate lines each show their value as a
percentage ending in '%' that, divided by 100, is within half a basis point
of the value, with the sign kept.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from strategy.backtest import print_report


_num = st.floats(-1e3, 1e3) | st.floats(-1e-4, 1e-4)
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
    wanted = (('CAGR:', cagr), ('Max drawdown:', max_drawdown), ('Win rate:', win_rate))
    fields = {}
    for line in out.split('\n'):
        for label, _ in wanted:
            if line.startswith(label):
                fields[label] = line[len(label):].strip()
    for label, value in wanted:
        text = fields.get(label)
        assert text is not None and text.endswith('%'), (label, text, args)
        shown = float(text[:-1]) / 100
        assert abs(shown - value) <= 5.0001e-5 + 1e-12 * abs(value), (label, shown, value, args)


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_print_report_percent_fields_round_to_value(
    ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades
):
    check(ticker, signal_name, cagr, sharpe, max_drawdown, win_rate, n_trades)
