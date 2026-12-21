"""Property strategy.signals.get_signal#unknown-name-raises-valueerror:
for any name that is not registered, get_signal raises ValueError, and the
message contains the requested name and every registered name.
"""

import ast
import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import get_signal  # noqa: E402

strategies = {
    "name": st.one_of(
        st.text(max_size=30),
        st.sampled_from(["", " ", "momentum", "Momentum", " momentum", "momentum ", "mean_reversion", "MEAN_REVERSION", "dual_moving_average", "dual-moving-average", "momentum_signal"]),
    ),
}

_PROBE = '__no_such_signal_probe__ #!'


def _available():
    try:
        get_signal(_PROBE)
    except ValueError as e:
        msg = str(e)
        assert 'Available: ' in msg, msg
        return ast.literal_eval(msg.split('Available: ', 1)[1])
    raise AssertionError('probe name is unexpectedly registered')


def check(name):
    available = _available()
    if name in available:
        return
    try:
        out = get_signal(name)
    except ValueError as e:
        msg = str(e)
        assert name in msg, (name, msg)
        for a in available:
            assert repr(a) in msg, (name, a, msg)
        return
    raise AssertionError(f'no ValueError for unregistered name {name!r}, available={available!r}: got {out!r}')


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_get_signal_unknown_name_raises_valueerror(name):
    check(name)
