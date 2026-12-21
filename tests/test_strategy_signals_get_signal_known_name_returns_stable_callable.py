"""Property strategy.signals.get_signal#known-name-returns-stable-callable:
for every registered name, get_signal returns a callable without raising, and
calling it again with the same name returns the identical object.
"""

import ast
import sys
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.signals import get_signal  # noqa: E402

strategies = {"i": st.integers(-100, 100)}

_PROBE = '__no_such_signal_probe__ #!'


def _available():
    try:
        get_signal(_PROBE)
    except ValueError as e:
        msg = str(e)
        assert 'Available: ' in msg, msg
        return ast.literal_eval(msg.split('Available: ', 1)[1])
    raise AssertionError('probe name is unexpectedly registered')


def check(i):
    available = _available()
    if not available:
        return
    name = available[i % len(available)]
    first = get_signal(name)
    assert callable(first), (i, name, first)
    second = get_signal(name)
    assert second is first, (i, name, first, second)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_get_signal_known_name_returns_stable_callable(i):
    check(i)
