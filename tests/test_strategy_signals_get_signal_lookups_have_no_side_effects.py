"""Property strategy.signals.get_signal#lookups-have-no-side-effects:
any sequence of get_signal calls, successful or failing, leaves the set of
registered names and the object returned for each registered name unchanged.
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
    "calls": st.lists(st.one_of(st.integers(-50, 50), st.text(max_size=20)), max_size=10),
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


def check(calls):
    before = _available()
    funcs_before = {n: get_signal(n) for n in before}
    for c in calls:
        if isinstance(c, int):
            name = before[c % len(before)] if before else str(c)
        else:
            name = c
        try:
            get_signal(name)
        except ValueError:
            assert name not in before, (calls, name, before)
    after = _available()
    assert after == before, (calls, before, after)
    for n in before:
        assert get_signal(n) is funcs_before[n], (calls, n)


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_get_signal_lookups_have_no_side_effects(calls):
    check(calls)
