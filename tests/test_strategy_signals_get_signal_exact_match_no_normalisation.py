"""Property test: strategy.signals.get_signal#exact-match-no-normalisation

Lookup is an exact key match: a case-changed, padded or otherwise altered
version of a registered name that is not itself registered raises ValueError.
"""
import ast
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hypothesis import event, given, settings
from hypothesis import strategies as st

from strategy.signals import get_signal

# --- Strategy (from the property) -------------------------------------------
strategies = {
    "i": st.integers(0, 50),
    "transform": st.sampled_from(
        ["upper", "title", "swapcase", "pad-left", "pad-right", "suffix", "drop-last"]
    ),
}

# --- Check code (from the property) -----------------------------------------
_PROBE = '__no_such_signal_probe__ #!'


def _available():
    try:
        get_signal(_PROBE)
    except ValueError as e:
        msg = str(e)
        assert 'Available: ' in msg, msg
        return ast.literal_eval(msg.split('Available: ', 1)[1])
    raise AssertionError('probe name is unexpectedly registered')


_T = {
    'upper': str.upper,
    'title': str.title,
    'swapcase': str.swapcase,
    'pad-left': lambda s: ' ' + s,
    'pad-right': lambda s: s + ' ',
    'suffix': lambda s: s + '_signal',
    'drop-last': lambda s: s[:-1],
}


def check(i, transform):
    available = _available()
    if not available:
        return
    base = available[i % len(available)]
    variant = _T[transform](base)
    if variant in available:
        return
    try:
        out = get_signal(variant)
    except ValueError:
        return
    raise AssertionError(f'variant {variant!r} of {base!r} ({transform}) was accepted: {out!r}')


# --- Input categories (bins) ------------------------------------------------
def _bin(transform):
    if transform in ('upper', 'title', 'swapcase'):
        return 'case-change'
    if transform in ('pad-left', 'pad-right'):
        return 'whitespace-pad'
    if transform == 'suffix':
        return 'suffix-added'
    if transform == 'drop-last':
        return 'truncated'
    return 'other'


# --- Test -------------------------------------------------------------------
@settings(max_examples=500, deadline=None)
@given(**strategies)
def test_get_signal_exact_match_no_normalisation(i, transform):
    event(f"bin: {_bin(transform)}")
    check(i, transform)
