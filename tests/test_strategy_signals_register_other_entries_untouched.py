"""Property: strategy.signals.register#other-entries-untouched

Registering under a name adds only that key: every other registry entry,
including one registered just before, keeps the same object, and no other
keys appear.
"""
from hypothesis import given, settings, strategies as st

from strategy.signals import register


def _make_fn():
    def fn(prices):
        return prices
    return fn


fns = st.one_of(st.builds(_make_fn), st.none(), st.integers(-5, 5))
strategies = {
    'name': st.text(alphabet='abAB _', max_size=6),
    'other': st.text(alphabet='abAB _', max_size=6),
    'fn': fns,
    'other_fn': fns,
}


def check(name, other, fn, other_fn):
    reg = register.__globals__['SIGNAL_REGISTRY']
    saved = dict(reg)
    try:
        register(other)(other_fn)
        before = dict(reg)
        register(name)(fn)
        assert set(reg) == set(before) | {name}, (name, other, sorted(map(repr, reg)), sorted(map(repr, before)))
        for k, v in before.items():
            if k != name:
                assert reg[k] is v, (name, other, k, v, reg[k])
        if other != name:
            assert reg[other] is other_fn, (name, other, other_fn, reg[other])
    finally:
        reg.clear()
        reg.update(saved)


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_register_other_entries_untouched(name, other, fn, other_fn):
    check(name, other, fn, other_fn)
