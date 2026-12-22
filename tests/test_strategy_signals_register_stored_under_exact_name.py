"""Property: strategy.signals.register#stored-under-exact-name

After decorating, SIGNAL_REGISTRY maps the exact given name, with no
stripping or case change, to the decorated object itself.
"""
import numpy as np
from hypothesis import given, settings, strategies as st

from strategy.signals import register


def _make_fn():
    def fn(prices):
        return prices
    return fn


fns = st.one_of(st.builds(_make_fn), st.none(), st.integers(-5, 5), st.just(np.mean))
strategies = {'name': st.text(max_size=50), 'fn': fns}


def check(name, fn):
    reg = register.__globals__['SIGNAL_REGISTRY']
    saved = dict(reg)
    try:
        register(name)(fn)
        assert name in reg, (name, fn, list(reg))
        assert reg[name] is fn, (name, fn, reg[name])
    finally:
        reg.clear()
        reg.update(saved)


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_register_stores_under_exact_name(name, fn):
    check(name, fn)
