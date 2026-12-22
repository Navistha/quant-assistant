"""Property: strategy.signals.register#deferred-binding-keeps-own-name

Calling register(name) by itself leaves the registry unchanged, and the
decorator it returns later registers under its own name, even when another
decorator was created in between.
"""

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from strategy.signals import register


def _make_fn():
    def fn(prices):
        return prices
    return fn


strategies = {
    'name': st.text(max_size=50),
    'other': st.text(max_size=50),
    'fn': st.one_of(st.builds(_make_fn), st.none()),
}


def check(name, other, fn):
    reg = register.__globals__['SIGNAL_REGISTRY']
    saved = dict(reg)
    try:
        deco = register(name)
        deco_other = register(other)
        assert set(reg) == set(saved) and all(reg[k] is saved[k] for k in saved), (name, other, sorted(map(repr, reg)))
        assert callable(deco) and callable(deco_other), (name, other, deco, deco_other)
        deco(fn)
        assert reg[name] is fn, (name, other, fn, reg.get(name))
        if other != name:
            assert (other in reg) == (other in saved), (name, other, fn)
            if other in saved:
                assert reg[other] is saved[other], (name, other, fn, reg[other])
    finally:
        reg.clear()
        reg.update(saved)


@settings(
    max_examples=2000,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(**strategies)
def test_strategy_signals_register_deferred_binding_keeps_own_name(name, other, fn):
    check(name, other, fn)
