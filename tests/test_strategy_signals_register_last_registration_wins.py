from hypothesis import given, settings, event, HealthCheck
from hypothesis import strategies as st

from strategy.signals import register


def _make_fn():
    def fn(prices):
        return prices
    return fn


fns = st.one_of(st.builds(_make_fn), st.none(), st.integers(-5, 5))
strategies = {'name': st.text(max_size=50), 'fn1': fns, 'fn2': fns}


def check(name, fn1, fn2):
    reg = register.__globals__['SIGNAL_REGISTRY']
    saved = dict(reg)
    try:
        out1 = register(name)(fn1)
        size = len(reg)
        out2 = register(name)(fn2)
        assert out1 is fn1 and out2 is fn2, (name, fn1, fn2, out1, out2)
        assert reg[name] is fn2, (name, fn1, fn2, reg[name])
        assert len(reg) == size, (name, fn1, fn2, size, len(reg))
    finally:
        reg.clear()
        reg.update(saved)


@settings(max_examples=2000, deadline=None,
          suppress_health_check=list(HealthCheck))
@given(**strategies)
def test_strategy_signals_register_last_registration_wins(name, fn1, fn2):
    if callable(fn1) and callable(fn2):
        event("both-callable")
    if fn1 is fn2:
        event("same-object-twice")
    if fn2 is None and fn1 is not None:
        event("replace-with-none")
    if name == '':
        event("empty-name")
    check(name, fn1, fn2)
