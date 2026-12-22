import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from strategy.risk import volatility_target_weight

_elem = st.one_of(
    st.sampled_from([0.0, 0.01, -0.01]),
    st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
)

strategies = {
    "returns": st.lists(_elem, max_size=40),
    "target_a": st.floats(0, 2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
    "target_b": st.floats(0, 2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
    "lookback": st.integers(1, 10),
    "trading_days": st.integers(1, 400),
}


def check(returns, target_a, target_b, lookback, trading_days):
    lo, hi = sorted((target_a, target_b))
    s = pd.Series(returns, dtype=float)
    w_lo = volatility_target_weight(s, lo, lookback, trading_days).tolist()
    w_hi = volatility_target_weight(s, hi, lookback, trading_days).tolist()
    for i, (x, y) in enumerate(zip(w_lo, w_hi)):
        assert x <= y, (returns, lo, hi, lookback, trading_days, i, w_lo, w_hi)


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_strategy_risk_volatility_target_weight_monotone_in_target_vol(
    returns, target_a, target_b, lookback, trading_days
):
    check(returns, target_a, target_b, lookback, trading_days)
