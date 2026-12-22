"""Property: strategy.risk.volatility_target_weight#no-lookahead

Changing returns from position k on, including position k itself, never
changes any weight before position k.
"""
import sys
from pathlib import Path

import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import volatility_target_weight  # noqa: E402

_elem = st.one_of(
    st.sampled_from([0.0, 0.01, -0.01]),
    st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
)
strategies = {
    "returns": st.lists(_elem, max_size=40),
    "target_annual_vol": st.floats(0, 2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
    "lookback": st.integers(1, 10),
    "trading_days": st.integers(1, 400),
    "k": st.integers(0, 40),
    "shock": st.floats(-0.1, 0.1, allow_nan=False, allow_subnormal=False).filter(lambda x: abs(x) > 1e-6),
}


def check(returns, target_annual_vol, lookback, trading_days, k, shock):
    k = min(k, len(returns))
    changed = returns[:k] + [r + shock for r in returns[k:]]
    a = volatility_target_weight(pd.Series(returns, dtype=float), target_annual_vol, lookback, trading_days).tolist()
    b = volatility_target_weight(pd.Series(changed, dtype=float), target_annual_vol, lookback, trading_days).tolist()
    args = (returns, changed, target_annual_vol, lookback, trading_days, k, shock, a, b)
    assert len(a) == len(b) == len(returns), args
    assert a[:k] == b[:k], args


@settings(max_examples=2000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(**strategies)
def test_volatility_target_weight_no_lookahead(returns, target_annual_vol, lookback, trading_days, k, shock):
    check(returns, target_annual_vol, lookback, trading_days, k, shock)
