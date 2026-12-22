import numpy as np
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
    "target_annual_vol": st.floats(-2, 2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
    "lookback": st.integers(1, 10),
    "trading_days": st.integers(0, 400),
}


def check(returns, target_annual_vol, lookback, trading_days):
    s = pd.Series(returns, index=[f'd{i}' for i in range(len(returns))], dtype=float)
    out = volatility_target_weight(s, target_annual_vol, lookback, trading_days)
    args = (returns, target_annual_vol, lookback, trading_days, out.tolist())
    assert list(out.index) == list(s.index), args
    vals = out.to_numpy(dtype=float)
    assert not np.isnan(vals).any(), args
    assert (vals <= 1.0).all(), args
    if target_annual_vol >= 0:
        assert (vals >= 0.0).all(), args


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_strategy_risk_volatility_target_weight_capped_at_one_no_nan_same_index(
    returns, target_annual_vol, lookback, trading_days
):
    check(returns, target_annual_vol, lookback, trading_days)
