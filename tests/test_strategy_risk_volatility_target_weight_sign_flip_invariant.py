"""Property strategy.risk.volatility_target_weight#sign-flip-invariant:
negating every return leaves every weight unchanged, because realized vol
does not depend on the sign of returns.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

# Lets a bare `pytest` (not only `python -m pytest`) import the repo's packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strategy.risk import volatility_target_weight  # noqa: E402

_elem = st.one_of(
    st.sampled_from([0.0, 0.01, -0.01]),
    st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
)
strategies = {
    "returns": st.lists(_elem, max_size=40),
    "target_annual_vol": st.floats(-2, 2, allow_nan=False, allow_infinity=False, allow_subnormal=False),
    "lookback": st.integers(1, 10),
    "trading_days": st.integers(1, 400),
}


def check(returns, target_annual_vol, lookback, trading_days):
    a = volatility_target_weight(pd.Series(returns, dtype=float), target_annual_vol, lookback, trading_days).to_numpy(dtype=float)
    b = volatility_target_weight(pd.Series([-r for r in returns], dtype=float), target_annual_vol, lookback, trading_days).to_numpy(dtype=float)
    args = (returns, target_annual_vol, lookback, trading_days, a.tolist(), b.tolist())
    assert a.shape == b.shape, args
    assert np.allclose(a, b, rtol=1e-12, atol=1e-15), args


@settings(deadline=None)  # wall-clock time is not part of the property
@given(**strategies)
def test_volatility_target_weight_sign_flip_invariant(returns, target_annual_vol, lookback, trading_days):
    check(returns, target_annual_vol, lookback, trading_days)
