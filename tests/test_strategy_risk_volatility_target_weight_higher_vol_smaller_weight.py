"""Property: strategy.risk.volatility_target_weight#higher-vol-smaller-weight

Multiplying every return by a factor above 1 (raising realized vol) never
increases any weight, keeps zero weights at zero, and divides any uncapped
positive weight by that factor.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
from hypothesis import event, given, settings
from hypothesis import strategies as st

from strategy.risk import volatility_target_weight

# --- Strategy (from the property) -------------------------------------------
_elem = st.one_of(
    st.sampled_from([0.0, 0.01, -0.01]),
    st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False, allow_subnormal=False).filter(
        lambda x: x == 0 or abs(x) > 1e-8
    ),
)
strategies = {
    "returns": st.lists(_elem, max_size=40),
    "target_annual_vol": st.floats(0.001, 2, allow_nan=False, allow_infinity=False),
    "lookback": st.integers(1, 10),
    "trading_days": st.integers(1, 400),
    "factor": st.sampled_from([2.0, 4.0, 8.0]),
}


# --- Check (from the property) ----------------------------------------------
def check(returns, target_annual_vol, lookback, trading_days, factor):
    w = volatility_target_weight(pd.Series(returns, dtype=float), target_annual_vol, lookback, trading_days).tolist()
    w2 = volatility_target_weight(
        pd.Series([r * factor for r in returns], dtype=float), target_annual_vol, lookback, trading_days
    ).tolist()
    assert len(w) == len(w2) == len(returns), (returns, w, w2)
    for i, (a, b) in enumerate(zip(w, w2)):
        msg = (returns, target_annual_vol, lookback, trading_days, factor, i, a, b)
        assert b <= a + 1e-12, msg
        if a == 0.0:
            assert b == 0.0, msg
        elif a < 1.0:
            assert np.isclose(b, a / factor, rtol=1e-9, atol=0.0), msg


# --- Bins (recorded as events for coverage statistics) ----------------------
def _record_bins(returns, target_annual_vol, lookback, trading_days, factor):
    if factor == 8.0 and len(returns) >= lookback > 1:
        event("bin: factor-eight")
    if len(returns) < lookback:
        event("bin: shorter-than-lookback")
    if lookback > 1 and any(
        len(set(returns[i:i + lookback])) == 1 for i in range(len(returns) - lookback + 1)
    ):
        event("bin: flat-window")
    if target_annual_vol < 0.1 and len(returns) >= lookback > 1:
        event("bin: small-target-uncapped")
    if target_annual_vol > 1 and len(returns) >= lookback > 1:
        event("bin: large-target-capped")


@settings(max_examples=2000, deadline=None)
@given(**strategies)
def test_volatility_target_weight_higher_vol_smaller_weight(
    returns, target_annual_vol, lookback, trading_days, factor
):
    _record_bins(returns, target_annual_vol, lookback, trading_days, factor)
    check(returns, target_annual_vol, lookback, trading_days, factor)
