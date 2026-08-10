"""Online EWMA adapter unit tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.strategy.online import OnlineState, run_online_backtest
from stink_quoter.strategy.sim import DenseBars
from stink_quoter.strategy.stink import StinkParams


def test_online_state_updates_and_picks_best():
    st = OnlineState(
        depths=(0.015, 0.02, 0.025),
        epsilon=0.0,
        rng=np.random.default_rng(0),
    )
    # Make 2% look best in US bucket
    for _ in range(8):
        st.update(0.02, 15, 20.0)
        st.update(0.015, 15, -10.0)
        st.update(0.025, 15, 0.0)
    assert st.pick_depth(15) == 0.02
    p = st.adapted_params(StinkParams(depths=(0.02,), size_fractions=(1.0,)), 15)
    assert p.depths == (0.02,)


def test_online_backtest_runs_on_synth():
    n = 400
    rng = np.random.default_rng(1)
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = 90_000 + np.cumsum(rng.normal(0, 40, size=n))
    # Occasional dumps
    for i in (120, 200, 280, 350):
        close[i:] *= 0.97
    high = close + 50
    low = close - 50
    for i in (120, 200, 280, 350):
        low[i] = close[i - 1] * 0.96
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    sell = np.zeros(n)
    buy = np.ones(n)
    for i in (120, 200, 280, 350):
        sell[i - 3 : i + 1] = 8.0
    bars = DenseBars(
        pair="XBTUSD",
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=sell,
        buy_vol=buy,
        bar_minutes=1,
    )
    base = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.005,
        warmup_m=60,
        exit_horizon_m=15,
        lookback_w=15,
    )
    out = run_online_backtest(bars, base=base, train_end_ts=int(ts[200]))
    assert out.fixed.n_bars == n
    assert out.online.n_bars == n
    assert len(out.depth_path) == n
