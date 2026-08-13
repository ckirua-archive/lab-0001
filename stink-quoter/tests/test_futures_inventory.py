"""Unit tests for AS-style inventory sizing / skew helpers."""

from __future__ import annotations

import numpy as np
import pytest

from stink_quoter.futures.data import FundingSeries
from stink_quoter.futures.fees import FuturesCostModel
from stink_quoter.futures.inventory import (
    InventoryPolicy,
    inv_allow_side,
    inv_depth_mult,
    inv_q_from_lots,
    inv_room_clips,
    inv_size_mult,
    size_curve,
)
from stink_quoter.futures.sim import (
    FutPairState,
    ScaleInPolicy,
    _compute_short_features,
    run_futures_backtest,
)
from stink_quoter.strategy.sim import DenseBars, _compute_features
from stink_quoter.strategy.stink import tuned_params


def _toy_bars(n: int = 300) -> DenseBars:
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100.0)
    close[80:100] = np.linspace(100, 96, 20)
    close[100:130] = np.linspace(96, 101, 30)
    close[180:210] = np.linspace(100, 104, 30)
    close[210:240] = np.linspace(104, 99, 30)
    high = close + 0.4
    low = close - 0.4
    low[90:95] = 96.5
    high[200:205] = 103.5
    sell = np.zeros(n)
    buy = np.zeros(n)
    sell[85:95] = 10.0
    buy[195:205] = 10.0
    return DenseBars(
        pair="PF_TEST",
        ts=ts,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=sell + buy + 1.0,
        sell_vol=sell,
        buy_vol=buy,
        bar_minutes=1,
    )


def _pair_state(bars: DenseBars, p) -> FutPairState:
    feat_l = _compute_features(bars, p)
    feat_s = _compute_short_features(bars, p)
    fund = FundingSeries(
        symbol=bars.pair,
        ts=np.array([int(bars.ts[0]) + 3600], dtype=np.int64),
        funding_rate=np.array([0.0]),
        relative_rate=np.array([0.0]),
    )
    return FutPairState(
        pair=bars.pair,
        bars=bars,
        feat_long=feat_l,
        feat_short=feat_s,
        long_limits=None,
        short_limits=None,
        ts_index={int(t): i for i, t in enumerate(bars.ts.tolist())},
        funding=fund,
        ref_low=feat_s.ref_low,
    )


def test_size_mult_symmetric_at_flat():
    assert inv_size_mult(True, 0.0, 1.0, 0.05, 1.0) == pytest.approx(1.0)
    assert inv_size_mult(False, 0.0, 1.0, 0.05, 1.0) == pytest.approx(1.0)


def test_size_mult_reduces_same_side_when_long():
    bid = inv_size_mult(True, 1.0, 1.0, 0.05, 1.0)
    ask = inv_size_mult(False, 1.0, 1.0, 0.05, 1.0)
    assert bid < 1.0
    assert ask == pytest.approx(1.0)  # capped
    assert bid == pytest.approx(np.exp(-1.0))


def test_size_mult_floor_to_zero():
    assert inv_size_mult(True, 10.0, 2.0, 0.05, 1.0) == 0.0


def test_depth_mult_flatten_preference():
    assert inv_depth_mult(True, 1.0, 1.0, 0.5) == pytest.approx(1.5)
    assert inv_depth_mult(False, 1.0, 1.0, 0.5) == pytest.approx(0.5)


def test_allow_side_skip_same():
    assert inv_allow_side(True, 0.0, 0.15) is True
    assert inv_allow_side(True, 0.2, 0.15) is False
    assert inv_allow_side(False, 0.2, 0.15) is True
    assert inv_allow_side(False, -0.2, 0.15) is False


def test_room_clips():
    assert inv_room_clips(True, 0.5, 1.0) == pytest.approx(0.5)
    assert inv_room_clips(False, 0.5, 1.0) == pytest.approx(1.5)
    assert inv_room_clips(True, 1.0, 1.0) == pytest.approx(0.0)


def test_q_from_lots():
    sides = np.array([True, False], dtype=np.bool_)
    ntl = np.array([40.0, 20.0], dtype=np.float64)
    assert inv_q_from_lots(sides, ntl, 40.0) == pytest.approx(0.5)


def test_policy_size_curve_monotonic():
    q = np.linspace(-2, 2, 41)
    bid, ask = size_curve(q, kappa=1.0)
    assert bid[0] >= bid[-1]
    assert ask[0] <= ask[-1]


def test_inventory_policy_rejects_bad_knobs():
    with pytest.raises(ValueError):
        InventoryPolicy(kappa=-1.0)
    with pytest.raises(ValueError):
        InventoryPolicy(q_max=0.0)


def _flat_params(**extra):
    kw = dict(
        sizing_mode="flat",
        base_size=0.01,
        depths=(0.02,),
        size_fractions=(1.0,),
        placement_mode="fixed_depth",
        exit_mode="timeout",
        exit_horizon_m=5,
        warmup_m=30,
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
        equity_usd=100.0,
        max_notional=40.0,
    )
    kw.update(extra)
    return tuned_params().with_updates(**kw)


def test_backtest_accepts_inventory_policy():
    bars = _toy_bars()
    p = _flat_params(max_positions=2, inventory_size_scale=False)
    st = _pair_state(bars, p)
    inv = InventoryPolicy(kappa=1.0, gamma=0.5, q_max=2.0, skip_same_side=True)
    res = run_futures_backtest(
        [st],
        p,
        mode="both",
        costs=FuturesCostModel(maker_bps=2.0, taker_bps=5.0),
        leverage=1.0,
        max_positions_global=2,
        inventory=inv,
    )
    assert res.fills >= 0


def test_inventory_with_scale_in_smoke():
    bars = _toy_bars()
    p = _flat_params(max_positions=1)
    st = _pair_state(bars, p)
    inv = InventoryPolicy(kappa=1.5, gamma=0.0, q_max=1.0, apply_skew=False)
    scale = ScaleInPolicy(start_frac=0.4, add_frac=0.6, max_frac=1.0, confirm="always")
    res = run_futures_backtest(
        [st],
        p,
        mode="long_only",
        costs=FuturesCostModel(maker_bps=2.0, taker_bps=5.0),
        leverage=1.0,
        max_positions_global=1,
        inventory=inv,
        scale_in=scale,
    )
    assert res.fills >= 0
