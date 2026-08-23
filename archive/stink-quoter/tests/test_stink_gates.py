"""Unit tests for strategy gates + optimistic fill logic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.strategy.sim import (
    DenseBars,
    _Features,
    dd_ok,
    flow_alive_ok,
    run_backtest,
    sell_flow_ok,
    vol_ok,
)
from stink_quoter.strategy.stink import StinkParams, tuned_params


def _synth_bars(n: int = 300, *, dump_at: int | None = 200, dump_pct: float = 0.03) -> DenseBars:
    rng = np.random.default_rng(0)
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = 100_000 + np.cumsum(rng.normal(0, 20, size=n))
    if dump_at is not None and 0 < dump_at < n:
        close[dump_at:] = close[dump_at] * (1.0 - dump_pct)
        close[dump_at:] += np.cumsum(rng.normal(0, 10, size=n - dump_at))
    high = close + 30
    low = close - 30
    if dump_at is not None:
        low[dump_at] = close[dump_at - 1] * (1.0 - dump_pct - 0.005)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = np.ones(n)
    sell = np.zeros(n)
    buy = np.ones(n)
    if dump_at is not None:
        sell[dump_at - 4 : dump_at + 1] = 10.0
        buy[dump_at - 4 : dump_at + 1] = 1.0
    return DenseBars(
        pair="XBTUSD",
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=vol,
        sell_vol=sell,
        buy_vol=buy,
        bar_minutes=1,
    )


def test_vol_gate_threshold():
    feat = _Features(
        ref_high=np.array([1.0, 1.0]),
        rv=np.array([0.001, 0.01]),
        rv_thr=0.005,
        sell_share5=np.zeros(2),
        sell_ratio=np.zeros(2),
        hours=np.array([15, 15]),
        flow_vol5=np.ones(2) * 10.0,
    )
    p = StinkParams(vol_gate=True)
    assert not vol_ok(0, feat, p)
    assert vol_ok(1, feat, p)
    assert vol_ok(0, feat, StinkParams(vol_gate=False))


def test_sell_flow_and_dd_gates():
    feat = _Features(
        ref_high=np.array([100.0, 100.0]),
        rv=np.array([0.01, 0.01]),
        rv_thr=0.0,
        sell_share5=np.array([0.4, 0.7]),
        sell_ratio=np.array([1.0, 3.0]),
        hours=np.array([15, 15]),
        flow_vol5=np.ones(2) * 10.0,
    )
    p = tuned_params()
    assert not sell_flow_ok(0, feat, p)
    assert sell_flow_ok(1, feat, p)
    assert not dd_ok(0, 99.5, feat, p)  # 0.5% < 0.8%
    assert dd_ok(0, 99.0, feat, p)


def test_backtest_fill_on_dump():
    bars = _synth_bars()
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
        warmup_m=30,
        exit_horizon_m=15,
        lookback_w=15,
        max_positions=1,
    )
    res = run_backtest(bars, p)
    assert res.fills >= 1
    assert res.n_bars == len(bars)


def test_tuned_params_validate():
    p = tuned_params()
    assert p.depths == (0.02,)
    assert p.exit_horizon_m == 15


def test_min_flow_vol_gate():
    feat = _Features(
        ref_high=np.array([100.0, 100.0]),
        rv=np.array([0.01, 0.01]),
        rv_thr=0.0,
        sell_share5=np.array([0.7, 0.7]),
        sell_ratio=np.array([3.0, 3.0]),
        hours=np.array([15, 15]),
        flow_vol5=np.array([0.1, 5.0]),
    )
    p = StinkParams(sell_flow_arm=False, min_flow_vol_5m=1.0)
    assert not flow_alive_ok(0, feat, p)
    assert flow_alive_ok(1, feat, p)
    assert not sell_flow_ok(0, feat, p)
    assert sell_flow_ok(1, feat, p)
