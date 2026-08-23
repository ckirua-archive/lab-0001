"""Smoke tests for tick/volume bars and HVN/LVN profile placement."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.data import Trades
from stink_quoter.strategy.bars import build_tick_bars, build_volume_bars
from stink_quoter.strategy.profile import (
    build_volume_profile,
    compute_profile_limits,
    pick_stink_limit,
)
from stink_quoter.strategy.sim import DenseBars, run_backtest
from stink_quoter.strategy.stink import StinkParams


def _synth_trades(n: int = 500, *, seed: int = 1) -> Trades:
    rng = np.random.default_rng(seed)
    ts = np.cumsum(rng.uniform(0.05, 2.0, size=n)) + 1_767_225_600.0
    # Random walk price with a dump mid-way.
    px = 100_000 + np.cumsum(rng.normal(0, 15, size=n))
    px[n // 2 :] -= np.linspace(0, 2500, n - n // 2)
    vol = rng.uniform(0.01, 0.5, size=n)
    side = np.where(rng.random(n) < 0.55, "b", "s")
    return Trades(pair="XBTUSD", ts=ts, price=px, volume=vol, side=side)


def test_tick_bars_every_n():
    tr = _synth_trades(250)
    bars = build_tick_bars(tr, 50)
    assert bars.kind == "tick"
    assert len(bars) == 5
    assert np.all(bars.n_trades == 50)
    assert np.all(bars.high >= bars.low)
    assert np.all(bars.volume > 0)
    assert bars.end_ts[-1] >= bars.start_ts[0]


def test_volume_bars_threshold():
    tr = _synth_trades(400)
    v = 5.0
    bars = build_volume_bars(tr, v)
    assert bars.kind == "volume"
    assert len(bars) >= 1
    # Each completed bar should carry roughly >= V (large prints can overshoot).
    assert float(bars.volume.min()) > 0
    assert np.all(bars.high >= bars.close)
    assert np.all(bars.low <= bars.open)


def test_hvn_lvn_detection():
    # Two peaks with a valley.
    centers_px = np.array([100.0, 101, 102, 103, 104, 105, 106], dtype=np.float64)
    # Repeat prices with weights → hist peaks at 101 and 105.
    prices = np.repeat(centers_px, [1, 10, 2, 1, 2, 10, 1])
    volumes = np.ones(len(prices))
    prof = build_volume_profile(prices, volumes, bin_size=1.0, top_hvn=2)
    assert prof.hvn_idx.size >= 1
    assert prof.volume[prof.hvn_idx].max() >= prof.volume.max() * 0.5
    # LVN should exist somewhere in the middle thin region.
    assert prof.lvn_idx.size >= 1

    lvn_px = pick_stink_limit(
        prof, close=104.5, mode="lvn", min_px=100.0, max_px=104.0
    )
    assert np.isfinite(lvn_px)
    assert lvn_px < 104.5

    hvn_lim = pick_stink_limit(
        prof,
        close=106.0,
        mode="below_hvn",
        min_px=100.0,
        max_px=105.5,
        below_hvn_offset_bps=10.0,
    )
    assert np.isfinite(hvn_lim)
    assert hvn_lim < 106.0


def test_profile_limits_and_backtest_smoke():
    tr = _synth_trades(800)
    tick = build_tick_bars(tr, 40)
    # Dense 1m-like grid from trade span.
    t0 = int(tr.ts[0]) // 60 * 60
    t1 = int(tr.ts[-1]) // 60 * 60
    grid = np.arange(t0, t1 + 60, 60, dtype=np.int64)
    n = len(grid)
    # Map last trade price onto grid.
    close = np.interp(grid.astype(np.float64), tr.ts, tr.price)
    high = close + 20
    low = close - 20
    # Force a dump touch mid-sample.
    mid = n // 2
    low[mid] = close[mid] * 0.97
    bars = DenseBars(
        pair="XBTUSD",
        ts=grid,
        open=close.copy(),
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        sell_vol=np.ones(n),
        buy_vol=np.ones(n) * 0.2,
        bar_minutes=1,
    )
    ref = np.maximum.accumulate(high)
    limits = compute_profile_limits(
        tick,
        bars.ts,
        bars.close,
        ref,
        mode="lvn",
        lookback_bars=20,
        bin_size=25.0,
        min_depth=0.005,
        max_depth=0.04,
    )
    assert limits.shape == (n,)

    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        placement_mode="lvn",
        info_bar_kind="tick",
        tick_n=40,
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
        warmup_m=10,
        exit_horizon_m=15,
        lookback_w=15,
        max_positions=1,
        profile_lookback_bars=20,
        profile_min_depth=0.005,
        profile_max_depth=0.04,
    )
    res = run_backtest(bars, p, profile_limits=limits)
    assert res.n_bars == n
    # May or may not fill depending on alignment; ensure API works.
    assert res.fills >= 0
    assert np.isfinite(res.net_pnl_usd)


def test_fixed_mode_rejects_missing_limits_not_required():
    # fixed_depth should not require profile_limits
    n = 50
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100_000.0)
    bars = DenseBars(
        pair="XBTUSD",
        ts=ts,
        open=close,
        high=close + 10,
        low=close - 10,
        close=close,
        volume=np.ones(n),
        sell_vol=np.zeros(n),
        buy_vol=np.ones(n),
        bar_minutes=1,
    )
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        placement_mode="fixed_depth",
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
        warmup_m=5,
        exit_horizon_m=5,
    )
    res = run_backtest(bars, p)
    assert res.fills == 0  # no dump


def test_profile_mode_requires_limits():
    n = 20
    ts = np.arange(1_767_225_600, 1_767_225_600 + n * 60, 60, dtype=np.int64)
    close = np.full(n, 100_000.0)
    bars = DenseBars(
        pair="XBTUSD",
        ts=ts,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=np.ones(n),
        sell_vol=np.zeros(n),
        buy_vol=np.ones(n),
        bar_minutes=1,
    )
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        placement_mode="lvn",
        vol_gate=False,
        sell_flow_arm=False,
        min_dd_to_arm=0.0,
        warmup_m=1,
        profile_lookback_bars=8,
    )
    with pytest.raises(ValueError, match="profile_limits"):
        run_backtest(bars, p)
