"""Unit tests for session / macro market-profile proxies."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.strategy.market_profile import (
    compute_market_profile,
    compute_mp_placement_limits,
    mp_arm_ok,
    session_id_from_ts,
    value_area_from_profile,
)
from stink_quoter.strategy.sim import DenseBars


def _synth_bars(n: int = 2000, *, seed: int = 0) -> DenseBars:
    rng = np.random.default_rng(seed)
    t0 = 1_767_225_600  # 2026-01-01-ish
    ts = t0 + np.arange(n, dtype=np.int64) * 60
    # Random walk with session-ish clusters.
    close = 100_000 + np.cumsum(rng.normal(0, 20, size=n))
    high = close + rng.uniform(5, 40, size=n)
    low = close - rng.uniform(5, 40, size=n)
    open_ = close + rng.normal(0, 5, size=n)
    vol = rng.uniform(0.5, 5.0, size=n)
    # Extra volume near mid → clear POC
    mid = float(np.median(close))
    vol = vol + 20.0 * np.exp(-0.5 * ((close - mid) / 200.0) ** 2)
    return DenseBars(
        pair="PF_XBTUSD",
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=vol,
        sell_vol=vol * 0.55,
        buy_vol=vol * 0.45,
        bar_minutes=1,
    )


def test_session_id_buckets():
    # 2026-01-01 00:00 UTC
    t0 = 1_767_225_600
    ts = np.asarray(
        [t0 + 1 * 3600, t0 + 10 * 3600, t0 + 18 * 3600], dtype=np.int64
    )
    sid = session_id_from_ts(ts)
    assert list(sid) == [0, 1, 2]


def test_value_area_poc_inside():
    prices = np.concatenate(
        [np.full(50, 100.0), np.full(200, 110.0), np.full(50, 120.0)]
    )
    vols = np.ones(len(prices))
    poc, vah, val = value_area_from_profile(prices, vols, bin_size=1.0)
    assert np.isfinite(poc) and np.isfinite(vah) and np.isfinite(val)
    assert val <= poc <= vah
    assert abs(poc - 110.0) < 2.0


def test_compute_market_profile_shapes():
    bars = _synth_bars(3000)
    mp = compute_market_profile(
        bars, macro_lookback_m=500, macro_refresh_m=50, lvn_lookback_m=200, lvn_refresh_m=40
    )
    n = len(bars)
    assert len(mp.session_vwap) == n
    assert len(mp.val) == n
    assert len(mp.macro_vah) == n
    # After enough history, levels should populate.
    assert np.isfinite(mp.session_vwap[100:]).mean() > 0.9
    assert np.isfinite(mp.val[800:]).mean() > 0.5
    assert np.isfinite(mp.macro_poc[800:]).mean() > 0.5


def test_mp_arm_and_placement():
    bars = _synth_bars(2500)
    mp = compute_market_profile(
        bars, macro_lookback_m=400, macro_refresh_m=40, lvn_lookback_m=180, lvn_refresh_m=30
    )
    # Find a bar where VA is defined.
    js = np.flatnonzero(np.isfinite(mp.val) & np.isfinite(mp.vah))
    assert js.size > 0
    j = int(js[len(js) // 2])
    # Rules should not crash.
    _ = mp_arm_ok(mp, j, side="long", rule="outside_va")
    _ = mp_arm_ok(mp, j, side="short", rule="vwap_directional", z_min=0.5)

    rh = bars.close * 1.02
    rl = bars.close * 0.98
    long_lim, short_lim = compute_mp_placement_limits(
        bars,
        mp,
        mode="val_offset",
        ref_high=rh,
        ref_low=rl,
        min_depth=0.01,
        max_depth=0.03,
    )
    assert long_lim.shape == (len(bars),)
    assert short_lim.shape == (len(bars),)
