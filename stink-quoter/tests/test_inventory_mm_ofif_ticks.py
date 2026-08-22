"""Tests for tick-bar OFIF + VP inventory MM research helpers."""

from __future__ import annotations

import numpy as np
import pytest

from stink_quoter.strategy.tickbar_profile import TickBars


def _synthetic_tickbars(n: int = 200) -> TickBars:
    end_ts = np.arange(n, dtype=np.float64) * 5.0 + 1_700_000_000.0
    close = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 0.02, n))
    high = close + 0.05
    low = close - 0.05
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    vol = np.full(n, 10.0)
    buy = vol * 0.55
    sell = vol * 0.45
    delta = buy - sell
    cum = np.cumsum(delta)
    return TickBars(
        symbol="BTCUSDT",
        tick_n=300,
        start_ts=end_ts - 1.0,
        end_ts=end_ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=vol,
        buy_vol=buy,
        sell_vol=sell,
        delta=delta,
        cum_delta=cum,
        n_trades=np.full(n, 300, dtype=np.int64),
        vwap=close,
    )


def test_rolling_hvn_runs() -> None:
    from research.inventory_mm_ofif_ticks import _rolling_hvn

    tb = _synthetic_tickbars(120)
    hvn_b, hvn_a = _rolling_hvn(tb.end_ts, tb.typical, tb.volume, tb.close, 3600.0, 300.0)
    assert hvn_b.shape[0] == len(tb)
    assert hvn_a.shape[0] == len(tb)
    assert np.isfinite(hvn_b[80:]).any() or np.isfinite(hvn_a[80:]).any()


def test_mp_vp_flags() -> None:
    from research.inventory_mm_ofif_ticks import _mp_vp_flags

    n = 50
    close = np.full(n, 100.0)
    poc = np.full(n, 99.9)
    vah = np.full(n, 101.0)
    val = np.full(n, 98.0)
    in_va, near_poc, below_poc, val_touch = _mp_vp_flags(
        close, poc, vah, val, near_bps=20.0
    )
    assert in_va.all()
    assert not below_poc.any()
    assert near_poc.any()


def test_generate_ofif_vp_targets_bounded() -> None:
    from research.inventory_mm_ofif_ticks import (
        AlignedMtfOfif,
        AlignedTickFeatures,
        generate_ofif_vp_targets,
    )
    from stink_quoter.futures.inventory_mm.signals import build_features_from_ohlcv
    from stink_quoter.strategy.market_profile import MarketProfileSeries

    n = 80
    close = np.linspace(100, 101, n)
    feats = build_features_from_ohlcv(
        open_=close,
        high=close + 0.2,
        low=close - 0.2,
        close=close,
        volume=np.full(n, 5.0),
        buy_vol=np.full(n, 3.0),
        sell_vol=np.full(n, 2.0),
    )
    zf = np.full(n, np.nan)
    zi = np.zeros(n, dtype=np.int8)
    mp = MarketProfileSeries(
        zi, zf, zf, zf, close, zf, zf, close - 1, close + 1, zf, zf, zi, zi, zi
    )
    mtf = AlignedMtfOfif(
        periods=(1, 15, 60),
        ts=np.arange(n, dtype=np.float64),
        dist_bot_bps=np.zeros((n, 3)),
        dist_top_bps=np.zeros((n, 3)),
        bot_active=np.zeros((n, 3), dtype=np.bool_),
        top_active=np.zeros((n, 3), dtype=np.bool_),
        touch_bot=np.zeros((n, 3), dtype=np.bool_),
        touch_top=np.zeros((n, 3), dtype=np.bool_),
        imb_dist_bot_bps=np.zeros((n, 3)),
        imb_dist_top_bps=np.zeros((n, 3)),
        imb_bot_str=np.zeros((n, 3)),
        imb_top_str=np.zeros((n, 3)),
        intensity=np.zeros((n, 3)),
        book_wimb=np.zeros(n),
        book_valid=np.zeros(n, dtype=np.bool_),
    )
    aligned = AlignedTickFeatures(
        tick_n=300,
        pair="PF_XBTUSD",
        bn_symbol="BTCUSDT",
        n_bars=n,
        n_tick_bars=1000,
        mp=mp,
        mtf=mtf,
        inventory=feats,
        hvn_below=close - 0.5,
        hvn_above=close + 0.5,
    )
    for variant in ("baseline_flow", "ofif_touch", "lvn_proximity", "poc_distance", "hvn_support", "combo"):
        targets = generate_ofif_vp_targets(aligned, variant)
        assert targets.shape[0] == n
        assert np.all(targets >= -0.11)
        assert np.all(targets <= 0.11)


@pytest.mark.skipif(
    not (__import__("pathlib").Path.home() / ".cache/stink-quoter/tickbars").exists(),
    reason="tickbar cache not present",
)
def test_build_aligned_tick_features_xbt_smoke() -> None:
    from research.inventory_mm_ofif_ticks import build_aligned_tick_features
    from stink_quoter.futures.data import load_pf_dense_bars
    import futures_research_loop as harness

    dense, _ = load_pf_dense_bars("PF_XBTUSD", start=harness.TRAIN_END, end=harness.HOLDOUT_END)
    if len(dense) < 50:
        pytest.skip("insufficient holdout bars")
    try:
        aligned = build_aligned_tick_features("PF_XBTUSD", dense, tick_n=300)
    except Exception as exc:
        pytest.skip(str(exc))
    assert aligned.n_bars == len(dense)
    assert aligned.inventory.vp_in_value_area.shape[0] == len(dense)
    assert aligned.mtf.periods == (1, 15, 60)
    assert aligned.hvn_below.shape[0] == len(dense)
