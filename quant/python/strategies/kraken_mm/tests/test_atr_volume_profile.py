"""Causal ATR / volume-profile / Bayesian toxic overlay unit tests."""

from __future__ import annotations

import math

from kraken_mm.config import MmConfig
from kraken_mm.strategy.atr_volume_profile import (
    BayesToxicConfig,
    BayesToxicGate,
    BookLevel,
    BookSnap,
    OHLCBar,
    RollingNormalizer,
    TradePrint,
    atr_scale_distance,
    atr_width_enabled,
    build_atr_series,
    clears_signal_bar,
    compute_imbalance_snapshot,
    compute_volume_node_snapshot,
    decide_overlay,
    imbalance_outers_enabled,
    imbalance_toxic_enabled,
    log1p_volume,
    norm_atr_width_enabled,
    ridge_logit_fit,
    ridge_logit_predict,
    roc_auc,
    scale_offsets,
    value_area_bounds,
    volume_profile_bins,
    wilder_atr_bps,
)


def _bars(n: int = 60, *, start: float = 100.0) -> list[OHLCBar]:
    out: list[OHLCBar] = []
    px = start
    for i in range(n):
        o = px
        h = px * (1.0 + 0.002 + (i % 5) * 0.0003)
        l = px * (1.0 - 0.002 - (i % 3) * 0.0002)
        c = px * (1.0 + (0.0005 if i % 2 == 0 else -0.0004))
        out.append(
            OHLCBar(ts=1_000_000.0 + i * 60.0, open=o, high=h, low=l, close=c, volume=1.0 + i % 4)
        )
        px = c
    return out


def _cluster(ts0: float, price: float, n: int, size: float = 1.0) -> list[TradePrint]:
    return [
        TradePrint(ts0 + i, price + ((i % 3) - 1) * 0.5, size, "buy" if i % 2 == 0 else "sell")
        for i in range(n)
    ]


def test_flags_default_off(monkeypatch):
    for k in (
        "KRAKEN_MM_ATR_WIDTH",
        "KRAKEN_MM_VOLUME_NODE_OUTERS",
        "KRAKEN_MM_PROFILE_TAIL_OUTERS",
        "KRAKEN_MM_BAYES_TOXIC_GATE",
        "KRAKEN_MM_IMBALANCE_OUTERS",
        "KRAKEN_MM_IMBALANCE_TOXIC",
        "KRAKEN_MM_NORM_ATR_WIDTH",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg = MmConfig.from_env()
    assert cfg.atr_width is False
    assert cfg.volume_node_outers is False
    assert cfg.profile_tail_outers is False
    assert cfg.bayes_toxic_gate is False
    assert cfg.imbalance_outers is False
    assert cfg.imbalance_toxic is False
    assert cfg.norm_atr_width is False
    assert atr_width_enabled() is False
    assert imbalance_outers_enabled() is False
    assert imbalance_toxic_enabled() is False
    assert norm_atr_width_enabled() is False


def test_wilder_atr_causal_no_lookahead():
    bars = _bars(40)
    atr = wilder_atr_bps(bars, period=14)
    assert atr[12] is None
    assert atr[13] is not None
    atr2 = wilder_atr_bps(bars[:30], period=14)
    assert atr2[20] == atr[20]


def test_build_atr_series_regimes():
    snaps = build_atr_series(_bars(80))
    ready = [s for s in snaps if s is not None]
    assert len(ready) > 20
    assert all(s.width_mult >= 0.75 for s in ready)
    assert all(s.mid_follow_bps >= 1.0 for s in ready)


def test_volume_profile_value_area_and_hvn():
    trades = _cluster(0, 98.0, 50, 3.0) + _cluster(50, 102.0, 50, 4.0)
    snap = compute_volume_node_snapshot(
        trades, mid=100.0, asof_ts=120.0, lookback_s=1000, min_trades=20, tick_size=0.5
    )
    assert snap.trusted
    assert snap.poc is not None
    assert snap.val is not None and snap.vah is not None
    assert snap.hvn_bid is not None and snap.hvn_bid < 100.0
    assert snap.hvn_ask is not None and snap.hvn_ask > 100.0


def test_volume_profile_no_lookahead():
    past = _cluster(0, 99.0, 40, 2.0) + _cluster(40, 101.0, 40, 2.0)
    future = _cluster(200, 90.0, 80, 50.0)
    a = compute_volume_node_snapshot(past, mid=100.0, asof_ts=100.0, min_trades=20)
    b = compute_volume_node_snapshot(past + future, mid=100.0, asof_ts=100.0, min_trades=20)
    assert a.poc == b.poc
    assert a.hvn_bid == b.hvn_bid
    assert a.hvn_ask == b.hvn_ask


def test_value_area_covers_fraction():
    trades = _cluster(0, 100.0, 80, 1.0)
    bins, _ = volume_profile_bins(trades, mid=100.0, bin_bps=5.0, tick_size=0.5)
    poc, val, vah = value_area_bounds(bins, value_frac=0.7)
    assert poc is not None and val is not None and vah is not None
    assert min(val, vah) <= poc <= max(val, vah)


def test_bayes_gate_updates_and_arms():
    g = BayesToxicGate(
        BayesToxicConfig(enabled=True, min_obs=5, threshold=0.6, soft_pressure_frac=0.4)
    )
    bucket = g.bucket_key(
        atr_regime="high", in_lvn=True, in_value_area=False, dist_poc_bps=20.0
    )
    for _ in range(20):
        g.on_outcome(bucket, adverse=True)
    g.on_bar(bucket=bucket, inv_prog=0.6)
    assert g.active
    assert g.triggers >= 1
    assert g.last_p > 0.6


def test_decide_overlay_atr_and_tails():
    snaps = build_atr_series(_bars(50))
    atr = next(s for s in reversed(snaps) if s is not None)
    trades = _cluster(0, 98.0, 40, 2.0) + _cluster(40, 102.0, 40, 2.0)
    nodes = compute_volume_node_snapshot(trades, mid=100.0, asof_ts=90.0, min_trades=20)
    d = decide_overlay(
        atr=atr,
        nodes=nodes,
        bayes=None,
        use_atr=True,
        use_profile_tails=True,
        tick_size=0.5,
    )
    assert d.width_mult != 1.0 or d.mid_follow_bps != 3.0 or d.outer_bid_px or d.outer_ask_px
    assert scale_offsets((0.0, 8.0, 20.0), 2.0) == (0.0, 16.0, 40.0)


def test_env_toggle(monkeypatch):
    monkeypatch.setenv("KRAKEN_MM_ATR_WIDTH", "1")
    assert atr_width_enabled() is True
    monkeypatch.setenv("KRAKEN_MM_ATR_WIDTH", "0")
    assert atr_width_enabled() is False


def test_rolling_normalizer_causal():
    n = RollingNormalizer(lookback=20)
    zs = []
    for i in range(30):
        z, rank = n.update(float(i))
        zs.append(z)
        assert rank is not None
        assert 0.0 <= rank <= 1.0
    assert zs[5] is None
    assert zs[10] is not None


def test_atr_scale_and_log1p():
    assert atr_scale_distance(20.0, 10.0) == 2.0
    assert atr_scale_distance(5.0, None) == 0.0
    assert log1p_volume(0.0) == 0.0
    assert abs(log1p_volume(math.e - 1.0) - 1.0) < 1e-12


def test_imbalance_profile_bid_ask_and_book():
    buys = [
        TradePrint(ts=10.0 + i, price=102.0, size=2.0, side="buy") for i in range(25)
    ]
    sells = [
        TradePrint(ts=10.0 + i, price=98.0, size=3.0, side="sell") for i in range(25)
    ]
    book = BookSnap(
        ts=40.0,
        bids=(BookLevel(97.0, 5.0), BookLevel(98.0, 4.0)),
        asks=(BookLevel(102.0, 1.0), BookLevel(103.0, 1.0)),
    )
    nodes = compute_volume_node_snapshot(
        buys + sells, mid=100.0, asof_ts=50.0, lookback_s=1000, min_trades=20, tick_size=0.5
    )
    imb = compute_imbalance_snapshot(
        buys + sells,
        mid=100.0,
        asof_ts=50.0,
        lookback_s=1000,
        min_trades=20,
        tick_size=0.5,
        book=book,
        nodes=nodes,
    )
    assert imb.trusted
    assert imb.imb_bid_anchor is not None and imb.imb_bid_anchor < 100.0
    assert imb.imb_ask_anchor is not None and imb.imb_ask_anchor > 100.0
    assert -1.0 <= imb.imb_mid <= 1.0
    assert imb.n_book_levels > 0
    future = [TradePrint(ts=90.0, price=80.0, size=100.0, side="sell")]
    imb2 = compute_imbalance_snapshot(
        buys + sells + future,
        mid=100.0,
        asof_ts=50.0,
        lookback_s=1000,
        min_trades=20,
        tick_size=0.5,
        book=book,
        nodes=nodes,
    )
    assert imb.imb_cum == imb2.imb_cum
    assert imb.imb_mid == imb2.imb_mid


def test_signal_bar_and_ridge_logit():
    assert clears_signal_bar(holdout_corr=0.08, train_corr=0.06, auc=0.52) is True
    assert clears_signal_bar(holdout_corr=0.08, train_corr=-0.06, auc=0.52) is False
    assert clears_signal_bar(holdout_corr=0.02, train_corr=0.02, auc=0.60) is True
    X = [[float(i)] for i in range(40)]
    y = [1 if i >= 20 else 0 for i in range(40)]
    w, b = ridge_logit_fit(X, y, l2=0.1)
    pred = ridge_logit_predict(X, w, b)
    auc = roc_auc(pred, y)
    assert auc is not None and auc > 0.7


def test_decide_overlay_imbalance_and_norm_atr():
    snaps = build_atr_series(_bars(50))
    atr = next(s for s in reversed(snaps) if s is not None)
    trades = _cluster(0, 98.0, 40, 2.0) + _cluster(40, 102.0, 40, 2.0)
    trades = [
        TradePrint(t.ts, t.price, t.size, "sell" if t.price < 100 else "buy")
        for t in trades
    ]
    nodes = compute_volume_node_snapshot(trades, mid=100.0, asof_ts=90.0, min_trades=20)
    imb = compute_imbalance_snapshot(
        trades, mid=100.0, asof_ts=90.0, min_trades=20, nodes=nodes, tick_size=0.5
    )
    d = decide_overlay(
        atr=atr,
        nodes=nodes,
        bayes=None,
        imb=imb,
        atr_z_roll=2.5,
        use_imbalance_outers=True,
        use_norm_atr=True,
        tick_size=0.5,
    )
    assert "imb_outer" in d.note or d.outer_bid_px or d.outer_ask_px
    assert d.width_mult != 1.0 or d.caution or d.mid_follow_bps != 3.0
