"""Unit tests for short-horizon toxicity gate (synthetic prints)."""

from __future__ import annotations

import math

import pytest

from deribit_mm.strategy.toxicity import (
    BP,
    MidSample,
    ToxicityConfig,
    ToxicityTracker,
    TradePrint,
    apply_toxicity_widen,
    count_imbalance,
    evaluate_toxicity,
    extract_features,
    flow_imbalance,
    gate_threshold,
    mid_jump_bps,
    prints_from_dicts,
    ridge_style_pred,
    toxicity_enabled,
    toxicity_score,
)


def _cfg(**kwargs) -> ToxicityConfig:
    base = dict(
        enabled=True,
        window_s=3.0,
        jump_bps=2.0,
        imbalance=0.55,
        widen_bps=2.0,
        widen_score=0.40,
        no_trade_score=0.75,
        min_prints=3,
        ret_weight=0.40,
        count_weight=0.30,
        flow_weight=0.30,
        jump_weight=0.40,
        gate_mode="ar",
        gate_quantile=0.50,
        gate_abs=0.35,
    )
    base.update(kwargs)
    return ToxicityConfig(**base)


def _buy_burst(now: float = 10.0, n: int = 5, px0: float = 50_000.0) -> tuple[list[TradePrint], list[MidSample]]:
    """Aggressive buys + rising mid (adverse for resting asks)."""
    prints = [
        TradePrint(ts=now - 2.0 + 0.3 * i, price=px0 + 2.0 * i, size=0.01, side="buy")
        for i in range(n)
    ]
    mids = [
        MidSample(ts=now - 2.5, mid=px0),
        MidSample(ts=now - 1.0, mid=px0 * (1.0 + 3.0 * BP)),
        MidSample(ts=now, mid=px0 * (1.0 + 5.0 * BP)),
    ]
    return prints, mids


def _sell_burst(now: float = 10.0, n: int = 5, px0: float = 50_000.0) -> tuple[list[TradePrint], list[MidSample]]:
    """Aggressive sells + falling mid (adverse for resting bids)."""
    prints = [
        TradePrint(ts=now - 2.0 + 0.3 * i, price=px0 - 2.0 * i, size=0.01, side="sell")
        for i in range(n)
    ]
    mids = [
        MidSample(ts=now - 2.5, mid=px0),
        MidSample(ts=now - 1.0, mid=px0 * (1.0 - 3.0 * BP)),
        MidSample(ts=now, mid=px0 * (1.0 - 5.0 * BP)),
    ]
    return prints, mids


def test_toxicity_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_TOXICITY", raising=False)
    assert toxicity_enabled() is False
    cfg = ToxicityConfig.from_env()
    assert cfg.enabled is False
    prints, mids = _buy_burst()
    d = evaluate_toxicity(prints, mids, now=10.0, config=cfg)
    assert d.score == 0.0
    assert d.widen_half_spread_bps == 0.0
    assert not d.no_trade_bid and not d.no_trade_ask
    assert d.reason == "disabled"


def test_toxicity_env_on(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_TOXICITY", "1")
    monkeypatch.setenv("DERIBIT_MM_TOXICITY_WIDEN_BPS", "3.5")
    monkeypatch.setenv("DERIBIT_MM_TOXICITY_WINDOW_S", "4")
    monkeypatch.setenv("DERIBIT_MM_TOXICITY_GATE_QUANTILE", "0.75")
    monkeypatch.setenv("DERIBIT_MM_TOXICITY_RET_WEIGHT", "0.5")
    assert toxicity_enabled() is True
    cfg = ToxicityConfig.from_env()
    assert cfg.enabled is True
    assert abs(cfg.widen_bps - 3.5) < 1e-12
    assert abs(cfg.window_s - 4.0) < 1e-12
    assert abs(cfg.gate_quantile - 0.75) < 1e-12
    assert abs(cfg.ret_weight - 0.5) < 1e-12
    assert cfg.gate_mode == "ar"


def test_mid_jump_bps_signed():
    mids = [
        MidSample(ts=0.0, mid=100.0),
        MidSample(ts=1.0, mid=100.0 * (1.0 + 4.0 * BP)),
    ]
    assert abs(mid_jump_bps(mids, now=1.0, window_s=3.0) - 4.0) < 1e-9


def test_flow_imbalance_buy_heavy():
    prints = [
        TradePrint(ts=1.0, price=100.0, size=1.0, side="buy"),
        TradePrint(ts=1.1, price=100.0, size=1.0, side="buy"),
        TradePrint(ts=1.2, price=100.0, size=0.5, side="sell"),
    ]
    imb, total, n = flow_imbalance(prints, now=2.0, window_s=3.0)
    assert n == 3
    assert abs(total - 2.5) < 1e-12
    assert imb > 0.0


def test_count_imbalance_buy_heavy():
    prints = [
        TradePrint(ts=1.0, price=100.0, size=1.0, side="buy"),
        TradePrint(ts=1.1, price=100.0, size=1.0, side="buy"),
        TradePrint(ts=1.2, price=100.0, size=5.0, side="sell"),
    ]
    # Count imbalance ignores size: 2 buy vs 1 sell → +1/3.
    imb, buy_n, sell_n, n = count_imbalance(prints, now=2.0, window_s=3.0)
    assert (buy_n, sell_n, n) == (2, 1, 3)
    assert abs(imb - (1.0 / 3.0)) < 1e-12
    flow, _, _ = flow_imbalance(prints, now=2.0, window_s=3.0)
    # Size-weighted flow is sell-heavy despite buy-count majority.
    assert flow < 0.0


def test_extract_features_ar_triple():
    prints, mids = _buy_burst()
    feats = extract_features(prints, mids, now=10.0, window_s=3.0)
    assert feats.ret_1_bps > 0.0
    assert feats.count_imbalance == pytest.approx(1.0)
    assert feats.signed_flow == pytest.approx(1.0)
    pred = ridge_style_pred(feats, _cfg())
    assert pred > 0.35


def test_buy_continuation_pauses_asks():
    prints, mids = _buy_burst()
    cfg = _cfg()
    score = toxicity_score(prints, mids, now=10.0, config=cfg)
    assert score > 0.5
    d = evaluate_toxicity(prints, mids, now=10.0, config=cfg)
    assert d.score == pytest.approx(score)
    assert d.signed_imbalance > 0.0
    assert d.mid_jump_bps > 0.0
    assert d.ret_1_bps > 0.0
    assert d.count_imbalance > 0.0
    assert d.pred > d.gate_threshold
    assert d.no_trade_ask is True
    assert d.no_trade_bid is False
    assert d.no_trade_side == "ask"
    assert d.widen_half_spread_bps > 0.0
    assert "ask" in d.reason


def test_sell_continuation_pauses_bids():
    prints, mids = _sell_burst()
    cfg = _cfg()
    d = evaluate_toxicity(prints, mids, now=10.0, config=cfg)
    assert d.signed_imbalance < 0.0
    assert d.mid_jump_bps < 0.0
    assert d.pred < -d.gate_threshold
    assert d.no_trade_bid is True
    assert d.no_trade_ask is False
    assert d.no_trade_side == "bid"
    assert "bid" in d.reason


def test_mild_flow_widens_without_no_trade():
    """Score above widen threshold but below no_trade → widen only."""
    now = 10.0
    px0 = 50_000.0
    prints = [
        TradePrint(ts=now - 1.0, price=px0, size=0.01, side="buy"),
        TradePrint(ts=now - 0.7, price=px0, size=0.01, side="buy"),
        TradePrint(ts=now - 0.4, price=px0, size=0.01, side="sell"),
        TradePrint(ts=now - 0.2, price=px0, size=0.01, side="buy"),
    ]
    mids = [
        MidSample(ts=now - 2.0, mid=px0),
        MidSample(ts=now, mid=px0 * (1.0 + 1.2 * BP)),
    ]
    cfg = _cfg(
        jump_bps=2.0,
        imbalance=0.70,
        widen_score=0.25,
        no_trade_score=0.95,
        min_prints=3,
        gate_abs=0.90,  # raise gate so mild tape does not pause a side
    )
    d = evaluate_toxicity(prints, mids, now=now, config=cfg)
    assert d.score > 0.0
    assert d.widen_half_spread_bps >= 0.0
    assert not d.no_trade_bid and not d.no_trade_ask


def test_thin_tape_neutral_when_enabled():
    cfg = _cfg(min_prints=5)
    prints = [TradePrint(ts=9.5, price=50_000.0, size=0.01, side="buy")]
    mids = [MidSample(ts=9.0, mid=50_000.0), MidSample(ts=10.0, mid=50_000.0)]
    d = evaluate_toxicity(prints, mids, now=10.0, config=cfg)
    assert d.score == 0.0
    assert d.widen_half_spread_bps == 0.0
    assert not d.no_trade_bid and not d.no_trade_ask


def test_apply_toxicity_widen_adds_bps():
    d = evaluate_toxicity(*_buy_burst(), now=10.0, config=_cfg())
    base = 2.0 * BP
    widened = apply_toxicity_widen(base, d)
    assert widened >= base
    assert abs(widened - (base + d.widen_half_spread_bps * BP)) < 1e-15


def test_tracker_matches_batch_evaluate():
    prints, mids = _buy_burst()
    cfg = _cfg()
    batch = evaluate_toxicity(prints, mids, now=10.0, config=cfg)
    tr = ToxicityTracker(cfg)
    for m in mids:
        tr.push_mid(m.ts, m.mid)
    for p in prints:
        tr.push_print(p)
    live = tr.evaluate(10.0)
    assert live.score == pytest.approx(batch.score)
    assert live.no_trade_ask == batch.no_trade_ask
    assert live.no_trade_bid == batch.no_trade_bid
    assert live.widen_half_spread_bps == pytest.approx(batch.widen_half_spread_bps)
    assert live.pred == pytest.approx(batch.pred)


def test_tracker_disabled_stays_neutral():
    prints, mids = _buy_burst()
    tr = ToxicityTracker(_cfg(enabled=False))
    for m in mids:
        tr.push_mid(m.ts, m.mid)
    for p in prints:
        tr.push_print(p)
    d = tr.evaluate(10.0)
    assert d.reason == "disabled"
    assert d.score == 0.0


def test_prints_from_dicts():
    rows = [
        {"ts": 1.0, "price": 100.0, "amount_btc": 0.02, "direction": "buy"},
        {"timestamp": 1.1, "price": 99.5, "size": 0.01, "side": "sell"},
        {"ts": 1.2, "price": 100.0, "size": 0.01},  # missing side
    ]
    out = prints_from_dicts(rows)
    assert len(out) == 2
    assert out[0].side == "buy"
    assert out[1].side == "sell"


def test_stale_prints_outside_window_ignored():
    now = 20.0
    prints = [
        TradePrint(ts=1.0, price=50_000.0, size=1.0, side="buy"),
        TradePrint(ts=1.1, price=50_000.0, size=1.0, side="buy"),
        TradePrint(ts=1.2, price=50_000.0, size=1.0, side="buy"),
    ]
    mids = [
        MidSample(ts=1.0, mid=50_000.0),
        MidSample(ts=1.5, mid=50_000.0 * (1.0 + 10.0 * BP)),
    ]
    cfg = _cfg(window_s=3.0, min_prints=3)
    d = evaluate_toxicity(prints, mids, now=now, config=cfg)
    assert d.score == 0.0
    assert d.signed_imbalance == 0.0


def test_score_finite_at_flat_mid():
    now = 5.0
    prints = [
        TradePrint(ts=now - 0.5, price=50_000.0, size=0.01, side="buy"),
        TradePrint(ts=now - 0.3, price=50_000.0, size=0.01, side="sell"),
        TradePrint(ts=now - 0.1, price=50_000.0, size=0.01, side="buy"),
    ]
    mids = [MidSample(ts=now - 1.0, mid=50_000.0), MidSample(ts=now, mid=50_000.0)]
    s = toxicity_score(prints, mids, now=now, config=_cfg())
    assert math.isfinite(s)
    assert s >= 0.0


def test_quantile_gate_raises_threshold_with_history():
    cfg = _cfg(gate_quantile=0.75, gate_abs=0.10)
    hist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    thr = gate_threshold(hist, config=cfg)
    assert thr > cfg.gate_abs
    # With a high rolling threshold, a mild positive pred should not pause asks.
    now = 10.0
    px0 = 50_000.0
    prints = [
        TradePrint(ts=now - 0.9, price=px0, size=0.01, side="buy"),
        TradePrint(ts=now - 0.6, price=px0, size=0.01, side="sell"),
        TradePrint(ts=now - 0.3, price=px0, size=0.01, side="buy"),
    ]
    mids = [
        MidSample(ts=now - 1.0, mid=px0),
        MidSample(ts=now, mid=px0 * (1.0 + 0.8 * BP)),
    ]
    d = evaluate_toxicity(
        prints,
        mids,
        now=now,
        config=_cfg(gate_abs=0.10, gate_quantile=0.9, widen_score=0.1, no_trade_score=0.99),
        abs_pred_history=[0.85] * 12,
    )
    assert d.gate_threshold >= 0.85
    assert not d.no_trade_ask and not d.no_trade_bid


def test_legacy_gate_mode_still_pauses_asks():
    prints, mids = _buy_burst()
    d = evaluate_toxicity(prints, mids, now=10.0, config=_cfg(gate_mode="legacy"))
    assert d.no_trade_ask is True
    assert d.no_trade_bid is False
