from __future__ import annotations

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.vol_regime_width import (
    TrailingVol,
    apply_vol_regime_width,
    vol_regime_width_enabled,
)


def test_env_enable(monkeypatch):
    monkeypatch.delenv("KRAKEN_MM_VOL_REGIME_WIDTH", raising=False)
    monkeypatch.delenv("VOL_REGIME_WIDTH", raising=False)
    assert not vol_regime_width_enabled()
    monkeypatch.setenv("VOL_REGIME_WIDTH", "1")
    assert vol_regime_width_enabled()


def test_high_sigma_worsens_only():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 100.0, 0.001, 0, False)],
        asks=[QuoteLayer("sell", 100.1, 0.001, 0, False)],
        reason="as_join",
    )
    mid = 100.05
    tick = 0.1
    out, meta = apply_vol_regime_width(
        intent, sigma=10.0, mid=mid, tick=tick, ref_bps=4.0, regime_hi=1.35
    )
    assert meta.get("vol_widen", 0) >= 2
    assert out.bids[0].price < 100.0
    assert out.asks[0].price > 100.1
    assert "vol_regime" in out.reason


def test_low_sigma_unchanged():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 100.0, 0.001, 0, False)],
        asks=[QuoteLayer("sell", 100.1, 0.001, 0, False)],
        reason="as_join",
    )
    out, meta = apply_vol_regime_width(
        intent, sigma=2.0, mid=100.05, tick=0.1, ref_bps=4.0, regime_hi=1.35
    )
    assert meta.get("vol_widen", 0) == 0
    assert out.bids[0].price == 100.0
    assert out.asks[0].price == 100.1


def test_none_sigma_no_typeerror():
    intent = QuoteIntent(symbol="PF_XBTUSD", reason="as_join")
    out, meta = apply_vol_regime_width(
        intent, sigma=None, mid=100.0, tick=0.1
    )
    assert meta.get("vol_widen", 0) == 0
    out2, _ = apply_vol_regime_width(intent, sigma=5.0, mid=0.0, tick=0.1)
    assert out2 is intent


def test_trailing_vol_warmup():
    trk = TrailingVol(lookback_s=180.0)
    assert trk.sigma_bps_per_sqrt_min() is None
    t0 = 1_000_000.0
    for i in range(20):
        trk.push(t0 + i * 5.0, 100.0 + 0.01 * (i % 3))
    assert trk.sigma_bps_per_sqrt_min() is not None
