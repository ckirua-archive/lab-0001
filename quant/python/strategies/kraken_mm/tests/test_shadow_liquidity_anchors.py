"""Safety contract for the read-only liquidity-anchor shadow."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kraken_mm.shadow_liquidity_anchors import (
    MUTATING_RPC_METHODS,
    ShadowWorker,
    shadow_anchor_config,
)
from kraken_mm.strategy.liquidity_anchors import TradePoint, compute_liquidity_anchors


def _cluster(ts0: float, price: float, n: int) -> list[TradePoint]:
    return [
        TradePoint(ts0 + i, price + ((i % 3) - 1) * 0.2, 1.0, "sell" if i % 2 else "buy")
        for i in range(n)
    ]


def test_shadow_has_no_fixed_bps_fallback() -> None:
    cfg = shadow_anchor_config()
    assert cfg.mode == "composite"
    assert cfg.fallback_bps == ()
    out = compute_liquidity_anchors(
        [],
        mid=100.0,
        asof_ts=100.0,
        config=replace(cfg, min_trades=1),
    )
    assert not out.trusted
    assert out.reason == "insufficient_trades"
    assert not out.bids and not out.asks


def test_shadow_suppresses_stale_data() -> None:
    cfg = replace(
        shadow_anchor_config(),
        min_trades=20,
        lookback_s=1_000,
        max_data_age_s=5,
        min_depth_bps=15,
    )
    out = compute_liquidity_anchors(
        _cluster(0, 98.0, 30) + _cluster(30, 102.0, 30),
        mid=100.0,
        asof_ts=100.0,
        tick_size=0.1,
        config=cfg,
    )
    assert not out.trusted
    assert out.reason == "stale_data"
    assert not out.bids and not out.asks


def test_shadow_composite_is_side_specific() -> None:
    cfg = replace(
        shadow_anchor_config(),
        min_trades=20,
        lookback_s=1_000,
        max_data_age_s=100,
        min_depth_bps=15,
    )
    out = compute_liquidity_anchors(
        _cluster(0, 98.0, 45) + _cluster(45, 102.0, 45),
        mid=100.0,
        asof_ts=91.0,
        tick_size=0.1,
        config=cfg,
    )
    assert out.trusted
    assert out.bids and out.asks
    assert all(level.side == "buy" and level.price < 100.0 for level in out.bids)
    assert all(level.side == "sell" and level.price > 100.0 for level in out.asks)


def test_shadow_has_no_order_capability(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "0")
    worker = ShadowWorker(
        symbol="PF_XBTUSD",
        output=tmp_path / "shadow.jsonl",
        md=object(),  # construction must not require or create a gateway/order client
    )
    try:
        assert MUTATING_RPC_METHODS == ()
        assert not hasattr(worker, "gateway")
        for method in ("send_order", "edit_order", "cancel_order", "cancel_all_orders"):
            assert not hasattr(worker.md, method)
    finally:
        worker.telemetry.close()


def test_shadow_refuses_live_order_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("KRAKEN_MM_LIVE_ORDERS", "1")
    with pytest.raises(RuntimeError, match="must be 0"):
        ShadowWorker(symbol="PF_XBTUSD", output=tmp_path / "shadow.jsonl", md=object())
