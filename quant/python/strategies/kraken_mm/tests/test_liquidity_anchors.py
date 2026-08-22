"""Causality and placement tests for default-off outer liquidity anchors."""

from __future__ import annotations

from dataclasses import replace

from kraken_mm.strategy.liquidity_anchors import (
    AnchorConfig,
    TradePoint,
    compute_liquidity_anchors,
)


def _cluster(ts0: float, price: float, n: int, size: float = 1.0) -> list[TradePoint]:
    return [
        TradePoint(ts0 + i, price + ((i % 3) - 1) * 0.2, size, "sell" if i % 2 else "buy")
        for i in range(n)
    ]


def _cfg(**updates) -> AnchorConfig:
    base = AnchorConfig(
        enabled=True,
        lookback_s=1_000,
        max_data_age_s=100,
        min_trades=20,
        bin_bps=5,
        min_depth_bps=15,
        max_depth_bps=300,
        max_levels_per_side=2,
        gap_min_bps=20,
    )
    return replace(base, **updates)


def test_default_off_returns_no_levels() -> None:
    out = compute_liquidity_anchors(
        _cluster(0, 100.0, 30), mid=100.0, asof_ts=40.0, config=AnchorConfig()
    )
    assert not out.trusted
    assert out.reason == "disabled"
    assert not out.bids and not out.asks


def test_no_lookahead_ignores_future_liquidity_cluster() -> None:
    past = _cluster(0, 98.0, 30, 1.0) + _cluster(30, 102.0, 30, 1.0)
    future = _cluster(100, 95.0, 80, 100.0)
    a = compute_liquidity_anchors(
        past, mid=100.0, asof_ts=90.0, config=_cfg(mode="hvn")
    )
    b = compute_liquidity_anchors(
        past + future, mid=100.0, asof_ts=90.0, config=_cfg(mode="hvn")
    )
    assert [(x.price, x.kind) for x in a.bids] == [(x.price, x.kind) for x in b.bids]
    assert [(x.price, x.kind) for x in a.asks] == [(x.price, x.kind) for x in b.asks]
    assert all(x.source_ts < 90.0 for x in b.bids + b.asks)


def test_hvn_selects_side_specific_liquid_node_edges() -> None:
    trades = _cluster(0, 98.0, 45, 3.0) + _cluster(45, 102.0, 45, 4.0)
    out = compute_liquidity_anchors(
        trades, mid=100.0, asof_ts=91.0, tick_size=0.1, config=_cfg(mode="hvn")
    )
    assert out.trusted
    assert out.bids and out.asks
    assert out.bids[0].price < 100.0 < out.asks[0].price
    assert out.bids[0].kind == "hvn_edge_bid"
    assert out.asks[0].kind == "hvn_edge_ask"
    assert out.bids[0].meaningful and out.asks[0].meaningful


def test_gap_anchor_sits_on_liquid_node_beyond_empty_space() -> None:
    # Dense nodes around 97 and 103 with no prints in between.
    trades = _cluster(0, 97.0, 40, 4.0) + _cluster(40, 103.0, 40, 4.0)
    out = compute_liquidity_anchors(
        trades,
        mid=100.0,
        asof_ts=81.0,
        tick_size=0.1,
        config=_cfg(mode="gap", bin_bps=10, gap_min_bps=500),
    )
    assert out.trusted
    assert out.bids and out.asks
    assert out.bids[0].kind == "beyond_profile_gap_bid"
    assert out.asks[0].kind == "beyond_profile_gap_ask"
    # Levels are at the occupied boundary bins, not near the empty 100 midpoint.
    assert out.bids[0].price < 98.0
    assert out.asks[0].price > 102.0


def test_stale_data_suppresses_rung_without_explicit_fallback() -> None:
    trades = _cluster(0, 98.0, 30) + _cluster(30, 102.0, 30)
    out = compute_liquidity_anchors(
        trades,
        mid=100.0,
        asof_ts=500.0,
        config=_cfg(max_data_age_s=10, lookback_s=1_000),
    )
    assert not out.trusted
    assert out.reason == "stale_data"
    assert not out.bids and not out.asks


def test_stale_data_fallback_only_when_configured() -> None:
    trades = _cluster(0, 98.0, 30) + _cluster(30, 102.0, 30)
    out = compute_liquidity_anchors(
        trades,
        mid=100.0,
        asof_ts=500.0,
        tick_size=0.1,
        config=_cfg(max_data_age_s=10, fallback_bps=(50.0, 150.0)),
    )
    assert not out.trusted
    assert out.reason == "stale_data_fallback"
    assert [x.kind for x in out.bids] == ["configured_fallback", "configured_fallback"]
    assert all(not x.meaningful for x in out.bids + out.asks)
