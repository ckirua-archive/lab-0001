from __future__ import annotations

import pytest

from volume_mm.constants import DepthKind, MarketType
from volume_mm.depth_strategy import (
    DepthLiquidityGate,
    DepthLiquidityParameters,
    DepthLiquidityRegime,
    SAMPLED_DEPTH_LIQUIDITY_GRID,
    generate_depth_liquidity_events,
)
from volume_mm.models import DepthSample
from volume_mm.research_bars import ResearchBar
from volume_mm.signal_state import Freshness

_SHA256 = "a" * 64


def _bar(minute: int, close: float) -> ResearchBar:
    return ResearchBar(
        run_id="depth-test",
        market=MarketType.UM,
        symbol="BTCUSDT",
        minute_start_time_ms=minute * 60_000,
        open=close,
        high=close,
        low=close,
        close=close,
        vwap=close,
        buy_volume=1.0,
        sell_volume=1.0,
        total_volume=2.0,
        trade_count=1,
        venue="binance",
        source_file="BTCUSDT-trades.csv",
        source_sha256=_SHA256,
        ingest_version="test",
    )


def _depth(time_ms: int, depth: float, percentage: float = 0.10) -> DepthSample:
    return DepthSample(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file="BTCUSDT-bookDepth.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        depth_percentage=percentage,
        aggregate_base_qty=depth,
        aggregate_quote_qty=depth * 100.0,
        depth_kind=DepthKind.SAMPLED_AGGREGATE,
    )


def _parameters() -> DepthLiquidityParameters:
    return DepthLiquidityParameters(
        depth_percentage=0.10,
        max_age_ms=60_000,
        thin_depth_base_qty=10.0,
        deep_depth_base_qty=100.0,
        forward_horizon_bars=1,
        thin_spread_multiplier=1.5,
        normal_spread_multiplier=1.0,
        deep_spread_multiplier=0.75,
        unavailable_spread_multiplier=2.0,
    )


def test_events_are_past_asof_and_retain_fresh_missing_and_stale_gates() -> None:
    bars = (_bar(0, 100.0), _bar(1, 101.0), _bar(2, 99.0), _bar(3, 102.0))
    events = generate_depth_liquidity_events(
        bars,
        (
            _depth(70_000, 5.0),
            _depth(181_000, 500.0),  # Future to every emitted event; it must not leak backwards.
        ),
        _parameters(),
    )

    assert [event.event_time_ms for event in events] == [60_000, 120_000, 180_000]
    missing, fresh, stale = events
    assert (missing.coverage_state, missing.gate, missing.depth_sample, missing.depth_age_ms) == (
        Freshness.MISSING,
        DepthLiquidityGate.MISSING_DEPTH,
        None,
        None,
    )
    assert missing.actionable is False
    assert missing.regime is DepthLiquidityRegime.UNAVAILABLE
    assert missing.spread_multiplier == 2.0

    assert fresh.depth_sample is not None
    assert fresh.depth_sample.event_time_ms == 70_000
    assert fresh.depth_age_ms == 50_000
    assert (fresh.coverage_state, fresh.gate, fresh.regime) == (
        Freshness.FRESH,
        DepthLiquidityGate.PASS,
        DepthLiquidityRegime.THIN,
    )
    assert fresh.actionable is True
    assert fresh.spread_multiplier == 1.5
    assert fresh.skew_multiplier == 0.0
    assert fresh.forward_return == pytest.approx(99.0 / 101.0 - 1.0)

    assert stale.depth_sample is not None
    assert stale.depth_sample.event_time_ms == 70_000
    assert stale.depth_age_ms == 110_000
    assert (stale.coverage_state, stale.gate, stale.regime) == (
        Freshness.STALE,
        DepthLiquidityGate.STALE_DEPTH,
        DepthLiquidityRegime.UNAVAILABLE,
    )
    assert stale.actionable is False
    assert stale.spread_multiplier == 2.0


def test_fresh_samples_classify_predeclared_depth_regimes_without_directional_book_inference() -> None:
    bars = (_bar(0, 100.0), _bar(1, 102.0), _bar(2, 103.0), _bar(3, 104.0))
    events = generate_depth_liquidity_events(
        bars,
        (_depth(60_000, 10.0), _depth(120_000, 50.0), _depth(180_000, 100.0)),
        _parameters(),
    )

    assert [event.regime for event in events] == [
        DepthLiquidityRegime.NORMAL,
        DepthLiquidityRegime.NORMAL,
        DepthLiquidityRegime.DEEP,
    ]
    assert [event.spread_multiplier for event in events] == [1.0, 1.0, 0.75]
    assert all(event.coverage_state is Freshness.FRESH for event in events)
    assert all(event.skew_multiplier == 0.0 for event in events)
    assert all(event.depth_sample is not None for event in events)
    assert all(event.depth_sample.depth_kind is DepthKind.SAMPLED_AGGREGATE for event in events if event.depth_sample)


def test_rejects_mismatched_and_ambiguous_configured_samples() -> None:
    bars = (_bar(0, 100.0), _bar(1, 101.0))
    with pytest.raises(ValueError, match="strictly ordered"):
        generate_depth_liquidity_events(
            bars,
            (_depth(60_000, 25.0), _depth(60_000, 50.0)),
            _parameters(),
        )

    wrong_symbol = DepthSample(
        venue="binance",
        market_type=MarketType.UM,
        symbol="ETHUSDT",
        event_time_ms=60_000,
        source_file="ETHUSDT-bookDepth.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        depth_percentage=0.10,
        aggregate_base_qty=25.0,
        aggregate_quote_qty=2_500.0,
    )
    with pytest.raises(ValueError, match="share venue, market, and symbol"):
        generate_depth_liquidity_events(bars, (wrong_symbol,), _parameters())


def test_parameters_and_grid_are_predeclared_and_bounded() -> None:
    assert tuple(
        (
            item.depth_percentage,
            item.max_age_ms,
            item.thin_depth_base_qty,
            item.deep_depth_base_qty,
            item.forward_horizon_bars,
        )
        for item in SAMPLED_DEPTH_LIQUIDITY_GRID
    ) == (
        (0.20, 60_000, 10.0, 100.0, 5),
        (0.20, 300_000, 10.0, 100.0, 5),
        (5.00, 60_000, 50.0, 500.0, 5),
        (5.00, 300_000, 50.0, 500.0, 5),
    )
    with pytest.raises(ValueError, match="deep_depth_base_qty"):
        DepthLiquidityParameters(0.10, 60_000, 10.0, 10.0, 1)
    with pytest.raises(ValueError, match="max_age_ms"):
        DepthLiquidityParameters(0.10, -1, 10.0, 20.0, 1)
