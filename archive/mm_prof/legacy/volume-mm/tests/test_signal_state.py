from __future__ import annotations

import pytest

from volume_mm.constants import MarketType
from volume_mm.models import DepthSample, OpenInterestFunding, Trade
from volume_mm.signal_state import Freshness, IncrementalSignalState, SignalStateConfig

_SHA256 = "0" * 64


def _trade(time_ms: int, price: float = 100.0, quantity: float = 2.0, *, sell: bool = False) -> Trade:
    return Trade(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file="trades.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=time_ms,
        price=price,
        is_buyer_maker=sell,
        base_qty=quantity,
    )


def _depth(time_ms: int, quantity: float = 100.0) -> DepthSample:
    return DepthSample(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file="depth.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        depth_percentage=1.0,
        aggregate_base_qty=quantity,
    )


def _oi(time_ms: int, quantity: float = 1_000.0, funding_rate: float = 0.001) -> OpenInterestFunding:
    return OpenInterestFunding(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file="oi.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        open_interest_base_qty=quantity,
        funding_rate=funding_rate,
        funding_time_ms=time_ms,
    )


def test_incremental_updates_become_usable_only_with_fresh_inputs() -> None:
    state = IncrementalSignalState(SignalStateConfig(max_ancillary_age_ms=5, max_funding_age_ms=5))

    first = state.ingest_trade(_trade(1, 100.0, 2.0))
    assert not first.quote_inputs_usable
    assert first.depth_freshness is Freshness.MISSING
    assert first.neutral_skew_required
    assert first.wider_spread_required
    assert first.inventory_unwind_required

    state.ingest_depth(_depth(2))
    usable = state.ingest_open_interest_funding(_oi(3))

    assert usable.quote_inputs_usable
    assert usable.flow_imbalance == 1.0
    assert usable.vwap_price == 100.0
    assert usable.features == (
        ("trade_count", 1.0),
        ("retained_trade_count", 1.0),
        ("total_trade_quantity", 2.0),
        ("signed_trade_quantity", 2.0),
        ("flow_imbalance", 1.0),
        ("last_trade_price", 100.0),
        ("vwap_price", 100.0),
        ("depth_quantity", 100.0),
        ("open_interest_quantity", 1000.0),
        ("funding_rate", 0.001),
    )
    assert usable.source_file == "oi.csv"
    assert usable.event_time_ms == 3


def test_stale_ancillary_data_is_visible_and_fails_closed() -> None:
    state = IncrementalSignalState(SignalStateConfig(max_ancillary_age_ms=5, max_funding_age_ms=5))
    state.ingest_trade(_trade(1))
    state.ingest_depth(_depth(2))
    state.ingest_open_interest_funding(_oi(3))

    stale = state.ingest_trade(_trade(9, 101.0))

    assert not stale.quote_inputs_usable
    assert stale.depth_freshness is Freshness.STALE
    assert stale.open_interest_freshness is Freshness.STALE
    assert stale.funding_freshness is Freshness.STALE
    assert stale.neutral_skew_required
    assert stale.wider_spread_required
    assert stale.inventory_unwind_required


def test_trade_ring_is_bounded_while_session_aggregates_are_incremental() -> None:
    state = IncrementalSignalState(SignalStateConfig(trade_capacity=2, max_ancillary_age_ms=100, max_funding_age_ms=100))

    state.ingest_trade(_trade(1, 100.0, 1.0))
    state.ingest_trade(_trade(2, 110.0, 2.0, sell=True))
    update = state.ingest_trade(_trade(3, 120.0, 3.0))

    assert state.retained_trade_count == 2
    assert update.retained_trade_count == 2
    assert update.trade_count == 3
    assert update.total_trade_quantity == 6.0
    assert update.signed_trade_quantity == 2.0
    assert update.flow_imbalance == pytest.approx(1.0 / 3.0)
    assert update.vwap_price == pytest.approx(113.33333333333333)


def test_non_monotonic_and_cross_market_observations_are_rejected() -> None:
    state = IncrementalSignalState()
    state.ingest_trade(_trade(10))

    with pytest.raises(ValueError, match="monotonic"):
        state.ingest_depth(_depth(9))

    other_market = DepthSample(
        venue="binance",
        market_type=MarketType.CM,
        symbol="BTCUSD_PERP",
        event_time_ms=11,
        source_file="depth.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        depth_percentage=1.0,
        aggregate_contracts_qty=1.0,
    )
    with pytest.raises(ValueError, match="same venue, market_type, and symbol"):
        state.ingest_depth(other_market)


def test_new_session_discards_prior_inputs_and_reports_reset() -> None:
    state = IncrementalSignalState(
        SignalStateConfig(session_duration_ms=100, max_ancillary_age_ms=100, max_funding_age_ms=100)
    )
    state.ingest_trade(_trade(99, 100.0))
    state.ingest_depth(_depth(99))
    state.ingest_open_interest_funding(_oi(99))

    reset = state.ingest_trade(_trade(100, 101.0))

    assert reset.session_reset
    assert reset.session_start_time_ms == 100
    assert reset.session_end_time_ms == 200
    assert reset.trade_count == 1
    assert reset.retained_trade_count == 1
    assert reset.depth_freshness is Freshness.MISSING
    assert reset.open_interest_freshness is Freshness.MISSING
    assert not reset.quote_inputs_usable


def test_extreme_or_future_ancillary_input_cannot_be_used_silently() -> None:
    state = IncrementalSignalState(
        SignalStateConfig(max_depth_quantity=10.0, max_ancillary_age_ms=100, max_funding_age_ms=100)
    )
    state.ingest_trade(_trade(1))

    extreme = state.ingest_depth(_depth(2, quantity=11.0))
    assert extreme.error_flags == ("extreme_depth_quantity",)
    assert not extreme.quote_inputs_usable
    assert extreme.depth_freshness is Freshness.MISSING
    assert state.last_event_time_ms == 2

    future_funding = OpenInterestFunding(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=3,
        source_file="oi.csv",
        source_sha256=_SHA256,
        ingest_version="test",
        funding_rate=0.001,
        funding_time_ms=4,
    )
    invalid = state.ingest_open_interest_funding(future_funding)
    assert invalid.error_flags == ("future_funding_time",)
    assert invalid.funding_freshness is Freshness.MISSING
    assert not invalid.quote_inputs_usable
