from __future__ import annotations

from volume_mm.constants import MarketType
from volume_mm.models import FootprintBar, FootprintCell, OpenInterestFunding
from volume_mm.oi_strategy import (
    OI_FUNDING_DELTA_GRID,
    OIFundingDeltaParameters,
    UNAVAILABLE_UM_FUNDING_INTERVALS,
    generate_oi_funding_delta_events,
)


_HASH = "a" * 64
_BAR_LINEAGE = {
    "venue": "binance",
    "market_type": MarketType.UM,
    "symbol": "BTCUSDT",
    "source_file": "trades/BTCUSDT.csv",
    "source_sha256": _HASH,
    "ingest_version": "test-v1",
}
_OI_LINEAGE = {
    "venue": "binance",
    "market_type": MarketType.UM,
    "symbol": "BTCUSDT",
    "source_file": "metrics/BTCUSDT.csv",
    "source_sha256": "b" * 64,
    "ingest_version": "test-v1",
}


def _bar(start_ms: int, end_ms: int, *, buy: float = 10.0, sell: float = 1.0) -> FootprintBar:
    cell = FootprintCell(
        **_BAR_LINEAGE,
        event_time_ms=end_ms,
        bar_start_time_ms=start_ms,
        bar_end_time_ms=end_ms,
        price=100.0,
        buy_base_qty=buy,
        sell_base_qty=sell,
    )
    return FootprintBar(
        **_BAR_LINEAGE,
        event_time_ms=end_ms,
        bar_start_time_ms=start_ms,
        bar_end_time_ms=end_ms,
        bar_kind="volume",
        bar_size=1.0,
        open_price=100.0,
        high_price=100.0,
        low_price=100.0,
        close_price=100.0,
        buy_base_qty=buy,
        sell_base_qty=sell,
        cells=(cell,),
    )


def _oi(event_time_ms: int, value: float) -> OpenInterestFunding:
    return OpenInterestFunding(
        **_OI_LINEAGE,
        event_time_ms=event_time_ms,
        open_interest_base_qty=value,
    )


def _funding(event_time_ms: int, rate: float) -> OpenInterestFunding:
    return OpenInterestFunding(
        **_OI_LINEAGE,
        event_time_ms=event_time_ms,
        funding_rate=rate,
        funding_time_ms=event_time_ms,
    )


def _parameters(**overrides: object) -> OIFundingDeltaParameters:
    values: dict[str, object] = {
        "imbalance_ratio": 2.0,
        "minimum_stack_length": 1,
        "minimum_delta_fraction": 0.5,
        "minimum_oi_change_fraction": 0.01,
        "minimum_funding_rate": 0.0001,
        "max_funding_age_ms": 1_000,
        "max_bar_age_ms": 1_000,
        "unavailable_funding_intervals": (),
    }
    values.update(overrides)
    return OIFundingDeltaParameters(**values)  # type: ignore[arg-type]


def test_emits_only_at_native_oi_timestamp_from_completed_bar_and_prior_funding() -> None:
    events = generate_oi_funding_delta_events(
        [_bar(1_000, 1_900), _bar(2_001, 2_100, buy=1.0, sell=10.0)],
        [_oi(1_000, 100.0), _funding(1_500, 0.0002), _oi(2_000, 102.0)],
        _parameters(),
    )

    assert len(events) == 1
    event = events[0]
    assert event.event_time_ms == 2_000
    assert event.position == -1
    assert event.triggering_delta_bar.source.bar_end_time_ms == 1_900
    assert event.funding_observation.event_time_ms == 1_500
    assert event.oi_change_fraction == 0.02


def test_skips_future_or_stale_funding_instead_of_forward_filling() -> None:
    bars = [_bar(1_000, 1_900)]
    oi_rows = [_oi(1_000, 100.0), _oi(2_000, 102.0)]

    assert generate_oi_funding_delta_events(bars, oi_rows + [_funding(2_001, 0.0002)], _parameters()) == ()
    assert generate_oi_funding_delta_events(bars, oi_rows + [_funding(1_500, 0.0002)], _parameters(max_funding_age_ms=499)) == ()


def test_skips_explicit_unavailable_august_funding_interval() -> None:
    august_start, _ = UNAVAILABLE_UM_FUNDING_INTERVALS[0]
    events = generate_oi_funding_delta_events(
        [_bar(august_start - 1_000, august_start - 1)],
        [_oi(august_start - 2_000, 100.0), _funding(august_start, 0.0002), _oi(august_start, 102.0)],
        _parameters(
            max_funding_age_ms=10_000,
            max_bar_age_ms=10_000,
            unavailable_funding_intervals=UNAVAILABLE_UM_FUNDING_INTERVALS,
        ),
    )

    assert events == ()


def test_predeclared_grid_is_static_and_carries_the_august_exclusion() -> None:
    parameters = OI_FUNDING_DELTA_GRID.parameters()

    assert len(parameters) == 32
    assert len({parameter.signal_id for parameter in parameters}) == len(parameters)
    assert all(parameter.unavailable_funding_intervals == UNAVAILABLE_UM_FUNDING_INTERVALS for parameter in parameters)
