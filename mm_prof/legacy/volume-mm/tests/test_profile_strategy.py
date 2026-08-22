from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

from volume_mm.constants import MarketType
from volume_mm.models import FootprintBar, FootprintCell
from volume_mm.profile_strategy import (
    PROFILE_MEAN_REVERSION_GRID,
    ProfileMeanReversionParameters,
    build_prior_session_profiles,
    generate_profile_mean_reversion_events,
)
from volume_mm.sessions import SessionId


_SOURCE = "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-08-03.zip"
_SHA256 = sha256(b"profile strategy fixture").hexdigest()


def _ms(day: int, hour: int) -> int:
    return int(datetime(2026, 8, day, hour, tzinfo=UTC).timestamp() * 1_000)


def _bar(start: int, end: int, close: float, levels: tuple[tuple[float, float, float], ...]) -> FootprintBar:
    cells = tuple(
        FootprintCell(
            venue="binance",
            market_type=MarketType.UM,
            symbol="BTCUSDT",
            event_time_ms=end,
            source_file=_SOURCE,
            source_sha256=_SHA256,
            ingest_version="test",
            bar_start_time_ms=start,
            bar_end_time_ms=end,
            price=price,
            buy_base_qty=buy,
            sell_base_qty=sell,
        )
        for price, buy, sell in levels
    )
    return FootprintBar(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=end,
        source_file=_SOURCE,
        source_sha256=_SHA256,
        ingest_version="test",
        bar_start_time_ms=start,
        bar_end_time_ms=end,
        bar_kind="time",
        bar_size=3_600_000.0,
        open_price=close,
        high_price=close,
        low_price=close,
        close_price=close,
        buy_base_qty=sum(buy for _, buy, _ in levels),
        sell_base_qty=sum(sell for _, _, sell in levels),
        cells=cells,
    )


def test_event_uses_completed_prior_asia_profile_and_retains_provenance() -> None:
    # Asia is 00:00--09:00 UTC.  The first bar closes at the prior session's
    # boundary; the second is a closed bar in the following Asia occurrence.
    previous = _bar(
        _ms(3, 8),
        _ms(3, 9),
        100.0,
        ((99.0, 1.0, 0.0), (100.0, 10.0, 0.0), (101.0, 2.0, 0.0)),
    )
    trigger = _bar(_ms(4, 0), _ms(4, 1), 102.0, ((102.0, 10.0, 1.0),))
    parameters = ProfileMeanReversionParameters(SessionId.ASIA, 0.25, 5.0)

    events = generate_profile_mean_reversion_events((previous, trigger), parameters)

    assert len(events) == 1
    event = events[0]
    assert event.position == -1
    assert event.reference_level == "VAH"
    assert event.reference_price == 100.0
    assert event.target_price == 100.0
    assert event.delta_fraction == 9.0 / 11.0
    assert event.triggering_bar is trigger
    assert event.prior_session.profile.price_base_qty == ((99.0, 1.0), (100.0, 10.0), (101.0, 2.0))
    assert event.prior_session.assignment.end_time_ms == _ms(3, 9)
    assert event.prior_session.assignment.end_time_ms <= event.triggering_bar.bar_start_time_ms
    assert (event.source_file, event.source_sha256, event.ingest_version) == (_SOURCE, _SHA256, "test")


def test_current_session_future_cells_cannot_change_an_already_timed_event() -> None:
    previous = _bar(_ms(3, 8), _ms(3, 9), 100.0, ((100.0, 10.0, 0.0),))
    trigger = _bar(_ms(4, 0), _ms(4, 1), 102.0, ((102.0, 10.0, 1.0),))
    # This later, extremely large cell would move a current-session profile to
    # 10,000 if one were used.  The candidate must remain anchored to the prior
    # completed session's 100 POC/VAH/VAL.
    future_current_session = _bar(_ms(4, 7), _ms(4, 8), 10_000.0, ((10_000.0, 1_000_000.0, 0.0),))
    parameters = ProfileMeanReversionParameters(SessionId.ASIA, 0.25, 5.0)

    without_future = generate_profile_mean_reversion_events((previous, trigger), parameters)
    with_future = generate_profile_mean_reversion_events((previous, trigger, future_current_session), parameters)

    assert len(without_future) == 1
    timed_with_future = next(event for event in with_future if event.event_time_ms == trigger.bar_end_time_ms)
    assert timed_with_future.target_price == without_future[0].target_price == 100.0
    assert timed_with_future.reference_price == without_future[0].reference_price == 100.0
    assert timed_with_future.prior_session.profile.price_base_qty == ((100.0, 10.0),)


def test_profiles_are_predeclared_from_half_open_session_boundaries() -> None:
    previous = _bar(_ms(3, 8), _ms(3, 9), 100.0, ((100.0, 10.0, 0.0),))
    current = _bar(_ms(4, 0), _ms(4, 1), 102.0, ((102.0, 10.0, 1.0),))
    parameters = ProfileMeanReversionParameters(SessionId.ASIA, 0.25, 5.0)

    profiles = build_prior_session_profiles((previous, current), parameters)

    assert tuple(item.assignment.session_id for item in profiles) == (SessionId.ASIA, SessionId.ASIA)
    assert profiles[0].assignment.end_time_ms == _ms(3, 9)
    assert profiles[1].assignment.start_time_ms == _ms(4, 0)
    assert all(parameter.minimum_delta_fraction > 0.0 for parameter in PROFILE_MEAN_REVERSION_GRID)
