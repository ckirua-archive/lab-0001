"""Append-only zone lifecycle and as-of causality."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from mm_prof.profile.zone_state import (
    PriceObservation,
    ZoneExpiration,
    ZoneStatus,
    build_zone_state_history,
    build_zone_state_history_frame,
    state_as_of,
    write_zone_state_history,
)
from mm_prof.profile.zones import ZoneDefinition, ZoneSide, ZoneType
from mm_prof.research.profile_contracts import canonical_hash

UTC = timezone.utc


def ts(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 8, day, hour, tzinfo=UTC)


def zone() -> ZoneDefinition:
    return ZoneDefinition(
        zone_id="fixture-zone",
        symbol="BTCUSDT",
        zone_type=ZoneType.NAKED_POC,
        side=ZoneSide.NONE,
        price_low=100.0,
        price_high=102.0,
        tick_size=1.0,
        origin_id="ny-1",
        session_family="NY",
        source_ts=ts(1, 16),
        create_ts=ts(1, 16),
        known_ts=ts(1, 16),
        detector_version="fixture.v1",
        parameter_hash=canonical_hash({"fixture": 1}),
    )


def observation(identifier: str, day: int, hour: int, price: float) -> PriceObservation:
    return PriceObservation(
        symbol="BTCUSDT",
        observation_id=identifier,
        source_ts=ts(day, hour),
        known_ts=ts(day, hour),
        price=price,
    )


def test_fill_tomorrow_remains_active_as_of_today() -> None:
    history = build_zone_state_history(
        zone(),
        [
            observation("approach", 2, 8, 99.0),
            observation("full", 2, 9, 102.0),
        ],
    )

    today = state_as_of(history, known_ts=ts(1, 23))
    tomorrow = state_as_of(history, known_ts=ts(2, 9))
    assert today is not None and today.status is ZoneStatus.ACTIVE
    assert tomorrow is not None
    assert tomorrow.status is ZoneStatus.FULL


def test_partial_fill_preserves_remaining_band_and_touch_metadata() -> None:
    history = build_zone_state_history(
        zone(),
        [
            observation("approach", 2, 8, 99.0),
            observation("inside", 2, 9, 101.0),
        ],
    )
    current = history[-1]

    assert current.status is ZoneStatus.PARTIAL
    assert current.penetration == 1.0
    assert (current.remaining_low, current.remaining_high) == (102.0, 102.0)
    assert current.touch_count == 1
    assert current.first_touch_ts == ts(2, 9)
    assert current.last_touch_ts == ts(2, 9)


def test_full_fill_does_not_revive() -> None:
    history = build_zone_state_history(
        zone(),
        [
            observation("approach", 2, 8, 99.0),
            observation("partial", 2, 9, 101.0),
            observation("full", 2, 10, 102.0),
            observation("later-outside", 2, 11, 99.0),
        ],
    )

    assert history[-1].status is ZoneStatus.FULL
    assert history[-1].observation_id == "full"
    assert all(event.observation_id != "later-outside" for event in history)


def test_jump_fill_is_conservative() -> None:
    history = build_zone_state_history(
        zone(),
        [
            observation("below", 2, 8, 99.0),
            observation("above", 2, 9, 103.0),
        ],
    )

    assert history[-1].status is ZoneStatus.ACTIVE
    assert history[-1].reason == "jump_cross_unobserved"
    assert history[-1].touch_count == 0
    assert (history[-1].remaining_low, history[-1].remaining_high) == (100.0, 102.0)


def test_inclusive_endpoint_is_touch_before_penetration() -> None:
    history = build_zone_state_history(
        zone(),
        [
            observation("below", 2, 8, 99.0),
            observation("endpoint", 2, 9, 100.0),
        ],
    )
    assert history[-1].status is ZoneStatus.TOUCHED
    assert history[-1].penetration == 0.0
    assert (history[-1].remaining_low, history[-1].remaining_high) == (101.0, 102.0)


def test_future_poisoning_does_not_change_history_prefix() -> None:
    prefix_observations = [
        observation("below", 2, 8, 99.0),
        observation("partial", 2, 9, 101.0),
    ]
    prefix = build_zone_state_history(zone(), prefix_observations)
    extended = build_zone_state_history(
        zone(), prefix_observations + [observation("full", 3, 10, 102.0)]
    )

    assert extended[: len(prefix)] == prefix
    assert state_as_of(extended, known_ts=ts(2, 23)) == prefix[-1]


def test_state_history_schema_preserves_append_only_rows() -> None:
    history = build_zone_state_history(
        zone(),
        [observation("below", 2, 8, 99.0), observation("touch", 2, 9, 100.0)],
    )
    frame = build_zone_state_history_frame(history)
    assert frame.height == len(history)
    assert frame["status"].to_list() == ["active", "touched"]


def test_expiration_is_explicit_and_parquet_builder_is_ready(tmp_path: Path) -> None:
    history = build_zone_state_history(
        zone(),
        [observation("below", 2, 8, 99.0)],
        expiration=ZoneExpiration(known_ts=ts(3), reason="configured_max_age"),
    )
    assert history[-1].status is ZoneStatus.EXPIRED
    assert history[-1].reason == "configured_max_age"

    target = tmp_path / "zone_state_history.parquet"
    assert write_zone_state_history(history, target) == len(history)
    assert target.is_file()
