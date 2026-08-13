"""Causal zone creation and schema tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mm_prof.profile.zones import (
    ClosedProfile,
    NakedPocConfig,
    ZoneDefinition,
    ZoneSide,
    ZoneType,
    build_naked_pocs,
    build_value_area_separations,
    build_zone_definitions_frame,
    validate_zone_definitions,
    write_zone_definitions,
)
from mm_prof.research.profile_contracts import ContractViolation, canonical_hash

UTC = timezone.utc


def ts(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 8, day, hour, tzinfo=UTC)


def profile(
    profile_id: str,
    family: str,
    day: int,
    *,
    poc: float,
    val: float,
    vah: float,
) -> ClosedProfile:
    return ClosedProfile(
        symbol="BTCUSDT",
        profile_id=profile_id,
        session_family=family,
        session_start=ts(day, 8),
        session_end=ts(day, 16),
        source_ts=ts(day, 16),
        known_ts=ts(day, 16),
        poc=poc,
        val=val,
        vah=vah,
        tick_size=1.0,
    )


def test_naked_poc_is_published_at_close_with_configured_band() -> None:
    closed = profile("ny-1", "NY", 1, poc=100.0, val=98.0, vah=102.0)
    zones = build_naked_pocs([closed], NakedPocConfig(band_ticks=1))
    assert len(zones) == 1
    zone = zones[0]

    assert zone.create_ts == closed.session_end
    assert zone.known_ts == closed.session_end
    assert (zone.price_low, zone.price_high) == (99.0, 101.0)


def test_naked_poc_cannot_exist_before_session_end() -> None:
    with pytest.raises(ContractViolation, match="before session_end"):
        ClosedProfile(
            symbol="BTCUSDT",
            profile_id="ny-open",
            session_family="NY",
            session_start=ts(1, 8),
            session_end=ts(1, 16),
            source_ts=ts(1, 15),
            known_ts=ts(1, 15),
            poc=100.0,
            val=98.0,
            vah=102.0,
            tick_size=1.0,
        )


def test_value_area_separation_never_crosses_session_family() -> None:
    asia = profile("asia-1", "Asia", 1, poc=100.0, val=99.0, vah=101.0)
    ny = profile("ny-1", "NY", 2, poc=110.0, val=109.0, vah=111.0)

    assert build_value_area_separations([asia, ny]) == []

    asia_2 = profile("asia-2", "Asia", 3, poc=105.0, val=104.0, vah=106.0)
    zones = build_value_area_separations([asia, ny, asia_2])
    assert len(zones) == 1
    zone = zones[0]
    assert zone.zone_type is ZoneType.VALUE_AREA_SEPARATION
    assert zone.session_family == "Asia"
    assert zone.origin_id == "asia-1->asia-2"


def test_overlaps_remain_distinct_and_duplicate_ids_are_rejected() -> None:
    digest = canonical_hash({"parameters": "fixture"})
    common = dict(
        symbol="BTCUSDT",
        zone_type=ZoneType.HVN,
        side=ZoneSide.NONE,
        tick_size=1.0,
        session_family="NY",
        source_ts=ts(1, 16),
        create_ts=ts(1, 16),
        known_ts=ts(1, 16),
        detector_version="fixture.v1",
        parameter_hash=digest,
    )
    first = ZoneDefinition(
        zone_id="first",
        price_low=100.0,
        price_high=102.0,
        origin_id="p1",
        **common,
    )
    second = ZoneDefinition(
        zone_id="second",
        price_low=101.0,
        price_high=103.0,
        origin_id="p2",
        **common,
    )

    frame = build_zone_definitions_frame([first, second])
    assert frame.height == 2
    assert frame["zone_id"].to_list() == ["first", "second"]

    with pytest.raises(ContractViolation, match="duplicate zone_id"):
        validate_zone_definitions([first, first])


def test_zone_definitions_parquet_builder_is_ready(tmp_path: Path) -> None:
    zones = build_naked_pocs(
        [profile("ny-1", "NY", 1, poc=100.0, val=98.0, vah=102.0)]
    )
    target = tmp_path / "zone_definitions.parquet"

    assert write_zone_definitions(zones, target) == 1
    assert target.is_file()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_zone_definitions(zones, target)
