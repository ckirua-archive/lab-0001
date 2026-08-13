"""TPO and volume tails have independent, versioned semantics."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mm_prof.profile.tails import (
    ClosedProfileLevels,
    TpoTailConfig,
    VolumeTailConfig,
    detect_tpo_tails,
    detect_volume_tails,
)
from mm_prof.profile.zones import ZoneSide, ZoneType
from mm_prof.research.profile_contracts import ContractViolation

UTC = timezone.utc


def levels(**overrides: object) -> ClosedProfileLevels:
    values: dict[str, object] = {
        "symbol": "BTCUSDT",
        "profile_id": "ny-1",
        "session_family": "NY",
        "session_end": datetime(2026, 8, 1, 16, tzinfo=UTC),
        "source_ts": datetime(2026, 8, 1, 16, tzinfo=UTC),
        "known_ts": datetime(2026, 8, 1, 16, tzinfo=UTC),
        "tick_size": 1.0,
        "prices": (100.0, 101.0, 102.0, 103.0, 104.0, 105.0),
        "tpo_counts": (1, 1, 5, 5, 5, 5),
        "volumes": (40.0, 40.0, 10.0, 10.0, 1.0, 1.0),
    }
    values.update(overrides)
    return ClosedProfileLevels(**values)  # type: ignore[arg-type]


def test_tpo_and_volume_tail_detectors_diverge() -> None:
    profile = levels()
    tpo_zones = detect_tpo_tails(
        profile, TpoTailConfig(maximum_tpo_count=1, minimum_levels=2)
    )
    volume_zones = detect_volume_tails(
        profile,
        VolumeTailConfig(maximum_level_volume_fraction=0.02, minimum_levels=2),
    )
    assert len(tpo_zones) == len(volume_zones) == 1
    tpo = tpo_zones[0]
    volume = volume_zones[0]

    assert tpo.zone_type is ZoneType.TPO_TAIL
    assert tpo.side is ZoneSide.LOWER
    assert (tpo.price_low, tpo.price_high) == (100.0, 101.0)
    assert volume.zone_type is ZoneType.VOLUME_TAIL
    assert volume.side is ZoneSide.UPPER
    assert (volume.price_low, volume.price_high) == (104.0, 105.0)
    assert tpo.detector_version != volume.detector_version
    assert tpo.parameter_hash != volume.parameter_hash


def test_duplicate_or_noncontiguous_levels_are_not_silently_fused() -> None:
    with pytest.raises(ContractViolation, match="unique, ascending, contiguous"):
        levels(prices=(100.0, 101.0, 101.0, 103.0, 104.0, 105.0))
