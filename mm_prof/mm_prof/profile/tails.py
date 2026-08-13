"""Independent TPO-tail and volume-tail detectors for closed profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from mm_prof.profile.zones import (
    ZoneDefinition,
    ZoneSide,
    ZoneType,
    _zone_id,
    validate_zone_definitions,
)
from mm_prof.research.profile_contracts import ContractViolation, canonical_hash

TPO_TAIL_DETECTOR_VERSION = "tpo_tail.v1"
VOLUME_TAIL_DETECTOR_VERSION = "volume_tail.v1"


def _require_utc(name: str, value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ContractViolation(f"{name} must be timezone-aware UTC")


@dataclass(frozen=True, slots=True)
class ClosedProfileLevels:
    """Closed profile levels supplied by an external profile/snapshot builder."""

    symbol: str
    profile_id: str
    session_family: str
    session_end: datetime
    source_ts: datetime
    known_ts: datetime
    tick_size: float
    prices: Sequence[float]
    tpo_counts: Sequence[int]
    volumes: Sequence[float]

    def __post_init__(self) -> None:
        for name in ("session_end", "source_ts", "known_ts"):
            _require_utc(name, getattr(self, name))
        if self.known_ts < self.session_end:
            raise ContractViolation("closed levels cannot be known before session_end")
        if self.source_ts > self.known_ts:
            raise ContractViolation("source_ts must be <= known_ts")
        if not self.symbol or not self.profile_id or not self.session_family:
            raise ContractViolation("profile identity fields must be non-empty")
        if not np.isfinite(self.tick_size) or self.tick_size <= 0:
            raise ContractViolation("tick_size must be positive and finite")

        prices = np.asarray(self.prices, dtype=np.float64)
        counts = np.asarray(self.tpo_counts)
        volumes = np.asarray(self.volumes, dtype=np.float64)
        if prices.ndim != 1 or not (prices.size == counts.size == volumes.size):
            raise ContractViolation("prices, tpo_counts and volumes must be aligned 1-D arrays")
        if prices.size < 2:
            raise ContractViolation("tail detection requires at least two price levels")
        if not np.isfinite(prices).all() or not np.isfinite(volumes).all():
            raise ContractViolation("profile levels must be finite")
        if (volumes < 0).any():
            raise ContractViolation("volumes must be non-negative")
        if counts.dtype.kind not in "iu" or (counts < 0).any():
            raise ContractViolation("tpo_counts must be non-negative integers")
        ticks = prices / self.tick_size
        if not np.allclose(ticks, np.round(ticks), rtol=0.0, atol=1e-8):
            raise ContractViolation("prices must be aligned to tick_size")
        tick_ids = np.round(ticks).astype(np.int64)
        if not np.all(np.diff(tick_ids) == 1):
            raise ContractViolation(
                "profile prices must be unique, ascending, contiguous tick levels"
            )


@dataclass(frozen=True, slots=True)
class TpoTailConfig:
    maximum_tpo_count: int = 1
    minimum_levels: int = 2
    detector_version: str = TPO_TAIL_DETECTOR_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.maximum_tpo_count, bool) or self.maximum_tpo_count < 0:
            raise ContractViolation("maximum_tpo_count must be a non-negative integer")
        if isinstance(self.minimum_levels, bool) or self.minimum_levels < 1:
            raise ContractViolation("minimum_levels must be a positive integer")


@dataclass(frozen=True, slots=True)
class VolumeTailConfig:
    maximum_level_volume_fraction: float = 0.02
    minimum_levels: int = 2
    detector_version: str = VOLUME_TAIL_DETECTOR_VERSION

    def __post_init__(self) -> None:
        if not 0 <= self.maximum_level_volume_fraction <= 1:
            raise ContractViolation("maximum_level_volume_fraction must be in [0, 1]")
        if isinstance(self.minimum_levels, bool) or self.minimum_levels < 1:
            raise ContractViolation("minimum_levels must be a positive integer")


def _endpoint_run(mask: np.ndarray, *, lower: bool) -> tuple[int, int] | None:
    ordered = mask if lower else mask[::-1]
    failures = np.flatnonzero(~ordered)
    length = int(failures[0]) if failures.size else int(ordered.size)
    if length == 0:
        return None
    return (0, length - 1) if lower else (mask.size - length, mask.size - 1)


def _tail_zones(
    profile: ClosedProfileLevels,
    *,
    mask: np.ndarray,
    minimum_levels: int,
    zone_type: ZoneType,
    detector_version: str,
    parameter_hash: str,
) -> list[ZoneDefinition]:
    prices = np.asarray(profile.prices, dtype=np.float64)
    result: list[ZoneDefinition] = []
    for lower in (True, False):
        run = _endpoint_run(mask, lower=lower)
        if run is None or run[1] - run[0] + 1 < minimum_levels:
            continue
        start, end = run
        side = ZoneSide.LOWER if lower else ZoneSide.UPPER
        origin_id = f"{profile.profile_id}:{side.value}"
        result.append(
            ZoneDefinition(
                zone_id=_zone_id(
                    zone_type,
                    profile.symbol,
                    origin_id,
                    float(prices[start]),
                    float(prices[end]),
                    detector_version,
                ),
                symbol=profile.symbol,
                zone_type=zone_type,
                side=side,
                price_low=float(prices[start]),
                price_high=float(prices[end]),
                tick_size=profile.tick_size,
                origin_id=origin_id,
                session_family=profile.session_family,
                source_ts=profile.source_ts,
                create_ts=profile.session_end,
                known_ts=profile.known_ts,
                detector_version=detector_version,
                parameter_hash=parameter_hash,
            )
        )
    return result


def detect_tpo_tails(
    profile: ClosedProfileLevels, config: TpoTailConfig = TpoTailConfig()
) -> list[ZoneDefinition]:
    """Detect contiguous low-TPO-count runs at each profile endpoint."""

    counts = np.asarray(profile.tpo_counts, dtype=np.int64)
    zones = _tail_zones(
        profile,
        mask=counts <= config.maximum_tpo_count,
        minimum_levels=config.minimum_levels,
        zone_type=ZoneType.TPO_TAIL,
        detector_version=config.detector_version,
        parameter_hash=canonical_hash(asdict(config)),
    )
    return validate_zone_definitions(zones)


def detect_volume_tails(
    profile: ClosedProfileLevels, config: VolumeTailConfig = VolumeTailConfig()
) -> list[ZoneDefinition]:
    """Detect endpoint runs whose individual levels are low-volume by total share."""

    volumes = np.asarray(profile.volumes, dtype=np.float64)
    total = float(volumes.sum())
    if total <= 0:
        return []
    mask = volumes / total <= config.maximum_level_volume_fraction
    zones = _tail_zones(
        profile,
        mask=mask,
        minimum_levels=config.minimum_levels,
        zone_type=ZoneType.VOLUME_TAIL,
        detector_version=config.detector_version,
        parameter_hash=canonical_hash(asdict(config)),
    )
    return validate_zone_definitions(zones)


__all__ = [
    "ClosedProfileLevels",
    "TPO_TAIL_DETECTOR_VERSION",
    "TpoTailConfig",
    "VOLUME_TAIL_DETECTOR_VERSION",
    "VolumeTailConfig",
    "detect_tpo_tails",
    "detect_volume_tails",
]
