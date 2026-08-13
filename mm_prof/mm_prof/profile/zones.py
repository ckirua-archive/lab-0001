"""Typed, causal zone definitions for closed Market Profile observations.

The APIs in this module deliberately consume typed external snapshots.  They do
not build profiles and therefore do not depend on the snapshot/IB workstream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from mm_prof.research.profile_contracts import (
    CONTRACT_VERSION,
    ContractViolation,
    canonical_hash,
)

ZONE_SCHEMA_VERSION = "market_profile.zone_definitions.v1"
ZONE_DETECTOR_VERSION = "causal_zones.v1"
ZONE_DEFINITIONS_PATH = Path("data/research/market_profile/zone_definitions.parquet")
UTC = timezone.utc


class ZoneType(str, Enum):
    NAKED_POC = "naked_poc"
    TRADE_GAP = "trade_gap"
    VALUE_AREA_SEPARATION = "value_area_separation"
    TPO_TAIL = "tpo_tail"
    VOLUME_TAIL = "volume_tail"
    HVN = "hvn"
    LVN = "lvn"


class ZoneSide(str, Enum):
    LOWER = "lower"
    UPPER = "upper"
    NONE = "none"


def _require_utc(name: str, value: datetime) -> None:
    if not isinstance(value, datetime):
        raise ContractViolation(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ContractViolation(f"{name} must be timezone-aware UTC")


def _require_tick_aligned(name: str, value: float, tick_size: float) -> None:
    ticks = value / tick_size
    if not np.isclose(ticks, round(ticks), rtol=0.0, atol=1e-8):
        raise ContractViolation(f"{name} must be aligned to tick_size")


@dataclass(frozen=True, slots=True)
class ClosedProfile:
    """Minimum closed-profile contract supplied by an external snapshot builder."""

    symbol: str
    profile_id: str
    session_family: str
    session_start: datetime
    session_end: datetime
    source_ts: datetime
    known_ts: datetime
    poc: float
    val: float
    vah: float
    tick_size: float

    def __post_init__(self) -> None:
        for name in ("session_start", "session_end", "source_ts", "known_ts"):
            _require_utc(name, getattr(self, name))
        if not self.symbol or not self.profile_id or not self.session_family:
            raise ContractViolation("profile identity fields must be non-empty")
        if self.session_start >= self.session_end:
            raise ContractViolation("session_start must be before session_end")
        if self.source_ts > self.known_ts:
            raise ContractViolation("source_ts must be <= known_ts")
        if self.known_ts < self.session_end:
            raise ContractViolation("closed profile cannot be known before session_end")
        if not np.isfinite(self.tick_size) or self.tick_size <= 0:
            raise ContractViolation("tick_size must be positive and finite")
        if not all(np.isfinite(x) for x in (self.poc, self.val, self.vah)):
            raise ContractViolation("POC/VA prices must be finite")
        if not self.val <= self.poc <= self.vah:
            raise ContractViolation("closed profile must satisfy val <= poc <= vah")
        for name in ("poc", "val", "vah"):
            _require_tick_aligned(name, float(getattr(self, name)), self.tick_size)


@dataclass(frozen=True, slots=True)
class ZoneDefinition:
    """Immutable zone geometry and causal publication metadata."""

    zone_id: str
    symbol: str
    zone_type: ZoneType
    side: ZoneSide
    price_low: float
    price_high: float
    tick_size: float
    origin_id: str
    session_family: str
    source_ts: datetime
    create_ts: datetime
    known_ts: datetime
    detector_version: str
    parameter_hash: str

    def __post_init__(self) -> None:
        for name in ("source_ts", "create_ts", "known_ts"):
            _require_utc(name, getattr(self, name))
        if not all(
            (self.zone_id, self.symbol, self.origin_id, self.session_family, self.detector_version)
        ):
            raise ContractViolation("zone identity/version fields must be non-empty")
        if self.source_ts > self.known_ts or self.create_ts > self.known_ts:
            raise ContractViolation("zone source/create timestamps must be <= known_ts")
        if not np.isfinite(self.tick_size) or self.tick_size <= 0:
            raise ContractViolation("tick_size must be positive and finite")
        if not np.isfinite(self.price_low) or not np.isfinite(self.price_high):
            raise ContractViolation("zone prices must be finite")
        if self.price_low > self.price_high:
            raise ContractViolation("price_low must be <= price_high")
        _require_tick_aligned("price_low", self.price_low, self.tick_size)
        _require_tick_aligned("price_high", self.price_high, self.tick_size)
        if len(self.parameter_hash) != 64:
            raise ContractViolation("parameter_hash must be a SHA-256 digest")


@dataclass(frozen=True, slots=True)
class NakedPocConfig:
    band_ticks: int = 1
    detector_version: str = "naked_poc.v1"

    def __post_init__(self) -> None:
        if isinstance(self.band_ticks, bool) or self.band_ticks < 0:
            raise ContractViolation("band_ticks must be a non-negative integer")
        if not self.detector_version:
            raise ContractViolation("detector_version must be non-empty")


@dataclass(frozen=True, slots=True)
class ValueAreaSeparationConfig:
    minimum_separation_ticks: int = 1
    detector_version: str = "value_area_separation.v1"

    def __post_init__(self) -> None:
        if isinstance(self.minimum_separation_ticks, bool) or self.minimum_separation_ticks < 1:
            raise ContractViolation("minimum_separation_ticks must be a positive integer")


def _zone_id(
    zone_type: ZoneType,
    symbol: str,
    origin_id: str,
    low: float,
    high: float,
    detector_version: str,
) -> str:
    digest = canonical_hash(
        {
            "zone_type": zone_type.value,
            "symbol": symbol,
            "origin_id": origin_id,
            "price_low": low,
            "price_high": high,
            "detector_version": detector_version,
        }
    )
    return f"{zone_type.value}:{digest[:24]}"


def build_naked_pocs(
    profiles: Iterable[ClosedProfile],
    config: NakedPocConfig = NakedPocConfig(),
) -> list[ZoneDefinition]:
    """Create NPOCs only from profiles whose publication is at/after session close."""

    parameter_hash = canonical_hash(asdict(config))
    zones: list[ZoneDefinition] = []
    for profile in profiles:
        radius = config.band_ticks * profile.tick_size
        low = profile.poc - radius
        high = profile.poc + radius
        zones.append(
            ZoneDefinition(
                zone_id=_zone_id(
                    ZoneType.NAKED_POC,
                    profile.symbol,
                    profile.profile_id,
                    low,
                    high,
                    config.detector_version,
                ),
                symbol=profile.symbol,
                zone_type=ZoneType.NAKED_POC,
                side=ZoneSide.NONE,
                price_low=low,
                price_high=high,
                tick_size=profile.tick_size,
                origin_id=profile.profile_id,
                session_family=profile.session_family,
                source_ts=profile.source_ts,
                create_ts=profile.session_end,
                known_ts=profile.known_ts,
                detector_version=config.detector_version,
                parameter_hash=parameter_hash,
            )
        )
    return validate_zone_definitions(zones)


def build_value_area_separations(
    profiles: Iterable[ClosedProfile],
    config: ValueAreaSeparationConfig = ValueAreaSeparationConfig(),
) -> list[ZoneDefinition]:
    """Compare consecutive closed profiles within each symbol/session family only."""

    grouped: dict[tuple[str, str], list[ClosedProfile]] = {}
    for profile in profiles:
        grouped.setdefault((profile.symbol, profile.session_family), []).append(profile)

    parameter_hash = canonical_hash(asdict(config))
    zones: list[ZoneDefinition] = []
    for (symbol, family), rows in grouped.items():
        rows.sort(key=lambda row: (row.session_end, row.profile_id))
        for previous, current in zip(rows, rows[1:]):
            if not np.isclose(previous.tick_size, current.tick_size):
                raise ContractViolation("compared value areas must use the same tick_size")
            minimum = config.minimum_separation_ticks * current.tick_size
            if current.val - previous.vah >= minimum:
                low, high, side = previous.vah, current.val, ZoneSide.LOWER
            elif previous.val - current.vah >= minimum:
                low, high, side = current.vah, previous.val, ZoneSide.UPPER
            else:
                continue
            origin_id = f"{previous.profile_id}->{current.profile_id}"
            zones.append(
                ZoneDefinition(
                    zone_id=_zone_id(
                        ZoneType.VALUE_AREA_SEPARATION,
                        symbol,
                        origin_id,
                        low,
                        high,
                        config.detector_version,
                    ),
                    symbol=symbol,
                    zone_type=ZoneType.VALUE_AREA_SEPARATION,
                    side=side,
                    price_low=low,
                    price_high=high,
                    tick_size=current.tick_size,
                    origin_id=origin_id,
                    session_family=family,
                    source_ts=max(previous.source_ts, current.source_ts),
                    create_ts=current.session_end,
                    known_ts=max(previous.known_ts, current.known_ts),
                    detector_version=config.detector_version,
                    parameter_hash=parameter_hash,
                )
            )
    return validate_zone_definitions(zones)


def validate_zone_definitions(zones: Iterable[ZoneDefinition]) -> list[ZoneDefinition]:
    """Reject duplicate identities; preserve overlaps as distinct evidence."""

    result = list(zones)
    seen: set[str] = set()
    for zone in result:
        if zone.zone_id in seen:
            raise ContractViolation(f"duplicate zone_id: {zone.zone_id}")
        seen.add(zone.zone_id)
    return result


def zone_definitions_schema() -> dict[str, object]:
    """Return the stable Polars schema without importing Polars at module import."""

    import polars as pl

    return {
        "schema_version": pl.String,
        "contract_version": pl.String,
        "zone_id": pl.String,
        "symbol": pl.String,
        "zone_type": pl.String,
        "side": pl.String,
        "price_low": pl.Float64,
        "price_high": pl.Float64,
        "tick_size": pl.Float64,
        "origin_id": pl.String,
        "session_family": pl.String,
        "source_ts": pl.Datetime("us", "UTC"),
        "create_ts": pl.Datetime("us", "UTC"),
        "known_ts": pl.Datetime("us", "UTC"),
        "detector_version": pl.String,
        "parameter_hash": pl.String,
    }


def build_zone_definitions_frame(zones: Sequence[ZoneDefinition]):
    """Build a schema-stable Polars frame; never deduplicate or merge overlaps."""

    import polars as pl

    validated = validate_zone_definitions(zones)
    rows = [
        {
            "schema_version": ZONE_SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "zone_id": zone.zone_id,
            "symbol": zone.symbol,
            "zone_type": zone.zone_type.value,
            "side": zone.side.value,
            "price_low": zone.price_low,
            "price_high": zone.price_high,
            "tick_size": zone.tick_size,
            "origin_id": zone.origin_id,
            "session_family": zone.session_family,
            "source_ts": zone.source_ts,
            "create_ts": zone.create_ts,
            "known_ts": zone.known_ts,
            "detector_version": zone.detector_version,
            "parameter_hash": zone.parameter_hash,
        }
        for zone in validated
    ]
    return pl.DataFrame(rows, schema=zone_definitions_schema(), strict=True)


def write_zone_definitions(
    zones: Sequence[ZoneDefinition], path: str | Path = ZONE_DEFINITIONS_PATH
) -> int:
    """Write immutable definitions to Parquet, refusing an existing target."""

    target = Path(path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite zone definitions: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = build_zone_definitions_frame(zones)
    frame.write_parquet(target)
    return frame.height


__all__ = [
    "ClosedProfile",
    "NakedPocConfig",
    "ValueAreaSeparationConfig",
    "ZONE_DEFINITIONS_PATH",
    "ZONE_SCHEMA_VERSION",
    "ZoneDefinition",
    "ZoneSide",
    "ZoneType",
    "build_naked_pocs",
    "build_value_area_separations",
    "build_zone_definitions_frame",
    "validate_zone_definitions",
    "write_zone_definitions",
    "zone_definitions_schema",
]
