"""Causal trade-gap detection.

A trade gap is an interval of tick prices with no trades between two
consecutive admissible tape observations.  It is not a value-area comparison.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np

from mm_prof.profile.zones import (
    ZoneDefinition,
    ZoneSide,
    ZoneType,
    _zone_id,
    validate_zone_definitions,
)
from mm_prof.research.profile_contracts import ContractViolation, canonical_hash

TRADE_GAP_DETECTOR_VERSION = "trade_gap.v1"


def _require_utc(name: str, value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ContractViolation(f"{name} must be timezone-aware UTC")


@dataclass(frozen=True, slots=True)
class TradeObservation:
    symbol: str
    source_ts: datetime
    known_ts: datetime
    price: float
    observation_id: str

    def __post_init__(self) -> None:
        _require_utc("source_ts", self.source_ts)
        _require_utc("known_ts", self.known_ts)
        if self.source_ts > self.known_ts:
            raise ContractViolation("trade source_ts must be <= known_ts")
        if not self.symbol or not self.observation_id:
            raise ContractViolation("trade identity fields must be non-empty")
        if not np.isfinite(self.price):
            raise ContractViolation("trade price must be finite")


@dataclass(frozen=True, slots=True)
class TradeGapConfig:
    tick_size: float
    minimum_missing_ticks: int = 1
    detector_version: str = TRADE_GAP_DETECTOR_VERSION

    def __post_init__(self) -> None:
        if not np.isfinite(self.tick_size) or self.tick_size <= 0:
            raise ContractViolation("tick_size must be positive and finite")
        if (
            isinstance(self.minimum_missing_ticks, bool)
            or self.minimum_missing_ticks < 1
        ):
            raise ContractViolation("minimum_missing_ticks must be a positive integer")
        if not self.detector_version:
            raise ContractViolation("detector_version must be non-empty")


def detect_trade_gaps(
    observations: Iterable[TradeObservation],
    *,
    as_of: datetime,
    config: TradeGapConfig,
) -> list[ZoneDefinition]:
    """Detect missing tick intervals using only rows known by ``as_of``.

    Endpoints are excluded because they traded.  A jump across a band therefore
    creates a gap only for the aligned ticks strictly between both prints.
    """

    _require_utc("as_of", as_of)
    grouped: dict[str, list[TradeObservation]] = {}
    seen_observations: set[tuple[str, str]] = set()
    for observation in observations:
        key = (observation.symbol, observation.observation_id)
        if key in seen_observations:
            raise ContractViolation(f"duplicate trade observation: {key}")
        seen_observations.add(key)
        if observation.known_ts <= as_of:
            ticks = observation.price / config.tick_size
            if not np.isclose(ticks, round(ticks), rtol=0.0, atol=1e-8):
                raise ContractViolation("trade price must be aligned to tick_size")
            grouped.setdefault(observation.symbol, []).append(observation)

    parameter_hash = canonical_hash(asdict(config))
    zones: list[ZoneDefinition] = []
    for symbol, rows in grouped.items():
        rows.sort(key=lambda row: (row.source_ts, row.known_ts, row.observation_id))
        for left, right in zip(rows, rows[1:]):
            left_tick = int(round(left.price / config.tick_size))
            right_tick = int(round(right.price / config.tick_size))
            missing_ticks = abs(right_tick - left_tick) - 1
            if missing_ticks < config.minimum_missing_ticks:
                continue
            low_tick = min(left_tick, right_tick) + 1
            high_tick = max(left_tick, right_tick) - 1
            low = low_tick * config.tick_size
            high = high_tick * config.tick_size
            origin_id = f"{left.observation_id}->{right.observation_id}"
            known_ts = max(left.known_ts, right.known_ts)
            zones.append(
                ZoneDefinition(
                    zone_id=_zone_id(
                        ZoneType.TRADE_GAP,
                        symbol,
                        origin_id,
                        low,
                        high,
                        config.detector_version,
                    ),
                    symbol=symbol,
                    zone_type=ZoneType.TRADE_GAP,
                    side=ZoneSide.UPPER if right_tick > left_tick else ZoneSide.LOWER,
                    price_low=low,
                    price_high=high,
                    tick_size=config.tick_size,
                    origin_id=origin_id,
                    session_family="trade_tape",
                    source_ts=right.source_ts,
                    create_ts=right.source_ts,
                    known_ts=known_ts,
                    detector_version=config.detector_version,
                    parameter_hash=parameter_hash,
                )
            )
    return validate_zone_definitions(zones)


__all__ = [
    "TRADE_GAP_DETECTOR_VERSION",
    "TradeGapConfig",
    "TradeObservation",
    "detect_trade_gaps",
]
