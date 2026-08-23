"""Append-only causal lifecycle for immutable zone definitions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from mm_prof.profile.zones import ZoneDefinition
from mm_prof.research.profile_contracts import (
    CONTRACT_VERSION,
    ContractViolation,
    canonical_hash,
)

ZONE_STATE_SCHEMA_VERSION = "market_profile.zone_state_history.v1"
ZONE_STATE_HISTORY_PATH = Path("data/research/market_profile/zone_state_history.parquet")


class ZoneStatus(str, Enum):
    ACTIVE = "active"
    TOUCHED = "touched"
    PARTIAL = "partial"
    FULL = "full"
    EXPIRED = "expired"


def _require_utc(name: str, value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ContractViolation(f"{name} must be timezone-aware UTC")


@dataclass(frozen=True, slots=True)
class PriceObservation:
    symbol: str
    observation_id: str
    source_ts: datetime
    known_ts: datetime
    price: float

    def __post_init__(self) -> None:
        _require_utc("source_ts", self.source_ts)
        _require_utc("known_ts", self.known_ts)
        if self.source_ts > self.known_ts:
            raise ContractViolation("observation source_ts must be <= known_ts")
        if not self.symbol or not self.observation_id:
            raise ContractViolation("observation identity fields must be non-empty")
        if not np.isfinite(self.price):
            raise ContractViolation("observation price must be finite")


@dataclass(frozen=True, slots=True)
class ZoneExpiration:
    known_ts: datetime
    reason: str

    def __post_init__(self) -> None:
        _require_utc("known_ts", self.known_ts)
        if not self.reason:
            raise ContractViolation("expiration reason must be non-empty")


@dataclass(frozen=True, slots=True)
class ZoneStateEvent:
    event_id: str
    zone_id: str
    sequence: int
    status: ZoneStatus
    source_ts: datetime
    known_ts: datetime
    first_touch_ts: datetime | None
    last_touch_ts: datetime | None
    touch_count: int
    penetration: float
    remaining_low: float | None
    remaining_high: float | None
    reason: str
    observation_id: str | None

    def __post_init__(self) -> None:
        _require_utc("source_ts", self.source_ts)
        _require_utc("known_ts", self.known_ts)
        if self.source_ts > self.known_ts:
            raise ContractViolation("state source_ts must be <= known_ts")
        for name in ("first_touch_ts", "last_touch_ts"):
            value = getattr(self, name)
            if value is not None:
                _require_utc(name, value)
                if value > self.known_ts:
                    raise ContractViolation(f"{name} cannot be after state known_ts")
        if self.sequence < 0 or self.touch_count < 0 or self.penetration < 0:
            raise ContractViolation("state counters and penetration must be non-negative")
        if (self.remaining_low is None) != (self.remaining_high is None):
            raise ContractViolation("remaining band endpoints must both be null or non-null")
        if (
            self.remaining_low is not None
            and self.remaining_high is not None
            and self.remaining_low > self.remaining_high
        ):
            raise ContractViolation("remaining_low must be <= remaining_high")


def _state_event(
    *,
    zone: ZoneDefinition,
    sequence: int,
    status: ZoneStatus,
    source_ts: datetime,
    known_ts: datetime,
    first_touch_ts: datetime | None,
    last_touch_ts: datetime | None,
    touch_count: int,
    penetration: float,
    remaining_low: float | None,
    remaining_high: float | None,
    reason: str,
    observation_id: str | None,
) -> ZoneStateEvent:
    event_id = canonical_hash(
        {
            "zone_id": zone.zone_id,
            "sequence": sequence,
            "status": status.value,
            "known_ts": known_ts,
            "reason": reason,
            "observation_id": observation_id,
        }
    )
    return ZoneStateEvent(
        event_id=event_id,
        zone_id=zone.zone_id,
        sequence=sequence,
        status=status,
        source_ts=source_ts,
        known_ts=known_ts,
        first_touch_ts=first_touch_ts,
        last_touch_ts=last_touch_ts,
        touch_count=touch_count,
        penetration=penetration,
        remaining_low=remaining_low,
        remaining_high=remaining_high,
        reason=reason,
        observation_id=observation_id,
    )


def build_zone_state_history(
    zone: ZoneDefinition,
    observations: Iterable[PriceObservation],
    *,
    expiration: ZoneExpiration | None = None,
) -> list[ZoneStateEvent]:
    """Replay knowledge-time observations into an append-only zone history.

    Prices are point observations.  A direct jump from below to above a zone
    does not imply any intervening trades and therefore never fills it.  Band
    endpoints are inclusive and prices are compared with half-tick tolerance.
    """

    history = [
        _state_event(
            zone=zone,
            sequence=0,
            status=ZoneStatus.ACTIVE,
            source_ts=zone.source_ts,
            known_ts=zone.known_ts,
            first_touch_ts=None,
            last_touch_ts=None,
            touch_count=0,
            penetration=0.0,
            remaining_low=zone.price_low,
            remaining_high=zone.price_high,
            reason="created",
            observation_id=None,
        )
    ]
    seen: set[str] = set()
    rows: list[PriceObservation] = []
    for observation in observations:
        if observation.observation_id in seen:
            raise ContractViolation(
                f"duplicate price observation: {observation.observation_id}"
            )
        seen.add(observation.observation_id)
        if observation.symbol == zone.symbol:
            rows.append(observation)
    rows.sort(key=lambda row: (row.known_ts, row.source_ts, row.observation_id))

    status = ZoneStatus.ACTIVE
    first_touch: datetime | None = None
    last_touch: datetime | None = None
    touch_count = 0
    penetration = 0.0
    remaining_low: float | None = zone.price_low
    remaining_high: float | None = zone.price_high
    approach: str | None = None
    previous_side: str | None = None
    tolerance = zone.tick_size / 2.0

    expiration_ts = expiration.known_ts if expiration is not None else None
    for observation in rows:
        if observation.known_ts < zone.known_ts or observation.source_ts < zone.create_ts:
            continue
        if expiration_ts is not None and observation.known_ts >= expiration_ts:
            break
        if status is ZoneStatus.FULL:
            break

        price = observation.price
        if price < zone.price_low - tolerance:
            side = "below"
        elif price > zone.price_high + tolerance:
            side = "above"
        else:
            side = "inside"

        if side != "inside":
            if (
                previous_side is not None
                and previous_side != side
                and first_touch is None
            ):
                history.append(
                    _state_event(
                        zone=zone,
                        sequence=len(history),
                        status=status,
                        source_ts=observation.source_ts,
                        known_ts=observation.known_ts,
                        first_touch_ts=first_touch,
                        last_touch_ts=last_touch,
                        touch_count=touch_count,
                        penetration=penetration,
                        remaining_low=remaining_low,
                        remaining_high=remaining_high,
                        reason="jump_cross_unobserved",
                        observation_id=observation.observation_id,
                    )
                )
            if first_touch is None:
                approach = side
            previous_side = side
            continue

        touch_count += 1
        first_touch = (
            observation.source_ts
            if first_touch is None
            else min(first_touch, observation.source_ts)
        )
        last_touch = (
            observation.source_ts
            if last_touch is None
            else max(last_touch, observation.source_ts)
        )
        point_zone = np.isclose(zone.price_low, zone.price_high, rtol=0.0, atol=tolerance)
        reason = "inclusive_endpoint_touch"

        if point_zone:
            status = ZoneStatus.FULL
            remaining_low = remaining_high = None
            reason = "point_zone_full"
        elif approach == "below":
            current_penetration = max(0.0, min(price, zone.price_high) - zone.price_low)
            penetration = max(penetration, current_penetration)
            next_tick = zone.price_low + (
                int(np.floor(penetration / zone.tick_size + 1e-8)) + 1
            ) * zone.tick_size
            if next_tick > zone.price_high:
                status = ZoneStatus.FULL
                remaining_low = remaining_high = None
                reason = "observed_opposite_endpoint"
            else:
                remaining_low = next_tick
                remaining_high = zone.price_high
                status = (
                    ZoneStatus.TOUCHED
                    if penetration < zone.tick_size - tolerance
                    else ZoneStatus.PARTIAL
                )
                reason = "observed_penetration_from_below"
        elif approach == "above":
            current_penetration = max(0.0, zone.price_high - max(price, zone.price_low))
            penetration = max(penetration, current_penetration)
            previous_tick = zone.price_high - (
                int(np.floor(penetration / zone.tick_size + 1e-8)) + 1
            ) * zone.tick_size
            if previous_tick < zone.price_low:
                status = ZoneStatus.FULL
                remaining_low = remaining_high = None
                reason = "observed_opposite_endpoint"
            else:
                remaining_low = zone.price_low
                remaining_high = previous_tick
                status = (
                    ZoneStatus.TOUCHED
                    if penetration < zone.tick_size - tolerance
                    else ZoneStatus.PARTIAL
                )
                reason = "observed_penetration_from_above"
        else:
            status = ZoneStatus.TOUCHED
            reason = "inside_without_observed_approach"

        history.append(
            _state_event(
                zone=zone,
                sequence=len(history),
                status=status,
                source_ts=observation.source_ts,
                known_ts=observation.known_ts,
                first_touch_ts=first_touch,
                last_touch_ts=last_touch,
                touch_count=touch_count,
                penetration=penetration,
                remaining_low=remaining_low,
                remaining_high=remaining_high,
                reason=reason,
                observation_id=observation.observation_id,
            )
        )
        previous_side = "inside"

    if expiration is not None and status is not ZoneStatus.FULL:
        if expiration.known_ts < zone.known_ts:
            raise ContractViolation("expiration cannot precede zone known_ts")
        history.append(
            _state_event(
                zone=zone,
                sequence=len(history),
                status=ZoneStatus.EXPIRED,
                source_ts=expiration.known_ts,
                known_ts=expiration.known_ts,
                first_touch_ts=first_touch,
                last_touch_ts=last_touch,
                touch_count=touch_count,
                penetration=penetration,
                remaining_low=remaining_low,
                remaining_high=remaining_high,
                reason=expiration.reason,
                observation_id=None,
            )
        )
    return history


def state_as_of(
    history: Sequence[ZoneStateEvent], *, known_ts: datetime
) -> ZoneStateEvent | None:
    """Return the latest append-only event known by the requested instant."""

    _require_utc("known_ts", known_ts)
    candidates = [event for event in history if event.known_ts <= known_ts]
    if not candidates:
        return None
    return max(candidates, key=lambda event: (event.known_ts, event.sequence))


def zone_state_history_schema() -> dict[str, object]:
    import polars as pl

    return {
        "schema_version": pl.String,
        "contract_version": pl.String,
        "event_id": pl.String,
        "zone_id": pl.String,
        "sequence": pl.Int64,
        "status": pl.String,
        "source_ts": pl.Datetime("us", "UTC"),
        "known_ts": pl.Datetime("us", "UTC"),
        "first_touch_ts": pl.Datetime("us", "UTC"),
        "last_touch_ts": pl.Datetime("us", "UTC"),
        "touch_count": pl.Int64,
        "penetration": pl.Float64,
        "remaining_low": pl.Float64,
        "remaining_high": pl.Float64,
        "reason": pl.String,
        "observation_id": pl.String,
    }


def build_zone_state_history_frame(history: Sequence[ZoneStateEvent]):
    import polars as pl

    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    for event in history:
        if event.event_id in seen:
            raise ContractViolation(f"duplicate state event_id: {event.event_id}")
        seen.add(event.event_id)
        rows.append(
            {
                "schema_version": ZONE_STATE_SCHEMA_VERSION,
                "contract_version": CONTRACT_VERSION,
                "event_id": event.event_id,
                "zone_id": event.zone_id,
                "sequence": event.sequence,
                "status": event.status.value,
                "source_ts": event.source_ts,
                "known_ts": event.known_ts,
                "first_touch_ts": event.first_touch_ts,
                "last_touch_ts": event.last_touch_ts,
                "touch_count": event.touch_count,
                "penetration": event.penetration,
                "remaining_low": event.remaining_low,
                "remaining_high": event.remaining_high,
                "reason": event.reason,
                "observation_id": event.observation_id,
            }
        )
    return pl.DataFrame(rows, schema=zone_state_history_schema(), strict=True)


def write_zone_state_history(
    history: Sequence[ZoneStateEvent], path: str | Path = ZONE_STATE_HISTORY_PATH
) -> int:
    """Write a new append-only history artefact, refusing overwrite."""

    target = Path(path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite zone state history: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = build_zone_state_history_frame(history)
    frame.write_parquet(target)
    return frame.height


__all__ = [
    "PriceObservation",
    "ZONE_STATE_HISTORY_PATH",
    "ZONE_STATE_SCHEMA_VERSION",
    "ZoneExpiration",
    "ZoneStateEvent",
    "ZoneStatus",
    "build_zone_state_history",
    "build_zone_state_history_frame",
    "state_as_of",
    "write_zone_state_history",
    "zone_state_history_schema",
]
