"""Stable causal event ontology shared by Market Profile trackers and labels."""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Iterable, Mapping

import math

from mm_prof.research.profile_contracts import (
    CONTRACT_VERSION,
    ContractViolation,
    canonical_hash,
    validate_feature_timing,
)

EVENT_SCHEMA_VERSION = "market_profile.events.v1"
EVENT_CODE_VERSION = "market_profile_events.v1"
TARGET_FRACTIONS = (0.80, 0.90, 0.95)


class EventHypothesis(str, Enum):
    MAGNET = "magnet"
    FIRST_TOUCH = "first_touch"
    REJECTION_CANDIDATE = "rejection_candidate"
    ACCEPTANCE_BREAKOUT = "acceptance_breakout"


@dataclass(frozen=True, slots=True)
class ProfileEvent:
    event_id: str
    symbol: str
    track: str
    event_family: str
    hypothesis: EventHypothesis
    zone_id: str
    zone_type: str
    origin_id: str
    session_family: str
    source_ts: datetime
    known_ts: datetime
    event_ts: datetime
    eligible_ts: datetime
    acceptance_known_ts: datetime | None
    direction: int
    entry_price: float
    target_80: float
    target_90: float
    target_95: float
    stop_price: float
    zone_low: float
    zone_high: float
    touch_sequence: int
    config_hash: str
    feature_hash: str

    def __post_init__(self) -> None:
        validate_feature_timing(
            source_ts=self.source_ts, known_ts=self.known_ts, event_ts=self.event_ts
        )
        if self.eligible_ts > self.event_ts:
            raise ContractViolation("eligible_ts must be <= event_ts")
        if self.acceptance_known_ts is not None:
            if self.acceptance_known_ts > self.event_ts:
                raise ContractViolation("acceptance_known_ts must be <= breakout event_ts")
            if self.hypothesis is not EventHypothesis.ACCEPTANCE_BREAKOUT:
                raise ContractViolation("acceptance_known_ts is exclusive to acceptance events")
        elif self.hypothesis is EventHypothesis.ACCEPTANCE_BREAKOUT:
            raise ContractViolation("acceptance breakout requires acceptance_known_ts")
        if self.direction not in (-1, 1):
            raise ContractViolation("direction must be -1 or 1")
        prices = (
            self.entry_price,
            self.target_80,
            self.target_90,
            self.target_95,
            self.stop_price,
            self.zone_low,
            self.zone_high,
        )
        if not all(math.isfinite(value) for value in prices):
            raise ContractViolation("event prices must be finite")
        if self.zone_low > self.zone_high:
            raise ContractViolation("zone_low must be <= zone_high")
        if self.touch_sequence < 0:
            raise ContractViolation("touch_sequence must be non-negative")
        if len(self.config_hash) != 64 or len(self.feature_hash) != 64:
            raise ContractViolation("event hashes must be SHA-256 digests")


def fixed_barriers(
    *,
    hypothesis: EventHypothesis,
    direction: int,
    entry_price: float,
    zone_low: float,
    zone_high: float,
    tick_size: float,
) -> tuple[float, float, float, float]:
    """Freeze targets/stops using geometry observable at event time."""
    width = max(zone_high - zone_low, tick_size)
    if hypothesis is EventHypothesis.MAGNET:
        near = zone_low if direction > 0 else zone_high
        targets = tuple(near + direction * width * fraction for fraction in TARGET_FRACTIONS)
        risk = max(abs(entry_price - near), width)
        stop = entry_price - direction * risk
    elif hypothesis in (
        EventHypothesis.FIRST_TOUCH,
        EventHypothesis.REJECTION_CANDIDATE,
    ):
        targets = tuple(entry_price + direction * width * fraction for fraction in TARGET_FRACTIONS)
        stop = zone_high + tick_size if direction < 0 else zone_low - tick_size
    else:
        targets = tuple(entry_price + direction * width * fraction for fraction in TARGET_FRACTIONS)
        stop = zone_low - tick_size if direction > 0 else zone_high + tick_size
    return (*targets, stop)


def make_event(
    *,
    symbol: str,
    track: str,
    zone_id: str,
    zone_type: str,
    origin_id: str,
    session_family: str,
    hypothesis: EventHypothesis,
    source_ts: datetime,
    known_ts: datetime,
    event_ts: datetime,
    eligible_ts: datetime,
    direction: int,
    entry_price: float,
    zone_low: float,
    zone_high: float,
    tick_size: float,
    touch_sequence: int,
    config_hash: str,
    features: Mapping[str, object],
    acceptance_known_ts: datetime | None = None,
) -> ProfileEvent:
    feature_hash = canonical_hash(features)
    identity = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "symbol": symbol,
        "track": track,
        "zone_id": zone_id,
        "hypothesis": hypothesis.value,
        "event_ts": event_ts,
        "touch_sequence": touch_sequence,
        "config_hash": config_hash,
    }
    target_80, target_90, target_95, stop = fixed_barriers(
        hypothesis=hypothesis,
        direction=direction,
        entry_price=entry_price,
        zone_low=zone_low,
        zone_high=zone_high,
        tick_size=tick_size,
    )
    return ProfileEvent(
        event_id=canonical_hash(identity),
        symbol=symbol,
        track=track,
        event_family=f"{zone_type}.{hypothesis.value}",
        hypothesis=hypothesis,
        zone_id=zone_id,
        zone_type=zone_type,
        origin_id=origin_id,
        session_family=session_family,
        source_ts=source_ts,
        known_ts=known_ts,
        event_ts=event_ts,
        eligible_ts=eligible_ts,
        acceptance_known_ts=acceptance_known_ts,
        direction=direction,
        entry_price=entry_price,
        target_80=target_80,
        target_90=target_90,
        target_95=target_95,
        stop_price=stop,
        zone_low=zone_low,
        zone_high=zone_high,
        touch_sequence=touch_sequence,
        config_hash=config_hash,
        feature_hash=feature_hash,
    )


def profile_events_schema() -> dict[str, object]:
    import polars as pl

    return {
        "schema_version": pl.String,
        "contract_version": pl.String,
        "code_version": pl.String,
        "event_id": pl.String,
        "symbol": pl.String,
        "track": pl.String,
        "event_family": pl.String,
        "hypothesis": pl.String,
        "zone_id": pl.String,
        "zone_type": pl.String,
        "origin_id": pl.String,
        "session_family": pl.String,
        "source_ts": pl.Datetime("us", "UTC"),
        "known_ts": pl.Datetime("us", "UTC"),
        "event_ts": pl.Datetime("us", "UTC"),
        "eligible_ts": pl.Datetime("us", "UTC"),
        "acceptance_known_ts": pl.Datetime("us", "UTC"),
        "direction": pl.Int8,
        "entry_price": pl.Float64,
        "target_80": pl.Float64,
        "target_90": pl.Float64,
        "target_95": pl.Float64,
        "stop_price": pl.Float64,
        "zone_low": pl.Float64,
        "zone_high": pl.Float64,
        "touch_sequence": pl.Int64,
        "config_hash": pl.String,
        "feature_hash": pl.String,
    }


def build_profile_events_frame(events: Iterable[ProfileEvent]):
    import polars as pl

    rows = []
    seen: set[str] = set()
    for event in events:
        if event.event_id in seen:
            raise ContractViolation(f"duplicate event_id: {event.event_id}")
        seen.add(event.event_id)
        rows.append(
            {
                "schema_version": EVENT_SCHEMA_VERSION,
                "contract_version": CONTRACT_VERSION,
                "code_version": EVENT_CODE_VERSION,
                **{
                    name: getattr(event, name)
                    for name in (field.name for field in fields(ProfileEvent))
                    if name not in {"hypothesis"}
                },
                "hypothesis": event.hypothesis.value,
            }
        )
    return pl.DataFrame(rows, schema=profile_events_schema(), strict=True)


__all__ = [
    "EVENT_CODE_VERSION",
    "EVENT_SCHEMA_VERSION",
    "EventHypothesis",
    "ProfileEvent",
    "build_profile_events_frame",
    "fixed_barriers",
    "make_event",
    "profile_events_schema",
]
