"""Causal as-of feature selection for Market Profile events."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable, Mapping, TypeVar

from mm_prof.research.profile_contracts import ContractViolation, canonical_hash

T = TypeVar("T")
PROFILE_FEATURE_VERSION = "market_profile.features.v1"


def latest_known_as_of(
    rows: Iterable[T],
    *,
    event_ts: datetime,
    known_ts_getter,
    tie_breaker=lambda row: 0,
) -> T | None:
    """Select the latest row actually known by event time."""
    if event_ts.tzinfo is None or event_ts.utcoffset() != timedelta(0):
        raise ContractViolation("event_ts must be timezone-aware UTC")
    eligible = [row for row in rows if known_ts_getter(row) <= event_ts]
    if not eligible:
        return None
    return max(eligible, key=lambda row: (known_ts_getter(row), tie_breaker(row)))


def causal_feature_payload(
    *,
    event_ts: datetime,
    snapshot: Mapping[str, object] | None,
    zone_state: Mapping[str, object] | None,
) -> dict[str, object]:
    """Build a hashable payload and reject any future-known joined state."""
    payload: dict[str, object] = {"feature_version": PROFILE_FEATURE_VERSION}
    for prefix, row in (("snapshot", snapshot), ("zone_state", zone_state)):
        if row is None:
            payload[f"{prefix}_missing"] = True
            continue
        known = row.get("known_ts")
        if not isinstance(known, datetime):
            raise ContractViolation(f"{prefix}.known_ts must be a datetime")
        if known > event_ts:
            raise ContractViolation(f"{prefix} is not known by event_ts")
        payload[f"{prefix}_missing"] = False
        for key, value in sorted(row.items()):
            if key not in {"schema_version", "contract_version", "code_version"}:
                payload[f"{prefix}_{key}"] = value
    return payload


def causal_feature_hash(
    *,
    event_ts: datetime,
    snapshot: Mapping[str, object] | None,
    zone_state: Mapping[str, object] | None,
) -> str:
    return canonical_hash(
        causal_feature_payload(event_ts=event_ts, snapshot=snapshot, zone_state=zone_state)
    )


def join_latest_frames(
    events,
    state,
    *,
    by: str,
    event_ts: str = "event_ts",
    known_ts: str = "known_ts",
    suffix: str = "_state",
):
    """Polars backward as-of join with an explicit post-join causal assertion."""
    import polars as pl

    left = events.sort(by, event_ts)
    right = state.sort(by, known_ts)
    joined = left.join_asof(
        right,
        left_on=event_ts,
        right_on=known_ts,
        by=by,
        strategy="backward",
        suffix=suffix,
        check_sortedness=False,
    )
    joined_known = f"{known_ts}{suffix}" if known_ts in left.columns else known_ts
    if joined.filter(pl.col(joined_known) > pl.col(event_ts)).height:
        raise ContractViolation("as-of join selected future-known state")
    return joined


__all__ = [
    "PROFILE_FEATURE_VERSION",
    "causal_feature_hash",
    "causal_feature_payload",
    "join_latest_frames",
    "latest_known_as_of",
]
