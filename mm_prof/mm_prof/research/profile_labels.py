"""Strictly-future labels for immutable Market Profile events."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import math
import numpy as np

from mm_prof.research.intrabar import HitKind, OrderedTrade, ordered_first_hit
from mm_prof.research.market_profile_events import ProfileEvent
from mm_prof.research.profile_contracts import (
    CONTRACT_VERSION,
    ContractViolation,
    canonical_hash,
    validate_label_timing,
)

LABEL_SCHEMA_VERSION = "market_profile.event_labels.v1"
LABEL_CODE_VERSION = "profile_labels.v1"


@dataclass(frozen=True, slots=True)
class EventLabel:
    event_id: str
    track: str
    label_start_ts: datetime
    label_end_ts: datetime
    horizon_end_ts: datetime
    horizon_censored: bool
    touch_ts: datetime | None
    time_to_touch_seconds: float | None
    touch_censored: bool
    target_80_before_stop: bool | None
    target_90_before_stop: bool | None
    target_95_before_stop: bool | None
    primary_hit: str
    primary_hit_ts: datetime | None
    primary_ambiguous: bool
    mfe_bps: float
    mae_bps: float
    gross_return_bps: float
    net_return_8bps: float
    post_touch_return_1m_bps: float | None
    post_touch_return_5m_bps: float | None
    post_touch_return_15m_bps: float | None
    maximum_penetration_fraction: float
    accepted: bool
    rejected: bool
    label_hash: str


def _last_at_or_before(rows: list[OrderedTrade], timestamp: datetime) -> OrderedTrade | None:
    candidates = [row for row in rows if row.ts <= timestamp]
    return candidates[-1] if candidates else None


def label_event(
    event: ProfileEvent,
    trades: Iterable[OrderedTrade],
    *,
    horizon: timedelta,
    tape_end_ts: datetime,
    round_trip_cost_bps: float = 8.0,
    acceptance_confirmation_trades: int = 3,
) -> EventLabel | None:
    """Label one event from ordered prints strictly after its immutable timestamp."""
    horizon_end = event.event_ts + horizon
    rows = sorted(
        (row for row in trades if event.event_ts < row.ts <= horizon_end),
        key=lambda row: (row.ts, row.sequence),
    )
    if not rows:
        return None
    label_start = rows[0].ts
    label_end = rows[-1].ts
    validate_label_timing(
        event_ts=event.event_ts,
        label_start_ts=label_start,
        label_end_ts=label_end if label_end > label_start else None,
    )
    censored = tape_end_ts < horizon_end

    hits = {}
    for name, target in (
        ("80", event.target_80),
        ("90", event.target_90),
        ("95", event.target_95),
    ):
        hits[name] = ordered_first_hit(
            rows, direction=event.direction, target=target, stop=event.stop_price
        )
    primary = hits["90"]

    signed_moves = [
        event.direction * (row.price / event.entry_price - 1.0) * 10_000.0
        for row in rows
    ]
    mfe = max(0.0, max(signed_moves))
    mae = min(0.0, min(signed_moves))
    if primary.kind is HitKind.TARGET:
        exit_price = event.target_90
    elif primary.kind is HitKind.STOP:
        exit_price = event.stop_price
    else:
        exit_price = rows[-1].price
    gross = event.direction * (exit_price / event.entry_price - 1.0) * 10_000.0

    touch_rows = [
        row for row in rows if event.zone_low <= row.price <= event.zone_high
    ]
    touch = touch_rows[0] if touch_rows else None
    post_touch: dict[int, float | None] = {}
    for minutes in (1, 5, 15):
        after = (
            _last_at_or_before(rows, touch.ts + timedelta(minutes=minutes))
            if touch is not None
            else None
        )
        post_touch[minutes] = (
            event.direction * (after.price / touch.price - 1.0) * 10_000.0
            if touch is not None and after is not None and after.ts >= touch.ts
            else None
        )

    width = max(event.zone_high - event.zone_low, 1e-12)
    in_zone = [row.price for row in touch_rows]
    penetration = (
        min(1.0, (max(in_zone) - min(in_zone)) / width) if in_zone else 0.0
    )
    if event.direction > 0:
        beyond = [row for row in rows if row.price > event.zone_high]
    else:
        beyond = [row for row in rows if row.price < event.zone_low]
    accepted = len(beyond) >= acceptance_confirmation_trades
    rejected = touch is not None and hits["80"].kind is HitKind.TARGET and not accepted

    before_stop: dict[str, bool | None] = {}
    for name, hit in hits.items():
        before_stop[name] = (
            True
            if hit.kind is HitKind.TARGET
            else False
            if hit.kind is HitKind.STOP
            else None
        )
    payload = {
        "event_id": event.event_id,
        "label_start_ts": label_start,
        "label_end_ts": label_end,
        "horizon_end_ts": horizon_end,
        "primary_hit": primary.kind.value,
        "primary_hit_ts": primary.ts,
        "gross_return_bps": gross,
        "censored": censored,
    }
    return EventLabel(
        event_id=event.event_id,
        track=event.track,
        label_start_ts=label_start,
        label_end_ts=label_end,
        horizon_end_ts=horizon_end,
        horizon_censored=censored,
        touch_ts=touch.ts if touch is not None else None,
        time_to_touch_seconds=(
            (touch.ts - event.event_ts).total_seconds() if touch is not None else None
        ),
        touch_censored=touch is None,
        target_80_before_stop=before_stop["80"],
        target_90_before_stop=before_stop["90"],
        target_95_before_stop=before_stop["95"],
        primary_hit=primary.kind.value,
        primary_hit_ts=primary.ts,
        primary_ambiguous=primary.ambiguous,
        mfe_bps=mfe,
        mae_bps=mae,
        gross_return_bps=gross,
        net_return_8bps=gross - round_trip_cost_bps,
        post_touch_return_1m_bps=post_touch[1],
        post_touch_return_5m_bps=post_touch[5],
        post_touch_return_15m_bps=post_touch[15],
        maximum_penetration_fraction=penetration,
        accepted=accepted,
        rejected=rejected,
        label_hash=canonical_hash(payload),
    )


def label_event_arrays(
    event: ProfileEvent,
    *,
    timestamps_us: np.ndarray,
    prices: np.ndarray,
    sequences: np.ndarray,
    horizon: timedelta,
    tape_end_ts: datetime,
    round_trip_cost_bps: float = 8.0,
    acceptance_confirmation_trades: int = 3,
) -> EventLabel | None:
    """Vectorized real-tape equivalent of :func:`label_event`."""
    event_us = int(event.event_ts.timestamp() * 1_000_000)
    horizon_end = event.event_ts + horizon
    horizon_us = int(horizon_end.timestamp() * 1_000_000)
    left = int(np.searchsorted(timestamps_us, event_us, side="right"))
    right = int(np.searchsorted(timestamps_us, horizon_us, side="right"))
    if right <= left:
        return None
    ts = timestamps_us[left:right]
    px = prices[left:right]
    seq = sequences[left:right]

    def first_hit(target: float) -> tuple[str, int | None, bool]:
        target_mask = px >= target if event.direction > 0 else px <= target
        stop_mask = px <= event.stop_price if event.direction > 0 else px >= event.stop_price
        target_idx = np.flatnonzero(target_mask)
        stop_idx = np.flatnonzero(stop_mask)
        ti = int(target_idx[0]) if target_idx.size else None
        si = int(stop_idx[0]) if stop_idx.size else None
        if ti is None and si is None:
            return "none", None, False
        if si is not None and (ti is None or ts[si] <= ts[ti]):
            return "stop", si, ti is not None and ts[si] == ts[ti]
        return "target", ti, False

    hits = {
        name: first_hit(target)
        for name, target in (
            ("80", event.target_80),
            ("90", event.target_90),
            ("95", event.target_95),
        )
    }
    primary_kind, primary_index, ambiguous = hits["90"]
    signed = event.direction * (px / event.entry_price - 1.0) * 10_000.0
    mfe = max(0.0, float(np.max(signed)))
    mae = min(0.0, float(np.min(signed)))
    exit_price = (
        event.target_90
        if primary_kind == "target"
        else event.stop_price
        if primary_kind == "stop"
        else float(px[-1])
    )
    gross = event.direction * (exit_price / event.entry_price - 1.0) * 10_000.0
    touch_indices = np.flatnonzero((px >= event.zone_low) & (px <= event.zone_high))
    touch_index = int(touch_indices[0]) if touch_indices.size else None
    touch_us = int(ts[touch_index]) if touch_index is not None else None
    post_touch: dict[int, float | None] = {}
    for minutes in (1, 5, 15):
        if touch_index is None:
            post_touch[minutes] = None
            continue
        cutoff = touch_us + minutes * 60 * 1_000_000
        idx = int(np.searchsorted(ts, cutoff, side="right")) - 1
        post_touch[minutes] = (
            event.direction * (float(px[idx]) / float(px[touch_index]) - 1.0) * 10_000.0
            if idx >= touch_index
            else None
        )
    if touch_indices.size:
        touched_prices = px[touch_indices]
        width = max(event.zone_high - event.zone_low, 1e-12)
        penetration = min(
            1.0, float(np.max(touched_prices) - np.min(touched_prices)) / width
        )
    else:
        penetration = 0.0
    beyond = px > event.zone_high if event.direction > 0 else px < event.zone_low
    accepted = int(np.count_nonzero(beyond)) >= acceptance_confirmation_trades
    rejected = touch_index is not None and hits["80"][0] == "target" and not accepted
    label_start = datetime.fromtimestamp(int(ts[0]) / 1_000_000, tz=event.event_ts.tzinfo)
    label_end = datetime.fromtimestamp(int(ts[-1]) / 1_000_000, tz=event.event_ts.tzinfo)
    primary_ts = (
        datetime.fromtimestamp(int(ts[primary_index]) / 1_000_000, tz=event.event_ts.tzinfo)
        if primary_index is not None
        else None
    )
    touch_ts = (
        datetime.fromtimestamp(touch_us / 1_000_000, tz=event.event_ts.tzinfo)
        if touch_us is not None
        else None
    )
    payload = {
        "event_id": event.event_id,
        "label_start_ts": label_start,
        "label_end_ts": label_end,
        "horizon_end_ts": horizon_end,
        "primary_hit": primary_kind,
        "primary_hit_ts": primary_ts,
        "gross_return_bps": gross,
        "censored": tape_end_ts < horizon_end,
    }
    return EventLabel(
        event_id=event.event_id,
        track=event.track,
        label_start_ts=label_start,
        label_end_ts=label_end,
        horizon_end_ts=horizon_end,
        horizon_censored=tape_end_ts < horizon_end,
        touch_ts=touch_ts,
        time_to_touch_seconds=(
            (touch_ts - event.event_ts).total_seconds() if touch_ts is not None else None
        ),
        touch_censored=touch_ts is None,
        target_80_before_stop=True if hits["80"][0] == "target" else False if hits["80"][0] == "stop" else None,
        target_90_before_stop=True if hits["90"][0] == "target" else False if hits["90"][0] == "stop" else None,
        target_95_before_stop=True if hits["95"][0] == "target" else False if hits["95"][0] == "stop" else None,
        primary_hit=primary_kind,
        primary_hit_ts=primary_ts,
        primary_ambiguous=ambiguous,
        mfe_bps=mfe,
        mae_bps=mae,
        gross_return_bps=gross,
        net_return_8bps=gross - round_trip_cost_bps,
        post_touch_return_1m_bps=post_touch[1],
        post_touch_return_5m_bps=post_touch[5],
        post_touch_return_15m_bps=post_touch[15],
        maximum_penetration_fraction=penetration,
        accepted=accepted,
        rejected=rejected,
        label_hash=canonical_hash(payload),
    )


def profile_labels_schema() -> dict[str, object]:
    import polars as pl

    return {
        "schema_version": pl.String,
        "contract_version": pl.String,
        "code_version": pl.String,
        "event_id": pl.String,
        "track": pl.String,
        "label_start_ts": pl.Datetime("us", "UTC"),
        "label_end_ts": pl.Datetime("us", "UTC"),
        "horizon_end_ts": pl.Datetime("us", "UTC"),
        "horizon_censored": pl.Boolean,
        "touch_ts": pl.Datetime("us", "UTC"),
        "time_to_touch_seconds": pl.Float64,
        "touch_censored": pl.Boolean,
        "target_80_before_stop": pl.Boolean,
        "target_90_before_stop": pl.Boolean,
        "target_95_before_stop": pl.Boolean,
        "primary_hit": pl.String,
        "primary_hit_ts": pl.Datetime("us", "UTC"),
        "primary_ambiguous": pl.Boolean,
        "mfe_bps": pl.Float64,
        "mae_bps": pl.Float64,
        "gross_return_bps": pl.Float64,
        "net_return_8bps": pl.Float64,
        "post_touch_return_1m_bps": pl.Float64,
        "post_touch_return_5m_bps": pl.Float64,
        "post_touch_return_15m_bps": pl.Float64,
        "maximum_penetration_fraction": pl.Float64,
        "accepted": pl.Boolean,
        "rejected": pl.Boolean,
        "label_hash": pl.String,
    }


def build_profile_labels_frame(labels: Iterable[EventLabel]):
    import polars as pl

    rows = [
        {
            "schema_version": LABEL_SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "code_version": LABEL_CODE_VERSION,
            **{name: getattr(label, name) for name in EventLabel.__dataclass_fields__},
        }
        for label in labels
    ]
    return pl.DataFrame(rows, schema=profile_labels_schema(), strict=True)


__all__ = [
    "EventLabel",
    "LABEL_CODE_VERSION",
    "LABEL_SCHEMA_VERSION",
    "build_profile_labels_frame",
    "label_event",
    "label_event_arrays",
    "profile_labels_schema",
]
