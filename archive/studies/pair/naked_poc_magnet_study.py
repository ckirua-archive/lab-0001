#!/usr/bin/env python3
"""Fixed descriptive naked-POC magnet study on verified 300-aggTrade footprints.

This module deliberately studies level touches, not executions or strategy PnL.  A
POC becomes active only after its footprint completes; later footprint ranges can
retire it.  Matched controls mirror each newly-created POC around that footprint's
close.  May, June, and July 2026 are fixed creation cohorts; April is warmup.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # Works both as ``python -m pair...`` and from the pair directory.
    from .footprint300 import ASSETS, SESSION_NAMES, TICK_SIZES, FootprintSeries, load_footprint_cache
except ImportError:  # pragma: no cover - exercised by the documented CLI form.
    from footprint300 import ASSETS, SESSION_NAMES, TICK_SIZES, FootprintSeries, load_footprint_cache

HORIZONS = (1, 3, 10, 30, 100, 300)
REPORT_MONTHS = (5, 6, 7)
REPORT_YEAR = 2026
ATR_BARS = 48
MIGRATION_BARS = 8
DEFAULT_BOOTSTRAP_REPLICATES = 500
DEFAULT_BOOTSTRAP_SEED = 20260810
JSON_NAME = "naked_poc_magnet_study.json"
MARKDOWN_NAME = "NAKED_POC_MAGNET_STUDY.md"


@dataclass(frozen=True, slots=True)
class NakedPocEvent:
    """One newly-created level and its equal-distance matched control."""

    asset: str
    created_index: int
    created_ts: int
    creation_day: str
    creation_month: str
    price_tick: int
    price: float
    mirror_tick: int
    mirror_price: float
    close: float
    side: str
    distance_bps: float
    atr_units: float | None
    normalized_delta: float | None
    migration_8: float | None
    range_regime: str
    gap_present: bool
    gap_direction: str
    session: str
    touched_index: int | None
    touch_bars: int | None
    mirror_touched_index: int | None
    mirror_touch_bars: int | None
    censored: bool
    mirror_censored: bool
    max_followup: int


@dataclass(slots=True)
class _Draft:
    asset: str
    created_index: int
    created_ts: int
    creation_day: str
    creation_month: str
    price_tick: int
    mirror_tick: int
    close: float
    side: str
    distance_bps: float
    atr_units: float | None
    normalized_delta: float | None
    migration_8: float | None
    range_regime: str
    gap_present: bool
    gap_direction: str
    session: str
    touched_index: int | None = None
    mirror_touched_index: int | None = None


class _FenwickSet:
    """Dynamic set of compressed integer coordinates with range enumeration."""

    def __init__(self, coordinates: Iterable[int]) -> None:
        self.coordinates = sorted(set(coordinates))
        self._index = {value: i for i, value in enumerate(self.coordinates)}
        self._tree = [0] * (len(self.coordinates) + 1)
        self._present = [False] * len(self.coordinates)

    def _add(self, index: int, change: int) -> None:
        cursor = index + 1
        while cursor < len(self._tree):
            self._tree[cursor] += change
            cursor += cursor & -cursor

    def set_present(self, coordinate: int, present: bool) -> None:
        index = self._index[coordinate]
        if self._present[index] == present:
            return
        self._present[index] = present
        self._add(index, 1 if present else -1)

    def _prefix(self, stop: int) -> int:
        total = 0
        cursor = stop
        while cursor:
            total += self._tree[cursor]
            cursor -= cursor & -cursor
        return total

    def _index_of_order(self, order: int) -> int:
        """Return the zero-based coordinate index of one-based active order."""
        index = 0
        step = 1 << (len(self._tree).bit_length() - 1) if self._tree else 0
        while step:
            candidate = index + step
            if candidate < len(self._tree) and self._tree[candidate] < order:
                index = candidate
                order -= self._tree[candidate]
            step >>= 1
        return index

    def present_between(self, low: int, high: int) -> list[int]:
        left = bisect.bisect_left(self.coordinates, low)
        right = bisect.bisect_right(self.coordinates, high)
        first_order = self._prefix(left) + 1
        last_order = self._prefix(right)
        return [self.coordinates[self._index_of_order(order)] for order in range(first_order, last_order + 1)]


def _tick(values: np.ndarray, tick_size: float) -> np.ndarray:
    scaled = np.rint(np.asarray(values, dtype=float) / tick_size)
    if np.any(~np.isfinite(scaled)):
        raise ValueError("price arrays must be finite")
    return scaled.astype(np.int64)


def _calendar_labels(timestamp_ms: int) -> tuple[str, str, int, int]:
    stamp = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
    return stamp.date().isoformat(), f"{stamp.year:04d}-{stamp.month:02d}", stamp.year, stamp.month


def _true_ranges(series: FootprintSeries) -> np.ndarray:
    high = np.asarray(series.high, dtype=float)
    low = np.asarray(series.low, dtype=float)
    close = np.asarray(series.close, dtype=float)
    result = high - low
    if result.size > 1:
        result[1:] = np.maximum.reduce((result[1:], np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    return result


def _rolling_atr(true_range: np.ndarray) -> np.ndarray:
    result = np.full(true_range.size, np.nan, dtype=float)
    if true_range.size < ATR_BARS:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(true_range, dtype=float)))
    result[ATR_BARS - 1 :] = (cumulative[ATR_BARS:] - cumulative[:-ATR_BARS]) / ATR_BARS
    return result


def _gap_direction(series: FootprintSeries, index: int, close: float) -> tuple[bool, str]:
    if int(series.largest_gap_ticks[index]) <= 0:
        return False, "none"
    low = float(series.largest_gap_low[index])
    high = float(series.largest_gap_high[index])
    if not math.isfinite(low) or not math.isfinite(high):
        return False, "none"
    if low > close:
        return True, "above"
    if high < close:
        return True, "below"
    return True, "straddles"


def _make_draft(
    series: FootprintSeries,
    asset: str,
    index: int,
    poc_tick: int,
    close_tick: int,
    atr: np.ndarray,
) -> _Draft:
    tick_size = TICK_SIZES[asset]
    close = float(series.close[index])
    price = poc_tick * tick_size
    distance = abs(price - close)
    day, month, _, _ = _calendar_labels(int(series.end_ts[index]))
    if poc_tick > close_tick:
        side = "above"
    elif poc_tick < close_tick:
        side = "below"
    else:
        side = "at"
    atr_value = float(atr[index])
    atr_units = distance / atr_value if math.isfinite(atr_value) and atr_value > 0.0 else None
    volume = float(series.volume[index])
    delta = float(series.delta[index])
    normalized_delta = delta / volume if math.isfinite(volume) and volume > 0.0 else None
    if index >= MIGRATION_BARS and close > 0.0:
        migration = (price - float(series.poc[index - MIGRATION_BARS])) / close * 10_000.0
    else:
        migration = None
    if not math.isfinite(atr_value) or atr_value <= 0.0:
        range_regime = "unavailable"
    else:
        ratio = (float(series.high[index]) - float(series.low[index])) / atr_value
        range_regime = "low" if ratio < 0.75 else ("normal" if ratio <= 1.5 else "high")
    gap_present, gap_direction = _gap_direction(series, index, close)
    session_id = int(series.session_id[index])
    session = SESSION_NAMES[session_id] if 0 <= session_id < len(SESSION_NAMES) else "Unknown"
    return _Draft(
        asset=asset,
        created_index=index,
        created_ts=int(series.end_ts[index]),
        creation_day=day,
        creation_month=month,
        price_tick=poc_tick,
        mirror_tick=2 * close_tick - poc_tick,
        close=close,
        side=side,
        distance_bps=distance / close * 10_000.0 if close > 0.0 else 0.0,
        atr_units=atr_units,
        normalized_delta=normalized_delta,
        migration_8=migration,
        range_regime=range_regime,
        gap_present=gap_present,
        gap_direction=gap_direction,
        session=session,
    )


def extract_naked_poc_events(series: FootprintSeries, asset: str) -> list[NakedPocEvent]:
    """Extract fixed-cohort events with causal activation, deduplication, and censoring.

    Existing active levels are touched by footprint ``i`` before ``i``'s completed
    POC is considered for creation.  Thus a level retired by ``i`` may be created
    anew after ``i`` completes, while a repeated still-active POC creates nothing.
    Returned events have creation timestamps in May--July 2026; April and any other
    available history still participates in active-level state and feature warmup.
    """
    if asset not in TICK_SIZES:
        raise ValueError(f"unsupported asset: {asset}")
    size = len(series)
    if size == 0:
        return []
    tick_size = TICK_SIZES[asset]
    poc_ticks = _tick(series.poc, tick_size)
    close_ticks = _tick(series.close, tick_size)
    low_ticks = _tick(series.low, tick_size)
    high_ticks = _tick(series.high, tick_size)
    if np.any(low_ticks > high_ticks):
        raise ValueError("footprint lows exceed highs")
    mirror_candidates = 2 * close_ticks - poc_ticks
    poc_set = _FenwickSet(int(value) for value in poc_ticks)
    mirror_set = _FenwickSet(int(value) for value in mirror_candidates)
    active_poc: dict[int, _Draft | None] = {}
    active_mirrors: dict[int, list[_Draft]] = {}
    drafts: list[_Draft] = []
    atr = _rolling_atr(_true_ranges(series))

    for index in range(size):
        low_tick = int(low_ticks[index])
        high_tick = int(high_ticks[index])
        for level_tick in poc_set.present_between(low_tick, high_tick):
            draft = active_poc.pop(level_tick)
            if draft is not None:
                draft.touched_index = index
            poc_set.set_present(level_tick, False)
        for mirror_tick in mirror_set.present_between(low_tick, high_tick):
            for draft in active_mirrors.pop(mirror_tick):
                draft.mirror_touched_index = index
            mirror_set.set_present(mirror_tick, False)

        poc_tick = int(poc_ticks[index])
        if poc_tick in active_poc:
            continue
        _, _, year, month = _calendar_labels(int(series.end_ts[index]))
        if year == REPORT_YEAR and month in REPORT_MONTHS:
            draft = _make_draft(
                series, asset, index, poc_tick, int(close_ticks[index]), atr
            )
            active_poc[poc_tick] = draft
            drafts.append(draft)
            controls = active_mirrors.setdefault(draft.mirror_tick, [])
            controls.append(draft)
            mirror_set.set_present(draft.mirror_tick, True)
        else:
            active_poc[poc_tick] = None
        poc_set.set_present(poc_tick, True)

    last_index = size - 1
    events: list[NakedPocEvent] = []
    for draft in drafts:
        touch_bars = None if draft.touched_index is None else draft.touched_index - draft.created_index
        mirror_touch_bars = None if draft.mirror_touched_index is None else draft.mirror_touched_index - draft.created_index
        max_followup = last_index - draft.created_index
        events.append(
            NakedPocEvent(
                asset=draft.asset,
                created_index=draft.created_index,
                created_ts=draft.created_ts,
                creation_day=draft.creation_day,
                creation_month=draft.creation_month,
                price_tick=draft.price_tick,
                price=draft.price_tick * tick_size,
                mirror_tick=draft.mirror_tick,
                mirror_price=draft.mirror_tick * tick_size,
                close=draft.close,
                side=draft.side,
                distance_bps=draft.distance_bps,
                atr_units=draft.atr_units,
                normalized_delta=draft.normalized_delta,
                migration_8=draft.migration_8,
                range_regime=draft.range_regime,
                gap_present=draft.gap_present,
                gap_direction=draft.gap_direction,
                session=draft.session,
                touched_index=draft.touched_index,
                touch_bars=touch_bars,
                mirror_touched_index=draft.mirror_touched_index,
                mirror_touch_bars=mirror_touch_bars,
                censored=draft.touched_index is None,
                mirror_censored=draft.mirror_touched_index is None,
                max_followup=max_followup,
            )
        )
    return events


def _endpoint(event: NakedPocEvent, mirrored: bool) -> tuple[int, bool]:
    touch = event.mirror_touch_bars if mirrored else event.touch_bars
    return (event.max_followup, False) if touch is None else (touch, True)


def _kaplan_meier(events: Sequence[NakedPocEvent], mirrored: bool) -> tuple[dict[int, float], int | None]:
    event_counts: dict[int, int] = {}
    censor_counts: dict[int, int] = {}
    for event in events:
        time, touched = _endpoint(event, mirrored)
        target = event_counts if touched else censor_counts
        target[time] = target.get(time, 0) + 1
    survival = 1.0
    risk = len(events)
    curve: dict[int, float] = {}
    median: int | None = None
    for time in sorted(set(event_counts) | set(censor_counts)):
        deaths = event_counts.get(time, 0)
        if deaths and risk:
            survival *= 1.0 - deaths / risk
            if median is None and survival <= 0.5:
                median = time
        curve[time] = survival
        risk -= deaths + censor_counts.get(time, 0)
    return curve, median


def _survival_at(curve: Mapping[int, float], horizon: int) -> float:
    survival = 1.0
    for time, value in curve.items():
        if time > horizon:
            break
        survival = value
    return survival


def _endpoint_summary(events: Sequence[NakedPocEvent], mirrored: bool) -> dict[str, Any]:
    curve, km_median = _kaplan_meier(events, mirrored)
    touches = [event.mirror_touch_bars if mirrored else event.touch_bars for event in events]
    observed = sorted(int(value) for value in touches if value is not None)
    endpoint_times = [_endpoint(event, mirrored) for event in events]
    horizons: dict[str, Any] = {}
    for horizon in HORIZONS:
        hit_count = sum(value is not None and value <= horizon for value in touches)
        eligible = sum((value is not None and value <= horizon) or event.max_followup >= horizon for event, value in zip(events, touches))
        censored_before = len(events) - eligible
        survival = _survival_at(curve, horizon)
        horizons[str(horizon)] = {
            "hit_count": hit_count,
            "eligible_denominator": eligible,
            "censored_before_horizon": censored_before,
            "km_at_risk_immediately_before_horizon": sum(
                time >= horizon for time, _ in endpoint_times
            ),
            "complete_case_hit_rate": hit_count / eligible if eligible else None,
            "km_survival_probability": survival if events else None,
            "km_touch_probability": 1.0 - survival if events else None,
        }
    return {
        "created_count": len(events),
        "observed_touch_count": len(observed),
        "right_censored_count": len(events) - len(observed),
        "observed_touch_rate_unadjusted": len(observed) / len(events) if events else None,
        "touched_only_median_bars": float(np.median(observed)) if observed else None,
        "touched_only_median_denominator": len(observed),
        "km_median_touch_bars": km_median,
        "horizons": horizons,
    }


def _matched_observable(event: NakedPocEvent, horizon: int) -> bool:
    """Whether both matched outcomes are known at a fixed horizon."""
    if event.max_followup >= horizon:
        return True
    return (
        event.touch_bars is not None
        and event.touch_bars <= horizon
        and event.mirror_touch_bars is not None
        and event.mirror_touch_bars <= horizon
    )


def _paired_effects(events: Sequence[NakedPocEvent]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    poc_curve, _ = _kaplan_meier(events, False)
    control_curve, _ = _kaplan_meier(events, True)
    for horizon in HORIZONS:
        eligible_events = [
            event for event in events if _matched_observable(event, horizon)
        ]
        both = poc_only = control_only = neither = 0
        for event in eligible_events:
            poc_hit = event.touch_bars is not None and event.touch_bars <= horizon
            control_hit = event.mirror_touch_bars is not None and event.mirror_touch_bars <= horizon
            if poc_hit and control_hit:
                both += 1
            elif poc_hit:
                poc_only += 1
            elif control_hit:
                control_only += 1
            else:
                neither += 1
        poc_probability = 1.0 - _survival_at(poc_curve, horizon) if events else None
        control_probability = 1.0 - _survival_at(control_curve, horizon) if events else None
        result[str(horizon)] = {
            "matched_eligible_denominator": len(eligible_events),
            "both_hit": both,
            "poc_only_hit": poc_only,
            "control_only_hit": control_only,
            "neither_hit": neither,
            "matched_hit_rate_difference": (poc_only - control_only) / len(eligible_events) if eligible_events else None,
            "km_touch_probability_difference": poc_probability - control_probability if poc_probability is not None and control_probability is not None else None,
            "km_touch_probability_ratio": poc_probability / control_probability if poc_probability is not None and control_probability not in (None, 0.0) else None,
        }
    return result


def _bootstrap_by_day(
    events: Sequence[NakedPocEvent], replicates: int, seed: int
) -> dict[str, Any]:
    days = sorted({event.creation_day for event in events})
    output: dict[str, Any] = {
        "cluster_unit": "UTC creation day pooled across assets",
        "cluster_count": len(days),
        "estimand": "matched complete-case hit-rate difference (naked POC minus mirrored control)",
        "point_estimate_path": "paired_effects.<horizon>.matched_hit_rate_difference",
        "requested_replicates": replicates,
        "seed": seed,
        "horizons": {},
    }
    if replicates <= 0 or len(days) < 2:
        output["status"] = "not_computed"
        output["reason"] = "requires at least two day clusters and positive replicates"
        return output
    rng = np.random.default_rng(seed)
    by_day: dict[str, list[NakedPocEvent]] = {day: [] for day in days}
    for event in events:
        by_day[event.creation_day].append(event)
    for horizon in HORIZONS:
        numerators: list[int] = []
        denominators: list[int] = []
        for day in days:
            eligible = [
                event
                for event in by_day[day]
                if _matched_observable(event, horizon)
            ]
            numerators.append(
                sum(
                    (event.touch_bars is not None and event.touch_bars <= horizon)
                    - (
                        event.mirror_touch_bars is not None
                        and event.mirror_touch_bars <= horizon
                    )
                    for event in eligible
                )
            )
            denominators.append(len(eligible))
        samples: list[float] = []
        for _ in range(replicates):
            chosen = rng.integers(0, len(days), size=len(days))
            denominator = sum(denominators[int(index)] for index in chosen)
            if denominator:
                samples.append(sum(numerators[int(index)] for index in chosen) / denominator)
        output["horizons"][str(horizon)] = {
            "successful_replicates": len(samples),
            "matched_hit_rate_difference_standard_error": float(np.std(samples, ddof=1)) if len(samples) > 1 else None,
            "matched_hit_rate_difference_percentile_95_interval": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))] if samples else None,
        }
    output["status"] = "computed"
    return output


def summarize_events(
    events: Sequence[NakedPocEvent], *, bootstrap_replicates: int = 0, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
) -> dict[str, Any]:
    """Summarize POC and matched-control time-to-touch outcomes.

    Horizon rates state their observable denominators. Kaplan--Meier estimates use
    every event until its touch or administrative last-bar censoring. Bootstrap
    intervals estimate uncertainty for the matched complete-case hit-rate difference
    by resampling UTC creation days rather than treating overlapping levels as
    independent observations.
    """
    values = list(events)
    return {
        "event_count": len(values),
        "naked_poc": _endpoint_summary(values, False),
        "mirrored_control": _endpoint_summary(values, True),
        "paired_effects": _paired_effects(values),
        "day_cluster_bootstrap": _bootstrap_by_day(values, bootstrap_replicates, bootstrap_seed),
    }


def _groups(events: Sequence[NakedPocEvent], key: str) -> dict[str, list[NakedPocEvent]]:
    result: dict[str, list[NakedPocEvent]] = {}
    for event in events:
        value = getattr(event, key)
        label = str(value).lower() if isinstance(value, bool) else str(value)
        result.setdefault(label, []).append(event)
    return result


def _descriptive_groups(events: Sequence[NakedPocEvent], key: str) -> dict[str, Any]:
    return {label: summarize_events(group) for label, group in sorted(_groups(events, key).items())}


def _fixed_numeric_bins(
    events: Sequence[NakedPocEvent], key: str, edges: Sequence[float], labels: Sequence[str]
) -> dict[str, Any]:
    bins: dict[str, list[NakedPocEvent]] = {label: [] for label in labels}
    bins["unavailable"] = []
    for event in events:
        value = getattr(event, key)
        if value is None or not math.isfinite(float(value)):
            bins["unavailable"].append(event)
            continue
        index = bisect.bisect_right(edges, float(value))
        bins[labels[index]].append(event)
    return {label: summarize_events(group) for label, group in bins.items() if group}


def _continuous_distribution(events: Sequence[NakedPocEvent], key: str) -> dict[str, Any]:
    values = [float(getattr(event, key)) for event in events if getattr(event, key) is not None and math.isfinite(float(getattr(event, key)))]
    return {
        "finite_denominator": len(values),
        "missing_count": len(events) - len(values),
        "mean": float(np.mean(values)) if values else None,
        "p10": float(np.percentile(values, 10)) if values else None,
        "median": float(np.median(values)) if values else None,
        "p90": float(np.percentile(values, 90)) if values else None,
    }


def analyze_footprints(
    footprints: Mapping[str, FootprintSeries], *, bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED
) -> dict[str, Any]:
    """Build the complete fixed-design descriptive study from footprint features."""
    if set(footprints) != set(ASSETS):
        raise ValueError(f"footprints must contain exactly {ASSETS}")
    events_by_asset = {asset: extract_naked_poc_events(footprints[asset], asset) for asset in ASSETS}
    events = [event for asset in ASSETS for event in events_by_asset[asset]]
    by_month = _groups(events, "creation_month")
    asset_month = {
        f"{asset}:{month}": summarize_events(
            [event for event in events_by_asset[asset] if event.creation_month == month],
            bootstrap_replicates=bootstrap_replicates,
            bootstrap_seed=bootstrap_seed + offset,
        )
        for offset, (asset, month) in enumerate((asset, f"2026-{month:02d}") for asset in ASSETS for month in REPORT_MONTHS)
    }
    study = {
        "schema_version": 2,
        "study": "naked_poc_magnet_descriptive",
        "fixed_design": {
            "assets": list(ASSETS),
            "trades_per_footprint": 300,
            "creation_cohorts_utc": [f"2026-{month:02d}" for month in REPORT_MONTHS],
            "warmup": "April 2026 (earlier available bars also maintain lifecycle state)",
            "horizons_footprint_bars": list(HORIZONS),
            "atr_bars": ATR_BARS,
            "poc_migration_bars": MIGRATION_BARS,
            "control": "same-event price mirrored by equal tick distance around creation-footprint close",
            "range_regime": "creation range / trailing-inclusive 48-bar ATR: low <0.75, normal 0.75--1.5, high >1.5",
            "bootstrap": "UTC creation-day cluster resampling of the matched complete-case hit-rate difference (naked POC minus mirrored control); overlapping levels/events are not asserted independent",
        },
        "denominators": {
            "event": "one newly created exact-tick POC; a repeated still-active POC creates no duplicate",
            "touch": "first strictly later footprint whose low <= level <= high",
            "right_censoring": "untouched at the final available footprint; max_followup is final_index-created_index",
            "horizon_eligible": "touch observed by horizon, or at least horizon bars of followup; earlier untouched censors excluded",
            "touched_only_median": "observed touches only, with its touch-count denominator",
            "km_median": "first bar where Kaplan--Meier survival is <= 0.5; null if not reached",
            "matched_control": "one mirror per created POC with the same creation time and administrative followup",
            "matched_complete_case": "both matched horizon outcomes are known (each touched by the horizon or followed through it); matched_hit_rate_difference is naked POC minus mirror among this shared denominator",
        },
        "overall": summarize_events(events, bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed),
        "breakdowns": {
            "asset": {
                asset: summarize_events(events_by_asset[asset], bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed + 100 + index)
                for index, asset in enumerate(ASSETS)
            },
            "creation_month": {
                month: summarize_events(by_month.get(month, []), bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed + 200 + index)
                for index, month in enumerate(f"2026-{month:02d}" for month in REPORT_MONTHS)
            },
            "asset_month": asset_month,
        },
        "creation_features": {
            "definitions": {
                "distance_bps": "absolute POC-close distance / creation close * 10,000",
                "atr_units": "absolute POC-close distance / trailing-inclusive 48-footprint true-range mean",
                "normalized_delta": "creation (buy_volume-sell_volume) / total volume",
                "migration_8": "creation POC minus POC eight footprints earlier, in creation-close bps",
                "range_regime": "fixed creation range / 48-bar ATR categories",
                "gap_present": "largest_gap_ticks > 0 with finite endpoints",
                "gap_direction": "largest-gap interval above, below, or straddling creation close",
                "session": "footprint300 UTC session label",
                "asset": "BTC or HYPE",
                "side": "POC above, below, or at creation close",
            },
            "continuous_distributions": {
                key: _continuous_distribution(events, key)
                for key in ("distance_bps", "atr_units", "normalized_delta", "migration_8")
            },
            "fixed_numeric_bins": {
                "distance_bps": _fixed_numeric_bins(events, "distance_bps", (1.0, 3.0, 10.0), ("<1", "1-<3", "3-<10", ">=10")),
                "atr_units": _fixed_numeric_bins(events, "atr_units", (0.25, 0.5, 1.0, 2.0), ("<0.25", "0.25-<0.5", "0.5-<1", "1-<2", ">=2")),
                "normalized_delta": _fixed_numeric_bins(events, "normalized_delta", (-0.35, 0.35), ("<-0.35", "-0.35-<0.35", ">=0.35")),
                "migration_8": _fixed_numeric_bins(events, "migration_8", (-5.0, 5.0), ("<-5bps", "-5-<5bps", ">=5bps")),
            },
            "categorical_breakdowns": {
                key: _descriptive_groups(events, key)
                for key in ("asset", "side", "range_regime", "gap_present", "gap_direction", "session")
            },
        },
        "limitations": [
            "Descriptive aggressor-trade footprint research only; it contains no fill, queue, execution, strategy-PnL, or deployability claim.",
            "A footprint range crossing a tick establishes a touch, not ordering within the 300 trades.",
            "Levels and matched events overlap in clock time; event-level binomial independence is not assumed. Day-cluster bootstrap intervals describe uncertainty only for matched complete-case hit-rate differences, not Kaplan--Meier differences.",
            "Matched mirrors are controls for equal creation distance, not proof of a causal POC effect.",
            "May, June, and July are reported independently and are not searched or selected after outcomes.",
        ],
    }
    return study


def _format_probability(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def _summary_table(lines: list[str], title: str, summary: Mapping[str, Any]) -> None:
    lines.extend(
        (
            f"### {title}",
            "",
            "#### Matched complete-case effects",
            "",
            "| Horizon (bars) | Matched complete-case denominator | Matched hit-rate difference (POC − mirror) | Day-cluster bootstrap 95% interval for matched hit-rate difference |",
            "|---:|---:|---:|---:|",
        )
    )
    bootstrap = summary["day_cluster_bootstrap"].get("horizons", {})
    for horizon in HORIZONS:
        key = str(horizon)
        effect = summary["paired_effects"][key]
        interval = bootstrap.get(key, {}).get(
            "matched_hit_rate_difference_percentile_95_interval"
        )
        interval_text = (
            "n/a"
            if interval is None
            else f"[{interval[0]:.1%}, {interval[1]:.1%}]"
        )
        lines.append(
            f"| {horizon} | {effect['matched_eligible_denominator']} | "
            f"{_format_probability(effect['matched_hit_rate_difference'])} | "
            f"{interval_text} |"
        )
    lines.extend(
        (
            "",
            "#### Kaplan–Meier touch estimates (no bootstrap interval)",
            "",
            "| Horizon (bars) | POC KM touch | Mirror KM touch | KM touch difference |",
            "|---:|---:|---:|---:|",
        )
    )
    for horizon in HORIZONS:
        key = str(horizon)
        poc = summary["naked_poc"]["horizons"][key]
        control = summary["mirrored_control"]["horizons"][key]
        effect = summary["paired_effects"][key]
        lines.append(
            f"| {horizon} | {_format_probability(poc['km_touch_probability'])} | "
            f"{_format_probability(control['km_touch_probability'])} | "
            f"{_format_probability(effect['km_touch_probability_difference'])} |"
        )
    poc_endpoint = summary["naked_poc"]
    control_endpoint = summary["mirrored_control"]
    lines.extend(("", f"Created events: **{summary['event_count']}**. Observed POC touches: **{poc_endpoint['observed_touch_count']}**; right-censored: **{poc_endpoint['right_censored_count']}**; KM median: **{poc_endpoint['km_median_touch_bars'] if poc_endpoint['km_median_touch_bars'] is not None else 'not reached'}** bars. Mirror KM median: **{control_endpoint['km_median_touch_bars'] if control_endpoint['km_median_touch_bars'] is not None else 'not reached'}** bars.", ""))


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render the fixed design, denominators, results, and non-execution caveats."""
    lines = [
        "# Naked-POC Magnet Study",
        "",
        "## Scope",
        "",
        "Fixed descriptive BTC/HYPE research on 300-aggTrade footprints. May, June, and July 2026 are pre-specified creation cohorts; April supplies warmup. This is **not** a strategy, fill, queue, PnL, or deployability study.",
        "",
        "## Lifecycle and denominators",
        "",
        "A completed footprint creates one active POC at its exact price tick unless that tick is already active. A strictly later footprint touches it when `low <= level <= high`, then retires it. Mirrored controls use the same creation event and equal tick distance on the other side of the creation close.",
        "",
        "At each horizon, the eligible denominator contains events touched by then plus untouched events with at least that much followup. Earlier untouched end-of-data censors are excluded from the complete-case rate; matched effects use only events for which both outcomes are known. Kaplan–Meier survival uses all events until touch or censoring. Touched-only medians state their observed-touch denominator; KM medians include censoring.",
        "",
        "Overlapping levels and events are not treated as independent confidence evidence. Percentile uncertainty resamples UTC creation days and applies only to the matched complete-case hit-rate difference shown beside it, not the separately displayed Kaplan–Meier difference. Wherever a reported group contains both assets, their same-day events remain in the same cluster.",
        "",
        "## Overall results",
        "",
    ]
    _summary_table(lines, "All fixed cohorts", study["overall"])
    lines.extend(("## Asset breakdown", ""))
    for asset, summary in study["breakdowns"]["asset"].items():
        _summary_table(lines, asset, summary)
    lines.extend(("## Creation-month breakdown", ""))
    for month, summary in study["breakdowns"]["creation_month"].items():
        _summary_table(lines, month, summary)
    lines.extend(("## Creation features", "", "All features are measured when the creation footprint completes: absolute distance in bps and trailing 48-bar ATR units, volume-normalized delta, eight-bar POC migration in bps, fixed range/ATR regime, largest-gap presence and direction, UTC session, asset, and above/below/at side. The JSON contains fixed-bin descriptive breakdowns and finite-value denominators for every continuous feature.", "", "## Interpretation limits", ""))
    lines.extend(f"- {item}" for item in study["limitations"])
    return "\n".join(lines) + "\n"


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", "--cache-path", dest="cache", type=Path, required=True, help="verified derived footprint300 .npz cache")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="directory for the fixed JSON and Markdown reports")
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be nonnegative")
    footprints = load_footprint_cache(args.cache)
    study = analyze_footprints(footprints, bootstrap_replicates=args.bootstrap_replicates, bootstrap_seed=args.bootstrap_seed)
    study["source"] = {"derived_footprint_cache": str(args.cache.expanduser().resolve())}
    document = _json_ready(study)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / JSON_NAME
    markdown_path = args.output_dir / MARKDOWN_NAME
    json_path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(document), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path), "events": document["overall"]["event_count"]}, sort_keys=True, allow_nan=False))
    return 0


__all__ = [
    "HORIZONS",
    "REPORT_MONTHS",
    "NakedPocEvent",
    "extract_naked_poc_events",
    "summarize_events",
    "analyze_footprints",
    "render_markdown",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
