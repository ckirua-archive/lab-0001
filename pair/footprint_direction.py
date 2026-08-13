#!/usr/bin/env python3
"""Causal footprint-flow and aggregate depth-band direction study.

The module consumes verified ``footprint300`` schema-v3 and ``band_depth``
caches.  April is feature warmup, May is the only coefficient-fitting period,
June is validation, and July is held out.  ``bookDepth`` values used here are
aggregate quantities at percentage bands; they are not BBO, L2 queues, or
executable liquidity.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

try:
    from band_depth import (
        BANDS,
        DEFAULT_MAX_STALENESS_MS,
        BandDepthSeries,
        align_depth,
        load_band_depth_cache,
    )
    from footprint300 import (
        ASSETS,
        FEATURE_SCHEMA_VERSION,
        FootprintSeries,
        load_footprint_cache,
    )
except ImportError:  # pragma: no cover - supports package-style imports
    from .band_depth import (
        BANDS,
        DEFAULT_MAX_STALENESS_MS,
        BandDepthSeries,
        align_depth,
        load_band_depth_cache,
    )
    from .footprint300 import (
        ASSETS,
        FEATURE_SCHEMA_VERSION,
        FootprintSeries,
        load_footprint_cache,
    )

HORIZONS = (1, 3, 10)
MODEL_NAMES = ("flow_only", "depth_only", "combined", "flow_matched")
FLOW_FEATURE_NAMES = (
    "normalized_notional_delta",
    "log_trade_speed_relative_median",
    "log_notional_speed_relative_median",
    "mean_trade_size_imbalance",
    "poc_migration_8_normalized",
)
DEPTH_FEATURE_NAMES = (
    "depth_imbalance_0_2pct",
    "depth_imbalance_1pct",
    "depth_imbalance_5pct",
    "log_depth_notional_0_2pct_relative_median",
    "depth_imbalance_0_2pct_change",
    "depth_staleness_seconds",
)
FEATURE_NAMES = MappingProxyType(
    {
        "flow_only": FLOW_FEATURE_NAMES,
        "depth_only": DEPTH_FEATURE_NAMES,
        "combined": FLOW_FEATURE_NAMES + DEPTH_FEATURE_NAMES,
        "flow_matched": FLOW_FEATURE_NAMES,
    }
)
MODEL_SAMPLE_SCOPES = MappingProxyType(
    {
        "flow_only": "all_flow_available_rows",
        "depth_only": "all_depth_available_rows",
        "combined": "combined_flow_and_depth_complete_case_rows",
        "flow_matched": "combined_flow_and_depth_complete_case_rows",
    }
)
ROLLING_WINDOW = 300
POC_MIGRATION_LAG = 8
L2_PENALTY = 1.0
STUDY_SCHEMA_VERSION = 1
OUTPUT_JSON = "footprint_direction_study.json"
OUTPUT_MARKDOWN = "FOOTPRINT_DIRECTION_STUDY.md"

_MONTH_BOUNDS_MS = MappingProxyType(
    {
        "April": (1775001600000, 1777593600000),
        "May": (1777593600000, 1780272000000),
        "June": (1780272000000, 1782864000000),
        "July": (1782864000000, 1785542400000),
    }
)


class DirectionStudyError(ValueError):
    """An input, causal invariant, model, or report violates the study contract."""


def _readonly_vector(value: Any, dtype: Any, name: str) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    if result.ndim != 1:
        raise DirectionStudyError(f"{name} must be one-dimensional")
    result.setflags(write=False)
    return result


def _readonly_matrix(value: Any, dtype: Any, columns: int, name: str) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    if result.ndim != 2 or result.shape[1] != columns:
        raise DirectionStudyError(f"{name} must have shape (n, {columns})")
    result.setflags(write=False)
    return result


def split_for_timestamp(timestamp_ms: int) -> str:
    """Return the fixed UTC study month, or ``Other`` outside April--July 2026."""
    if isinstance(timestamp_ms, (bool, np.bool_)) or not isinstance(
        timestamp_ms, (int, np.integer)
    ):
        raise DirectionStudyError("timestamp_ms must be an integer")
    value = int(timestamp_ms)
    for name, (start, end) in _MONTH_BOUNDS_MS.items():
        if start <= value < end:
            return name
    return "Other"


def _iso_day(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).date().isoformat()


@dataclass(frozen=True, slots=True)
class FeatureRow:
    """Immutable scalar view of one completed footprint and its future targets."""

    asset: str
    index: int
    end_ms: int
    day: str
    split: str
    close: float
    depth_timestamp_ms: int
    normalized_notional_delta: float
    log_trade_speed_relative_median: float
    log_notional_speed_relative_median: float
    mean_trade_size_imbalance: float
    poc_migration_8_normalized: float
    depth_imbalance_0_2pct: float
    depth_imbalance_1pct: float
    depth_imbalance_5pct: float
    log_depth_notional_0_2pct_relative_median: float
    depth_imbalance_0_2pct_change: float
    depth_staleness_seconds: float
    target_end_ms: Mapping[int, int | None]
    forward_close_return_bps: Mapping[int, float | None]
    up_target: Mapping[int, int | None]

    def __post_init__(self) -> None:
        for name in ("target_end_ms", "forward_close_return_bps", "up_target"):
            raw = getattr(self, name)
            if set(raw) != set(HORIZONS):
                raise DirectionStudyError(f"FeatureRow {name} must be keyed by {HORIZONS!r}")
            object.__setattr__(self, name, MappingProxyType(dict(raw)))

    @property
    def completion_ts(self) -> int:
        return self.end_ms

    @property
    def end_ts(self) -> int:
        return self.end_ms

    @property
    def relative_trade_speed(self) -> float:
        value = self.log_trade_speed_relative_median
        return float(math.exp(value)) if math.isfinite(value) else math.nan

    @property
    def relative_notional_speed(self) -> float:
        value = self.log_notional_speed_relative_median
        return float(math.exp(value)) if math.isfinite(value) else math.nan


@dataclass(frozen=True, slots=True)
class CausalFeatureRows:
    """Immutable columnar features and close[i]-to-close[i+h] targets."""

    asset: str
    index: np.ndarray
    end_ms: np.ndarray
    close: np.ndarray
    depth_timestamp_ms: np.ndarray
    flow_features: np.ndarray
    depth_features: np.ndarray
    target_end_ms: np.ndarray
    forward_return_bps: np.ndarray
    up_target: np.ndarray

    def __post_init__(self) -> None:
        if self.asset not in ASSETS:
            raise DirectionStudyError(f"asset must be one of {ASSETS!r}")
        index = _readonly_vector(self.index, np.int64, "index")
        end_ms = _readonly_vector(self.end_ms, np.int64, "end_ms")
        close = _readonly_vector(self.close, np.float64, "close")
        depth_timestamp = _readonly_vector(
            self.depth_timestamp_ms, np.int64, "depth_timestamp_ms"
        )
        flow = _readonly_matrix(
            self.flow_features, np.float64, len(FLOW_FEATURE_NAMES), "flow_features"
        )
        depth = _readonly_matrix(
            self.depth_features, np.float64, len(DEPTH_FEATURE_NAMES), "depth_features"
        )
        target_end = _readonly_matrix(
            self.target_end_ms, np.int64, len(HORIZONS), "target_end_ms"
        )
        returns = _readonly_matrix(
            self.forward_return_bps,
            np.float64,
            len(HORIZONS),
            "forward_return_bps",
        )
        targets = _readonly_matrix(
            self.up_target, np.float64, len(HORIZONS), "up_target"
        )
        length = end_ms.size
        if any(
            value.shape[0] != length
            for value in (index, close, depth_timestamp, flow, depth, target_end, returns, targets)
        ):
            raise DirectionStudyError("CausalFeatureRows arrays have unequal row counts")
        if not np.array_equal(index, np.arange(length, dtype=np.int64)):
            raise DirectionStudyError("feature row indices must be contiguous source indices")
        if length and (np.any(end_ms < 0) or np.any(np.diff(end_ms) <= 0)):
            raise DirectionStudyError("footprint completion timestamps must be strictly increasing")
        if np.any(~np.isfinite(close)) or np.any(close <= 0.0):
            raise DirectionStudyError("close prices must be finite and positive")
        if np.any(depth_timestamp > end_ms):
            raise DirectionStudyError("a feature row contains a future depth timestamp")
        if np.any((depth_timestamp < 0) & (depth_timestamp != -1)):
            raise DirectionStudyError("missing depth timestamps must use -1")
        if np.any(np.isinf(flow)) or np.any(np.isinf(depth)):
            raise DirectionStudyError("features may be finite or missing, never infinite")
        if np.any(np.isinf(returns)) or np.any(np.isinf(targets)):
            raise DirectionStudyError("targets may be finite or unavailable, never infinite")
        if np.any(np.isfinite(targets) & ~np.isin(targets, (0.0, 1.0))):
            raise DirectionStudyError("up targets must be zero, one, or unavailable")
        for column, horizon in enumerate(HORIZONS):
            available = np.arange(length) + horizon < length
            if np.any(target_end[available, column] <= end_ms[available]):
                raise DirectionStudyError(
                    "a target endpoint is not after feature completion"
                )
            if np.any(target_end[~available, column] != -1):
                raise DirectionStudyError("unavailable target timestamps must use -1")
            if np.any(~np.isnan(returns[~available, column])) or np.any(
                ~np.isnan(targets[~available, column])
            ):
                raise DirectionStudyError("unavailable targets must be NaN")
        for name, value in (
            ("index", index),
            ("end_ms", end_ms),
            ("close", close),
            ("depth_timestamp_ms", depth_timestamp),
            ("flow_features", flow),
            ("depth_features", depth),
            ("target_end_ms", target_end),
            ("forward_return_bps", returns),
            ("up_target", targets),
        ):
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return int(self.end_ms.size)

    def __iter__(self) -> Iterator[FeatureRow]:
        for row_index in range(len(self)):
            yield self[row_index]

    def __getitem__(self, row_index: int) -> FeatureRow:
        if isinstance(row_index, (bool, np.bool_)) or not isinstance(
            row_index, (int, np.integer)
        ):
            raise TypeError("CausalFeatureRows indices must be integers")
        position = int(row_index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError("feature row index out of range")
        flow = self.flow_features[position]
        depth = self.depth_features[position]
        target_end = {
            horizon: (
                None
                if int(self.target_end_ms[position, column]) < 0
                else int(self.target_end_ms[position, column])
            )
            for column, horizon in enumerate(HORIZONS)
        }
        returns = {
            horizon: (
                None
                if not math.isfinite(float(self.forward_return_bps[position, column]))
                else float(self.forward_return_bps[position, column])
            )
            for column, horizon in enumerate(HORIZONS)
        }
        targets = {
            horizon: (
                None
                if not math.isfinite(float(self.up_target[position, column]))
                else int(self.up_target[position, column])
            )
            for column, horizon in enumerate(HORIZONS)
        }
        timestamp = int(self.end_ms[position])
        return FeatureRow(
            asset=self.asset,
            index=int(self.index[position]),
            end_ms=timestamp,
            day=_iso_day(timestamp),
            split=split_for_timestamp(timestamp),
            close=float(self.close[position]),
            depth_timestamp_ms=int(self.depth_timestamp_ms[position]),
            normalized_notional_delta=float(flow[0]),
            log_trade_speed_relative_median=float(flow[1]),
            log_notional_speed_relative_median=float(flow[2]),
            mean_trade_size_imbalance=float(flow[3]),
            poc_migration_8_normalized=float(flow[4]),
            depth_imbalance_0_2pct=float(depth[0]),
            depth_imbalance_1pct=float(depth[1]),
            depth_imbalance_5pct=float(depth[2]),
            log_depth_notional_0_2pct_relative_median=float(depth[3]),
            depth_imbalance_0_2pct_change=float(depth[4]),
            depth_staleness_seconds=float(depth[5]),
            target_end_ms=target_end,
            forward_close_return_bps=returns,
            up_target=targets,
        )

    def feature_matrix(self, model_name: str) -> np.ndarray:
        if model_name in ("flow_only", "flow_matched"):
            source = self.flow_features
        elif model_name == "depth_only":
            source = self.depth_features
        elif model_name == "combined":
            source = np.column_stack((self.flow_features, self.depth_features))
        else:
            raise DirectionStudyError(f"unsupported model name: {model_name}")
        result = np.array(source, dtype=np.float64, copy=True, order="C")
        result.setflags(write=False)
        return result


def _strict_prior_rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """Median of exactly ``window`` previous observations, never including i."""
    if window <= 0:
        raise DirectionStudyError("rolling window must be positive")
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 1:
        raise DirectionStudyError("rolling median input must be one-dimensional")
    result = np.full(source.size, np.nan, dtype=np.float64)
    ordered: list[float] = []
    invalid = 0
    for index, current in enumerate(source):
        if index >= window:
            if invalid == 0:
                middle = window // 2
                result[index] = (
                    ordered[middle]
                    if window % 2
                    else (ordered[middle - 1] + ordered[middle]) / 2.0
                )
            outgoing = float(source[index - window])
            if math.isfinite(outgoing):
                position = bisect_left(ordered, outgoing)
                if position == len(ordered) or ordered[position] != outgoing:
                    raise DirectionStudyError("rolling median state is inconsistent")
                ordered.pop(position)
            else:
                invalid -= 1
        value = float(current)
        if math.isfinite(value):
            insort(ordered, value)
        else:
            invalid += 1
    return result


def _strict_prior_range(high: np.ndarray, low: np.ndarray, window: int) -> np.ndarray:
    """Previous-window high minus low using monotone queues."""
    highs = np.asarray(high, dtype=np.float64)
    lows = np.asarray(low, dtype=np.float64)
    if highs.ndim != 1 or lows.shape != highs.shape or window <= 0:
        raise DirectionStudyError("rolling range inputs are invalid")
    result = np.full(highs.size, np.nan, dtype=np.float64)
    maximum: deque[int] = deque()
    minimum: deque[int] = deque()
    for index in range(highs.size):
        first = index - window
        while maximum and maximum[0] < first:
            maximum.popleft()
        while minimum and minimum[0] < first:
            minimum.popleft()
        if index >= window:
            result[index] = highs[maximum[0]] - lows[minimum[0]]
        while maximum and highs[maximum[-1]] <= highs[index]:
            maximum.pop()
        maximum.append(index)
        while minimum and lows[minimum[-1]] >= lows[index]:
            minimum.pop()
        minimum.append(index)
    return result


def _depth_snapshot_features(series: BandDepthSeries) -> np.ndarray:
    count = len(series)
    features = np.full((count, len(DEPTH_FEATURE_NAMES) - 1), np.nan, dtype=np.float64)
    indices = tuple(BANDS.index(band) for band in (0.2, 1.0, 5.0))
    for output_column, source_column in enumerate(indices):
        denominator = series.bid_depth[:, source_column] + series.ask_depth[:, source_column]
        valid = np.isfinite(denominator) & (denominator > 0.0)
        np.divide(
            series.bid_depth[:, source_column] - series.ask_depth[:, source_column],
            denominator,
            out=features[:, output_column],
            where=valid,
        )
    near = indices[0]
    near_notional = series.bid_notional[:, near] + series.ask_notional[:, near]
    prior_median = _strict_prior_rolling_median(near_notional, ROLLING_WINDOW)
    valid_log = (
        np.isfinite(near_notional)
        & (near_notional > 0.0)
        & np.isfinite(prior_median)
        & (prior_median > 0.0)
    )
    features[valid_log, 3] = np.log(near_notional[valid_log] / prior_median[valid_log])
    if count > 1:
        current = features[1:, 0]
        previous = features[:-1, 0]
        valid_change = np.isfinite(current) & np.isfinite(previous)
        features[1:, 4][valid_change] = current[valid_change] - previous[valid_change]
    return features


def build_causal_feature_rows(
    asset: str,
    footprints: FootprintSeries,
    depth: BandDepthSeries,
    *,
    max_depth_staleness_ms: int = DEFAULT_MAX_STALENESS_MS,
) -> CausalFeatureRows:
    """Build features known at close[i] and returns through close[i+h].

    Every trailing reference excludes i.  Each forward return interval starts
    at close[i] and its endpoint is strictly after i at close[i+h].  The latest
    depth snapshot may have a timestamp equal to footprint completion, but
    never greater.  Stale or incomplete required depth remains missing and is
    excluded by depth-scoped models.
    """
    if asset not in ASSETS:
        raise DirectionStudyError(f"asset must be one of {ASSETS!r}")
    if not isinstance(footprints, FootprintSeries):
        raise TypeError("footprints must be a FootprintSeries")
    if not isinstance(depth, BandDepthSeries):
        raise TypeError("depth must be a BandDepthSeries")
    if isinstance(max_depth_staleness_ms, (bool, np.bool_)) or not isinstance(
        max_depth_staleness_ms, (int, np.integer)
    ):
        raise DirectionStudyError("max_depth_staleness_ms must be a nonnegative integer")
    max_staleness = int(max_depth_staleness_ms)
    if max_staleness < 0:
        raise DirectionStudyError("max_depth_staleness_ms must be a nonnegative integer")
    count = len(footprints)
    end_ms = np.asarray(footprints.end_ms, dtype=np.int64)
    if count and np.any(np.diff(end_ms) <= 0):
        raise DirectionStudyError("footprint completion timestamps must be strictly increasing")
    required_price_arrays = (footprints.close, footprints.high, footprints.low, footprints.poc)
    if any(np.any(~np.isfinite(values)) for values in required_price_arrays):
        raise DirectionStudyError("close/high/low/POC must be finite")
    if np.any(footprints.close <= 0.0) or np.any(footprints.high < footprints.low):
        raise DirectionStudyError("footprint prices or ranges are invalid")
    if np.any(~np.isfinite(footprints.notional)) or np.any(footprints.notional <= 0.0):
        raise DirectionStudyError("footprint notional must be finite and positive")

    flow = np.full((count, len(FLOW_FEATURE_NAMES)), np.nan, dtype=np.float64)
    flow[:, 0] = footprints.notional_delta / footprints.notional
    trade_median = _strict_prior_rolling_median(
        footprints.trades_per_second, ROLLING_WINDOW
    )
    notional_median = _strict_prior_rolling_median(
        footprints.notional_per_second, ROLLING_WINDOW
    )
    valid_trade = (
        (footprints.trades_per_second > 0.0)
        & np.isfinite(trade_median)
        & (trade_median > 0.0)
    )
    flow[valid_trade, 1] = np.log(
        footprints.trades_per_second[valid_trade] / trade_median[valid_trade]
    )
    valid_notional = (
        (footprints.notional_per_second > 0.0)
        & np.isfinite(notional_median)
        & (notional_median > 0.0)
    )
    flow[valid_notional, 2] = np.log(
        footprints.notional_per_second[valid_notional] / notional_median[valid_notional]
    )
    buy_mean = np.where(footprints.buy_count > 0, footprints.mean_buy_size, 0.0)
    sell_mean = np.where(footprints.sell_count > 0, footprints.mean_sell_size, 0.0)
    size_denominator = buy_mean + sell_mean
    valid_size = np.isfinite(size_denominator) & (size_denominator > 0.0)
    np.divide(
        buy_mean - sell_mean,
        size_denominator,
        out=flow[:, 3],
        where=valid_size,
    )
    prior_range = _strict_prior_range(footprints.high, footprints.low, ROLLING_WINDOW)
    migration_valid = np.arange(count) >= max(ROLLING_WINDOW, POC_MIGRATION_LAG)
    migration_valid &= np.isfinite(prior_range) & (prior_range > 0.0)
    positions = np.flatnonzero(migration_valid)
    flow[positions, 4] = (
        footprints.poc[positions] - footprints.poc[positions - POC_MIGRATION_LAG]
    ) / prior_range[positions]

    aligned = align_depth(depth, end_ms, max_staleness_ms=max_staleness)
    snapshot_features = _depth_snapshot_features(depth)
    source_index = np.searchsorted(depth.timestamp_ms, end_ms, side="right") - 1
    depth_features = np.full((count, len(DEPTH_FEATURE_NAMES)), np.nan, dtype=np.float64)
    valid_depth = aligned.valid & (source_index >= 0)
    if np.any(valid_depth):
        depth_features[valid_depth, :5] = snapshot_features[source_index[valid_depth]]
        depth_features[valid_depth, 5] = aligned.staleness_ms[valid_depth] / 1000.0
    depth_timestamp_ms = np.where(valid_depth, aligned.timestamp_ms, -1)
    if np.any(depth_timestamp_ms > end_ms):
        raise DirectionStudyError("depth alignment used a future snapshot")

    target_end_ms = np.full((count, len(HORIZONS)), -1, dtype=np.int64)
    forward_return_bps = np.full((count, len(HORIZONS)), np.nan, dtype=np.float64)
    up_target = np.full((count, len(HORIZONS)), np.nan, dtype=np.float64)
    close = np.asarray(footprints.close, dtype=np.float64)
    for column, horizon in enumerate(HORIZONS):
        available = count - horizon
        if available <= 0:
            continue
        target_end_ms[:available, column] = end_ms[horizon:]
        returns = (close[horizon:] / close[:available] - 1.0) * 10_000.0
        if np.any(~np.isfinite(returns)):
            raise DirectionStudyError("forward close return is not finite")
        forward_return_bps[:available, column] = returns
        up_target[:available, column] = (returns > 0.0).astype(np.float64)
    return CausalFeatureRows(
        asset=asset,
        index=np.arange(count, dtype=np.int64),
        end_ms=end_ms,
        close=close,
        depth_timestamp_ms=depth_timestamp_ms,
        flow_features=flow,
        depth_features=depth_features,
        target_end_ms=target_end_ms,
        forward_return_bps=forward_return_bps,
        up_target=up_target,
    )


def build_feature_rows(
    footprints_by_asset: Mapping[str, FootprintSeries],
    depth_by_asset: Mapping[str, BandDepthSeries],
    *,
    max_depth_staleness_ms: int = DEFAULT_MAX_STALENESS_MS,
) -> dict[str, CausalFeatureRows]:
    """Build causal feature rows for exactly BTC and HYPE."""
    if not isinstance(footprints_by_asset, Mapping) or set(footprints_by_asset) != set(ASSETS):
        raise DirectionStudyError(f"footprints_by_asset must contain exactly {ASSETS!r}")
    if not isinstance(depth_by_asset, Mapping) or set(depth_by_asset) != set(ASSETS):
        raise DirectionStudyError(f"depth_by_asset must contain exactly {ASSETS!r}")
    return {
        asset: build_causal_feature_rows(
            asset,
            footprints_by_asset[asset],
            depth_by_asset[asset],
            max_depth_staleness_ms=max_depth_staleness_ms,
        )
        for asset in ASSETS
    }


@dataclass(frozen=True, slots=True)
class DesignMatrix:
    asset: str
    horizon: int
    model_name: str
    split: str
    feature_names: tuple[str, ...]
    row_indices: np.ndarray
    x: np.ndarray
    y: np.ndarray
    forward_return_bps: np.ndarray

    def __post_init__(self) -> None:
        if self.asset not in ASSETS or self.horizon not in HORIZONS:
            raise DirectionStudyError("design matrix asset or horizon is unsupported")
        if self.model_name not in MODEL_NAMES or self.split not in ("May", "June", "July"):
            raise DirectionStudyError("design matrix model or split is unsupported")
        names = tuple(self.feature_names)
        if names != FEATURE_NAMES[self.model_name]:
            raise DirectionStudyError("design matrix feature names do not match model")
        rows = _readonly_vector(self.row_indices, np.int64, "row_indices")
        x = _readonly_matrix(self.x, np.float64, len(names), "x")
        y = _readonly_vector(self.y, np.float64, "y")
        returns = _readonly_vector(
            self.forward_return_bps, np.float64, "forward_return_bps"
        )
        if x.shape[0] != rows.size or y.size != rows.size or returns.size != rows.size:
            raise DirectionStudyError("design matrix arrays have unequal row counts")
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)) or np.any(~np.isfinite(returns)):
            raise DirectionStudyError("design matrix values must be finite")
        if np.any(~np.isin(y, (0.0, 1.0))):
            raise DirectionStudyError("design matrix targets must be binary")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "row_indices", rows)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "forward_return_bps", returns)

    def __len__(self) -> int:
        return int(self.y.size)


def _split_mask(timestamps_ms: np.ndarray, split: str) -> np.ndarray:
    if split not in ("May", "June", "July"):
        raise DirectionStudyError("split must be May, June, or July")
    start, end = _MONTH_BOUNDS_MS[split]
    return (timestamps_ms >= start) & (timestamps_ms < end)


def build_causal_matrix(
    rows: CausalFeatureRows,
    horizon: int,
    model_name: str,
    split: str,
) -> DesignMatrix:
    """Select complete rows whose feature and target endpoints are in one fixed split.

    ``flow_matched`` exposes only flow columns but takes its eligibility mask
    from ``combined``, making their row indices and targets exactly identical.
    """
    if not isinstance(rows, CausalFeatureRows):
        raise TypeError("rows must be CausalFeatureRows")
    if horizon not in HORIZONS:
        raise DirectionStudyError(f"horizon must be one of {HORIZONS!r}")
    if model_name not in MODEL_NAMES:
        raise DirectionStudyError(f"model_name must be one of {MODEL_NAMES!r}")
    column = HORIZONS.index(horizon)
    source = rows.feature_matrix(model_name)
    completeness_source = (
        rows.feature_matrix("combined") if model_name == "flow_matched" else source
    )
    feature_month = _split_mask(rows.end_ms, split)
    target_month = _split_mask(rows.target_end_ms[:, column], split)
    complete = np.all(np.isfinite(completeness_source), axis=1)
    target_complete = np.isfinite(rows.up_target[:, column]) & np.isfinite(
        rows.forward_return_bps[:, column]
    )
    eligible = feature_month & target_month & complete & target_complete
    positions = np.flatnonzero(eligible)
    if positions.size and np.any(rows.target_end_ms[positions, column] <= rows.end_ms[positions]):
        raise DirectionStudyError(
            "matrix includes a target endpoint at or before feature completion"
        )
    return DesignMatrix(
        asset=rows.asset,
        horizon=horizon,
        model_name=model_name,
        split=split,
        feature_names=FEATURE_NAMES[model_name],
        row_indices=positions,
        x=source[positions],
        y=rows.up_target[positions, column],
        forward_return_bps=rows.forward_return_bps[positions, column],
    )


@dataclass(frozen=True, slots=True)
class FrozenTransform:
    feature_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    fitted_split: str = "May"

    def __post_init__(self) -> None:
        names = tuple(self.feature_names)
        if not names or len(set(names)) != len(names):
            raise DirectionStudyError("transform feature names must be unique and nonempty")
        arrays = {}
        for name in ("lower", "upper", "mean", "scale"):
            arrays[name] = _readonly_vector(getattr(self, name), np.float64, name)
            if arrays[name].size != len(names) or np.any(~np.isfinite(arrays[name])):
                raise DirectionStudyError("transform dimensions and values must be finite")
        if np.any(arrays["lower"] > arrays["upper"]) or np.any(arrays["scale"] <= 0.0):
            raise DirectionStudyError("transform bounds or scales are invalid")
        if self.fitted_split != "May":
            raise DirectionStudyError("feature transforms may only be fitted on May")
        object.__setattr__(self, "feature_names", names)
        for name, value in arrays.items():
            object.__setattr__(self, name, value)


def fit_may_transform(matrix: DesignMatrix) -> FrozenTransform:
    """Fit May-only 1/99 winsorization and population mean/std scaling."""
    if not isinstance(matrix, DesignMatrix) or matrix.split != "May":
        raise DirectionStudyError("feature transform must be fitted from a May DesignMatrix")
    if len(matrix) == 0:
        raise DirectionStudyError("cannot fit feature transform on an empty May matrix")
    lower = np.quantile(matrix.x, 0.01, axis=0, method="linear")
    upper = np.quantile(matrix.x, 0.99, axis=0, method="linear")
    clipped = np.clip(matrix.x, lower, upper)
    mean = np.mean(clipped, axis=0)
    observed_scale = np.std(clipped, axis=0, ddof=0)
    scale = np.where(observed_scale > np.finfo(np.float64).eps, observed_scale, 1.0)
    return FrozenTransform(matrix.feature_names, lower, upper, mean, scale)


def transform_features(transform: FrozenTransform, x: Any) -> np.ndarray:
    """Apply a frozen May transform without modifying caller-owned data."""
    if not isinstance(transform, FrozenTransform):
        raise TypeError("transform must be FrozenTransform")
    values = np.asarray(x, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != len(transform.feature_names):
        raise DirectionStudyError("feature dimensions do not match frozen transform")
    if np.any(~np.isfinite(values)):
        raise DirectionStudyError("features passed to transform must be finite")
    result = (np.clip(values, transform.lower, transform.upper) - transform.mean) / transform.scale
    if np.any(~np.isfinite(result)):
        raise DirectionStudyError("transformed features are not finite")
    result = np.array(result, dtype=np.float64, copy=True, order="C")
    result.setflags(write=False)
    return result


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponential = np.exp(logits[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    lower = np.nextafter(0.0, 1.0)
    upper = np.nextafter(1.0, 0.0)
    return np.clip(result, lower, upper)


def fit_l2_logistic(
    x: Any,
    y: Any,
    *,
    l2: float = L2_PENALTY,
    tolerance: float = 1e-10,
    max_iterations: int = 100,
) -> tuple[np.ndarray, int]:
    """Fit deterministic intercept-plus-L2 logistic coefficients by Newton steps."""
    features = np.asarray(x, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if features.ndim != 2 or target.ndim != 1 or features.shape[0] != target.size:
        raise DirectionStudyError("logistic feature and target dimensions are invalid")
    if not target.size or np.any(~np.isfinite(features)) or np.any(~np.isfinite(target)):
        raise DirectionStudyError("logistic inputs must be nonempty and finite")
    if np.any(~np.isin(target, (0.0, 1.0))) or np.unique(target).size != 2:
        raise DirectionStudyError("logistic training requires both binary target classes")
    if not math.isfinite(float(l2)) or float(l2) <= 0.0:
        raise DirectionStudyError("l2 must be finite and positive")
    if not math.isfinite(float(tolerance)) or tolerance <= 0.0:
        raise DirectionStudyError("tolerance must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations <= 0:
        raise DirectionStudyError("max_iterations must be a positive integer")
    design = np.column_stack((np.ones(target.size, dtype=np.float64), features))
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.full(design.shape[1], float(l2), dtype=np.float64)
    penalty[0] = 0.0

    def objective(beta: np.ndarray) -> float:
        logits = design @ beta
        return float(
            np.sum(np.logaddexp(0.0, logits) - target * logits)
            + 0.5 * np.dot(penalty * beta, beta)
        )

    current_objective = objective(coefficients)
    for iteration in range(1, int(max_iterations) + 1):
        logits = design @ coefficients
        probabilities = _sigmoid(logits)
        gradient = design.T @ (probabilities - target) + penalty * coefficients
        weights = probabilities * (1.0 - probabilities)
        hessian = (design.T * weights) @ design
        hessian.flat[:: hessian.shape[0] + 1] += penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise DirectionStudyError("logistic Newton Hessian is singular") from exc
        if np.any(~np.isfinite(step)):
            raise DirectionStudyError("logistic Newton step is not finite")
        multiplier = 1.0
        accepted = False
        candidate = coefficients
        candidate_objective = current_objective
        for _ in range(60):
            trial = coefficients - multiplier * step
            trial_objective = objective(trial)
            if math.isfinite(trial_objective) and trial_objective <= current_objective:
                candidate = trial
                candidate_objective = trial_objective
                accepted = True
                break
            multiplier *= 0.5
        if not accepted:
            raise DirectionStudyError("logistic Newton line search did not converge")
        effective_step = candidate - coefficients
        coefficients = candidate
        current_objective = candidate_objective
        if np.max(np.abs(effective_step)) <= tolerance * (
            1.0 + np.max(np.abs(coefficients))
        ):
            result = np.array(coefficients, dtype=np.float64, copy=True)
            result.setflags(write=False)
            return result, iteration
    raise DirectionStudyError(
        f"logistic Newton solver did not converge within {max_iterations} iterations"
    )


@dataclass(frozen=True, slots=True)
class FrozenLogisticModel:
    asset: str
    horizon: int
    model_name: str
    feature_names: tuple[str, ...]
    transform: FrozenTransform
    coefficients: np.ndarray
    l2: float
    training_count: int
    iterations: int
    training_split: str = "May"
    converged: bool = True

    def __post_init__(self) -> None:
        if self.asset not in ASSETS or self.horizon not in HORIZONS:
            raise DirectionStudyError("frozen model asset or horizon is unsupported")
        if self.model_name not in MODEL_NAMES:
            raise DirectionStudyError("frozen model name is unsupported")
        names = tuple(self.feature_names)
        if names != FEATURE_NAMES[self.model_name] or names != self.transform.feature_names:
            raise DirectionStudyError("frozen model feature names are inconsistent")
        coefficients = _readonly_vector(self.coefficients, np.float64, "coefficients")
        if coefficients.size != len(names) + 1 or np.any(~np.isfinite(coefficients)):
            raise DirectionStudyError("frozen coefficients have invalid dimensions or values")
        if self.training_split != "May" or self.transform.fitted_split != "May":
            raise DirectionStudyError("model state may only be fitted on May")
        if self.l2 != L2_PENALTY or not self.converged:
            raise DirectionStudyError("model must use fixed L2=1 and a converged solver")
        if self.training_count <= 0 or self.iterations <= 0:
            raise DirectionStudyError("model training count and iterations must be positive")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "coefficients", coefficients)


def fit_fixed_logistic(matrix: DesignMatrix) -> FrozenLogisticModel:
    """Fit one immutable model from May only, with fixed L2 equal to one."""
    if not isinstance(matrix, DesignMatrix) or matrix.split != "May":
        raise DirectionStudyError("fixed model coefficients may only be fitted from May")
    transform = fit_may_transform(matrix)
    transformed = transform_features(transform, matrix.x)
    coefficients, iterations = fit_l2_logistic(
        transformed, matrix.y, l2=L2_PENALTY
    )
    return FrozenLogisticModel(
        asset=matrix.asset,
        horizon=matrix.horizon,
        model_name=matrix.model_name,
        feature_names=matrix.feature_names,
        transform=transform,
        coefficients=coefficients,
        l2=L2_PENALTY,
        training_count=len(matrix),
        iterations=iterations,
    )


def predict_probabilities(model: FrozenLogisticModel, x: Any) -> np.ndarray:
    """Predict probabilities from raw features using a frozen May model."""
    if not isinstance(model, FrozenLogisticModel):
        raise TypeError("model must be FrozenLogisticModel")
    transformed = transform_features(model.transform, x)
    logits = model.coefficients[0] + transformed @ model.coefficients[1:]
    probabilities = _sigmoid(logits)
    if probabilities.ndim != 1 or np.any(~np.isfinite(probabilities)):
        raise DirectionStudyError("predicted probabilities are invalid")
    result = np.array(probabilities, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def predict_rows(model: FrozenLogisticModel, rows: CausalFeatureRows) -> np.ndarray:
    """Score causally valid rows in the model's declared sample scope."""
    if not isinstance(rows, CausalFeatureRows) or rows.asset != model.asset:
        raise DirectionStudyError("rows must match the frozen model asset")
    source = rows.feature_matrix(model.model_name)
    completeness_source = (
        rows.feature_matrix("combined")
        if model.model_name == "flow_matched"
        else source
    )
    valid = np.all(np.isfinite(completeness_source), axis=1)
    result = np.full(len(rows), np.nan, dtype=np.float64)
    if np.any(valid):
        result[valid] = predict_probabilities(model, source[valid])
    result.setflags(write=False)
    return result


def predict_feature_row(model: FrozenLogisticModel, row: FeatureRow) -> float | None:
    """Score one scalar row when it is complete in the model's sample scope."""
    if not isinstance(row, FeatureRow) or row.asset != model.asset:
        raise DirectionStudyError("feature row must match the frozen model asset")
    required_names = (
        FEATURE_NAMES["combined"]
        if model.model_name == "flow_matched"
        else model.feature_names
    )
    if any(not math.isfinite(float(getattr(row, name))) for name in required_names):
        return None
    values = np.array(
        [float(getattr(row, name)) for name in model.feature_names], dtype=np.float64
    )
    return float(predict_probabilities(model, values)[0])


def roc_auc_with_ties(y_true: Any, probabilities: Any) -> float | None:
    """Exact empirical ROC AUC via grouped ranks with average handling of ties."""
    target = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(probabilities, dtype=np.float64)
    if target.ndim != 1 or score.ndim != 1 or target.size != score.size or not target.size:
        raise DirectionStudyError("AUC inputs must be nonempty equal-length vectors")
    if np.any(~np.isfinite(target)) or np.any(~np.isfinite(score)):
        raise DirectionStudyError("AUC inputs must be finite")
    if np.any(~np.isin(target, (0.0, 1.0))):
        raise DirectionStudyError("AUC targets must be binary")
    positives = int(np.sum(target))
    negatives = target.size - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    ranks = np.empty(target.size, dtype=np.float64)
    start = 0
    while start < target.size:
        end = start + 1
        while end < target.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    positive_rank_sum = float(np.sum(ranks[target == 1.0]))
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def calculate_metrics(
    y_true: Any, probabilities: Any, forward_return_bps: Any
) -> dict[str, Any]:
    """Calculate the fixed classification and signed-return diagnostics."""
    target = np.asarray(y_true, dtype=np.float64)
    score = np.asarray(probabilities, dtype=np.float64)
    returns = np.asarray(forward_return_bps, dtype=np.float64)
    if (
        target.ndim != 1
        or score.ndim != 1
        or returns.ndim != 1
        or target.size != score.size
        or score.size != returns.size
    ):
        raise DirectionStudyError("metric inputs must be equal-length vectors")
    if not target.size:
        return {
            "count": 0,
            "up_base_rate": None,
            "accuracy_at_0_5": None,
            "roc_auc_with_ties": None,
            "log_loss": None,
            "brier_score": None,
            "mean_signed_forward_bps_by_predicted_probability_quintile": [
                None, None, None, None, None
            ],
            "predicted_probability_quintiles": [
                {"quintile": value, "count": 0, "mean_signed_forward_bps": None}
                for value in range(1, 6)
            ],
        }
    if (
        np.any(~np.isfinite(target))
        or np.any(~np.isfinite(score))
        or np.any(~np.isfinite(returns))
        or np.any(~np.isin(target, (0.0, 1.0)))
        or np.any((score < 0.0) | (score > 1.0))
    ):
        raise DirectionStudyError("metric targets, probabilities, and returns are invalid")
    safe_score = np.clip(
        score, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)
    )
    log_loss = -float(
        np.mean(target * np.log(safe_score) + (1.0 - target) * np.log1p(-safe_score))
    )
    order = np.argsort(score, kind="mergesort")
    groups = np.array_split(order, 5)
    means: list[float | None] = []
    details: list[dict[str, Any]] = []
    for quintile, group in enumerate(groups, start=1):
        mean = None if group.size == 0 else float(np.mean(returns[group]))
        means.append(mean)
        detail: dict[str, Any] = {
            "quintile": quintile,
            "count": int(group.size),
            "mean_signed_forward_bps": mean,
        }
        if group.size:
            detail["minimum_probability"] = float(np.min(score[group]))
            detail["maximum_probability"] = float(np.max(score[group]))
        details.append(detail)
    return {
        "count": int(target.size),
        "up_base_rate": float(np.mean(target)),
        "accuracy_at_0_5": float(np.mean((score >= 0.5) == target)),
        "roc_auc_with_ties": roc_auc_with_ties(target, score),
        "log_loss": log_loss,
        "brier_score": float(np.mean((score - target) ** 2)),
        "mean_signed_forward_bps_by_predicted_probability_quintile": means,
        "predicted_probability_quintiles": details,
    }


def model_document(model: FrozenLogisticModel) -> dict[str, Any]:
    """Serialize one frozen May model and its transform as strict-JSON values."""
    if not isinstance(model, FrozenLogisticModel):
        raise TypeError("model must be FrozenLogisticModel")
    return {
        "model": model.model_name,
        "sample_scope": MODEL_SAMPLE_SCOPES[model.model_name],
        "training_split": model.training_split,
        "training_count": model.training_count,
        "feature_names": list(model.feature_names),
        "winsor_lower_1_percent": model.transform.lower.tolist(),
        "winsor_upper_99_percent": model.transform.upper.tolist(),
        "standardization_mean": model.transform.mean.tolist(),
        "standardization_scale": model.transform.scale.tolist(),
        "intercept": float(model.coefficients[0]),
        "coefficients": {
            name: float(value)
            for name, value in zip(model.feature_names, model.coefficients[1:])
        },
        "l2_penalty": model.l2,
        "solver": "deterministic_newton",
        "solver_iterations": model.iterations,
        "converged": model.converged,
    }


def _validate_study_calendar(rows_by_asset: Mapping[str, CausalFeatureRows]) -> None:
    if not isinstance(rows_by_asset, Mapping) or set(rows_by_asset) != set(ASSETS):
        raise DirectionStudyError(f"rows_by_asset must contain exactly {ASSETS!r}")
    april_start = _MONTH_BOUNDS_MS["April"][0]
    july_end = _MONTH_BOUNDS_MS["July"][1]
    for asset in ASSETS:
        rows = rows_by_asset[asset]
        if not isinstance(rows, CausalFeatureRows) or rows.asset != asset or len(rows) == 0:
            raise DirectionStudyError(f"{asset} feature rows are missing or substituted")
        if rows.end_ms[0] < april_start or rows.end_ms[-1] >= july_end:
            raise DirectionStudyError("study inputs must be bounded to April--July 2026 UTC")
        for split in ("April", "May", "June", "July"):
            start, end = _MONTH_BOUNDS_MS[split]
            if not np.any((rows.end_ms >= start) & (rows.end_ms < end)):
                raise DirectionStudyError(f"{asset} has no {split} rows")


def assemble_direction_study(
    rows_by_asset: Mapping[str, CausalFeatureRows],
    *,
    max_depth_staleness_ms: int = DEFAULT_MAX_STALENESS_MS,
) -> dict[str, Any]:
    """Fit every predeclared May model and report June and July separately."""
    _validate_study_calendar(rows_by_asset)
    records: list[dict[str, Any]] = []
    for asset in ASSETS:
        rows = rows_by_asset[asset]
        for horizon in HORIZONS:
            for model_name in MODEL_NAMES:
                may = build_causal_matrix(rows, horizon, model_name, "May")
                model = fit_fixed_logistic(may)
                evaluations: dict[str, Any] = {}
                for split in ("June", "July"):
                    matrix = build_causal_matrix(rows, horizon, model_name, split)
                    probabilities = predict_probabilities(model, matrix.x)
                    evaluations[split] = calculate_metrics(
                        matrix.y, probabilities, matrix.forward_return_bps
                    )
                records.append(
                    {
                        "asset": asset,
                        "horizon_footprints": horizon,
                        "model": model_name,
                        "sample_scope": MODEL_SAMPLE_SCOPES[model_name],
                        "may_frozen_model": model_document(model),
                        "June": evaluations["June"],
                        "July": evaluations["July"],
                    }
                )
    return {
        "study": "causal_footprint_flow_speed_aggregate_depth_direction",
        "study_schema_version": STUDY_SCHEMA_VERSION,
        "assets": list(ASSETS),
        "footprint_feature_schema_version": FEATURE_SCHEMA_VERSION,
        "horizons_footprints": list(HORIZONS),
        "models": list(MODEL_NAMES),
        "feature_names": {
            model_name: list(FEATURE_NAMES[model_name])
            for model_name in MODEL_NAMES
        },
        "model_sample_scopes": dict(MODEL_SAMPLE_SCOPES),
        "fixed_protocol": {
            "warmup": "April 2026 UTC only",
            "coefficient_fit": "May 2026 UTC only",
            "validation": "June 2026 UTC",
            "held_out_test": "July 2026 UTC",
            "target": (
                "close[i+h] / close[i] - 1; interval starts at close[i] and "
                "ends strictly after i at close[i+h]; direction is strictly positive"
            ),
            "rolling_references": "exactly 300 strictly-prior observations",
            "poc_migration_lag_footprints": POC_MIGRATION_LAG,
            "winsor_percentiles_fitted_on_may": [1, 99],
            "standardization_fitted_on_may": True,
            "intercept": True,
            "l2_penalty": L2_PENALTY,
            "probability_threshold": 0.5,
            "max_depth_staleness_ms": int(max_depth_staleness_ms),
            "depth_semantics": (
                "Binance Vision bookDepth aggregate base/notional sizes at percentage bands; "
                "not BBO size, L2 queue, or executable liquidity"
            ),
        },
        "results": records,
    }


def assemble_study(
    footprints_by_asset: Mapping[str, FootprintSeries],
    depth_by_asset: Mapping[str, BandDepthSeries],
    *,
    max_depth_staleness_ms: int = DEFAULT_MAX_STALENESS_MS,
) -> dict[str, Any]:
    rows = build_feature_rows(
        footprints_by_asset,
        depth_by_asset,
        max_depth_staleness_ms=max_depth_staleness_ms,
    )
    return assemble_direction_study(
        rows, max_depth_staleness_ms=max_depth_staleness_ms
    )


def render_json(study: Mapping[str, Any]) -> str:
    """Render strict finite JSON with stable ordering."""
    try:
        return json.dumps(
            study,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise DirectionStudyError(f"study is not strict JSON: {exc}") from exc


def _format_metric(value: Any, decimals: int = 6) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{decimals}f}"


def _model_report_label(model_name: str) -> str:
    if model_name == "flow_matched":
        return "flow_matched (matched combined complete-case)"
    return model_name


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render the fixed model audit and June/July metrics as Markdown."""
    if study.get("study_schema_version") != STUDY_SCHEMA_VERSION:
        raise DirectionStudyError("cannot render an unsupported study document")
    records = study.get("results")
    if not isinstance(records, list):
        raise DirectionStudyError("study results are missing")
    lines = [
        "# Footprint Direction Study",
        "",
        "## Fixed protocol",
        "",
        "Features and the decision are known at `close[i]`. Every rolling reference is strictly prior. Each forward return interval starts at `close[i]` and ends strictly after *i* at `close[i+h]`. April 2026 is warmup only. Coefficients, 1/99 winsor limits, and standardization are fitted only on May. June is validation and July is held out.",
        "",
        "Binance Vision `bookDepth` is aggregate base/notional depth at percentage bands. It is not top-of-book size, an L2 queue, or executable liquidity.",
        "",
        "All models are predeclared and unselected. `flow_matched` is the only valid incremental-depth comparator for `combined`: it uses only flow columns on exactly the same combined complete-case rows in May, June, and July. `flow_only` remains the all-flow-available descriptive baseline and can have a different denominator. All models use an intercept, fixed L2 = 1, and the deterministic Newton solver. Horizons are 1, 3, and 10 footprints.",
        "",
        "## Out-of-sample metrics",
        "",
        "| Asset | Horizon | Model | Split | N | Up rate | Accuracy | ROC AUC | Log loss | Brier | Q1/Q2/Q3/Q4/Q5 mean signed bps |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        for split in ("June", "July"):
            metrics = record[split]
            quintiles = metrics[
                "mean_signed_forward_bps_by_predicted_probability_quintile"
            ]
            quintile_text = "/".join(_format_metric(value, 3) for value in quintiles)
            lines.append(
                "| {asset} | {horizon} | {model} | {split} | {count} | {base} | {accuracy} | {auc} | {loss} | {brier} | {quintiles} |".format(
                    asset=record["asset"],
                    horizon=record["horizon_footprints"],
                    model=_model_report_label(record["model"]),
                    split=split,
                    count=metrics["count"],
                    base=_format_metric(metrics["up_base_rate"]),
                    accuracy=_format_metric(metrics["accuracy_at_0_5"]),
                    auc=_format_metric(metrics["roc_auc_with_ties"]),
                    loss=_format_metric(metrics["log_loss"]),
                    brier=_format_metric(metrics["brier_score"]),
                    quintiles=quintile_text,
                )
            )
    lines.extend(
        [
            "",
            "## May-frozen coefficients",
            "",
            "The intercept and coefficients below are the immutable states used for both later months.",
            "",
            "| Asset | Horizon | Model | May N | Iterations | Intercept | Coefficients |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for record in records:
        model = record["may_frozen_model"]
        coefficients = ", ".join(
            f"{name}={float(value):.6g}"
            for name, value in model["coefficients"].items()
        )
        lines.append(
            "| {asset} | {horizon} | {name} | {count} | {iterations} | {intercept:.6g} | {coefficients} |".format(
                asset=record["asset"],
                horizon=record["horizon_footprints"],
                name=_model_report_label(record["model"]),
                count=model["training_count"],
                iterations=model["solver_iterations"],
                intercept=float(model["intercept"]),
                coefficients=coefficients,
            )
        )
    return "\n".join(lines) + "\n"


def load_cached_inputs(
    footprint_cache: str | os.PathLike[str],
    depth_cache: str | os.PathLike[str],
) -> tuple[dict[str, FootprintSeries], dict[str, BandDepthSeries]]:
    """Load both verified derived caches without acquisition or fallback."""
    footprints = load_footprint_cache(footprint_cache)
    depth = load_band_depth_cache(depth_cache)
    return footprints, depth


def _atomic_text(path: Path, content: str) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footprint-cache", type=Path, required=True)
    parser.add_argument("--depth-cache", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path(OUTPUT_JSON))
    parser.add_argument("--output-markdown", type=Path, default=Path(OUTPUT_MARKDOWN))
    parser.add_argument(
        "--max-depth-staleness-ms", type=int, default=DEFAULT_MAX_STALENESS_MS
    )
    arguments = parser.parse_args(argv)
    if arguments.max_depth_staleness_ms < 0:
        parser.error("--max-depth-staleness-ms must be nonnegative")
    footprints, depth = load_cached_inputs(
        arguments.footprint_cache, arguments.depth_cache
    )
    study = assemble_study(
        footprints,
        depth,
        max_depth_staleness_ms=arguments.max_depth_staleness_ms,
    )
    _atomic_text(arguments.output_json, render_json(study))
    _atomic_text(arguments.output_markdown, render_markdown(study))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
