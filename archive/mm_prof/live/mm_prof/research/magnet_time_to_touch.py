"""Causal utilities for the Market Profile magnet/time-to-touch study."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, Sequence

import math
import numpy as np

from mm_prof.research.profile_contracts import ContractViolation, canonical_hash

UTC = timezone.utc
STUDY_SCHEMA_VERSION = "market_profile.magnet_time_to_touch.v1"
STUDY_CODE_VERSION = "magnet_time_to_touch.v1"
DEVELOPMENT_END_EXCLUSIVE = datetime(2026, 8, 10, tzinfo=UTC)
FORBIDDEN_MATCH_COLUMNS = frozenset(
    {
        "touch_ts",
        "touch_censored",
        "time_to_touch_seconds",
        "target_80_before_stop",
        "target_90_before_stop",
        "target_95_before_stop",
        "primary_hit",
        "gross_return_bps",
        "net_return_8bps",
    }
)


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    track: str
    fold: int
    train_start: datetime
    train_end_exclusive: datetime
    test_start: datetime
    test_end_exclusive: datetime
    purge: timedelta
    embargo: timedelta

    def __post_init__(self) -> None:
        if self.track not in {"scalp", "swing"}:
            raise ContractViolation("unknown holding track")
        if self.train_end_exclusive + self.purge + self.embargo > self.test_start:
            raise ContractViolation("fold violates purge plus embargo")
        if not self.train_start < self.train_end_exclusive:
            raise ContractViolation("empty fold training interval")
        if not self.test_start < self.test_end_exclusive:
            raise ContractViolation("empty fold test interval")
        if self.test_end_exclusive > DEVELOPMENT_END_EXCLUSIVE:
            raise ContractViolation("fold accesses future/holdout rows")


def build_expanding_folds(
    minimum_ts: datetime,
    *,
    track: str,
    n_splits: int = 3,
    development_end_exclusive: datetime = DEVELOPMENT_END_EXCLUSIVE,
) -> list[WalkForwardFold]:
    """Build deterministic day-grouped expanding folds with causal gaps."""
    if minimum_ts.tzinfo is None or minimum_ts.utcoffset() != timedelta(0):
        raise ContractViolation("minimum_ts must be UTC")
    if development_end_exclusive > DEVELOPMENT_END_EXCLUSIVE:
        raise ContractViolation("future holdout access is forbidden")
    if n_splits < 3 or n_splits > 5:
        raise ContractViolation("study requires 3-5 folds")
    start = minimum_ts.replace(hour=0, minute=0, second=0, microsecond=0)
    total_days = (development_end_exclusive - start).days
    test_days = total_days // (n_splits + 2)
    if test_days < 1:
        raise ContractViolation("insufficient calendar coverage for walk-forward")
    purge = timedelta(hours=4) if track == "scalp" else timedelta(days=5)
    embargo = timedelta(hours=24)
    first_test = development_end_exclusive - timedelta(days=test_days * n_splits)
    folds: list[WalkForwardFold] = []
    for index in range(n_splits):
        test_start = first_test + timedelta(days=index * test_days)
        test_end = (
            development_end_exclusive
            if index == n_splits - 1
            else test_start + timedelta(days=test_days)
        )
        train_end = test_start - purge - embargo
        folds.append(
            WalkForwardFold(
                track=track,
                fold=index + 1,
                train_start=start,
                train_end_exclusive=train_end,
                test_start=test_start,
                test_end_exclusive=test_end,
                purge=purge,
                embargo=embargo,
            )
        )
    return folds


def assign_fold(timestamp: datetime, folds: Sequence[WalkForwardFold]) -> int | None:
    for fold in folds:
        if fold.test_start <= timestamp < fold.test_end_exclusive:
            return fold.fold
    return None


def validate_event_label_join(events, labels) -> None:
    """Require a strict one-to-one join and the full temporal contract."""
    import polars as pl

    if events["event_id"].n_unique() != events.height:
        raise ContractViolation("events contain duplicate event_id")
    if labels["event_id"].n_unique() != labels.height:
        raise ContractViolation("labels contain duplicate event_id")
    joined = events.select("event_id", "event_ts", "track").join(
        labels.select("event_id", "label_start_ts", pl.col("track").alias("label_track")),
        on="event_id",
        how="full",
        coalesce=True,
    )
    if joined.height != events.height or labels.height != events.height:
        raise ContractViolation("event-label join is not complete one-to-one")
    invalid = joined.filter(
        pl.col("label_start_ts").is_null()
        | (pl.col("label_start_ts") <= pl.col("event_ts"))
        | (pl.col("track") != pl.col("label_track"))
    )
    if invalid.height:
        raise ContractViolation("event-label join violates temporal or track integrity")


def assert_development_only(frame, timestamp_columns: Iterable[str]) -> None:
    import polars as pl

    for column in timestamp_columns:
        if frame.filter(pl.col(column) >= DEVELOPMENT_END_EXCLUSIVE).height:
            raise ContractViolation(f"{column} contains future/holdout rows")


def match_placebos(features, *, seed: int = 44491768):
    """Match synthetic same-side levels using features only, never labels."""
    import polars as pl

    forbidden = FORBIDDEN_MATCH_COLUMNS.intersection(features.columns)
    if forbidden:
        raise ContractViolation(
            "placebo matcher received outcome columns: " + ", ".join(sorted(forbidden))
        )
    required = {
        "event_id",
        "track",
        "zone_id",
        "session_family",
        "event_day",
        "direction",
        "entry_price",
        "distance_bps",
        "volatility_bps",
        "age_hours",
        "zone_width",
    }
    missing = required.difference(features.columns)
    if missing:
        raise ContractViolation("missing placebo features: " + ", ".join(sorted(missing)))
    rows = features.sort("event_id").to_dicts()
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = (row["track"], row["session_family"], row["direction"])
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, object]] = []
    for row in rows:
        key = (row["track"], row["session_family"], row["direction"])
        candidates = [
            candidate
            for candidate in grouped[key]
            if candidate["event_id"] != row["event_id"]
            and candidate["zone_id"] != row["zone_id"]
            and candidate["event_day"] != row["event_day"]
        ]
        if not candidates:
            candidates = [
                candidate
                for candidate in grouped[key]
                if candidate["event_id"] != row["event_id"]
                and candidate["zone_id"] != row["zone_id"]
            ]
        if not candidates:
            raise ContractViolation(f"no placebo donor for {row['event_id']}")

        def score(
            candidate: dict[str, object],
            reference: dict[str, object] = row,
        ) -> tuple[float, str]:
            distance = abs(
                math.log1p(float(candidate["distance_bps"]))
                - math.log1p(float(reference["distance_bps"]))
            )
            volatility = abs(
                math.log1p(float(candidate["volatility_bps"]))
                - math.log1p(float(reference["volatility_bps"]))
            )
            age = abs(
                math.log1p(float(candidate["age_hours"]))
                - math.log1p(float(reference["age_hours"]))
            )
            tie = canonical_hash(
                {
                    "seed": seed,
                    "event": reference["event_id"],
                    "donor": candidate["event_id"],
                }
            )
            return distance + volatility + 0.5 * age, tie

        donor = min(candidates, key=score)
        entry = float(row["entry_price"])
        direction = int(row["direction"])
        active_distance = max(float(row["distance_bps"]), 0.01)
        donor_distance = max(float(donor["distance_bps"]), 0.01)
        placebo_distance = min(max(donor_distance, active_distance * 0.5), active_distance * 2.0)
        near = entry * (1.0 + direction * placebo_distance / 10_000.0)
        width = max(float(row["zone_width"]), 0.1)
        low = near if direction > 0 else near - width
        high = near + width if direction > 0 else near
        output.append(
            {
                "event_id": row["event_id"],
                "placebo_id": canonical_hash(
                    {"seed": seed, "event_id": row["event_id"], "donor": donor["event_id"]}
                ),
                "donor_event_id": donor["event_id"],
                "placebo_distance_bps": placebo_distance,
                "placebo_zone_low": low,
                "placebo_zone_high": high,
                "match_distance_log_error": abs(
                    math.log1p(donor_distance) - math.log1p(active_distance)
                ),
                "match_volatility_log_error": abs(
                    math.log1p(float(donor["volatility_bps"]))
                    - math.log1p(float(row["volatility_bps"]))
                ),
                "match_age_log_error": abs(
                    math.log1p(float(donor["age_hours"]))
                    - math.log1p(float(row["age_hours"]))
                ),
            }
        )
    return pl.DataFrame(output)


def kaplan_meier(
    durations_seconds: Sequence[float],
    observed: Sequence[bool],
    horizons_seconds: Sequence[float],
) -> list[dict[str, float]]:
    """Return KM touch incidence at fixed horizons."""
    durations = np.asarray(durations_seconds, dtype=float)
    events = np.asarray(observed, dtype=bool)
    if durations.size != events.size or durations.size == 0:
        raise ContractViolation("invalid survival arrays")
    order = np.argsort(durations, kind="stable")
    durations = durations[order]
    events = events[order]
    event_times = np.unique(durations[events])
    survival = 1.0
    points: list[tuple[float, float]] = []
    for timestamp in event_times:
        at_risk = int(np.sum(durations >= timestamp))
        deaths = int(np.sum((durations == timestamp) & events))
        if at_risk:
            survival *= 1.0 - deaths / at_risk
        points.append((float(timestamp), survival))
    result = []
    for horizon in horizons_seconds:
        value = 1.0
        for timestamp, point_survival in points:
            if timestamp > horizon:
                break
            value = point_survival
        result.append(
            {
                "horizon_seconds": float(horizon),
                "survival": float(value),
                "touch_incidence": float(1.0 - value),
            }
        )
    return result


def cluster_bootstrap_interval(
    values: Sequence[float],
    clusters: Sequence[object],
    *,
    confidence: float,
    seed: int = 44491768,
    n_resamples: int = 2000,
    statistic: Callable[[np.ndarray], float] = np.mean,
) -> tuple[float, float]:
    """Deterministic equal-cluster block bootstrap percentile interval."""
    array = np.asarray(values, dtype=float)
    cluster_array = np.asarray(clusters, dtype=object)
    if array.size != cluster_array.size or array.size == 0:
        raise ContractViolation("invalid bootstrap arrays")
    unique = np.asarray(sorted(set(cluster_array.tolist()), key=str), dtype=object)
    if unique.size < 2:
        point = float(statistic(array))
        return point, point
    indices = {cluster: np.flatnonzero(cluster_array == cluster) for cluster in unique}
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sampled = rng.choice(unique, size=unique.size, replace=True)
        selected = np.concatenate([indices[cluster] for cluster in sampled])
        estimates[index] = float(statistic(array[selected]))
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(low), float(high)


def barrier_return_bps(
    *,
    hit: bool | None,
    target_price: float,
    stop_price: float,
    entry_price: float,
    direction: int,
    unresolved_return_bps: float,
) -> float:
    if hit is True:
        exit_price = target_price
        return direction * (exit_price / entry_price - 1.0) * 10_000.0
    if hit is False:
        exit_price = stop_price
        return direction * (exit_price / entry_price - 1.0) * 10_000.0
    return float(unresolved_return_bps)


def candidate_gate(
    *,
    net_8bps: Sequence[float],
    touch_advantage: Sequence[float],
    clusters: Sequence[object],
    fold_ids: Sequence[int],
    minimum_oos: int = 100,
) -> dict[str, object]:
    """Apply the predeclared strict tune-OOS promotion gate."""
    net = np.asarray(net_8bps, dtype=float)
    advantage = np.asarray(touch_advantage, dtype=float)
    folds = np.asarray(fold_ids, dtype=int)
    if not (net.size == advantage.size == folds.size == len(clusters)):
        raise ContractViolation("candidate gate arrays differ in length")
    ci95 = cluster_bootstrap_interval(net, clusters, confidence=0.95)
    advantage_ci90 = cluster_bootstrap_interval(advantage, clusters, confidence=0.90)
    fold_means = {
        int(fold): float(np.mean(net[folds == fold])) for fold in sorted(set(folds.tolist()))
    }
    fold_counts = {
        int(fold): int(np.sum(folds == fold)) for fold in sorted(set(folds.tolist()))
    }
    positive_folds = sum(value > 0.0 for value in fold_means.values())
    reasons = []
    if net.size < minimum_oos:
        reasons.append("oos_count_below_100")
    if any(count < 20 for count in fold_counts.values()):
        reasons.append("fold_count_below_20")
    if float(np.mean(net)) <= 0.0:
        reasons.append("net_8bps_nonpositive")
    if ci95[0] <= 0.0:
        reasons.append("net_8bps_ci95_not_strictly_positive")
    if float(np.mean(advantage)) <= 0.0 or advantage_ci90[0] <= 0.0:
        reasons.append("placebo_touch_advantage_not_robust")
    if positive_folds < max(2, len(fold_means) - 1):
        reasons.append("fold_instability")
    return {
        "pass": not reasons,
        "n_oos": int(net.size),
        "net_8bps_mean": float(np.mean(net)),
        "net_8bps_ci95": list(ci95),
        "touch_advantage_mean": float(np.mean(advantage)),
        "touch_advantage_ci90": list(advantage_ci90),
        "fold_means": fold_means,
        "fold_counts": fold_counts,
        "reasons": reasons,
    }


__all__ = [
    "DEVELOPMENT_END_EXCLUSIVE",
    "STUDY_CODE_VERSION",
    "STUDY_SCHEMA_VERSION",
    "WalkForwardFold",
    "assert_development_only",
    "assign_fold",
    "barrier_return_bps",
    "build_expanding_folds",
    "candidate_gate",
    "cluster_bootstrap_interval",
    "kaplan_meier",
    "match_placebos",
    "validate_event_label_join",
]
