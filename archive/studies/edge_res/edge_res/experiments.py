"""Repeatable, evidence-gated Phase 1 experiment evaluation.

This module deliberately evaluates only supplied observations and targets.  It does
not manufacture a control, a null, or a performance conclusion when the required
coverage or external comparison evidence is absent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime
import json
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import polars as pl

from .research import (
    chronological_walk_forward_folds,
    evaluate_walk_forward,
    quantile_bucket_summary,
)

Disposition = Literal["insufficient_data", "rejected", "candidate"]


@dataclass(frozen=True)
class ExperimentConfig:
    """Predeclared mechanics for one target-specific experiment."""

    timestamp_column: str = "ts"
    signal_column: str = "signal"
    target_column: str = "target"
    join_columns: tuple[str, ...] = ("ts",)
    folds: int = 3
    quantile_count: int = 10
    selection_quantile: float = 0.90
    cost_per_observation: float = 0.0
    lower_tail_quantile: float = 0.05
    upper_tail_quantile: float = 0.95
    expected_contrast_sign: int = 1
    minimum_complete_observations: int = 50
    minimum_selected_per_fold: int = 1
    min_train_size: int | None = None


@dataclass(frozen=True)
class PromotionEvidence:
    """Externally computed, pre-registered comparison evidence.

    ``controlled_interval_excludes_zero`` is intentionally explicit: the generic
    summary harness cannot estimate the prescribed moving-block bootstrap or fit
    target-specific controls.  A positive fixture therefore cannot promote itself.
    Contrasts use the experiment's configured orientation: top-minus-bottom for a
    positive orientation, and bottom-minus-top for a negative orientation.
    """

    controlled_interval_excludes_zero: bool = False
    null_contrast: float | None = None
    control_contrast: float | None = None


@dataclass(frozen=True)
class DatasetCoverage:
    """Observed row coverage after joining supplied feature and target data."""

    feature_rows: int
    target_rows: int
    joined_rows: int
    complete_observations: int
    dropped_observations: int
    distinct_timestamps: int


@dataclass(frozen=True)
class CostSummary:
    """Declared per-observation cost and its selected-observation total."""

    cost_per_observation: float
    selected_observations: int
    total_cost: float


@dataclass(frozen=True)
class ExperimentResult:
    """Structured, serializable output of a single experiment evaluation."""

    disposition: Disposition
    dataset_coverage: DatasetCoverage
    costs: CostSummary
    quantile_summary: pl.DataFrame | None
    fold_metrics: pl.DataFrame
    promotion_evidence: PromotionEvidence
    promotion_checks: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        """Return plain Python data suitable for JSON persistence."""
        return {
            "disposition": self.disposition,
            "dataset_coverage": asdict(self.dataset_coverage),
            "costs": asdict(self.costs),
            "quantile_summary": (
                None if self.quantile_summary is None else self.quantile_summary.to_dicts()
            ),
            "fold_metrics": self.fold_metrics.to_dicts(),
            "promotion_evidence": asdict(self.promotion_evidence),
            "promotion_checks": self.promotion_checks,
        }


def _require_frame(value: object, name: str) -> pl.DataFrame:
    if not isinstance(value, pl.DataFrame):
        raise TypeError(f"{name} must be a Polars DataFrame")
    return value


def _require_column(frame: pl.DataFrame, name: str, role: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{role} must be a non-empty column name")
    if name not in frame.columns:
        raise ValueError(f"{role} {name!r} is not present in the dataframe")


def _require_utc_timestamp(frame: pl.DataFrame, column: str, role: str) -> None:
    _require_column(frame, column, role)
    dtype = frame.schema[column]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise TypeError(f"{role} {column!r} must be a UTC Datetime column")


def _require_numeric(frame: pl.DataFrame, column: str, role: str) -> None:
    _require_column(frame, column, role)
    dtype = frame.schema[column]
    if not dtype.is_numeric() or dtype == pl.Boolean:
        raise TypeError(f"{role} {column!r} must have a numeric dtype")


def _validate_config(config: ExperimentConfig) -> None:
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if not config.join_columns or not all(
        isinstance(column, str) and column for column in config.join_columns
    ):
        raise ValueError("join_columns must contain non-empty column names")
    if len(set(config.join_columns)) != len(config.join_columns):
        raise ValueError("join_columns must not contain duplicates")
    if config.timestamp_column not in config.join_columns:
        raise ValueError("join_columns must include timestamp_column")
    if len({config.timestamp_column, config.signal_column, config.target_column}) != 3:
        raise ValueError("timestamp, signal, and target columns must be distinct")
    if isinstance(config.folds, bool) or not isinstance(config.folds, Integral) or config.folds < 1:
        raise ValueError("folds must be a positive integer")
    if (
        isinstance(config.quantile_count, bool)
        or not isinstance(config.quantile_count, Integral)
        or config.quantile_count < 2
    ):
        raise ValueError("quantile_count must be an integer of at least two")
    if not 0 < config.selection_quantile < 1:
        raise ValueError("selection_quantile must be strictly between zero and one")
    if not 0 <= config.lower_tail_quantile < config.upper_tail_quantile <= 1:
        raise ValueError("tail quantiles must satisfy 0 <= lower < upper <= 1")
    if (
        isinstance(config.cost_per_observation, bool)
        or not isinstance(config.cost_per_observation, Real)
        or not 0 <= float(config.cost_per_observation) < float("inf")
    ):
        raise ValueError("cost_per_observation must be a finite, non-negative number")
    if config.expected_contrast_sign not in (-1, 1):
        raise ValueError("expected_contrast_sign must be either -1 or 1")
    if (
        isinstance(config.minimum_complete_observations, bool)
        or not isinstance(config.minimum_complete_observations, Integral)
        or config.minimum_complete_observations < 1
    ):
        raise ValueError("minimum_complete_observations must be a positive integer")
    if (
        isinstance(config.minimum_selected_per_fold, bool)
        or not isinstance(config.minimum_selected_per_fold, Integral)
        or config.minimum_selected_per_fold < 1
    ):
        raise ValueError("minimum_selected_per_fold must be a positive integer")


def _validate_evidence(evidence: PromotionEvidence) -> None:
    if not isinstance(evidence, PromotionEvidence):
        raise TypeError("promotion_evidence must be a PromotionEvidence")
    if type(evidence.controlled_interval_excludes_zero) is not bool:
        raise ValueError("controlled_interval_excludes_zero must be a bool")
    for name, value in (
        ("null_contrast", evidence.null_contrast),
        ("control_contrast", evidence.control_contrast),
    ):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not float("-inf") < float(value) < float("inf")
        ):
            raise ValueError(f"{name} must be a finite number or None")


def _complete_observations(frame: pl.DataFrame, config: ExperimentConfig) -> pl.DataFrame:
    return frame.drop_nulls(
        [config.timestamp_column, config.signal_column, config.target_column]
    ).filter(
        pl.col(config.signal_column).is_finite()
        & pl.col(config.target_column).is_finite()
    )


def _empty_fold_metrics() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "fold": pl.Int64,
            "train_start": pl.Datetime(time_zone="UTC"),
            "train_end": pl.Datetime(time_zone="UTC"),
            "test_start": pl.Datetime(time_zone="UTC"),
            "test_end": pl.Datetime(time_zone="UTC"),
            "test_count": pl.UInt32,
            "top_count": pl.UInt32,
            "top_mean": pl.Float64,
            "top_lower_tail": pl.Float64,
            "top_upper_tail": pl.Float64,
            "top_cost_adjusted_mean": pl.Float64,
            "bottom_count": pl.UInt32,
            "bottom_mean": pl.Float64,
            "bottom_lower_tail": pl.Float64,
            "bottom_upper_tail": pl.Float64,
            "bottom_cost_adjusted_mean": pl.Float64,
            "contrast": pl.Float64,
            "oriented_contrast": pl.Float64,
        }
    )


def _coverage(
    features: pl.DataFrame, targets: pl.DataFrame, joined: pl.DataFrame, complete: pl.DataFrame, config: ExperimentConfig
) -> DatasetCoverage:
    return DatasetCoverage(
        feature_rows=features.height,
        target_rows=targets.height,
        joined_rows=joined.height,
        complete_observations=complete.height,
        dropped_observations=joined.height - complete.height,
        distinct_timestamps=complete.get_column(config.timestamp_column).n_unique(),
    )


def _result_with_insufficient_data(
    coverage: DatasetCoverage, config: ExperimentConfig, evidence: PromotionEvidence
) -> ExperimentResult:
    return ExperimentResult(
        disposition="insufficient_data",
        dataset_coverage=coverage,
        costs=CostSummary(float(config.cost_per_observation), 0, 0.0),
        quantile_summary=None,
        fold_metrics=_empty_fold_metrics(),
        promotion_evidence=evidence,
        promotion_checks={
            "coverage": False,
            "three_untouched_test_folds": False,
            "selected_observations_per_fold": False,
            "consistent_fold_sign": False,
            "controlled_interval_excludes_zero": False,
            "not_weaker_than_permuted_null": False,
            "not_weaker_than_naive_control": False,
        },
    )


def _threshold_rules(
    complete: pl.DataFrame, config: ExperimentConfig
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    splits = chronological_walk_forward_folds(
        complete,
        config.timestamp_column,
        folds=config.folds,
        min_train_size=config.min_train_size,
    )
    top_thresholds = tuple(
        float(
            split.train.get_column(config.signal_column).quantile(
                config.selection_quantile, interpolation="linear"
            )
        )
        for split in splits
    )
    bottom_thresholds = tuple(
        float(
            split.train.get_column(config.signal_column).quantile(
                1 - config.selection_quantile, interpolation="linear"
            )
        )
        for split in splits
    )
    return top_thresholds, bottom_thresholds


def _rule_from_thresholds(thresholds: tuple[float, ...], upper: bool):
    pending = iter(thresholds)

    def threshold_rule(signal: pl.Series) -> pl.Series:
        threshold = next(pending)
        return signal >= threshold if upper else signal <= threshold

    return threshold_rule


def _fold_metrics(complete: pl.DataFrame, config: ExperimentConfig) -> pl.DataFrame:
    top_thresholds, bottom_thresholds = _threshold_rules(complete, config)
    common_kwargs = {
        "folds": config.folds,
        "min_train_size": config.min_train_size,
        "cost_per_observation": config.cost_per_observation,
        "lower_tail_quantile": config.lower_tail_quantile,
        "upper_tail_quantile": config.upper_tail_quantile,
    }
    top = evaluate_walk_forward(
        complete,
        config.timestamp_column,
        config.signal_column,
        config.target_column,
        _rule_from_thresholds(top_thresholds, upper=True),
        **common_kwargs,
    ).rename(
        {
            "count": "top_count",
            "mean": "top_mean",
            "lower_tail": "top_lower_tail",
            "upper_tail": "top_upper_tail",
            "cost_adjusted_mean": "top_cost_adjusted_mean",
        }
    )
    bottom = evaluate_walk_forward(
        complete,
        config.timestamp_column,
        config.signal_column,
        config.target_column,
        _rule_from_thresholds(bottom_thresholds, upper=False),
        **common_kwargs,
    ).rename(
        {
            "count": "bottom_count",
            "mean": "bottom_mean",
            "lower_tail": "bottom_lower_tail",
            "upper_tail": "bottom_upper_tail",
            "cost_adjusted_mean": "bottom_cost_adjusted_mean",
        }
    ).select(
        [
            "fold",
            "bottom_count",
            "bottom_mean",
            "bottom_lower_tail",
            "bottom_upper_tail",
            "bottom_cost_adjusted_mean",
        ]
    )
    return (
        top.join(bottom, on="fold", how="inner")
        .with_columns(
            (pl.col("top_cost_adjusted_mean") - pl.col("bottom_cost_adjusted_mean")).alias(
                "contrast"
            )
        )
        .with_columns(
            (pl.lit(config.expected_contrast_sign) * pl.col("contrast")).alias(
                "oriented_contrast"
            )
        )
        .sort("fold")
    )


def _promotion_checks(
    coverage: DatasetCoverage,
    metrics: pl.DataFrame,
    config: ExperimentConfig,
    evidence: PromotionEvidence,
) -> dict[str, bool]:
    enough_selected = (
        metrics.height == config.folds
        and all(
            int(count) >= config.minimum_selected_per_fold
            for count in metrics.get_column("top_count").to_list()
        )
        and all(
            int(count) >= config.minimum_selected_per_fold
            for count in metrics.get_column("bottom_count").to_list()
        )
    )
    oriented = metrics.get_column("oriented_contrast").to_list()
    finite_oriented = [float(value) for value in oriented if value is not None]
    observed_contrast = (
        sum(finite_oriented) / len(finite_oriented) if len(finite_oriented) == metrics.height else None
    )
    null_ok = (
        observed_contrast is not None
        and evidence.null_contrast is not None
        and observed_contrast >= evidence.null_contrast
    )
    control_ok = (
        observed_contrast is not None
        and evidence.control_contrast is not None
        and observed_contrast >= evidence.control_contrast
    )
    return {
        "coverage": coverage.complete_observations >= config.minimum_complete_observations,
        "three_untouched_test_folds": config.folds == 3 and metrics.height == 3,
        "selected_observations_per_fold": enough_selected,
        "consistent_fold_sign": sum(value > 0 for value in finite_oriented) >= 2,
        "controlled_interval_excludes_zero": evidence.controlled_interval_excludes_zero,
        "not_weaker_than_permuted_null": null_ok,
        "not_weaker_than_naive_control": control_ok,
    }


def run_experiment(
    feature_observations: pl.DataFrame,
    future_targets: pl.DataFrame,
    *,
    config: ExperimentConfig = ExperimentConfig(),
    promotion_evidence: PromotionEvidence = PromotionEvidence(),
) -> ExperimentResult:
    """Join a feature frame to its future target and apply Phase 1 gates.

    The target frame is keyed by the feature decision timestamp (and optionally
    symbol or another supplied join key).  It must contain exactly one target per
    key, preventing a target join from silently multiplying observations.  The
    full-frame quantile table is descriptive only; promotion uses only expanding,
    chronological test-fold contrasts whose thresholds are fitted on each fold's
    preceding training observations.
    """
    features = _require_frame(feature_observations, "feature_observations")
    targets = _require_frame(future_targets, "future_targets")
    _validate_config(config)
    _validate_evidence(promotion_evidence)
    for key in config.join_columns:
        _require_column(features, key, "feature join column")
        _require_column(targets, key, "target join column")
    _require_utc_timestamp(features, config.timestamp_column, "feature timestamp column")
    _require_utc_timestamp(targets, config.timestamp_column, "target timestamp column")
    _require_numeric(features, config.signal_column, "signal column")
    _require_numeric(targets, config.target_column, "target column")
    if "direction" in features.columns:
        _require_numeric(features, "direction", "direction column")
    if config.target_column in features.columns:
        raise ValueError("feature_observations must not already contain target_column")
    if targets.select(list(config.join_columns)).is_duplicated().any():
        raise ValueError("future_targets must contain at most one row per join key")

    joined = features.join(
        targets.select([*config.join_columns, config.target_column]),
        on=list(config.join_columns),
        how="left",
    )
    complete = _complete_observations(joined, config)
    coverage = _coverage(features, targets, joined, complete, config)
    if (
        complete.height < max(config.minimum_complete_observations, config.quantile_count)
        or coverage.distinct_timestamps < config.folds + 1
    ):
        return _result_with_insufficient_data(coverage, config, promotion_evidence)

    try:
        quantiles = quantile_bucket_summary(
            complete,
            config.timestamp_column,
            config.signal_column,
            config.target_column,
            quantile_count=config.quantile_count,
            cost_per_observation=config.cost_per_observation,
            lower_tail_quantile=config.lower_tail_quantile,
            upper_tail_quantile=config.upper_tail_quantile,
        )
        metrics = _fold_metrics(complete, config)
    except ValueError as error:
        if "insufficient" in str(error):
            return _result_with_insufficient_data(coverage, config, promotion_evidence)
        raise

    checks = _promotion_checks(coverage, metrics, config, promotion_evidence)
    enough_for_ranking = all(
        checks[name]
        for name in ("coverage", "three_untouched_test_folds", "selected_observations_per_fold")
    )
    selected_observations = (
        sum(int(count) for count in metrics.get_column("top_count").to_list())
        if enough_for_ranking
        else 0
    )
    costs = CostSummary(
        cost_per_observation=float(config.cost_per_observation),
        selected_observations=selected_observations,
        total_cost=selected_observations * float(config.cost_per_observation),
    )
    if not enough_for_ranking:
        disposition: Disposition = "insufficient_data"
    elif all(checks.values()):
        disposition = "candidate"
    else:
        disposition = "rejected"
    return ExperimentResult(
        disposition=disposition,
        dataset_coverage=coverage,
        costs=costs,
        quantile_summary=quantiles,
        fold_metrics=metrics,
        promotion_evidence=promotion_evidence,
        promotion_checks=checks,
    )


def write_experiment_result(result: ExperimentResult, path: str | Path) -> None:
    """Write a result as deterministic JSON without asserting a conclusion."""
    if not isinstance(result, ExperimentResult):
        raise TypeError("result must be an ExperimentResult")
    destination = Path(path)
    with destination.open("w", encoding="utf-8") as output:
        json.dump(result.to_dict(), output, indent=2, sort_keys=True, default=_json_default)
        output.write("\n")


def _json_default(value: object) -> object:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
