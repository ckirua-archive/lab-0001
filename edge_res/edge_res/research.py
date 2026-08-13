"""Reusable, chronological evaluation primitives for market-data signals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real

import polars as pl


ThresholdRule = Callable[[pl.Series], pl.Series]
"""A deterministic rule mapping a test-fold signal series to a Boolean mask."""


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding-train, forward-test split of a time-ordered dataframe."""

    fold: int
    train: pl.DataFrame
    test: pl.DataFrame


def _require_column_name(frame: pl.DataFrame, name: str, role: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError(f"{role}_column must be a non-empty column name")
    if name not in frame.columns:
        raise ValueError(f"{role}_column {name!r} is not present in the dataframe")


def _require_distinct_columns(*names: str) -> None:
    if len(set(names)) != len(names):
        raise ValueError("timestamp, signal, and target columns must be distinct")


def _require_numeric_column(frame: pl.DataFrame, name: str, role: str) -> None:
    dtype = frame.schema[name]
    if not dtype.is_numeric() or dtype == pl.Boolean:
        raise TypeError(f"{role}_column {name!r} must have a numeric dtype")


def _require_utc_timestamp(frame: pl.DataFrame, timestamp_column: str) -> None:
    dtype = frame.schema[timestamp_column]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise TypeError(
            f"timestamp_column {timestamp_column!r} must be a UTC Datetime column"
        )


def _validate_cost(cost_per_observation: float) -> float:
    if (
        isinstance(cost_per_observation, bool)
        or not isinstance(cost_per_observation, Real)
        or not 0 <= float(cost_per_observation) < float("inf")
    ):
        raise ValueError("cost_per_observation must be a finite, non-negative number")
    return float(cost_per_observation)


def _validate_tail_quantiles(lower_tail_quantile: float, upper_tail_quantile: float) -> None:
    if not 0 <= lower_tail_quantile < upper_tail_quantile <= 1:
        raise ValueError("tail quantiles must satisfy 0 <= lower < upper <= 1")


def _complete_numeric_observations(
    frame: pl.DataFrame,
    timestamp_column: str,
    signal_column: str,
    target_column: str,
) -> pl.DataFrame:
    """Keep observations with usable UTC time and finite numeric inputs."""
    complete = frame.drop_nulls([timestamp_column, signal_column, target_column])
    return complete.filter(
        pl.col(signal_column).is_finite() & pl.col(target_column).is_finite()
    )


def quantile_bucket_summary(
    frame: pl.DataFrame,
    timestamp_column: str,
    signal_column: str,
    target_column: str,
    *,
    quantile_count: int = 5,
    cost_per_observation: float = 0.0,
    lower_tail_quantile: float = 0.05,
    upper_tail_quantile: float = 0.95,
) -> pl.DataFrame:
    """Summarize target distributions in equal-count, signal-ranked buckets.

    Null, NaN, and infinite signal/target observations are excluded. Ties are
    resolved by UTC timestamp, yielding deterministic and near-equal bucket sizes.
    The supplied cost is deducted once from every selected target observation.
    """
    _require_column_name(frame, timestamp_column, "timestamp")
    _require_column_name(frame, signal_column, "signal")
    _require_column_name(frame, target_column, "target")
    _require_distinct_columns(timestamp_column, signal_column, target_column)
    _require_utc_timestamp(frame, timestamp_column)
    _require_numeric_column(frame, signal_column, "signal")
    _require_numeric_column(frame, target_column, "target")
    cost = _validate_cost(cost_per_observation)
    _validate_tail_quantiles(lower_tail_quantile, upper_tail_quantile)

    if isinstance(quantile_count, bool) or not isinstance(quantile_count, Integral):
        raise ValueError("quantile_count must be an integer of at least two")
    if quantile_count < 2:
        raise ValueError("quantile_count must be an integer of at least two")

    observations = _complete_numeric_observations(
        frame, timestamp_column, signal_column, target_column
    )
    if observations.height < quantile_count:
        raise ValueError("insufficient complete observations for quantile_count buckets")

    ranked = (
        observations.sort([signal_column, timestamp_column])
        .with_row_index("__research_rank")
        .with_columns(
            (
                (pl.col("__research_rank") * quantile_count / observations.height)
                .floor()
                .cast(pl.Int64)
                + 1
            ).alias("quantile_bucket")
        )
    )
    return (
        ranked.group_by("quantile_bucket", maintain_order=True)
        .agg(
            pl.len().alias("count"),
            pl.col(signal_column).min().alias("signal_min"),
            pl.col(signal_column).max().alias("signal_max"),
            pl.col(target_column).mean().alias("mean"),
            pl.col(target_column).median().alias("median"),
            pl.col(target_column).std().alias("std"),
            pl.col(target_column)
            .quantile(lower_tail_quantile, interpolation="linear")
            .alias("lower_tail"),
            pl.col(target_column)
            .quantile(upper_tail_quantile, interpolation="linear")
            .alias("upper_tail"),
            (pl.col(target_column) - cost).mean().alias("cost_adjusted_mean"),
        )
        .sort("quantile_bucket")
    )


def chronological_walk_forward_folds(
    frame: pl.DataFrame,
    timestamp_column: str,
    *,
    folds: int,
    min_train_size: int | None = None,
) -> tuple[WalkForwardFold, ...]:
    """Return expanding-train contiguous forward test folds in UTC order.

    A timestamp is never split between train and test. With no explicit minimum
    training size, the first time block is approximately one ``folds + 1`` share
    and all later timestamp blocks are distributed among the test folds.
    """
    _require_column_name(frame, timestamp_column, "timestamp")
    _require_utc_timestamp(frame, timestamp_column)
    if isinstance(folds, bool) or not isinstance(folds, Integral) or folds < 1:
        raise ValueError("folds must be a positive integer")
    if min_train_size is not None and (
        isinstance(min_train_size, bool)
        or not isinstance(min_train_size, Integral)
        or min_train_size < 1
    ):
        raise ValueError("min_train_size must be a positive integer when provided")
    if frame.get_column(timestamp_column).null_count():
        raise ValueError("timestamp_column must not contain null values")

    ordered = frame.sort(timestamp_column)
    time_blocks = ordered.group_by(timestamp_column, maintain_order=True).agg(
        pl.len().alias("__research_block_size")
    )
    block_sizes = time_blocks.get_column("__research_block_size").to_list()
    block_count = len(block_sizes)
    if block_count < folds + 1:
        raise ValueError("insufficient distinct timestamps for the requested folds")

    cumulative_ends: list[int] = []
    running_total = 0
    for size in block_sizes:
        running_total += size
        cumulative_ends.append(running_total)

    if min_train_size is None:
        train_blocks = block_count // (folds + 1)
    else:
        train_blocks = next(
            (
                index + 1
                for index, end in enumerate(cumulative_ends)
                if end >= min_train_size
            ),
            0,
        )
    if train_blocks < 1 or block_count - train_blocks < folds:
        raise ValueError("insufficient observations after the requested training window")

    remaining_blocks = block_count - train_blocks
    test_block_size, extra_blocks = divmod(remaining_blocks, folds)
    boundaries = [0, *cumulative_ends]
    train_end_block = train_blocks
    results: list[WalkForwardFold] = []
    for fold_number in range(folds):
        test_blocks = test_block_size + (fold_number < extra_blocks)
        test_end_block = train_end_block + test_blocks
        train_end_row = boundaries[train_end_block]
        test_end_row = boundaries[test_end_block]
        results.append(
            WalkForwardFold(
                fold=fold_number,
                train=ordered.slice(0, train_end_row),
                test=ordered.slice(train_end_row, test_end_row - train_end_row),
            )
        )
        train_end_block = test_end_block
    return tuple(results)


def evaluate_walk_forward(
    frame: pl.DataFrame,
    timestamp_column: str,
    signal_column: str,
    target_column: str,
    threshold_rule: ThresholdRule,
    *,
    folds: int,
    min_train_size: int | None = None,
    cost_per_observation: float = 0.0,
    lower_tail_quantile: float = 0.05,
    upper_tail_quantile: float = 0.95,
) -> pl.DataFrame:
    """Evaluate ``threshold_rule`` exclusively on each chronological test fold.

    The rule receives only a test fold's signal series and must return a non-null
    Boolean Polars Series of the same length. Train data is never passed to it.
    """
    _require_column_name(frame, timestamp_column, "timestamp")
    _require_column_name(frame, signal_column, "signal")
    _require_column_name(frame, target_column, "target")
    _require_distinct_columns(timestamp_column, signal_column, target_column)
    _require_utc_timestamp(frame, timestamp_column)
    _require_numeric_column(frame, signal_column, "signal")
    _require_numeric_column(frame, target_column, "target")
    if not callable(threshold_rule):
        raise TypeError("threshold_rule must be callable")
    cost = _validate_cost(cost_per_observation)
    _validate_tail_quantiles(lower_tail_quantile, upper_tail_quantile)

    observations = _complete_numeric_observations(
        frame, timestamp_column, signal_column, target_column
    )
    if observations.height < 2:
        raise ValueError("insufficient complete observations for walk-forward evaluation")
    splits = chronological_walk_forward_folds(
        observations, timestamp_column, folds=folds, min_train_size=min_train_size
    )

    summaries: list[pl.DataFrame] = []
    for split in splits:
        mask = threshold_rule(split.test.get_column(signal_column))
        if not isinstance(mask, pl.Series):
            raise TypeError("threshold_rule must return a Polars Series")
        if mask.dtype != pl.Boolean or mask.len() != split.test.height:
            raise ValueError(
                "threshold_rule must return a Boolean Series matching the test fold length"
            )
        if mask.null_count():
            raise ValueError("threshold_rule must not return null selections")

        selected = split.test.filter(mask)
        summaries.append(
            selected.select(
                pl.lit(split.fold).alias("fold"),
                pl.lit(split.train.get_column(timestamp_column).min()).alias(
                    "train_start"
                ),
                pl.lit(split.train.get_column(timestamp_column).max()).alias(
                    "train_end"
                ),
                pl.lit(split.test.get_column(timestamp_column).min()).alias(
                    "test_start"
                ),
                pl.lit(split.test.get_column(timestamp_column).max()).alias(
                    "test_end"
                ),
                pl.lit(split.test.height).alias("test_count"),
                pl.len().alias("count"),
                pl.col(target_column).mean().alias("mean"),
                pl.col(target_column)
                .quantile(lower_tail_quantile, interpolation="linear")
                .alias("lower_tail"),
                pl.col(target_column)
                .quantile(upper_tail_quantile, interpolation="linear")
                .alias("upper_tail"),
                (pl.col(target_column) - cost).mean().alias("cost_adjusted_mean"),
            )
        )
    return pl.concat(summaries, how="vertical")
