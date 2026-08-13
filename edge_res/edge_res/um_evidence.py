"""Pre-registered evidence calculations for UM depth-to-forward-RV experiments.

The evaluator consumes already joined observations. It never creates market data or
uses a future observation to construct the rolling-volatility comparator.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import ceil, isfinite
from numbers import Integral
import random
from statistics import fmean
from typing import Literal

import polars as pl

from .experiments import PromotionEvidence
from .research import chronological_walk_forward_folds

Disposition = Literal["insufficient_data", "rejected", "candidate"]


@dataclass(frozen=True)
class UmEvidenceConfig:
    """Fixed mechanics for a relative-depth/forward-RV evidence calculation."""

    folds: int = 3
    selection_quantile: float = 0.80
    expected_contrast_sign: int = 1
    minimum_observations: int = 120
    minimum_selected_per_fold: int = 5
    min_train_size: int | None = None
    rolling_vol_window: int = 20
    permutation_block_size: int = 20
    bootstrap_block_size: int = 20
    bootstrap_resamples: int = 1_000
    confidence_level: float = 0.95
    seed: int = 0


@dataclass(frozen=True)
class UmEvidenceCoverage:
    """Coverage retained from the caller-provided joined observations."""

    input_rows: int
    complete_rows: int
    dropped_rows: int
    distinct_timestamps: int


@dataclass(frozen=True)
class FoldContrast:
    """One untouched chronological fold and its observed comparators."""

    fold: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    test_rows: int
    top_count: int
    bottom_count: int
    observed_contrast: float
    null_contrast: float
    control_contrast: float


@dataclass(frozen=True)
class UmEvidenceResult:
    """Measured evidence plus a direct adapter for ``run_experiment``."""

    disposition: Disposition
    reason: str | None
    coverage: UmEvidenceCoverage
    fold_contrasts: tuple[FoldContrast, ...]
    observed_contrast: float | None
    null_contrast: float | None
    control_contrast: float | None
    bootstrap_interval: tuple[float, float] | None
    promotion_evidence: PromotionEvidence | None

    @property
    def evidence(self) -> PromotionEvidence | None:
        """Return the adapter expected by the generic promotion harness."""
        return self.promotion_evidence


def _validate_config(config: UmEvidenceConfig) -> None:
    if not isinstance(config, UmEvidenceConfig):
        raise TypeError("config must be an UmEvidenceConfig")
    for name in (
        "folds",
        "minimum_observations",
        "minimum_selected_per_fold",
        "rolling_vol_window",
        "permutation_block_size",
        "bootstrap_block_size",
        "bootstrap_resamples",
    ):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.min_train_size is not None and (
        isinstance(config.min_train_size, bool)
        or not isinstance(config.min_train_size, Integral)
        or config.min_train_size < 1
    ):
        raise ValueError("min_train_size must be a positive integer when provided")
    if config.expected_contrast_sign not in (-1, 1):
        raise ValueError("expected_contrast_sign must be either -1 or 1")
    if not 0 < config.selection_quantile < 1:
        raise ValueError("selection_quantile must be strictly between zero and one")
    if not 0 < config.confidence_level < 1:
        raise ValueError("confidence_level must be strictly between zero and one")
    if isinstance(config.seed, bool) or not isinstance(config.seed, Integral):
        raise ValueError("seed must be an integer")


def _validate_observations(observations: object) -> pl.DataFrame:
    if not isinstance(observations, pl.DataFrame):
        raise TypeError("observations must be a Polars DataFrame")
    required = ("symbol", "ts", "signal", "target")
    missing = [name for name in required if name not in observations.columns]
    if missing:
        raise ValueError(f"observations are missing required columns: {', '.join(missing)}")
    if observations.schema["symbol"] != pl.String:
        raise TypeError("symbol must be a String column")
    timestamp_type = observations.schema["ts"]
    if not isinstance(timestamp_type, pl.Datetime) or timestamp_type.time_zone != "UTC":
        raise TypeError("ts must be a UTC Datetime column")
    for name in ("signal", "target"):
        dtype = observations.schema[name]
        if not dtype.is_numeric() or dtype == pl.Boolean:
            raise TypeError(f"{name} must be a numeric column")
    return observations


def _complete_observations(observations: pl.DataFrame) -> pl.DataFrame:
    return (
        observations.select("symbol", "ts", "signal", "target")
        .drop_nulls()
        .filter(pl.col("signal").is_finite() & pl.col("target").is_finite())
        .sort(["ts", "symbol"])
        .with_columns(
            pl.col("signal").cast(pl.Float64),
            pl.col("target").cast(pl.Float64),
        )
    )


def _insufficient(
    coverage: UmEvidenceCoverage,
    reason: str,
    folds: tuple[FoldContrast, ...] = (),
) -> UmEvidenceResult:
    return UmEvidenceResult(
        disposition="insufficient_data",
        reason=reason,
        coverage=coverage,
        fold_contrasts=folds,
        observed_contrast=None,
        null_contrast=None,
        control_contrast=None,
        bootstrap_interval=None,
        promotion_evidence=None,
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    location = (len(ordered) - 1) * probability
    lower = int(location)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def _oriented_contrast(
    predictors: list[float | None],
    targets: list[float],
    lower_threshold: float,
    upper_threshold: float,
    orientation: int,
) -> tuple[float, int, int] | None:
    top = [target for predictor, target in zip(predictors, targets) if predictor is not None and predictor >= upper_threshold]
    bottom = [target for predictor, target in zip(predictors, targets) if predictor is not None and predictor <= lower_threshold]
    if not top or not bottom:
        return None
    return orientation * (fmean(top) - fmean(bottom)), len(top), len(bottom)


def _block_permute(values: list[float], block_size: int, rng: random.Random) -> list[float]:
    """Permute contiguous signal blocks while retaining each block's ordering."""
    blocks = [values[start : start + block_size] for start in range(0, len(values), block_size)]
    order = list(range(len(blocks)))
    rng.shuffle(order)
    if len(order) > 1 and order == list(range(len(blocks))):
        order = order[1:] + order[:1]
    return [value for index in order for value in blocks[index]]


def _with_rolling_vol_control(frame: pl.DataFrame, window: int) -> pl.DataFrame:
    """Attach prior-only mean forward RV per symbol, never including same-time RV."""
    controls: list[float | None] = [None] * frame.height
    symbols = frame.get_column("symbol").to_list()
    timestamps = frame.get_column("ts").to_list()
    targets = frame.get_column("target").to_list()
    history: dict[str, list[float]] = {}
    index = 0
    while index < frame.height:
        symbol = symbols[index]
        timestamp = timestamps[index]
        end = index + 1
        while end < frame.height and symbols[end] == symbol and timestamps[end] == timestamp:
            end += 1
        past = history.setdefault(symbol, [])
        if len(past) >= window:
            value = fmean(past[-window:])
            for row in range(index, end):
                controls[row] = value
        past.extend(float(targets[row]) for row in range(index, end))
        index = end
    return frame.with_columns(pl.Series("__rolling_vol_control", controls, dtype=pl.Float64))


def _with_fold_rolling_vol_control(
    train: pl.DataFrame, test: pl.DataFrame, window: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build a fold's controls using training targets only.

    Training rows retain their prior-only controls.  Every test-row control is
    frozen at the final per-symbol training history, so no held-out target can
    influence control group membership.
    """
    controlled_train = _with_rolling_vol_control(train, window)
    history: dict[str, list[float]] = {}
    train_symbols = train.get_column("symbol").to_list()
    train_timestamps = train.get_column("ts").to_list()
    train_targets = train.get_column("target").to_list()
    index = 0
    while index < train.height:
        symbol = train_symbols[index]
        timestamp = train_timestamps[index]
        end = index + 1
        while (
            end < train.height
            and train_symbols[end] == symbol
            and train_timestamps[end] == timestamp
        ):
            end += 1
        history.setdefault(symbol, []).extend(
            float(train_targets[row]) for row in range(index, end)
        )
        index = end

    controls: list[float | None] = [None] * test.height
    test_symbols = test.get_column("symbol").to_list()
    for row, symbol in enumerate(test_symbols):
        past = history.get(symbol, [])
        if len(past) >= window:
            controls[row] = fmean(past[-window:])
    return controlled_train, test.with_columns(
        pl.Series("__rolling_vol_control", controls, dtype=pl.Float64)
    )


def _fold_values(frame: pl.DataFrame) -> tuple[list[float], list[float], list[float | None]]:
    return (
        [float(value) for value in frame.get_column("signal").to_list()],
        [float(value) for value in frame.get_column("target").to_list()],
        [
            None if value is None else float(value)
            for value in frame.get_column("__rolling_vol_control").to_list()
        ],
    )


def _fit_rolling_vol_control(
    controls: list[float | None], targets: list[float]
) -> tuple[float, float] | None:
    """Fit a finite target/control line using only one fold's training rows."""
    pairs = [
        (control, target)
        for control, target in zip(controls, targets)
        if control is not None
    ]
    if len(pairs) < 2:
        return None
    mean_control = fmean(control for control, _ in pairs)
    mean_target = fmean(target for _, target in pairs)
    denominator = sum((control - mean_control) ** 2 for control, _ in pairs)
    if denominator <= 0.0 or not isfinite(denominator):
        return (mean_target, 0.0) if isfinite(mean_target) else None
    slope = sum(
        (control - mean_control) * (target - mean_target)
        for control, target in pairs
    ) / denominator
    intercept = mean_target - slope * mean_control
    if not isfinite(intercept) or not isfinite(slope):
        return None
    return intercept, slope


def _fitted_control_contrast(
    predictors: list[float | None],
    signals: list[float],
    targets: list[float],
    lower_signal: float,
    upper_signal: float,
    orientation: int,
    fit: tuple[float, float],
) -> tuple[float, int, int] | None:
    """Contrast test residuals against the rolling-vol relationship fit on train."""
    intercept, slope = fit
    residuals = [
        None
        if predictor is None
        else residual
        if isfinite(residual := target - (intercept + slope * predictor))
        else None
        for predictor, target in zip(predictors, targets)
    ]
    return _oriented_contrast(
        signals, residuals, lower_signal, upper_signal, orientation
    )

def _moving_block_sample(
    values: list[tuple[float, int]], block_size: int, rng: random.Random
) -> list[tuple[float, int]]:
    """Draw a circular moving-block sample of the original chronological rows."""
    size = len(values)
    result: list[tuple[float, int]] = []
    while len(result) < size:
        start = rng.randrange(size)
        result.extend(values[(start + offset) % size] for offset in range(block_size))
    return result[:size]


def _bootstrap_interval(
    bootstrap_rows: tuple[tuple[tuple[float, int], ...], ...],
    config: UmEvidenceConfig,
) -> tuple[float, float] | None:
    rng = random.Random(config.seed + 10_000_019)
    samples: list[float] = []
    attempts = 0
    maximum_attempts = config.bootstrap_resamples * 20
    while len(samples) < config.bootstrap_resamples and attempts < maximum_attempts:
        attempts += 1
        fold_contrasts: list[float] = []
        for rows in bootstrap_rows:
            sampled = _moving_block_sample(list(rows), config.bootstrap_block_size, rng)
            tops = [target for target, group in sampled if group == 1]
            bottoms = [target for target, group in sampled if group == -1]
            if not tops or not bottoms:
                break
            fold_contrasts.append(
                config.expected_contrast_sign * (fmean(tops) - fmean(bottoms))
            )
        else:
            samples.append(fmean(fold_contrasts))
    if len(samples) != config.bootstrap_resamples:
        return None
    tail = (1.0 - config.confidence_level) / 2.0
    return _percentile(samples, tail), _percentile(samples, 1.0 - tail)


def analyze_um_depth_evidence(
    observations: pl.DataFrame,
    *,
    config: UmEvidenceConfig = UmEvidenceConfig(),
) -> UmEvidenceResult:
    """Derive chronological depth/RV promotion evidence from joined UM observations.

    Observed and null contrasts are evaluated only on untouched forward test folds.
    The rolling-vol relation is fitted from each fold's training targets, then
    defines frozen-control residuals for the test-fold signal contrast.
    """
    _validate_config(config)
    source = _validate_observations(observations)
    complete = _complete_observations(source)
    coverage = UmEvidenceCoverage(
        input_rows=source.height,
        complete_rows=complete.height,
        dropped_rows=source.height - complete.height,
        distinct_timestamps=complete.get_column("ts").n_unique(),
    )
    if complete.height < config.minimum_observations:
        return _insufficient(coverage, "fewer complete observations than minimum_observations")
    if coverage.distinct_timestamps < config.folds + 1:
        return _insufficient(coverage, "fewer distinct timestamps than required chronological folds")

    try:
        folds = chronological_walk_forward_folds(
            complete,
            "ts",
            folds=config.folds,
            min_train_size=config.min_train_size,
        )
    except ValueError as error:
        return _insufficient(coverage, str(error))

    fold_results: list[FoldContrast] = []
    bootstrap_rows: list[tuple[tuple[float, int], ...]] = []
    for split in folds:
        controlled_train, controlled_test = _with_fold_rolling_vol_control(
            split.train, split.test, config.rolling_vol_window
        )
        train_signal, train_target, train_control = _fold_values(controlled_train)
        test_signal, test_target, test_control = _fold_values(controlled_test)
        lower_signal = _percentile(train_signal, 1.0 - config.selection_quantile)
        upper_signal = _percentile(train_signal, config.selection_quantile)
        observed = _oriented_contrast(
            test_signal, test_target, lower_signal, upper_signal, config.expected_contrast_sign
        )
        if observed is None or min(observed[1:]) < config.minimum_selected_per_fold:
            return _insufficient(coverage, f"fold {split.fold} lacks selected signal observations", tuple(fold_results))

        control_fit = _fit_rolling_vol_control(train_control, train_target)
        if control_fit is None:
            return _insufficient(
                coverage,
                f"fold {split.fold} lacks rolling-volatility training history",
                tuple(fold_results),
            )
        control = _fitted_control_contrast(
            test_control,
            test_signal,
            test_target,
            lower_signal,
            upper_signal,
            config.expected_contrast_sign,
            control_fit,
        )
        if control is None or min(control[1:]) < config.minimum_selected_per_fold:
            return _insufficient(
                coverage,
                f"fold {split.fold} lacks selected rolling-volatility control predictions",
                tuple(fold_results),
            )

        permutation_blocks = ceil(split.test.height / config.permutation_block_size)
        if permutation_blocks < 2:
            return _insufficient(
                coverage,
                f"fold {split.fold} requires at least two permutation blocks",
                tuple(fold_results),
            )
        bootstrap_blocks = ceil(split.test.height / config.bootstrap_block_size)
        if bootstrap_blocks < 2:
            return _insufficient(
                coverage,
                f"fold {split.fold} requires at least two bootstrap blocks",
                tuple(fold_results),
            )

        permuted_signal = _block_permute(
            test_signal, config.permutation_block_size, random.Random(config.seed + split.fold)
        )
        if permuted_signal == test_signal:
            return _insufficient(
                coverage,
                f"fold {split.fold} permutation produced no signal rearrangement",
                tuple(fold_results),
            )
        null = _oriented_contrast(
            permuted_signal, test_target, lower_signal, upper_signal, config.expected_contrast_sign
        )
        if null is None or min(null[1:]) < config.minimum_selected_per_fold:
            return _insufficient(coverage, f"fold {split.fold} lacks selected permuted-null observations", tuple(fold_results))

        groups = tuple(
            (target, 1 if signal >= upper_signal else -1 if signal <= lower_signal else 0)
            for signal, target in zip(test_signal, test_target)
        )
        fold_results.append(
            FoldContrast(
                fold=split.fold,
                train_start=split.train.get_column("ts")[0],
                train_end=split.train.get_column("ts")[-1],
                test_start=split.test.get_column("ts")[0],
                test_end=split.test.get_column("ts")[-1],
                test_rows=split.test.height,
                top_count=observed[1],
                bottom_count=observed[2],
                observed_contrast=observed[0],
                null_contrast=null[0],
                control_contrast=control[0],
            )
        )
        bootstrap_rows.append(groups)

    interval = _bootstrap_interval(tuple(bootstrap_rows), config)
    if interval is None or interval[0] == interval[1]:
        return _insufficient(
            coverage,
            "moving-block bootstrap could not establish sampling uncertainty",
            tuple(fold_results),
        )
    observed_contrast = fmean(fold.observed_contrast for fold in fold_results)
    null_contrast = fmean(fold.null_contrast for fold in fold_results)
    control_contrast = fmean(fold.control_contrast for fold in fold_results)
    evidence = PromotionEvidence(
        controlled_interval_excludes_zero=interval[0] > 0.0 or interval[1] < 0.0,
        null_contrast=null_contrast,
        control_contrast=control_contrast,
    )
    positive_folds = sum(fold.observed_contrast > 0.0 for fold in fold_results)
    candidate = (
        positive_folds >= ceil(config.folds * 2.0 / 3.0)
        and evidence.controlled_interval_excludes_zero
        and observed_contrast >= null_contrast
        and observed_contrast >= control_contrast
    )
    return UmEvidenceResult(
        disposition="candidate" if candidate else "rejected",
        reason=None,
        coverage=coverage,
        fold_contrasts=tuple(fold_results),
        observed_contrast=observed_contrast,
        null_contrast=null_contrast,
        control_contrast=control_contrast,
        bootstrap_interval=interval,
        promotion_evidence=evidence,
    )
