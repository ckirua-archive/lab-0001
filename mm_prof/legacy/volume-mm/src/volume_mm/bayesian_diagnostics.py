"""Deterministic evaluation primitives for Bayesian fair-value research.

These helpers deliberately operate on already-aligned decision snapshots.  They do not fit
models, select hyperparameters, or construct targets: callers must compute each posterior
using only information available at its decision time.  The functions make that separation
explicit by validating all aligned vectors and by constructing only chronological,
expanding-window outer folds.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class CredibleIntervalMetrics:
    """Weighted empirical calibration of equal-tail credible intervals.

    ``coverage_error`` is empirical coverage minus ``nominal_coverage``; positive values
    indicate conservative intervals.  ``total_weight`` preserves the supplied volume total,
    while all reported rates use internally normalized weights.
    """

    observation_count: int
    total_weight: float
    nominal_coverage: float
    empirical_coverage: float
    coverage_error: float
    mean_interval_width: float


@dataclass(frozen=True, slots=True)
class ProperScoreMetrics:
    """Volume-weighted logarithmic score for full predictive distributions.

    ``weighted_log_score`` is larger-is-better.  Its negation,
    ``weighted_negative_log_likelihood``, is the conventional smaller-is-better proper
    score.  Log probabilities may be log *bin masses* or log densities, provided every
    evaluated forecast uses the same convention.
    """

    observation_count: int
    total_weight: float
    weighted_log_score: float
    weighted_negative_log_likelihood: float


@dataclass(frozen=True, slots=True)
class PointForecastMetrics:
    """Volume-weighted point-forecast errors for a common target vector."""

    observation_count: int
    total_weight: float
    mean_absolute_error: float
    mean_squared_error: float
    root_mean_squared_error: float
    signed_bias: float


@dataclass(frozen=True, slots=True)
class PointForecastDelta:
    """Posterior metric minus a benchmark metric; negative error deltas are improvements."""

    mean_absolute_error: float
    mean_squared_error: float
    root_mean_squared_error: float
    signed_bias: float


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Posterior fair-value accuracy beside same-snapshot POC and VWAP baselines."""

    posterior: PointForecastMetrics
    poc: PointForecastMetrics
    vwap: PointForecastMetrics
    posterior_minus_poc: PointForecastDelta
    posterior_minus_vwap: PointForecastDelta


@dataclass(frozen=True, slots=True)
class FairValueEvaluation:
    """Point-baseline comparison and a full-posterior logarithmic score."""

    benchmark_comparison: BenchmarkComparison
    posterior_log_score: ProperScoreMetrics


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """One expanding, chronological outer fold represented by half-open index ranges.

    The training range is ``[training_start, training_stop)`` and the test range is
    ``[test_start, test_stop)``.  Since ``training_stop == test_start``, a test session can
    never enter its own fit.  Use these ranges to index the same session-close sequence that
    was passed to :func:`walk_forward_folds`.
    """

    fold_index: int
    training_start: int
    training_stop: int
    test_start: int
    test_stop: int
    training_end_time_ms: int
    test_start_time_ms: int
    test_end_time_ms: int

    def __post_init__(self) -> None:
        if self.fold_index < 0:
            raise ValueError("fold_index must be non-negative")
        if self.training_start != 0 or self.training_stop <= self.training_start:
            raise ValueError("training range must be non-empty and begin at zero")
        if self.test_start != self.training_stop or self.test_stop <= self.test_start:
            raise ValueError("test range must immediately follow a non-empty training range")
        if not self.training_end_time_ms < self.test_start_time_ms <= self.test_end_time_ms:
            raise ValueError("fold timestamps must be strictly chronological")

    @property
    def training_size(self) -> int:
        """Number of completed sessions available for fitting this fold."""
        return self.training_stop - self.training_start

    @property
    def test_size(self) -> int:
        """Number of chronologically subsequent sessions evaluated in this fold."""
        return self.test_stop - self.test_start


def _as_float_vector(values: Iterable[float] | np.ndarray, name: str) -> np.ndarray:
    """Return a finite one-dimensional float vector without accepting scalar/bool inputs."""
    try:
        raw = values if isinstance(values, np.ndarray) else tuple(values)
        array = np.asarray(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional numeric iterable") from error
    if array.ndim != 1 or array.size == 0 or np.issubdtype(array.dtype, np.bool_):
        raise ValueError(f"{name} must be a non-empty one-dimensional numeric iterable")
    try:
        result = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional numeric iterable") from error
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(result)


def _normalized_weights(
    weights: Iterable[float] | np.ndarray | None, observation_count: int
) -> tuple[np.ndarray, float]:
    if weights is None:
        return np.full(observation_count, 1.0 / observation_count, dtype=np.float64), float(observation_count)
    values = _as_float_vector(weights, "weights")
    if values.size != observation_count:
        raise ValueError("weights must have the same length as observations")
    if np.any(values < 0.0):
        raise ValueError("weights must be non-negative")
    total = float(values.sum())
    if not isfinite(total) or total <= 0.0:
        raise ValueError("weights must have a positive finite total")
    return values / total, total


def _aligned_vectors(
    target_values: Iterable[float] | np.ndarray,
    named_values: tuple[tuple[str, Iterable[float] | np.ndarray], ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    targets = _as_float_vector(target_values, "target_values")
    results: list[np.ndarray] = []
    for name, values in named_values:
        result = _as_float_vector(values, name)
        if result.size != targets.size:
            raise ValueError(f"{name} must have the same length as target_values")
        results.append(result)
    return targets, tuple(results)


def evaluate_credible_intervals(
    target_values: Iterable[float] | np.ndarray,
    lower_bounds: Iterable[float] | np.ndarray,
    upper_bounds: Iterable[float] | np.ndarray,
    nominal_coverage: float,
    *,
    weights: Iterable[float] | np.ndarray | None = None,
) -> CredibleIntervalMetrics:
    """Measure weighted empirical coverage of aligned posterior credible intervals.

    Endpoints are inclusive, so a target exactly on either credible bound is covered.  The
    supplied weights may be raw volume weights; they are normalized once for all rates.
    """
    if isinstance(nominal_coverage, bool) or not isinstance(nominal_coverage, (int, float)):
        raise ValueError("nominal_coverage must be a finite number in (0, 1)")
    nominal = float(nominal_coverage)
    if not isfinite(nominal) or not 0.0 < nominal < 1.0:
        raise ValueError("nominal_coverage must be a finite number in (0, 1)")
    targets, (lower, upper) = _aligned_vectors(
        target_values, (("lower_bounds", lower_bounds), ("upper_bounds", upper_bounds))
    )
    if np.any(lower > upper):
        raise ValueError("lower_bounds cannot exceed upper_bounds")
    normalized_weights, total_weight = _normalized_weights(weights, targets.size)
    covered = (lower <= targets) & (targets <= upper)
    coverage = float(np.dot(normalized_weights, covered))
    mean_width = float(np.dot(normalized_weights, upper - lower))
    return CredibleIntervalMetrics(
        observation_count=targets.size,
        total_weight=total_weight,
        nominal_coverage=nominal,
        empirical_coverage=coverage,
        coverage_error=coverage - nominal,
        mean_interval_width=mean_width,
    )


def weighted_negative_log_likelihood(
    log_predictive_probabilities: Iterable[float] | np.ndarray,
    *,
    weights: Iterable[float] | np.ndarray | None = None,
) -> ProperScoreMetrics:
    """Return normalized volume-weighted log score and negative log likelihood.

    Each input is the log predictive probability assigned to its realised target.  Supplying
    log bin masses is recommended for price-profile distributions because it avoids comparing
    incompatible point-density approximations across different tick widths.
    """
    log_probabilities = _as_float_vector(log_predictive_probabilities, "log_predictive_probabilities")
    normalized_weights, total_weight = _normalized_weights(weights, log_probabilities.size)
    log_score = float(np.dot(normalized_weights, log_probabilities))
    return ProperScoreMetrics(
        observation_count=log_probabilities.size,
        total_weight=total_weight,
        weighted_log_score=log_score,
        weighted_negative_log_likelihood=-log_score,
    )


def _point_forecast_metrics(
    target_values: np.ndarray, forecast_values: np.ndarray, normalized_weights: np.ndarray, total_weight: float
) -> PointForecastMetrics:
    residual = forecast_values - target_values
    absolute_error = float(np.dot(normalized_weights, np.abs(residual)))
    squared_error = float(np.dot(normalized_weights, residual * residual))
    return PointForecastMetrics(
        observation_count=target_values.size,
        total_weight=total_weight,
        mean_absolute_error=absolute_error,
        mean_squared_error=squared_error,
        root_mean_squared_error=float(np.sqrt(squared_error)),
        signed_bias=float(np.dot(normalized_weights, residual)),
    )


def _point_delta(posterior: PointForecastMetrics, benchmark: PointForecastMetrics) -> PointForecastDelta:
    return PointForecastDelta(
        mean_absolute_error=posterior.mean_absolute_error - benchmark.mean_absolute_error,
        mean_squared_error=posterior.mean_squared_error - benchmark.mean_squared_error,
        root_mean_squared_error=posterior.root_mean_squared_error - benchmark.root_mean_squared_error,
        signed_bias=posterior.signed_bias - benchmark.signed_bias,
    )


def compare_point_forecasts(
    target_values: Iterable[float] | np.ndarray,
    posterior_fair_values: Iterable[float] | np.ndarray,
    poc_values: Iterable[float] | np.ndarray,
    vwap_values: Iterable[float] | np.ndarray,
    *,
    weights: Iterable[float] | np.ndarray | None = None,
) -> BenchmarkComparison:
    """Compare posterior fair values with POC and VWAP at identical decisions and targets.

    All input vectors must have one row per eligible snapshot in exactly the same order.  This
    alignment requirement prevents an apparent benchmark gain from comparing different target
    windows or different volume weights.
    """
    targets, (posterior_values, poc, vwap) = _aligned_vectors(
        target_values,
        (
            ("posterior_fair_values", posterior_fair_values),
            ("poc_values", poc_values),
            ("vwap_values", vwap_values),
        ),
    )
    normalized_weights, total_weight = _normalized_weights(weights, targets.size)
    posterior = _point_forecast_metrics(targets, posterior_values, normalized_weights, total_weight)
    poc_metrics = _point_forecast_metrics(targets, poc, normalized_weights, total_weight)
    vwap_metrics = _point_forecast_metrics(targets, vwap, normalized_weights, total_weight)
    return BenchmarkComparison(
        posterior=posterior,
        poc=poc_metrics,
        vwap=vwap_metrics,
        posterior_minus_poc=_point_delta(posterior, poc_metrics),
        posterior_minus_vwap=_point_delta(posterior, vwap_metrics),
    )


def evaluate_fair_value_forecasts(
    target_values: Iterable[float] | np.ndarray,
    posterior_fair_values: Iterable[float] | np.ndarray,
    posterior_log_predictive_probabilities: Iterable[float] | np.ndarray,
    poc_values: Iterable[float] | np.ndarray,
    vwap_values: Iterable[float] | np.ndarray,
    *,
    weights: Iterable[float] | np.ndarray | None = None,
) -> FairValueEvaluation:
    """Evaluate a posterior's point estimate and full distribution on the same snapshots."""
    targets, (posterior_values, log_probabilities, poc, vwap) = _aligned_vectors(
        target_values,
        (
            ("posterior_fair_values", posterior_fair_values),
            ("posterior_log_predictive_probabilities", posterior_log_predictive_probabilities),
            ("poc_values", poc_values),
            ("vwap_values", vwap_values),
        ),
    )
    # Reuse public evaluators so their validation and metric definitions cannot drift.
    comparison = compare_point_forecasts(targets, posterior_values, poc, vwap, weights=weights)
    score = weighted_negative_log_likelihood(log_probabilities, weights=weights)
    return FairValueEvaluation(benchmark_comparison=comparison, posterior_log_score=score)


def _session_close_times(session_close_times_ms: Iterable[int] | np.ndarray) -> np.ndarray:
    try:
        raw = session_close_times_ms if isinstance(session_close_times_ms, np.ndarray) else tuple(session_close_times_ms)
        array = np.asarray(raw)
    except (TypeError, ValueError) as error:
        raise ValueError("session_close_times_ms must be a one-dimensional integer iterable") from error
    if array.ndim != 1 or array.size == 0 or np.issubdtype(array.dtype, np.bool_):
        raise ValueError("session_close_times_ms must be a non-empty one-dimensional integer iterable")
    try:
        values = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("session_close_times_ms must be a one-dimensional integer iterable") from error
    if not np.all(np.isfinite(values)) or not np.all(values > 0.0) or not np.all(values == np.floor(values)):
        raise ValueError("session_close_times_ms must contain positive finite integer timestamps")
    if np.any(values[1:] <= values[:-1]):
        raise ValueError("session_close_times_ms must be strictly increasing")
    int_values = values.astype(np.int64)
    if not np.all(int_values.astype(np.float64) == values):
        raise ValueError("session_close_times_ms must fit exactly in signed 64-bit integers")
    return int_values


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def walk_forward_folds(
    session_close_times_ms: Iterable[int] | np.ndarray,
    *,
    initial_training_sessions: int = 120,
    test_block_size: int = 20,
) -> tuple[WalkForwardFold, ...]:
    """Build expanding outer folds from strictly increasing completed-session close times.

    Each fold trains on every completed session before a contiguous test block.  Incomplete
    trailing blocks are excluded rather than scored, so every returned fold has identical test
    size.  Callers must fit all parameters and residual intervals using only each fold's
    training range before scoring its test range.
    """
    closes = _session_close_times(session_close_times_ms)
    initial_size = _positive_integer(initial_training_sessions, "initial_training_sessions")
    block_size = _positive_integer(test_block_size, "test_block_size")
    if closes.size < initial_size + block_size:
        raise ValueError("at least initial_training_sessions plus one full test block is required")
    fold_count = (closes.size - initial_size) // block_size
    folds: list[WalkForwardFold] = []
    for fold_index in range(fold_count):
        training_stop = initial_size + fold_index * block_size
        test_stop = training_stop + block_size
        folds.append(
            WalkForwardFold(
                fold_index=fold_index,
                training_start=0,
                training_stop=training_stop,
                test_start=training_stop,
                test_stop=test_stop,
                training_end_time_ms=int(closes[training_stop - 1]),
                test_start_time_ms=int(closes[training_stop]),
                test_end_time_ms=int(closes[test_stop - 1]),
            )
        )
    return tuple(folds)


__all__ = [
    "BenchmarkComparison",
    "CredibleIntervalMetrics",
    "FairValueEvaluation",
    "PointForecastDelta",
    "PointForecastMetrics",
    "ProperScoreMetrics",
    "WalkForwardFold",
    "compare_point_forecasts",
    "evaluate_credible_intervals",
    "evaluate_fair_value_forecasts",
    "walk_forward_folds",
    "weighted_negative_log_likelihood",
]
