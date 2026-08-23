"""Chronological walk-forward evaluation for market-making signals.

The evaluator deliberately treats every input as one market.  A signal is active
where its exposure is non-zero; the sign of that exposure turns market returns
into directional returns.  Decisions are made exclusively from the aggregate of
non-overlapping out-of-sample test windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np


WalkForwardMode = Literal["expanding", "rolling"]


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Index-based chronological split parameters.

    ``embargo_samples`` and ``lookahead_samples`` are both excluded between a
    fold's training and test observations.  The latter makes room for a forward
    target whose terminal price is strictly later than its feature timestamp.
    Test windows cannot overlap: this makes their concatenation a genuine,
    once-observed out-of-sample distribution.
    """

    mode: WalkForwardMode
    min_train_samples: int
    test_samples: int
    step_samples: int | None = None
    rolling_train_samples: int | None = None
    embargo_samples: int = 0
    lookahead_samples: int = 1
    min_bucket_samples: int = 1

    def __post_init__(self) -> None:
        if self.mode not in ("expanding", "rolling"):
            raise ValueError("mode must be 'expanding' or 'rolling'")
        if self.min_train_samples < 1:
            raise ValueError("min_train_samples must be positive")
        if self.test_samples < 1:
            raise ValueError("test_samples must be positive")
        step = self.test_samples if self.step_samples is None else self.step_samples
        if step < self.test_samples:
            raise ValueError("step_samples must be at least test_samples to prevent overlapping tests")
        if self.embargo_samples < 0:
            raise ValueError("embargo_samples must be non-negative")
        if self.lookahead_samples < 1:
            raise ValueError("lookahead_samples must be positive for strictly later forward targets")
        if self.min_bucket_samples < 1:
            raise ValueError("min_bucket_samples must be positive")
        if self.mode == "rolling":
            if self.rolling_train_samples is None:
                raise ValueError("rolling_train_samples is required for rolling mode")
            if self.rolling_train_samples < self.min_train_samples:
                raise ValueError("rolling_train_samples must be at least min_train_samples")
        elif self.rolling_train_samples is not None:
            raise ValueError("rolling_train_samples is valid only for rolling mode")

    @property
    def effective_step_samples(self) -> int:
        """Return the validated test-origin step."""
        return self.test_samples if self.step_samples is None else self.step_samples


@dataclass(frozen=True, slots=True)
class OOSDecisionRules:
    """Distribution gates applied only to the final out-of-sample metrics."""

    min_out_of_sample_samples: int = 1
    minimum_mean_return: float | None = None
    minimum_return_lower_tail: float | None = None
    minimum_fill_probability: float | None = None
    maximum_mean_adverse_selection: float | None = None

    def __post_init__(self) -> None:
        if self.min_out_of_sample_samples < 1:
            raise ValueError("min_out_of_sample_samples must be positive")
        for name in (
            "minimum_mean_return",
            "minimum_return_lower_tail",
            "minimum_fill_probability",
            "maximum_mean_adverse_selection",
        ):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite when supplied")
        if self.minimum_fill_probability is not None and not 0.0 <= self.minimum_fill_probability <= 1.0:
            raise ValueError("minimum_fill_probability must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class WalkForwardSplit:
    """One immutable, ordered train/gap/test partition for one market."""

    fold: int
    market_id: str
    train_indices: np.ndarray
    gap_indices: np.ndarray
    test_indices: np.ndarray

    def __post_init__(self) -> None:
        if not self.market_id:
            raise ValueError("market_id must be non-empty")
        for name in ("train_indices", "gap_indices", "test_indices"):
            values = getattr(self, name)
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"{name} must be a one-dimensional integer array")
            if values.size and np.any(values[1:] <= values[:-1]):
                raise ValueError(f"{name} must be strictly increasing")
            values.setflags(write=False)
        if not self.train_indices.size or not self.test_indices.size:
            raise ValueError("train_indices and test_indices must be non-empty")
        if self.train_indices[-1] >= self.test_indices[0]:
            raise ValueError("training observations must strictly precede test observations")
        if self.gap_indices.size:
            if self.train_indices[-1] >= self.gap_indices[0] or self.gap_indices[-1] >= self.test_indices[0]:
                raise ValueError("gap observations must lie strictly between training and test observations")


@dataclass(frozen=True, slots=True)
class DistributionMetrics:
    """Compact empirical distribution summary including both tail quantiles."""

    samples: int
    mean: float
    standard_deviation: float
    minimum: float
    lower_tail_quantile: float
    median: float
    upper_tail_quantile: float
    maximum: float


@dataclass(frozen=True, slots=True)
class ConditionalDistributionMetrics:
    """Metrics of outcomes conditional on one signal being active."""

    returns: DistributionMetrics
    realized_volatility: DistributionMetrics
    fill_probability: DistributionMetrics
    adverse_selection: DistributionMetrics


@dataclass(frozen=True, slots=True)
class ConditionBucket:
    """Regime/session condition used to partition conditional outcomes."""

    regime: str | None
    session: str | None


@dataclass(frozen=True, slots=True)
class BucketEvaluation:
    """One regime/session conditional result; absent metrics means too few samples."""

    bucket: ConditionBucket
    active_samples: int
    metrics: ConditionalDistributionMetrics | None


@dataclass(frozen=True, slots=True)
class SignalPartitionEvaluation:
    """A signal's conditional metrics in one train or test partition."""

    signal_id: str
    active_samples: int
    metrics: ConditionalDistributionMetrics | None
    buckets: tuple[BucketEvaluation, ...]


@dataclass(frozen=True, slots=True)
class FoldEvaluation:
    """In-sample diagnostics and held-out metrics for one chronological fold."""

    split: WalkForwardSplit
    in_sample: tuple[SignalPartitionEvaluation, ...]
    out_of_sample: tuple[SignalPartitionEvaluation, ...]


@dataclass(frozen=True, slots=True)
class SignalWalkForwardResult:
    """Final strictly-OOS verdict for one stable signal identifier."""

    signal_id: str
    in_sample: tuple[SignalPartitionEvaluation, ...]
    out_of_sample: SignalPartitionEvaluation
    survives: bool
    kill_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WalkForwardEvaluation:
    """Immutable one-market evaluation with fold diagnostics and OOS verdicts."""

    market_id: str
    splits: tuple[WalkForwardSplit, ...]
    folds: tuple[FoldEvaluation, ...]
    signal_results: tuple[SignalWalkForwardResult, ...]


def _validate_market_id(market_id: str) -> str:
    if not isinstance(market_id, str) or not market_id.strip():
        raise ValueError("market_id must be one non-empty market identifier; mixed markets are not supported")
    return market_id


def _timestamps(values: Sequence[object] | np.ndarray) -> np.ndarray:
    timestamps = np.asarray(values)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("timestamps must be a non-empty one-dimensional array")
    if timestamps.dtype.kind in "iuf":
        if not np.isfinite(timestamps).all():
            raise ValueError("timestamps must be finite")
    elif timestamps.dtype.kind == "M":
        if np.isnat(timestamps).any():
            raise ValueError("timestamps must not contain NaT")
    elif timestamps.dtype.kind not in "SU":
        raise ValueError("timestamps must use a numeric, datetime64, or string dtype")
    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("timestamps must be nondecreasing")
    return timestamps


def _outcome(name: str, values: Sequence[float] | np.ndarray, length: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size != length:
        raise ValueError(f"{name} must be one-dimensional with the same length as timestamps")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _signals(values: Sequence[Sequence[float]] | np.ndarray, length: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != length:
        raise ValueError("signal_values must have shape (observations, signals)")
    if array.shape[1] == 0:
        raise ValueError("signal_values must contain at least one signal")
    if not np.isfinite(array).all():
        raise ValueError("signal_values must contain only finite values")
    return array


def _signal_ids(values: Sequence[str], count: int) -> tuple[str, ...]:
    ids = tuple(values)
    if len(ids) != count or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("signal_ids must be non-empty strings matching signal_values columns")
    if len(set(ids)) != len(ids):
        raise ValueError("signal_ids must be unique")
    return ids


def _labels(name: str, values: Sequence[object] | np.ndarray | None, length: int) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values)
    if array.ndim != 1 or array.size != length:
        raise ValueError(f"{name} must be one-dimensional with the same length as timestamps")
    if array.dtype.kind in "f" and not np.isfinite(array).all():
        raise ValueError(f"{name} must not contain NaN or infinity")
    if array.dtype.kind == "M" and np.isnat(array).any():
        raise ValueError(f"{name} must not contain NaT")
    if array.dtype.kind == "O" and any(value is None for value in array):
        raise ValueError(f"{name} must not contain null labels")
    return array


def _immutable_indices(start: int, stop: int) -> np.ndarray:
    result = np.arange(start, stop, dtype=np.int64)
    result.setflags(write=False)
    return result


def generate_walk_forward_splits(
    timestamps: Sequence[object] | np.ndarray,
    config: WalkForwardConfig,
    *,
    market_id: str,
) -> tuple[WalkForwardSplit, ...]:
    """Generate full chronological folds with an embargo plus target-lookahead gap."""
    timestamp_array = _timestamps(timestamps)
    market = _validate_market_id(market_id)
    total = timestamp_array.size
    gap_size = config.embargo_samples + config.lookahead_samples
    folds: list[WalkForwardSplit] = []
    train_stop = config.min_train_samples
    if config.mode == "rolling":
        assert config.rolling_train_samples is not None
        train_stop = config.rolling_train_samples
    fold_number = 0
    while train_stop + gap_size + config.test_samples <= total:
        train_start = 0
        if config.mode == "rolling":
            assert config.rolling_train_samples is not None
            train_start = max(0, train_stop - config.rolling_train_samples)
        test_start = train_stop + gap_size
        test_stop = test_start + config.test_samples
        folds.append(
            WalkForwardSplit(
                fold=fold_number,
                market_id=market,
                train_indices=_immutable_indices(train_start, train_stop),
                gap_indices=_immutable_indices(train_stop, test_start),
                test_indices=_immutable_indices(test_start, test_stop),
            )
        )
        fold_number += 1
        train_stop += config.effective_step_samples
    if not folds:
        raise ValueError("not enough observations for one full train/gap/test fold")
    return tuple(folds)


def _distribution(values: np.ndarray) -> DistributionMetrics:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distribution values must be non-empty and one-dimensional")
    quantiles = np.quantile(values, (0.05, 0.50, 0.95), method="linear")
    return DistributionMetrics(
        samples=int(values.size),
        mean=float(np.mean(values)),
        standard_deviation=float(np.std(values, ddof=0)),
        minimum=float(np.min(values)),
        lower_tail_quantile=float(quantiles[0]),
        median=float(quantiles[1]),
        upper_tail_quantile=float(quantiles[2]),
        maximum=float(np.max(values)),
    )


def _conditional_metrics(
    directional_returns: np.ndarray,
    realized_volatility: np.ndarray,
    fill_probability: np.ndarray,
    adverse_selection: np.ndarray,
) -> ConditionalDistributionMetrics:
    return ConditionalDistributionMetrics(
        returns=_distribution(directional_returns),
        realized_volatility=_distribution(realized_volatility),
        fill_probability=_distribution(fill_probability),
        adverse_selection=_distribution(adverse_selection),
    )


def _bucket_key(regimes: np.ndarray | None, sessions: np.ndarray | None, position: int) -> ConditionBucket:
    regime = None if regimes is None else str(regimes[position])
    session = None if sessions is None else str(sessions[position])
    return ConditionBucket(regime=regime, session=session)


def _partition_evaluation(
    *,
    signal_id: str,
    exposure: np.ndarray,
    indices: np.ndarray,
    returns: np.ndarray,
    realized_volatility: np.ndarray,
    fill_probability: np.ndarray,
    adverse_selection: np.ndarray,
    regimes: np.ndarray | None,
    sessions: np.ndarray | None,
    min_samples: int,
) -> SignalPartitionEvaluation:
    selected = indices[exposure[indices] != 0.0]
    active_samples = int(selected.size)

    def metric_for(rows: np.ndarray) -> ConditionalDistributionMetrics | None:
        if rows.size < min_samples:
            return None
        return _conditional_metrics(
            returns[rows] * np.sign(exposure[rows]),
            realized_volatility[rows],
            fill_probability[rows],
            adverse_selection[rows],
        )

    grouped: dict[ConditionBucket, list[int]] = {}
    for position in selected:
        grouped.setdefault(_bucket_key(regimes, sessions, int(position)), []).append(int(position))
    buckets = tuple(
        BucketEvaluation(
            bucket=key,
            active_samples=len(positions),
            metrics=metric_for(np.asarray(positions, dtype=np.int64)),
        )
        for key, positions in grouped.items()
    )
    return SignalPartitionEvaluation(
        signal_id=signal_id,
        active_samples=active_samples,
        metrics=metric_for(selected),
        buckets=buckets,
    )


def _decision(
    metrics: SignalPartitionEvaluation,
    rules: OOSDecisionRules,
    min_partition_samples: int,
) -> tuple[bool, tuple[str, ...]]:
    reasons: list[str] = []
    required_samples = max(rules.min_out_of_sample_samples, min_partition_samples)
    if metrics.active_samples < required_samples or metrics.metrics is None:
        reasons.append("insufficient_out_of_sample_samples")
        return False, tuple(reasons)
    outcome = metrics.metrics
    if rules.minimum_mean_return is not None and outcome.returns.mean < rules.minimum_mean_return:
        reasons.append("mean_return_below_threshold")
    if (
        rules.minimum_return_lower_tail is not None
        and outcome.returns.lower_tail_quantile < rules.minimum_return_lower_tail
    ):
        reasons.append("return_lower_tail_below_threshold")
    if (
        rules.minimum_fill_probability is not None
        and outcome.fill_probability.mean < rules.minimum_fill_probability
    ):
        reasons.append("fill_probability_below_threshold")
    if (
        rules.maximum_mean_adverse_selection is not None
        and outcome.adverse_selection.mean > rules.maximum_mean_adverse_selection
    ):
        reasons.append("adverse_selection_above_threshold")
    return not reasons, tuple(reasons)


def evaluate_walk_forward(
    timestamps: Sequence[object] | np.ndarray,
    signal_values: Sequence[Sequence[float]] | np.ndarray,
    signal_ids: Sequence[str],
    returns: Sequence[float] | np.ndarray,
    realized_volatility: Sequence[float] | np.ndarray,
    fill_probability: Sequence[float] | np.ndarray,
    adverse_selection: Sequence[float] | np.ndarray,
    config: WalkForwardConfig,
    *,
    market_id: str,
    regimes: Sequence[object] | np.ndarray | None = None,
    sessions: Sequence[object] | np.ndarray | None = None,
    decision_rules: OOSDecisionRules | None = None,
) -> WalkForwardEvaluation:
    """Evaluate directional signal outcomes without admitting future observations.

    The rows in ``signal_values`` are observations and its columns correspond to
    ``signal_ids``.  A non-zero entry activates a signal; its sign is multiplied
    by the market return, so a negative exposure is evaluated as a short.  The
    four supplied outcome arrays are contemporaneous *completed* outcomes; a
    caller must use ``lookahead_samples`` to exclude uncompleted forward labels
    from the train/test boundary.
    """
    timestamp_array = _timestamps(timestamps)
    market = _validate_market_id(market_id)
    length = timestamp_array.size
    exposures = _signals(signal_values, length)
    ids = _signal_ids(signal_ids, exposures.shape[1])
    return_array = _outcome("returns", returns, length)
    volatility_array = _outcome("realized_volatility", realized_volatility, length)
    if np.any(volatility_array < 0.0):
        raise ValueError("realized_volatility must be non-negative")
    fill_array = _outcome("fill_probability", fill_probability, length)
    if np.any((fill_array < 0.0) | (fill_array > 1.0)):
        raise ValueError("fill_probability must be in [0, 1]")
    adverse_array = _outcome("adverse_selection", adverse_selection, length)
    regime_array = _labels("regimes", regimes, length)
    session_array = _labels("sessions", sessions, length)
    rules = OOSDecisionRules() if decision_rules is None else decision_rules
    splits = generate_walk_forward_splits(timestamp_array, config, market_id=market)

    fold_results: list[FoldEvaluation] = []
    oos_indices = np.concatenate([split.test_indices for split in splits])
    per_signal_in_sample: list[list[SignalPartitionEvaluation]] = [[] for _ in ids]
    for split in splits:
        in_sample: list[SignalPartitionEvaluation] = []
        out_of_sample: list[SignalPartitionEvaluation] = []
        for column, signal_id in enumerate(ids):
            train_result = _partition_evaluation(
                signal_id=signal_id,
                exposure=exposures[:, column],
                indices=split.train_indices,
                returns=return_array,
                realized_volatility=volatility_array,
                fill_probability=fill_array,
                adverse_selection=adverse_array,
                regimes=regime_array,
                sessions=session_array,
                min_samples=config.min_bucket_samples,
            )
            test_result = _partition_evaluation(
                signal_id=signal_id,
                exposure=exposures[:, column],
                indices=split.test_indices,
                returns=return_array,
                realized_volatility=volatility_array,
                fill_probability=fill_array,
                adverse_selection=adverse_array,
                regimes=regime_array,
                sessions=session_array,
                min_samples=config.min_bucket_samples,
            )
            in_sample.append(train_result)
            out_of_sample.append(test_result)
            per_signal_in_sample[column].append(train_result)
        fold_results.append(
            FoldEvaluation(split=split, in_sample=tuple(in_sample), out_of_sample=tuple(out_of_sample))
        )

    signal_results: list[SignalWalkForwardResult] = []
    for column, signal_id in enumerate(ids):
        aggregate_oos = _partition_evaluation(
            signal_id=signal_id,
            exposure=exposures[:, column],
            indices=oos_indices,
            returns=return_array,
            realized_volatility=volatility_array,
            fill_probability=fill_array,
            adverse_selection=adverse_array,
            regimes=regime_array,
            sessions=session_array,
            min_samples=config.min_bucket_samples,
        )
        survives, reasons = _decision(aggregate_oos, rules, config.min_bucket_samples)
        signal_results.append(
            SignalWalkForwardResult(
                signal_id=signal_id,
                in_sample=tuple(per_signal_in_sample[column]),
                out_of_sample=aggregate_oos,
                survives=survives,
                kill_reasons=reasons,
            )
        )
    return WalkForwardEvaluation(
        market_id=market,
        splits=splits,
        folds=tuple(fold_results),
        signal_results=tuple(signal_results),
    )
