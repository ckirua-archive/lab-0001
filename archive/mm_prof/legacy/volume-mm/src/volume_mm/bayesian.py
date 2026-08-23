"""Sequential empirical-Bayes fair value with a Normal-Inverse-Gamma posterior.

This module intentionally treats volume as an importance weight rather than as a count of
independent prints.  At every update it recomputes the Kish effective sample size from all
prints observed so far, so a single very large print cannot manufacture arbitrary posterior
confidence.  Callers provide only newly arrived prints to :func:`update`; the immutable state
contains the sufficient statistics of earlier prints and never needs future observations.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, isfinite, lgamma, log, log1p, sqrt
from statistics import NormalDist

import numpy as np


_NORMAL = NormalDist()


def _finite_number(value: float, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not isfinite(result) or (positive and result <= 0.0) or (nonnegative and result < 0.0):
        qualifier = "positive" if positive else "non-negative" if nonnegative else "finite"
        raise ValueError(f"{name} must be a finite, {qualifier} number")
    return result


def _as_vector(values: Iterable[float] | np.ndarray, name: str) -> np.ndarray:
    try:
        result = np.asarray(values if isinstance(values, np.ndarray) else tuple(values), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional numeric iterable") from error
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional numeric iterable")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(result)


def _weighted_batch(prices: Iterable[float] | np.ndarray, weights: Iterable[float] | np.ndarray) -> tuple[float, float, float, float]:
    """Return raw total, squared total, weighted mean, and centred raw sum of squares."""
    price_array = _as_vector(prices, "prices")
    weight_array = _as_vector(weights, "weights")
    if price_array.size != weight_array.size:
        raise ValueError("prices and weights must have the same length")
    if np.any(weight_array < 0.0):
        raise ValueError("weights must be finite and non-negative")
    total = float(weight_array.sum())
    if not isfinite(total) or total <= 0.0:
        raise ValueError("an update requires positive total weight")
    squared_total = float(np.dot(weight_array, weight_array))
    if not isfinite(squared_total) or squared_total <= 0.0:
        raise ValueError("weights cannot be normalized safely")
    mean = float(np.dot(weight_array, price_array) / total)
    if not isfinite(mean):
        raise ValueError("weighted price mean is not finite")
    deviation = price_array - mean
    sum_squares = float(np.dot(weight_array, deviation * deviation))
    if not isfinite(sum_squares) or sum_squares < 0.0:
        raise ValueError("weighted price variance is not finite")
    return total, squared_total, mean, sum_squares


@dataclass(frozen=True, slots=True)
class NormalInverseGammaPrior:
    """A proper Normal-Inverse-Gamma prior on a session's latent fair value.

    ``mean_precision`` is the supplied prior effective sample size.  ``shape`` must exceed
    one because this API reports a posterior variance; ``scale / (shape - 1)`` is the prior
    expected latent variance.
    """

    mean: float
    mean_precision: float
    shape: float
    scale: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _finite_number(self.mean, "mean"))
        object.__setattr__(self, "mean_precision", _finite_number(self.mean_precision, "mean_precision", positive=True))
        shape = _finite_number(self.shape, "shape", positive=True)
        if shape <= 1.0:
            raise ValueError("shape must exceed one to define a posterior variance")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "scale", _finite_number(self.scale, "scale", positive=True))

    @property
    def latent_variance(self) -> float:
        """Prior expectation of the latent observation variance."""
        return self.scale / (self.shape - 1.0)


@dataclass(frozen=True, slots=True)
class CohortSummary:
    """A completed historical cohort member used to form an empirical prior.

    The summary must have been calculated from a completed session before the target session;
    this value object deliberately has no data access capability, so it cannot query future
    observations on a caller's behalf.
    """

    mean: float
    variance: float
    effective_sample_size: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _finite_number(self.mean, "mean"))
        object.__setattr__(self, "variance", _finite_number(self.variance, "variance", nonnegative=True))
        object.__setattr__(
            self,
            "effective_sample_size",
            _finite_number(self.effective_sample_size, "effective_sample_size", positive=True),
        )


def empirical_prior_from_cohort(
    summaries: Iterable[CohortSummary],
    *,
    prior_effective_sample_size: float = 20.0,
    prior_shape: float = 3.0,
) -> NormalInverseGammaPrior:
    """Construct a prior from already-computed, historical cohort summaries.

    Each summary is weighted by its effective sample size.  The prior variance includes both
    within-session uncertainty and dispersion between completed-session centroids.  The caller
    owns cohort eligibility and chronology; this pure function consumes no source data and
    therefore cannot introduce look-ahead.
    """
    cohort = tuple(summaries)
    if not cohort:
        raise ValueError("at least one historical cohort summary is required")
    if not all(isinstance(summary, CohortSummary) for summary in cohort):
        raise TypeError("summaries must contain only CohortSummary instances")
    precision = _finite_number(prior_effective_sample_size, "prior_effective_sample_size", positive=True)
    shape = _finite_number(prior_shape, "prior_shape", positive=True)
    if shape <= 1.0:
        raise ValueError("prior_shape must exceed one to define a posterior variance")

    weights = np.fromiter((summary.effective_sample_size for summary in cohort), dtype=np.float64)
    means = np.fromiter((summary.mean for summary in cohort), dtype=np.float64)
    variances = np.fromiter((summary.variance for summary in cohort), dtype=np.float64)
    total = float(weights.sum())
    if not isfinite(total) or total <= 0.0:
        raise ValueError("historical cohort weights cannot be normalized safely")
    centre = float(np.dot(weights, means) / total)
    dispersion = float(np.dot(weights, variances + (means - centre) ** 2) / total)
    if not isfinite(dispersion) or dispersion <= 0.0:
        raise ValueError("historical cohort must have positive finite variance")
    return NormalInverseGammaPrior(centre, precision, shape, dispersion * (shape - 1.0))


@dataclass(frozen=True, slots=True)
class NormalInverseGammaState:
    """Immutable cumulative state; its fields are sufficient statistics, not raw prints."""

    prior: NormalInverseGammaPrior
    total_weight: float
    squared_weight: float
    weighted_mean: float
    weighted_square_deviation: float

    def __post_init__(self) -> None:
        if not isinstance(self.prior, NormalInverseGammaPrior):
            raise TypeError("prior must be a NormalInverseGammaPrior")
        total_weight = _finite_number(self.total_weight, "total_weight", nonnegative=True)
        squared_weight = _finite_number(self.squared_weight, "squared_weight", nonnegative=True)
        weighted_mean = _finite_number(self.weighted_mean, "weighted_mean")
        square_deviation = _finite_number(
            self.weighted_square_deviation, "weighted_square_deviation", nonnegative=True
        )
        if total_weight == 0.0:
            if squared_weight != 0.0 or square_deviation != 0.0 or weighted_mean != self.prior.mean:
                raise ValueError("an empty state must contain exactly the prior sufficient statistics")
        elif squared_weight <= 0.0:
            raise ValueError("non-empty state requires positive squared_weight")
        elif squared_weight > total_weight * total_weight and not np.isclose(
            squared_weight, total_weight * total_weight, rtol=1e-12, atol=0.0
        ):
            raise ValueError("squared_weight cannot exceed total_weight squared")
        object.__setattr__(self, "total_weight", total_weight)
        object.__setattr__(self, "squared_weight", squared_weight)
        object.__setattr__(self, "weighted_mean", weighted_mean)
        object.__setattr__(self, "weighted_square_deviation", square_deviation)

    @property
    def observed_effective_sample_size(self) -> float:
        """Kish effective sample size of all observed volume weights."""
        if self.total_weight == 0.0:
            return 0.0
        return self.total_weight * self.total_weight / self.squared_weight

    @property
    def mean_precision(self) -> float:
        return self.prior.mean_precision + self.observed_effective_sample_size

    @property
    def mean(self) -> float:
        effective_size = self.observed_effective_sample_size
        if effective_size == 0.0:
            return self.prior.mean
        return (
            self.prior.mean_precision * self.prior.mean + effective_size * self.weighted_mean
        ) / self.mean_precision

    @property
    def shape(self) -> float:
        return self.prior.shape + 0.5 * self.observed_effective_sample_size

    @property
    def scale(self) -> float:
        effective_size = self.observed_effective_sample_size
        if effective_size == 0.0:
            return self.prior.scale
        between = self.prior.mean_precision * effective_size / self.mean_precision
        return self.prior.scale + 0.5 * (
            effective_size * self.weighted_square_deviation / self.total_weight
            + between * (self.weighted_mean - self.prior.mean) ** 2
        )


def initial_state(prior: NormalInverseGammaPrior) -> NormalInverseGammaState:
    """Return the immutable state before any current-session print has arrived."""
    if not isinstance(prior, NormalInverseGammaPrior):
        raise TypeError("prior must be a NormalInverseGammaPrior")
    return NormalInverseGammaState(prior, 0.0, 0.0, prior.mean, 0.0)


def _updated_state(
    state: NormalInverseGammaState,
    batch_total: float,
    batch_squared: float,
    batch_mean: float,
    batch_deviation: float,
) -> NormalInverseGammaState:
    old_total = state.total_weight
    total = old_total + batch_total
    squared = state.squared_weight + batch_squared
    if not isfinite(total) or not isfinite(squared):
        raise ValueError("cumulative weights cannot be normalized safely")
    if old_total == 0.0:
        return NormalInverseGammaState(state.prior, total, squared, batch_mean, batch_deviation)
    difference = batch_mean - state.weighted_mean
    mean = state.weighted_mean + difference * batch_total / total
    deviation = (
        state.weighted_square_deviation
        + batch_deviation
        + difference * difference * old_total * batch_total / total
    )
    if not isfinite(mean) or not isfinite(deviation):
        raise ValueError("cumulative weighted moments are not finite")
    return NormalInverseGammaState(state.prior, total, squared, mean, max(0.0, deviation))


# Continued-fraction regularized incomplete beta, needed for Student-t intervals without SciPy.
def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d
    for step in range(1, 201):
        twice_step = 2.0 * step
        coefficient = step * (b - step) * x / ((qam + twice_step) * (a + twice_step))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + step) * (qab + step) * x / ((a + twice_step) * (qap + twice_step))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        change = d * c
        result *= change
        if abs(change - 1.0) <= 3e-14:
            return result
    return result


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = exp(a * log(x) + b * log1p(-x) - (lgamma(a) + lgamma(b) - lgamma(a + b)))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _student_t_cdf(value: float, degrees_of_freedom: float) -> float:
    if value == 0.0:
        return 0.5
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    beta = _regularized_beta(x, degrees_of_freedom / 2.0, 0.5)
    return 1.0 - 0.5 * beta if value > 0.0 else 0.5 * beta


def _student_t_quantile(probability: float, degrees_of_freedom: float) -> float:
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -_student_t_quantile(1.0 - probability, degrees_of_freedom)
    # A normal quantile gives a good bracket centre; expansion handles heavy tails exactly.
    lower = 0.0
    upper = max(1.0, _NORMAL.inv_cdf(probability))
    while _student_t_cdf(upper, degrees_of_freedom) < probability:
        upper *= 2.0
    for _ in range(80):
        midpoint = (lower + upper) * 0.5
        if _student_t_cdf(midpoint, degrees_of_freedom) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) * 0.5


@dataclass(frozen=True, slots=True)
class PosteriorResult:
    """Immutable posterior fair-value estimate and its explicit prior shrinkage."""

    state: NormalInverseGammaState
    posterior_mean: float
    posterior_variance: float
    latent_variance: float
    predictive_variance: float
    credible_interval: tuple[float, float]
    credible_mass: float
    effective_sample_size: float
    observed_weight: float
    shrinkage_weight: float
    prior_mean: float
    observed_mean: float | None

    @property
    def posterior_standard_deviation(self) -> float:
        return sqrt(self.posterior_variance)

    @property
    def data_weight(self) -> float:
        return 1.0 - self.shrinkage_weight


def posterior_result(state: NormalInverseGammaState, *, credible_mass: float = 0.95) -> PosteriorResult:
    """Materialize a fair-value result from a state without adding observations."""
    if not isinstance(state, NormalInverseGammaState):
        raise TypeError("state must be a NormalInverseGammaState")
    mass = _finite_number(credible_mass, "credible_mass")
    if not 0.0 < mass < 1.0:
        raise ValueError("credible_mass must be strictly between zero and one")
    degrees_of_freedom = 2.0 * state.shape
    latent_variance = state.scale / (state.shape - 1.0)
    posterior_variance = latent_variance / state.mean_precision
    predictive_variance = latent_variance * (state.mean_precision + 1.0) / state.mean_precision
    t_scale = sqrt(state.scale / (state.shape * state.mean_precision))
    tail_probability = (1.0 - mass) * 0.5
    quantile = _student_t_quantile(1.0 - tail_probability, degrees_of_freedom)
    interval = (state.mean - quantile * t_scale, state.mean + quantile * t_scale)
    shrinkage = state.prior.mean_precision / state.mean_precision
    return PosteriorResult(
        state=state,
        posterior_mean=state.mean,
        posterior_variance=posterior_variance,
        latent_variance=latent_variance,
        predictive_variance=predictive_variance,
        credible_interval=interval,
        credible_mass=mass,
        effective_sample_size=state.observed_effective_sample_size,
        observed_weight=state.total_weight,
        shrinkage_weight=shrinkage,
        prior_mean=state.prior.mean,
        observed_mean=None if state.total_weight == 0.0 else state.weighted_mean,
    )


def update(
    prior_or_state: NormalInverseGammaPrior | NormalInverseGammaState,
    prices: Iterable[float] | np.ndarray,
    weights: Iterable[float] | np.ndarray,
    *,
    credible_mass: float = 0.95,
) -> PosteriorResult:
    """Sequentially assimilate *only* the supplied newly-arrived weighted prints.

    Raw non-negative volume weights are retained as sufficient statistics and normalized to
    Kish effective sample size across the complete observed prefix.  Passing an empty array,
    mismatched arrays, non-finite values, or zero total new volume is rejected rather than
    silently creating an uninformative update.
    """
    if isinstance(prior_or_state, NormalInverseGammaPrior):
        state = initial_state(prior_or_state)
    elif isinstance(prior_or_state, NormalInverseGammaState):
        state = prior_or_state
    else:
        raise TypeError("prior_or_state must be a NormalInverseGammaPrior or NormalInverseGammaState")
    return posterior_result(_updated_state(state, *_weighted_batch(prices, weights)), credible_mass=credible_mass)


class SequentialFairValueUpdater:
    """Stateful session adapter that rejects out-of-order event-time batches.

    An event time may repeat (multiple prints in the same millisecond), but it may never move
    backwards.  The update checks ordering before touching the immutable state, so a rejected
    batch leaves the previously published posterior unchanged.
    """

    __slots__ = ("_state", "_last_event_time_ms", "_credible_mass")

    def __init__(self, prior: NormalInverseGammaPrior, *, credible_mass: float = 0.95) -> None:
        self._state = initial_state(prior)
        self._last_event_time_ms: int | None = None
        # Validate once with the same public path used for every snapshot.
        self._credible_mass = posterior_result(self._state, credible_mass=credible_mass).credible_mass

    @property
    def state(self) -> NormalInverseGammaState:
        return self._state

    @property
    def last_event_time_ms(self) -> int | None:
        return self._last_event_time_ms

    @property
    def result(self) -> PosteriorResult:
        return posterior_result(self._state, credible_mass=self._credible_mass)

    def update(
        self,
        event_time_ms: int,
        prices: Iterable[float] | np.ndarray,
        weights: Iterable[float] | np.ndarray,
    ) -> PosteriorResult:
        if isinstance(event_time_ms, bool) or not isinstance(event_time_ms, int) or event_time_ms < 0:
            raise ValueError("event_time_ms must be a non-negative UTC epoch-millisecond integer")
        if self._last_event_time_ms is not None and event_time_ms < self._last_event_time_ms:
            raise ValueError("event_time_ms cannot decrease; refusing out-of-order session prints")
        result = update(self._state, prices, weights, credible_mass=self._credible_mass)
        self._state = result.state
        self._last_event_time_ms = event_time_ms
        return result


__all__ = [
    "CohortSummary",
    "NormalInverseGammaPrior",
    "NormalInverseGammaState",
    "PosteriorResult",
    "SequentialFairValueUpdater",
    "empirical_prior_from_cohort",
    "initial_state",
    "posterior_result",
    "update",
]
