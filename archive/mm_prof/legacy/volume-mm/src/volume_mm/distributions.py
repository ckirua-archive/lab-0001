"""Empirical weighted price-profile distribution fitting.

The selector uses the Bayesian information criterion (BIC) computed from the
weighted average training log likelihood and Kish effective sample size.  Lower
BIC is better; :attr:`DistributionFit.score` is its negative half, so larger
scores are better.  This deliberately selects a shape from observations rather
than assuming a normal profile.  ``empirical_interval_mass`` always measures
mass directly from the supplied profile, not from the selected model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, lgamma, log, pi, sqrt
from typing import Iterable, Literal

import numpy as np


Family = Literal["normal", "skew_normal", "student_t", "gaussian_mixture"]

_LOG_2PI = log(2.0 * pi)
_SQRT_2PI = sqrt(2.0 * pi)
_MIN_SCALE_FACTOR = 1.0e-9


@dataclass(frozen=True, slots=True)
class GaussianComponent:
    """One immutable Gaussian-mixture component."""

    weight: float
    mean: float
    scale: float


@dataclass(frozen=True, slots=True)
class DistributionFit:
    """A fitted candidate selected by weighted BIC.

    ``scale`` is the weighted population standard deviation of the observed
    profile, allowing family-level diagnostics to be compared directly.  Family
    parameters are retained in ``parameters``: normal ``(location, scale)``,
    skew-normal ``(location, scale, shape)``, Student-t ``(location, scale,
    degrees_of_freedom)``, and an empty tuple for a mixture (whose parameters
    are represented by ``components``).
    """

    family: Family
    mean: float
    scale: float
    score: float
    log_likelihood: float
    effective_sample_size: float
    is_multimodal: bool
    parameters: tuple[float, ...]
    components: tuple[GaussianComponent, ...]
    value_area_mass: float | None


@dataclass(frozen=True, slots=True)
class DistributionDiagnostics:
    """Immutable diagnostics for all candidate families and the chosen fit."""

    selected: DistributionFit
    candidates: tuple[DistributionFit, ...]
    criterion: Literal["bic"]


def _as_profile_arrays(
    prices: Iterable[float] | np.ndarray,
    weights: Iterable[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous prices and normalized non-negative weights."""
    try:
        price_array = np.asarray(prices if isinstance(prices, np.ndarray) else tuple(prices), dtype=np.float64)
        weight_array = np.asarray(weights if isinstance(weights, np.ndarray) else tuple(weights), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("prices and weights must be one-dimensional numeric iterables") from error
    if price_array.ndim != 1 or weight_array.ndim != 1 or price_array.size == 0:
        raise ValueError("prices and weights must be non-empty one-dimensional arrays")
    if price_array.size != weight_array.size:
        raise ValueError("prices and weights must have the same length")
    if not np.all(np.isfinite(price_array)) or not np.all(price_array > 0.0):
        raise ValueError("prices must be finite and greater than zero")
    if not np.all(np.isfinite(weight_array)) or not np.all(weight_array >= 0.0):
        raise ValueError("weights must be finite and non-negative")
    total = float(weight_array.sum())
    if not isfinite(total) or total <= 0.0:
        raise ValueError("weights must have a positive finite total")
    return np.ascontiguousarray(price_array), np.ascontiguousarray(weight_array / total)


def _validate_interval(value_area: tuple[float, float] | None) -> tuple[float, float] | None:
    if value_area is None:
        return None
    if not isinstance(value_area, tuple) or len(value_area) != 2:
        raise ValueError("value_area must be a (low, high) tuple")
    low, high = value_area
    if isinstance(low, bool) or isinstance(high, bool):
        raise ValueError("value_area bounds must be finite numbers")
    try:
        low_value, high_value = float(low), float(high)
    except (TypeError, ValueError) as error:
        raise ValueError("value_area bounds must be finite numbers") from error
    if not isfinite(low_value) or not isfinite(high_value) or low_value > high_value:
        raise ValueError("value_area must contain finite low <= high bounds")
    return low_value, high_value


def empirical_interval_mass(
    prices: Iterable[float] | np.ndarray,
    weights: Iterable[float] | np.ndarray,
    value_area: tuple[float, float],
) -> float:
    """Return normalized observed mass in the inclusive ``(low, high)`` interval."""
    price_array, normalized_weights = _as_profile_arrays(prices, weights)
    low, high = _validate_interval(value_area)  # type: ignore[misc]
    return float(normalized_weights[(price_array >= low) & (price_array <= high)].sum())


def _weighted_location_scale(prices: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    mean = float(np.dot(weights, prices))
    variance = float(np.dot(weights, (prices - mean) ** 2))
    floor = max(abs(mean), 1.0) * _MIN_SCALE_FACTOR
    return mean, max(sqrt(max(variance, 0.0)), floor)


def _effective_sample_size(weights: np.ndarray) -> float:
    return 1.0 / float(np.dot(weights, weights))


def _log_normal_pdf(values: np.ndarray, mean: float, scale: float) -> np.ndarray:
    standardized = (values - mean) / scale
    return -0.5 * standardized * standardized - log(scale) - 0.5 * _LOG_2PI


def _normal_cdf(values: np.ndarray) -> np.ndarray:
    """Vectorized Abramowitz-Stegun normal-CDF approximation without SciPy."""
    signs = np.where(values < 0.0, -1.0, 1.0)
    absolute = np.abs(values) / sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * absolute)
    polynomial = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
    erf_approximation = signs * (1.0 - polynomial * np.exp(-absolute * absolute))
    return 0.5 * (1.0 + erf_approximation)


def _weighted_log_likelihood(weights: np.ndarray, log_density: np.ndarray) -> float:
    return float(np.dot(weights, np.maximum(log_density, -745.0)))


def _bic_score(log_likelihood: float, effective_sample_size: float, parameter_count: int) -> float:
    """Return negative half BIC on a weighted-average log-likelihood scale."""
    penalty = parameter_count * log(max(effective_sample_size, 1.0)) / effective_sample_size
    return log_likelihood - 0.5 * penalty


def _fit_normal(prices: np.ndarray, weights: np.ndarray, interval_mass: float | None) -> DistributionFit:
    mean, scale = _weighted_location_scale(prices, weights)
    likelihood = _weighted_log_likelihood(weights, _log_normal_pdf(prices, mean, scale))
    effective_n = _effective_sample_size(weights)
    return DistributionFit(
        "normal", mean, scale, _bic_score(likelihood, effective_n, 2), likelihood, effective_n, False,
        (mean, scale), (), interval_mass,
    )


def _fit_skew_normal(prices: np.ndarray, weights: np.ndarray, interval_mass: float | None) -> DistributionFit:
    observed_mean, observed_scale = _weighted_location_scale(prices, weights)
    best: tuple[float, float, float, float] | None = None
    # Moment-matched locations/scales make a bounded deterministic likelihood search
    # practical while retaining an unconstrained (positive/negative) skew direction.
    for shape in np.linspace(-12.0, 12.0, 97):
        delta = float(shape / sqrt(1.0 + shape * shape))
        scale = observed_scale / sqrt(1.0 - 2.0 * delta * delta / pi)
        location = observed_mean - scale * delta * sqrt(2.0 / pi)
        standardized = (prices - location) / scale
        log_density = _log_normal_pdf(prices, location, scale) + np.log(np.maximum(2.0 * _normal_cdf(shape * standardized), 1.0e-300))
        likelihood = _weighted_log_likelihood(weights, log_density)
        if best is None or likelihood > best[0]:
            best = likelihood, location, scale, float(shape)
    assert best is not None
    likelihood, location, family_scale, shape = best
    effective_n = _effective_sample_size(weights)
    return DistributionFit(
        "skew_normal", observed_mean, observed_scale, _bic_score(likelihood, effective_n, 3), likelihood,
        effective_n, False, (location, family_scale, shape), (), interval_mass,
    )


def _fit_student_t(prices: np.ndarray, weights: np.ndarray, interval_mass: float | None) -> DistributionFit:
    mean, observed_scale = _weighted_location_scale(prices, weights)
    best: tuple[float, float, float] | None = None
    for degrees_of_freedom in (2.1, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 30.0, 100.0, 1_000.0):
        family_scale = observed_scale * sqrt((degrees_of_freedom - 2.0) / degrees_of_freedom)
        standardized = (prices - mean) / family_scale
        log_density = (
            lgamma((degrees_of_freedom + 1.0) / 2.0)
            - lgamma(degrees_of_freedom / 2.0)
            - 0.5 * log(degrees_of_freedom * pi)
            - log(family_scale)
            - ((degrees_of_freedom + 1.0) / 2.0) * np.log1p(standardized * standardized / degrees_of_freedom)
        )
        likelihood = _weighted_log_likelihood(weights, log_density)
        if best is None or likelihood > best[0]:
            best = likelihood, family_scale, degrees_of_freedom
    assert best is not None
    likelihood, family_scale, degrees_of_freedom = best
    effective_n = _effective_sample_size(weights)
    return DistributionFit(
        "student_t", mean, observed_scale, _bic_score(likelihood, effective_n, 3), likelihood,
        effective_n, False, (mean, family_scale, degrees_of_freedom), (), interval_mass,
    )


def _weighted_quantile(prices: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(prices, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(prices[order[np.searchsorted(cumulative, quantile, side="left")]])


def _fit_mixture_components(
    prices: np.ndarray,
    weights: np.ndarray,
    component_count: int,
    seed: int,
) -> tuple[float, tuple[GaussianComponent, ...]]:
    overall_mean, overall_scale = _weighted_location_scale(prices, weights)
    random = np.random.default_rng(seed)
    quantiles = (np.arange(component_count, dtype=np.float64) + 0.5) / component_count
    means = np.array([_weighted_quantile(prices, weights, float(q)) for q in quantiles], dtype=np.float64)
    means += random.normal(0.0, overall_scale * 0.01, component_count)
    scales = np.full(component_count, overall_scale, dtype=np.float64)
    mixing = np.full(component_count, 1.0 / component_count, dtype=np.float64)
    minimum_scale = max(abs(overall_mean), 1.0) * _MIN_SCALE_FACTOR

    previous_likelihood = -np.inf
    for _ in range(200):
        log_probability = np.empty((prices.size, component_count), dtype=np.float64)
        for component in range(component_count):
            log_probability[:, component] = log(mixing[component]) + _log_normal_pdf(prices, means[component], scales[component])
        maximum = np.max(log_probability, axis=1, keepdims=True)
        unnormalized = np.exp(log_probability - maximum)
        total_probability = unnormalized.sum(axis=1, keepdims=True)
        responsibilities = unnormalized / total_probability
        log_density = maximum[:, 0] + np.log(total_probability[:, 0])
        likelihood = _weighted_log_likelihood(weights, log_density)
        weighted_responsibilities = responsibilities * weights[:, np.newaxis]
        component_mass = weighted_responsibilities.sum(axis=0)
        mixing = np.maximum(component_mass, 1.0e-12)
        mixing /= mixing.sum()
        for component in range(component_count):
            if component_mass[component] <= 1.0e-12:
                means[component] = _weighted_quantile(prices, weights, float(quantiles[component]))
                scales[component] = overall_scale
                continue
            means[component] = float(np.dot(weighted_responsibilities[:, component], prices) / component_mass[component])
            variance = float(np.dot(weighted_responsibilities[:, component], (prices - means[component]) ** 2) / component_mass[component])
            scales[component] = max(sqrt(max(variance, 0.0)), minimum_scale)
        if likelihood - previous_likelihood <= 1.0e-10:
            break
        previous_likelihood = likelihood
    components = tuple(
        GaussianComponent(float(mixing[index]), float(means[index]), float(scales[index]))
        for index in np.argsort(means, kind="stable")
    )
    return likelihood, components


def _is_multimodal(components: tuple[GaussianComponent, ...]) -> bool:
    material = tuple(component for component in components if component.weight >= 0.10)
    for left, right in zip(material, material[1:], strict=False):
        if right.mean - left.mean > 1.5 * (left.scale + right.scale) / 2.0:
            return True
    return False


def _fit_gaussian_mixture(
    prices: np.ndarray,
    weights: np.ndarray,
    interval_mass: float | None,
    seed: int,
) -> DistributionFit:
    mean, scale = _weighted_location_scale(prices, weights)
    effective_n = _effective_sample_size(weights)
    best: DistributionFit | None = None
    for component_count in (2, 3):
        likelihood, components = _fit_mixture_components(prices, weights, component_count, seed + component_count)
        # k weights, k means, k scales, minus one due to weights summing to one.
        parameter_count = 3 * component_count - 1
        candidate = DistributionFit(
            "gaussian_mixture", mean, scale, _bic_score(likelihood, effective_n, parameter_count), likelihood,
            effective_n, _is_multimodal(components), (), components, interval_mass,
        )
        if best is None or candidate.score > best.score:
            best = candidate
    assert best is not None
    return best


def fit_profile_distribution(
    prices: Iterable[float] | np.ndarray,
    weights: Iterable[float] | np.ndarray,
    *,
    value_area: tuple[float, float] | None = None,
    seed: int = 0,
) -> DistributionDiagnostics:
    """Fit normal, skew-normal, Student-t, and Gaussian mixture candidates.

    The choice is deterministic for the same normalized profile and ``seed``.
    Candidate score is negative half BIC using Kish effective sample size,
    therefore a higher score is preferred and added shape parameters must earn
    their complexity.  The supplied value-area interval is scored empirically
    (inclusive endpoints) from input weights, never inferred from a model.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    price_array, normalized_weights = _as_profile_arrays(prices, weights)
    interval = _validate_interval(value_area)
    interval_mass = (
        float(normalized_weights[(price_array >= interval[0]) & (price_array <= interval[1])].sum())
        if interval is not None
        else None
    )
    candidates = (
        _fit_normal(price_array, normalized_weights, interval_mass),
        _fit_skew_normal(price_array, normalized_weights, interval_mass),
        _fit_student_t(price_array, normalized_weights, interval_mass),
        _fit_gaussian_mixture(price_array, normalized_weights, interval_mass, int(seed)),
    )
    # Tuple ordering supplies a stable family tie-breaker.
    selected = max(candidates, key=lambda candidate: candidate.score)
    return DistributionDiagnostics(selected, candidates, "bic")
