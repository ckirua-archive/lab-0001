from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from volume_mm.bayesian import (
    CohortSummary,
    NormalInverseGammaPrior,
    SequentialFairValueUpdater,
    empirical_prior_from_cohort,
    initial_state,
    posterior_result,
    update,
)


def _prior() -> NormalInverseGammaPrior:
    return NormalInverseGammaPrior(mean=100.0, mean_precision=20.0, shape=3.0, scale=8.0)


def test_consistent_weighted_volume_contracts_posterior_uncertainty() -> None:
    prior = _prior()
    initial = posterior_result(initial_state(prior))
    first = update(prior, np.array([101.0, 99.0]), np.array([1.0, 1.0]))
    second = update(first.state, np.full(100, 100.0), np.ones(100))

    assert second.posterior_mean == pytest.approx(100.0)
    assert second.posterior_variance < first.posterior_variance < initial.posterior_variance
    assert (second.credible_interval[1] - second.credible_interval[0]) < (
        first.credible_interval[1] - first.credible_interval[0]
    )
    assert second.effective_sample_size == pytest.approx(102.0)


def test_sparse_data_is_explicitly_shrunk_to_prior() -> None:
    result = update(_prior(), [120.0], [0.001])

    # One concentrated print is one effective observation, independently of its raw size.
    assert result.effective_sample_size == pytest.approx(1.0)
    assert result.shrinkage_weight == pytest.approx(20.0 / 21.0)
    assert result.posterior_mean == pytest.approx(
        result.shrinkage_weight * result.prior_mean + result.data_weight * result.observed_mean
    )
    assert abs(result.posterior_mean - result.prior_mean) < abs(120.0 - result.prior_mean)


def test_updates_recompute_effective_size_over_entire_observed_prefix() -> None:
    prior = _prior()
    first = update(prior, [90.0], [100.0])
    second = update(first.state, [110.0, 110.0], [1.0, 1.0])

    # This would be three if batches were incorrectly normalized independently.
    assert second.effective_sample_size == pytest.approx(102.0**2 / (100.0**2 + 1.0 + 1.0))
    assert second.observed_mean == pytest.approx((90.0 * 100.0 + 110.0 * 2.0) / 102.0)


def test_session_updater_rejects_decreasing_event_time_without_mutating_state() -> None:
    updater = SequentialFairValueUpdater(_prior())
    accepted = updater.update(1_000, [101.0], [2.0])

    with pytest.raises(ValueError, match="cannot decrease"):
        updater.update(999, [1_000_000.0], [1.0])

    assert updater.last_event_time_ms == 1_000
    assert updater.result == accepted
    later = updater.update(1_001, [99.0], [2.0])
    assert later.effective_sample_size == pytest.approx(2.0)


def test_empirical_prior_uses_only_supplied_completed_summaries_and_validates_updates() -> None:
    cohort = (
        CohortSummary(mean=99.0, variance=4.0, effective_sample_size=10.0),
        CohortSummary(mean=101.0, variance=4.0, effective_sample_size=10.0),
    )
    prior = empirical_prior_from_cohort(cohort, prior_effective_sample_size=5.0)

    assert prior.mean == pytest.approx(100.0)
    assert prior.latent_variance == pytest.approx(5.0)
    with pytest.raises(ValueError, match="non-empty"):
        update(prior, [], [])
    with pytest.raises(ValueError, match="non-negative"):
        update(prior, [100.0], [-1.0])
    with pytest.raises(FrozenInstanceError):
        prior.mean = 10.0  # type: ignore[misc]
