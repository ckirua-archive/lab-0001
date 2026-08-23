from __future__ import annotations

from math import log

import numpy as np
import pytest

from volume_mm.bayesian_diagnostics import (
    compare_point_forecasts,
    evaluate_credible_intervals,
    evaluate_fair_value_forecasts,
    walk_forward_folds,
    weighted_negative_log_likelihood,
)


def test_credible_interval_coverage_is_volume_weighted_and_includes_endpoints() -> None:
    result = evaluate_credible_intervals(
        target_values=np.array([10.0, 20.0, 30.0]),
        lower_bounds=np.array([9.0, 21.0, 30.0]),
        upper_bounds=np.array([10.0, 22.0, 31.0]),
        nominal_coverage=0.80,
        weights=np.array([1.0, 3.0, 6.0]),
    )

    assert result.observation_count == 3
    assert result.total_weight == 10.0
    assert result.empirical_coverage == pytest.approx(0.70)
    assert result.coverage_error == pytest.approx(-0.10)
    assert result.mean_interval_width == pytest.approx(1.0)


def test_weighted_negative_log_likelihood_uses_normalized_volume_weights() -> None:
    result = weighted_negative_log_likelihood(
        np.array([log(0.5), log(0.25)]), weights=np.array([1.0, 3.0])
    )

    expected_log_score = 0.25 * log(0.5) + 0.75 * log(0.25)
    assert result.total_weight == 4.0
    assert result.weighted_log_score == pytest.approx(expected_log_score)
    assert result.weighted_negative_log_likelihood == pytest.approx(-expected_log_score)


def test_posterior_is_compared_with_poc_and_vwap_on_identical_weighted_targets() -> None:
    result = compare_point_forecasts(
        target_values=np.array([100.0, 110.0]),
        posterior_fair_values=np.array([100.0, 110.0]),
        poc_values=np.array([98.0, 113.0]),
        vwap_values=np.array([101.0, 108.0]),
        weights=np.array([1.0, 3.0]),
    )

    assert result.posterior.mean_absolute_error == 0.0
    assert result.posterior.mean_squared_error == 0.0
    assert result.poc.mean_absolute_error == pytest.approx(2.75)
    assert result.vwap.mean_absolute_error == pytest.approx(1.75)
    assert result.posterior_minus_poc.mean_absolute_error == pytest.approx(-2.75)
    assert result.posterior_minus_vwap.mean_squared_error < 0.0


def test_combined_fair_value_evaluation_keeps_full_posterior_score_with_baselines() -> None:
    result = evaluate_fair_value_forecasts(
        target_values=[100.0, 101.0],
        posterior_fair_values=[100.5, 100.5],
        posterior_log_predictive_probabilities=[log(0.5), log(0.25)],
        poc_values=[99.0, 103.0],
        vwap_values=[100.0, 102.0],
        weights=[2.0, 1.0],
    )

    assert result.benchmark_comparison.posterior.mean_absolute_error == pytest.approx(0.5)
    assert result.posterior_log_score.weighted_negative_log_likelihood == pytest.approx(
        -(2.0 * log(0.5) + log(0.25)) / 3.0
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "target_values": [1.0, 2.0],
                "lower_bounds": [0.0],
                "upper_bounds": [2.0, 3.0],
                "nominal_coverage": 0.8,
            },
            "same length",
        ),
        (
            {
                "target_values": [1.0],
                "lower_bounds": [2.0],
                "upper_bounds": [1.0],
                "nominal_coverage": 0.8,
            },
            "cannot exceed",
        ),
        (
            {
                "target_values": [1.0],
                "lower_bounds": [0.0],
                "upper_bounds": [2.0],
                "nominal_coverage": 1.0,
            },
            r"in \(0, 1\)",
        ),
    ],
)
def test_credible_interval_inputs_must_align_and_be_valid(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_credible_intervals(**kwargs)


def test_metrics_reject_mismatched_and_negative_weights() -> None:
    with pytest.raises(ValueError, match="same length"):
        compare_point_forecasts([1.0], [1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        weighted_negative_log_likelihood([-1.0, -2.0], weights=[1.0, -1.0])


def test_walk_forward_folds_are_expanding_contiguous_and_exclude_partial_tail() -> None:
    folds = walk_forward_folds(
        np.array([100, 200, 300, 400, 500, 600, 700, 800]),
        initial_training_sessions=3,
        test_block_size=2,
    )

    assert [(fold.training_stop, fold.test_start, fold.test_stop) for fold in folds] == [
        (3, 3, 5),
        (5, 5, 7),
    ]
    assert folds[0].training_end_time_ms == 300
    assert folds[0].test_start_time_ms == 400
    assert folds[1].training_size == 5
    assert folds[1].test_size == 2


def test_walk_forward_folds_reject_nonmonotone_or_insufficient_session_closes() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        walk_forward_folds([100, 300, 200, 400], initial_training_sessions=2, test_block_size=2)
    with pytest.raises(ValueError, match="one full test block"):
        walk_forward_folds([100, 200, 300], initial_training_sessions=2, test_block_size=2)
