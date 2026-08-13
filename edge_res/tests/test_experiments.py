from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.experiments import (
    ExperimentConfig,
    PromotionEvidence,
    run_experiment,
)


UTC = timezone.utc


def _feature_and_target_frames(count: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    timestamps = [start + timedelta(minutes=index) for index in range(count)]
    signals = [float(index % 10) for index in range(count)]
    features = pl.DataFrame(
        {
            "ts": timestamps,
            "symbol": ["BTCUSDT"] * count,
            "signal": signals,
            "direction": [1.0] * count,
        }
    )
    targets = pl.DataFrame(
        {
            "ts": timestamps,
            "symbol": ["BTCUSDT"] * count,
            "target": [0.02 if signal == 9.0 else -0.01 if signal == 0.0 else 0.0 for signal in signals],
        }
    )
    return features, targets


def test_insufficient_observations_are_never_ranked_or_promoted() -> None:
    features, targets = _feature_and_target_frames(4)

    result = run_experiment(features, targets, config=ExperimentConfig(join_columns=("ts", "symbol")))

    assert result.disposition == "insufficient_data"
    assert result.quantile_summary is None
    assert result.fold_metrics.height == 0
    assert result.costs.selected_observations == 0
    assert not any(result.promotion_checks.values())


@pytest.mark.parametrize(
    ("evidence", "expected_disposition"),
    [
        (
            PromotionEvidence(
                controlled_interval_excludes_zero=True,
                null_contrast=0.001,
                control_contrast=0.001,
            ),
            "candidate",
        ),
        (
            PromotionEvidence(
                controlled_interval_excludes_zero=False,
                null_contrast=0.001,
                control_contrast=0.001,
            ),
            "rejected",
        ),
        (
            PromotionEvidence(
                controlled_interval_excludes_zero=True,
                null_contrast=1.0,
                control_contrast=0.001,
            ),
            "rejected",
        ),
        (
            PromotionEvidence(
                controlled_interval_excludes_zero=True,
                null_contrast=0.001,
                control_contrast=1.0,
            ),
            "rejected",
        ),
    ],
)
def test_candidate_requires_every_supplied_phase_one_promotion_condition(
    evidence: PromotionEvidence, expected_disposition: str
) -> None:
    features, targets = _feature_and_target_frames(60)

    result = run_experiment(
        features,
        targets,
        config=ExperimentConfig(join_columns=("ts", "symbol")),
        promotion_evidence=evidence,
    )

    assert result.disposition == expected_disposition
    assert result.fold_metrics.height == 3
    assert result.promotion_checks["coverage"]
    assert result.promotion_checks["three_untouched_test_folds"]
    assert result.promotion_checks["selected_observations_per_fold"]
    assert result.promotion_checks["consistent_fold_sign"]
    if expected_disposition == "candidate":
        assert all(result.promotion_checks.values())
    else:
        assert not all(result.promotion_checks.values())


def test_negative_orientation_does_not_reverse_oriented_comparator_evidence() -> None:
    features, targets = _feature_and_target_frames(60)
    targets = targets.with_columns(
        pl.when(pl.col("target") == 0.02)
        .then(pl.lit(-0.02))
        .when(pl.col("target") == -0.01)
        .then(pl.lit(0.01))
        .otherwise(pl.col("target"))
        .alias("target")
    )

    result = run_experiment(
        features,
        targets,
        config=ExperimentConfig(join_columns=("ts", "symbol"), expected_contrast_sign=-1),
        promotion_evidence=PromotionEvidence(
            controlled_interval_excludes_zero=True,
            null_contrast=0.04,
            control_contrast=0.05,
        ),
    )

    assert result.disposition == "rejected"
    assert not result.promotion_checks["not_weaker_than_permuted_null"]
    assert not result.promotion_checks["not_weaker_than_naive_control"]


def test_truthy_non_boolean_controlled_interval_evidence_is_rejected() -> None:
    features, targets = _feature_and_target_frames(60)

    with pytest.raises(ValueError, match="controlled_interval_excludes_zero must be a bool"):
        run_experiment(
            features,
            targets,
            config=ExperimentConfig(join_columns=("ts", "symbol")),
            promotion_evidence=PromotionEvidence(
                controlled_interval_excludes_zero=1,
                null_contrast=0.001,
                control_contrast=0.001,
            ),
        )
