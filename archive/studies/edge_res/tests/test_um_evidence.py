from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import polars as pl

from edge_res.research import chronological_walk_forward_folds
from edge_res.um_evidence import (
    UmEvidenceConfig,
    _fit_rolling_vol_control,
    _with_fold_rolling_vol_control,
    analyze_um_depth_evidence,
)


UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")

def _observations(count: int = 72) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    # Each timestamp has both a low- and high-history symbol.  Their common
    # three-step signal cycle keeps every prior-only rolling mean stable, while
    # the small symbol baseline gap leaves the frozen fold controls in opposite
    # training-derived tails.
    symbols = ("BTCUSDT", "ETHUSDT")
    signals = (0.0, 1.0, 3.0)
    rows = [
        (symbols[index % len(symbols)], index // len(symbols))
        for index in range(count)
    ]
    return pl.DataFrame(
        {
            "symbol": [symbol for symbol, _ in rows],
            "ts": [start + timedelta(minutes=step) for _, step in rows],
            "signal": [signals[step % len(signals)] for _, step in rows],
            "target": [
                0.01
                + signals[step % len(signals)] * 0.01
                + (0.002 if symbol == "ETHUSDT" else 0.0)
                for symbol, step in rows
            ],
        },
        schema={
            "symbol": pl.String,
            "ts": UTC_DATETIME,
            "signal": pl.Float64,
            "target": pl.Float64,
        },
    )


def _single_symbol_observations(count: int = 72) -> pl.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    signals = (0.0, 1.0, 3.0)
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * count,
            "ts": [start + timedelta(minutes=step) for step in range(count)],
            "signal": [signals[step % len(signals)] for step in range(count)],
            "target": [
                0.01
                + signals[step % len(signals)] * 0.01
                + ((step * 7) % 5) * 0.0005
                for step in range(count)
            ],
        },
        schema={
            "symbol": pl.String,
            "ts": UTC_DATETIME,
            "signal": pl.Float64,
            "target": pl.Float64,
        },
    )


def _config(seed: int = 17) -> UmEvidenceConfig:
    return UmEvidenceConfig(
        folds=3,
        selection_quantile=0.75,
        minimum_observations=40,
        minimum_selected_per_fold=2,
        rolling_vol_window=3,
        permutation_block_size=1,
        bootstrap_block_size=3,
        bootstrap_resamples=80,
        seed=seed,
    )


def test_chronological_folds_sort_input_and_never_leak_future_rows() -> None:
    observations = _observations().reverse()

    result = analyze_um_depth_evidence(observations, config=_config())

    assert result.disposition in {"candidate", "rejected"}
    assert result.coverage.complete_rows == observations.height
    assert len(result.fold_contrasts) == 3
    for previous, current in zip(result.fold_contrasts, result.fold_contrasts[1:]):
        assert previous.train_end < previous.test_start
        assert previous.test_end < current.test_start
    assert result.fold_contrasts[1].train_end < result.fold_contrasts[1].test_start


def test_block_null_and_bootstrap_are_reproducible_with_fixed_seed() -> None:
    first = analyze_um_depth_evidence(_observations(), config=_config(seed=41))
    second = analyze_um_depth_evidence(_observations(), config=_config(seed=41))

    assert first.disposition == second.disposition
    assert first.fold_contrasts == second.fold_contrasts
    assert first.bootstrap_interval == second.bootstrap_interval
    assert first.promotion_evidence == second.promotion_evidence


def test_measured_permuted_null_is_weaker_than_depth_contrast() -> None:
    result = analyze_um_depth_evidence(_observations(), config=_config(seed=3))

    assert result.promotion_evidence is not None
    assert result.observed_contrast is not None
    assert result.null_contrast is not None
    assert result.observed_contrast > result.null_contrast
    assert result.promotion_evidence.null_contrast == result.null_contrast


def test_prior_only_rolling_vol_control_is_a_measured_comparator() -> None:
    result = analyze_um_depth_evidence(_observations(), config=_config(seed=9))

    assert result.promotion_evidence is not None
    assert result.observed_contrast is not None
    assert result.control_contrast is not None
    # Promotion rejects only a weaker observed signal; an equal train-fitted
    # control residual contrast remains eligible.
    assert result.observed_contrast == result.control_contrast
    assert result.disposition == "candidate"
    assert result.promotion_evidence.control_contrast == result.control_contrast


def test_single_symbol_fold_uses_train_fit_control_without_test_control_tails() -> None:
    result = analyze_um_depth_evidence(_single_symbol_observations(), config=_config(seed=9))

    assert result.disposition in {"candidate", "rejected"}
    assert result.promotion_evidence is not None
    assert result.control_contrast is not None
    assert len(result.fold_contrasts) == 3
    assert all(
        fold.top_count >= 2 and fold.bottom_count >= 2
        for fold in result.fold_contrasts
    )


def test_single_symbol_cannot_promote_when_sign_gate_fails() -> None:
    result = analyze_um_depth_evidence(
        _single_symbol_observations(),
        config=replace(_config(seed=9), expected_contrast_sign=-1),
    )

    assert result.disposition == "rejected"
    assert result.promotion_evidence is not None
    assert all(fold.observed_contrast < 0.0 for fold in result.fold_contrasts)


def test_insufficient_rows_return_structured_no_evidence() -> None:
    result = analyze_um_depth_evidence(
        _observations(12),
        config=UmEvidenceConfig(minimum_observations=20),
    )

    assert result.disposition == "insufficient_data"
    assert result.reason == "fewer complete observations than minimum_observations"
    assert result.promotion_evidence is None
    assert result.bootstrap_interval is None


def test_single_permutation_block_returns_structured_insufficiency() -> None:
    result = analyze_um_depth_evidence(
        _observations(), config=replace(_config(), permutation_block_size=18)
    )

    assert result.disposition == "insufficient_data"
    assert result.reason == "fold 0 requires at least two permutation blocks"
    assert result.promotion_evidence is None


def test_single_bootstrap_block_returns_structured_insufficiency() -> None:
    result = analyze_um_depth_evidence(
        _observations(), config=replace(_config(), bootstrap_block_size=18)
    )

    assert result.disposition == "insufficient_data"
    assert result.reason == "fold 0 requires at least two bootstrap blocks"
    assert result.bootstrap_interval is None
    assert result.promotion_evidence is None


def test_zero_uncertainty_bootstrap_returns_structured_insufficiency() -> None:
    deterministic_targets = _observations().with_columns(
        (0.01 + pl.col("signal") * 0.01).alias("target")
    )

    result = analyze_um_depth_evidence(deterministic_targets, config=_config())

    assert result.disposition == "insufficient_data"
    assert result.reason == "moving-block bootstrap could not establish sampling uncertainty"
    assert result.bootstrap_interval is None
    assert result.promotion_evidence is None


def test_test_labels_cannot_change_frozen_control_features_or_train_fit() -> None:
    split = chronological_walk_forward_folds(
        _single_symbol_observations(), "ts", folds=3
    )[0]
    changed_test = split.test.with_columns((pl.col("target") * 100.0).alias("target"))

    baseline_train, baseline_controlled_test = _with_fold_rolling_vol_control(
        split.train, split.test, window=3
    )
    changed_train, changed_controlled_test = _with_fold_rolling_vol_control(
        split.train, changed_test, window=3
    )
    baseline_fit = _fit_rolling_vol_control(
        baseline_train.get_column("__rolling_vol_control").to_list(),
        baseline_train.get_column("target").to_list(),
    )
    changed_fit = _fit_rolling_vol_control(
        changed_train.get_column("__rolling_vol_control").to_list(),
        changed_train.get_column("target").to_list(),
    )

    assert baseline_controlled_test.get_column("__rolling_vol_control").null_count() == 0
    assert (
        baseline_controlled_test.get_column("__rolling_vol_control").to_list()
        == changed_controlled_test.get_column("__rolling_vol_control").to_list()
    )
    assert baseline_fit is not None
    assert baseline_fit == changed_fit
