from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from volume_mm.walkforward import (
    OOSDecisionRules,
    WalkForwardConfig,
    evaluate_walk_forward,
    generate_walk_forward_splits,
)


def test_expanding_splits_keep_train_before_embargo_lookahead_and_test() -> None:
    timestamps = np.arange(30, dtype=np.int64)
    config = WalkForwardConfig(
        mode="expanding",
        min_train_samples=10,
        test_samples=5,
        embargo_samples=2,
        lookahead_samples=1,
    )

    splits = generate_walk_forward_splits(timestamps, config, market_id="BTCUSDT:UM")

    assert [(split.train_indices[0], split.train_indices[-1], split.test_indices[0], split.test_indices[-1]) for split in splits] == [
        (0, 9, 13, 17),
        (0, 14, 18, 22),
        (0, 19, 23, 27),
    ]
    for split in splits:
        assert split.train_indices[-1] < split.gap_indices[0] < split.test_indices[0]
        assert split.gap_indices.size == 3
        assert np.intersect1d(split.train_indices, split.test_indices).size == 0
    assert np.intersect1d(splits[0].test_indices, splits[1].test_indices).size == 0
    with pytest.raises(ValueError, match="read-only"):
        splits[0].test_indices[0] = 999
    with pytest.raises(FrozenInstanceError):
        splits[0].market_id = "BTCUSD_PERP:CM"  # type: ignore[misc]


def test_rolling_splits_use_bounded_history_and_reject_overlap() -> None:
    config = WalkForwardConfig(
        mode="rolling",
        min_train_samples=8,
        rolling_train_samples=8,
        test_samples=4,
        step_samples=4,
    )
    splits = generate_walk_forward_splits(np.arange(24), config, market_id="BTCUSD_PERP:CM")

    assert [(split.train_indices[0], split.train_indices[-1]) for split in splits[:3]] == [
        (0, 7),
        (4, 11),
        (8, 15),
    ]
    with pytest.raises(ValueError, match="overlapping"):
        WalkForwardConfig(mode="expanding", min_train_samples=8, test_samples=4, step_samples=3)


def test_oos_tail_distribution_kills_signal_despite_positive_initial_training() -> None:
    timestamps = np.arange(22, dtype=np.int64)
    returns = np.array([0.40] * 9 + [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 7)
    signals = np.ones((22, 1), dtype=np.float64)
    evaluation = evaluate_walk_forward(
        timestamps,
        signals,
        ("mean_reverter",),
        returns,
        np.linspace(0.01, 0.22, 22),
        np.array([1.0, 0.0] * 11),
        np.linspace(0.10, 0.31, 22),
        WalkForwardConfig(mode="expanding", min_train_samples=8, test_samples=6, min_bucket_samples=2),
        market_id="BTCUSDT:UM",
        regimes=np.array(["quiet"] * 11 + ["volatile"] * 11),
        sessions=np.array(["asia", "us"] * 11),
        decision_rules=OOSDecisionRules(
            min_out_of_sample_samples=12,
            minimum_return_lower_tail=-0.20,
            minimum_fill_probability=0.40,
            maximum_mean_adverse_selection=0.30,
        ),
    )

    result = evaluation.signal_results[0]
    assert result.in_sample[0].metrics is not None
    assert result.in_sample[0].metrics.returns.mean == pytest.approx(0.40)
    assert result.out_of_sample.metrics is not None
    assert result.out_of_sample.metrics.returns.lower_tail_quantile == pytest.approx(
        np.quantile(returns[9:21], 0.05)
    )
    assert result.out_of_sample.metrics.fill_probability.mean == pytest.approx(0.5)
    assert result.out_of_sample.metrics.realized_volatility.upper_tail_quantile == pytest.approx(
        np.quantile(np.linspace(0.01, 0.22, 22)[9:21], 0.95)
    )
    assert {bucket.bucket.regime for bucket in result.out_of_sample.buckets} == {"quiet", "volatile"}
    assert not result.survives
    assert result.kill_reasons == ("return_lower_tail_below_threshold",)


def test_evaluator_rejects_future_order_and_mixed_market_inputs() -> None:
    config = WalkForwardConfig(mode="expanding", min_train_samples=3, test_samples=2)
    with pytest.raises(ValueError, match="nondecreasing"):
        generate_walk_forward_splits(np.array([1, 3, 2, 4, 5]), config, market_id="BTCUSDT:UM")
    with pytest.raises(ValueError, match="one non-empty market"):
        evaluate_walk_forward(
            np.arange(8),
            np.ones((8, 1)),
            ("signal",),
            np.ones(8),
            np.ones(8),
            np.ones(8),
            np.ones(8),
            config,
            market_id="",
        )
