from __future__ import annotations

import pytest

from kraken_mm.strategy.orderflow_toxicity import (
    LinearToxicityModel,
    OrderflowConfig,
    OrderflowTracker,
    normalize_levels,
    static_book_features,
)


def test_normalize_and_static_features():
    bids = normalize_levels(
        [{"price": "100", "quantity": "3"}, {"price": "99", "quantity": "2"}],
        reverse=True,
    )
    asks = normalize_levels([[101, 1], [102, 4]], reverse=False)
    feat = static_book_features(bids, asks)
    assert feat["mid"] == pytest.approx(100.5)
    assert feat["l1_imbalance"] == pytest.approx(0.5)
    assert feat["micro_dev_bps"] > 0
    assert feat["l5_imbalance"] == pytest.approx(0.0)


def test_tracker_features_are_causal_and_directional():
    cfg = OrderflowConfig(enabled=True, trade_window_s=5, rv_window_s=10)
    tracker = OrderflowTracker(cfg)
    tracker.push_book(10.0, [[100, 5], [99, 4]], [[101, 5], [102, 4]])
    tracker.push_trade(10.1, side="buy", size=3)
    feat = tracker.push_book(11.0, [[100, 7], [99, 4]], [[101, 2], [102, 4]])
    assert feat["trade_imbalance"] == pytest.approx(1.0)
    assert feat["ofi_l1"] > 0
    decision = tracker.evaluate(11.0)
    assert decision.enabled
    assert decision.score > 0
    assert not decision.stale


def test_linear_model_standardization_and_side_withdrawal():
    model = LinearToxicityModel(
        features=["l1_imbalance"],
        mean=[0],
        scale=[0.5],
        coefficients=[2],
        intercept=0,
    )
    assert model.score({"l1_imbalance": 0.5}) == pytest.approx(2)
    cfg = OrderflowConfig(
        enabled=True,
        widen_threshold=0.5,
        pause_threshold=0.7,
        max_widen_bps=4,
    )
    tracker = OrderflowTracker(cfg, model)
    tracker.push_book(1.0, [[100, 9]], [[101, 1]])
    decision = tracker.evaluate(1.0)
    assert decision.withdraw_ask
    assert not decision.withdraw_bid
    assert decision.widen_half_spread_bps > 0


def test_disabled_by_default_and_stale_flag():
    tracker = OrderflowTracker(OrderflowConfig())
    tracker.push_book(1.0, [[100, 1]], [[101, 1]])
    decision = tracker.evaluate(10.0)
    assert not decision.enabled
    assert decision.stale
