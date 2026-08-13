"""Stacked imbalance detector."""

from __future__ import annotations

import numpy as np

from mm_prof.flow.imbalance import detect_stacked_imbalance


def _levels() -> dict[str, np.ndarray]:
    # Three consecutive buy-imbalanced levels (3:1) then a balanced level.
    prices = np.array([100.0, 101.0, 102.0, 103.0], dtype=np.float64)
    buy = np.array([30.0, 30.0, 30.0, 10.0], dtype=np.float64)
    sell = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    n = prices.shape[0]
    return {
        "symbol": np.full(n, "BTCUSDT", dtype=object),
        "bar_type": np.full(n, "tick", dtype=object),
        "bar_size": np.full(n, "500", dtype=object),
        "bar_index": np.zeros(n, dtype=np.int64),
        "bar_start": np.zeros(n, dtype=np.int64),
        "bar_end": np.full(n, 1, dtype=np.int64),
        "price": prices,
        "buy_volume": buy,
        "sell_volume": sell,
    }


def test_stack_of_three_buy_imbalances() -> None:
    out = detect_stacked_imbalance(_levels(), ratio_threshold=3.0, min_stack_length=3)
    assert bool(out["imbalance_flag"][0])
    assert out["imbalance_direction"][0] == "buy"
    assert int(out["stack_length"][0]) == 3
    assert out["stack_direction"][0] == "buy"
    assert int(out["stack_length"][3]) == 0
    assert out["stack_direction"][3] is None


def test_min_stack_length_filters() -> None:
    out = detect_stacked_imbalance(_levels(), ratio_threshold=3.0, min_stack_length=4)
    assert int(out["stack_length"][0]) == 0
    assert bool(out["imbalance_flag"][0])
