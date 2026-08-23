"""Stage 0 stack kernel: synthetic footprint fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from mm_prof.research.stack_features import compute_stack_events, sort_levels

US_HOUR = 3_600_000_000


def _levels(
    bar_index: list[int],
    price: list[float],
    buy: list[float],
    sell: list[float],
) -> dict[str, np.ndarray]:
    bi = np.asarray(bar_index, dtype=np.int64)
    return {
        "bar_index": bi,
        "bar_end": (bi + 1) * US_HOUR - 1_000_000,
        "price": np.asarray(price, dtype=np.float64),
        "buy_volume": np.asarray(buy, dtype=np.float64),
        "sell_volume": np.asarray(sell, dtype=np.float64),
    }


def test_stack_detected_at_2_not_4() -> None:
    # Three adjacent buy levels at ratio 2.5 plus a balanced cap level.
    lv = _levels(
        [0, 0, 0, 0],
        [100.0, 101.0, 102.0, 103.0],
        [25.0, 25.0, 25.0, 10.0],
        [10.0, 10.0, 10.0, 10.0],
    )
    ev2 = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev2["bar_index"].shape[0] == 1
    assert int(ev2["direction"][0]) == 1
    assert int(ev2["stack_length"][0]) == 3
    assert ev2["price_low"][0] == 100.0
    assert ev2["price_high"][0] == 102.0

    ev4 = compute_stack_events(lv, ratio_threshold=4.0, min_stack_length=3)
    assert ev4["bar_index"].shape[0] == 0


def test_ratio_min_median_max() -> None:
    # Buy ratios 2, 3, 10 (odd length) → min=2, median=3, max=10.
    lv = _levels(
        [0, 0, 0],
        [100.0, 101.0, 102.0],
        [20.0, 30.0, 100.0],
        [10.0, 10.0, 10.0],
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev["ratio_min"][0] == pytest.approx(2.0)
    assert ev["ratio_median"][0] == pytest.approx(3.0)
    assert ev["ratio_max"][0] == pytest.approx(10.0)


def test_ratio_median_even_length() -> None:
    # Buy ratios 2, 3, 5, 11 → median = (3+5)/2 = 4.
    lv = _levels(
        [0, 0, 0, 0],
        [100.0, 101.0, 102.0, 103.0],
        [20.0, 30.0, 50.0, 110.0],
        [10.0, 10.0, 10.0, 10.0],
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=4)
    assert ev["ratio_median"][0] == pytest.approx(4.0)


def test_non_adjacent_levels_do_not_merge() -> None:
    # buy-imb at 100,101 | balanced 102 | buy-imb at 103,104,105.
    lv = _levels(
        [0] * 6,
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        [30.0, 30.0, 10.0, 30.0, 30.0, 30.0],
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    )
    ev3 = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev3["bar_index"].shape[0] == 1
    assert int(ev3["stack_length"][0]) == 3
    assert ev3["price_low"][0] == 103.0
    assert ev3["price_high"][0] == 105.0

    ev2 = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=2)
    assert ev2["bar_index"].shape[0] == 2
    assert sorted(ev2["stack_length"].tolist()) == [2, 3]


def test_opposite_direction_breaks_run() -> None:
    lv = _levels(
        [0] * 6,
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        [30.0, 30.0, 30.0, 10.0, 10.0, 10.0],
        [10.0, 10.0, 10.0, 30.0, 30.0, 30.0],
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev["bar_index"].shape[0] == 2
    dirs = sorted(ev["direction"].tolist())
    assert dirs == [-1, 1]
    sell = ev["direction"] == -1
    assert ev["price_low"][sell][0] == 103.0
    assert ev["price_high"][sell][0] == 105.0


def test_stacks_do_not_cross_bar_boundary() -> None:
    # Same direction, adjacent prices, but split across two bars.
    lv = _levels(
        [0, 0, 0, 1, 1, 1],
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        [30.0] * 6,
        [10.0] * 6,
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev["bar_index"].shape[0] == 2
    assert sorted(ev["bar_index"].tolist()) == [0, 1]
    ev6 = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=6)
    assert ev6["bar_index"].shape[0] == 0


def test_bar_range_and_volume_aggregates() -> None:
    lv = _levels(
        [0] * 5,
        [99.0, 100.0, 101.0, 102.0, 110.0],
        [5.0, 30.0, 30.0, 30.0, 1.0],
        [5.0, 10.0, 10.0, 10.0, 1.0],
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev["bar_low"][0] == 99.0
    assert ev["bar_high"][0] == 110.0
    assert ev["bar_buy_volume"][0] == pytest.approx(96.0)
    assert ev["bar_sell_volume"][0] == pytest.approx(36.0)


def test_unsorted_input_matches_sorted() -> None:
    lv = _levels(
        [1, 0, 0, 1, 0, 1],
        [104.0, 100.0, 101.0, 103.0, 102.0, 105.0],
        [30.0] * 6,
        [10.0] * 6,
    )
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    ev_pre = compute_stack_events(
        sort_levels(lv), ratio_threshold=2.0, min_stack_length=3, assume_sorted=True
    )
    for k in ev:
        assert np.array_equal(ev[k], ev_pre[k]), k
    assert ev["bar_index"].shape[0] == 2


def test_param_validation() -> None:
    lv = _levels([0], [100.0], [30.0], [10.0])
    with pytest.raises(ValueError):
        compute_stack_events(lv, ratio_threshold=1.0, min_stack_length=3)
    with pytest.raises(ValueError):
        compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=0)


def test_empty_input() -> None:
    lv = _levels([], [], [], [])
    ev = compute_stack_events(lv, ratio_threshold=2.0, min_stack_length=3)
    assert ev["bar_index"].shape[0] == 0
    assert set(ev) >= {"ratio_min", "ratio_median", "ratio_max", "price_low", "price_high"}
