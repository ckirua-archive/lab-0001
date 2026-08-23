"""Stacked imbalance detector (NumPy/Numba)."""

from __future__ import annotations

import numpy as np

from mm_prof.core.kernels import detect_imbalance_stacks


def detect_stacked_imbalance(
    levels: dict[str, np.ndarray],
    *,
    ratio_threshold: float = 3.0,
    min_stack_length: int = 3,
) -> dict[str, np.ndarray]:
    """Flag per-level imbalances and contiguous same-direction stacks."""
    if ratio_threshold <= 1.0:
        raise ValueError("ratio_threshold must be > 1")
    if min_stack_length < 1:
        raise ValueError("min_stack_length must be >= 1")

    n = levels["price"].shape[0]
    if n == 0:
        return {
            **{k: levels[k] for k in ("symbol", "bar_type", "bar_size", "bar_index", "bar_start", "bar_end", "price", "buy_volume", "sell_volume") if k in levels},
            "imbalance_ratio": np.empty(0, dtype=np.float64),
            "imbalance_flag": np.empty(0, dtype=np.bool_),
            "imbalance_direction": np.empty(0, dtype=object),
            "stack_id": np.empty(0, dtype=object),
            "stack_length": np.empty(0, dtype=np.int32),
            "stack_direction": np.empty(0, dtype=object),
        }

    order = np.lexsort((levels["price"], levels["bar_index"]))
    bar_index = levels["bar_index"][order]
    prices = levels["price"][order]
    buy = levels["buy_volume"][order]
    sell = levels["sell_volume"][order]

    ratio, direction, stack_len, stack_dir, stack_run = detect_imbalance_stacks(
        bar_index, prices, buy, sell, float(ratio_threshold), int(min_stack_length)
    )

    dir_str = np.empty(n, dtype=object)
    stack_dir_str = np.empty(n, dtype=object)
    stack_id = np.empty(n, dtype=object)
    for i in range(n):
        if direction[i] > 0:
            dir_str[i] = "buy"
        elif direction[i] < 0:
            dir_str[i] = "sell"
        else:
            dir_str[i] = None
        if stack_dir[i] > 0:
            stack_dir_str[i] = "buy"
        elif stack_dir[i] < 0:
            stack_dir_str[i] = "sell"
        else:
            stack_dir_str[i] = None
        if stack_run[i] >= 0:
            stack_id[i] = f"{levels['bar_index'][order[i]]}:{stack_run[i]}"
        else:
            stack_id[i] = None

    def take(name: str) -> np.ndarray:
        return levels[name][order]

    return {
        "symbol": take("symbol"),
        "bar_type": take("bar_type"),
        "bar_size": take("bar_size"),
        "bar_index": bar_index,
        "bar_start": take("bar_start"),
        "bar_end": take("bar_end"),
        "price": prices,
        "buy_volume": buy,
        "sell_volume": sell,
        "imbalance_ratio": ratio,
        "imbalance_flag": direction != 0,
        "imbalance_direction": dir_str,
        "stack_id": stack_id,
        "stack_length": stack_len,
        "stack_direction": stack_dir_str,
    }


__all__ = ["detect_stacked_imbalance"]
