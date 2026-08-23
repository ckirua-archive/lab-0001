"""Stage 0: honest stacked-imbalance detection from ``footprint_levels``.

Recomputes per-level buy/sell ratios and contiguous same-direction stacks at
read time so ``ratio_threshold`` is a *real* parameter (the materialised
``imbalance_levels`` table was thresholded at 3.0 and only kept the max ratio
per stack — see RESULTS notes on the H11 look-ahead bug).

Semantics match ``mm_prof.core.kernels.detect_imbalance_stacks``: levels are
sorted by (bar_index, price); a stack is a maximal run of consecutive levels
within one bar whose per-level ratio = max(buy/sell, sell/buy) clears the
threshold with the same direction. Everything here is NumPy-vectorised over
per-bar groups; no pandas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FOOTPRINT_COLUMNS = ("bar_index", "bar_end", "price", "buy_volume", "sell_volume")

_EPS = 1e-12

_EVENT_DTYPES: dict[str, np.dtype] = {
    "bar_index": np.dtype(np.int64),
    "bar_end": np.dtype(np.int64),
    "direction": np.dtype(np.int8),
    "stack_length": np.dtype(np.int32),
    "ratio_min": np.dtype(np.float64),
    "ratio_median": np.dtype(np.float64),
    "ratio_max": np.dtype(np.float64),
    "price_low": np.dtype(np.float64),
    "price_high": np.dtype(np.float64),
    "bar_low": np.dtype(np.float64),
    "bar_high": np.dtype(np.float64),
    "bar_buy_volume": np.dtype(np.float64),
    "bar_sell_volume": np.dtype(np.float64),
}


def load_footprint_levels(
    data_root: Path | str,
    symbol: str = "BTCUSDT",
    *,
    bar_type: str = "time",
    bar_size: str = "3600s",
    columns: tuple[str, ...] = FOOTPRINT_COLUMNS,
) -> dict[str, np.ndarray]:
    """Column-select load of the hourly footprint (Polars scan → NumPy dict)."""
    import polars as pl

    from mm_prof.io_parquet import frame_to_columns

    path = (
        Path(data_root)
        / "derived"
        / "table=footprint_levels"
        / f"symbol={symbol}"
        / f"bar_type={bar_type}"
        / f"bar_size={bar_size}"
        / "part.parquet"
    )
    frame = pl.scan_parquet(str(path)).select(list(columns)).collect()
    return frame_to_columns(frame)


def sort_levels(levels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the footprint columns sorted by (bar_index, price)."""
    order = np.lexsort((levels["price"], levels["bar_index"]))
    return {k: np.ascontiguousarray(np.asarray(levels[k])[order]) for k in FOOTPRINT_COLUMNS}


def level_ratio_direction(
    buy: np.ndarray,
    sell: np.ndarray,
    ratio_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-level ratio = max(buy/sell, sell/buy) and direction at threshold.

    Direction: +1 buy-imbalanced, -1 sell-imbalanced, 0 balanced. Buy wins the
    tie check first (matches the numba kernel).
    """
    br = buy / np.maximum(sell, _EPS)
    sr = sell / np.maximum(buy, _EPS)
    ratio = np.maximum(br, sr)
    direction = np.zeros(buy.shape[0], dtype=np.int8)
    direction[br >= ratio_threshold] = 1
    direction[(direction == 0) & (sr >= ratio_threshold)] = -1
    return ratio, direction


def _empty_events() -> dict[str, np.ndarray]:
    return {k: np.empty(0, dtype=dt) for k, dt in _EVENT_DTYPES.items()}


def compute_stack_events(
    levels: dict[str, np.ndarray],
    *,
    ratio_threshold: float,
    min_stack_length: int = 3,
    assume_sorted: bool = False,
) -> dict[str, np.ndarray]:
    """One row per detected stack.

    ``levels`` needs :data:`FOOTPRINT_COLUMNS`. Set ``assume_sorted=True`` when
    the caller already sorted by (bar_index, price) — e.g. via
    :func:`sort_levels` — to avoid re-sorting 11M rows per threshold.

    Output columns: bar_index, bar_end, direction (+1 buy stack / -1 sell
    stack), stack_length, ratio_min/median/max over the stack's levels,
    price_low/price_high (stack band), bar_low/bar_high (bar's full traded
    range) and bar_buy_volume/bar_sell_volume so location-in-range and volume
    intensity are computable downstream.
    """
    if ratio_threshold <= 1.0:
        raise ValueError("ratio_threshold must be > 1")
    if min_stack_length < 1:
        raise ValueError("min_stack_length must be >= 1")

    n = int(np.asarray(levels["price"]).shape[0])
    if n == 0:
        return _empty_events()
    if not assume_sorted:
        levels = sort_levels(levels)

    bar_index = np.asarray(levels["bar_index"], dtype=np.int64)
    bar_end = np.asarray(levels["bar_end"], dtype=np.int64)
    price = np.asarray(levels["price"], dtype=np.float64)
    buy = np.asarray(levels["buy_volume"], dtype=np.float64)
    sell = np.asarray(levels["sell_volume"], dtype=np.float64)

    ratio, direction = level_ratio_direction(buy, sell, float(ratio_threshold))

    # Maximal runs of constant (bar_index, direction).
    new_run = np.ones(n, dtype=bool)
    new_run[1:] = (bar_index[1:] != bar_index[:-1]) | (direction[1:] != direction[:-1])
    run_starts = np.flatnonzero(new_run)
    run_lengths = np.diff(np.append(run_starts, n))
    run_dir = direction[run_starts]
    keep = (run_dir != 0) & (run_lengths >= int(min_stack_length))
    stack_starts = run_starts[keep]
    stack_lengths = run_lengths[keep]
    stack_dirs = run_dir[keep]
    k = int(stack_starts.shape[0])
    if k == 0:
        return _empty_events()

    # Gather stack member level indices (grouped contiguously per stack).
    total = int(stack_lengths.sum())
    group_start = np.cumsum(stack_lengths) - stack_lengths
    within = np.arange(total, dtype=np.int64) - np.repeat(group_start, stack_lengths)
    member_pos = np.repeat(stack_starts, stack_lengths) + within
    member_stack = np.repeat(np.arange(k, dtype=np.int64), stack_lengths)
    member_ratio = ratio[member_pos]

    ratio_min = np.minimum.reduceat(member_ratio, group_start)
    ratio_max = np.maximum.reduceat(member_ratio, group_start)

    # Median: sort ratios within each (contiguous) group, pick middle element(s).
    order = np.lexsort((member_ratio, member_stack))
    sorted_ratio = member_ratio[order]
    half = stack_lengths // 2
    odd = (stack_lengths % 2) == 1
    hi_idx = group_start + half
    lo_idx = np.maximum(hi_idx - 1, group_start)
    ratio_median = np.where(
        odd,
        sorted_ratio[hi_idx],
        0.5 * (sorted_ratio[lo_idx] + sorted_ratio[hi_idx]),
    )

    # Per-bar aggregates (levels sorted ascending in price within each bar).
    bar_new = np.ones(n, dtype=bool)
    bar_new[1:] = bar_index[1:] != bar_index[:-1]
    bar_starts = np.flatnonzero(bar_new)
    bar_stops = np.append(bar_starts[1:], n)
    bar_low = price[bar_starts]
    bar_high = price[bar_stops - 1]
    bar_buy = np.add.reduceat(buy, bar_starts)
    bar_sell = np.add.reduceat(sell, bar_starts)
    bar_pos_of_level = np.cumsum(bar_new) - 1
    stack_bar_pos = bar_pos_of_level[stack_starts]

    return {
        "bar_index": bar_index[stack_starts],
        "bar_end": bar_end[stack_starts],
        "direction": stack_dirs.astype(np.int8),
        "stack_length": stack_lengths.astype(np.int32),
        "ratio_min": ratio_min.astype(np.float64),
        "ratio_median": ratio_median.astype(np.float64),
        "ratio_max": ratio_max.astype(np.float64),
        "price_low": price[stack_starts],
        "price_high": price[stack_starts + stack_lengths - 1],
        "bar_low": bar_low[stack_bar_pos],
        "bar_high": bar_high[stack_bar_pos],
        "bar_buy_volume": bar_buy[stack_bar_pos],
        "bar_sell_volume": bar_sell[stack_bar_pos],
    }


__all__ = [
    "FOOTPRINT_COLUMNS",
    "load_footprint_levels",
    "sort_levels",
    "level_ratio_direction",
    "compute_stack_events",
]
