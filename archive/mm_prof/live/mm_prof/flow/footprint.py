"""Parameterized footprint bars (NumPy/Numba)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from mm_prof.core.kernels import (
    aggregate_footprint,
    assign_activity_bars,
    assign_time_bars,
    bar_delta_and_cum,
    bar_time_bounds,
)

BarType = Literal["tick", "volume", "dollar", "time"]
DEFAULT_TICK_SIZES: tuple[int, ...] = (500, 1000, 2500, 5000, 15000, 25000)
# Activity-adaptive equivalents of the tick ladder (documented in PROFILE_DATA_SPEC).
DEFAULT_VOLUME_SIZES: tuple[float, ...] = (25.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
DEFAULT_DOLLAR_SIZES: tuple[float, ...] = (
    500_000.0,
    1_000_000.0,
    2_500_000.0,
    5_000_000.0,
    15_000_000.0,
    25_000_000.0,
)
DEFAULT_TIME_SIZES_S: tuple[float, ...] = (60.0, 300.0, 900.0, 3600.0)


@dataclass(frozen=True, slots=True)
class BarSpec:
    bar_type: BarType
    size: float

    def label(self) -> str:
        if self.bar_type == "tick":
            return str(int(self.size))
        if self.bar_type == "time":
            return f"{int(self.size)}s"
        return str(self.size)


def build_footprint_levels(
    classified: dict[str, np.ndarray],
    spec: BarSpec,
) -> dict[str, np.ndarray]:
    """Build per-price footprint levels for one bar spec."""
    for name in ("ts", "price", "quantity", "aggressor_side"):
        if name not in classified:
            raise ValueError(f"missing required column: {name}")

    ts = np.asarray(classified["ts"], dtype=np.int64)
    price = np.asarray(classified["price"], dtype=np.float64)
    qty = np.asarray(classified["quantity"], dtype=np.float64)
    side = np.asarray(classified["aggressor_side"], dtype=np.int8)
    n = ts.shape[0]
    if n == 0:
        return _empty_levels()

    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    price = price[order]
    qty = qty[order]
    side = side[order]

    if spec.bar_type == "tick":
        weights = np.ones(n, dtype=np.float64)
        bar_index = assign_activity_bars(weights, float(spec.size))
    elif spec.bar_type == "volume":
        bar_index = assign_activity_bars(qty, float(spec.size))
    elif spec.bar_type == "dollar":
        bar_index = assign_activity_bars(price * qty, float(spec.size))
    elif spec.bar_type == "time":
        period_us = np.int64(float(spec.size) * 1_000_000)
        bar_index = assign_time_bars(ts, period_us)
    else:
        raise ValueError(f"unsupported bar_type: {spec.bar_type}")

    # bar start/end from trade timestamps
    max_bar = int(bar_index.max()) if n else -1
    n_bars = np.int64(max_bar + 1)
    bar_start, bar_end = bar_time_bounds(bar_index, ts, n_bars)

    # Stable lexicographic sort by (bar_index, price) before aggregation.
    sort_ord = np.lexsort((price, bar_index))
    lvl_bar, lvl_price, buy, sell, total = aggregate_footprint(
        bar_index[sort_ord], price[sort_ord], qty[sort_ord], side[sort_ord]
    )
    m = lvl_bar.shape[0]
    starts = bar_start[lvl_bar]
    ends = bar_end[lvl_bar]

    symbols = classified.get("symbol")
    if symbols is None:
        sym = np.full(m, "", dtype=object)
    else:
        # Single-symbol research windows: constant label (avoids O(n) scan).
        symbols = np.asarray(symbols)[order]
        sym = np.full(m, symbols[0], dtype=object)

    return {
        "symbol": sym,
        "bar_type": np.full(m, spec.bar_type, dtype=object),
        "bar_size": np.full(m, spec.label(), dtype=object),
        "bar_index": lvl_bar,
        "bar_start": starts,
        "bar_end": ends,
        "price": lvl_price,
        "buy_volume": buy,
        "sell_volume": sell,
        "total_volume": total,
        "delta": buy - sell,
    }


def build_bar_delta(levels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-bar and cumulative delta from footprint levels."""
    if levels["bar_index"].shape[0] == 0:
        return {
            "bar_index": np.empty(0, dtype=np.int64),
            "buy_volume": np.empty(0, dtype=np.float64),
            "sell_volume": np.empty(0, dtype=np.float64),
            "bar_delta": np.empty(0, dtype=np.float64),
            "cum_delta": np.empty(0, dtype=np.float64),
            "total_volume": np.empty(0, dtype=np.float64),
        }

    order = np.argsort(levels["bar_index"], kind="mergesort")
    bar_index = levels["bar_index"][order]
    buy = levels["buy_volume"][order]
    sell = levels["sell_volume"][order]
    bars, buys, sells, deltas, cum = bar_delta_and_cum(bar_index, buy, sell)

    # First row per bar in sorted order (O(levels), not O(bars×levels))
    _, first_idx = np.unique(bar_index, return_index=True)
    starts = levels["bar_start"][order][first_idx]
    ends = levels["bar_end"][order][first_idx]
    bar_type = levels["bar_type"][order][first_idx]
    bar_size = levels["bar_size"][order][first_idx]
    symbol = levels["symbol"][order][first_idx]

    return {
        "symbol": symbol,
        "bar_type": bar_type,
        "bar_size": bar_size,
        "bar_index": bars,
        "bar_start": starts,
        "bar_end": ends,
        "bar_delta": deltas,
        "cum_delta": cum,
        "buy_volume": buys,
        "sell_volume": sells,
        "total_volume": buys + sells,
    }


def _empty_levels() -> dict[str, np.ndarray]:
    return {
        "symbol": np.empty(0, dtype=object),
        "bar_type": np.empty(0, dtype=object),
        "bar_size": np.empty(0, dtype=object),
        "bar_index": np.empty(0, dtype=np.int64),
        "bar_start": np.empty(0, dtype=np.int64),
        "bar_end": np.empty(0, dtype=np.int64),
        "price": np.empty(0, dtype=np.float64),
        "buy_volume": np.empty(0, dtype=np.float64),
        "sell_volume": np.empty(0, dtype=np.float64),
        "total_volume": np.empty(0, dtype=np.float64),
        "delta": np.empty(0, dtype=np.float64),
    }


__all__ = [
    "DEFAULT_DOLLAR_SIZES",
    "DEFAULT_TICK_SIZES",
    "DEFAULT_TIME_SIZES_S",
    "DEFAULT_VOLUME_SIZES",
    "BarSpec",
    "build_bar_delta",
    "build_footprint_levels",
]
