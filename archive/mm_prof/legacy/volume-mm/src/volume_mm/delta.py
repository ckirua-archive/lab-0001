"""Delta and footprint-imbalance facts derived from aggressor-classified flow.

A footprint cell is already an aggregation of aggressive buy and sell trades.  This
module deliberately does not infer an execution sequence inside one cell (or bar):
cell delta is therefore buy volume minus sell volume, while cumulative delta advances
only at completed bars in the caller-supplied chronological order.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal

import numpy as np
from numba import njit

from .models import FootprintBar, FootprintCell

Quantity = Literal["contracts", "base", "quote"]


@njit(cache=True)
def _classify_imbalances(
    buy: np.ndarray, sell: np.ndarray, ratio_threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return buy flags, sell flags, and signed direction for ordered levels."""
    size = buy.shape[0]
    buy_flags = np.zeros(size, dtype=np.bool_)
    sell_flags = np.zeros(size, dtype=np.bool_)
    direction = np.zeros(size, dtype=np.int8)
    for index in range(size):
        buy_volume = buy[index]
        sell_volume = sell[index]
        if buy_volume > sell_volume:
            if sell_volume == 0.0 or buy_volume / sell_volume >= ratio_threshold:
                buy_flags[index] = True
                direction[index] = 1
        elif sell_volume > buy_volume:
            if buy_volume == 0.0 or sell_volume / buy_volume >= ratio_threshold:
                sell_flags[index] = True
                direction[index] = -1
    return buy_flags, sell_flags, direction


@njit(cache=True)
def _stack_imbalances(
    direction: np.ndarray,
    offsets: np.ndarray,
    across_bars: bool,
    minimum_stack_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate directional run lengths without looking ahead."""
    count = direction.shape[0]
    stack_length = np.zeros(count, dtype=np.int32)
    stacked = np.zeros(count, dtype=np.bool_)
    previous_direction = np.int8(0)
    previous_length = 0

    for bar_index in range(offsets.shape[0] - 1):
        start = offsets[bar_index]
        stop = offsets[bar_index + 1]
        if not across_bars or start == stop:
            previous_direction = np.int8(0)
            previous_length = 0
        for index in range(start, stop):
            current_direction = direction[index]
            if current_direction == 0:
                previous_direction = np.int8(0)
                previous_length = 0
            elif current_direction == previous_direction:
                previous_length += 1
            else:
                previous_direction = current_direction
                previous_length = 1
            stack_length[index] = previous_length
            stacked[index] = previous_length >= minimum_stack_length
    return stack_length, stacked

@njit(cache=True)
def _aggregate_bars(
    cell_delta: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate spatial cell deltas into chronological bar cumulative delta."""
    bar_count = offsets.shape[0] - 1
    bar_delta = np.zeros(bar_count, dtype=np.float64)
    cumulative_delta = np.zeros(bar_count, dtype=np.float64)
    running_delta = 0.0
    for bar_index in range(bar_count):
        for cell_index in range(offsets[bar_index], offsets[bar_index + 1]):
            bar_delta[bar_index] += cell_delta[cell_index]
        running_delta += bar_delta[bar_index]
        cumulative_delta[bar_index] = running_delta
    return bar_delta, cumulative_delta


def _freeze(values: np.ndarray) -> np.ndarray:
    """Mark a result array read-only before exposing it to callers."""
    values.setflags(write=False)
    return values


def _validate_quantity(quantity: str) -> Quantity:
    if quantity not in ("contracts", "base", "quote"):
        raise ValueError("quantity must be one of: contracts, base, quote")
    return quantity  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class DeltaConfig:
    """Explicit settings for imbalance detection.

    ``imbalance_ratio`` and ``minimum_stack_length`` have no defaults so research
    code must record its chosen thresholds.  A level is buy (sell) imbalanced only
    when its buy (sell) volume is strictly larger than the opposing volume and meets
    the ratio threshold.  A nonzero volume against zero opposing volume is imbalanced.
    """

    imbalance_ratio: float
    minimum_stack_length: int
    quantity: Quantity = "base"
    across_bars: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.imbalance_ratio, bool)
            or not isinstance(self.imbalance_ratio, (int, float))
            or not isfinite(self.imbalance_ratio)
            or self.imbalance_ratio < 1.0
        ):
            raise ValueError("imbalance_ratio must be a finite number at least one")
        if (
            isinstance(self.minimum_stack_length, bool)
            or not isinstance(self.minimum_stack_length, int)
            or self.minimum_stack_length < 1
        ):
            raise ValueError("minimum_stack_length must be a positive integer")
        object.__setattr__(self, "quantity", _validate_quantity(self.quantity))
        if not isinstance(self.across_bars, bool):
            raise ValueError("across_bars must be a bool")


@dataclass(frozen=True, slots=True)
class DeltaBar:
    """Per-level delta and imbalance facts, retaining the originating footprint bar."""

    source: FootprintBar
    prices: np.ndarray
    buy_volume: np.ndarray
    sell_volume: np.ndarray
    cell_delta: np.ndarray
    buy_imbalance: np.ndarray
    sell_imbalance: np.ndarray
    imbalance_direction: np.ndarray
    stack_length: np.ndarray
    stacked_imbalance: np.ndarray
    delta: float
    cumulative_delta: float

    @property
    def cell_count(self) -> int:
        return int(self.prices.size)


@dataclass(frozen=True, slots=True)
class DeltaSession:
    """Chronological per-bar delta facts for one footprint stream.

    The `source` attached to each :class:`DeltaBar` retains venue, market, symbol,
    archive, digest, and ingest lineage.  Empty input returns an empty session with
    zero totals and read-only empty arrays.
    """

    bars: tuple[DeltaBar, ...]
    bar_delta: np.ndarray
    cumulative_delta: np.ndarray
    total_delta: float

    @property
    def source_bars(self) -> tuple[FootprintBar, ...]:
        return tuple(bar.source for bar in self.bars)


def _cell_volumes(cell: FootprintCell, quantity: Quantity) -> tuple[float, float]:
    buy = getattr(cell, f"buy_{quantity}_qty")
    sell = getattr(cell, f"sell_{quantity}_qty")
    if buy is None or sell is None:
        raise ValueError(
            f"footprint cell at {cell.price} lacks explicit buy/sell {quantity} volume; "
            "missing volume is not zero activity"
        )
    return float(buy), float(sell)


def _validate_bars(bars: tuple[FootprintBar, ...]) -> None:
    previous_start: int | None = None
    identity: tuple[str, object, str] | None = None
    for bar in bars:
        if not isinstance(bar, FootprintBar):
            raise TypeError("bars must contain FootprintBar records")
        current_identity = (bar.venue, bar.market_type, bar.symbol)
        if identity is None:
            identity = current_identity
        elif current_identity != identity:
            raise ValueError("all bars in a delta session must share venue, market, and symbol")
        if previous_start is not None and bar.bar_start_time_ms < previous_start:
            raise ValueError("bars must be supplied in non-decreasing bar_start_time_ms order")
        previous_start = bar.bar_start_time_ms


def compute_delta(bars: Iterable[FootprintBar], config: DeltaConfig) -> DeltaSession:
    """Compute immutable, directly backtestable delta and imbalance facts.

    Bars are consumed once and processed only in supplied chronological order.  With
    ``across_bars=False`` directional runs reset at every bar.  With it enabled, a
    run can continue from the last populated level of one supplied bar to the first
    populated level of its next bar; an empty bar always breaks the run.  This makes
    cross-bar behaviour explicit without inventing a tick size for sparse cells.
    """
    if not isinstance(config, DeltaConfig):
        raise TypeError("config must be a DeltaConfig")
    source_bars = tuple(bars)
    _validate_bars(source_bars)

    bar_count = len(source_bars)
    offsets = np.empty(bar_count + 1, dtype=np.int64)
    offsets[0] = 0
    for index, bar in enumerate(source_bars):
        offsets[index + 1] = offsets[index] + len(bar.cells)
    cell_count = int(offsets[-1])

    prices = np.empty(cell_count, dtype=np.float64)
    buy_volume = np.empty(cell_count, dtype=np.float64)
    sell_volume = np.empty(cell_count, dtype=np.float64)
    write_index = 0
    for bar in source_bars:
        for cell in bar.cells:
            buy, sell = _cell_volumes(cell, config.quantity)
            prices[write_index] = cell.price
            buy_volume[write_index] = buy
            sell_volume[write_index] = sell
            write_index += 1

    cell_delta = buy_volume - sell_volume
    buy_flags, sell_flags, direction = _classify_imbalances(
        buy_volume, sell_volume, float(config.imbalance_ratio)
    )
    stack_length, stacked = _stack_imbalances(
        direction, offsets, config.across_bars, config.minimum_stack_length
    )

    bar_delta, cumulative_delta = _aggregate_bars(cell_delta, offsets)
    result_bars: list[DeltaBar] = []
    for index, source in enumerate(source_bars):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        delta = float(bar_delta[index])
        cumulative = float(cumulative_delta[index])
        result_bars.append(
            DeltaBar(
                source=source,
                prices=_freeze(prices[start:stop]),
                buy_volume=_freeze(buy_volume[start:stop]),
                sell_volume=_freeze(sell_volume[start:stop]),
                cell_delta=_freeze(cell_delta[start:stop]),
                buy_imbalance=_freeze(buy_flags[start:stop]),
                sell_imbalance=_freeze(sell_flags[start:stop]),
                imbalance_direction=_freeze(direction[start:stop]),
                stack_length=_freeze(stack_length[start:stop]),
                stacked_imbalance=_freeze(stacked[start:stop]),
                delta=delta,
                cumulative_delta=cumulative,
            )
        )

    return DeltaSession(
        bars=tuple(result_bars),
        bar_delta=_freeze(bar_delta),
        cumulative_delta=_freeze(cumulative_delta),
        total_delta=float(cumulative_delta[-1]) if bar_count else 0.0,
    )


__all__ = ["DeltaBar", "DeltaConfig", "DeltaSession", "Quantity", "compute_delta"]
