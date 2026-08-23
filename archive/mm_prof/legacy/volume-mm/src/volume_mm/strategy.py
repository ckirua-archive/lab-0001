"""Deterministic, strictly backward-looking quote-skew research proxy.

This module evaluates counterfactual markouts from normalized USDⓈ-M trades.  It
models neither executable quotes nor fills and must not be used for live trading.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

import numpy as np
from numba import njit

from .constants import MarketType
from .models import Trade


@dataclass(frozen=True, slots=True)
class QuoteSkewParameters:
    """One fully specified profile/VWAP mean-reversion proxy configuration."""

    bar_size_ms: int
    vwap_deviation_threshold: float
    holding_horizon_bars: int
    half_spread_bps: float
    fee_bps: float
    vwap_window_bars: int = 20

    def __post_init__(self) -> None:
        for name in ("bar_size_ms", "holding_horizon_bars", "vwap_window_bars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("vwap_deviation_threshold", "half_spread_bps", "fee_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.vwap_deviation_threshold == 0.0:
            raise ValueError("vwap_deviation_threshold must be positive")

    @property
    def round_trip_cost_bps(self) -> float:
        """Return two quote half-spreads plus two per-side fees."""

        return 2.0 * (float(self.half_spread_bps) + float(self.fee_bps))


@dataclass(frozen=True, slots=True)
class TimeBars:
    """Contiguous time bars built only from trades observed within each bar."""

    start_time_ms: np.ndarray
    close: np.ndarray
    vwap: np.ndarray
    vwap_std: np.ndarray
    base_volume: np.ndarray

    def __post_init__(self) -> None:
        arrays = (self.start_time_ms, self.close, self.vwap, self.vwap_std, self.base_volume)
        if not all(array.ndim == 1 for array in arrays):
            raise ValueError("bar arrays must be one-dimensional")
        if not self.start_time_ms.size or len({array.size for array in arrays}) != 1:
            raise ValueError("bar arrays must be non-empty and aligned")
        if not np.issubdtype(self.start_time_ms.dtype, np.integer):
            raise ValueError("bar timestamps must be integers")
        if np.any(self.start_time_ms[1:] <= self.start_time_ms[:-1]):
            raise ValueError("bar timestamps must be strictly increasing")
        for array in arrays[1:]:
            if not np.all(np.isfinite(array)):
                raise ValueError("bar values must be finite")
            array.setflags(write=False)
        self.start_time_ms.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ProxyEvaluation:
    """Per-observation counterfactual returns for one parameter set and window."""

    event_time_ms: np.ndarray
    position: np.ndarray
    gross_return: np.ndarray
    net_return: np.ndarray
    markout: np.ndarray
    cost: np.ndarray

    def __post_init__(self) -> None:
        arrays = (self.event_time_ms, self.position, self.gross_return, self.net_return, self.markout, self.cost)
        if not self.event_time_ms.size or len({array.size for array in arrays}) != 1:
            raise ValueError("evaluation arrays must be non-empty and aligned")
        if not np.issubdtype(self.event_time_ms.dtype, np.integer):
            raise ValueError("event_time_ms must contain integers")
        if np.any(self.event_time_ms[1:] <= self.event_time_ms[:-1]):
            raise ValueError("event_time_ms must be strictly increasing")
        if not np.all(np.isin(self.position, (-1.0, 0.0, 1.0))):
            raise ValueError("position must be -1, 0, or 1")
        for array in arrays:
            if not np.all(np.isfinite(array)):
                raise ValueError("evaluation arrays must be finite")
            array.setflags(write=False)

    @property
    def active(self) -> np.ndarray:
        """Return the immutable boolean mask of active counterfactual quotes."""

        result = self.position != 0.0
        result.setflags(write=False)
        return result


def _normalized_um_trades(trades: Iterable[Trade]) -> tuple[Trade, ...]:
    records = tuple(trades)
    if not records:
        raise ValueError("at least one normalized UM trade is required")
    first_time: int | None = None
    symbol: str | None = None
    for trade in records:
        if not isinstance(trade, Trade):
            raise TypeError("trades must contain normalized Trade records")
        if trade.market_type is not MarketType.UM:
            raise ValueError("quote-skew proxy accepts only USDⓈ-M trades")
        if trade.base_qty is None or trade.quote_qty is None:
            raise ValueError("USDⓈ-M trades require base_qty and quote_qty")
        if symbol is None:
            symbol = trade.symbol
        elif trade.symbol != symbol:
            raise ValueError("trades cannot mix symbols")
        if first_time is not None and trade.event_time_ms < first_time:
            raise ValueError("trades must have nondecreasing event_time_ms")
        first_time = trade.event_time_ms
    return records


def build_time_bars(trades: Iterable[Trade], parameters: QuoteSkewParameters) -> TimeBars:
    """Build contiguous trailing-VWAP time bars without using later trades.

    Empty bars carry the immediately preceding close and have zero volume.  This
    preserves elapsed time in holding horizons while never inventing a price.
    """

    records = _normalized_um_trades(trades)
    times = np.fromiter((trade.event_time_ms for trade in records), dtype=np.int64, count=len(records))
    prices = np.fromiter((trade.price for trade in records), dtype=np.float64, count=len(records))
    base_qty = np.fromiter((float(trade.base_qty) for trade in records), dtype=np.float64, count=len(records))
    quote_qty = np.fromiter((float(trade.quote_qty) for trade in records), dtype=np.float64, count=len(records))

    first_start = (int(times[0]) // parameters.bar_size_ms) * parameters.bar_size_ms
    last_start = (int(times[-1]) // parameters.bar_size_ms) * parameters.bar_size_ms
    bar_count = (last_start - first_start) // parameters.bar_size_ms + 1
    if bar_count > 10_000_000:
        raise ValueError("requested bar size creates too many time bars")
    bar_index = ((times - first_start) // parameters.bar_size_ms).astype(np.int64, copy=False)

    base_volume = np.bincount(bar_index, weights=base_qty, minlength=bar_count).astype(np.float64, copy=False)
    quote_volume = np.bincount(bar_index, weights=quote_qty, minlength=bar_count).astype(np.float64, copy=False)
    squared_quote_volume = np.bincount(
        bar_index, weights=prices * prices * base_qty, minlength=bar_count
    ).astype(np.float64, copy=False)
    vwap_by_bar = np.divide(quote_volume, base_volume, out=np.zeros(bar_count, dtype=np.float64), where=base_volume > 0.0)

    reversed_indices = bar_index[::-1]
    active_indices, reversed_positions = np.unique(reversed_indices, return_index=True)
    close_at_active = prices[len(prices) - 1 - reversed_positions]
    close = np.empty(bar_count, dtype=np.float64)
    close[:] = np.interp(np.arange(bar_count, dtype=np.float64), active_indices, close_at_active)

    window = parameters.vwap_window_bars
    cumulative_base = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(base_volume)))
    cumulative_quote = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(quote_volume)))
    cumulative_square = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(squared_quote_volume)))
    starts = np.maximum(np.arange(bar_count, dtype=np.int64) + 1 - window, 0)
    trailing_base = cumulative_base[1:] - cumulative_base[starts]
    trailing_quote = cumulative_quote[1:] - cumulative_quote[starts]
    trailing_square = cumulative_square[1:] - cumulative_square[starts]
    vwap = np.divide(trailing_quote, trailing_base, out=close.copy(), where=trailing_base > 0.0)
    second_moment = np.divide(trailing_square, trailing_base, out=vwap * vwap, where=trailing_base > 0.0)
    vwap_std = np.sqrt(np.maximum(second_moment - vwap * vwap, 0.0))

    return TimeBars(
        start_time_ms=first_start + np.arange(bar_count, dtype=np.int64) * parameters.bar_size_ms,
        close=close,
        vwap=vwap,
        vwap_std=vwap_std,
        base_volume=base_volume,
    )


@njit(cache=True)
def _evaluate_proxy(
    close: np.ndarray,
    vwap: np.ndarray,
    vwap_std: np.ndarray,
    threshold: float,
    horizon: int,
    round_trip_cost: float,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = stop - start - horizon
    position = np.zeros(size, dtype=np.float64)
    gross = np.zeros(size, dtype=np.float64)
    net = np.zeros(size, dtype=np.float64)
    markout = np.zeros(size, dtype=np.float64)
    cost = np.zeros(size, dtype=np.float64)
    for offset in range(size):
        index = start + offset
        deviation = close[index] - vwap[index]
        if vwap_std[index] > 0.0 and abs(deviation) >= threshold * vwap_std[index]:
            side = -1.0 if deviation > 0.0 else 1.0
            forward_return = close[index + horizon] / close[index] - 1.0
            position[offset] = side
            markout[offset] = side * forward_return
            gross[offset] = side * forward_return
            cost[offset] = round_trip_cost / 10_000.0
            net[offset] = gross[offset] - cost[offset]
    return position, gross, net, markout, cost


def evaluate_quote_skew_proxy(
    bars: TimeBars,
    parameters: QuoteSkewParameters,
    *,
    start_index: int = 0,
    stop_index: int | None = None,
) -> ProxyEvaluation:
    """Evaluate a mean-reversion quote-skew proxy on one closed bar interval.

    Every forward markout ends inside ``[start_index, stop_index)``.  Thus a
    training invocation cannot consume a price from a future test partition.
    """

    stop = bars.close.size if stop_index is None else stop_index
    if isinstance(start_index, bool) or isinstance(stop, bool) or not isinstance(start_index, int) or not isinstance(stop, int):
        raise TypeError("start_index and stop_index must be integers")
    if start_index < 0 or stop > bars.close.size or start_index >= stop:
        raise ValueError("evaluation window is outside available bars")
    if stop - start_index <= parameters.holding_horizon_bars:
        raise ValueError("evaluation window is too short for holding_horizon_bars")
    position, gross, net, markout, cost = _evaluate_proxy(
        bars.close,
        bars.vwap,
        bars.vwap_std,
        float(parameters.vwap_deviation_threshold),
        parameters.holding_horizon_bars,
        parameters.round_trip_cost_bps,
        start_index,
        stop,
    )
    return ProxyEvaluation(
        event_time_ms=bars.start_time_ms[start_index : stop - parameters.holding_horizon_bars].copy(),
        position=position,
        gross_return=gross,
        net_return=net,
        markout=markout,
        cost=cost,
    )


__all__ = [
    "ProxyEvaluation",
    "QuoteSkewParameters",
    "TimeBars",
    "build_time_bars",
    "evaluate_quote_skew_proxy",
]
