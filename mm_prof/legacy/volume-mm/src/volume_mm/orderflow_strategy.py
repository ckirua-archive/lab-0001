"""Causally timed minute-bar order-flow divergence/stall research proxy.

This is a counterfactual quote-skew research model, not an execution model.  It
uses only completed minute-bar OHLC/VWAP and classified buy/sell volume; an
imbalance is deliberately not described or interpreted as absorption.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numba import njit


@dataclass(frozen=True, slots=True)
class OrderFlowParameters:
    """One fully specified minute-bar divergence/stall configuration."""

    lookback_bars: int
    delta_zscore_threshold: float
    imbalance_threshold: float
    price_extension_bps: float
    holding_horizon_bars: int
    half_spread_bps: float
    fee_bps: float

    def __post_init__(self) -> None:
        for name in ("lookback_bars", "holding_horizon_bars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("delta_zscore_threshold", "imbalance_threshold", "price_extension_bps", "half_spread_bps", "fee_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.delta_zscore_threshold == 0.0:
            raise ValueError("delta_zscore_threshold must be positive")
        if not 0.0 < self.imbalance_threshold <= 1.0:
            raise ValueError("imbalance_threshold must be in (0, 1]")
        if self.price_extension_bps == 0.0:
            raise ValueError("price_extension_bps must be positive")

    @property
    def round_trip_cost_bps(self) -> float:
        """Return two half-spreads plus two per-side fees."""

        return 2.0 * (float(self.half_spread_bps) + float(self.fee_bps))


@dataclass(frozen=True, slots=True)
class OrderFlowMinuteBars:
    """Aligned, contiguous minute summaries observed at each bar close."""

    start_time_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vwap: np.ndarray
    buy_volume: np.ndarray
    sell_volume: np.ndarray

    def __post_init__(self) -> None:
        arrays = (self.start_time_ms, self.open, self.high, self.low, self.close, self.vwap, self.buy_volume, self.sell_volume)
        if not all(array.ndim == 1 for array in arrays):
            raise ValueError("minute-bar arrays must be one-dimensional")
        if not self.start_time_ms.size or len({array.size for array in arrays}) != 1:
            raise ValueError("minute-bar arrays must be non-empty and aligned")
        if not np.issubdtype(self.start_time_ms.dtype, np.integer):
            raise ValueError("minute-bar timestamps must be integers")
        if np.any(self.start_time_ms % 60_000) or np.any(self.start_time_ms[1:] - self.start_time_ms[:-1] != 60_000):
            raise ValueError("minute bars must be contiguous at one-minute boundaries")
        numeric = arrays[1:]
        if not all(np.all(np.isfinite(array)) for array in numeric):
            raise ValueError("minute-bar values must be finite")
        if any(np.any(array <= 0.0) for array in (self.open, self.high, self.low, self.close, self.vwap)):
            raise ValueError("minute-bar prices and VWAP must be positive")
        if np.any(self.low > self.high) or np.any(self.open < self.low) or np.any(self.open > self.high) or np.any(self.close < self.low) or np.any(self.close > self.high):
            raise ValueError("minute-bar OHLC values are inconsistent")
        if np.any(self.buy_volume < 0.0) or np.any(self.sell_volume < 0.0) or np.any(self.buy_volume + self.sell_volume <= 0.0):
            raise ValueError("minute-bar classified volume must be positive")
        for array in arrays:
            array.setflags(write=False)


@dataclass(frozen=True, slots=True)
class OrderFlowEvaluation:
    """Per-bar causal counterfactual markouts for one parameter set."""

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
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("evaluation arrays must be finite")
        for array in arrays:
            array.setflags(write=False)


@njit(cache=True)
def _evaluate_orderflow(
    close: np.ndarray,
    vwap: np.ndarray,
    buy_volume: np.ndarray,
    sell_volume: np.ndarray,
    lookback: int,
    delta_zscore_threshold: float,
    imbalance_threshold: float,
    price_extension_bps: float,
    horizon: int,
    round_trip_cost_bps: float,
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = stop - start - horizon
    position = np.zeros(size, dtype=np.float64)
    gross = np.zeros(size, dtype=np.float64)
    net = np.zeros(size, dtype=np.float64)
    markout = np.zeros(size, dtype=np.float64)
    cost = np.zeros(size, dtype=np.float64)
    first = start
    if first < lookback:
        first = lookback
    prior_sum = 0.0
    prior_square_sum = 0.0
    for prior_index in range(first - lookback, first):
        prior_total = buy_volume[prior_index] + sell_volume[prior_index]
        prior_delta = (buy_volume[prior_index] - sell_volume[prior_index]) / prior_total
        prior_sum += prior_delta
        prior_square_sum += prior_delta * prior_delta
    for offset in range(size):
        index = start + offset
        if index < first:
            continue
        mean = prior_sum / lookback
        variance = prior_square_sum / lookback - mean * mean
        if variance > 0.0:
            total = buy_volume[index] + sell_volume[index]
            imbalance = (buy_volume[index] - sell_volume[index]) / total
            delta_zscore = (imbalance - mean) / np.sqrt(variance)
            extension_bps = (close[index] / vwap[index] - 1.0) * 10_000.0
            side = 0.0
            # Strong signed flow with price extended *against* it is a divergence/stall.
            if delta_zscore >= delta_zscore_threshold and imbalance >= imbalance_threshold and extension_bps <= -price_extension_bps:
                side = -1.0
            elif delta_zscore <= -delta_zscore_threshold and imbalance <= -imbalance_threshold and extension_bps >= price_extension_bps:
                side = 1.0
            if side != 0.0:
                forward_return = close[index + horizon] / close[index] - 1.0
                position[offset] = side
                markout[offset] = side * forward_return
                gross[offset] = markout[offset]
                cost[offset] = round_trip_cost_bps / 10_000.0
                net[offset] = gross[offset] - cost[offset]
        previous_total = buy_volume[index - lookback] + sell_volume[index - lookback]
        previous_delta = (buy_volume[index - lookback] - sell_volume[index - lookback]) / previous_total
        current_total = buy_volume[index] + sell_volume[index]
        current_delta = (buy_volume[index] - sell_volume[index]) / current_total
        prior_sum += current_delta - previous_delta
        prior_square_sum += current_delta * current_delta - previous_delta * previous_delta
    return position, gross, net, markout, cost


def evaluate_orderflow_proxy(
    bars: OrderFlowMinuteBars,
    parameters: OrderFlowParameters,
    *,
    start_index: int = 0,
    stop_index: int | None = None,
) -> OrderFlowEvaluation:
    """Evaluate only closed-bar signals whose markouts end within the window.

    Delta normalization at minute ``t`` uses the preceding ``lookback_bars``
    observations only.  The close/VWAP and classified volume at ``t`` are known
    when the decision is formed; no later bar participates in the signal.
    """

    if not isinstance(parameters, OrderFlowParameters):
        raise TypeError("parameters must be an OrderFlowParameters")
    stop = bars.close.size if stop_index is None else stop_index
    if isinstance(start_index, bool) or isinstance(stop, bool) or not isinstance(start_index, int) or not isinstance(stop, int):
        raise TypeError("start_index and stop_index must be integers")
    if start_index < 0 or stop > bars.close.size or start_index >= stop:
        raise ValueError("evaluation window is outside available minute bars")
    if stop - start_index <= parameters.holding_horizon_bars:
        raise ValueError("evaluation window is too short for holding_horizon_bars")
    position, gross, net, markout, cost = _evaluate_orderflow(
        bars.close,
        bars.vwap,
        bars.buy_volume,
        bars.sell_volume,
        parameters.lookback_bars,
        float(parameters.delta_zscore_threshold),
        float(parameters.imbalance_threshold),
        float(parameters.price_extension_bps),
        parameters.holding_horizon_bars,
        parameters.round_trip_cost_bps,
        start_index,
        stop,
    )
    return OrderFlowEvaluation(
        event_time_ms=bars.start_time_ms[start_index : stop - parameters.holding_horizon_bars].copy(),
        position=position,
        gross_return=gross,
        net_return=net,
        markout=markout,
        cost=cost,
    )


__all__ = ["OrderFlowEvaluation", "OrderFlowMinuteBars", "OrderFlowParameters", "evaluate_orderflow_proxy"]
