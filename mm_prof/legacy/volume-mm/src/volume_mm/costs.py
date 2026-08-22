"""Execution costs, markouts, and inventory-skew baselines.

All monetary-friction inputs and outputs named ``*_bps`` are basis points of
executed notional (one basis point is ``1 / 10_000``).  Outputs named
``*_return`` are dimensionless fractional returns.  ``order_sizes`` and
``depth_sizes`` use the same *native* size unit for one market; this module
never converts or pools UM and CM liquidity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Iterable

import numpy as np
from numba import njit

from .constants import MarketType

_BPS_PER_RETURN = 10_000.0


class MissingDepthPolicy(str, Enum):
    """How a non-zero impact model handles an order without usable depth."""

    RAISE = "raise"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class MarketIdentity:
    """The sole market represented by an input and every resulting row."""

    venue: str
    market_type: MarketType | str
    symbol: str

    def __post_init__(self) -> None:
        if not isinstance(self.venue, str) or not self.venue.strip():
            raise ValueError("venue must be a non-empty string")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        try:
            market_type = self.market_type if isinstance(self.market_type, MarketType) else MarketType(self.market_type)
        except (TypeError, ValueError) as error:
            raise ValueError("market_type must be a supported MarketType") from error
        object.__setattr__(self, "market_type", market_type)


@dataclass(frozen=True, slots=True)
class ExecutionCostModel:
    """Per-fill costs expressed in basis points of executed notional.

    ``half_spread_bps`` and ``fee_bps`` are charged once for every non-zero
    fill.  ``impact_bps_at_full_depth`` is additionally charged as
    ``impact_bps_at_full_depth * (abs(order_size) / depth_size)**impact_exponent``.
    Thus depth and size must be expressed in the same native market unit.
    """

    half_spread_bps: float = 0.0
    fee_bps: float = 0.0
    impact_bps_at_full_depth: float = 0.0
    impact_exponent: float = 1.0
    missing_depth_policy: MissingDepthPolicy | str = MissingDepthPolicy.RAISE

    def __post_init__(self) -> None:
        for name in ("half_spread_bps", "fee_bps", "impact_bps_at_full_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number of basis points")
            object.__setattr__(self, name, float(value))
        if (
            isinstance(self.impact_exponent, bool)
            or not isinstance(self.impact_exponent, (int, float))
            or not isfinite(self.impact_exponent)
            or self.impact_exponent <= 0
        ):
            raise ValueError("impact_exponent must be a finite number greater than zero")
        object.__setattr__(self, "impact_exponent", float(self.impact_exponent))
        try:
            policy = (
                self.missing_depth_policy
                if isinstance(self.missing_depth_policy, MissingDepthPolicy)
                else MissingDepthPolicy(self.missing_depth_policy)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("missing_depth_policy must be 'raise' or 'unavailable'") from error
        object.__setattr__(self, "missing_depth_policy", policy)


@dataclass(frozen=True, slots=True)
class ExecutionCosts:
    """Per-fill execution friction in bps and fractional-return units."""

    market: MarketIdentity
    timestamps: np.ndarray
    signed_order_sizes: np.ndarray
    half_spread_bps: np.ndarray
    fee_bps: np.ndarray
    impact_bps: np.ndarray
    total_bps: np.ndarray
    total_return: np.ndarray
    available: np.ndarray


@dataclass(frozen=True, slots=True)
class MarkoutOutcomes:
    """A directional fill's markout and net outcome, all aligned per event.

    ``gross_return`` is ``fill_side * (later_mid / entry_mid - 1)``.  A true
    value in ``adverse_selection`` means the later mid moved against a nonzero
    fill *before* execution costs; unavailable costs make net values NaN.
    """

    market: MarketIdentity
    entry_timestamps: np.ndarray
    markout_timestamps: np.ndarray
    signed_order_sizes: np.ndarray
    gross_return: np.ndarray
    cost_bps: np.ndarray
    cost_return: np.ndarray
    net_return: np.ndarray
    adverse_selection: np.ndarray
    available: np.ndarray


@dataclass(frozen=True, slots=True)
class TwoSidedQuoteOutcomes:
    """Outcome of independent bid and ask fills plus size-weighted combined returns."""

    market: MarketIdentity
    bid: MarkoutOutcomes
    ask: MarkoutOutcomes
    gross_return: np.ndarray
    cost_bps: np.ndarray
    net_return: np.ndarray
    available: np.ndarray


@dataclass(frozen=True, slots=True)
class InventoryBaselineComparison:
    """Candidate result versus an inventory-reducing naive strategy under identical costs."""

    market: MarketIdentity
    candidate: MarkoutOutcomes
    baseline: MarkoutOutcomes
    baseline_signed_order_sizes: np.ndarray
    excess_net_return: np.ndarray
    beats_baseline: np.ndarray


def _freeze(array: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(array).copy()
    result.flags.writeable = False
    return result


def _as_float_vector(values: Iterable[float] | np.ndarray, name: str, *, positive: bool = False) -> np.ndarray:
    try:
        array = np.asarray(values if isinstance(values, np.ndarray) else tuple(values), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional numeric iterable") from error
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional numeric iterable")
    if not np.all(np.isfinite(array)) or (positive and not np.all(array > 0)):
        requirement = "finite and greater than zero" if positive else "finite"
        raise ValueError(f"{name} must be {requirement}")
    return np.ascontiguousarray(array)

def _as_depth_vector(values: Iterable[float] | np.ndarray) -> np.ndarray:
    """Normalize optional depth, retaining NaN as an explicit missing observation."""
    try:
        array = np.asarray(values if isinstance(values, np.ndarray) else tuple(values), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("depth_sizes must be a one-dimensional numeric iterable") from error
    if array.ndim != 1 or array.size == 0:
        raise ValueError("depth_sizes must be a non-empty one-dimensional numeric iterable")
    if np.any(np.isinf(array)) or np.any(array[~np.isnan(array)] <= 0.0):
        raise ValueError("depth_sizes must contain positive finite sizes or NaN for missing depth")
    return np.ascontiguousarray(array)


def _as_timestamps(values: Iterable[int] | np.ndarray, name: str) -> np.ndarray:
    try:
        raw = np.asarray(values if isinstance(values, np.ndarray) else tuple(values))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional integer iterable") from error
    if raw.ndim != 1 or raw.size == 0 or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must be a non-empty one-dimensional integer iterable")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer iterable")
    array = np.ascontiguousarray(raw, dtype=np.int64)
    if np.any(array <= 0) or np.any(array[1:] < array[:-1]):
        raise ValueError(f"{name} must be positive and nondecreasing")
    return array


def _require_market(market: MarketIdentity) -> MarketIdentity:
    if not isinstance(market, MarketIdentity):
        raise TypeError("market must be one MarketIdentity; mixed-market arrays are not supported")
    return market


def _same_length(name: str, *arrays: np.ndarray) -> None:
    if any(array.size != arrays[0].size for array in arrays[1:]):
        raise ValueError(f"{name} must have matching lengths")


@njit(cache=True)
def _cost_components(
    signed_order_sizes: np.ndarray,
    depth_sizes: np.ndarray,
    has_depth: bool,
    half_spread_bps: float,
    fee_bps: float,
    impact_bps_at_full_depth: float,
    impact_exponent: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = signed_order_sizes.size
    spreads = np.empty(size, dtype=np.float64)
    fees = np.empty(size, dtype=np.float64)
    impacts = np.empty(size, dtype=np.float64)
    available = np.empty(size, dtype=np.bool_)
    for index in range(size):
        if signed_order_sizes[index] == 0.0:
            spreads[index] = 0.0
            fees[index] = 0.0
            impacts[index] = 0.0
            available[index] = True
        elif impact_bps_at_full_depth > 0.0 and (not has_depth or not np.isfinite(depth_sizes[index]) or depth_sizes[index] <= 0.0):
            spreads[index] = np.nan
            fees[index] = np.nan
            impacts[index] = np.nan
            available[index] = False
        else:
            spreads[index] = half_spread_bps
            fees[index] = fee_bps
            if impact_bps_at_full_depth > 0.0:
                impacts[index] = impact_bps_at_full_depth * (abs(signed_order_sizes[index]) / depth_sizes[index]) ** impact_exponent
            else:
                impacts[index] = 0.0
            available[index] = True
    return spreads, fees, impacts, available


def execution_costs(
    market: MarketIdentity,
    timestamps: Iterable[int] | np.ndarray,
    signed_order_sizes: Iterable[float] | np.ndarray,
    *,
    depth_sizes: Iterable[float] | np.ndarray | None = None,
    model: ExecutionCostModel = ExecutionCostModel(),
) -> ExecutionCosts:
    """Calculate one-way fill costs without assuming liquidity where depth is absent.

    An order size of zero costs zero and does not require depth.  With a
    non-zero impact model, absent, NaN, zero, or negative depth either raises
    or produces unavailable (NaN) costs according to ``missing_depth_policy``.
    """
    market = _require_market(market)
    if not isinstance(model, ExecutionCostModel):
        raise TypeError("model must be an ExecutionCostModel")
    time_array = _as_timestamps(timestamps, "timestamps")
    size_array = _as_float_vector(signed_order_sizes, "signed_order_sizes")
    _same_length("timestamps and signed_order_sizes", time_array, size_array)
    has_depth = depth_sizes is not None
    if has_depth:
        depth_array = _as_depth_vector(depth_sizes)
        _same_length("depth_sizes and signed_order_sizes", depth_array, size_array)
    else:
        depth_array = np.empty(size_array.size, dtype=np.float64)
        depth_array.fill(np.nan)
    spread, fees, impact, available = _cost_components(
        size_array,
        depth_array,
        has_depth,
        model.half_spread_bps,
        model.fee_bps,
        model.impact_bps_at_full_depth,
        model.impact_exponent,
    )
    if not np.all(available) and model.missing_depth_policy is MissingDepthPolicy.RAISE:
        raise ValueError("non-zero impact requires finite positive depth_sizes for every non-zero order")
    total_bps = spread + fees + impact
    total_return = total_bps / _BPS_PER_RETURN
    return ExecutionCosts(
        market=market,
        timestamps=_freeze(time_array),
        signed_order_sizes=_freeze(size_array),
        half_spread_bps=_freeze(spread),
        fee_bps=_freeze(fees),
        impact_bps=_freeze(impact),
        total_bps=_freeze(total_bps),
        total_return=_freeze(total_return),
        available=_freeze(available),
    )


def markout_outcomes(
    market: MarketIdentity,
    entry_timestamps: Iterable[int] | np.ndarray,
    markout_timestamps: Iterable[int] | np.ndarray,
    entry_mid_prices: Iterable[float] | np.ndarray,
    markout_mid_prices: Iterable[float] | np.ndarray,
    signed_order_sizes: Iterable[float] | np.ndarray,
    *,
    depth_sizes: Iterable[float] | np.ndarray | None = None,
    model: ExecutionCostModel = ExecutionCostModel(),
) -> MarkoutOutcomes:
    """Calculate later-mid markouts after one directional fill.

    Every markout timestamp must be strictly later than its aligned entry
    timestamp, which prevents a forward target from using a contemporaneous or
    earlier price.
    """
    market = _require_market(market)
    entry_time_array = _as_timestamps(entry_timestamps, "entry_timestamps")
    markout_time_array = _as_timestamps(markout_timestamps, "markout_timestamps")
    entry_array = _as_float_vector(entry_mid_prices, "entry_mid_prices", positive=True)
    markout_array = _as_float_vector(markout_mid_prices, "markout_mid_prices", positive=True)
    size_array = _as_float_vector(signed_order_sizes, "signed_order_sizes")
    _same_length(
        "markout inputs",
        entry_time_array,
        markout_time_array,
        entry_array,
        markout_array,
        size_array,
    )
    if np.any(markout_time_array <= entry_time_array):
        raise ValueError("markout_timestamps must be strictly later than entry_timestamps")
    costs = execution_costs(market, entry_time_array, size_array, depth_sizes=depth_sizes, model=model)
    sides = np.sign(size_array)
    gross = sides * (markout_array / entry_array - 1.0)
    # A zero-size row has no economic outcome, even if an input price changed.
    gross[size_array == 0.0] = 0.0
    net = gross - costs.total_return
    adverse = (size_array != 0.0) & (gross < 0.0)
    return MarkoutOutcomes(
        market=market,
        entry_timestamps=_freeze(entry_time_array),
        markout_timestamps=_freeze(markout_time_array),
        signed_order_sizes=_freeze(size_array),
        gross_return=_freeze(gross),
        cost_bps=costs.total_bps,
        cost_return=costs.total_return,
        net_return=_freeze(net),
        adverse_selection=_freeze(adverse),
        available=costs.available,
    )


def evaluate_directional(*args: object, **kwargs: object) -> MarkoutOutcomes:
    """Evaluate directional fills; this is the explicit directional API."""
    return markout_outcomes(*args, **kwargs)  # type: ignore[arg-type]


def evaluate_two_sided_quotes(
    market: MarketIdentity,
    entry_timestamps: Iterable[int] | np.ndarray,
    markout_timestamps: Iterable[int] | np.ndarray,
    entry_mid_prices: Iterable[float] | np.ndarray,
    markout_mid_prices: Iterable[float] | np.ndarray,
    bid_order_sizes: Iterable[float] | np.ndarray,
    ask_order_sizes: Iterable[float] | np.ndarray,
    *,
    bid_depth_sizes: Iterable[float] | np.ndarray | None = None,
    ask_depth_sizes: Iterable[float] | np.ndarray | None = None,
    model: ExecutionCostModel = ExecutionCostModel(),
) -> TwoSidedQuoteOutcomes:
    """Evaluate bid (buy) and ask (sell) fills under the same cost model.

    Bid and ask sizes are non-negative magnitudes.  The aggregate return for a
    row is weighted by actual filled size, never by an invented equal liquidity
    assumption.
    """
    market = _require_market(market)
    entry_time_array = _as_timestamps(entry_timestamps, "entry_timestamps")
    markout_time_array = _as_timestamps(markout_timestamps, "markout_timestamps")
    entry_array = _as_float_vector(entry_mid_prices, "entry_mid_prices", positive=True)
    markout_array = _as_float_vector(markout_mid_prices, "markout_mid_prices", positive=True)
    bid_size_array = _as_float_vector(bid_order_sizes, "bid_order_sizes")
    ask_size_array = _as_float_vector(ask_order_sizes, "ask_order_sizes")
    if np.any(bid_size_array < 0.0) or np.any(ask_size_array < 0.0):
        raise ValueError("bid_order_sizes and ask_order_sizes must be non-negative magnitudes")
    if np.any(markout_time_array <= entry_time_array):
        raise ValueError("markout_timestamps must be strictly later than entry_timestamps")
    bid_depth_array = _as_depth_vector(bid_depth_sizes) if bid_depth_sizes is not None else None
    ask_depth_array = _as_depth_vector(ask_depth_sizes) if ask_depth_sizes is not None else None
    _same_length(
        "two-sided quote inputs",
        entry_time_array,
        markout_time_array,
        entry_array,
        markout_array,
        bid_size_array,
        ask_size_array,
    )
    if bid_depth_array is not None:
        _same_length("bid_depth_sizes and bid_order_sizes", bid_depth_array, bid_size_array)
    if ask_depth_array is not None:
        _same_length("ask_depth_sizes and ask_order_sizes", ask_depth_array, ask_size_array)
    bid = markout_outcomes(
        market, entry_time_array, markout_time_array, entry_array, markout_array, bid_size_array,
        depth_sizes=bid_depth_array, model=model,
    )
    ask = markout_outcomes(
        market, entry_time_array, markout_time_array, entry_array, markout_array, -ask_size_array,
        depth_sizes=ask_depth_array, model=model,
    )
    total_size = bid_size_array + ask_size_array
    available = bid.available & ask.available
    gross = np.zeros(total_size.size, dtype=np.float64)
    cost_bps = np.zeros(total_size.size, dtype=np.float64)
    net = np.zeros(total_size.size, dtype=np.float64)
    nonzero = total_size > 0.0
    gross[nonzero] = (
        bid_size_array[nonzero] * bid.gross_return[nonzero] + ask_size_array[nonzero] * ask.gross_return[nonzero]
    ) / total_size[nonzero]
    cost_bps[nonzero] = (
        bid_size_array[nonzero] * bid.cost_bps[nonzero] + ask_size_array[nonzero] * ask.cost_bps[nonzero]
    ) / total_size[nonzero]
    net[nonzero] = gross[nonzero] - cost_bps[nonzero] / _BPS_PER_RETURN
    gross[~available] = np.nan
    cost_bps[~available] = np.nan
    net[~available] = np.nan
    return TwoSidedQuoteOutcomes(
        market=bid.market,
        bid=bid,
        ask=ask,
        gross_return=_freeze(gross),
        cost_bps=_freeze(cost_bps),
        net_return=_freeze(net),
        available=_freeze(available),
    )


def inventory_skew_orders(
    inventory_sizes: Iterable[float] | np.ndarray,
    candidate_signed_order_sizes: Iterable[float] | np.ndarray,
) -> np.ndarray:
    """Return the naive order that reduces inventory using candidate fill magnitude."""
    inventory = _as_float_vector(inventory_sizes, "inventory_sizes")
    candidate = _as_float_vector(candidate_signed_order_sizes, "candidate_signed_order_sizes")
    _same_length("inventory_sizes and candidate_signed_order_sizes", inventory, candidate)
    return _freeze(-np.sign(inventory) * np.abs(candidate))


def compare_inventory_baseline(
    market: MarketIdentity,
    entry_timestamps: Iterable[int] | np.ndarray,
    markout_timestamps: Iterable[int] | np.ndarray,
    entry_mid_prices: Iterable[float] | np.ndarray,
    markout_mid_prices: Iterable[float] | np.ndarray,
    candidate_signed_order_sizes: Iterable[float] | np.ndarray,
    inventory_sizes: Iterable[float] | np.ndarray,
    *,
    depth_sizes: Iterable[float] | np.ndarray | None = None,
    model: ExecutionCostModel = ExecutionCostModel(),
) -> InventoryBaselineComparison:
    """Compare candidate fills with a same-size inventory-reducing baseline.

    Both legs use precisely the supplied model and depth.  Consequently,
    ``excess_net_return`` isolates signal value instead of fee, spread, or
    impact differences.
    """
    market = _require_market(market)
    entry_time_array = _as_timestamps(entry_timestamps, "entry_timestamps")
    markout_time_array = _as_timestamps(markout_timestamps, "markout_timestamps")
    entry_array = _as_float_vector(entry_mid_prices, "entry_mid_prices", positive=True)
    markout_array = _as_float_vector(markout_mid_prices, "markout_mid_prices", positive=True)
    candidate_size_array = _as_float_vector(candidate_signed_order_sizes, "candidate_signed_order_sizes")
    inventory_array = _as_float_vector(inventory_sizes, "inventory_sizes")
    depth_array = _as_depth_vector(depth_sizes) if depth_sizes is not None else None
    _same_length(
        "baseline comparison inputs",
        entry_time_array,
        markout_time_array,
        entry_array,
        markout_array,
        candidate_size_array,
        inventory_array,
    )
    if np.any(markout_time_array <= entry_time_array):
        raise ValueError("markout_timestamps must be strictly later than entry_timestamps")
    if depth_array is not None:
        _same_length("depth_sizes and candidate_signed_order_sizes", depth_array, candidate_size_array)
    baseline_sizes = inventory_skew_orders(inventory_array, candidate_size_array)
    candidate = markout_outcomes(
        market,
        entry_time_array,
        markout_time_array,
        entry_array,
        markout_array,
        candidate_size_array,
        depth_sizes=depth_array,
        model=model,
    )
    baseline = markout_outcomes(
        market,
        entry_time_array,
        markout_time_array,
        entry_array,
        markout_array,
        baseline_sizes,
        depth_sizes=depth_array,
        model=model,
    )
    excess = candidate.net_return - baseline.net_return
    return InventoryBaselineComparison(
        market=candidate.market,
        candidate=candidate,
        baseline=baseline,
        baseline_signed_order_sizes=baseline_sizes,
        excess_net_return=_freeze(excess),
        beats_baseline=_freeze((candidate.available & baseline.available) & (excess > 0.0)),
    )
