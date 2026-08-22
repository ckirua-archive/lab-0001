"""Volume profiles and volume-weighted price statistics.

The functions in this module deliberately consume only observations already present in
the requested window.  In particular, rolling results are emitted at each observation
and never include a later trade or footprint cell.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

import numpy as np
from numba import njit

from .models import FootprintCell, Profile, Trade, VwapBands


FlowRecord: TypeAlias = Trade | FootprintCell


@dataclass(frozen=True, slots=True)
class ProfileLevels:
    """Immutable NumPy-backed raw price-volume histogram and derived levels.

    ``prices`` and ``volumes`` are sorted ascending by price and marked read-only.
    This is useful when provenance is not available (for example a numeric research
    array); use :func:`profile` when a canonical, lineage-preserving ``Profile`` is
    required.
    """

    prices: np.ndarray
    volumes: np.ndarray
    poc_index: int
    value_area_low_index: int
    value_area_high_index: int

    def __post_init__(self) -> None:
        prices = np.asarray(self.prices, dtype=np.float64)
        volumes = np.asarray(self.volumes, dtype=np.float64)
        if prices.ndim != 1 or volumes.ndim != 1 or prices.size != volumes.size or prices.size == 0:
            raise ValueError("prices and volumes must be non-empty one-dimensional arrays of equal length")
        if not np.all(np.isfinite(prices)) or not np.all(prices > 0):
            raise ValueError("prices must be finite and greater than zero")
        if not np.all(np.isfinite(volumes)) or not np.all(volumes >= 0) or float(volumes.sum()) <= 0:
            raise ValueError("volumes must be finite, non-negative, and have positive total")
        if np.any(prices[1:] <= prices[:-1]):
            raise ValueError("prices must be strictly increasing")
        if not 0 <= self.poc_index < prices.size:
            raise ValueError("poc_index is outside the histogram")
        if not 0 <= self.value_area_low_index <= self.poc_index <= self.value_area_high_index < prices.size:
            raise ValueError("value-area indexes must enclose the POC")
        prices = prices.copy()
        volumes = volumes.copy()
        prices.flags.writeable = False
        volumes.flags.writeable = False
        object.__setattr__(self, "prices", prices)
        object.__setattr__(self, "volumes", volumes)

    @property
    def poc_price(self) -> float:
        return float(self.prices[self.poc_index])

    @property
    def value_area_low_price(self) -> float:
        return float(self.prices[self.value_area_low_index])

    @property
    def value_area_high_price(self) -> float:
        return float(self.prices[self.value_area_high_index])


@njit(cache=True)
def _aggregate_sorted(prices: np.ndarray, volumes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coalesce a price-sorted flow array without Python allocations in the hot loop."""
    count = 1
    for index in range(1, prices.size):
        if prices[index] != prices[index - 1]:
            count += 1
    unique_prices = np.empty(count, dtype=np.float64)
    unique_volumes = np.empty(count, dtype=np.float64)
    output = 0
    unique_prices[0] = prices[0]
    unique_volumes[0] = volumes[0]
    for index in range(1, prices.size):
        if prices[index] == unique_prices[output]:
            unique_volumes[output] += volumes[index]
        else:
            output += 1
            unique_prices[output] = prices[index]
            unique_volumes[output] = volumes[index]
    return unique_prices, unique_volumes


@njit(cache=True)
def _poc_and_value_area(volumes: np.ndarray, value_area_fraction: float) -> tuple[int, int, int]:
    """Return POC and contiguous value-area indices from ascending prices.

    Equal-volume POC and expansion candidates choose the lower price (the lower
    index), making output reproducible independently of input order.
    """
    poc = 0
    for index in range(1, volumes.size):
        if volumes[index] > volumes[poc]:
            poc = index
    total = 0.0
    for volume in volumes:
        total += volume
    target = total * value_area_fraction
    low = poc
    high = poc
    included = volumes[poc]
    while included < target and (low > 0 or high + 1 < volumes.size):
        left_volume = -1.0
        right_volume = -1.0
        if low > 0:
            left_volume = volumes[low - 1]
        if high + 1 < volumes.size:
            right_volume = volumes[high + 1]
        if left_volume >= right_volume:
            low -= 1
            included += left_volume
        else:
            high += 1
            included += right_volume
    return poc, low, high


@njit(cache=True)
def _weighted_moments(prices: np.ndarray, volumes: np.ndarray) -> tuple[float, float]:
    total = 0.0
    weighted_sum = 0.0
    for index in range(prices.size):
        total += volumes[index]
        weighted_sum += prices[index] * volumes[index]
    mean = weighted_sum / total
    variance_sum = 0.0
    for index in range(prices.size):
        difference = prices[index] - mean
        variance_sum += volumes[index] * difference * difference
    return mean, variance_sum / total


def _as_float_vector(values: Iterable[float] | np.ndarray, name: str, *, positive: bool) -> np.ndarray:
    try:
        array = np.asarray(values if isinstance(values, np.ndarray) else tuple(values), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a one-dimensional numeric iterable") from error
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional numeric iterable")
    if not np.all(np.isfinite(array)) or not np.all(array > 0 if positive else array >= 0):
        requirement = "greater than zero" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {requirement}")
    return np.ascontiguousarray(array)


def raw_profile(
    prices: Iterable[float] | np.ndarray,
    volumes: Iterable[float] | np.ndarray,
    *,
    value_area_fraction: float = 0.70,
) -> ProfileLevels:
    """Build a NumPy-backed price histogram from numeric price and volume arrays."""
    fraction = _validate_fraction(value_area_fraction)
    price_array = _as_float_vector(prices, "prices", positive=True)
    volume_array = _as_float_vector(volumes, "volumes", positive=False)
    if price_array.size != volume_array.size:
        raise ValueError("prices and volumes must have the same length")
    if float(volume_array.sum()) <= 0:
        raise ValueError("total volume must be greater than zero")
    order = np.argsort(price_array, kind="stable")
    histogram_prices, histogram_volumes = _aggregate_sorted(price_array[order], volume_array[order])
    poc, low, high = _poc_and_value_area(histogram_volumes, fraction)
    return ProfileLevels(histogram_prices, histogram_volumes, poc, low, high)


def _validate_fraction(value_area_fraction: float) -> float:
    if isinstance(value_area_fraction, bool) or not isinstance(value_area_fraction, (int, float)):
        raise ValueError("value_area_fraction must be a finite number in (0, 1]")
    fraction = float(value_area_fraction)
    if not isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("value_area_fraction must be a finite number in (0, 1]")
    return fraction


def _records(records: Iterable[FlowRecord] | np.ndarray) -> tuple[FlowRecord, ...]:
    result = tuple(records)
    if not result:
        raise ValueError("at least one trade or footprint cell is required")
    if not all(isinstance(record, (Trade, FootprintCell)) for record in result):
        raise TypeError("records must contain only Trade or FootprintCell instances")
    exemplar = result[0]
    lineage = (
        exemplar.venue,
        exemplar.market_type,
        exemplar.symbol,
        exemplar.source_file,
        exemplar.source_sha256,
        exemplar.ingest_version,
    )
    for record in result[1:]:
        if (
            record.venue,
            record.market_type,
            record.symbol,
            record.source_file,
            record.source_sha256,
            record.ingest_version,
        ) != lineage:
            raise ValueError("records must share venue, market, symbol, and source lineage")
    return result


def _flow_arrays(records: tuple[FlowRecord, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    prices = np.empty(len(records), dtype=np.float64)
    volumes = np.empty(len(records), dtype=np.float64)
    times = np.empty(len(records), dtype=np.int64)
    quote_values = np.empty(len(records), dtype=np.float64)
    all_have_quote = True
    is_um = records[0].market_type.value == "um"
    for index, record in enumerate(records):
        prices[index] = record.price
        times[index] = record.event_time_ms
        if isinstance(record, Trade):
            volume = record.base_qty if is_um else record.contracts_qty
            quote = record.quote_qty
        else:
            volume = (
                record.buy_base_qty + record.sell_base_qty
                if is_um
                else record.buy_contracts_qty + record.sell_contracts_qty
            )
            quote = (
                record.buy_quote_qty + record.sell_quote_qty
                if record.buy_quote_qty is not None and record.sell_quote_qty is not None
                else None
            )
        # Canonical models guarantee the applicable native quantity is present.
        volumes[index] = float(volume)  # type: ignore[arg-type]
        if quote is None:
            all_have_quote = False
        else:
            quote_values[index] = float(quote)
    return prices, volumes, times, quote_values if all_have_quote else None


def _window_records(records: tuple[FlowRecord, ...], start_time_ms: int, end_time_ms: int) -> tuple[FlowRecord, ...]:
    if isinstance(start_time_ms, bool) or not isinstance(start_time_ms, int) or start_time_ms <= 0:
        raise ValueError("start_time_ms must be a positive UTC epoch-millisecond integer")
    if isinstance(end_time_ms, bool) or not isinstance(end_time_ms, int) or end_time_ms < start_time_ms:
        raise ValueError("end_time_ms must be a UTC epoch-millisecond integer not before start_time_ms")
    selected = tuple(record for record in records if start_time_ms <= record.event_time_ms <= end_time_ms)
    if not selected:
        raise ValueError("the requested window contains no flow records")
    return selected


def _histogram_pairs(levels: ProfileLevels) -> tuple[tuple[float, float], ...]:
    return tuple((float(price), float(volume)) for price, volume in zip(levels.prices, levels.volumes, strict=True))


def profile(
    records: Iterable[FlowRecord] | np.ndarray,
    profile_id: str,
    *,
    window_start_time_ms: int | None = None,
    window_end_time_ms: int | None = None,
    value_area_fraction: float = 0.70,
) -> Profile:
    """Compute a canonical profile from a single-source trade or footprint flow."""
    flow = _records(records)
    start = min(record.event_time_ms for record in flow) if window_start_time_ms is None else window_start_time_ms
    end = max(record.event_time_ms for record in flow) if window_end_time_ms is None else window_end_time_ms
    flow = _window_records(flow, start, end)
    fraction = _validate_fraction(value_area_fraction)
    prices, volumes, _times, quotes = _flow_arrays(flow)
    levels = raw_profile(prices, volumes, value_area_fraction=fraction)
    histogram = _histogram_pairs(levels)
    total_volume = sum(volume for _, volume in histogram)
    exemplar = flow[0]
    is_um = exemplar.market_type.value == "um"
    quote_histogram: tuple[tuple[float, float], ...] = ()
    total_quote: float | None = None
    if quotes is not None:
        quote_order = np.argsort(prices, kind="stable")
        quote_prices, quote_volumes = _aggregate_sorted(prices[quote_order], quotes[quote_order])
        quote_histogram = tuple(
            (float(price), float(volume)) for price, volume in zip(quote_prices, quote_volumes, strict=True)
        )
        total_quote = sum(volume for _, volume in quote_histogram)
    kwargs = {
        "venue": exemplar.venue,
        "market_type": exemplar.market_type,
        "symbol": exemplar.symbol,
        "event_time_ms": end,
        "source_file": exemplar.source_file,
        "source_sha256": exemplar.source_sha256,
        "ingest_version": exemplar.ingest_version,
        "profile_id": profile_id,
        "window_start_time_ms": start,
        "window_end_time_ms": end,
        "poc_price": levels.poc_price,
        "value_area_low_price": levels.value_area_low_price,
        "value_area_high_price": levels.value_area_high_price,
        "price_quote_qty": quote_histogram,
        "total_quote_qty": total_quote,
        "value_area_fraction": fraction,
    }
    if is_um:
        return Profile(
            **kwargs,
            total_base_qty=total_volume,
            price_base_qty=histogram,
        )
    return Profile(
        **kwargs,
        total_contracts_qty=total_volume,
        price_contracts_qty=histogram,
    )


def session_profile(
    records: Iterable[FlowRecord] | np.ndarray,
    session_id: str,
    session_start_time_ms: int,
    session_end_time_ms: int,
    *,
    value_area_fraction: float = 0.70,
) -> Profile:
    """Compute one explicitly bounded session profile."""
    flow = _records(records)
    return profile(
        _window_records(flow, session_start_time_ms, session_end_time_ms),
        session_id,
        window_start_time_ms=session_start_time_ms,
        window_end_time_ms=session_end_time_ms,
        value_area_fraction=value_area_fraction,
    )


def composite_profile(
    records: Iterable[FlowRecord] | np.ndarray,
    composite_id: str,
    *,
    value_area_fraction: float = 0.70,
) -> Profile:
    """Compute a profile over every supplied, same-lineage observation."""
    return profile(records, composite_id, value_area_fraction=value_area_fraction)


def _validate_window_ms(window_ms: int) -> None:
    if isinstance(window_ms, bool) or not isinstance(window_ms, int) or window_ms <= 0:
        raise ValueError("window_ms must be a positive integer")


def rolling_profiles(
    records: Iterable[FlowRecord] | np.ndarray,
    window_ms: int,
    profile_id_prefix: str,
    *,
    value_area_fraction: float = 0.70,
) -> tuple[Profile, ...]:
    """Emit one trailing profile per observation, using only observations at or before it."""
    _validate_window_ms(window_ms)
    flow = _records(records)
    ordered = tuple(sorted(flow, key=lambda record: record.event_time_ms))
    result: list[Profile] = []
    for end_record in ordered:
        end = end_record.event_time_ms
        start = max(1, end - window_ms + 1)
        result.append(
            profile(
                _window_records(ordered, start, end),
                f"{profile_id_prefix}:{end}",
                window_start_time_ms=start,
                window_end_time_ms=end,
                value_area_fraction=value_area_fraction,
            )
        )
    return tuple(result)


def _multipliers(values: Iterable[float]) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if any(not isfinite(value) or value <= 0 for value in result):
        raise ValueError("band_stddev_multipliers must contain finite positive values")
    return result


def vwap(
    records: Iterable[FlowRecord] | np.ndarray,
    anchor_id: str,
    *,
    window_start_time_ms: int | None = None,
    window_end_time_ms: int | None = None,
    band_stddev_multipliers: Iterable[float] = (1.0, 2.0),
) -> VwapBands:
    """Compute canonical VWAP, population weighted standard deviation, and bands."""
    flow = _records(records)
    start = min(record.event_time_ms for record in flow) if window_start_time_ms is None else window_start_time_ms
    end = max(record.event_time_ms for record in flow) if window_end_time_ms is None else window_end_time_ms
    flow = _window_records(flow, start, end)
    prices, volumes, _times, quotes = _flow_arrays(flow)
    total = float(volumes.sum())
    if total <= 0:
        raise ValueError("total volume must be greater than zero")
    mean, variance = _weighted_moments(prices, volumes)
    stddev = float(np.sqrt(max(variance, 0.0)))
    multipliers = _multipliers(band_stddev_multipliers)
    lower = tuple(mean - multiplier * stddev for multiplier in multipliers)
    upper = tuple(mean + multiplier * stddev for multiplier in multipliers)
    if any(price <= 0 for price in lower):
        raise ValueError("VWAP bands must remain greater than zero")
    exemplar = flow[0]
    kwargs = {
        "venue": exemplar.venue,
        "market_type": exemplar.market_type,
        "symbol": exemplar.symbol,
        "event_time_ms": end,
        "source_file": exemplar.source_file,
        "source_sha256": exemplar.source_sha256,
        "ingest_version": exemplar.ingest_version,
        "anchor_id": anchor_id,
        "window_start_time_ms": start,
        "window_end_time_ms": end,
        "vwap_price": mean,
        "weighted_price_stddev": stddev,
        "quote_qty": float(quotes.sum()) if quotes is not None else None,
        "band_stddev_multipliers": multipliers,
        "lower_band_prices": lower,
        "upper_band_prices": upper,
    }
    if exemplar.market_type.value == "um":
        return VwapBands(**kwargs, base_qty=total)
    return VwapBands(**kwargs, contracts_qty=total)


def session_vwap(
    records: Iterable[FlowRecord] | np.ndarray,
    session_id: str,
    session_start_time_ms: int,
    session_end_time_ms: int,
    *,
    band_stddev_multipliers: Iterable[float] = (1.0, 2.0),
) -> VwapBands:
    """Compute VWAP anchored to an explicit session interval."""
    flow = _records(records)
    return vwap(
        _window_records(flow, session_start_time_ms, session_end_time_ms),
        session_id,
        window_start_time_ms=session_start_time_ms,
        window_end_time_ms=session_end_time_ms,
        band_stddev_multipliers=band_stddev_multipliers,
    )


def rolling_vwap(
    records: Iterable[FlowRecord] | np.ndarray,
    window_ms: int,
    anchor_id_prefix: str,
    *,
    band_stddev_multipliers: Iterable[float] = (1.0, 2.0),
) -> tuple[VwapBands, ...]:
    """Emit one trailing VWAP per observation without looking ahead."""
    _validate_window_ms(window_ms)
    flow = _records(records)
    ordered = tuple(sorted(flow, key=lambda record: record.event_time_ms))
    result: list[VwapBands] = []
    for end_record in ordered:
        end = end_record.event_time_ms
        start = max(1, end - window_ms + 1)
        result.append(
            vwap(
                _window_records(ordered, start, end),
                f"{anchor_id_prefix}:{end}",
                window_start_time_ms=start,
                window_end_time_ms=end,
                band_stddev_multipliers=band_stddev_multipliers,
            )
        )
    return tuple(result)


__all__ = [
    "FlowRecord",
    "ProfileLevels",
    "composite_profile",
    "profile",
    "raw_profile",
    "rolling_profiles",
    "rolling_vwap",
    "session_profile",
    "session_vwap",
    "vwap",
]
