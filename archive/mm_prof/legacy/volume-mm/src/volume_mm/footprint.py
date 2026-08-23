"""Footprint-bar construction from normalized trades.

A time bar represents its inclusive scheduled interval; activity bars represent the
inclusive timestamps of their first and last included trades.  Activity thresholds
never split a trade: the trade that reaches a threshold remains in that bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Iterable

import numpy as np
from numba import njit

from .constants import MarketType
from .models import FootprintBar, FootprintCell, Trade


class FootprintBarKind(StrEnum):
    """Supported footprint bar clocks."""

    TIME = "time"
    TICK_COUNT = "tick_count"
    VOLUME = "volume"
    DOLLAR_VALUE = "dollar_value"


_KIND_ALIASES = {
    "tick": FootprintBarKind.TICK_COUNT,
    "ticks": FootprintBarKind.TICK_COUNT,
    "dollar": FootprintBarKind.DOLLAR_VALUE,
    "dollars": FootprintBarKind.DOLLAR_VALUE,
    "value": FootprintBarKind.DOLLAR_VALUE,
}


@dataclass(frozen=True, slots=True)
class FootprintBarDefinition:
    """The clock and price grid used to build footprint bars.

    ``size`` is milliseconds for time bars, number of trades for tick-count bars,
    native volume (base for UM, contracts for CM) for volume bars, and quote
    currency value for dollar-value bars.  Both activity thresholds include the
    trade that crosses the threshold.
    """

    kind: FootprintBarKind | str
    size: float
    tick_size: float

    def __post_init__(self) -> None:
        kind = _coerce_kind(self.kind)
        if isinstance(self.size, bool) or not isinstance(self.size, (int, float)) or not isfinite(self.size) or self.size <= 0:
            raise ValueError("size must be a finite number greater than zero")
        if isinstance(self.tick_size, bool) or not isinstance(self.tick_size, (int, float)) or not isfinite(self.tick_size) or self.tick_size <= 0:
            raise ValueError("tick_size must be a finite number greater than zero")
        if kind in (FootprintBarKind.TIME, FootprintBarKind.TICK_COUNT) and int(self.size) != self.size:
            unit = "milliseconds" if kind is FootprintBarKind.TIME else "trades"
            raise ValueError(f"{kind.value} bar size must be a whole number of {unit}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "size", float(self.size))
        object.__setattr__(self, "tick_size", float(self.tick_size))


def _coerce_kind(value: FootprintBarKind | str) -> FootprintBarKind:
    if isinstance(value, FootprintBarKind):
        return value
    if not isinstance(value, str):
        raise ValueError("kind must be a FootprintBarKind or string")
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    normalized = _KIND_ALIASES.get(normalized, normalized)
    try:
        return FootprintBarKind(normalized)
    except ValueError as exc:
        choices = ", ".join(kind.value for kind in FootprintBarKind)
        raise ValueError(f"kind must be one of: {choices}") from exc


@njit
def _bar_slices(
    event_times: np.ndarray,
    measure: np.ndarray,
    kind_code: int,
    size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open input slices.  This is deliberately stateful and ordered."""
    count = event_times.size
    starts = np.empty(count, dtype=np.int64)
    stops = np.empty(count, dtype=np.int64)
    bar_count = 0
    start = 0

    if kind_code == 0:  # Time.
        interval = int(size)
        previous_bucket = event_times[0] // interval
        for index in range(1, count):
            bucket = event_times[index] // interval
            if bucket != previous_bucket:
                starts[bar_count] = start
                stops[bar_count] = index
                bar_count += 1
                start = index
                previous_bucket = bucket
    elif kind_code == 1:  # Tick count.
        tick_count = int(size)
        for index in range(count):
            if index + 1 - start == tick_count:
                starts[bar_count] = start
                stops[bar_count] = index + 1
                bar_count += 1
                start = index + 1
    else:  # Volume or dollar value.
        accumulated = 0.0
        for index in range(count):
            accumulated += measure[index]
            if accumulated >= size:
                starts[bar_count] = start
                stops[bar_count] = index + 1
                bar_count += 1
                start = index + 1
                accumulated = 0.0

    if start < count:
        starts[bar_count] = start
        stops[bar_count] = count
        bar_count += 1
    return starts[:bar_count], stops[:bar_count]


@njit
def _aggregate_cells(
    ticks: np.ndarray,
    buy_aggressor: np.ndarray,
    contracts: np.ndarray,
    base: np.ndarray,
    quote: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate each price tick using sorted NumPy arrays rather than Python maps."""
    order = np.argsort(ticks)
    count = ticks.size
    unique_ticks = np.empty(count, dtype=np.int64)
    buy_contracts = np.zeros(count, dtype=np.float64)
    sell_contracts = np.zeros(count, dtype=np.float64)
    buy_base = np.zeros(count, dtype=np.float64)
    sell_base = np.zeros(count, dtype=np.float64)
    buy_quote = np.zeros(count, dtype=np.float64)
    sell_quote = np.zeros(count, dtype=np.float64)

    cell_count = 0
    current_tick = ticks[order[0]]
    unique_ticks[0] = current_tick
    for order_index in range(count):
        index = order[order_index]
        tick = ticks[index]
        if tick != current_tick:
            cell_count += 1
            current_tick = tick
            unique_ticks[cell_count] = tick
        if buy_aggressor[index]:
            buy_contracts[cell_count] += contracts[index]
            buy_base[cell_count] += base[index]
            buy_quote[cell_count] += quote[index]
        else:
            sell_contracts[cell_count] += contracts[index]
            sell_base[cell_count] += base[index]
            sell_quote[cell_count] += quote[index]

    cell_count += 1
    return (
        unique_ticks[:cell_count],
        buy_contracts[:cell_count],
        sell_contracts[:cell_count],
        buy_base[:cell_count],
        sell_base[:cell_count],
        buy_quote[:cell_count],
        sell_quote[:cell_count],
    )


def _records_from(trades: Iterable[Trade] | np.ndarray) -> tuple[Trade, ...]:
    if isinstance(trades, np.ndarray):
        if trades.ndim != 1:
            raise ValueError("trades NumPy array must be one-dimensional")
        records = tuple(trades.tolist())
    else:
        try:
            records = tuple(trades)
        except TypeError as exc:
            raise ValueError("trades must be an iterable of Trade records") from exc
    for trade in records:
        if not isinstance(trade, Trade):
            raise ValueError("trades must contain only Trade records")
    return records


def _validate_lineage(records: tuple[Trade, ...]) -> None:
    first = records[0]
    identity = (
        first.venue,
        first.market_type,
        first.symbol,
        first.source_file,
        first.source_sha256,
        first.ingest_version,
    )
    for trade in records[1:]:
        if (
            trade.venue,
            trade.market_type,
            trade.symbol,
            trade.source_file,
            trade.source_sha256,
            trade.ingest_version,
        ) != identity:
            raise ValueError("trades must share one venue, market, symbol, and source lineage")
    previous_time = first.event_time_ms
    for trade in records[1:]:
        if trade.event_time_ms < previous_time:
            raise ValueError("trades must be sorted by nondecreasing event_time_ms")
        previous_time = trade.event_time_ms


def _definition_from(
    definition: FootprintBarDefinition | FootprintBarKind | str | None,
    *,
    bar_kind: FootprintBarKind | str | None,
    bar_size: float | None,
    tick_size: float | None,
) -> FootprintBarDefinition:
    if isinstance(definition, FootprintBarDefinition):
        if bar_kind is not None or bar_size is not None or tick_size is not None:
            raise ValueError("provide either definition or bar_kind, bar_size, and tick_size")
        return definition
    if definition is not None:
        if bar_kind is not None:
            raise ValueError("provide the bar kind once")
        bar_kind = definition
    if bar_kind is None or bar_size is None or tick_size is None:
        raise ValueError("bar_kind, bar_size, and tick_size are required without a definition")
    return FootprintBarDefinition(bar_kind, bar_size, tick_size)


def _tick_indices(prices: np.ndarray, tick_size: float) -> np.ndarray:
    raw_ticks = np.rint(prices / tick_size)
    if not np.all(np.isfinite(raw_ticks)) or np.any(np.abs(raw_ticks) > np.iinfo(np.int64).max):
        raise ValueError("prices cannot be represented on the requested tick grid")
    reconstructed = raw_ticks * tick_size
    tolerance = max(abs(tick_size) * 1e-10, 1e-12)
    if not np.all(np.isclose(prices, reconstructed, rtol=1e-10, atol=tolerance)):
        raise ValueError("every trade price must be aligned to tick_size")
    return raw_ticks.astype(np.int64)


def build_footprint_bars(
    trades: Iterable[Trade] | np.ndarray,
    definition: FootprintBarDefinition | FootprintBarKind | str | None = None,
    *,
    bar_kind: FootprintBarKind | str | None = None,
    bar_size: float | None = None,
    tick_size: float | None = None,
) -> tuple[FootprintBar, ...]:
    """Build immutable footprint bars from one ordered source lineage.

    Empty input produces ``()``.  Inputs must be ordered by event time and must
    not mix UM and CM (or any other source identity).  The returned cells are in
    strictly ascending price order and split volume by aggressor: buyer-maker
    input is sell-aggressor volume.
    """
    bar_definition = _definition_from(
        definition, bar_kind=bar_kind, bar_size=bar_size, tick_size=tick_size
    )
    records = _records_from(trades)
    if not records:
        return ()
    _validate_lineage(records)

    first = records[0]
    event_times = np.asarray([trade.event_time_ms for trade in records], dtype=np.int64)
    prices = np.asarray([trade.price for trade in records], dtype=np.float64)
    ticks = _tick_indices(prices, bar_definition.tick_size)
    buy_aggressor = np.asarray([not trade.is_buyer_maker for trade in records], dtype=np.bool_)

    contracts_present = all(trade.contracts_qty is not None for trade in records)
    base_present = all(trade.base_qty is not None for trade in records)
    quote_present = all(trade.quote_qty is not None for trade in records)
    contracts = np.asarray([trade.contracts_qty or 0.0 for trade in records], dtype=np.float64)
    base = np.asarray([trade.base_qty or 0.0 for trade in records], dtype=np.float64)
    quote = np.asarray([trade.quote_qty or 0.0 for trade in records], dtype=np.float64)

    kind_codes = {
        FootprintBarKind.TIME: 0,
        FootprintBarKind.TICK_COUNT: 1,
        FootprintBarKind.VOLUME: 2,
        FootprintBarKind.DOLLAR_VALUE: 3,
    }
    if bar_definition.kind is FootprintBarKind.VOLUME:
        measure = base if first.market_type is MarketType.UM else contracts
    elif bar_definition.kind is FootprintBarKind.DOLLAR_VALUE:
        dollar_values = quote.copy()
        missing_quote = np.asarray([trade.quote_qty is None for trade in records], dtype=np.bool_)
        if np.any(missing_quote):
            if not base_present:
                raise ValueError("dollar-value bars require quote_qty or base_qty for every trade")
            dollar_values[missing_quote] = prices[missing_quote] * base[missing_quote]
        measure = dollar_values
    else:
        measure = np.zeros(len(records), dtype=np.float64)

    starts, stops = _bar_slices(
        event_times, measure, kind_codes[bar_definition.kind], bar_definition.size
    )
    bars: list[FootprintBar] = []
    for start, stop in zip(starts, stops, strict=True):
        start_index = int(start)
        stop_index = int(stop)
        if bar_definition.kind is FootprintBarKind.TIME:
            bar_start = (records[start_index].event_time_ms // int(bar_definition.size)) * int(bar_definition.size)
            bar_end = bar_start + int(bar_definition.size) - 1
            if bar_start <= 0:
                raise ValueError("time bar boundary must be a positive UTC epoch millisecond")
        else:
            bar_start = records[start_index].event_time_ms
            bar_end = records[stop_index - 1].event_time_ms
        (
            cell_ticks,
            buy_contracts,
            sell_contracts,
            buy_base,
            sell_base,
            buy_quote,
            sell_quote,
        ) = _aggregate_cells(
            ticks[start_index:stop_index],
            buy_aggressor[start_index:stop_index],
            contracts[start_index:stop_index],
            base[start_index:stop_index],
            quote[start_index:stop_index],
        )
        cells = tuple(
            FootprintCell(
                venue=first.venue,
                market_type=first.market_type,
                symbol=first.symbol,
                event_time_ms=bar_end,
                source_file=first.source_file,
                source_sha256=first.source_sha256,
                ingest_version=first.ingest_version,
                bar_start_time_ms=bar_start,
                bar_end_time_ms=bar_end,
                price=float(cell_ticks[index] * bar_definition.tick_size),
                buy_contracts_qty=float(buy_contracts[index]) if contracts_present else None,
                sell_contracts_qty=float(sell_contracts[index]) if contracts_present else None,
                buy_base_qty=float(buy_base[index]) if base_present else None,
                sell_base_qty=float(sell_base[index]) if base_present else None,
                buy_quote_qty=float(buy_quote[index]) if quote_present else None,
                sell_quote_qty=float(sell_quote[index]) if quote_present else None,
            )
            for index in range(cell_ticks.size)
        )
        bars.append(
            FootprintBar(
                venue=first.venue,
                market_type=first.market_type,
                symbol=first.symbol,
                event_time_ms=bar_end,
                source_file=first.source_file,
                source_sha256=first.source_sha256,
                ingest_version=first.ingest_version,
                bar_start_time_ms=bar_start,
                bar_end_time_ms=bar_end,
                bar_kind=bar_definition.kind.value,
                bar_size=bar_definition.size,
                open_price=records[start_index].price,
                high_price=float(np.max(prices[start_index:stop_index])),
                low_price=float(np.min(prices[start_index:stop_index])),
                close_price=records[stop_index - 1].price,
                buy_contracts_qty=float(np.sum(buy_contracts)) if contracts_present else None,
                sell_contracts_qty=float(np.sum(sell_contracts)) if contracts_present else None,
                buy_base_qty=float(np.sum(buy_base)) if base_present else None,
                sell_base_qty=float(np.sum(sell_base)) if base_present else None,
                buy_quote_qty=float(np.sum(buy_quote)) if quote_present else None,
                sell_quote_qty=float(np.sum(sell_quote)) if quote_present else None,
                cells=cells,
            )
        )
    return tuple(bars)


__all__ = ["FootprintBarDefinition", "FootprintBarKind", "build_footprint_bars"]
