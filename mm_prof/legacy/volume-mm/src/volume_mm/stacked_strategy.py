"""Causal stacked-imbalance stall/reversal candidates from footprint cells.

A completed bar's cell-volume VWAP is the entry reference.  A buy stack above
that VWAP is a short stall candidate; a sell stack below it is a long candidate.
All signal facts come from the compact footprint cells.  Future cells are read
only when :func:`mark_stacked_imbalance_events` attaches an already formed
candidate's markout.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite
from pathlib import Path
from typing import Callable, Iterable, TypeVar

import duckdb


_SIGNAL_NAME = "stacked-imbalance-stall-reversal"
_T = TypeVar("_T")


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _finite_ratio(value: object, name: str) -> float:
    value = _finite_non_negative(value, name)
    if value < 1.0:
        raise ValueError(f"{name} must be at least one")
    return value


def _choices(values: Iterable[object], name: str, validator: Callable[[object, str], _T]) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be an iterable of choices")
    try:
        normalized = tuple(validator(value, name) for value in values)
    except TypeError as error:
        raise ValueError(f"{name} must be an iterable of choices") from error
    if not normalized:
        raise ValueError(f"{name} must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicate choices")
    return normalized


@dataclass(frozen=True, slots=True)
class StackedStrategyParameters:
    """One fully specified candidate, including a fixed round-trip cost."""

    bar_definition_id: str
    imbalance_ratio: float
    stack_length: int
    vwap_context_bps: float
    holding_horizon_bars: int
    round_trip_cost_bps: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "bar_definition_id", _text(self.bar_definition_id, "bar_definition_id"))
        object.__setattr__(self, "imbalance_ratio", _finite_ratio(self.imbalance_ratio, "imbalance_ratio"))
        object.__setattr__(self, "stack_length", _positive_int(self.stack_length, "stack_length"))
        object.__setattr__(self, "vwap_context_bps", _finite_non_negative(self.vwap_context_bps, "vwap_context_bps"))
        object.__setattr__(self, "holding_horizon_bars", _positive_int(self.holding_horizon_bars, "holding_horizon_bars"))
        object.__setattr__(self, "round_trip_cost_bps", _finite_non_negative(self.round_trip_cost_bps, "round_trip_cost_bps"))

    @property
    def signal_id(self) -> str:
        """Stable identity used to group this predeclared candidate's events."""

        return (
            f"{_SIGNAL_NAME}:bar={self.bar_definition_id}:ratio={self.imbalance_ratio:g}"
            f":stack={self.stack_length}:context-bps={self.vwap_context_bps:g}"
            f":horizon={self.holding_horizon_bars}:cost-bps={self.round_trip_cost_bps:g}"
        )


@dataclass(frozen=True, slots=True)
class StackedStrategyGrid:
    """An immutable Cartesian grid with no data-dependent choices."""

    bar_definition_ids: tuple[str, ...]
    imbalance_ratios: tuple[float, ...]
    stack_lengths: tuple[int, ...]
    vwap_context_bps: tuple[float, ...]
    holding_horizon_bars: tuple[int, ...]
    round_trip_cost_bps: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bar_definition_ids", _choices(self.bar_definition_ids, "bar_definition_ids", _text))
        object.__setattr__(self, "imbalance_ratios", _choices(self.imbalance_ratios, "imbalance_ratios", _finite_ratio))
        object.__setattr__(self, "stack_lengths", _choices(self.stack_lengths, "stack_lengths", _positive_int))
        object.__setattr__(self, "vwap_context_bps", _choices(self.vwap_context_bps, "vwap_context_bps", _finite_non_negative))
        object.__setattr__(self, "holding_horizon_bars", _choices(self.holding_horizon_bars, "holding_horizon_bars", _positive_int))
        object.__setattr__(self, "round_trip_cost_bps", _choices(self.round_trip_cost_bps, "round_trip_cost_bps", _finite_non_negative))

    @property
    def parameter_count(self) -> int:
        return (
            len(self.bar_definition_ids) * len(self.imbalance_ratios) * len(self.stack_lengths)
            * len(self.vwap_context_bps) * len(self.holding_horizon_bars) * len(self.round_trip_cost_bps)
        )

    def parameters(self) -> tuple[StackedStrategyParameters, ...]:
        return tuple(
            StackedStrategyParameters(*values)
            for values in product(
                self.bar_definition_ids, self.imbalance_ratios, self.stack_lengths,
                self.vwap_context_bps, self.holding_horizon_bars, self.round_trip_cost_bps,
            )
        )


@dataclass(frozen=True, slots=True)
class StackedImbalanceEvent:
    """A compact causal fact from one completed footprint bar."""

    source_run_id: str
    source_keys: tuple[int, ...]
    symbol: str
    parameters: StackedStrategyParameters
    bar_sequence: int
    event_time_ms: int
    side: int
    stack_low_price: float
    stack_high_price: float
    stack_length: int
    minimum_imbalance_ratio: float
    entry_vwap: float
    value_context_bps: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_run_id", _text(self.source_run_id, "source_run_id"))
        object.__setattr__(self, "symbol", _text(self.symbol, "symbol"))
        if not isinstance(self.parameters, StackedStrategyParameters):
            raise TypeError("parameters must be a StackedStrategyParameters")
        if isinstance(self.bar_sequence, bool) or not isinstance(self.bar_sequence, int) or self.bar_sequence < 0:
            raise ValueError("bar_sequence must be a non-negative integer")
        _positive_int(self.event_time_ms, "event_time_ms")
        if self.side not in (-1, 1):
            raise ValueError("side must be -1 (short) or 1 (long)")
        if not self.source_keys or any(isinstance(key, bool) or not isinstance(key, int) or key < 0 for key in self.source_keys):
            raise ValueError("source_keys must contain non-negative source identifiers")
        if tuple(sorted(set(self.source_keys))) != self.source_keys:
            raise ValueError("source_keys must be sorted and unique")
        for value, name in ((self.stack_low_price, "stack_low_price"), (self.stack_high_price, "stack_high_price"), (self.entry_vwap, "entry_vwap"), (self.value_context_bps, "value_context_bps")):
            _finite_non_negative(value, name)
        if self.stack_low_price <= 0.0 or self.stack_high_price < self.stack_low_price or self.entry_vwap <= 0.0:
            raise ValueError("stack and entry prices must be positive and ordered")
        if self.stack_length < self.parameters.stack_length:
            raise ValueError("stack_length cannot be below the configured threshold")
        if self.minimum_imbalance_ratio < self.parameters.imbalance_ratio:
            raise ValueError("minimum_imbalance_ratio cannot be below the configured threshold")


@dataclass(frozen=True, slots=True)
class StackedImbalanceMarkout:
    """Later PnL inputs for a causal event; it is not a signal input."""

    event: StackedImbalanceEvent
    exit_time_ms: int
    exit_vwap: float
    gross_return: float
    cost_return: float
    net_return: float

    def __post_init__(self) -> None:
        if not isinstance(self.event, StackedImbalanceEvent):
            raise TypeError("event must be a StackedImbalanceEvent")
        if isinstance(self.exit_time_ms, bool) or not isinstance(self.exit_time_ms, int) or self.exit_time_ms <= self.event.event_time_ms:
            raise ValueError("exit_time_ms must be after event_time_ms")
        for value, name in ((self.exit_vwap, "exit_vwap"), (self.gross_return, "gross_return"), (self.cost_return, "cost_return"), (self.net_return, "net_return")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.exit_vwap <= 0.0 or self.cost_return < 0.0:
            raise ValueError("exit_vwap must be positive and cost_return non-negative")


@dataclass(frozen=True, slots=True)
class _MarkBar:
    sequence: int
    end_time_ms: int
    vwap: float


def _connect(database_path: Path | str) -> duckdb.DuckDBPyConnection:
    path = Path(database_path)
    if not path.is_file():
        raise ValueError(f"database_path does not exist: {path}")
    try:
        return duckdb.connect(str(path), read_only=True)
    except duckdb.Error as error:
        raise ValueError(f"cannot open footprint database: {path}") from error


def _identity(connection: duckdb.DuckDBPyConnection, source_run_id: str, definition: str) -> str:
    row = connection.execute(
        "SELECT symbol FROM footprint_bar_definitions WHERE source_run_id = ? AND bar_definition_id = ?",
        [source_run_id, definition],
    ).fetchone()
    if row is None:
        raise ValueError("source_run_id and bar_definition_id do not identify a stored footprint grid")
    return _text(row[0], "stored symbol")


def _events_for_parameters(
    connection: duckdb.DuckDBPyConnection, source_run_id: str, symbol: str, parameters: StackedStrategyParameters
) -> tuple[StackedImbalanceEvent, ...]:
    """Push stack construction into DuckDB; only compact candidate rows cross Python."""

    rows = connection.execute(
        """WITH cells AS (
               SELECT c.bar_sequence, c.price_tick, c.price,
                      cast(c.buy_base_volume AS DOUBLE) AS buy_volume,
                      cast(c.sell_base_volume AS DOUBLE) AS sell_volume,
                      CASE
                        WHEN c.buy_base_volume > c.sell_base_volume
                         AND (c.sell_base_volume = 0 OR cast(c.buy_base_volume AS DOUBLE) / c.sell_base_volume >= ?)
                        THEN 'buy'
                        WHEN c.sell_base_volume > c.buy_base_volume
                         AND (c.buy_base_volume = 0 OR cast(c.sell_base_volume AS DOUBLE) / c.buy_base_volume >= ?)
                        THEN 'sell'
                      END AS imbalance_side
               FROM footprint_cells AS c
               WHERE c.source_run_id = ? AND c.symbol = ? AND c.bar_definition_id = ?
           ), with_previous AS (
               SELECT *, lag(price_tick) OVER bar_order AS previous_tick,
                      lag(imbalance_side) OVER bar_order AS previous_side
               FROM cells
               WINDOW bar_order AS (PARTITION BY bar_sequence ORDER BY price_tick)
           ), runs AS (
               SELECT *, sum(CASE WHEN imbalance_side IS NULL OR imbalance_side != previous_side
                                      OR price_tick != previous_tick + 1 THEN 1 ELSE 0 END)
                          OVER (PARTITION BY bar_sequence ORDER BY price_tick ROWS UNBOUNDED PRECEDING) AS run_id
               FROM with_previous
           ), stacks AS (
               SELECT bar_sequence, imbalance_side, run_id, min(price) AS stack_low_price,
                      max(price) AS stack_high_price, count(*)::INTEGER AS stack_length,
                      min(CASE WHEN imbalance_side = 'buy' THEN CASE WHEN sell_volume = 0 THEN 1e308 ELSE buy_volume / sell_volume END
                               ELSE CASE WHEN buy_volume = 0 THEN 1e308 ELSE sell_volume / buy_volume END END) AS minimum_imbalance_ratio
               FROM runs
               WHERE imbalance_side IS NOT NULL
               GROUP BY bar_sequence, imbalance_side, run_id
               HAVING count(*) >= ?
           ), bar_value AS (
               SELECT c.bar_sequence, b.bar_end_time_ms,
                      sum(c.price * cast(c.buy_base_volume + c.sell_base_volume AS DOUBLE))
                        / sum(cast(c.buy_base_volume + c.sell_base_volume AS DOUBLE)) AS entry_vwap
               FROM footprint_cells AS c
               JOIN footprint_bars AS b
                 ON b.source_run_id = c.source_run_id AND b.symbol = c.symbol
                AND b.bar_definition_id = c.bar_definition_id AND b.bar_sequence = c.bar_sequence
               WHERE c.source_run_id = ? AND c.symbol = ? AND c.bar_definition_id = ?
               GROUP BY c.bar_sequence, b.bar_end_time_ms
           ), bar_sources AS (
               SELECT bar_sequence, list_sort(list(distinct source_key)) AS source_keys
               FROM footprint_cell_sources
               WHERE source_run_id = ? AND symbol = ? AND bar_definition_id = ?
               GROUP BY bar_sequence
           ), qualifying AS (
               SELECT s.bar_sequence, v.bar_end_time_ms, s.imbalance_side, s.stack_low_price,
                      s.stack_high_price, s.stack_length, s.minimum_imbalance_ratio, v.entry_vwap,
                      CASE WHEN s.imbalance_side = 'buy' THEN (s.stack_low_price / v.entry_vwap - 1.0) * 10000.0
                           ELSE (v.entry_vwap / s.stack_high_price - 1.0) * 10000.0 END AS context_bps,
                      sources.source_keys
               FROM stacks AS s
               JOIN bar_value AS v USING (bar_sequence)
               JOIN bar_sources AS sources USING (bar_sequence)
               WHERE CASE WHEN s.imbalance_side = 'buy' THEN (s.stack_low_price / v.entry_vwap - 1.0) * 10000.0
                          ELSE (v.entry_vwap / s.stack_high_price - 1.0) * 10000.0 END >= ?
           ), ranked AS (
               SELECT *,
                      row_number() OVER (
                          PARTITION BY bar_sequence, imbalance_side
                          ORDER BY stack_length DESC, minimum_imbalance_ratio DESC,
                                   stack_low_price ASC, stack_high_price ASC
                      ) AS decision_rank
               FROM qualifying
           )
           SELECT bar_sequence, bar_end_time_ms, imbalance_side, stack_low_price,
                  stack_high_price, stack_length, minimum_imbalance_ratio, entry_vwap,
                  context_bps, source_keys
           FROM ranked
           WHERE decision_rank = 1
           ORDER BY bar_sequence, imbalance_side""",
        [
            parameters.imbalance_ratio, parameters.imbalance_ratio, source_run_id, symbol, parameters.bar_definition_id,
            parameters.stack_length, source_run_id, symbol, parameters.bar_definition_id,
            source_run_id, symbol, parameters.bar_definition_id, parameters.vwap_context_bps,
        ],
    ).fetchall()
    events: list[StackedImbalanceEvent] = []
    for sequence, event_time, imbalance_side, low, high, length, ratio, entry, context, source_keys in rows:
        events.append(StackedImbalanceEvent(
            source_run_id, tuple(int(key) for key in source_keys), symbol, parameters, int(sequence), int(event_time),
            -1 if imbalance_side == "buy" else 1, float(low), float(high), int(length), float(ratio), float(entry), float(context),
        ))
    return tuple(events)


def generate_stacked_imbalance_events(
    database_path: Path | str, source_run_id: str, grid: StackedStrategyGrid,
) -> tuple[StackedImbalanceEvent, ...]:
    """Emit signal facts from entry-bar cells alone, without any lookahead."""

    if not isinstance(grid, StackedStrategyGrid):
        raise TypeError("grid must be a StackedStrategyGrid")
    source_run_id = _text(source_run_id, "source_run_id")
    connection = _connect(database_path)
    try:
        identities: dict[str, str] = {}
        events: list[StackedImbalanceEvent] = []
        for parameters in grid.parameters():
            symbol = identities.get(parameters.bar_definition_id)
            if symbol is None:
                symbol = _identity(connection, source_run_id, parameters.bar_definition_id)
                identities[parameters.bar_definition_id] = symbol
            events.extend(_events_for_parameters(connection, source_run_id, symbol, parameters))
        return tuple(events)
    except duckdb.Error as error:
        raise ValueError("footprint database is missing required compact cell tables") from error
    finally:
        connection.close()


def _mark_bars(connection: duckdb.DuckDBPyConnection, source_run_id: str, definition: str, symbol: str) -> tuple[_MarkBar, ...]:
    rows = connection.execute(
        """SELECT c.bar_sequence, b.bar_end_time_ms,
                  sum(c.price * cast(c.buy_base_volume + c.sell_base_volume AS DOUBLE))
                    / sum(cast(c.buy_base_volume + c.sell_base_volume AS DOUBLE)) AS vwap
           FROM footprint_cells AS c
           JOIN footprint_bars AS b
             ON b.source_run_id = c.source_run_id AND b.symbol = c.symbol
            AND b.bar_definition_id = c.bar_definition_id AND b.bar_sequence = c.bar_sequence
           WHERE c.source_run_id = ? AND c.symbol = ? AND c.bar_definition_id = ?
           GROUP BY c.bar_sequence, b.bar_end_time_ms
           ORDER BY c.bar_sequence""",
        [source_run_id, symbol, definition],
    ).fetchall()
    bars = tuple(_MarkBar(int(sequence), int(end_time), float(vwap)) for sequence, end_time, vwap in rows)
    if any(later.end_time_ms <= earlier.end_time_ms for earlier, later in zip(bars, bars[1:], strict=False)):
        raise ValueError("footprint bars must close in strictly increasing order")
    return bars


def mark_stacked_imbalance_events(
    database_path: Path | str, events: Iterable[StackedImbalanceEvent],
) -> tuple[StackedImbalanceMarkout, ...]:
    """Attach later cell-VWAP markouts without changing causal event fields."""

    try:
        candidate_events = tuple(events)
    except TypeError as error:
        raise TypeError("events must be an iterable of StackedImbalanceEvent") from error
    if any(not isinstance(event, StackedImbalanceEvent) for event in candidate_events):
        raise TypeError("events must contain only StackedImbalanceEvent values")
    connection = _connect(database_path)
    try:
        bars_by_key: dict[tuple[str, str, str], tuple[_MarkBar, ...]] = {}
        markouts: list[StackedImbalanceMarkout] = []
        for event in candidate_events:
            key = (event.source_run_id, event.parameters.bar_definition_id, event.symbol)
            bars = bars_by_key.get(key)
            if bars is None:
                bars = _mark_bars(connection, *key)
                bars_by_key[key] = bars
            index_by_sequence = {bar.sequence: index for index, bar in enumerate(bars)}
            index = index_by_sequence.get(event.bar_sequence)
            if index is None or index + event.parameters.holding_horizon_bars >= len(bars):
                continue
            exit_bar = bars[index + event.parameters.holding_horizon_bars]
            gross = event.side * (exit_bar.vwap / event.entry_vwap - 1.0)
            cost = event.parameters.round_trip_cost_bps / 10_000.0
            markouts.append(StackedImbalanceMarkout(event, exit_bar.end_time_ms, exit_bar.vwap, gross, cost, gross - cost))
        return tuple(markouts)
    except duckdb.Error as error:
        raise ValueError("footprint database is missing required compact cell tables") from error
    finally:
        connection.close()


def evaluate_stacked_imbalance_strategy(
    database_path: Path | str, source_run_id: str, grid: StackedStrategyGrid,
) -> tuple[StackedImbalanceMarkout, ...]:
    """Produce marked candidates; any parameter selection remains train-only outside this module."""

    return mark_stacked_imbalance_events(database_path, generate_stacked_imbalance_events(database_path, source_run_id, grid))


__all__ = [
    "StackedImbalanceEvent", "StackedImbalanceMarkout", "StackedStrategyGrid", "StackedStrategyParameters",
    "evaluate_stacked_imbalance_strategy", "generate_stacked_imbalance_events", "mark_stacked_imbalance_events",
]
