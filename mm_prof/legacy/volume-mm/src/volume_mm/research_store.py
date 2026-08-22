"""DuckDB persistence for normalized research facts without DataFrame dependencies.

Every stored observation carries an explicit Binance product family and symbol.  Batch
writes are deliberately limited to a single market identity; callers which need to
store several markets must make separate writes so UM and CM data cannot be combined
by accident.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, TypeVar

import duckdb
import numpy as np

from .constants import MarketType


_RowT = TypeVar("_RowT")


@dataclass(frozen=True, slots=True)
class EventLineage:
    """A normalized source event and the immutable provenance needed to reproduce it."""

    market_type: MarketType | str
    symbol: str
    event_id: str
    event_time_ms: int
    event_kind: str
    venue: str
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "market_type", _market_type(self.market_type))
        _text(self.symbol, "symbol")
        _text(self.event_id, "event_id")
        _timestamp(self.event_time_ms, "event_time_ms")
        _text(self.event_kind, "event_kind")
        _text(self.venue, "venue")
        _text(self.source_file, "source_file")
        _text(self.source_sha256, "source_sha256")
        _text(self.ingest_version, "ingest_version")


@dataclass(frozen=True, slots=True)
class FeatureObservation:
    """One scalar feature attached to a normalized source event."""

    market_type: MarketType | str
    symbol: str
    event_id: str
    observed_time_ms: int
    feature_name: str
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "market_type", _market_type(self.market_type))
        _text(self.symbol, "symbol")
        _text(self.event_id, "event_id")
        _timestamp(self.observed_time_ms, "observed_time_ms")
        _text(self.feature_name, "feature_name")
        _finite(self.value, "value")


@dataclass(frozen=True, slots=True)
class ForwardTarget:
    """A scalar target whose price timestamp is strictly later than its observation."""

    market_type: MarketType | str
    symbol: str
    event_id: str
    observed_time_ms: int
    target_time_ms: int
    target_name: str
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "market_type", _market_type(self.market_type))
        _text(self.symbol, "symbol")
        _text(self.event_id, "event_id")
        _timestamp(self.observed_time_ms, "observed_time_ms")
        _timestamp(self.target_time_ms, "target_time_ms")
        if self.target_time_ms <= self.observed_time_ms:
            raise ValueError("target_time_ms must be strictly later than observed_time_ms")
        _text(self.target_name, "target_name")
        _finite(self.value, "value")


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    """The immutable train/test split and configuration for one signal evaluation."""

    run_id: str
    market_type: MarketType | str
    symbol: str
    signal_id: str
    train_start_ms: int
    train_end_ms: int
    test_start_ms: int
    test_end_ms: int
    parameters_json: str = "{}"

    def __post_init__(self) -> None:
        _text(self.run_id, "run_id")
        object.__setattr__(self, "market_type", _market_type(self.market_type))
        _text(self.symbol, "symbol")
        _text(self.signal_id, "signal_id")
        _timestamp(self.train_start_ms, "train_start_ms")
        _timestamp(self.train_end_ms, "train_end_ms")
        _timestamp(self.test_start_ms, "test_start_ms")
        _timestamp(self.test_end_ms, "test_end_ms")
        if not self.train_start_ms <= self.train_end_ms < self.test_start_ms <= self.test_end_ms:
            raise ValueError("experiment windows must be ordered train then strictly later test")
        _text(self.parameters_json, "parameters_json")


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """One out-of-sample, costed result for a signal and forward target."""

    run_id: str
    market_type: MarketType | str
    symbol: str
    event_id: str
    event_time_ms: int
    signal_id: str
    target_name: str
    gross_return: float
    net_return: float
    baseline_return: float
    cost_bps: float

    def __post_init__(self) -> None:
        _text(self.run_id, "run_id")
        object.__setattr__(self, "market_type", _market_type(self.market_type))
        _text(self.symbol, "symbol")
        _text(self.event_id, "event_id")
        _timestamp(self.event_time_ms, "event_time_ms")
        _text(self.signal_id, "signal_id")
        _text(self.target_name, "target_name")
        _finite(self.gross_return, "gross_return")
        _finite(self.net_return, "net_return")
        _finite(self.baseline_return, "baseline_return")
        _finite(self.cost_bps, "cost_bps")
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps must be non-negative")


def _text(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _market_type(value: MarketType | str) -> MarketType:
    try:
        return value if isinstance(value, MarketType) else MarketType(value)
    except (TypeError, ValueError) as error:
        raise ValueError("market_type must be 'um' or 'cm'") from error


def _timestamp(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{field_name} must be a non-negative UTC epoch-millisecond integer")


def _finite(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite")


def _query_window(start_time_ms: int, end_time_ms: int) -> tuple[int, int]:
    _timestamp(start_time_ms, "start_time_ms")
    _timestamp(end_time_ms, "end_time_ms")
    if end_time_ms < start_time_ms:
        raise ValueError("end_time_ms cannot be earlier than start_time_ms")
    return int(start_time_ms), int(end_time_ms)


def _as_mapping(row: object, names: Sequence[str]) -> Mapping[str, object]:
    if isinstance(row, Mapping):
        return row
    if isinstance(row, np.void) and row.dtype.names is not None:
        return {name: row[name].item() if hasattr(row[name], "item") else row[name] for name in row.dtype.names}
    if isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
        if len(row) != len(names):
            raise ValueError(f"row must contain exactly {len(names)} values")
        return dict(zip(names, row, strict=True))
    raise TypeError("rows must contain record dataclasses, mappings, structured NumPy rows, or tuples")


def _materialize_rows(rows: Iterable[object] | np.ndarray) -> tuple[object, ...]:
    if isinstance(rows, np.ndarray):
        if rows.ndim == 0:
            return (rows.item(),)
        if rows.ndim not in (1, 2):
            raise ValueError("NumPy rows must be one- or two-dimensional")
        return tuple(rows if rows.ndim == 1 else (tuple(row) for row in rows))
    return tuple(rows)


class ResearchStore:
    """A small transactional store for Phase 0 lineage and Phase 2 experiment facts."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._connection = duckdb.connect(str(database))
        self._create_schema()

    def close(self) -> None:
        """Close the owned DuckDB connection."""
        self._connection.close()

    def __enter__(self) -> ResearchStore:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS event_lineage (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_id VARCHAR NOT NULL,
                event_time_ms BIGINT NOT NULL,
                event_kind VARCHAR NOT NULL,
                venue VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                ingest_version VARCHAR NOT NULL,
                PRIMARY KEY (market_type, symbol, event_id)
            );
            CREATE TABLE IF NOT EXISTS feature_observations (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_id VARCHAR NOT NULL,
                observed_time_ms BIGINT NOT NULL,
                feature_name VARCHAR NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (market_type, symbol, event_id, feature_name),
                FOREIGN KEY (market_type, symbol, event_id)
                    REFERENCES event_lineage (market_type, symbol, event_id)
            );
            CREATE TABLE IF NOT EXISTS forward_targets (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_id VARCHAR NOT NULL,
                observed_time_ms BIGINT NOT NULL,
                target_time_ms BIGINT NOT NULL,
                target_name VARCHAR NOT NULL,
                value DOUBLE NOT NULL,
                CHECK (target_time_ms > observed_time_ms),
                PRIMARY KEY (market_type, symbol, event_id, target_name),
                FOREIGN KEY (market_type, symbol, event_id)
                    REFERENCES event_lineage (market_type, symbol, event_id)
            );
            CREATE TABLE IF NOT EXISTS experiment_runs (
                run_id VARCHAR PRIMARY KEY,
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                signal_id VARCHAR NOT NULL,
                train_start_ms BIGINT NOT NULL,
                train_end_ms BIGINT NOT NULL,
                test_start_ms BIGINT NOT NULL,
                test_end_ms BIGINT NOT NULL,
                parameters_json VARCHAR NOT NULL,
                CHECK (train_start_ms <= train_end_ms AND train_end_ms < test_start_ms AND test_start_ms <= test_end_ms)
            );
            CREATE TABLE IF NOT EXISTS experiment_results (
                run_id VARCHAR NOT NULL,
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_id VARCHAR NOT NULL,
                event_time_ms BIGINT NOT NULL,
                signal_id VARCHAR NOT NULL,
                target_name VARCHAR NOT NULL,
                gross_return DOUBLE NOT NULL,
                net_return DOUBLE NOT NULL,
                baseline_return DOUBLE NOT NULL,
                cost_bps DOUBLE NOT NULL,
                CHECK (cost_bps >= 0.0),
                PRIMARY KEY (run_id, market_type, symbol, event_id, signal_id, target_name),
                FOREIGN KEY (run_id) REFERENCES experiment_runs (run_id),
                FOREIGN KEY (market_type, symbol, event_id)
                    REFERENCES event_lineage (market_type, symbol, event_id)
            );
            CREATE INDEX IF NOT EXISTS event_lineage_market_time_idx
                ON event_lineage (market_type, symbol, event_time_ms);
            CREATE INDEX IF NOT EXISTS feature_observations_market_time_idx
                ON feature_observations (market_type, symbol, observed_time_ms);
            CREATE INDEX IF NOT EXISTS forward_targets_market_time_idx
                ON forward_targets (market_type, symbol, observed_time_ms);
            CREATE INDEX IF NOT EXISTS experiment_runs_market_time_idx
                ON experiment_runs (market_type, symbol, test_start_ms, test_end_ms);
            CREATE INDEX IF NOT EXISTS experiment_results_market_time_idx
                ON experiment_results (market_type, symbol, event_time_ms);
            """
        )

    def append_event_lineage(self, rows: Iterable[EventLineage | Mapping[str, object] | Sequence[object]] | np.ndarray) -> None:
        records = self._records(rows, EventLineage, (
            "market_type", "symbol", "event_id", "event_time_ms", "event_kind", "venue", "source_file", "source_sha256", "ingest_version",
        ))
        self._append("event_lineage", records, lambda row: (
            row.market_type.value, row.symbol, row.event_id, row.event_time_ms, row.event_kind,
            row.venue, row.source_file, row.source_sha256, row.ingest_version,
        ))

    def append_feature_observations(self, rows: Iterable[FeatureObservation | Mapping[str, object] | Sequence[object]] | np.ndarray) -> None:
        records = self._records(rows, FeatureObservation, (
            "market_type", "symbol", "event_id", "observed_time_ms", "feature_name", "value",
        ))
        self._append("feature_observations", records, lambda row: (
            row.market_type.value, row.symbol, row.event_id, row.observed_time_ms, row.feature_name, float(row.value),
        ))

    def append_forward_targets(self, rows: Iterable[ForwardTarget | Mapping[str, object] | Sequence[object]] | np.ndarray) -> None:
        records = self._records(rows, ForwardTarget, (
            "market_type", "symbol", "event_id", "observed_time_ms", "target_time_ms", "target_name", "value",
        ))
        self._append("forward_targets", records, lambda row: (
            row.market_type.value, row.symbol, row.event_id, row.observed_time_ms, row.target_time_ms, row.target_name, float(row.value),
        ))

    def append_experiment_runs(self, rows: Iterable[ExperimentRun | Mapping[str, object] | Sequence[object]] | np.ndarray) -> None:
        records = self._records(rows, ExperimentRun, (
            "run_id", "market_type", "symbol", "signal_id", "train_start_ms", "train_end_ms", "test_start_ms", "test_end_ms", "parameters_json",
        ))
        self._append("experiment_runs", records, lambda row: (
            row.run_id, row.market_type.value, row.symbol, row.signal_id, row.train_start_ms, row.train_end_ms,
            row.test_start_ms, row.test_end_ms, row.parameters_json,
        ))

    def append_experiment_results(self, rows: Iterable[ExperimentResult | Mapping[str, object] | Sequence[object]] | np.ndarray) -> None:
        records = self._records(rows, ExperimentResult, (
            "run_id", "market_type", "symbol", "event_id", "event_time_ms", "signal_id", "target_name", "gross_return", "net_return", "baseline_return", "cost_bps",
        ))
        for record in records:
            run = self._connection.execute(
                "SELECT market_type, symbol, signal_id, test_start_ms, test_end_ms FROM experiment_runs WHERE run_id = ?",
                [record.run_id],
            ).fetchone()
            if run is None:
                raise ValueError(f"unknown experiment run: {record.run_id}")
            if (run[0], run[1], run[2]) != (record.market_type.value, record.symbol, record.signal_id):
                raise ValueError("experiment result must match its run market identity and signal_id")
            if not int(run[3]) <= record.event_time_ms <= int(run[4]):
                raise ValueError("experiment result must be in its run's out-of-sample test window")
        self._append("experiment_results", records, lambda row: (
            row.run_id, row.market_type.value, row.symbol, row.event_id, row.event_time_ms, row.signal_id,
            row.target_name, float(row.gross_return), float(row.net_return), float(row.baseline_return), float(row.cost_bps),
        ))

    def query_event_lineage(self, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> tuple[EventLineage, ...]:
        rows = self._query("event_lineage", "event_time_ms", market_type, symbol, start_time_ms, end_time_ms)
        return tuple(EventLineage(*row) for row in rows)

    def query_feature_observations(self, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> tuple[FeatureObservation, ...]:
        rows = self._query("feature_observations", "observed_time_ms", market_type, symbol, start_time_ms, end_time_ms)
        return tuple(FeatureObservation(*row) for row in rows)

    def query_forward_targets(self, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> tuple[ForwardTarget, ...]:
        rows = self._query("forward_targets", "observed_time_ms", market_type, symbol, start_time_ms, end_time_ms)
        return tuple(ForwardTarget(*row) for row in rows)

    def query_experiment_runs(self, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> tuple[ExperimentRun, ...]:
        market = _market_type(market_type)
        _text(symbol, "symbol")
        start, end = _query_window(start_time_ms, end_time_ms)
        rows = self._connection.execute(
            """SELECT run_id, market_type, symbol, signal_id, train_start_ms, train_end_ms,
                      test_start_ms, test_end_ms, parameters_json
               FROM experiment_runs
               WHERE market_type = ? AND symbol = ? AND test_start_ms >= ? AND test_end_ms <= ?
               ORDER BY test_start_ms, run_id""",
            [market.value, symbol, start, end],
        ).fetchall()
        return tuple(ExperimentRun(*row) for row in rows)

    def query_experiment_results(self, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> tuple[ExperimentResult, ...]:
        rows = self._query("experiment_results", "event_time_ms", market_type, symbol, start_time_ms, end_time_ms)
        return tuple(ExperimentResult(*row) for row in rows)

    def _records(self, rows: Iterable[object] | np.ndarray, record_type: type[_RowT], names: Sequence[str]) -> tuple[_RowT, ...]:
        raw_rows = _materialize_rows(rows)
        records: list[_RowT] = []
        for raw_row in raw_rows:
            if isinstance(raw_row, record_type):
                records.append(raw_row)
            else:
                records.append(record_type(**_as_mapping(raw_row, names)))  # type: ignore[arg-type, call-arg]
        self._validate_batch_identity(records)
        return tuple(records)

    @staticmethod
    def _validate_batch_identity(records: Sequence[object]) -> None:
        if not records:
            return
        first = records[0]
        identity = (first.market_type, first.symbol)  # type: ignore[attr-defined]
        previous_time: int | None = None
        for record in records:
            if (record.market_type, record.symbol) != identity:  # type: ignore[attr-defined]
                raise ValueError("rows cannot mix market identities")
            time = _record_time(record)
            if previous_time is not None and time < previous_time:
                raise ValueError("rows must have nondecreasing timestamps")
            previous_time = time

    def _append(self, table: str, records: Sequence[_RowT], serializer: Any) -> None:
        if not records:
            return
        placeholders = ", ".join("?" for _ in serializer(records[0]))
        try:
            self._connection.execute("BEGIN TRANSACTION")
            self._connection.executemany(f"INSERT INTO {table} VALUES ({placeholders})", [serializer(record) for record in records])
            self._connection.execute("COMMIT")
        except Exception:
            self._connection.execute("ROLLBACK")
            raise

    def _query(self, table: str, timestamp_column: str, market_type: MarketType | str, symbol: str, start_time_ms: int, end_time_ms: int) -> list[tuple[Any, ...]]:
        market = _market_type(market_type)
        _text(symbol, "symbol")
        start, end = _query_window(start_time_ms, end_time_ms)
        return self._connection.execute(
            f"SELECT * FROM {table} WHERE market_type = ? AND symbol = ? AND {timestamp_column} BETWEEN ? AND ? ORDER BY {timestamp_column}",
            [market.value, symbol, start, end],
        ).fetchall()


def _record_time(record: object) -> int:
    for name in ("event_time_ms", "observed_time_ms", "train_start_ms"):
        value = getattr(record, name, None)
        if value is not None:
            return int(value)
    raise TypeError("record has no timestamp")


__all__ = [
    "EventLineage",
    "ExperimentResult",
    "ExperimentRun",
    "FeatureObservation",
    "ForwardTarget",
    "ResearchStore",
]
