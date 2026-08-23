"""Partitioned Parquet persistence for Binance USDⓈ-M archive datasets.

Depth and liquidation snapshots are deliberately stored apart from raw trades.
Each dataset is partitioned by the parsed symbol and UTC calendar date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Final
from uuid import uuid4

import polars as pl

UTC: Final = timezone.utc
UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")

UM_DEPTH_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "percentage": pl.Float64,
    "depth": pl.Float64,
    "notional": pl.Float64,
}
"""Stable normalized schema for Binance Vision UM book-depth snapshots."""

UM_LIQUIDATION_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "source_time": pl.String,
    "source_side": pl.String,
    "source_order_type": pl.String,
    "source_time_in_force": pl.String,
    "source_original_quantity": pl.String,
    "source_price": pl.String,
    "source_average_price": pl.String,
    "source_order_status": pl.String,
    "source_last_filled_quantity": pl.String,
    "source_filled_accumulated_quantity": pl.String,
    "ts": UTC_DATETIME,
    "side": pl.String,
    "price": pl.Float64,
    "quantity": pl.Float64,
}
"""Stable UM liquidation source fields and normalized values."""

_DEPTH_KEY: Final = ("symbol", "ts", "percentage")
_LIQUIDATION_KEY: Final = tuple(UM_LIQUIDATION_SCHEMA)
_DATE_COLUMN: Final = "__storage_date"
_SOURCE_COLUMN: Final = "__storage_source"


@dataclass(frozen=True, slots=True)
class UmWriteSummary:
    """Counts produced by one UM dataset write operation."""

    input_rows: int
    inserted_rows: int
    duplicate_rows: int
    partitions_written: int
    rows_written: int


@dataclass(frozen=True, slots=True)
class _Dataset:
    schema: dict[str, pl.DataType]
    file_name: str
    key_columns: tuple[str, ...]
    required_columns: tuple[str, ...]

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.schema)


_DEPTH_DATASET: Final = _Dataset(
    schema=UM_DEPTH_SCHEMA,
    file_name="depth.parquet",
    key_columns=_DEPTH_KEY,
    required_columns=("symbol", "ts", "percentage", "depth", "notional"),
)
_LIQUIDATION_DATASET: Final = _Dataset(
    schema=UM_LIQUIDATION_SCHEMA,
    file_name="liquidations.parquet",
    key_columns=_LIQUIDATION_KEY,
    required_columns=("symbol", "ts", "side", "price", "quantity"),
)


def _empty(dataset: _Dataset) -> pl.DataFrame:
    return pl.DataFrame(schema=dataset.schema)


def _validate_root(root: str | Path) -> Path:
    if not isinstance(root, (str, Path)):
        raise TypeError("root must be a str or pathlib.Path")
    path = Path(root)
    if path.exists() and not path.is_dir():
        raise ValueError("root must be a directory path")
    return path


def _validate_symbol(symbol: object) -> str:
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol must be a non-empty string")
    if symbol in {".", ".."} or any(character in symbol for character in "/\\\x00"):
        raise ValueError("symbol must not contain a path separator or NUL")
    return symbol


def _validate_utc_bound(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be UTC-aware")
    return value.astimezone(UTC)


def _validate_frame(frame: pl.DataFrame, dataset: _Dataset, name: str) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    if set(frame.columns) != set(dataset.columns) or len(frame.columns) != len(dataset.columns):
        raise ValueError(f"{name} must contain exactly: " + ", ".join(dataset.columns))
    for column, expected in dataset.schema.items():
        actual = frame.schema[column]
        if actual != expected:
            raise ValueError(
                f"{name}[{column!r}] must have dtype {expected}; received {actual}"
            )
    for column in dataset.required_columns:
        if frame[column].null_count():
            raise ValueError(f"{name}[{column!r}] must not contain null values")
    for symbol in frame.get_column("symbol").unique().to_list():
        _validate_symbol(symbol)
    for column, dtype in dataset.schema.items():
        if dtype == pl.Float64:
            values = frame[column].drop_nulls()
            if values.is_nan().any() or values.is_infinite().any():
                raise ValueError(
                    f"{name}[{column!r}] must contain only finite values or nulls"
                )
    return frame.select(dataset.columns)


def _partition_path(root: Path, symbol: str, day: date, dataset: _Dataset) -> Path:
    return root / f"symbol={symbol}" / f"date={day.isoformat()}" / dataset.file_name


def _canonicalize(frame: pl.DataFrame, dataset: _Dataset) -> pl.DataFrame:
    return frame.select(dataset.columns).sort(list(dataset.key_columns), nulls_last=True)


def _read_partition(path: Path, symbol: str, day: date, dataset: _Dataset) -> pl.DataFrame:
    try:
        frame = pl.read_parquet(path)
    except Exception as exc:
        raise ValueError(f"could not read UM partition {path}") from exc
    frame = _validate_frame(frame, dataset, "partition")
    if frame.height and frame.get_column("symbol").n_unique() != 1:
        raise ValueError(f"partition {path} contains more than one symbol")
    if frame.height and frame.get_column("symbol")[0] != symbol:
        raise ValueError(f"partition {path} does not match symbol={symbol}")
    dates = frame.get_column("ts").dt.date()
    if dates.len() and not dates.eq(day).all():
        raise ValueError(f"partition {path} contains timestamps outside date={day}")
    return _canonicalize(frame, dataset)


def _read_symbol_partitions(root: Path, symbol: str, dataset: _Dataset) -> dict[date, pl.DataFrame]:
    symbol_dir = root / f"symbol={symbol}"
    if not symbol_dir.exists():
        return {}
    if not symbol_dir.is_dir():
        raise ValueError(f"symbol partition path is not a directory: {symbol_dir}")
    partitions: dict[date, pl.DataFrame] = {}
    for path in sorted(symbol_dir.glob(f"date=*/{dataset.file_name}")):
        try:
            day = date.fromisoformat(path.parent.name.removeprefix("date="))
        except ValueError as exc:
            raise ValueError(f"invalid partition date directory: {path.parent}") from exc
        if day in partitions:
            raise ValueError(f"duplicate storage partition for {symbol} on {day}")
        partitions[day] = _read_partition(path, symbol, day, dataset)
    return partitions


def _merge(existing: pl.DataFrame, incoming: pl.DataFrame, dataset: _Dataset) -> pl.DataFrame:
    tagged_existing = existing.with_columns(pl.lit(0, dtype=pl.UInt8).alias(_SOURCE_COLUMN))
    tagged_incoming = incoming.with_columns(pl.lit(1, dtype=pl.UInt8).alias(_SOURCE_COLUMN))
    return _canonicalize(
        pl.concat([tagged_existing, tagged_incoming], how="vertical")
        .sort([_SOURCE_COLUMN, *dataset.key_columns], nulls_last=True)
        .unique(subset=list(dataset.key_columns), keep="first", maintain_order=True)
        .drop(_SOURCE_COLUMN),
        dataset,
    )


def _write_partition_atomically(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        frame.write_parquet(temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write(root: str | Path, frame: pl.DataFrame, dataset: _Dataset, name: str) -> UmWriteSummary:
    root_path = _validate_root(root)
    clean = _validate_frame(frame, dataset, name)
    if not clean.height:
        return UmWriteSummary(0, 0, 0, 0, 0)
    writes: list[tuple[Path, pl.DataFrame]] = []
    inserted_rows = 0
    for symbol in sorted(clean.get_column("symbol").unique().to_list()):
        incoming = clean.filter(pl.col("symbol") == symbol)
        existing_by_day = _read_symbol_partitions(root_path, symbol, dataset)
        existing = pl.concat(list(existing_by_day.values()), how="vertical") if existing_by_day else _empty(dataset)
        existing_keys = set(map(tuple, existing.select(dataset.key_columns).rows()))
        incoming_keys = set(map(tuple, incoming.select(dataset.key_columns).rows()))
        inserted_rows += len(incoming_keys - existing_keys)
        merged = _merge(existing, incoming, dataset).with_columns(pl.col("ts").dt.date().alias(_DATE_COLUMN))
        final_by_day = {
            group.item(0, _DATE_COLUMN): _canonicalize(group.drop(_DATE_COLUMN), dataset)
            for group in merged.partition_by(_DATE_COLUMN, maintain_order=True)
        }
        for day in sorted(set(existing_by_day) | set(final_by_day)):
            current = existing_by_day.get(day, _empty(dataset))
            final = final_by_day.get(day, _empty(dataset))
            if not current.equals(final):
                writes.append((_partition_path(root_path, symbol, day, dataset), final))
    for path, partition in writes:
        _write_partition_atomically(path, partition)
    return UmWriteSummary(clean.height, inserted_rows, clean.height - inserted_rows, len(writes), sum(partition.height for _, partition in writes))


def _read(root: str | Path, symbol: str, start: datetime, end: datetime, dataset: _Dataset) -> pl.DataFrame:
    root_path = _validate_root(root)
    symbol = _validate_symbol(symbol)
    start = _validate_utc_bound(start, "start")
    end = _validate_utc_bound(end, "end")
    if end < start:
        raise ValueError("end must be greater than or equal to start")
    if end == start or not root_path.exists():
        return _empty(dataset)
    frames: list[pl.DataFrame] = []
    day = start.date()
    while day <= end.date():
        path = _partition_path(root_path, symbol, day, dataset)
        if path.exists():
            frames.append(_read_partition(path, symbol, day, dataset))
        day += timedelta(days=1)
    if not frames:
        return _empty(dataset)
    return _canonicalize(pl.concat(frames, how="vertical").filter((pl.col("ts") >= start) & (pl.col("ts") < end)), dataset)


def write_um_depth(root: str | Path, depth: pl.DataFrame) -> UmWriteSummary:
    """Atomically persist UM book-depth data, de-duplicated by snapshot level."""
    return _write(root, depth, _DEPTH_DATASET, "depth")


def read_um_depth(root: str | Path, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
    """Read one symbol's UM depth rows in the UTC half-open interval ``[start, end)``."""
    return _read(root, symbol, start, end, _DEPTH_DATASET)


def write_um_liquidations(root: str | Path, liquidations: pl.DataFrame) -> UmWriteSummary:
    """Atomically persist UM liquidations, retaining all stable source fields."""
    return _write(root, liquidations, _LIQUIDATION_DATASET, "liquidations")


def read_um_liquidations(root: str | Path, symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
    """Read one symbol's UM liquidations in the UTC half-open interval ``[start, end)``."""
    return _read(root, symbol, start, end, _LIQUIDATION_DATASET)


__all__ = [
    "UM_DEPTH_SCHEMA",
    "UM_LIQUIDATION_SCHEMA",
    "UmWriteSummary",
    "read_um_depth",
    "read_um_liquidations",
    "write_um_depth",
    "write_um_liquidations",
]
