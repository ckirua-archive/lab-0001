"""Normalized, partitioned Parquet storage for raw market trades.

The on-disk dataset is one Parquet file per ``symbol=<symbol>/date=<UTC date>``
partition.  A write merges all partitions for every submitted symbol before
repartitioning.  That makes ``(symbol, trade_id)`` a dataset-wide idempotency
key rather than merely a per-file convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from uuid import uuid4

import polars as pl

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")

RAW_TRADE_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "trade_id": pl.Int64,
    "ts": UTC_DATETIME,
    "price": pl.Float64,
    "quantity": pl.Float64,
    "is_buyer_maker": pl.Boolean,
    "best_bid": pl.Float64,
    "best_ask": pl.Float64,
}
_RAW_TRADE_COLUMNS = list(RAW_TRADE_SCHEMA)
_NON_NULL_COLUMNS = ("symbol", "trade_id", "ts", "price", "quantity")
_PARTITION_FILE = "trades.parquet"
_DATE_COLUMN = "__storage_date"
_SOURCE_COLUMN = "__storage_source"


@dataclass(frozen=True, slots=True)
class RawTradeWriteSummary:
    """Counts produced by :func:`write_raw_trades`.

    ``rows_written`` is the number of rows in partition files physically
    replaced during this call.  It can exceed ``inserted_rows`` because a
    changed partition is written as one atomic file.
    """

    input_rows: int
    inserted_rows: int
    duplicate_rows: int
    partitions_written: int
    rows_written: int


def _empty_trades() -> pl.DataFrame:
    return pl.DataFrame(schema=RAW_TRADE_SCHEMA)


def _validate_symbol(symbol: object) -> str:
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol must be a non-empty string")
    if symbol in {".", ".."} or any(character in symbol for character in "/\\\x00"):
        raise ValueError("symbol must not contain a path separator or NUL")
    return symbol


def _validate_trades(trades: pl.DataFrame) -> pl.DataFrame:
    if not isinstance(trades, pl.DataFrame):
        raise TypeError("trades must be a polars.DataFrame")
    if set(trades.columns) != set(_RAW_TRADE_COLUMNS) or len(trades.columns) != len(
        _RAW_TRADE_COLUMNS
    ):
        raise ValueError(
            "trades must contain exactly: " + ", ".join(_RAW_TRADE_COLUMNS)
        )

    for name, expected_dtype in RAW_TRADE_SCHEMA.items():
        actual_dtype = trades.schema[name]
        if actual_dtype != expected_dtype:
            raise ValueError(
                f"trades[{name!r}] must have dtype {expected_dtype}; received {actual_dtype}"
            )
    for name in _NON_NULL_COLUMNS:
        if trades[name].null_count():
            raise ValueError(f"trades[{name!r}] must not contain null values")

    symbols = trades.get_column("symbol").unique().to_list()
    for symbol in symbols:
        _validate_symbol(symbol)

    for name in ("price", "quantity", "best_bid", "best_ask"):
        values = trades.get_column(name)
        if values.drop_nulls().is_nan().any() or values.drop_nulls().is_infinite().any():
            raise ValueError(f"trades[{name!r}] must contain only finite values or nulls")

    return trades.select(_RAW_TRADE_COLUMNS)


def _validate_root(root: str | Path) -> Path:
    if not isinstance(root, (str, Path)):
        raise TypeError("root must be a str or pathlib.Path")
    path = Path(root)
    if path.exists() and not path.is_dir():
        raise ValueError("root must be a directory path")
    return path


def _validate_utc_bound(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be UTC-aware")
    return value.astimezone(UTC)


def _partition_path(root: Path, symbol: str, day: date) -> Path:
    return root / f"symbol={symbol}" / f"date={day.isoformat()}" / _PARTITION_FILE


def _canonicalize(frame: pl.DataFrame) -> pl.DataFrame:
    """Return a stable physical order for comparison and Parquet output."""
    return frame.select(_RAW_TRADE_COLUMNS).sort(["ts", "trade_id"])


def _read_partition(path: Path, symbol: str, day: date) -> pl.DataFrame:
    try:
        frame = pl.read_parquet(path)
    except Exception as exc:
        raise ValueError(f"could not read raw-trade partition {path}") from exc
    frame = _validate_trades(frame)
    if frame.height and frame.get_column("symbol").n_unique() != 1:
        raise ValueError(f"partition {path} contains more than one symbol")
    if frame.height and frame.get_column("symbol")[0] != symbol:
        raise ValueError(f"partition {path} does not match symbol={symbol}")
    actual_dates = frame.get_column("ts").dt.date()
    if actual_dates.len() and not actual_dates.eq(day).all():
        raise ValueError(f"partition {path} contains timestamps outside date={day}")
    return _canonicalize(frame)


def _read_symbol_partitions(root: Path, symbol: str) -> dict[date, pl.DataFrame]:
    symbol_dir = root / f"symbol={symbol}"
    if not symbol_dir.exists():
        return {}
    if not symbol_dir.is_dir():
        raise ValueError(f"symbol partition path is not a directory: {symbol_dir}")

    partitions: dict[date, pl.DataFrame] = {}
    for path in sorted(symbol_dir.glob(f"date=*/{_PARTITION_FILE}")):
        try:
            day = date.fromisoformat(path.parent.name.removeprefix("date="))
        except ValueError as exc:
            raise ValueError(f"invalid partition date directory: {path.parent}") from exc
        if day in partitions:
            raise ValueError(f"duplicate storage partition for {symbol} on {day}")
        partitions[day] = _read_partition(path, symbol, day)
    return partitions


def _merge_existing_and_incoming(existing: pl.DataFrame, incoming: pl.DataFrame) -> pl.DataFrame:
    """Keep stored rows on key collision and otherwise choose canonical input rows."""
    tagged_existing = existing.with_columns(pl.lit(0, dtype=pl.UInt8).alias(_SOURCE_COLUMN))
    tagged_incoming = incoming.with_columns(pl.lit(1, dtype=pl.UInt8).alias(_SOURCE_COLUMN))
    combined = pl.concat([tagged_existing, tagged_incoming], how="vertical")
    ordered = combined.sort(
        [
            _SOURCE_COLUMN,
            "ts",
            "trade_id",
            "price",
            "quantity",
            "is_buyer_maker",
            "best_bid",
            "best_ask",
        ],
        nulls_last=True,
    )
    return _canonicalize(
        ordered.unique(subset=["symbol", "trade_id"], keep="first", maintain_order=True)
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


def write_raw_trades(root: str | Path, trades: pl.DataFrame) -> RawTradeWriteSummary:
    """Validate and atomically persist raw trades under a partitioned root.

    Existing records take precedence over a submitted record with the same
    ``(symbol, trade_id)``.  This protects already durable source data and
    makes an identical download rerun a no-op.  Input-only duplicates are
    resolved by a canonical value ordering before storage.
    """
    root_path = _validate_root(root)
    clean = _validate_trades(trades)
    input_rows = clean.height
    if not input_rows:
        return RawTradeWriteSummary(0, 0, 0, 0, 0)

    symbols = sorted(clean.get_column("symbol").unique().to_list())
    writes: list[tuple[Path, pl.DataFrame]] = []
    inserted_rows = 0

    # Fully read and validate all affected symbols before replacing any file.
    for symbol in symbols:
        incoming = clean.filter(pl.col("symbol") == symbol)
        existing_by_day = _read_symbol_partitions(root_path, symbol)
        existing = (
            pl.concat(list(existing_by_day.values()), how="vertical")
            if existing_by_day
            else _empty_trades()
        )
        existing_keys = set(existing.select("trade_id").to_series().to_list())
        incoming_keys = set(incoming.select("trade_id").to_series().to_list())
        inserted_rows += len(incoming_keys - existing_keys)

        merged = _merge_existing_and_incoming(existing, incoming)
        merged_with_day = merged.with_columns(pl.col("ts").dt.date().alias(_DATE_COLUMN))
        final_by_day: dict[date, pl.DataFrame] = {}
        for group in merged_with_day.partition_by(_DATE_COLUMN, maintain_order=True):
            day = group.item(0, _DATE_COLUMN)
            assert isinstance(day, date)
            final_by_day[day] = _canonicalize(group.drop(_DATE_COLUMN))

        for day in sorted(set(existing_by_day) | set(final_by_day)):
            current = existing_by_day.get(day, _empty_trades())
            final = final_by_day.get(day, _empty_trades())
            if not current.equals(final):
                writes.append((_partition_path(root_path, symbol, day), final))

    for path, frame in writes:
        _write_partition_atomically(path, frame)

    return RawTradeWriteSummary(
        input_rows=input_rows,
        inserted_rows=inserted_rows,
        duplicate_rows=input_rows - inserted_rows,
        partitions_written=len(writes),
        rows_written=sum(frame.height for _, frame in writes),
    )


def read_raw_trades(
    root: str | Path, symbol: str, start: datetime, end: datetime
) -> pl.DataFrame:
    """Read one symbol's raw trades in the UTC half-open interval ``[start, end)``."""
    root_path = _validate_root(root)
    symbol = _validate_symbol(symbol)
    start = _validate_utc_bound(start, "start")
    end = _validate_utc_bound(end, "end")
    if end < start:
        raise ValueError("end must be greater than or equal to start")
    if end == start or not root_path.exists():
        return _empty_trades()

    frames: list[pl.DataFrame] = []
    day = start.date()
    last_day = end.date()
    while day <= last_day:
        path = _partition_path(root_path, symbol, day)
        if path.exists():
            frames.append(_read_partition(path, symbol, day))
        day += timedelta(days=1)

    if not frames:
        return _empty_trades()
    return _canonicalize(
        pl.concat(frames, how="vertical").filter(
            (pl.col("ts") >= start) & (pl.col("ts") < end)
        )
    )


__all__ = [
    "RAW_TRADE_SCHEMA",
    "RawTradeWriteSummary",
    "read_raw_trades",
    "write_raw_trades",
]
