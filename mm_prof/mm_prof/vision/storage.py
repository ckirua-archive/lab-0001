"""Hive-partitioned Parquet storage for Vision raw / derived tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mm_prof.io_parquet import columns_to_frame, frame_to_columns, write_columns_parquet

_PARTITION_FILE = "part.parquet"


@dataclass(frozen=True, slots=True)
class WriteSummary:
    rows_written: int
    path: str


def raw_partition_path(
    root: Path,
    *,
    market: str,
    dataset: str,
    symbol: str,
    date_key: str,
) -> Path:
    return (
        root
        / "raw"
        / f"market={market}"
        / f"dataset={dataset}"
        / f"symbol={symbol}"
        / f"date={date_key}"
    )


def write_raw_partition(
    root: Path,
    frame: Any,
    *,
    market: str,
    dataset: str,
    symbol: str,
    date_key: str,
) -> WriteSummary:
    """Idempotently write one day/month partition (overwrite)."""
    partition = raw_partition_path(
        root, market=market, dataset=dataset, symbol=symbol, date_key=date_key
    )
    partition.mkdir(parents=True, exist_ok=True)
    path = partition / _PARTITION_FILE
    # Accept Polars frame from parsers
    if hasattr(frame, "write_parquet"):
        frame.write_parquet(path)
        rows = frame.height
    else:
        rows = write_columns_parquet(path, frame)
    return WriteSummary(rows_written=rows, path=str(path))


def derived_path(root: Path, table: str, *, symbol: str) -> Path:
    return root / "derived" / f"table={table}" / f"symbol={symbol}"


def write_derived_table(
    root: Path,
    table: str,
    columns: dict,
    *,
    symbol: str,
    extra_partitions: dict[str, str] | None = None,
) -> WriteSummary:
    directory = derived_path(root, table, symbol=symbol)
    if extra_partitions:
        for key, value in extra_partitions.items():
            directory = directory / f"{key}={value}"
    path = directory / _PARTITION_FILE
    if hasattr(columns, "write_parquet"):
        directory.mkdir(parents=True, exist_ok=True)
        columns.write_parquet(path)
        rows = columns.height
    else:
        rows = write_columns_parquet(path, columns)
    return WriteSummary(rows_written=rows, path=str(path))


def read_derived_table(
    root: Path,
    table: str,
    *,
    symbol: str,
) -> dict[str, Any]:
    """Read one derived table; supports single part or nested hive partitions."""
    from mm_prof.io_parquet import _require_polars

    directory = derived_path(root, table, symbol=symbol)
    if not directory.exists():
        return {}
    pl = _require_polars()
    paths = sorted(directory.rglob(_PARTITION_FILE))
    if not paths:
        return {}
    if len(paths) == 1:
        return frame_to_columns(pl.read_parquet(paths[0]))
    frames = [pl.read_parquet(p) for p in paths]
    return frame_to_columns(pl.concat(frames, how="diagonal_relaxed"))


def read_raw_dataset(
    root: Path,
    *,
    dataset: str,
    symbol: str | None = None,
    market: str | None = None,
) -> dict[str, Any]:
    """Scan hive partitions for one dataset; return NumPy column-dict."""
    base = root / "raw"
    if not base.exists():
        return {}

    frames = []
    pl = None
    for path in base.rglob(_PARTITION_FILE):
        parts = {p.split("=", 1)[0]: p.split("=", 1)[1] for p in path.parts if "=" in p}
        if parts.get("dataset") != dataset:
            continue
        if market is not None and parts.get("market") != market:
            continue
        if symbol is not None and parts.get("symbol") != symbol:
            continue
        if pl is None:
            from mm_prof.io_parquet import _require_polars

            pl = _require_polars()
        frames.append(pl.read_parquet(path))

    if not frames:
        return {}
    assert pl is not None
    combined = pl.concat(frames, how="diagonal_relaxed")
    return frame_to_columns(combined)


def read_raw_frame(
    root: Path,
    *,
    dataset: str,
    symbol: str | None = None,
    market: str | None = None,
) -> Any:
    """Scan hive partitions; return Polars DataFrame (for ingest tooling)."""
    cols = read_raw_dataset(root, dataset=dataset, symbol=symbol, market=market)
    if not cols:
        from mm_prof.io_parquet import _require_polars

        return _require_polars().DataFrame()
    return columns_to_frame(cols)
