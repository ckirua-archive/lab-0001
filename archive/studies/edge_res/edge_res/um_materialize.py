"""Materialize a reproducible Phase 0 run from explicit Binance UM datasets.

This module never downloads data.  ``bookDepth`` is persisted and reported as
relative percentage-level liquidity; it is deliberately not transformed into a
bid/ask quote.  Every result is bounded by the supplied UTC half-open interval.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any, Final

import polars as pl

from .materialize import MaterializedProfiles, materialize_profiles
from .sessions import assign_sessions
from .storage import RAW_TRADE_SCHEMA, read_raw_trades
from .um_storage import (
    UM_DEPTH_SCHEMA,
    UM_LIQUIDATION_SCHEMA,
    read_um_depth,
    read_um_liquidations,
)

UTC: Final = timezone.utc
UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")
LIQUIDATION_COVERAGE_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "range_start": UTC_DATETIME,
    "range_end": UTC_DATETIME,
    "availability": pl.String,
    "liquidation_rows": pl.Int64,
}

Reader = Callable[[str | Path, str, datetime, datetime], pl.DataFrame]


@dataclass(frozen=True, slots=True)
class UmMaterializationRun:
    """The concrete run location and its JSON-serializable provenance manifest."""

    run_dir: Path
    manifest: dict[str, Any]


def _utc_bound(value: datetime | str, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO-8601 UTC timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC timestamp")
    return value.astimezone(UTC)


def _window(start: datetime | str, end: datetime | str) -> tuple[datetime, datetime]:
    start_utc = _utc_bound(start, "start")
    end_utc = _utc_bound(end, "end")
    if start_utc >= end_utc:
        raise ValueError("start must be before end")
    return start_utc, end_utc


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol must be a non-empty string")
    if symbol in {".", ".."} or any(character in symbol for character in "/\\\x00"):
        raise ValueError("symbol must not contain a path separator or NUL")
    return symbol


def _validate_frame(frame: object, schema: Mapping[str, pl.DataType], name: str) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} reader must return a polars.DataFrame")
    missing = [column for column in schema if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
    for column, dtype in schema.items():
        if frame.schema[column] != dtype:
            raise ValueError(f"{name}[{column!r}] must have dtype {dtype}; received {frame.schema[column]}")
    return frame.select(list(schema))


def _within_symbol_window(
    frame: pl.DataFrame, *, symbol: str, start: datetime, end: datetime
) -> pl.DataFrame:
    """Defend the run boundary even when a caller injects a broad reader."""
    return frame.filter(
        (pl.col("symbol") == symbol)
        & (pl.col("ts") >= pl.lit(start))
        & (pl.col("ts") < pl.lit(end))
    )


def session_calendar_for_range(start: datetime | str, end: datetime | str) -> pl.DataFrame:
    """Generate the existing recurring-session calendar covering a UTC range.

    Hourly UTC probes extend one day on either side of the requested cut.  All
    built-in sessions are longer than one hour, so each possible occurrence is
    discovered through :func:`assign_sessions`; no new session mathematics is
    duplicated here.  ``materialize_profiles`` subsequently retains only fully
    completed half-open sessions.
    """
    start_utc, end_utc = _window(start, end)
    first_probe = start_utc.replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
    last_probe = end_utc.replace(minute=0, second=0, microsecond=0) + timedelta(days=1)
    probes: list[datetime] = []
    current = first_probe
    while current <= last_probe:
        probes.append(current)
        current += timedelta(hours=1)
    assigned = assign_sessions(pl.DataFrame({"ts": probes}, schema={"ts": UTC_DATETIME}))
    return assigned.select("session_name", "session_start", "session_end", "session_id").unique(
        maintain_order=True
    ).sort(["session_start", "session_end", "session_name", "session_id"])


def _coverage(symbol: str, start: datetime, end: datetime, liquidations: pl.DataFrame) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [symbol],
            "range_start": [start],
            "range_end": [end],
            # With archive-only inputs, an empty normalized liquidation cut is
            # explicitly an observation gap, never a synthetic zero-event feed.
            "availability": ["available" if liquidations.height else "missing"],
            "liquidation_rows": [liquidations.height],
        },
        schema=LIQUIDATION_COVERAGE_SCHEMA,
        strict=True,
    )


def _table_manifest(
    file_name: str,
    frame: pl.DataFrame,
    *,
    symbol: str,
    start: datetime,
    end: datetime,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "file": file_name,
        "rows": frame.height,
        "symbol": symbol,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "provenance": dict(provenance),
    }


def materialize_um_run(
    *,
    raw_root: str | Path,
    depth_root: str | Path,
    liquidation_root: str | Path,
    output: str | Path,
    symbol: str,
    start: datetime | str,
    end: datetime | str,
    session_calendar: pl.DataFrame | None = None,
    value_area_fraction: float = 0.70,
    raw_reader: Reader = read_raw_trades,
    depth_reader: Reader = read_um_depth,
    liquidation_reader: Reader = read_um_liquidations,
) -> UmMaterializationRun:
    """Write all Phase 0 UM flow/profile tables for one explicit immutable cut.

    ``raw_root``, ``depth_root``, and ``liquidation_root`` are independent
    explicit local roots.  Readers are injectable so callers can use equivalent
    archive stores without changing the pipeline.  No reader is allowed to add
    rows outside ``[start, end)`` or from another symbol.
    """
    symbol = _validate_symbol(symbol)
    start_utc, end_utc = _window(start, end)
    run_dir = Path(output)
    if run_dir.exists() and not run_dir.is_dir():
        raise ValueError("output must be a directory path")

    raw = _within_symbol_window(
        _validate_frame(raw_reader(raw_root, symbol, start_utc, end_utc), RAW_TRADE_SCHEMA, "raw trades"),
        symbol=symbol,
        start=start_utc,
        end=end_utc,
    )
    depth = _within_symbol_window(
        _validate_frame(depth_reader(depth_root, symbol, start_utc, end_utc), UM_DEPTH_SCHEMA, "UM depth"),
        symbol=symbol,
        start=start_utc,
        end=end_utc,
    )
    try:
        liquidations = _within_symbol_window(
            _validate_frame(
                liquidation_reader(liquidation_root, symbol, start_utc, end_utc),
                UM_LIQUIDATION_SCHEMA,
                "UM liquidations",
            ),
            symbol=symbol,
            start=start_utc,
            end=end_utc,
        )
    except FileNotFoundError:
        liquidations = pl.DataFrame(schema=UM_LIQUIDATION_SCHEMA)

    calendar = session_calendar_for_range(start_utc, end_utc) if session_calendar is None else session_calendar
    profiles: MaterializedProfiles = materialize_profiles(
        raw,
        symbol=symbol,
        start=start_utc,
        end=end_utc,
        session_calendar=calendar,
        value_area_fraction=value_area_fraction,
    )
    coverage = _coverage(symbol, start_utc, end_utc, liquidations)

    run_dir.mkdir(parents=True, exist_ok=True)
    tables: tuple[tuple[str, str, pl.DataFrame, Mapping[str, Any]], ...] = (
        ("normalized_trades", "normalized_trades.parquet", raw, {"dataset": "aggTrades", "root": str(raw_root)}),
        ("classified_trades", "classified_trades.parquet", profiles.classified_trades, {"dataset": "aggTrades", "root": str(raw_root), "transform": "flow.classify_trades"}),
        ("footprint_levels", "footprint_levels.parquet", profiles.footprint_levels, {"dataset": "aggTrades", "root": str(raw_root), "transform": "flow.aggregate_footprint_levels", "bar": "1m"}),
        ("session_metrics", "session_metrics.parquet", profiles.session_metrics, {"dataset": "aggTrades", "root": str(raw_root), "transform": "sessions + profile"}),
        ("profile_histogram", "profile_histogram.parquet", profiles.profile_histogram, {"dataset": "aggTrades", "root": str(raw_root), "transform": "profile.profile_histogram_from_trades"}),
        ("depth", "depth.parquet", depth, {"dataset": "bookDepth", "root": str(depth_root), "representation": "relative_percentage_levels"}),
        ("liquidation_coverage", "liquidation_coverage.parquet", coverage, {"dataset": "liquidationSnapshot", "root": str(liquidation_root), "representation": "availability_coverage"}),
    )
    table_manifest: dict[str, dict[str, Any]] = {}
    for name, file_name, frame, provenance in tables:
        frame.write_parquet(run_dir / file_name)
        table_manifest[name] = _table_manifest(
            file_name,
            frame,
            symbol=symbol,
            start=start_utc,
            end=end_utc,
            provenance=provenance,
        )

    manifest: dict[str, Any] = {
        "symbol": symbol,
        "start": start_utc.isoformat(),
        "end": end_utc.isoformat(),
        "range": "[start,end)",
        "tables": table_manifest,
        "depth": {
            "availability": "available" if depth.height else "missing",
            "rows": depth.height,
            "representation": "relative_percentage_levels",
        },
        "liquidation": {
            "availability": coverage.item(0, "availability"),
            "rows": liquidations.height,
            "coverage_file": "liquidation_coverage.parquet",
        },
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return UmMaterializationRun(run_dir=run_dir, manifest=manifest)


def _read_calendar(path: str | Path) -> pl.DataFrame:
    calendar_path = Path(path)
    if calendar_path.suffix.lower() != ".parquet":
        raise ValueError("--session-calendar must be a Parquet file with UTC session columns")
    try:
        return pl.read_parquet(calendar_path)
    except Exception as exc:
        raise ValueError(f"could not read session calendar {calendar_path}") from exc


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Materialize Phase 0 profile and flow tables from explicit UM roots.")
    parser.add_argument("--raw-root", required=True, help="Normalized aggTrades root")
    parser.add_argument("--depth-root", required=True, help="Normalized bookDepth root")
    parser.add_argument("--liquidation-root", required=True, help="Normalized liquidationSnapshot root")
    parser.add_argument("--output", required=True, help="Directory for this materialized run")
    parser.add_argument("--symbol", required=True, help="UM symbol, for example BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive ISO-8601 UTC timestamp")
    parser.add_argument("--end", required=True, help="Exclusive ISO-8601 UTC timestamp")
    parser.add_argument("--session-calendar", help="Optional explicit UTC Parquet calendar; default uses existing session definitions")
    parser.add_argument("--value-area-fraction", type=float, default=0.70)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    raw_reader: Reader = read_raw_trades,
    depth_reader: Reader = read_um_depth,
    liquidation_reader: Reader = read_um_liquidations,
) -> int:
    """Run the explicit local-only UM materialization command."""
    try:
        args = _argument_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        calendar = _read_calendar(args.session_calendar) if args.session_calendar else None
        result = materialize_um_run(
            raw_root=args.raw_root,
            depth_root=args.depth_root,
            liquidation_root=args.liquidation_root,
            output=args.output,
            symbol=args.symbol,
            start=args.start,
            end=args.end,
            session_calendar=calendar,
            value_area_fraction=args.value_area_fraction,
            raw_reader=raw_reader,
            depth_reader=depth_reader,
            liquidation_reader=liquidation_reader,
        )
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.manifest, sort_keys=True, separators=(",", ":")))
    return 0


__all__ = [
    "LIQUIDATION_COVERAGE_SCHEMA",
    "UmMaterializationRun",
    "materialize_um_run",
    "session_calendar_for_range",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
