"""Reduce verified cached UM trades into durable, source-auditable footprints.

This command reads daily Binance Vision trade ZIPs directly.  It never reads
minute bars and it requires every day in the requested inclusive range to have
a verified archive and checksum sidecar.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import date
from math import isfinite
from pathlib import Path

import duckdb

from .footprint_store import (
    FootprintGrid,
    FootprintStoreConfig,
    FootprintStoreError,
    FootprintStoreRun,
    reduce_verified_um_footprints,
)
from .manifest_cli import ManifestCliError, build_source_manifest

# These are deliberately not minute bars.  The clock grid and activity grid are
# both materialized from the same complete trade stream, rather than treating a
# pre-aggregated minute-bar store as a footprint source.
DEFAULT_TIME_BAR_MS = 300_000
DEFAULT_TICK_BAR_TRADES = 10_000
DEFAULT_IMBALANCE_RATIO = 3.0
DEFAULT_MINIMUM_STACK_LENGTH = 3


class FootprintCliError(RuntimeError):
    """The requested footprint reduction cannot be safely completed."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a finite number") from error
    if not isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _imbalance_ratio(value: str) -> float:
    parsed = _finite_float(value)
    if parsed < 1.0:
        raise argparse.ArgumentTypeError("must be at least one")
    return parsed


def _project_local_path(value: Path, *, label: str) -> Path:
    """Resolve ``value`` and reject a database or cache outside this project."""

    root = Path.cwd().resolve()
    path = value.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise FootprintCliError(f"{label} must be project-local: {value}") from error
    return path


def predeclared_grids(*, tick_size: float, time_bar_ms: int, tick_bar_trades: int) -> tuple[FootprintGrid, FootprintGrid]:
    """Build the explicit clock and trade-count grids for one reducer run."""

    return (
        FootprintGrid(f"time-{time_bar_ms}ms", "time", time_bar_ms, tick_size),
        FootprintGrid(f"tick-{tick_bar_trades}-trades", "tick_count", tick_bar_trades, tick_size),
    )


def discover_verified_trade_manifest(
    archive_dir: str | Path,
    *,
    symbol: str,
    start_date: date,
    end_date: date,
) -> dict[str, object]:
    """Discover exactly the requested checksum-verified UM daily archives."""

    try:
        manifest = build_source_manifest(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            archive_dir=archive_dir,
        )
    except ManifestCliError as error:
        raise FootprintCliError(str(error)) from error
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise FootprintCliError("verified source manifest contains no archives")
    return manifest


def _scalar(connection: duckdb.DuckDBPyConnection, query: str, parameters: list[object]) -> object:
    row = connection.execute(query, parameters).fetchone()
    if row is None:
        raise FootprintCliError("committed footprint run could not be read back")
    return row[0]


def _committed_summary(
    database_path: Path,
    run: FootprintStoreRun,
    *,
    grids: Sequence[FootprintGrid],
) -> dict[str, object]:
    """Read back and validate the committed archive-to-bar-to-cell accounting."""

    expected_grid_count = len(grids)
    with duckdb.connect(str(database_path), read_only=True) as connection:
        run_row = connection.execute(
            """SELECT symbol, imbalance_ratio, minimum_stack_length
               FROM footprint_runs WHERE source_run_id = ?""",
            [run.source_run_id],
        ).fetchone()
        if run_row is None or run_row[0] != run.symbol:
            raise FootprintCliError("committed footprint run identity does not match reducer result")
        archive_count = int(_scalar(
            connection,
            "SELECT count(*) FROM footprint_source_manifest WHERE source_run_id = ?",
            [run.source_run_id],
        ))
        definition_count = int(_scalar(
            connection,
            "SELECT count(*) FROM footprint_bar_definitions WHERE source_run_id = ? AND symbol = ?",
            [run.source_run_id, run.symbol],
        ))
        bar_count = int(_scalar(
            connection,
            "SELECT count(*) FROM footprint_bars WHERE source_run_id = ? AND symbol = ?",
            [run.source_run_id, run.symbol],
        ))
        cell_count = int(_scalar(
            connection,
            "SELECT count(*) FROM footprint_cells WHERE source_run_id = ? AND symbol = ?",
            [run.source_run_id, run.symbol],
        ))
        grid_reconciliation = connection.execute("""
            WITH raw AS (
                SELECT bar_definition_id, count(*) AS source_rows,
                       coalesce(sum(raw_trade_count), 0) AS raw_trade_count,
                       coalesce(sum(cell_trade_count), 0) AS source_cell_trade_count,
                       coalesce(sum(raw_base_volume), 0.0) AS raw_base_volume,
                       coalesce(sum(cell_base_volume), 0.0) AS source_cell_base_volume
                FROM footprint_source_reconciliation
                WHERE source_run_id = ? AND symbol = ?
                GROUP BY bar_definition_id
            ), bars AS (
                SELECT bar_definition_id, coalesce(sum(trade_count), 0) AS bar_trade_count,
                       coalesce(sum(base_volume), 0.0) AS bar_base_volume
                FROM footprint_bars
                WHERE source_run_id = ? AND symbol = ?
                GROUP BY bar_definition_id
            ), cells AS (
                SELECT bar_definition_id,
                       coalesce(sum(buy_trade_count + sell_trade_count), 0) AS cell_trade_count,
                       coalesce(sum(buy_base_volume + sell_base_volume), 0.0) AS cell_base_volume
                FROM footprint_cells
                WHERE source_run_id = ? AND symbol = ?
                GROUP BY bar_definition_id
            )
            SELECT d.bar_definition_id, r.source_rows, r.raw_trade_count,
                   r.source_cell_trade_count, b.bar_trade_count, c.cell_trade_count,
                   r.raw_base_volume, r.source_cell_base_volume, b.bar_base_volume,
                   c.cell_base_volume
            FROM footprint_bar_definitions d
            LEFT JOIN raw r USING (bar_definition_id)
            LEFT JOIN bars b USING (bar_definition_id)
            LEFT JOIN cells c USING (bar_definition_id)
            WHERE d.source_run_id = ? AND d.symbol = ?
            ORDER BY d.bar_definition_id
        """, [
            run.source_run_id, run.symbol,
            run.source_run_id, run.symbol,
            run.source_run_id, run.symbol,
            run.source_run_id, run.symbol,
        ]).fetchall()

    if archive_count != run.source_count:
        raise FootprintCliError("committed archive count does not match reducer result")
    if definition_count != expected_grid_count:
        raise FootprintCliError("committed bar-definition count does not match declared grid")
    if len(grid_reconciliation) != expected_grid_count:
        raise FootprintCliError("committed source reconciliation does not cover every archive and grid")
    for (
        definition_id, source_rows, raw_trade_count, source_cell_trade_count,
        bar_trade_count, cell_trade_count, raw_base_volume, source_cell_base_volume,
        bar_base_volume, cell_base_volume,
    ) in grid_reconciliation:
        if source_rows is None or int(source_rows) != archive_count:
            raise FootprintCliError(
                f"{definition_id}: committed source reconciliation does not cover every archive"
            )
        counted_trades = (
            int(raw_trade_count), int(source_cell_trade_count),
            int(bar_trade_count), int(cell_trade_count),
        )
        if any(count != run.trade_count for count in counted_trades):
            raise FootprintCliError(
                f"{definition_id}: committed archive, bar, and cell trade counts do not reconcile"
            )
        counted_volumes = (
            raw_base_volume, source_cell_base_volume, bar_base_volume, cell_base_volume,
        )
        if any(volume != raw_base_volume for volume in counted_volumes[1:]):
            raise FootprintCliError(
                f"{definition_id}: committed archive, bar, and cell base volumes do not reconcile"
            )

    raw_trade_count = sum(int(row[2]) for row in grid_reconciliation)
    bar_trade_count = sum(int(row[4]) for row in grid_reconciliation)
    cell_trade_count = sum(int(row[5]) for row in grid_reconciliation)
    raw_base_volume = sum((row[6] for row in grid_reconciliation), start=0)
    bar_base_volume = sum((row[8] for row in grid_reconciliation), start=0)
    cell_base_volume = sum((row[9] for row in grid_reconciliation), start=0)
    reconciliation_count = sum(int(row[1]) for row in grid_reconciliation)
    base_volume_per_grid = float(grid_reconciliation[0][6])

    return {
        "status": "completed",
        "source_run_id": run.source_run_id,
        "symbol": run.symbol,
        "database_path": str(database_path.relative_to(Path.cwd().resolve())),
        "archive_count": archive_count,
        "grid_count": expected_grid_count,
        "bar_count": int(bar_count),
        "cell_count": int(cell_count),
        "reconciliation": {
            "source_grid_rows": reconciliation_count,
            "trade_count_per_grid": run.trade_count,
            "base_volume_per_grid": base_volume_per_grid,
            "bar_trade_count": int(bar_trade_count),
            "cell_trade_count": int(cell_trade_count),
            "archive_trade_count": int(raw_trade_count),
            "bar_base_volume": float(bar_base_volume),
            "cell_base_volume": float(cell_base_volume),
            "archive_base_volume": float(raw_base_volume),
        },
        "grids": [
            {
                "definition_id": grid.definition_id,
                "kind": grid.kind,
                "size": grid.size,
                "tick_size": grid.tick_size,
            }
            for grid in grids
        ],
        "imbalance_ratio": float(run_row[1]),
        "minimum_stack_length": int(run_row[2]),
    }


def run_footprint_reduction(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_dir: str | Path,
    database_path: str | Path,
    source_run_id: str,
    tick_size: float,
    time_bar_ms: int = DEFAULT_TIME_BAR_MS,
    tick_bar_trades: int = DEFAULT_TICK_BAR_TRADES,
    imbalance_ratio: float = DEFAULT_IMBALANCE_RATIO,
    minimum_stack_length: int = DEFAULT_MINIMUM_STACK_LENGTH,
) -> dict[str, object]:
    """Discover, reduce, and read back one complete verified footprint run."""

    if end_date < start_date:
        raise FootprintCliError("end_date must not be before start_date")
    archive_path = _project_local_path(Path(archive_dir), label="archive directory")
    output_path = _project_local_path(Path(database_path), label="DuckDB path")
    if not archive_path.is_dir():
        raise FootprintCliError(f"archive directory does not exist: {archive_path}")
    manifest = discover_verified_trade_manifest(
        archive_path, symbol=symbol, start_date=start_date, end_date=end_date
    )
    grids = predeclared_grids(
        tick_size=tick_size,
        time_bar_ms=time_bar_ms,
        tick_bar_trades=tick_bar_trades,
    )
    run = reduce_verified_um_footprints(
        FootprintStoreConfig(
            source_manifest=manifest,
            database_path=output_path,
            source_run_id=source_run_id,
            grids=grids,
            imbalance_ratio=imbalance_ratio,
            minimum_stack_length=minimum_stack_length,
        )
    )
    return _committed_summary(output_path, run, grids=grids)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reduce complete verified cached Binance Vision UM trades directly into footprint cells."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="project-local directory holding daily ZIP and CHECKSUM files")
    parser.add_argument("--duckdb", required=True, type=Path, help="project-local DuckDB output path")
    parser.add_argument("--run-id", required=True, help="immutable footprint source-run identifier")
    parser.add_argument("--tick-size", required=True, type=_positive_float, help="explicit price-cell increment; never inferred")
    parser.add_argument("--time-bar-ms", type=_positive_integer, default=DEFAULT_TIME_BAR_MS, help=f"epoch-aligned time-bar width (default: {DEFAULT_TIME_BAR_MS})")
    parser.add_argument("--tick-bar-trades", type=_positive_integer, default=DEFAULT_TICK_BAR_TRADES, help=f"chronological tick-count bar size (default: {DEFAULT_TICK_BAR_TRADES})")
    parser.add_argument("--imbalance-ratio", type=_imbalance_ratio, default=DEFAULT_IMBALANCE_RATIO, help=f"per-cell imbalance ratio (default: {DEFAULT_IMBALANCE_RATIO:g})")
    parser.add_argument("--minimum-stack-length", type=_positive_integer, default=DEFAULT_MINIMUM_STACK_LENGTH, help=f"minimum consecutive imbalances in a stack (default: {DEFAULT_MINIMUM_STACK_LENGTH})")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a complete footprint reduction and emit its verified committed summary."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        summary = run_footprint_reduction(
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
            archive_dir=arguments.archive_dir,
            database_path=arguments.duckdb,
            source_run_id=arguments.run_id,
            tick_size=arguments.tick_size,
            time_bar_ms=arguments.time_bar_ms,
            tick_bar_trades=arguments.tick_bar_trades,
            imbalance_ratio=arguments.imbalance_ratio,
            minimum_stack_length=arguments.minimum_stack_length,
        )
    except (FootprintCliError, FootprintStoreError, ValueError, OSError, duckdb.Error) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_IMBALANCE_RATIO",
    "DEFAULT_MINIMUM_STACK_LENGTH",
    "DEFAULT_TICK_BAR_TRADES",
    "DEFAULT_TIME_BAR_MS",
    "FootprintCliError",
    "discover_verified_trade_manifest",
    "main",
    "predeclared_grids",
    "run_footprint_reduction",
]
