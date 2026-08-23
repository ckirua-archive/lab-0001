"""Create auditable minute bars directly from cached Binance Vision UM trades."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb

from .constants import MarketType
from .research_bars import (
    ResearchBarArchiveRunConfig,
    VisionTradeArchive,
    reduce_vision_archives_to_research_bars,
)
from .vision import daily_trades_url, parse_checksum_sidecar, sha256_file


class BarCliError(RuntimeError):
    """The requested cached archive reduction cannot be run safely."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _project_local_path(value: Path, *, label: str) -> Path:
    """Resolve ``value`` and reject paths outside the current project root."""

    root = Path.cwd().resolve()
    path = value.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise BarCliError(f"{label} must be project-local: {value}") from error
    return path


def discover_trade_archives(
    archive_dir: str | Path,
    *,
    symbol: str,
    start_date: date,
    end_date: date,
) -> tuple[VisionTradeArchive, ...]:
    """Return every verified daily UM trade archive in an inclusive UTC range."""

    if end_date < start_date:
        raise BarCliError("end_date must not be before start_date")

    cache = Path(archive_dir)
    if not cache.is_dir():
        raise BarCliError(f"archive directory does not exist: {cache}")

    archives: list[VisionTradeArchive] = []
    day = start_date
    while day <= end_date:
        archive_url = daily_trades_url(symbol, day, market_type=MarketType.UM)
        archive_path = cache / archive_url.rsplit("/", maxsplit=1)[-1]
        if not archive_path.is_file():
            raise BarCliError(f"missing archive for {day.isoformat()}: {archive_path}")

        checksum_path = archive_path.with_name(f"{archive_path.name}.CHECKSUM")
        if not checksum_path.is_file():
            raise BarCliError(f"missing checksum for {day.isoformat()}: {checksum_path}")
        try:
            expected_checksum = parse_checksum_sidecar(
                checksum_path.read_text(encoding="utf-8"), archive_name=archive_path.name
            )
        except Exception as error:
            raise BarCliError(f"invalid checksum for {day.isoformat()}: {checksum_path}") from error

        actual_checksum = sha256_file(archive_path)
        if actual_checksum != expected_checksum:
            raise BarCliError(f"checksum mismatch for {day.isoformat()}: {archive_path}")

        archives.append(
            VisionTradeArchive(
                path=archive_path,
                archive_url=archive_url,
                checksum_sha256=expected_checksum,
                trading_date=day,
            )
        )
        day += timedelta(days=1)
    return tuple(archives)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reduce verified cached Binance Vision UM trade archives to minute bars."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="directory holding cached daily UM trade ZIPs")
    parser.add_argument("--duckdb", required=True, type=Path, help="project-local DuckDB output path")
    parser.add_argument("--run-id", required=True, help="stable identifier for this reduction")
    return parser


def _manifest_row_count(duckdb_path: Path, run_id: str) -> int:
    with duckdb.connect(str(duckdb_path), read_only=True) as connection:
        return int(
            connection.execute(
                "SELECT count(*) FROM research_bar_archive_manifest WHERE run_id = ?", [run_id]
            ).fetchone()[0]
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one direct archive reduction and print its deterministic JSON summary."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        archive_dir = _project_local_path(arguments.archive_dir, label="archive directory")
        duckdb_path = _project_local_path(arguments.duckdb, label="DuckDB path")
        archives = discover_trade_archives(
            archive_dir,
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
        )
        duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        run = reduce_vision_archives_to_research_bars(
            ResearchBarArchiveRunConfig(
                duckdb_path=duckdb_path,
                run_id=arguments.run_id,
                market=MarketType.UM,
                symbol=arguments.symbol,
                archives=archives,
            )
        )
        summary = {
            "run_id": run.run_id,
            "archive_count": len(archives),
            "trade_count": run.trade_count,
            "bar_count": run.bar_count,
            "total_volume": run.total_volume,
            "duckdb_path": str(duckdb_path.relative_to(Path.cwd().resolve())),
            "manifest_row_count": _manifest_row_count(duckdb_path, run.run_id),
        }
    except (BarCliError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
