"""Command-line ingestion for Binance Vision USDⓈ-M daily archives."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import date
import json
from pathlib import Path
import re
import sys
from typing import Any

import polars as pl

from .um_vision import (
    UmVisionArchive,
    UmVisionArchiveStatus,
    build_um_daily_url,
    fetch_um_daily_archive,
)


_DATASETS = ("aggTrades", "bookDepth", "liquidationSnapshot")
_SYMBOL_RE = re.compile(r"[A-Z0-9]+\Z")
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")

Fetcher = Callable[[str, date, str], UmVisionArchive]
Parser = Callable[[bytes | str, str], pl.DataFrame]
Writer = Callable[[Path, pl.DataFrame], Any]


def _default_fetcher(symbol: str, day: date, dataset: str) -> UmVisionArchive:
    """Fetch one UM archive without making import-time network requests."""
    return fetch_um_daily_archive(symbol, day, dataset)  # type: ignore[arg-type]


def _default_parsers() -> Mapping[str, Parser]:
    from .um_parsers import (
        parse_um_aggregate_trades,
        parse_um_book_depth,
        parse_um_liquidation_snapshot,
    )

    return {
        "aggTrades": parse_um_aggregate_trades,
        "bookDepth": parse_um_book_depth,
        "liquidationSnapshot": parse_um_liquidation_snapshot,
    }


def _default_writers() -> Mapping[str, Writer]:
    from .storage import write_raw_trades
    from .um_storage import write_um_depth, write_um_liquidations

    return {
        "aggTrades": write_raw_trades,
        "bookDepth": write_um_depth,
        "liquidationSnapshot": write_um_liquidations,
    }


def _parse_day(value: str) -> date:
    if not _DAY_RE.fullmatch(value):
        raise ValueError("--day must be an ISO calendar date in YYYY-MM-DD form")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("--day must be an ISO calendar date in YYYY-MM-DD form") from exc


def _archive_status(archive: object) -> str:
    status = getattr(archive, "status", None)
    value = getattr(status, "value", status)
    if value not in (UmVisionArchiveStatus.AVAILABLE.value, UmVisionArchiveStatus.MISSING.value):
        raise TypeError("fetcher returned an archive with an invalid status")
    return value


def _rows_written(summary: Any) -> int:
    if is_dataclass(summary) and not isinstance(summary, type):
        summary = asdict(summary)
    elif hasattr(summary, "to_dict"):
        summary = summary.to_dict()

    if isinstance(summary, Mapping):
        value = summary.get("rows_written")
    else:
        value = getattr(summary, "rows_written", None)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError("storage writer returned no non-negative integer rows_written")
    return value


def ingest_um_day(
    symbol: str,
    day: date,
    output: Path,
    *,
    fetcher: Fetcher = _default_fetcher,
    parsers: Mapping[str, Parser] | None = None,
    writers: Mapping[str, Writer] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Fetch, normalize, and persist every UM archive for one symbol-day.

    The returned report is complete even when an individual archive cannot be
    fetched, parsed, or stored. Its Boolean result is true only when a
    transport, parser, or storage error occurred; a Binance Vision 404 is an
    expected missing archive, including for liquidation snapshots.
    """
    parser_by_dataset = _default_parsers() if parsers is None else parsers
    writer_by_dataset = _default_writers() if writers is None else writers
    datasets: dict[str, dict[str, Any]] = {}
    failed = False

    for dataset in _DATASETS:
        report: dict[str, Any] = {
            "status": "available",
            "rows_parsed": 0,
            "rows_written": 0,
            "url": build_um_daily_url(symbol, day, dataset),
        }
        datasets[dataset] = report

        try:
            archive = fetcher(symbol, day, dataset)
            archive_url = getattr(archive, "url", None)
            if isinstance(archive_url, str) and archive_url:
                report["url"] = archive_url
            status = _archive_status(archive)
        except Exception as exc:
            report["error"] = f"transport: {exc}"
            failed = True
            continue

        report["status"] = status
        if status == UmVisionArchiveStatus.MISSING.value:
            continue

        try:
            payload = getattr(archive, "csv_bytes", None)
            if not isinstance(payload, (bytes, str)):
                raise TypeError("available archive has no CSV payload")
            parser = parser_by_dataset[dataset]
            frame = parser(payload, symbol)
            if not isinstance(frame, pl.DataFrame):
                raise TypeError("parser did not return a Polars DataFrame")
            report["rows_parsed"] = frame.height
        except Exception as exc:
            report["error"] = f"parser: {exc}"
            failed = True
            continue

        try:
            writer = writer_by_dataset[dataset]
            report["rows_written"] = _rows_written(writer(output, frame))
        except Exception as exc:
            report["error"] = f"storage: {exc}"
            failed = True

    return {"symbol": symbol, "day": day.isoformat(), "datasets": datasets}, failed


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and store Binance Vision UM daily archives.")
    parser.add_argument("--symbol", required=True, help="UM symbol, for example BTCUSDT")
    parser.add_argument("--day", required=True, help="UTC calendar day in YYYY-MM-DD form")
    parser.add_argument("--output", required=True, help="Raw and UM dataset directory")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    fetcher: Fetcher = _default_fetcher,
    parsers: Mapping[str, Parser] | None = None,
    writers: Mapping[str, Writer] | None = None,
) -> int:
    """Run the explicit UM daily ingestion command and return its exit code."""
    try:
        args = _argument_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)

    if not _SYMBOL_RE.fullmatch(args.symbol):
        print("error: --symbol must contain only uppercase ASCII letters and digits", file=sys.stderr)
        return 2
    try:
        day = _parse_day(args.day)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report, failed = ingest_um_day(
        args.symbol,
        day,
        Path(args.output),
        fetcher=fetcher,
        parsers=parsers,
        writers=writers,
    )
    print(json.dumps(report, separators=(",", ":"), sort_keys=True))
    if failed:
        failed_datasets = ", ".join(
            name for name, status in report["datasets"].items() if "error" in status
        )
        print(f"error: UM ingestion failed for {failed_datasets}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
