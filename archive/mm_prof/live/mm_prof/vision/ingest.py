"""Idempotent Vision day/range ingestion (UM-first, CM fallback)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from datetime import date, timedelta
import json
from pathlib import Path
import sys
from typing import Any

import polars as pl

from .client import (
    DAILY_DATASETS,
    MONTHLY_DATASETS,
    VisionArchive,
    VisionArchiveStatus,
    fetch_archive,
)
from .parsers import PARSERS
from .storage import write_raw_partition
from .symbols import validate_symbol

Fetcher = Callable[..., VisionArchive]

DEFAULT_DATASETS: tuple[str, ...] = (
    "aggTrades",
    "bookDepth",
    "liquidationSnapshot",
    "metrics",
    "fundingRate",
)


def _date_key_for(dataset: str, day: date, archive: VisionArchive) -> str:
    if dataset in MONTHLY_DATASETS:
        return archive.month or f"{day.year:04d}-{day.month:02d}"
    return day.isoformat()


def ingest_day(
    symbol: str,
    day: date,
    output: Path,
    *,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    fetcher: Fetcher | None = None,
    verify_checksum: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Fetch, parse, and store every requested dataset for one calendar day.

    Funding is monthly: the month containing ``day`` is ingested (idempotent
    overwrite). Liquidation/metrics 404s are expected and recorded as MISSING.
    """
    clean = validate_symbol(symbol)
    request = fetcher or fetch_archive
    report: dict[str, Any] = {
        "symbol": clean,
        "day": day.isoformat(),
        "datasets": {},
    }
    failed = False
    funding_months_done: set[str] = set()

    for dataset in datasets:
        if dataset not in DAILY_DATASETS and dataset not in MONTHLY_DATASETS:
            report["datasets"][dataset] = {"status": "error", "error": "unknown dataset"}
            failed = True
            continue

        if dataset in MONTHLY_DATASETS:
            month = f"{day.year:04d}-{day.month:02d}"
            if month in funding_months_done:
                report["datasets"][dataset] = {
                    "status": "skipped",
                    "reason": "month already ingested this run",
                    "month": month,
                }
                continue
            funding_months_done.add(month)

        entry: dict[str, Any] = {"status": "available", "rows_parsed": 0, "rows_written": 0}
        report["datasets"][dataset] = entry

        try:
            kwargs: dict[str, Any] = {
                "symbol": clean,
                "dataset": dataset,
                "verify_checksum": verify_checksum,
            }
            if dataset in MONTHLY_DATASETS:
                kwargs["month"] = f"{day.year:04d}-{day.month:02d}"
            else:
                kwargs["day"] = day
            archive = request(**kwargs)
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = f"transport: {exc}"
            failed = True
            continue

        entry["url"] = archive.url
        entry["market"] = archive.market
        entry["archive_symbol"] = archive.symbol
        entry["status"] = archive.status.value
        if archive.checksum_ok is not None:
            entry["checksum_ok"] = archive.checksum_ok

        if archive.status == VisionArchiveStatus.MISSING:
            continue

        try:
            parser = PARSERS[dataset]
            frame = parser(archive.csv_bytes, archive.symbol, archive.market)
            if not isinstance(frame, pl.DataFrame):
                raise TypeError("parser did not return a Polars DataFrame")
            entry["rows_parsed"] = frame.height
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = f"parser: {exc}"
            failed = True
            continue

        try:
            date_key = _date_key_for(dataset, day, archive)
            summary = write_raw_partition(
                output,
                frame,
                market=archive.market,
                dataset=dataset,
                symbol=archive.symbol,
                date_key=date_key,
            )
            entry["rows_written"] = summary.rows_written
            entry["path"] = summary.path
        except Exception as exc:
            entry["status"] = "error"
            entry["error"] = f"storage: {exc}"
            failed = True

    return report, failed


def _day_has_trades(report: dict[str, Any]) -> bool:
    entry = report.get("datasets", {}).get("aggTrades", {})
    return entry.get("status") == "available" and int(entry.get("rows_written", 0) or 0) > 0


def ingest_range(
    symbol: str,
    start: date,
    end: date,
    output: Path,
    *,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    fetcher: Fetcher | None = None,
    verify_checksum: bool = True,
    min_available_days: int | None = None,
    extend_past_end: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Ingest inclusive ``[start, end]`` calendar days.

    If ``min_available_days`` is set, continue past ``end`` (when
    ``extend_past_end``) or count only days with successful aggTrades writes
    so callers can require ≥N available UTC days while skipping 404s.
    """
    if end < start:
        raise ValueError("end must be on or after start")
    reports: list[dict[str, Any]] = []
    any_failed = False
    available = 0
    day = start
    hard_end = end
    while day <= hard_end or (
        min_available_days is not None
        and extend_past_end
        and available < min_available_days
    ):
        if min_available_days is not None and available >= min_available_days and day > end:
            break
        report, failed = ingest_day(
            symbol,
            day,
            output,
            datasets=datasets,
            fetcher=fetcher,
            verify_checksum=verify_checksum,
        )
        reports.append(report)
        any_failed = any_failed or failed
        if _day_has_trades(report):
            available += 1
        day += timedelta(days=1)
        # Safety: do not run forever when extending
        if extend_past_end and (day - start).days > max(min_available_days or 0, 1) * 3:
            break
    return reports, any_failed


def _parse_day(value: str) -> date:
    return date.fromisoformat(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest Binance Vision futures archives into mm_prof.")
    parser.add_argument("--symbol", default="BTCUSDT", help="UM symbol (default BTCUSDT)")
    parser.add_argument("--start", required=True, help="UTC start day YYYY-MM-DD")
    parser.add_argument("--end", help="UTC end day YYYY-MM-DD (default: start)")
    parser.add_argument(
        "--output",
        default="data",
        help="Data root (default: data). Writes under raw/market=... hive layout.",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="Comma-separated dataset names",
    )
    parser.add_argument(
        "--no-checksum",
        action="store_true",
        help="Skip CHECKSUM verification",
    )
    parser.add_argument(
        "--min-available-days",
        type=int,
        default=None,
        help="Require at least N days with successful aggTrades writes (404s skipped).",
    )
    parser.add_argument(
        "--extend-past-end",
        action="store_true",
        help="If min-available-days not met by --end, keep ingesting subsequent days.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        start = _parse_day(args.start)
        end = _parse_day(args.end) if args.end else start
        symbol = validate_symbol(args.symbol)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    datasets = tuple(part.strip() for part in args.datasets.split(",") if part.strip())
    reports, failed = ingest_range(
        symbol,
        start,
        end,
        Path(args.output),
        datasets=datasets,
        verify_checksum=not args.no_checksum,
        min_available_days=args.min_available_days,
        extend_past_end=args.extend_past_end,
    )
    available = sum(1 for r in reports if _day_has_trades(r))
    print(
        json.dumps(
            {
                "available_aggtrades_days": available,
                "min_available_days": args.min_available_days,
                "reports": reports,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    if args.min_available_days is not None and available < args.min_available_days:
        print(
            f"error: only {available} available aggTrades days "
            f"(need {args.min_available_days})",
            file=sys.stderr,
        )
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
