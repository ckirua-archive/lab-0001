"""Command-line ingestion for explicit Binance Vision UM UTC date ranges."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys
from typing import Any

from .um_ingest import Fetcher, Parser, Writer, _SYMBOL_RE, ingest_um_day


_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_REQUIRED_DATASETS = ("aggTrades", "bookDepth")
DayReport = dict[str, Any]
DayIngester = Callable[[str, date, Path], tuple[DayReport, bool]]


def parse_utc_day(value: str, option: str) -> date:
    """Parse an explicit UTC calendar day supplied by a range option."""
    if not _DAY_RE.fullmatch(value):
        raise ValueError(f"{option} must be an ISO calendar date in YYYY-MM-DD form")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{option} must be an ISO calendar date in YYYY-MM-DD form") from exc


def iter_utc_days(start_day: date, end_day: date) -> Iterator[date]:
    """Yield every UTC calendar day in the inclusive validated range."""
    if start_day > end_day:
        raise ValueError("--start-day must not be after --end-day")

    current = start_day
    while current <= end_day:
        yield current
        current += timedelta(days=1)


def _required_data_unavailable(report: Mapping[str, Any]) -> bool:
    datasets = report.get("datasets")
    if not isinstance(datasets, Mapping):
        return True
    return any(
        not isinstance(datasets.get(dataset), Mapping)
        or datasets[dataset].get("status") != "available"
        for dataset in _REQUIRED_DATASETS
    )


def _default_day_ingester(
    fetcher: Fetcher,
    parsers: Mapping[str, Parser] | None,
    writers: Mapping[str, Writer] | None,
) -> DayIngester:
    def run(symbol: str, day: date, output: Path) -> tuple[DayReport, bool]:
        return ingest_um_day(
            symbol,
            day,
            output,
            fetcher=fetcher,
            parsers=parsers,
            writers=writers,
        )

    return run


def ingest_um_range(
    symbol: str,
    start_day: date,
    end_day: date,
    output: Path,
    *,
    ingest_day: DayIngester | None = None,
    fetcher: Fetcher | None = None,
    parsers: Mapping[str, Parser] | None = None,
    writers: Mapping[str, Writer] | None = None,
) -> tuple[list[DayReport], bool]:
    """Ingest one inclusive UTC range and return chronological daily reports.

    Missing liquidation snapshots remain an expected observation gap. Aggregate
    trades and book-depth archives are required, so their absence marks the
    overall range as failed after every requested day has been attempted.
    """
    if ingest_day is None:
        if fetcher is None:
            from .um_ingest import _default_fetcher

            fetcher = _default_fetcher
        ingest_day = _default_day_ingester(fetcher, parsers, writers)

    reports: list[DayReport] = []
    failed = False
    for day in iter_utc_days(start_day, end_day):
        report, day_failed = ingest_day(symbol, day, output)
        reports.append(report)
        failed = failed or day_failed or _required_data_unavailable(report)

    return reports, failed


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Binance Vision UM archives for a UTC date range.")
    parser.add_argument("--symbol", required=True, help="UM symbol, for example BTCUSDT")
    parser.add_argument("--start-day", required=True, help="First UTC calendar day in YYYY-MM-DD form")
    parser.add_argument("--end-day", required=True, help="Last UTC calendar day in YYYY-MM-DD form")
    parser.add_argument("--output", required=True, help="Raw and UM dataset directory")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    ingest_day: DayIngester | None = None,
    fetcher: Fetcher | None = None,
    parsers: Mapping[str, Parser] | None = None,
    writers: Mapping[str, Writer] | None = None,
) -> int:
    """Run the explicit UM range-ingestion command and return its exit code."""
    try:
        args = _argument_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)

    if not _SYMBOL_RE.fullmatch(args.symbol):
        print("error: --symbol must contain only uppercase ASCII letters and digits", file=sys.stderr)
        return 2
    try:
        start_day = parse_utc_day(args.start_day, "--start-day")
        end_day = parse_utc_day(args.end_day, "--end-day")
        reports, failed = ingest_um_range(
            args.symbol,
            start_day,
            end_day,
            Path(args.output),
            ingest_day=ingest_day,
            fetcher=fetcher,
            parsers=parsers,
            writers=writers,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(reports, separators=(",", ":"), sort_keys=True))
    if failed:
        print("error: UM range ingestion failed for required archive data", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
