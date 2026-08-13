"""Explicit command-line ingestion for Binance aggregate trades."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import polars as pl


Fetcher = Callable[[str, datetime, datetime], pl.DataFrame]
Writer = Callable[[Path, pl.DataFrame], Any]


def _default_fetcher(symbol: str, start: datetime, end: datetime) -> pl.DataFrame:
    """Load the downloader lazily so importing this CLI has no network effect."""
    from .binance import fetch_aggregate_trades

    return fetch_aggregate_trades(symbol, start, end)


def _default_writer(output: Path, trades: pl.DataFrame) -> Any:
    """Load storage lazily so importing this CLI does not create a dataset."""
    from .storage import write_raw_trades

    return write_raw_trades(output, trades)


def _parse_instant(value: str) -> datetime:
    """Parse one timezone-aware ISO-8601 instant and normalize it to UTC."""
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    if "T" not in normalized and "t" not in normalized:
        raise ValueError("must be an ISO-8601 date-time instant")
    try:
        instant = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("must be an ISO-8601 date-time instant") from exc
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("must include a timezone offset or Z suffix")
    return instant.astimezone(timezone.utc)


def _json_summary(value: Any) -> dict[str, Any]:
    """Convert the storage result into an object safe to emit as JSON."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    elif hasattr(value, "to_dict"):
        value = value.to_dict()

    if not isinstance(value, Mapping):
        raise TypeError("storage writer returned a non-summary result")

    summary = dict(value)
    try:
        json.dumps(summary)
    except (TypeError, ValueError) as exc:
        raise TypeError("storage writer returned a non-JSON summary") from exc
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and store Binance aggregate trades.")
    parser.add_argument("--symbol", required=True, help="Binance symbol, for example BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive timezone-aware ISO-8601 instant")
    parser.add_argument("--end", required=True, help="Exclusive timezone-aware ISO-8601 instant")
    parser.add_argument("--output", required=True, help="Existing or new raw-trade dataset directory")
    return parser


def main(
    argv: Sequence[str] | None = None,
    fetcher: Fetcher = _default_fetcher,
    writer: Writer = _default_writer,
) -> int:
    """Run an explicit bounded ingestion request and return a process status."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)

    if not args.symbol.strip():
        print("error: --symbol must not be empty", file=sys.stderr)
        return 2

    try:
        start = _parse_instant(args.start)
        end = _parse_instant(args.end)
    except ValueError as exc:
        print(f"error: invalid time range: {exc}", file=sys.stderr)
        return 2
    if start >= end:
        print("error: --start must be earlier than --end", file=sys.stderr)
        return 2

    output = Path(args.output)
    try:
        trades = fetcher(args.symbol, start, end)
    except Exception as exc:
        print(f"error: download failed: {exc}", file=sys.stderr)
        return 1

    try:
        summary = _json_summary(writer(output, trades))
    except Exception as exc:
        print(f"error: storage failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
