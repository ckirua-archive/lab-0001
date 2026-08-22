"""Command-line entry point for recorded Binance Vision trade materialization."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .real_data import RealDataRunConfig, RealDataRunError, run_vision_trade_materialization


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download verified Binance Vision daily trades and materialize normalized DuckDB rows."
    )
    parser.add_argument("--symbol", required=True, help="Binance symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--data-dir", required=True, type=Path, help="local Vision archive cache directory")
    parser.add_argument("--duckdb", required=True, type=Path, help="DuckDB database to materialize")
    parser.add_argument(
        "--market",
        choices=("um", "cm"),
        default="um",
        help="Binance futures product family (default: um; CM is used only when explicitly selected)",
    )
    parser.add_argument("--manifest", type=Path, help="JSON manifest path (default: <duckdb>.manifest.json)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one materialization and print its recorded manifest JSON."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    config = RealDataRunConfig(
        market=arguments.market,
        symbol=arguments.symbol,
        start_date=arguments.start_date,
        end_date=arguments.end_date,
        data_dir=arguments.data_dir,
        duckdb_path=arguments.duckdb,
        manifest_path=arguments.manifest,
    )
    try:
        run = run_vision_trade_materialization(config)
    except RealDataRunError as error:
        parser.error(str(error))
    print(run.manifest_path.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
