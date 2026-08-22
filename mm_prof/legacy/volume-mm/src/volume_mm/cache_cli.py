"""Fetch and verify Binance Vision UM daily-trade archives without materializing trades.

The cache contains only immutable archive ZIPs and their Binance checksum sidecars.
No CSV member is opened by this module.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from .vision import (
    ArchiveDownload,
    ArchiveStatus,
    VisionArchiveClient,
    VisionError,
    checksum_url,
    daily_trades_url,
    sha256_file,
)

from .constants import MarketType

_CATALOG_SCHEMA_VERSION = 1


class CacheCliError(RuntimeError):
    """The requested source archive cache could not be safely cataloged."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch verified Binance Vision UM daily trade archives without materializing trades."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="directory for raw ZIP and CHECKSUM files")
    parser.add_argument("--catalog", required=True, type=Path, help="JSON catalog output path")
    parser.add_argument("--timeout", type=float, default=30.0, help="Vision request timeout in seconds (default: 30)")
    return parser


def _path_for_catalog(path: Path) -> str:
    """Use a project-relative cache location where possible, otherwise an absolute one."""

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _available_row(*, trading_date: date, archive_url: str, download: ArchiveDownload) -> dict[str, object]:
    """Build one catalog entry after independently checking cached file metadata."""

    path = download.path
    checksum = download.checksum_sha256
    if path is None or checksum is None or not download.checksum_verified:
        raise CacheCliError(f"archive for {trading_date.isoformat()} is available but lacks a verified checksum")

    archive_path = Path(path)
    checksum_path = archive_path.with_name(f"{archive_path.name}.CHECKSUM")
    if not archive_path.is_file() or not checksum_path.is_file():
        raise CacheCliError(f"verified archive cache is incomplete for {trading_date.isoformat()}")

    actual_checksum = sha256_file(archive_path)
    if actual_checksum != checksum:
        raise CacheCliError(f"cached archive checksum mismatch for {trading_date.isoformat()}")

    return {
        "trading_date": trading_date.isoformat(),
        "archive_url": archive_url,
        "checksum_url": checksum_url(archive_url),
        "availability": ArchiveStatus.AVAILABLE.value,
        "unavailable_reason": None,
        "archive_path": _path_for_catalog(archive_path),
        "checksum_path": _path_for_catalog(checksum_path),
        "sha256": checksum,
        "byte_size": archive_path.stat().st_size,
        "checksum_byte_size": checksum_path.stat().st_size,
        "checksum_verified": True,
        "downloaded": download.downloaded,
    }


def cache_daily_trade_archives(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_dir: str | Path,
    client: VisionArchiveClient | None = None,
) -> dict[str, object]:
    """Fetch an inclusive UM daily range and return its source-only archive catalog.

    A cached ZIP is accepted only alongside a Binance checksum and a matching local
    SHA-256.  Missing Vision dates are recorded as unavailable rather than invented
    as empty trading data.
    """

    if end_date < start_date:
        raise CacheCliError("end_date must not be before start_date")

    # Validate before downloading so an invalid symbol cannot leave a partial cache.
    daily_trades_url(symbol, start_date, market_type=MarketType.UM)
    archive_client = client if client is not None else VisionArchiveClient(archive_dir)
    archives: list[dict[str, object]] = []
    day = start_date
    while day <= end_date:
        archive_url = daily_trades_url(symbol, day, market_type=MarketType.UM)
        download = archive_client.fetch_daily_trades(symbol, day, market_type=MarketType.UM)
        if download.coverage.status is ArchiveStatus.AVAILABLE:
            archives.append(_available_row(trading_date=day, archive_url=archive_url, download=download))
        else:
            archives.append(
                {
                    "trading_date": day.isoformat(),
                    "archive_url": archive_url,
                    "checksum_url": checksum_url(archive_url),
                    "availability": ArchiveStatus.UNAVAILABLE.value,
                    "unavailable_reason": download.coverage.availability_reason,
                    "archive_path": None,
                    "checksum_path": None,
                    "sha256": None,
                    "byte_size": None,
                    "checksum_byte_size": None,
                    "checksum_verified": False,
                    "downloaded": False,
                }
            )
        day += timedelta(days=1)

    return {
        "schema_version": _CATALOG_SCHEMA_VERSION,
        "market": MarketType.UM.value,
        "symbol": symbol,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "archives": archives,
    }


def _write_catalog(path: Path, catalog: dict[str, object]) -> None:
    """Atomically publish a complete catalog after all requested dates are checked."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(catalog, temporary, sort_keys=True)
            temporary.write("\n")
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Fetch raw archives, write their catalog, and print the exact catalog JSON."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.timeout <= 0:
            raise CacheCliError("timeout must be greater than zero")
        client = VisionArchiveClient(arguments.archive_dir, timeout=arguments.timeout)
        catalog = cache_daily_trade_archives(
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
            archive_dir=arguments.archive_dir,
            client=client,
        )
        _write_catalog(arguments.catalog, catalog)
    except (CacheCliError, ValueError, VisionError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(catalog, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
