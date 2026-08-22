"""Cache and catalog verified Binance Vision UM ancillary daily archives.

``bookDepth`` remains sampled aggregate depth; this command does not parse it as
order-book levels.  ``liquidationSnapshot`` remains a source archive of liquidation
orders.  A missing Vision archive is cataloged as unavailable, never as an empty
or zero-valued data set.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from .constants import MarketType
from .vision import (
    ArchiveDownload,
    ArchiveStatus,
    VisionArchiveClient,
    VisionError,
    checksum_url,
    daily_book_depth_url,
    daily_liquidation_snapshot_url,
    sha256_file,
)

_CATALOG_SCHEMA = "binance_vision_um_ancillary_archive_catalog"
_CATALOG_SCHEMA_VERSION = 1
_BOOK_DEPTH = "bookDepth"
_LIQUIDATION_SNAPSHOT = "liquidationSnapshot"
_OI_FUNDING = "openInterestFunding"


class AncillaryCacheCliError(RuntimeError):
    """The requested ancillary Vision archive cache cannot be safely cataloged."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and verify Binance Vision UM daily book-depth and liquidation archives."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="directory for raw ZIP and CHECKSUM files")
    parser.add_argument("--catalog", required=True, type=Path, help="JSON catalog output path")
    parser.add_argument("--timeout", type=float, default=30.0, help="Vision request timeout in seconds (default: 30)")
    return parser


def _path_for_catalog(path: Path) -> str:
    """Use a project-relative cache location where possible, otherwise absolute."""

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _available_row(*, trading_date: date, archive_url: str, download: ArchiveDownload) -> dict[str, object]:
    """Build a row only after independently rechecking local checksum evidence."""

    path = download.path
    checksum = download.checksum_sha256
    if path is None or checksum is None or not download.checksum_verified:
        raise AncillaryCacheCliError(
            f"archive for {trading_date.isoformat()} is available but lacks a verified checksum"
        )

    archive_path = Path(path)
    checksum_path = archive_path.with_name(f"{archive_path.name}.CHECKSUM")
    if not archive_path.is_file() or not checksum_path.is_file():
        raise AncillaryCacheCliError(f"verified archive cache is incomplete for {trading_date.isoformat()}")
    if sha256_file(archive_path) != checksum:
        raise AncillaryCacheCliError(f"cached archive checksum mismatch for {trading_date.isoformat()}")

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


def _unavailable_row(*, trading_date: date, archive_url: str, download: ArchiveDownload) -> dict[str, object]:
    """Record a missing source without manufacturing an empty archive."""

    return {
        "trading_date": trading_date.isoformat(),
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


def _cache_family(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_url_for_day: Callable[[str, date], str],
    fetch: Callable[[str, date], ArchiveDownload],
) -> list[dict[str, object]]:
    """Fetch one daily archive family over a complete, inclusive range."""

    archives: list[dict[str, object]] = []
    trading_date = start_date
    while trading_date <= end_date:
        archive_url = archive_url_for_day(symbol, trading_date)
        download = fetch(symbol, trading_date)
        if download.coverage.status is ArchiveStatus.AVAILABLE:
            archives.append(_available_row(trading_date=trading_date, archive_url=archive_url, download=download))
        else:
            archives.append(_unavailable_row(trading_date=trading_date, archive_url=archive_url, download=download))
        trading_date += timedelta(days=1)
    return archives


def cache_daily_ancillary_archives(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_dir: str | Path,
    client: VisionArchiveClient | None = None,
) -> dict[str, object]:
    """Fetch an inclusive UM ancillary range and return a source-only catalog.

    Each requested date is retained separately for each archive family.  Available
    entries require a Binance sidecar and a matching local SHA-256; unavailable
    entries retain their URL and reason with every data-bearing fact set to
    ``None``.  OI/funding is intentionally not represented as empty data: it may
    be added to ``families`` only once an independently verified Vision path is
    known and supplied by a dedicated source integration.
    """

    if end_date < start_date:
        raise AncillaryCacheCliError("end_date must not be before start_date")
    # Validate all known daily URL shapes before any download can leave a cache.
    daily_book_depth_url(symbol, start_date, market_type=MarketType.UM)
    daily_liquidation_snapshot_url(symbol, start_date, market_type=MarketType.UM)
    archive_client = client if client is not None else VisionArchiveClient(archive_dir)

    book_depth = _cache_family(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        archive_url_for_day=lambda requested_symbol, day: daily_book_depth_url(
            requested_symbol, day, market_type=MarketType.UM
        ),
        fetch=lambda requested_symbol, day: archive_client.fetch_daily_book_depth(
            requested_symbol, day, market_type=MarketType.UM
        ),
    )
    liquidation_snapshot = _cache_family(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        archive_url_for_day=lambda requested_symbol, day: daily_liquidation_snapshot_url(
            requested_symbol, day, market_type=MarketType.UM
        ),
        fetch=lambda requested_symbol, day: archive_client.fetch_daily_liquidation_snapshot(
            requested_symbol, day, market_type=MarketType.UM
        ),
    )

    return {
        "schema": _CATALOG_SCHEMA,
        "schema_version": _CATALOG_SCHEMA_VERSION,
        "market": MarketType.UM.value,
        "symbol": symbol,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "families": {
            _BOOK_DEPTH: {
                "source": _BOOK_DEPTH,
                "data_kind": "sampled_aggregate_depth",
                "archives": book_depth,
            },
            _LIQUIDATION_SNAPSHOT: {
                "source": _LIQUIDATION_SNAPSHOT,
                "data_kind": "liquidation_orders",
                "archives": liquidation_snapshot,
            },
            _OI_FUNDING: {
                "source": _OI_FUNDING,
                "availability": ArchiveStatus.UNAVAILABLE.value,
                "status": "not_configured",
                "unavailable_reason": "verified_vision_path_not_supplied",
                "archives": [],
            },
        },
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
            raise AncillaryCacheCliError("timeout must be greater than zero")
        client = VisionArchiveClient(arguments.archive_dir, timeout=arguments.timeout)
        catalog = cache_daily_ancillary_archives(
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
            archive_dir=arguments.archive_dir,
            client=client,
        )
        _write_catalog(arguments.catalog, catalog)
    except (AncillaryCacheCliError, ValueError, VisionError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(catalog, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
