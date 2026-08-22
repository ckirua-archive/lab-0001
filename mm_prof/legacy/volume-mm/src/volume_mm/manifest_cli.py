"""Build canonical provenance manifests from verified cached Binance UM archives.

This command deliberately examines only the requested archive names in the cache.  It
never reads a prior catalog, because a catalog is evidence about a former cache state,
not the bytes that will be used by a new experiment.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from .constants import MarketType
from .vision import ChecksumError, checksum_url, daily_trades_url, parse_checksum_sidecar, sha256_file

_MANIFEST_SCHEMA = "binance_vision_um_daily_trade_source_manifest"
_MANIFEST_SCHEMA_VERSION = 1


class ManifestCliError(RuntimeError):
    """The requested cached archive range cannot support an exact source manifest."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a canonical source manifest from checksum-verified cached Binance UM trade archives."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="directory containing cached ZIP and CHECKSUM files")
    parser.add_argument("--manifest", required=True, type=Path, help="canonical JSON source manifest output path")
    return parser


def _days_inclusive(start_date: date, end_date: date) -> Sequence[date]:
    if end_date < start_date:
        raise ManifestCliError("end_date must not be before start_date")
    day_count = (end_date - start_date).days + 1
    return tuple(start_date + timedelta(days=offset) for offset in range(day_count))


def _archive_name(symbol: str, trading_date: date) -> str:
    return f"{symbol}-trades-{trading_date.isoformat()}.zip"


def _source_row(*, symbol: str, trading_date: date, archive_dir: Path) -> dict[str, object]:
    """Recompute local checksum evidence for one specifically requested archive."""

    archive_name = _archive_name(symbol, trading_date)
    archive_path = archive_dir / archive_name
    sidecar_path = archive_path.with_name(f"{archive_name}.CHECKSUM")
    if not archive_path.is_file():
        raise ManifestCliError(f"{trading_date.isoformat()}: cached archive is missing")
    if not sidecar_path.is_file():
        raise ManifestCliError(f"{trading_date.isoformat()}: cached checksum sidecar is missing")
    try:
        expected_checksum = parse_checksum_sidecar(sidecar_path.read_bytes(), archive_name=archive_name)
    except (ChecksumError, OSError) as error:
        raise ManifestCliError(f"{trading_date.isoformat()}: cached checksum sidecar is invalid") from error
    try:
        actual_checksum = sha256_file(archive_path)
    except OSError as error:
        raise ManifestCliError(f"{trading_date.isoformat()}: cached archive cannot be hashed") from error
    if actual_checksum != expected_checksum:
        raise ManifestCliError(f"{trading_date.isoformat()}: cached archive checksum does not match sidecar")

    archive_url = daily_trades_url(symbol, trading_date, market_type=MarketType.UM)
    return {
        "date": trading_date.isoformat(),
        "availability": "available",
        "archive_url": archive_url,
        "checksum_url": checksum_url(archive_url),
        "local_path": str(archive_path.resolve()),
        "checksum_sha256": actual_checksum,
        "checksum_verified": True,
        "archive_byte_size": archive_path.stat().st_size,
        "checksum_byte_size": sidecar_path.stat().st_size,
    }


def build_source_manifest(
    *, symbol: str, start_date: date, end_date: date, archive_dir: str | Path
) -> dict[str, object]:
    """Return a complete, source-only manifest for an inclusive verified UM range.

    Every requested date must be present and independently verified.  A missing or
    mismatched archive therefore prevents publication instead of creating a manifest
    that could make incomplete coverage look like zero market activity.
    """

    # Canonical URL construction validates the symbol before inspecting any cache file.
    daily_trades_url(symbol, start_date, market_type=MarketType.UM)
    days = _days_inclusive(start_date, end_date)
    cache_directory = Path(archive_dir)
    sources = [_source_row(symbol=symbol, trading_date=day, archive_dir=cache_directory) for day in days]
    return {
        "schema": _MANIFEST_SCHEMA,
        "schema_version": _MANIFEST_SCHEMA_VERSION,
        "status": "completed",
        "market": MarketType.UM.value,
        "symbol": symbol,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "archive_count": len(sources),
        "available_archive_count": len(sources),
        "total_archive_bytes": sum(int(source["archive_byte_size"]) for source in sources),
        "total_checksum_bytes": sum(int(source["checksum_byte_size"]) for source in sources),
        "sources": sources,
    }


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    """Atomically publish a full canonical manifest only after all hashes match."""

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
            json.dump(manifest, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify cached UM archives, write their source manifest, and print it."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        manifest = build_source_manifest(
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
            archive_dir=arguments.archive_dir,
        )
        _write_manifest(arguments.manifest, manifest)
    except (ManifestCliError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
