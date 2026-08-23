"""Cache verified Binance Vision UM metrics and funding-rate archives locally."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from .metrics_funding_cache import MetricsFundingCacheError, cache_metrics_funding_archives
from .vision import VisionArchiveClient, VisionError


class MetricsFundingCliError(RuntimeError):
    """The requested metrics/funding cache cannot be safely cataloged."""


def _date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("date must be YYYY-MM-DD") from error


def _project_local_path(value: Path, *, label: str) -> Path:
    """Resolve ``value`` and reject a cache artifact outside this project."""

    root = Path.cwd().resolve()
    path = value.resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise MetricsFundingCliError(f"{label} must be project-local: {value}") from error
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and verify Binance Vision UM daily metrics and monthly funding archives."
    )
    parser.add_argument("--symbol", required=True, help="Binance UM symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC start date")
    parser.add_argument("--end-date", required=True, type=_date, metavar="YYYY-MM-DD", help="inclusive UTC end date")
    parser.add_argument("--archive-dir", required=True, type=Path, help="project-local directory for raw ZIP and CHECKSUM files")
    parser.add_argument("--catalog", required=True, type=Path, help="project-local JSON catalog output path")
    parser.add_argument("--timeout", type=float, default=30.0, help="Vision request timeout in seconds (default: 30)")
    return parser


def _write_catalog(path: Path, catalog: Mapping[str, object]) -> None:
    """Atomically publish a deterministic catalog after all periods are checked."""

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


def _availability_counts(catalog: Mapping[str, object]) -> dict[str, dict[str, int]]:
    """Count cataloged availability for every source family."""

    families = catalog.get("families")
    if not isinstance(families, Mapping):
        raise MetricsFundingCliError("metrics/funding catalog has no families")

    counts: dict[str, dict[str, int]] = {}
    for name in sorted(families):
        family = families[name]
        if not isinstance(family, Mapping):
            raise MetricsFundingCliError(f"metrics/funding catalog family is invalid: {name}")
        archives = family.get("archives")
        if not isinstance(archives, list):
            raise MetricsFundingCliError(f"metrics/funding catalog archives are invalid: {name}")
        available = sum(
            1
            for archive in archives
            if isinstance(archive, Mapping) and archive.get("availability") == "available"
        )
        unavailable = sum(
            1
            for archive in archives
            if isinstance(archive, Mapping) and archive.get("availability") == "unavailable"
        )
        if available + unavailable != len(archives):
            raise MetricsFundingCliError(f"metrics/funding catalog has unknown availability: {name}")
        counts[str(name)] = {"available": available, "unavailable": unavailable}
    return counts


def cache_metrics_funding(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_dir: str | Path,
    catalog_path: str | Path,
    client: VisionArchiveClient | None = None,
) -> dict[str, object]:
    """Cache an inclusive range, publish its catalog, and return family counts."""

    archive_path = _project_local_path(Path(archive_dir), label="archive directory")
    output_path = _project_local_path(Path(catalog_path), label="catalog path")
    catalog = cache_metrics_funding_archives(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        archive_dir=archive_path,
        client=client,
    )
    _write_catalog(output_path, catalog)
    return {
        "catalog": str(output_path.relative_to(Path.cwd().resolve())),
        "families": _availability_counts(catalog),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Cache OI metrics and funding, then print per-family availability counts."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.timeout <= 0:
            raise MetricsFundingCliError("timeout must be greater than zero")
        archive_path = _project_local_path(arguments.archive_dir, label="archive directory")
        catalog_path = _project_local_path(arguments.catalog, label="catalog path")
        summary = cache_metrics_funding(
            symbol=arguments.symbol,
            start_date=arguments.start_date,
            end_date=arguments.end_date,
            archive_dir=archive_path,
            catalog_path=catalog_path,
            client=VisionArchiveClient(archive_path, timeout=arguments.timeout),
        )
    except (MetricsFundingCliError, MetricsFundingCacheError, ValueError, VisionError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["MetricsFundingCliError", "cache_metrics_funding", "main"]
