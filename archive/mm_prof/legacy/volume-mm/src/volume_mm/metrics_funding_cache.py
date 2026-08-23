"""Cache verified Binance Vision UM metrics and funding-rate archives.

The two archive families retain their own cadence: ``metrics`` is daily and
``fundingRate`` is monthly.  Missing monthly funding archives are catalogued as
coverage gaps; no observation is manufactured from an adjacent month.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator, Mapping
from datetime import date, datetime, time, timezone
from pathlib import Path

from .constants import MarketType
from .models import OpenInterestFunding
from .um_oi_funding import normalize_um_oi_funding_rows
from .vision import (
    BASE_URL,
    ArchiveDownload,
    ArchiveStatus,
    VisionArchiveClient,
    checksum_url,
    open_zip_csv,
    sha256_file,
)

_CATALOG_SCHEMA = "binance_vision_um_metrics_funding_archive_catalog"
_CATALOG_SCHEMA_VERSION = 1
_METRICS = "metrics"
_FUNDING_RATE = "fundingRate"
_SYMBOL_RE = re.compile(r"^[A-Z0-9_]{1,30}$")
_METRICS_HEADER = (
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)
_FUNDING_RATE_HEADER = ("calc_time", "funding_interval_hours", "last_funding_rate")

_EPOCH_MILLISECONDS = re.compile(r"[1-9][0-9]{12}\Z")
_UTC_SECONDS = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\Z")
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class MetricsFundingCacheError(RuntimeError):
    """A metrics/funding source archive or its catalog is invalid."""


def daily_metrics_url(symbol: str, trading_date: date | str) -> str:
    """Return the canonical UM daily metrics ZIP URL."""

    symbol = _validate_symbol(symbol)
    day = _as_date(trading_date)
    return f"{BASE_URL}daily/metrics/{symbol}/{symbol}-metrics-{day.isoformat()}.zip"


def monthly_funding_rate_url(symbol: str, trading_month: date | str) -> str:
    """Return the canonical UM monthly funding-rate ZIP URL."""

    symbol = _validate_symbol(symbol)
    month = _as_month(trading_month)
    return f"{BASE_URL}monthly/fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"


def cache_metrics_funding_archives(
    *,
    symbol: str,
    start_date: date,
    end_date: date,
    archive_dir: str | Path,
    client: VisionArchiveClient | None = None,
) -> dict[str, object]:
    """Fetch a UM metrics/funding range and return its checksum-backed catalog.

    Every requested daily ``metrics`` archive and every calendar month intersecting
    the requested range receives one catalog row.  ``fundingRate`` coverage is
    deliberately monthly, so an unavailable August archive remains an explicit
    August gap rather than being replaced by July funding observations.
    """

    symbol = _validate_symbol(symbol)
    if not isinstance(start_date, date) or isinstance(start_date, datetime):
        raise TypeError("start_date must be a date")
    if not isinstance(end_date, date) or isinstance(end_date, datetime):
        raise TypeError("end_date must be a date")
    if end_date < start_date:
        raise MetricsFundingCacheError("end_date must not be before start_date")

    archive_client = client if client is not None else VisionArchiveClient(archive_dir)
    metrics = []
    requested_day = start_date
    while requested_day <= end_date:
        archive_url = daily_metrics_url(symbol, requested_day)
        download = archive_client.download_archive(
            archive_url,
            source=_METRICS,
            symbol=symbol,
            requested_start_ms=_day_start_ms(requested_day),
            requested_end_ms=_day_start_ms(requested_day) + 86_400_000,
        )
        metrics.append(_catalog_row(_METRICS, requested_day.isoformat(), archive_url, download))
        requested_day = date.fromordinal(requested_day.toordinal() + 1)

    funding = []
    for month in _months_intersecting(start_date, end_date):
        archive_url = monthly_funding_rate_url(symbol, month)
        month_start_ms, month_end_ms = _month_interval_ms(month)
        download = archive_client.download_archive(
            archive_url,
            source=_FUNDING_RATE,
            symbol=symbol,
            requested_start_ms=month_start_ms,
            requested_end_ms=month_end_ms,
        )
        funding.append(_catalog_row(_FUNDING_RATE, month, archive_url, download))

    return {
        "schema": _CATALOG_SCHEMA,
        "schema_version": _CATALOG_SCHEMA_VERSION,
        "market": MarketType.UM.value,
        "symbol": symbol,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "families": {
            _METRICS: {
                "source": _METRICS,
                "data_kind": "open_interest_metrics",
                "cadence": "daily",
                "archives": metrics,
            },
            _FUNDING_RATE: {
                "source": _FUNDING_RATE,
                "data_kind": "funding_rate",
                "cadence": "monthly",
                "archives": funding,
            },
        },
    }


def iter_cached_oi_funding_rows(
    catalog: Mapping[str, object], *, root: str | Path | None = None
) -> Iterator[dict[str, str]]:
    """Yield native archive rows with a normalizer-compatible ``timestamp`` field.

    The raw source fields remain in each yielded mapping.  For daily metrics,
    ``create_time`` is converted from its UTC textual representation only for the
    additional ``timestamp`` field; for funding, ``calc_time`` is already UTC epoch
    milliseconds.  No rows are synthesized, expanded, or forward-filled.
    """

    catalog_symbol = _catalog_symbol(catalog)
    base = Path.cwd() if root is None else Path(root)
    for family, expected_header, timestamp_field in (
        (_METRICS, _METRICS_HEADER, "create_time"),
        (_FUNDING_RATE, _FUNDING_RATE_HEADER, "calc_time"),
    ):
        family_data = _family(catalog, family)
        for entry in _archives(family_data, family):
            if entry["availability"] == ArchiveStatus.UNAVAILABLE.value:
                continue
            path, digest, raw_header = _available_catalog_entry(entry, base, family)
            if raw_header != expected_header:
                raise MetricsFundingCacheError(f"catalog schema does not match {family} archive header")
            if sha256_file(path) != digest:
                raise MetricsFundingCacheError(f"cached {family} archive checksum mismatch: {path}")
            yield from _normalizer_rows(path, family, raw_header, timestamp_field, catalog_symbol)


def load_cached_oi_funding(
    catalog: Mapping[str, object],
    *,
    root: str | Path | None = None,
    ingest_version: str = "metrics-funding-cache/v1",
) -> tuple[OpenInterestFunding, ...]:
    """Load verified catalog archives into existing native-cadence OI/funding records."""

    if not ingest_version:
        raise ValueError("ingest_version must be non-empty")
    catalog_symbol = _catalog_symbol(catalog)
    base = Path.cwd() if root is None else Path(root)
    records: list[OpenInterestFunding] = []
    for family, expected_header, timestamp_field in (
        (_METRICS, _METRICS_HEADER, "create_time"),
        (_FUNDING_RATE, _FUNDING_RATE_HEADER, "calc_time"),
    ):
        for entry in _archives(_family(catalog, family), family):
            if entry["availability"] == ArchiveStatus.UNAVAILABLE.value:
                continue
            path, digest, raw_header = _available_catalog_entry(entry, base, family)
            if raw_header != expected_header:
                raise MetricsFundingCacheError(f"catalog schema does not match {family} archive header")
            if sha256_file(path) != digest:
                raise MetricsFundingCacheError(f"cached {family} archive checksum mismatch: {path}")
            rows = tuple(_normalizer_rows(path, family, raw_header, timestamp_field, catalog_symbol))
            records.extend(
                normalize_um_oi_funding_rows(
                    rows,
                    symbol=catalog_symbol,
                    source_file=str(path),
                    source_sha256=digest,
                    ingest_version=ingest_version,
                )
            )
    return tuple(records)


def _catalog_row(source: str, period: str, archive_url: str, download: ArchiveDownload) -> dict[str, object]:
    period_key = "trading_date" if source == _METRICS else "trading_month"
    if download.coverage.status is ArchiveStatus.UNAVAILABLE:
        return {
            period_key: period,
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
            "raw_header": None,
            "native_timestamp_field": None,
            "row_count": None,
        }

    path = download.path
    digest = download.checksum_sha256
    if path is None or digest is None or not download.checksum_verified:
        raise MetricsFundingCacheError(f"available {source} archive for {period} lacks a verified checksum")
    path = Path(path)
    checksum_path = Path(f"{path}.CHECKSUM")
    if not path.is_file() or not checksum_path.is_file() or sha256_file(path) != digest:
        raise MetricsFundingCacheError(f"verified {source} archive cache is incomplete or changed for {period}")
    raw_header, row_count = _archive_header_and_count(path, source)
    return {
        period_key: period,
        "archive_url": archive_url,
        "checksum_url": checksum_url(archive_url),
        "availability": ArchiveStatus.AVAILABLE.value,
        "unavailable_reason": None,
        "archive_path": _path_for_catalog(path),
        "checksum_path": _path_for_catalog(checksum_path),
        "sha256": digest,
        "byte_size": path.stat().st_size,
        "checksum_byte_size": checksum_path.stat().st_size,
        "checksum_verified": True,
        "downloaded": download.downloaded,
        "raw_header": list(raw_header),
        "native_timestamp_field": "create_time" if source == _METRICS else "calc_time",
        "row_count": row_count,
    }


def _archive_header_and_count(path: Path, source: str) -> tuple[tuple[str, ...], int]:
    expected_header = _METRICS_HEADER if source == _METRICS else _FUNDING_RATE_HEADER
    with open_zip_csv(path) as text:
        reader = csv.reader(text)
        try:
            header = tuple(next(reader))
        except StopIteration as error:
            raise MetricsFundingCacheError(f"{source} archive is empty: {path}") from error
        if header != expected_header:
            raise MetricsFundingCacheError(f"unexpected {source} archive header: {header!r}")
        count = 0
        for row in reader:
            if len(row) != len(header):
                raise MetricsFundingCacheError(f"malformed {source} archive row in {path}")
            count += 1
    return header, count


def _normalizer_rows(
    path: Path,
    source: str,
    header: tuple[str, ...],
    timestamp_field: str,
    symbol: str,
) -> Iterator[dict[str, str]]:
    with open_zip_csv(path) as text:
        reader = csv.reader(text)
        try:
            actual_header = tuple(next(reader))
        except StopIteration as error:
            raise MetricsFundingCacheError(f"{source} archive is empty: {path}") from error
        if actual_header != header:
            raise MetricsFundingCacheError(f"{source} archive header changed after cataloguing: {path}")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise MetricsFundingCacheError(f"malformed {source} archive row in {path}")
            values = dict(zip(header, row, strict=True))
            if source == _METRICS:
                if values["symbol"] != symbol:
                    raise MetricsFundingCacheError(f"metrics row symbol does not match catalog symbol: {path}")
                values["timestamp"] = str(_metrics_timestamp_ms(values[timestamp_field]))
            else:
                values["timestamp"] = str(_funding_timestamp_ms(values[timestamp_field], row_number=row_number))
            yield values


def _available_catalog_entry(
    entry: Mapping[str, object], base: Path, source: str) -> tuple[Path, str, tuple[str, ...]]:
    archive_path = entry.get("archive_path")
    digest = entry.get("sha256")
    header = entry.get("raw_header")
    if not isinstance(archive_path, str) or not isinstance(digest, str) or not isinstance(header, list):
        raise MetricsFundingCacheError(f"available {source} catalog entry is incomplete")
    path = Path(archive_path)
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise MetricsFundingCacheError(f"cached {source} archive is missing: {path}")
    if not all(isinstance(field, str) for field in header):
        raise MetricsFundingCacheError(f"{source} catalog raw_header must contain strings")
    return path, digest, tuple(header)


def _catalog_symbol(catalog: Mapping[str, object]) -> str:
    if catalog.get("schema") != _CATALOG_SCHEMA or catalog.get("market") != MarketType.UM.value:
        raise MetricsFundingCacheError("not a UM metrics/funding archive catalog")
    symbol = catalog.get("symbol")
    if not isinstance(symbol, str):
        raise MetricsFundingCacheError("catalog symbol is missing")
    return _validate_symbol(symbol)


def _family(catalog: Mapping[str, object], name: str) -> Mapping[str, object]:
    families = catalog.get("families")
    if not isinstance(families, Mapping):
        raise MetricsFundingCacheError("catalog families are missing")
    family = families.get(name)
    if not isinstance(family, Mapping):
        raise MetricsFundingCacheError(f"catalog {name} family is missing")
    return family


def _archives(family: Mapping[str, object], source: str) -> tuple[Mapping[str, object], ...]:
    archives = family.get("archives")
    if not isinstance(archives, list):
        raise MetricsFundingCacheError(f"catalog {source} archives are missing")
    entries: list[Mapping[str, object]] = []
    for entry in archives:
        if not isinstance(entry, Mapping):
            raise MetricsFundingCacheError(f"catalog {source} archive entry is invalid")
        availability = entry.get("availability")
        if availability not in (ArchiveStatus.AVAILABLE.value, ArchiveStatus.UNAVAILABLE.value):
            raise MetricsFundingCacheError(f"catalog {source} archive availability is invalid")
        entries.append(entry)
    return tuple(entries)


def _metrics_timestamp_ms(value: str) -> int:
    if not _UTC_SECONDS.fullmatch(value):
        raise MetricsFundingCacheError("metrics create_time must be UTC YYYY-MM-DD HH:MM:SS")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise MetricsFundingCacheError("metrics create_time must be UTC YYYY-MM-DD HH:MM:SS") from error
    elapsed = parsed - _UTC_EPOCH
    timestamp_ms = (elapsed.days * 86_400 + elapsed.seconds) * 1_000
    if timestamp_ms <= 0:
        raise MetricsFundingCacheError("metrics create_time must be after the UTC epoch")
    return timestamp_ms


def _funding_timestamp_ms(value: str, *, row_number: int) -> int:
    if not _EPOCH_MILLISECONDS.fullmatch(value):
        raise MetricsFundingCacheError(
            f"funding calc_time row {row_number} must be a 13-digit UTC epoch-millisecond integer"
        )
    return int(value)


def _as_date(value: date | str) -> date:
    if isinstance(value, datetime):
        raise TypeError("daily archive date must be a date, not a datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("daily archive date must be YYYY-MM-DD") from error
    raise TypeError("daily archive date must be a date or YYYY-MM-DD string")


def _as_month(value: date | str) -> str:
    if isinstance(value, datetime):
        raise TypeError("monthly archive period must be a date, not a datetime")
    if isinstance(value, date):
        return f"{value.year:04d}-{value.month:02d}"
    if isinstance(value, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        return value
    raise ValueError("monthly archive period must be YYYY-MM or a date")


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError("symbol must contain 1-30 uppercase ASCII letters, digits, or underscores")
    return symbol


def _day_start_ms(value: date) -> int:
    return int(datetime.combine(value, time.min, tzinfo=timezone.utc).timestamp() * 1_000)


def _month_interval_ms(month: str) -> tuple[int, int]:
    year, month_number = map(int, month.split("-"))
    start = datetime(year, month_number, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc) if month_number == 12 else datetime(year, month_number + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1_000), int(end.timestamp() * 1_000)


def _months_intersecting(start_date: date, end_date: date) -> Iterator[str]:
    year, month = start_date.year, start_date.month
    while (year, month) <= (end_date.year, end_date.month):
        yield f"{year:04d}-{month:02d}"
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1


def _path_for_catalog(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


__all__ = [
    "MetricsFundingCacheError",
    "cache_metrics_funding_archives",
    "daily_metrics_url",
    "iter_cached_oi_funding_rows",
    "load_cached_oi_funding",
    "monthly_funding_rate_url",
]
