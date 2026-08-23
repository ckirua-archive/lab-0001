"""Safe access to Binance Vision USDⓈ-M and COIN-M historical archives.

Vision archives are immutable files, but their HTTP availability is not a statement
about market activity.  This module therefore returns coverage alongside every
archive request: a missing archive is explicitly unavailable, never an empty CSV.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from enum import StrEnum
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Callable, Iterator, TextIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile, ZipInfo

from .constants import MarketType

BASE_URL = "https://data.binance.vision/data/futures/um/"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SYMBOL_RE = re.compile(r"^[A-Z0-9_]{1,30}$")
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_MAX_CSV_BYTES = 4 * 1024 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 1_000
_MARKET_BASE_URLS = {
    MarketType.UM: BASE_URL,
    MarketType.CM: "https://data.binance.vision/data/futures/cm/",
}


class VisionError(RuntimeError):
    """Base exception for Vision archive operations."""


class ChecksumError(VisionError):
    """A checksum sidecar is malformed or does not match its archive."""


class UnsafeArchiveError(VisionError):
    """A ZIP file is unsuitable for safe streaming."""


class VisionNetworkError(VisionError):
    """Vision could not be contacted; distinct from a missing archive."""


class ArchiveStatus(StrEnum):
    """Whether a requested archive is available from Vision."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class SourceCoverage:
    """Availability and lineage for one requested source interval.

    ``UNAVAILABLE`` means the venue did not expose an archive for the interval;
    it must not be interpreted as an observation with zero activity.
    """

    source: str
    symbol: str
    requested_start_ms: int
    requested_end_ms: int
    archive_url: str
    status: ArchiveStatus
    availability_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("source must be non-empty")
        _validate_symbol(self.symbol)
        _validate_interval(self.requested_start_ms, self.requested_end_ms)
        if not self.archive_url.startswith(("https://", "http://")):
            raise ValueError("archive_url must be an HTTP(S) URL")
        if self.status is ArchiveStatus.AVAILABLE and self.availability_reason is not None:
            raise ValueError("available coverage cannot have an availability_reason")
        if self.status is ArchiveStatus.UNAVAILABLE and not self.availability_reason:
            raise ValueError("unavailable coverage requires an availability_reason")

    @property
    def is_available(self) -> bool:
        """Return whether data can be read for this coverage interval."""

        return self.status is ArchiveStatus.AVAILABLE


@dataclass(frozen=True, slots=True)
class ArchiveDownload:
    """A locally cached Vision archive and the evidence backing it."""

    coverage: SourceCoverage
    path: Path | None
    checksum_sha256: str | None
    checksum_verified: bool
    downloaded: bool

    def __post_init__(self) -> None:
        if self.coverage.is_available != (self.path is not None):
            raise ValueError("available coverage must have a local archive path")
        if self.checksum_verified and self.checksum_sha256 is None:
            raise ValueError("verified archives require a checksum")
        if self.checksum_sha256 is not None and not _SHA256_RE.fullmatch(self.checksum_sha256):
            raise ValueError("checksum_sha256 must be a SHA-256 hex digest")


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError("symbol must contain 1-30 uppercase ASCII letters, digits, or underscores")
    return symbol


def _validate_market_type(market_type: MarketType) -> MarketType:
    if not isinstance(market_type, MarketType) or market_type not in _MARKET_BASE_URLS:
        raise ValueError("market_type must be MarketType.UM or MarketType.CM")
    return market_type


def _validate_interval(start_ms: int, end_ms: int) -> None:
    if isinstance(start_ms, bool) or isinstance(end_ms, bool) or not isinstance(start_ms, int) or not isinstance(end_ms, int):
        raise ValueError("requested interval must use integer UTC epoch milliseconds")
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("requested_end_ms must be greater than requested_start_ms")


def _daily_date(value: date | str) -> date:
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


def _monthly_period(value: date | str) -> str:
    if isinstance(value, datetime):
        raise TypeError("monthly archive period must be a date, not a datetime")
    if isinstance(value, date):
        return f"{value.year:04d}-{value.month:02d}"
    if isinstance(value, str) and _MONTH_RE.fullmatch(value):
        return value
    raise ValueError("monthly archive period must be YYYY-MM or a date")


def _join_url(market_type: MarketType, *parts: str) -> str:
    return _MARKET_BASE_URLS[_validate_market_type(market_type)] + "/".join(parts)


def daily_trades_url(
    symbol: str,
    trading_date: date | str,
    *,
    market_type: MarketType = MarketType.UM,
) -> str:
    """Return the canonical daily trades archive URL for ``market_type``."""

    symbol = _validate_symbol(symbol)
    day = _daily_date(trading_date).isoformat()
    return _join_url(market_type, "daily", "trades", symbol, f"{symbol}-trades-{day}.zip")


def monthly_trades_url(
    symbol: str,
    trading_month: date | str,
    *,
    market_type: MarketType = MarketType.UM,
) -> str:
    """Return the canonical monthly trades archive URL for ``market_type``."""

    symbol = _validate_symbol(symbol)
    month = _monthly_period(trading_month)
    return _join_url(market_type, "monthly", "trades", symbol, f"{symbol}-trades-{month}.zip")


def daily_book_depth_url(
    symbol: str,
    trading_date: date | str,
    *,
    market_type: MarketType = MarketType.UM,
) -> str:
    """Return the canonical daily sampled-book-depth archive URL for ``market_type``."""

    symbol = _validate_symbol(symbol)
    day = _daily_date(trading_date).isoformat()
    return _join_url(market_type, "daily", "bookDepth", symbol, f"{symbol}-bookDepth-{day}.zip")


def daily_liquidation_snapshot_url(
    symbol: str,
    trading_date: date | str,
    *,
    market_type: MarketType = MarketType.UM,
) -> str:
    """Return the canonical daily liquidation snapshot archive URL for ``market_type``."""

    symbol = _validate_symbol(symbol)
    day = _daily_date(trading_date).isoformat()
    return _join_url(market_type, "daily", "liquidationSnapshot", symbol, f"{symbol}-liquidationSnapshot-{day}.zip")


def checksum_url(archive_url: str) -> str:
    """Return the checksum-sidecar URL Binance Vision publishes when available."""

    if not archive_url.endswith(".zip"):
        raise ValueError("archive_url must point to a .zip archive")
    return f"{archive_url}.CHECKSUM"


def parse_checksum_sidecar(payload: bytes | str, *, archive_name: str | None = None) -> str:
    """Extract a SHA-256 digest from a Binance ``.CHECKSUM`` sidecar.

    The sidecar format is ``<digest> <filename>``.  A digest-only sidecar is
    accepted as well; when a filename is supplied it must name the requested
    archive, preventing a checksum from being associated with a different file.
    """

    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ChecksumError("checksum sidecar is not UTF-8") from error
    elif isinstance(payload, str):
        text = payload
    else:
        raise TypeError("checksum sidecar must be bytes or text")

    fields = text.strip().split()
    if not fields or not _SHA256_RE.fullmatch(fields[0]):
        raise ChecksumError("checksum sidecar does not begin with a SHA-256 digest")
    if len(fields) > 2:
        raise ChecksumError("checksum sidecar has an invalid format")
    if len(fields) == 2 and archive_name is not None:
        named_file = fields[1].removeprefix("*")
        if PurePosixPath(named_file).name != archive_name or named_file != archive_name:
            raise ChecksumError("checksum sidecar names a different archive")
    return fields[0].lower()


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a regular archive file."""

    archive_path = Path(path)
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    digest = hashlib.sha256()
    with archive_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _interval_for_day(trading_date: date | str) -> tuple[int, int]:
    day = _daily_date(trading_date)
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    start_ms = int(start.timestamp() * 1_000)
    return start_ms, start_ms + 86_400_000


def _interval_for_month(trading_month: date | str) -> tuple[int, int]:
    month = _monthly_period(trading_month)
    year, month_number = map(int, month.split("-"))
    start = datetime(year, month_number, 1, tzinfo=timezone.utc)
    if month_number == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month_number + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1_000), int(end.timestamp() * 1_000)


def _safe_archive_filename(archive_url: str) -> str:
    parsed = urlparse(archive_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("archive_url must be an absolute HTTP(S) URL")
    filename = PurePosixPath(parsed.path).name
    if not filename.endswith(".zip") or filename in {"", ".", ".."}:
        raise ValueError("archive_url must end in a ZIP filename")
    return filename


def _safe_csv_info(archive: ZipFile, max_csv_bytes: int, max_compression_ratio: int) -> ZipInfo:
    candidates: list[ZipInfo] = []
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if member.is_absolute() or ".." in member.parts:
            raise UnsafeArchiveError("ZIP contains an unsafe member name")
        if info.is_dir():
            continue
        if info.flag_bits & 0x1:
            raise UnsafeArchiveError("encrypted ZIP members are not supported")
        if info.filename.lower().endswith(".csv"):
            candidates.append(info)
    if len(candidates) != 1:
        raise UnsafeArchiveError("ZIP must contain exactly one CSV payload")
    info = candidates[0]
    if info.file_size > max_csv_bytes:
        raise UnsafeArchiveError("CSV payload exceeds the configured size limit")
    if info.file_size and (info.compress_size == 0 or info.file_size > info.compress_size * max_compression_ratio):
        raise UnsafeArchiveError("CSV payload exceeds the configured compression-ratio limit")
    return info


@contextmanager
def open_zip_csv(
    path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    max_csv_bytes: int = _MAX_CSV_BYTES,
    max_compression_ratio: int = _MAX_COMPRESSION_RATIO,
) -> Iterator[TextIO]:
    """Open the sole CSV member of a ZIP archive as safe, streaming text.

    The archive is never extracted to disk.  Traversal names, encrypted members,
    duplicate CSV payloads, and implausibly large/compressed CSVs are rejected.
    The returned stream is valid only inside the context manager.
    """

    if max_csv_bytes < 0 or max_compression_ratio < 1:
        raise ValueError("ZIP safety limits must be positive")
    try:
        with ZipFile(Path(path)) as archive:
            info = _safe_csv_info(archive, max_csv_bytes, max_compression_ratio)
            with archive.open(info, "r") as raw, io.TextIOWrapper(raw, encoding=encoding, newline="") as text:
                yield text
    except BadZipFile as error:
        raise UnsafeArchiveError("invalid ZIP archive") from error


def iter_zip_csv_rows(path: str | Path, **open_options: object) -> Iterator[tuple[str, ...]]:
    """Stream rows from a safe ZIP CSV payload without materializing it."""

    with open_zip_csv(path, **open_options) as text:  # type: ignore[arg-type]
        yield from (tuple(row) for row in csv.reader(text))


class VisionArchiveClient:
    """Downloader/cache for immutable UM and CM Vision archives.

    ``download_dir`` is caller-owned.  A locally cached archive accompanied by a
    matching checksum is never overwritten.  Missing archive URLs produce an
    unavailable ``SourceCoverage`` rather than an empty file or synthetic zeros.
    """

    def __init__(
        self,
        download_dir: str | Path,
        *,
        timeout: float = 30.0,
        opener: Callable[..., BinaryIO] = urlopen,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        self.download_dir = Path(download_dir)
        self.timeout = timeout
        self._opener = opener

    def fetch_daily_trades(
        self,
        symbol: str,
        trading_date: date | str,
        *,
        market_type: MarketType = MarketType.UM,
    ) -> ArchiveDownload:
        """Fetch daily trades with coverage metadata."""

        start_ms, end_ms = _interval_for_day(trading_date)
        return self.download_archive(
            daily_trades_url(symbol, trading_date, market_type=market_type),
            source="trades",
            symbol=symbol,
            requested_start_ms=start_ms,
            requested_end_ms=end_ms,
        )

    def fetch_monthly_trades(
        self,
        symbol: str,
        trading_month: date | str,
        *,
        market_type: MarketType = MarketType.UM,
    ) -> ArchiveDownload:
        """Fetch monthly trades with coverage metadata."""

        start_ms, end_ms = _interval_for_month(trading_month)
        return self.download_archive(
            monthly_trades_url(symbol, trading_month, market_type=market_type),
            source="trades",
            symbol=symbol,
            requested_start_ms=start_ms,
            requested_end_ms=end_ms,
        )

    def fetch_daily_book_depth(
        self,
        symbol: str,
        trading_date: date | str,
        *,
        market_type: MarketType = MarketType.UM,
    ) -> ArchiveDownload:
        """Fetch daily sampled aggregate book depth with coverage metadata."""

        start_ms, end_ms = _interval_for_day(trading_date)
        return self.download_archive(
            daily_book_depth_url(symbol, trading_date, market_type=market_type),
            source="bookDepth",
            symbol=symbol,
            requested_start_ms=start_ms,
            requested_end_ms=end_ms,
        )

    def fetch_daily_liquidation_snapshot(
        self,
        symbol: str,
        trading_date: date | str,
        *,
        market_type: MarketType = MarketType.UM,
    ) -> ArchiveDownload:
        """Fetch daily liquidation snapshots with coverage metadata."""

        start_ms, end_ms = _interval_for_day(trading_date)
        return self.download_archive(
            daily_liquidation_snapshot_url(symbol, trading_date, market_type=market_type),
            source="liquidationSnapshot",
            symbol=symbol,
            requested_start_ms=start_ms,
            requested_end_ms=end_ms,
        )

    def download_archive(
        self,
        archive_url: str,
        *,
        source: str,
        symbol: str,
        requested_start_ms: int,
        requested_end_ms: int,
    ) -> ArchiveDownload:
        """Download one archive atomically, validating its sidecar when present."""

        _validate_symbol(symbol)
        _validate_interval(requested_start_ms, requested_end_ms)
        filename = _safe_archive_filename(archive_url)
        destination = self.download_dir / filename
        sidecar_path = Path(f"{destination}.CHECKSUM")

        cached_digest = self._cached_checksum(sidecar_path, filename)
        if destination.exists() and cached_digest is not None and sha256_file(destination) == cached_digest:
            return self._available(source, symbol, requested_start_ms, requested_end_ms, archive_url, destination, cached_digest, True, False)

        expected_digest = self._download_optional_checksum(archive_url, filename)
        if expected_digest is None and cached_digest is not None:
            expected_digest = cached_digest

        if destination.exists() and expected_digest is not None and sha256_file(destination) == expected_digest:
            self._write_sidecar(sidecar_path, expected_digest, filename)
            return self._available(source, symbol, requested_start_ms, requested_end_ms, archive_url, destination, expected_digest, True, False)

        self.download_dir.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            try:
                response = self._opener(archive_url, timeout=self.timeout)
            except HTTPError as error:
                if error.code == 404:
                    return self._unavailable(source, symbol, requested_start_ms, requested_end_ms, archive_url, "archive_not_found")
                raise VisionNetworkError(f"Vision returned HTTP {error.code} for {archive_url}") from error
            except URLError as error:
                raise VisionNetworkError(f"could not reach Vision for {archive_url}") from error
            with response:
                with NamedTemporaryFile(dir=self.download_dir, prefix=f".{filename}.", suffix=".tmp", delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    shutil.copyfileobj(response, temporary)
            actual_digest = sha256_file(temporary_path)
            if expected_digest is not None and actual_digest != expected_digest:
                raise ChecksumError("downloaded archive does not match its SHA-256 checksum")
            temporary_path.replace(destination)
            temporary_path = None
            if expected_digest is not None:
                self._write_sidecar(sidecar_path, expected_digest, filename)
            return self._available(
                source,
                symbol,
                requested_start_ms,
                requested_end_ms,
                archive_url,
                destination,
                expected_digest,
                expected_digest is not None,
                True,
            )
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _cached_checksum(self, sidecar_path: Path, filename: str) -> str | None:
        if not sidecar_path.is_file():
            return None
        try:
            return parse_checksum_sidecar(sidecar_path.read_bytes(), archive_name=filename)
        except ChecksumError:
            return None

    def _download_optional_checksum(self, archive_url: str, filename: str) -> str | None:
        try:
            response = self._opener(checksum_url(archive_url), timeout=self.timeout)
        except HTTPError as error:
            if error.code == 404:
                return None
            raise VisionNetworkError(f"Vision returned HTTP {error.code} for checksum sidecar") from error
        except URLError as error:
            raise VisionNetworkError("could not reach Vision for checksum sidecar") from error
        with response:
            return parse_checksum_sidecar(response.read(), archive_name=filename)

    @staticmethod
    def _write_sidecar(sidecar_path: Path, digest: str, filename: str) -> None:
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=sidecar_path.parent, prefix=f".{sidecar_path.name}.", suffix=".tmp", mode="w", encoding="ascii", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(f"{digest}  {filename}\n")
            temporary_path.replace(sidecar_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _available(
        source: str,
        symbol: str,
        start_ms: int,
        end_ms: int,
        archive_url: str,
        path: Path,
        digest: str | None,
        verified: bool,
        downloaded: bool,
    ) -> ArchiveDownload:
        return ArchiveDownload(
            coverage=SourceCoverage(source, symbol, start_ms, end_ms, archive_url, ArchiveStatus.AVAILABLE),
            path=path,
            checksum_sha256=digest,
            checksum_verified=verified,
            downloaded=downloaded,
        )

    @staticmethod
    def _unavailable(source: str, symbol: str, start_ms: int, end_ms: int, archive_url: str, reason: str) -> ArchiveDownload:
        return ArchiveDownload(
            coverage=SourceCoverage(source, symbol, start_ms, end_ms, archive_url, ArchiveStatus.UNAVAILABLE, reason),
            path=None,
            checksum_sha256=None,
            checksum_verified=False,
            downloaded=False,
        )


__all__ = [
    "BASE_URL",
    "ArchiveDownload",
    "ArchiveStatus",
    "ChecksumError",
    "SourceCoverage",
    "UnsafeArchiveError",
    "VisionArchiveClient",
    "VisionError",
    "VisionNetworkError",
    "checksum_url",
    "daily_book_depth_url",
    "daily_liquidation_snapshot_url",
    "daily_trades_url",
    "iter_zip_csv_rows",
    "monthly_trades_url",
    "open_zip_csv",
    "parse_checksum_sidecar",
    "sha256_file",
]
