#!/usr/bin/env python3
"""Verified Binance Vision USD-M aggregate depth-band dataset builder.

``bookDepth`` rows are cumulative depth bands around an implied mid.  They are
not best-bid/best-ask prices, BBO quantities, or L2 queue sizes.  This module
only acquires, verifies, parses, caches, and causally aligns those bands; it
contains no execution, strategy, or PnL logic.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence, TextIO
import urllib.error
import urllib.request
import zipfile

import numpy as np

ASSETS = ("BTC", "HYPE")
SYMBOLS = MappingProxyType({asset: f"{asset}USDT" for asset in ASSETS})
BANDS = (0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
START_DATE = date(2026, 4, 1)
END_EXCLUSIVE = date(2026, 8, 1)
DEFAULT_MAX_STALENESS_MS = 60_000
SOURCE_ID = "binance_vision_usdm_daily_bookDepth"
SOURCE_BASE_URL = "https://data.binance.vision/data/futures/um/daily/bookDepth"
CACHE_SCHEMA_VERSION = 1

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_COLUMNS = ("timestamp", "percentage", "depth", "notional")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHECKSUM_RE = re.compile(r"([0-9a-fA-F]{64})[ \t]+[*]?([^\r\n]+)")
_MAX_CHECKSUM_BYTES = 4096
_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
_MAX_MEMBER_BYTES = 4 * 1024 * 1024 * 1024
_MAX_METADATA_BYTES = 16 * 1024 * 1024
_MAX_DERIVED_CACHE_BYTES = 4 * 1024 * 1024 * 1024
_MAX_DERIVED_UNCOMPRESSED_BYTES = 3 * 1024 * 1024 * 1024
_MAX_DAILY_ROWS = 10_000_000
_MAX_DAILY_SNAPSHOTS = 1_000_000
_MAX_DATASET_SNAPSHOTS_PER_ASSET = 5_000_000
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_TIMESTAMP_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S")
_BAND_DECIMALS = {Decimal(str(value)): index for index, value in enumerate(BANDS)}
_SERIES_DTYPES: Mapping[str, Any] = MappingProxyType(
    {
        "timestamp_ms": np.int64,
        "bid_depth": np.float64,
        "ask_depth": np.float64,
        "bid_notional": np.float64,
        "ask_notional": np.float64,
    }
)
_ALIGNED_DTYPES: Mapping[str, Any] = MappingProxyType(
    {
        "footprint_end_ms": np.int64,
        "timestamp_ms": np.int64,
        "staleness_ms": np.int64,
        "valid": np.bool_,
        "bid_depth": np.float64,
        "ask_depth": np.float64,
        "bid_notional": np.float64,
        "ask_notional": np.float64,
        "imbalance": np.float64,
    }
)
_FEATURE_SCHEMA = tuple((name, np.dtype(dtype).name) for name, dtype in _SERIES_DTYPES.items())
_FEATURE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(_FEATURE_SCHEMA, separators=(",", ":")).encode("ascii")
).hexdigest()


class BandDepthDataError(ValueError):
    """Source data or a derived cache violates the depth-band contract."""


def _readonly_vector(value: Any, dtype: Any, name: str) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    if result.ndim != 1:
        raise BandDepthDataError(f"{name} must be one-dimensional")
    result.setflags(write=False)
    return result


def _readonly_matrix(value: Any, dtype: Any, name: str) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    if result.ndim != 2 or result.shape[1] != len(BANDS):
        raise BandDepthDataError(f"{name} must have shape (n, {len(BANDS)})")
    result.setflags(write=False)
    return result


def _present_pair(depth: np.ndarray, notional: np.ndarray, name: str) -> np.ndarray:
    depth_missing = np.isnan(depth)
    notional_missing = np.isnan(notional)
    if np.any(depth_missing != notional_missing):
        raise BandDepthDataError(f"{name} depth/notional missing masks differ")
    present = ~depth_missing
    if np.any(~np.isfinite(depth[present])) or np.any(~np.isfinite(notional[present])):
        raise BandDepthDataError(f"{name} depth/notional contains non-finite values")
    if np.any(depth[present] < 0.0) or np.any(notional[present] < 0.0):
        raise BandDepthDataError(f"{name} depth/notional cannot be negative")
    if np.any((depth[present] == 0.0) != (notional[present] == 0.0)):
        raise BandDepthDataError(f"{name} zero depth/notional values are inconsistent")
    return present


def _validate_snapshot_values(
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    bid_notional: np.ndarray,
    ask_notional: np.ndarray,
    *,
    context: str,
) -> None:
    bid_present = _present_pair(bid_depth, bid_notional, f"{context} bid")
    ask_present = _present_pair(ask_depth, ask_notional, f"{context} ask")
    for side, depth, notional, present in (
        ("bid", bid_depth, bid_notional, bid_present),
        ("ask", ask_depth, ask_notional, ask_present),
    ):
        values = np.flatnonzero(present)
        if values.size > 1 and np.any(np.diff(depth[values]) < -1e-10):
            raise BandDepthDataError(f"{context} {side} aggregate depths are not cumulative")
        priced_values = values[depth[values] > 0.0]
        if priced_values.size > 1:
            # Notional/depth is the cumulative band's volume-weighted average
            # tradeable price, not the band boundary or an implied midpoint.
            average_prices = notional[priced_values] / depth[priced_values]
            tolerance = np.maximum(np.abs(average_prices[:-1]), 1.0) * 1e-10
            differences = np.diff(average_prices)
            if side == "bid" and np.any(differences > tolerance):
                raise BandDepthDataError(f"{context} bid average prices are not cumulative")
            if side == "ask" and np.any(differences < -tolerance):
                raise BandDepthDataError(f"{context} ask average prices are not cumulative")


@dataclass(frozen=True, slots=True)
class BandDepthSeries:
    """Immutable aggregate band snapshots; columns follow ``BANDS`` order."""

    timestamp_ms: np.ndarray
    bid_depth: np.ndarray
    ask_depth: np.ndarray
    bid_notional: np.ndarray
    ask_notional: np.ndarray

    def __post_init__(self) -> None:
        timestamp_ms = _readonly_vector(self.timestamp_ms, np.int64, "timestamp_ms")
        object.__setattr__(self, "timestamp_ms", timestamp_ms)
        row_count = timestamp_ms.size
        if np.any(timestamp_ms < 0) or (row_count > 1 and np.any(np.diff(timestamp_ms) <= 0)):
            raise BandDepthDataError("snapshot timestamps must be nonnegative and strictly increasing")
        for name in ("bid_depth", "ask_depth", "bid_notional", "ask_notional"):
            matrix = _readonly_matrix(getattr(self, name), np.float64, name)
            if matrix.shape[0] != row_count:
                raise BandDepthDataError("BandDepthSeries arrays have unequal lengths")
            object.__setattr__(self, name, matrix)
        for index in range(row_count):
            _validate_snapshot_values(
                self.bid_depth[index],
                self.ask_depth[index],
                self.bid_notional[index],
                self.ask_notional[index],
                context=f"snapshot {int(timestamp_ms[index])}",
            )

    def __len__(self) -> int:
        return int(self.timestamp_ms.size)


@dataclass(frozen=True, slots=True)
class AlignedDepth:
    """Latest-prior aggregate depth bands aligned to footprint completion times."""

    footprint_end_ms: np.ndarray
    timestamp_ms: np.ndarray
    staleness_ms: np.ndarray
    valid: np.ndarray
    bid_depth: np.ndarray
    ask_depth: np.ndarray
    bid_notional: np.ndarray
    ask_notional: np.ndarray
    imbalance: np.ndarray

    def __post_init__(self) -> None:
        length: int | None = None
        for item in fields(self):
            name = item.name
            if name in {"bid_depth", "ask_depth", "bid_notional", "ask_notional", "imbalance"}:
                value = _readonly_matrix(getattr(self, name), _ALIGNED_DTYPES[name], name)
                current = value.shape[0]
            else:
                value = _readonly_vector(getattr(self, name), _ALIGNED_DTYPES[name], name)
                current = value.size
            object.__setattr__(self, name, value)
            if length is None:
                length = current
            elif current != length:
                raise BandDepthDataError("AlignedDepth arrays have unequal lengths")
        if np.any(self.footprint_end_ms < 0):
            raise BandDepthDataError("footprint end timestamps cannot be negative")
        has_prior = self.timestamp_ms >= 0
        no_prior = ~has_prior
        if np.any(has_prior & (self.timestamp_ms > self.footprint_end_ms)):
            raise BandDepthDataError("aligned aggregate depth uses a future snapshot")
        if np.any(has_prior & (self.staleness_ms != self.footprint_end_ms - self.timestamp_ms)):
            raise BandDepthDataError("aligned aggregate depth staleness is inconsistent")
        if np.any(no_prior & ((self.timestamp_ms != -1) | (self.staleness_ms != -1))):
            raise BandDepthDataError("no-prior aligned timestamp/staleness sentinels are substituted")
        if np.any(self.valid & no_prior):
            raise BandDepthDataError("valid aligned row has no prior snapshot")
        invalid = ~self.valid
        for name in ("bid_depth", "ask_depth", "bid_notional", "ask_notional", "imbalance"):
            matrix = getattr(self, name)
            if np.any(~np.isnan(matrix[invalid])):
                raise BandDepthDataError(f"invalid aligned {name} values must be NaN")

    def __len__(self) -> int:
        return int(self.footprint_end_ms.size)

    @property
    def snapshot_timestamp_ms(self) -> np.ndarray:
        return self.timestamp_ms


def _parse_timestamp(value: str, source_name: str, row_number: int) -> int:
    if not value or value.strip() != value or not value.isascii():
        raise BandDepthDataError(f"malformed timestamp in {source_name} row {row_number}")
    parsed: datetime | None = None
    for timestamp_format in _TIMESTAMP_FORMATS:
        try:
            parsed = datetime.strptime(value, timestamp_format).replace(tzinfo=timezone.utc)
            break
        except ValueError:
            continue
    if parsed is None:
        raise BandDepthDataError(f"malformed timestamp in {source_name} row {row_number}")
    milliseconds = parsed.microsecond // 1000
    if parsed.microsecond != milliseconds * 1000:
        raise BandDepthDataError(f"sub-millisecond timestamp in {source_name} row {row_number}")
    return int(parsed.timestamp()) * 1000 + milliseconds


def _parse_band(value: str, source_name: str, row_number: int) -> tuple[str, int]:
    if not value or value.strip() != value or not value.isascii():
        raise BandDepthDataError(f"malformed percentage in {source_name} row {row_number}")
    try:
        percentage = Decimal(value)
    except DecimalException as exc:
        raise BandDepthDataError(f"malformed percentage in {source_name} row {row_number}") from exc
    if not percentage.is_finite() or percentage == 0:
        raise BandDepthDataError(f"unsupported percentage in {source_name} row {row_number}")
    index = _BAND_DECIMALS.get(abs(percentage))
    if index is None:
        raise BandDepthDataError(f"unsupported percentage in {source_name} row {row_number}")
    return ("bid" if percentage < 0 else "ask"), index


def _parse_nonnegative(value: str, field: str, source_name: str, row_number: int) -> float:
    if not value or value.strip() != value or not value.isascii():
        raise BandDepthDataError(f"malformed {field} in {source_name} row {row_number}")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise BandDepthDataError(f"malformed {field} in {source_name} row {row_number}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise BandDepthDataError(f"negative or non-finite {field} in {source_name} row {row_number}")
    return parsed


def _parse_reader(
    reader: Iterable[Sequence[str]],
    *,
    source_name: str,
    expected_date: date | str | None,
    has_header: bool,
) -> BandDepthSeries:
    iterator = iter(reader)
    if has_header:
        try:
            header = next(iterator)
        except StopIteration as exc:
            raise BandDepthDataError(f"empty bookDepth CSV in {source_name}") from exc
        if tuple(header) != _COLUMNS:
            raise BandDepthDataError(f"CSV columns are missing, reordered, or substituted in {source_name}")
        first_row_number = 2
    else:
        first_row_number = 1
    if expected_date is None:
        day_start: int | None = None
    else:
        if isinstance(expected_date, str):
            try:
                parsed_date = date.fromisoformat(expected_date)
            except ValueError as exc:
                raise BandDepthDataError(f"invalid expected_date: {expected_date!r}") from exc
            if parsed_date.isoformat() != expected_date:
                raise BandDepthDataError(f"non-canonical expected_date: {expected_date!r}")
        elif type(expected_date) is date:
            parsed_date = expected_date
        else:
            raise BandDepthDataError("expected_date must be an ISO date or date instance")
        day_start = int(
            datetime.combine(parsed_date, datetime.min.time(), tzinfo=timezone.utc).timestamp()
        ) * 1000

    timestamps: list[int] = []
    bid_depth_rows: list[np.ndarray] = []
    ask_depth_rows: list[np.ndarray] = []
    bid_notional_rows: list[np.ndarray] = []
    ask_notional_rows: list[np.ndarray] = []
    current_timestamp: int | None = None
    current = np.full((4, len(BANDS)), np.nan, dtype=np.float64)
    seen: set[tuple[str, int]] = set()
    row_count = 0
    completed_timestamps: set[int] = set()

    def finish_snapshot() -> None:
        nonlocal current, seen
        if current_timestamp is None:
            return
        if current_timestamp in completed_timestamps:
            raise BandDepthDataError(f"duplicate snapshot in {source_name}: {current_timestamp}")
        _validate_snapshot_values(
            current[0], current[1], current[2], current[3], context=f"{source_name} snapshot {current_timestamp}"
        )
        completed_timestamps.add(current_timestamp)
        timestamps.append(current_timestamp)
        bid_depth_rows.append(current[0].copy())
        ask_depth_rows.append(current[1].copy())
        bid_notional_rows.append(current[2].copy())
        ask_notional_rows.append(current[3].copy())
        if len(timestamps) > _MAX_DAILY_SNAPSHOTS:
            raise BandDepthDataError(f"too many snapshots in {source_name}")
        current = np.full((4, len(BANDS)), np.nan, dtype=np.float64)
        seen = set()

    for row_number, raw_row in enumerate(iterator, first_row_number):
        row_count += 1
        if row_count > _MAX_DAILY_ROWS:
            raise BandDepthDataError(f"too many rows in {source_name}")
        row = list(raw_row)
        if len(row) != 4:
            raise BandDepthDataError(f"expected four columns in {source_name} row {row_number}")
        timestamp_ms = _parse_timestamp(row[0], source_name, row_number)
        if day_start is not None and not day_start <= timestamp_ms < day_start + 86_400_000:
            raise BandDepthDataError(f"out-of-day timestamp in {source_name} row {row_number}")
        if current_timestamp is None:
            current_timestamp = timestamp_ms
        elif timestamp_ms != current_timestamp:
            finish_snapshot()
            if timestamp_ms in completed_timestamps:
                raise BandDepthDataError(f"duplicate snapshot in {source_name} row {row_number}")
            current_timestamp = timestamp_ms
        side, band_index = _parse_band(row[1], source_name, row_number)
        key = (side, band_index)
        if key in seen:
            raise BandDepthDataError(f"duplicate band row in {source_name} row {row_number}")
        seen.add(key)
        depth = _parse_nonnegative(row[2], "depth", source_name, row_number)
        notional = _parse_nonnegative(row[3], "notional", source_name, row_number)
        if side == "bid":
            current[0, band_index] = depth
            current[2, band_index] = notional
        else:
            current[1, band_index] = depth
            current[3, band_index] = notional
    if row_count == 0:
        raise BandDepthDataError(f"CSV contains no bookDepth rows in {source_name}")
    finish_snapshot()
    order = np.argsort(np.asarray(timestamps, dtype=np.int64))
    return BandDepthSeries(
        np.asarray(timestamps, dtype=np.int64)[order],
        np.asarray(bid_depth_rows, dtype=np.float64)[order],
        np.asarray(ask_depth_rows, dtype=np.float64)[order],
        np.asarray(bid_notional_rows, dtype=np.float64)[order],
        np.asarray(ask_notional_rows, dtype=np.float64)[order],
    )


def parse_book_depth_rows(
    rows: Iterable[Sequence[str]],
    *,
    source_name: str = "<rows>",
    expected_date: date | str | None = None,
    has_header: bool = True,
) -> BandDepthSeries:
    """Purely parse rows into aggregate depth-band snapshots."""
    return _parse_reader(rows, source_name=source_name, expected_date=expected_date, has_header=has_header)


def parse_book_depth_csv(
    source: str | TextIO,
    *,
    source_name: str = "<csv>",
    expected_date: date | str | None = None,
) -> BandDepthSeries:
    """Purely parse CSV text; absent fixed bands become NaN."""
    if isinstance(source, str):
        if len(source.encode("utf-8")) > _MAX_MEMBER_BYTES:
            raise BandDepthDataError(f"CSV text is too large in {source_name}")
        stream: TextIO = io.StringIO(source, newline="")
    elif hasattr(source, "read"):
        stream = source
    else:
        raise TypeError("source must be CSV text or a text stream")
    try:
        return _parse_reader(
            csv.reader(stream, strict=True),
            source_name=source_name,
            expected_date=expected_date,
            has_header=True,
        )
    except BandDepthDataError:
        raise
    except (csv.Error, UnicodeError) as exc:
        raise BandDepthDataError(f"malformed CSV in {source_name}: {exc}") from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_checksum(path: Path, expected_filename: str) -> tuple[str, str]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MAX_CHECKSUM_BYTES + 1)
    except OSError as exc:
        raise BandDepthDataError(f"cannot read checksum {path}: {exc}") from exc
    if len(raw) > _MAX_CHECKSUM_BYTES:
        raise BandDepthDataError(f"checksum file is too large: {path}")
    try:
        text = raw.decode("ascii").strip()
    except UnicodeError as exc:
        raise BandDepthDataError(f"checksum is not ASCII: {path}") from exc
    match = _CHECKSUM_RE.fullmatch(text)
    if match is None or Path(match.group(2)).name != expected_filename:
        raise BandDepthDataError(f"checksum entry is malformed or names another object: {path}")
    return match.group(1).lower(), hashlib.sha256(raw).hexdigest()


def parse_book_depth_archive(
    archive_path: str | os.PathLike[str],
    checksum_path: str | os.PathLike[str],
    *,
    expected_date: date | str | None = None,
) -> BandDepthSeries:
    """Validate the adjacent checksum, then stream one daily ZIP/CSV."""
    archive_file = Path(archive_path).expanduser().resolve()
    checksum_file = Path(checksum_path).expanduser().resolve()
    expected_sha, _ = _read_checksum(checksum_file, archive_file.name)
    try:
        size = archive_file.stat().st_size
    except OSError as exc:
        raise BandDepthDataError(f"cannot stat archive {archive_file}: {exc}") from exc
    if size <= 0 or size > _MAX_ARCHIVE_BYTES:
        raise BandDepthDataError(f"archive size is outside the bounded limit: {archive_file}")
    try:
        observed_sha = _sha256_file(archive_file)
    except OSError as exc:
        raise BandDepthDataError(f"cannot read archive {archive_file}: {exc}") from exc
    if observed_sha != expected_sha:
        raise BandDepthDataError(f"archive SHA-256 mismatch: {archive_file}")
    expected_member = archive_file.name.removesuffix(".zip") + ".csv"
    try:
        with zipfile.ZipFile(archive_file) as archive:
            infos = archive.infolist()
            if len(infos) != 1 or infos[0].filename != expected_member or infos[0].is_dir():
                raise BandDepthDataError(f"archive member is missing, duplicated, or substituted: {archive_file}")
            info = infos[0]
            if (
                info.flag_bits & 1
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or info.file_size <= 0
                or info.file_size > _MAX_MEMBER_BYTES
            ):
                raise BandDepthDataError(f"archive member is encrypted, unsupported, or too large: {archive_file}")
            with archive.open(info) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
                return parse_book_depth_csv(
                    text,
                    source_name=expected_member,
                    expected_date=expected_date,
                )
    except BandDepthDataError:
        raise
    except (OSError, UnicodeError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise BandDepthDataError(f"malformed ZIP/CSV {archive_file}: {exc}") from exc


def align_depth(
    series: BandDepthSeries,
    footprint_timestamps_ms: Sequence[int] | np.ndarray,
    *,
    max_staleness_ms: int = DEFAULT_MAX_STALENESS_MS,
) -> AlignedDepth:
    """Causally align latest-at-or-before bands to footprint ``end_ms`` values."""
    if not isinstance(series, BandDepthSeries):
        raise TypeError("series must be a BandDepthSeries")
    if isinstance(max_staleness_ms, bool) or not isinstance(max_staleness_ms, (int, np.integer)):
        raise BandDepthDataError("max_staleness_ms must be a nonnegative integer")
    max_staleness = int(max_staleness_ms)
    if max_staleness < 0:
        raise BandDepthDataError("max_staleness_ms must be a nonnegative integer")
    raw = np.asarray(footprint_timestamps_ms)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise BandDepthDataError("footprint timestamps must be a one-dimensional integer array")
    if raw.dtype.kind == "u" and raw.size and int(raw.max()) > np.iinfo(np.int64).max:
        raise BandDepthDataError("footprint timestamp is outside int64 range")
    footprint_end_ms = np.array(raw, dtype=np.int64, copy=True)
    if np.any(footprint_end_ms < 0):
        raise BandDepthDataError("footprint timestamps cannot be negative")
    count = footprint_end_ms.size
    source_index = np.searchsorted(series.timestamp_ms, footprint_end_ms, side="right") - 1
    has_prior = source_index >= 0
    clipped = np.maximum(source_index, 0)
    staleness_int = np.zeros(count, dtype=np.int64)
    if np.any(has_prior):
        staleness_int[has_prior] = (
            footprint_end_ms[has_prior] - series.timestamp_ms[clipped[has_prior]]
        )
    valid = has_prior & (staleness_int <= max_staleness)
    timestamp_ms = np.full(count, -1, dtype=np.int64)
    staleness_ms = np.full(count, -1, dtype=np.int64)
    timestamp_ms[has_prior] = series.timestamp_ms[clipped[has_prior]]
    staleness_ms[has_prior] = staleness_int[has_prior]
    matrices: dict[str, np.ndarray] = {}
    for name in ("bid_depth", "ask_depth", "bid_notional", "ask_notional"):
        output = np.full((count, len(BANDS)), np.nan, dtype=np.float64)
        output[valid] = getattr(series, name)[clipped[valid]]
        matrices[name] = output
    denominator = matrices["bid_depth"] + matrices["ask_depth"]
    imbalance = np.full_like(denominator, np.nan)
    calculable = valid[:, None] & np.isfinite(denominator) & (denominator > 0.0)
    np.divide(
        matrices["bid_depth"] - matrices["ask_depth"],
        denominator,
        out=imbalance,
        where=calculable,
    )
    return AlignedDepth(
        footprint_end_ms,
        timestamp_ms,
        staleness_ms,
        valid,
        matrices["bid_depth"],
        matrices["ask_depth"],
        matrices["bid_notional"],
        matrices["ask_notional"],
        imbalance,
    )


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BandDepthDataError(f"metadata is not finite canonical JSON: {exc}") from exc


def _cache_root(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is None:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "pair" / "band_depth"
    else:
        root = Path(cache_dir).expanduser()
    result = root.resolve()
    try:
        result.relative_to(_REPOSITORY_ROOT)
    except ValueError:
        return result
    raise BandDepthDataError("source and derived caches must live outside the repository")


def _cache_paths(path: str | os.PathLike[str]) -> tuple[Path, Path]:
    npz = Path(path).expanduser().resolve()
    if npz.suffix != ".npz":
        npz = npz / "band_depth.npz"
    return npz, npz.with_suffix(".json")


def _ensure_external(path: Path) -> None:
    try:
        path.relative_to(_REPOSITORY_ROOT)
    except ValueError:
        return
    raise BandDepthDataError("derived cache must live outside the repository")


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    payload = _canonical_json(document) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_npz_layout(path: Path) -> None:
    expected_members = {
        f"{asset}__{name}.npy": (name, np.dtype(dtype))
        for asset in ASSETS
        for name, dtype in _SERIES_DTYPES.items()
    }
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if {info.filename for info in infos} != set(expected_members) or len(infos) != len(
                expected_members
            ):
                raise BandDepthDataError("cache members are missing, duplicated, or substituted")
            if sum(info.file_size for info in infos) > _MAX_DERIVED_UNCOMPRESSED_BYTES:
                raise BandDepthDataError("cache expands beyond the bounded limit")
            asset_counts: dict[str, int] = {}
            for info in infos:
                name, expected_dtype = expected_members[info.filename]
                if (
                    info.is_dir()
                    or info.flag_bits & 1
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or info.file_size <= 0
                ):
                    raise BandDepthDataError(f"cache member is encrypted or unsupported: {info.filename}")
                with archive.open(info) as member:
                    version = np.lib.format.read_magic(member)
                    if version == (1, 0):
                        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(member)
                    elif version == (2, 0):
                        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(member)
                    else:
                        raise BandDepthDataError(
                            f"cache member has unsupported NPY version: {info.filename}"
                        )
                if dtype != expected_dtype or fortran_order:
                    raise BandDepthDataError(
                        f"cache member has substituted dtype/order: {info.filename}"
                    )
                if name == "timestamp_ms":
                    valid_shape = len(shape) == 1
                    count = shape[0] if valid_shape else -1
                else:
                    valid_shape = len(shape) == 2 and shape[1] == len(BANDS)
                    count = shape[0] if valid_shape else -1
                if (
                    not valid_shape
                    or isinstance(count, bool)
                    or count < 0
                    or count > _MAX_DATASET_SNAPSHOTS_PER_ASSET
                ):
                    raise BandDepthDataError(f"cache member has substituted shape: {info.filename}")
                asset = info.filename.split("__", 1)[0]
                prior_count = asset_counts.setdefault(asset, count)
                if count != prior_count:
                    raise BandDepthDataError(f"cache arrays have unequal lengths for {asset}")
    except BandDepthDataError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise BandDepthDataError(f"malformed cache container {path}: {exc}") from exc


def _validate_series_by_asset(series_by_asset: Mapping[str, BandDepthSeries]) -> None:
    if not isinstance(series_by_asset, Mapping) or set(series_by_asset) != set(ASSETS):
        raise BandDepthDataError(f"series_by_asset must contain exactly {ASSETS!r}")
    if any(not isinstance(series_by_asset[asset], BandDepthSeries) for asset in ASSETS):
        raise BandDepthDataError("cache values must be BandDepthSeries instances")
    if any(len(series_by_asset[asset]) > _MAX_DATASET_SNAPSHOTS_PER_ASSET for asset in ASSETS):
        raise BandDepthDataError("cache series exceeds the bounded snapshot limit")


def save_band_depth_cache(
    path: str | os.PathLike[str],
    series_by_asset: Mapping[str, BandDepthSeries],
    *,
    source_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically save arrays and a SHA-bound, finite provenance sidecar."""
    _validate_series_by_asset(series_by_asset)
    if not isinstance(source_metadata, Mapping):
        raise BandDepthDataError("source_metadata must be an object")
    source_document = json.loads(_canonical_json(dict(source_metadata)))
    source_fingerprint = hashlib.sha256(_canonical_json(source_document)).hexdigest()
    npz_path, metadata_path = _cache_paths(path)
    _ensure_external(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{asset}__{name}": getattr(series_by_asset[asset], name)
        for asset in ASSETS
        for name in _SERIES_DTYPES
    }
    fd, temporary = tempfile.mkstemp(prefix=f".{npz_path.name}.", dir=npz_path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha256_file(temporary_path)
        os.replace(temporary_path, npz_path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise
    document = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "feature_schema": [list(item) for item in _FEATURE_SCHEMA],
        "feature_schema_sha256": _FEATURE_SCHEMA_SHA256,
        "bands_percent": list(BANDS),
        "assets": list(ASSETS),
        "asset_counts": {asset: len(series_by_asset[asset]) for asset in ASSETS},
        "source_fingerprint": source_fingerprint,
        "npz_sha256": digest,
        "source_metadata": source_document,
    }
    _atomic_json(metadata_path, document)
    return document


def load_band_depth_cache(
    path: str | os.PathLike[str],
    *,
    source_fingerprint: str | None = None,
    return_metadata: bool = False,
) -> dict[str, BandDepthSeries] | tuple[dict[str, BandDepthSeries], dict[str, Any]]:
    """Load only after sidecar, provenance fingerprint, schema, count, and NPZ SHA checks."""
    npz_path, metadata_path = _cache_paths(path)
    _ensure_external(npz_path)
    try:
        with metadata_path.open("rb") as handle:
            raw = handle.read(_MAX_METADATA_BYTES + 1)
        if len(raw) > _MAX_METADATA_BYTES:
            raise BandDepthDataError(f"cache metadata is too large: {metadata_path}")
        document = json.loads(raw)
    except BandDepthDataError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BandDepthDataError(f"cannot read valid cache metadata {metadata_path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise BandDepthDataError("cache metadata is not an object")
    _canonical_json(document)
    if document.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise BandDepthDataError("cache schema version is unsupported")
    if (
        document.get("feature_schema") != [list(item) for item in _FEATURE_SCHEMA]
        or document.get("feature_schema_sha256") != _FEATURE_SCHEMA_SHA256
        or document.get("bands_percent") != list(BANDS)
        or document.get("assets") != list(ASSETS)
    ):
        raise BandDepthDataError("cache schema, bands, or assets are substituted")
    source_document = document.get("source_metadata")
    if not isinstance(source_document, Mapping):
        raise BandDepthDataError("cache source metadata is missing")
    observed_fingerprint = hashlib.sha256(_canonical_json(source_document)).hexdigest()
    recorded_fingerprint = document.get("source_fingerprint")
    if recorded_fingerprint != observed_fingerprint:
        raise BandDepthDataError("cache source metadata fingerprint mismatch")
    if source_fingerprint is not None and source_fingerprint != observed_fingerprint:
        raise BandDepthDataError("cache was built from different source metadata")
    expected_digest = document.get("npz_sha256")
    if not isinstance(expected_digest, str) or not _SHA256_RE.fullmatch(expected_digest):
        raise BandDepthDataError("cache NPZ SHA-256 is malformed")
    try:
        cache_size = npz_path.stat().st_size
        if cache_size <= 0 or cache_size > _MAX_DERIVED_CACHE_BYTES:
            raise BandDepthDataError(f"cache size is outside the bounded limit: {npz_path}")
        observed_digest = _sha256_file(npz_path)
    except BandDepthDataError:
        raise
    except OSError as exc:
        raise BandDepthDataError(f"cannot read cache {npz_path}: {exc}") from exc
    if observed_digest != expected_digest:
        raise BandDepthDataError("cache NPZ SHA-256 mismatch")
    expected_keys = {f"{asset}__{name}" for asset in ASSETS for name in _SERIES_DTYPES}
    _validate_npz_layout(npz_path)
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            if set(archive.files) != expected_keys:
                raise BandDepthDataError("cache arrays are missing or substituted")
            loaded: dict[str, dict[str, np.ndarray]] = {asset: {} for asset in ASSETS}
            for asset in ASSETS:
                for name, dtype in _SERIES_DTYPES.items():
                    value = archive[f"{asset}__{name}"]
                    expected_ndim = 1 if name == "timestamp_ms" else 2
                    if (
                        value.dtype != np.dtype(dtype)
                        or value.ndim != expected_ndim
                        or (expected_ndim == 2 and value.shape[1] != len(BANDS))
                    ):
                        raise BandDepthDataError(f"cache array {asset}__{name} has substituted dtype/shape")
                    loaded[asset][name] = value
            result = {asset: BandDepthSeries(**loaded[asset]) for asset in ASSETS}
    except BandDepthDataError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise BandDepthDataError(f"malformed cache {npz_path}: {exc}") from exc
    counts = document.get("asset_counts")
    if not isinstance(counts, Mapping) or set(counts) != set(ASSETS):
        raise BandDepthDataError("cache asset counts are missing or substituted")
    for asset in ASSETS:
        value = counts.get(asset)
        if isinstance(value, bool) or not isinstance(value, int) or value != len(result[asset]):
            raise BandDepthDataError(f"cache asset count is inconsistent for {asset}")
    metadata_copy = json.loads(_canonical_json(document))
    return (result, metadata_copy) if return_metadata else result


def _object_names(symbol: str, day: date) -> tuple[str, str, str]:
    basename = f"{symbol}-bookDepth-{day.isoformat()}.zip"
    relative_key = f"{symbol}/{basename}"
    return basename, f"{basename}.CHECKSUM", relative_key


def _download_bounded(url: str, destination: Path, maximum_bytes: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "pair-band-depth/1"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    temporary_path = Path(temporary)
    total = 0
    try:
        with os.fdopen(fd, "wb") as output, urllib.request.urlopen(request, timeout=60) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError as exc:
                    raise BandDepthDataError(f"malformed Content-Length for {url}") from exc
                if declared < 0 or declared > maximum_bytes:
                    raise BandDepthDataError(f"download exceeds bounded limit: {url}")
            while True:
                chunk = response.read(min(_DOWNLOAD_CHUNK_BYTES, maximum_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > maximum_bytes:
                    raise BandDepthDataError(f"download exceeds bounded limit: {url}")
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if total == 0:
            raise BandDepthDataError(f"empty download: {url}")
        os.replace(temporary_path, destination)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def _ensure_daily_files(
    symbol: str,
    day: date,
    source_root: Path,
    *,
    acquire: bool,
    base_url: str,
) -> tuple[Path, Path] | None:
    archive_name, checksum_name, relative_key = _object_names(symbol, day)
    directory = source_root / symbol
    archive_path = directory / archive_name
    checksum_path = directory / checksum_name
    archive_exists = archive_path.is_file()
    checksum_exists = checksum_path.is_file()
    if archive_exists != checksum_exists:
        raise BandDepthDataError(f"partial cached daily object for {symbol} {day.isoformat()}")
    if archive_exists:
        expected_sha, _ = _read_checksum(checksum_path, archive_name)
        if _sha256_file(archive_path) != expected_sha:
            raise BandDepthDataError(f"cached archive SHA-256 mismatch: {archive_path}")
        return archive_path, checksum_path
    if not acquire:
        raise BandDepthDataError(
            f"daily object is not locally cached and cannot be verified: {symbol} {day.isoformat()}"
        )
    url = f"{base_url.rstrip('/')}/{relative_key}"
    try:
        _download_bounded(f"{url}.CHECKSUM", checksum_path, _MAX_CHECKSUM_BYTES)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise BandDepthDataError(f"cannot download checksum {url}.CHECKSUM: HTTP {exc.code}") from exc
    except (OSError, urllib.error.URLError) as exc:
        raise BandDepthDataError(f"cannot download checksum {url}.CHECKSUM: {exc}") from exc
    try:
        _read_checksum(checksum_path, archive_name)
        _download_bounded(url, archive_path, _MAX_ARCHIVE_BYTES)
    except urllib.error.HTTPError as exc:
        checksum_path.unlink(missing_ok=True)
        if exc.code == 404:
            return None
        raise BandDepthDataError(f"cannot download archive {url}: HTTP {exc.code}") from exc
    except BandDepthDataError:
        archive_path.unlink(missing_ok=True)
        checksum_path.unlink(missing_ok=True)
        raise
    except (OSError, urllib.error.URLError) as exc:
        checksum_path.unlink(missing_ok=True)
        raise BandDepthDataError(f"cannot download archive {url}: {exc}") from exc
    try:
        expected_sha, _ = _read_checksum(checksum_path, archive_name)
        if _sha256_file(archive_path) != expected_sha:
            raise BandDepthDataError(f"downloaded archive SHA-256 mismatch: {archive_path}")
    except BaseException:
        archive_path.unlink(missing_ok=True)
        checksum_path.unlink(missing_ok=True)
        raise
    return archive_path, checksum_path


def _concatenate_series(parts: Sequence[BandDepthSeries], asset: str) -> BandDepthSeries:
    if not parts:
        empty_matrix = np.empty((0, len(BANDS)), dtype=np.float64)
        # Empty series cannot validate a snapshot and is valid as a missing-source result.
        return BandDepthSeries(
            np.empty(0, dtype=np.int64), empty_matrix, empty_matrix, empty_matrix, empty_matrix
        )
    total = sum(len(part) for part in parts)
    if total > _MAX_DATASET_SNAPSHOTS_PER_ASSET:
        raise BandDepthDataError(f"too many dataset snapshots for {asset}")
    timestamps = np.concatenate([part.timestamp_ms for part in parts])
    if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
        raise BandDepthDataError(f"duplicate or reordered snapshots across daily {asset} objects")
    return BandDepthSeries(
        timestamps,
        np.concatenate([part.bid_depth for part in parts]),
        np.concatenate([part.ask_depth for part in parts]),
        np.concatenate([part.bid_notional for part in parts]),
        np.concatenate([part.ask_notional for part in parts]),
    )


def build_band_depth_dataset(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    acquire: bool = True,
    base_url: str = SOURCE_BASE_URL,
) -> tuple[dict[str, BandDepthSeries], dict[str, Any]]:
    """Build the fixed BTC/HYPE interval, recording absent daily objects explicitly."""
    if not isinstance(base_url, str) or not base_url.startswith("https://"):
        raise BandDepthDataError("base_url must be an HTTPS URL")
    root = _cache_root(cache_dir)
    source_root = root / "source"
    days = tuple(
        START_DATE + timedelta(days=offset)
        for offset in range((END_EXCLUSIVE - START_DATE).days)
    )
    result: dict[str, BandDepthSeries] = {}
    objects: dict[str, list[dict[str, Any]]] = {asset: [] for asset in ASSETS}
    missing_days: dict[str, list[str]] = {asset: [] for asset in ASSETS}
    for asset in ASSETS:
        symbol = SYMBOLS[asset]
        parts: list[BandDepthSeries] = []
        for day in days:
            files = _ensure_daily_files(
                symbol, day, source_root, acquire=acquire, base_url=base_url
            )
            if files is None:
                missing_days[asset].append(day.isoformat())
                continue
            archive_path, checksum_path = files
            series = parse_book_depth_archive(
                archive_path, checksum_path, expected_date=day
            )
            object_sha, checksum_sha = _read_checksum(checksum_path, archive_path.name)
            parts.append(series)
            objects[asset].append(
                {
                    "symbol": symbol,
                    "date": day.isoformat(),
                    "key": f"data/futures/um/daily/bookDepth/{symbol}/{archive_path.name}",
                    "object_sha256": object_sha,
                    "checksum_sha256": checksum_sha,
                    "compressed_bytes": archive_path.stat().st_size,
                    "snapshot_count": len(series),
                }
            )
        result[asset] = _concatenate_series(parts, asset)
    metadata = {
        "source_id": SOURCE_ID,
        "data_kind": "aggregate_depth_bands_not_bbo_or_l2_queue_sizes",
        "base_url": base_url.rstrip("/"),
        "required_date_interval": {
            "start": START_DATE.isoformat(),
            "end_exclusive": END_EXCLUSIVE.isoformat(),
        },
        "bands_percent": list(BANDS),
        "objects": objects,
        "missing_days": missing_days,
    }
    _canonical_json(metadata)
    return result, metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None, help="external source/cache root")
    parser.add_argument("--cache-path", type=Path, default=None, help="derived external .npz or directory")
    parser.add_argument(
        "--no-acquire",
        dest="acquire",
        action="store_false",
        help="fail closed unless every daily object is already cached and verified",
    )
    parser.set_defaults(acquire=True)
    args = parser.parse_args(argv)
    series, provenance = build_band_depth_dataset(args.cache_dir, acquire=args.acquire)
    source_fingerprint = hashlib.sha256(_canonical_json(provenance)).hexdigest()
    cache_path = args.cache_path or (_cache_root(args.cache_dir) / source_fingerprint / "band_depth.npz")
    cache_metadata = save_band_depth_cache(
        cache_path, series, source_metadata=provenance
    )
    report = {
        "source_id": SOURCE_ID,
        "data_kind": "aggregate_depth_bands_not_bbo_or_l2_queue_sizes",
        "assets": list(ASSETS),
        "bands_percent": list(BANDS),
        "required_date_interval": provenance["required_date_interval"],
        "snapshot_counts": {asset: len(series[asset]) for asset in ASSETS},
        "verified_object_counts": {
            asset: len(provenance["objects"][asset]) for asset in ASSETS
        },
        "missing_day_counts": {
            asset: len(provenance["missing_days"][asset]) for asset in ASSETS
        },
        "source_fingerprint": cache_metadata["source_fingerprint"],
        "cache": str(_cache_paths(cache_path)[0]),
        "cache_sha256": cache_metadata["npz_sha256"],
    }
    print(_canonical_json(report).decode("utf-8"))
    return 0


__all__ = [
    "ASSETS",
    "SYMBOLS",
    "BANDS",
    "START_DATE",
    "END_EXCLUSIVE",
    "DEFAULT_MAX_STALENESS_MS",
    "BandDepthDataError",
    "BandDepthSeries",
    "AlignedDepth",
    "parse_book_depth_rows",
    "parse_book_depth_csv",
    "parse_book_depth_archive",
    "align_depth",
    "save_band_depth_cache",
    "load_band_depth_cache",
    "build_band_depth_dataset",
]


if __name__ == "__main__":
    raise SystemExit(main())
