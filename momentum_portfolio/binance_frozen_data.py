#!/usr/bin/env python3
"""Verified Binance Vision acquisition and causal frozen-market aggregation.

This module constructs market inputs only. It contains no signal, return, position,
or PnL calculation.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.resolve()
ASSETS = ("BTC", "ETH", "SOL", "HYPE")
SYMBOLS = {asset: f"{asset}USDT" for asset in ASSETS}
BAR_SECONDS = 300
BAR_MILLISECONDS = BAR_SECONDS * 1000
TRADES_PER_GROUP = 300
PROFILE_GROUPS = 48
_COLUMNS = (
    "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
    "transact_time", "is_buyer_maker",
)
_BASE_URL = "https://data.binance.vision/"
_CACHE_SCHEMA_VERSION = 1
_CHUNK_BYTES = 1024 * 1024
_CHECKSUM_RE = re.compile(r"^([0-9a-fA-F]{64})[ \t]+\*?([^/\\\s]+)$")
_ETAG_RE = re.compile(r"^[0-9a-fA-F]{32}(?:-[1-9][0-9]*)?$")
_SINGLE_PART_ETAG_RE = re.compile(r"^[0-9a-fA-F]{32}$")


class FrozenDataError(ValueError):
    """An input cannot be proved to be the declared frozen dataset."""


@dataclass(frozen=True, slots=True)
class FrozenMarketData:
    close_timestamps: np.ndarray
    price: np.ndarray
    profile_center: np.ndarray
    profile_dispersion: np.ndarray
    trade_counts: Mapping[str, int]
    profile_group_counts: Mapping[str, int]
    provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _ObjectSpec:
    asset: str
    symbol: str
    day: str
    key: str
    url: str
    compressed_bytes: int
    etag: str


@dataclass(frozen=True, slots=True)
class _ManifestSpec:
    raw_sha256: str
    fingerprint: str
    start: date
    end_exclusive: date
    objects: tuple[_ObjectSpec, ...]
    source_id: str
    aggressor_side_rule: str


@dataclass(frozen=True, slots=True)
class _VerifiedObject:
    spec: _ObjectSpec
    archive_path: Path
    checksum_path: Path
    published_sha256: str
    checksum_sha256: str
    observed_etag: str | None


@dataclass(frozen=True, slots=True)
class _SymbolAggregate:
    bucket_opens: np.ndarray
    vwap: np.ndarray
    signed_flow: np.ndarray
    profile_close_timestamps: np.ndarray
    profile_center: np.ndarray
    profile_dispersion: np.ndarray
    trade_count: int
    profile_group_count: int
    dropped_incomplete_group_trades: int


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _plain_int(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FrozenDataError(f"{field} must be an integer >= {minimum}")
    return value


def _iso_date(value: Any, field: str) -> date:
    if not isinstance(value, str):
        raise FrozenDataError(f"{field} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise FrozenDataError(f"invalid {field}: {value!r}") from exc
    if parsed.isoformat() != value:
        raise FrozenDataError(f"non-canonical {field}: {value!r}")
    return parsed


def _dates(start: date, end: date) -> tuple[date, ...]:
    return tuple(start + timedelta(days=i) for i in range((end - start).days))


def _expected_key(symbol: str, day: str) -> str:
    name = f"{symbol}-aggTrades-{day}.zip"
    return f"data/futures/um/daily/aggTrades/{symbol}/{name}"


def _object_url(value: Any, key: str) -> str:
    expected = urllib.parse.urljoin(_BASE_URL, key)
    if value != expected or not isinstance(value, str):
        raise FrozenDataError("object URL does not exactly match its Binance object key")
    parsed = urllib.parse.urlsplit(value)
    if (parsed.scheme != "https" or parsed.netloc != "data.binance.vision"
            or parsed.path != "/" + key or parsed.query or parsed.fragment
            or parsed.username is not None or parsed.password is not None):
        raise FrozenDataError(f"invalid Binance object URL: {value!r}")
    return value


def _validate_manifest(document: Mapping[str, Any], *, raw_sha256: str | None = None,
                       enforce_frozen_window: bool = False) -> _ManifestSpec:
    """Validate the loader manifest exactly, without sorting or repairing it."""
    if not isinstance(document, Mapping) or not isinstance(document.get("loader_manifest"), Mapping):
        raise FrozenDataError("manifest has no loader_manifest object")
    loader = document["loader_manifest"]
    exact = {
        "contract_version": 1,
        "source_id": "binance_vision_usdm_daily_aggtrades",
        "archive_format": "ZIP containing one CSV",
        "price_column": "price",
        "base_quantity_column": "quantity",
        "timestamp_column": "transact_time",
        "timestamp_unit": "milliseconds since Unix epoch UTC",
        "object_granularity": "one UTC day per symbol",
        "object_integrity": "Verify the adjacent .CHECKSUM published by Binance before parsing the full archive.",
        "aggressor_side_rule": "is_buyer_maker=false is buyer-initiated (+quantity); true is seller-initiated (-quantity)",
    }
    for field, expected in exact.items():
        if loader.get(field) != expected:
            raise FrozenDataError(f"manifest {field} is missing or substituted")
    if tuple(loader.get("columns", ())) != _COLUMNS:
        raise FrozenDataError("manifest aggTrades columns are missing, reordered, or substituted")
    symbols = loader.get("symbols")
    if (not isinstance(symbols, Mapping) or set(symbols) != set(ASSETS)
            or any(symbols.get(asset) != SYMBOLS[asset] for asset in ASSETS)):
        raise FrozenDataError("manifest symbols are missing or substituted")
    interval = loader.get("required_date_interval")
    if not isinstance(interval, Mapping):
        raise FrozenDataError("manifest required_date_interval is missing")
    start = _iso_date(interval.get("start"), "required_date_interval.start")
    end = _iso_date(interval.get("end_exclusive"), "required_date_interval.end_exclusive")
    if end <= start:
        raise FrozenDataError("required date interval is empty or reversed")
    if enforce_frozen_window and (start.isoformat(), end.isoformat()) != ("2026-04-01", "2026-08-01"):
        raise FrozenDataError("repository manifest must contain only April warmup and May-July folds")
    if enforce_frozen_window:
        frozen = document.get("frozen_window")
        expected_folds = [
            {
                "fold": 1,
                "start_utc": "2026-05-01T00:00:00Z",
                "end_exclusive_utc": "2026-06-01T00:00:00Z",
            },
            {
                "fold": 2,
                "start_utc": "2026-06-01T00:00:00Z",
                "end_exclusive_utc": "2026-07-01T00:00:00Z",
            },
            {
                "fold": 3,
                "start_utc": "2026-07-01T00:00:00Z",
                "end_exclusive_utc": "2026-08-01T00:00:00Z",
            },
        ]
        if (
            not isinstance(frozen, Mapping)
            or frozen.get("warmup_start_utc") != "2026-04-01T00:00:00Z"
            or frozen.get("scored_start_utc") != "2026-05-01T00:00:00Z"
            or frozen.get("scored_end_exclusive_utc") != "2026-08-01T00:00:00Z"
            or frozen.get("outcome_status") != "UNSEEN"
            or frozen.get("folds") != expected_folds
        ):
            raise FrozenDataError("repository warmup/scored fold boundaries are substituted")
    raw_objects = loader.get("objects")
    if not isinstance(raw_objects, list):
        raise FrozenDataError("manifest objects must be a list")
    expected_pairs = [(asset, day.isoformat()) for asset in ASSETS for day in _dates(start, end)]
    if len(raw_objects) != len(expected_pairs):
        raise FrozenDataError("manifest is missing or duplicates required daily objects")
    objects: list[_ObjectSpec] = []
    seen: set[str] = set()
    for i, (raw, (asset, day)) in enumerate(zip(raw_objects, expected_pairs)):
        if not isinstance(raw, Mapping):
            raise FrozenDataError(f"manifest object {i} is malformed")
        symbol = SYMBOLS[asset]
        if raw.get("symbol") != symbol or raw.get("date") != day:
            raise FrozenDataError(f"manifest object {i} is missing, duplicated, or reordered")
        _iso_date(day, f"objects[{i}].date")
        key = _expected_key(symbol, day)
        if raw.get("key") != key or key in seen:
            raise FrozenDataError(f"manifest object {i} key is duplicated or substituted")
        seen.add(key)
        url = _object_url(raw.get("url"), key)
        size = _plain_int(raw.get("compressed_bytes"), f"objects[{i}].compressed_bytes", 1)
        raw_etag = raw.get("etag")
        if not isinstance(raw_etag, str) or not _ETAG_RE.fullmatch(raw_etag):
            raise FrozenDataError(f"objects[{i}].etag is missing or malformed")
        etag = raw_etag.lower()
        objects.append(_ObjectSpec(asset, symbol, day, key, url, size, etag))
    fingerprint = hashlib.sha256(_canonical_json(document)).hexdigest()
    raw_sha256 = fingerprint if raw_sha256 is None else raw_sha256
    if not isinstance(raw_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_sha256):
        raise FrozenDataError("manifest raw SHA-256 is malformed")
    return _ManifestSpec(raw_sha256, fingerprint, start, end, tuple(objects),
                         exact["source_id"], exact["aggressor_side_rule"])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_digests(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def _normalise_etag(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    return value.lower()


def _parse_checksum(payload: bytes, filename: str) -> str:
    try:
        lines = [line for line in payload.decode("ascii").splitlines() if line]
    except UnicodeDecodeError as exc:
        raise FrozenDataError("Binance checksum is not ASCII") from exc
    match = _CHECKSUM_RE.fullmatch(lines[0]) if len(lines) == 1 else None
    if match is None or match.group(2) != filename:
        raise FrozenDataError("Binance checksum is malformed or names a substituted object")
    return match.group(1).lower()


def _atomic_bytes(path: Path, payload: bytes) -> None:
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
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, _canonical_json(value) + b"\n")


def _response(url: str, expected_size: int | None = None, *, method: str = "GET"):
    request = urllib.request.Request(url, headers={
        "User-Agent": "momentum-portfolio-frozen-replay/1", "Accept-Encoding": "identity"
    }, method=method)
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FrozenDataError(f"failed to acquire {url}: {exc}") from exc
    status = getattr(response, "status", None)
    if status != 200 or response.geturl() != url:
        final = response.geturl()
        response.close()
        raise FrozenDataError(f"unexpected response status/final URL: {status!r}, {final!r}")
    length = response.headers.get("Content-Length")
    if length is not None:
        try:
            length_int = int(length)
        except ValueError as exc:
            response.close()
            raise FrozenDataError(f"malformed Content-Length for {url}") from exc
        if expected_size is not None and length_int != expected_size:
            response.close()
            raise FrozenDataError(f"server byte size does not match manifest for {url}")
    return response


def _verify_remote_etag(spec: _ObjectSpec) -> str:
    with _response(spec.url, spec.compressed_bytes, method="HEAD") as response:
        observed = _normalise_etag(response.headers.get("ETag"))
    if observed is None or not _ETAG_RE.fullmatch(observed) or observed != spec.etag:
        raise FrozenDataError(f"server ETag is missing, malformed, or does not match {spec.key}")
    return observed


def _download_checksum(spec: _ObjectSpec, path: Path) -> bytes:
    with _response(spec.url + ".CHECKSUM") as response:
        payload = response.read(4097)
    if len(payload) > 4096:
        raise FrozenDataError(f"oversized checksum for {spec.key}")
    _parse_checksum(payload, Path(spec.key).name)
    _atomic_bytes(path, payload)
    return payload


def _download_archive(spec: _ObjectSpec, path: Path, published_sha256: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with _response(spec.url, spec.compressed_bytes) as response:
            observed = _normalise_etag(response.headers.get("ETag"))
            if (observed is None or not _ETAG_RE.fullmatch(observed)
                    or observed != spec.etag):
                raise FrozenDataError(f"server ETag is missing, malformed, or does not match {spec.key}")
            sha256 = hashlib.sha256()
            md5 = hashlib.md5(usedforsecurity=False)
            total = 0
            with os.fdopen(fd, "wb") as handle:
                while chunk := response.read(_CHUNK_BYTES):
                    total += len(chunk)
                    if total > spec.compressed_bytes:
                        raise FrozenDataError(f"archive exceeds pinned byte size for {spec.key}")
                    sha256.update(chunk)
                    md5.update(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        if total != spec.compressed_bytes:
            raise FrozenDataError(f"archive size does not match {spec.key}")
        if (_SINGLE_PART_ETAG_RE.fullmatch(spec.etag)
                and md5.hexdigest() != spec.etag):
            raise FrozenDataError(f"archive MD5 does not match pinned ETag for {spec.key}")
        if sha256.hexdigest() != published_sha256:
            raise FrozenDataError(f"archive fails Binance SHA-256 checksum for {spec.key}")
        os.replace(temporary_path, path)
        return observed
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_cached_acquisition(spec: _ObjectSpec, archive: Path, checksum: Path,
                                 metadata_path: Path) -> _VerifiedObject:
    if not archive.is_file() or not checksum.is_file() or not metadata_path.is_file():
        raise FrozenDataError(f"missing complete acquisition metadata for {spec.key}")
    if archive.stat().st_size != spec.compressed_bytes:
        raise FrozenDataError(f"cached archive size does not match {spec.key}")
    payload = checksum.read_bytes()
    if len(payload) > 4096:
        raise FrozenDataError(f"cached checksum is oversized for {spec.key}")
    published = _parse_checksum(payload, archive.name)
    archive_sha256, archive_md5 = _archive_digests(archive)
    if (_SINGLE_PART_ETAG_RE.fullmatch(spec.etag)
            and archive_md5 != spec.etag):
        raise FrozenDataError(f"cached archive MD5 does not match pinned ETag for {spec.key}")
    if archive_sha256 != published:
        raise FrozenDataError(f"cached archive fails Binance checksum for {spec.key}")
    checksum_sha = hashlib.sha256(payload).hexdigest()
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FrozenDataError(f"malformed acquisition metadata for {spec.key}") from exc
    fields = {
        "key", "url", "compressed_bytes", "pinned_etag", "observed_etag",
        "published_sha256", "checksum_url", "checksum_sha256",
    }
    pinned = {
        "key": spec.key,
        "url": spec.url,
        "compressed_bytes": spec.compressed_bytes,
        "pinned_etag": spec.etag,
        "published_sha256": published,
        "checksum_url": spec.url + ".CHECKSUM",
        "checksum_sha256": checksum_sha,
    }
    if (not isinstance(metadata, Mapping) or set(metadata) != fields
            or any(metadata.get(key) != value for key, value in pinned.items())):
        raise FrozenDataError(f"substituted acquisition metadata for {spec.key}")
    observed = metadata.get("observed_etag")
    if (not isinstance(observed, str) or not _ETAG_RE.fullmatch(observed)
            or observed != spec.etag):
        raise FrozenDataError(f"invalid cached ETag for {spec.key}")
    return _VerifiedObject(spec, archive, checksum, published, checksum_sha, observed)


def _acquire_and_verify_object(spec: _ObjectSpec, object_root: Path, *, acquire: bool) -> _VerifiedObject:
    if not isinstance(spec.etag, str) or not _ETAG_RE.fullmatch(spec.etag):
        raise FrozenDataError(f"pinned ETag is missing or malformed for {spec.key}")
    archive = object_root / spec.key
    checksum = archive.with_name(archive.name + ".CHECKSUM")
    metadata_path = archive.with_name(archive.name + ".metadata.json")
    single_part = _SINGLE_PART_ETAG_RE.fullmatch(spec.etag) is not None

    # A single-part S3 ETag independently pins the ZIP's MD5, so cached bytes
    # can be revalidated offline. Multipart ETags are not content MD5s: without
    # a separate pinned checksum registry they must be refreshed against Binance.
    if not single_part:
        if not acquire:
            raise FrozenDataError(
                f"multipart ETag for {spec.key} cannot be verified offline "
                "without an independent checksum registry"
            )
        observed = _verify_remote_etag(spec)
        payload = _download_checksum(spec, checksum)
        published = _parse_checksum(payload, archive.name)
        checksum_sha = hashlib.sha256(payload).hexdigest()
        if (not archive.is_file() or archive.stat().st_size != spec.compressed_bytes
                or _sha256_file(archive) != published):
            observed = _download_archive(spec, archive, published)
        _atomic_json(metadata_path, {
            "key": spec.key,
            "url": spec.url,
            "compressed_bytes": spec.compressed_bytes,
            "pinned_etag": spec.etag,
            "observed_etag": observed,
            "published_sha256": published,
            "checksum_url": spec.url + ".CHECKSUM",
            "checksum_sha256": checksum_sha,
        })
        return _validate_cached_acquisition(spec, archive, checksum, metadata_path)

    if metadata_path.exists():
        try:
            return _validate_cached_acquisition(spec, archive, checksum, metadata_path)
        except FrozenDataError:
            if not acquire:
                raise
    elif not acquire:
        raise FrozenDataError(f"missing complete acquisition metadata for {spec.key}")

    # Local ZIP/CHECKSUM pairs without acquisition metadata are not a trust
    # root. Replace both from their pinned HTTPS URLs rather than blessing them.
    payload = _download_checksum(spec, checksum)
    published = _parse_checksum(payload, archive.name)
    checksum_sha = hashlib.sha256(payload).hexdigest()
    observed = _download_archive(spec, archive, published)
    metadata = {
        "key": spec.key,
        "url": spec.url,
        "compressed_bytes": spec.compressed_bytes,
        "pinned_etag": spec.etag,
        "observed_etag": observed,
        "published_sha256": published,
        "checksum_url": spec.url + ".CHECKSUM",
        "checksum_sha256": checksum_sha,
    }
    _atomic_json(metadata_path, metadata)
    return _validate_cached_acquisition(spec, archive, checksum, metadata_path)




def _csv_int(value: str, field: str, key: str, row: int) -> int:
    if not value or value.strip() != value or not value.isascii():
        raise FrozenDataError(f"malformed {field} in {key} row {row}")
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise FrozenDataError(f"malformed {field} in {key} row {row}") from exc
    if parsed < 0:
        raise FrozenDataError(f"negative {field} in {key} row {row}")
    return parsed


def _csv_float(value: str, field: str, key: str, row: int) -> float:
    if not value or value.strip() != value or not value.isascii():
        raise FrozenDataError(f"malformed {field} in {key} row {row}")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise FrozenDataError(f"malformed {field} in {key} row {row}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise FrozenDataError(f"non-positive or non-finite {field} in {key} row {row}")
    return parsed


def _iter_archive_rows(item: _VerifiedObject) -> Iterator[tuple[int, float, float, int, bool]]:
    spec = item.spec
    member = Path(spec.key).name.removesuffix(".zip") + ".csv"
    day_start = int(datetime.combine(date.fromisoformat(spec.day), datetime.min.time(),
                                     tzinfo=timezone.utc).timestamp() * 1000)
    day_end = day_start + 86_400_000
    try:
        with zipfile.ZipFile(item.archive_path) as archive:
            infos = archive.infolist()
            if len(infos) != 1 or infos[0].filename != member or infos[0].is_dir():
                raise FrozenDataError(f"archive member is missing, duplicated, or substituted for {spec.key}")
            info = infos[0]
            if info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise FrozenDataError(f"encrypted or unsupported ZIP member for {spec.key}")
            with archive.open(info) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
                reader = csv.reader(text, strict=True)
                try:
                    header = next(reader)
                except StopIteration as exc:
                    raise FrozenDataError(f"empty CSV in {spec.key}") from exc
                if tuple(header) != _COLUMNS:
                    raise FrozenDataError(f"CSV columns are missing, reordered, or substituted in {spec.key}")
                count = 0
                for row_number, row in enumerate(reader, 2):
                    if len(row) != 7:
                        raise FrozenDataError(f"expected seven columns in {spec.key} row {row_number}")
                    agg_id = _csv_int(row[0], "agg_trade_id", spec.key, row_number)
                    price = _csv_float(row[1], "price", spec.key, row_number)
                    quantity = _csv_float(row[2], "quantity", spec.key, row_number)
                    first_id = _csv_int(row[3], "first_trade_id", spec.key, row_number)
                    last_id = _csv_int(row[4], "last_trade_id", spec.key, row_number)
                    transact_time = _csv_int(row[5], "transact_time", spec.key, row_number)
                    if first_id > last_id:
                        raise FrozenDataError(f"reversed trade-id range in {spec.key} row {row_number}")
                    if row[6] == "true":
                        buyer_maker = True
                    elif row[6] == "false":
                        buyer_maker = False
                    else:
                        raise FrozenDataError(f"malformed is_buyer_maker in {spec.key} row {row_number}")
                    if not day_start <= transact_time < day_end:
                        raise FrozenDataError(f"out-of-day transact_time in {spec.key} row {row_number}")
                    count += 1
                    yield agg_id, price, quantity, transact_time, buyer_maker
                if count == 0:
                    raise FrozenDataError(f"CSV contains no aggTrades in {spec.key}")
    except FrozenDataError:
        raise
    except (OSError, UnicodeError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise FrozenDataError(f"malformed ZIP/CSV for {spec.key}: {exc}") from exc


def _aggregate_symbol(verified_objects: Sequence[_VerifiedObject], *, start_ms: int,
                      end_ms: int) -> _SymbolAggregate:
    """Stream a continuous symbol interval using only bounded trade/profile state."""
    if not verified_objects:
        raise FrozenDataError("cannot aggregate an empty symbol interval")
    bucket_opens: list[int] = []
    vwaps: list[float] = []
    flows: list[float] = []
    profile_closes: list[int] = []
    centers: list[float] = []
    dispersions: list[float] = []
    current_bucket: int | None = None
    bucket_qty = bucket_notional = bucket_flow = 0.0
    previous_pair: tuple[int, int] | None = None
    previous_id: int | None = None
    trade_count = 0
    group_count = group_trades = 0
    group_high = group_low = group_close = group_volume = 0.0
    window: deque[tuple[float, float]] = deque()
    weight = weighted = weighted2 = 0.0
    visible_center = visible_dispersion = math.nan
    next_close = start_ms + BAR_MILLISECONDS

    def emit_before(transact_time: int) -> None:
        nonlocal next_close
        while next_close < transact_time and next_close <= end_ms:
            profile_closes.append(next_close // 1000)
            centers.append(visible_center)
            dispersions.append(visible_dispersion)
            next_close += BAR_MILLISECONDS

    for item in verified_objects:
        for agg_id, price, quantity, transact_time, buyer_maker in _iter_archive_rows(item):
            pair = (transact_time, agg_id)
            if previous_pair is not None and pair <= previous_pair:
                raise FrozenDataError(f"duplicate or reordered aggTrade in {item.spec.key}")
            if previous_id is not None and agg_id != previous_id + 1:
                raise FrozenDataError(f"missing, duplicate, or reordered agg_trade_id in {item.spec.key}")
            if not start_ms <= transact_time < end_ms:
                raise FrozenDataError(f"aggTrade outside acquisition interval in {item.spec.key}")
            emit_before(transact_time)
            bucket = (transact_time // BAR_MILLISECONDS) * BAR_SECONDS
            if current_bucket is None:
                current_bucket = bucket
            elif bucket != current_bucket:
                if bucket < current_bucket or bucket_qty <= 0.0:
                    raise FrozenDataError(f"reordered or empty five-minute bucket in {item.spec.key}")
                bucket_opens.append(current_bucket)
                vwaps.append(bucket_notional / bucket_qty)
                flows.append(bucket_flow)
                current_bucket = bucket
                bucket_qty = bucket_notional = bucket_flow = 0.0
            bucket_qty += quantity
            bucket_notional += price * quantity
            bucket_flow += -quantity if buyer_maker else quantity

            if group_trades == 0:
                group_high = group_low = group_close = price
                group_volume = quantity
            else:
                group_high = max(group_high, price)
                group_low = min(group_low, price)
                group_close = price
                group_volume += quantity
            group_trades += 1
            if group_trades == TRADES_PER_GROUP:
                typical = (group_high + group_low + group_close) / 3.0
                if len(window) == PROFILE_GROUPS:
                    old_typical, old_volume = window.popleft()
                    weight -= old_volume
                    weighted -= old_typical * old_volume
                    weighted2 -= old_typical * old_typical * old_volume
                window.append((typical, group_volume))
                weight += group_volume
                weighted += typical * group_volume
                weighted2 += typical * typical * group_volume
                group_count += 1
                if len(window) == PROFILE_GROUPS:
                    visible_center = weighted / weight
                    variance = weighted2 / weight - visible_center * visible_center
                    visible_dispersion = math.sqrt(max(variance, 1e-12)) / visible_center
                group_trades = 0
                group_high = group_low = group_close = group_volume = 0.0
            previous_pair, previous_id = pair, agg_id
            trade_count += 1
    if trade_count == 0 or current_bucket is None or bucket_qty <= 0.0:
        raise FrozenDataError("symbol interval contains no usable aggTrades")
    bucket_opens.append(current_bucket)
    vwaps.append(bucket_notional / bucket_qty)
    flows.append(bucket_flow)
    while next_close <= end_ms:
        profile_closes.append(next_close // 1000)
        centers.append(visible_center)
        dispersions.append(visible_dispersion)
        next_close += BAR_MILLISECONDS
    return _SymbolAggregate(
        np.asarray(bucket_opens, dtype=np.int64), np.asarray(vwaps, dtype=np.float64),
        np.asarray(flows, dtype=np.float64), np.asarray(profile_closes, dtype=np.int64),
        np.asarray(centers, dtype=np.float64), np.asarray(dispersions, dtype=np.float64),
        trade_count, group_count, group_trades,
    )


def _timestamp_ms(day: date) -> int:
    return int(datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000)


def _build_market_data(spec: _ManifestSpec, verified: Sequence[_VerifiedObject]) -> FrozenMarketData:
    by_asset: dict[str, list[_VerifiedObject]] = {asset: [] for asset in ASSETS}
    for item in verified:
        by_asset[item.spec.asset].append(item)
    start_ms, end_ms = _timestamp_ms(spec.start), _timestamp_ms(spec.end_exclusive)
    aggregate = {asset: _aggregate_symbol(by_asset[asset], start_ms=start_ms, end_ms=end_ms)
                 for asset in ASSETS}
    common = aggregate[ASSETS[0]].bucket_opens
    for asset in ASSETS[1:]:
        common = np.intersect1d(common, aggregate[asset].bucket_opens, assume_unique=True)
    if not common.size:
        raise FrozenDataError("four symbols have no aligned five-minute VWAP buckets")
    if (spec.start.isoformat(), spec.end_exclusive.isoformat()) == (
        "2026-04-01",
        "2026-08-01",
    ):
        expected = np.arange(
            start_ms // 1000,
            end_ms // 1000,
            BAR_SECONDS,
            dtype=np.int64,
        )
        for asset in ASSETS:
            if not np.array_equal(aggregate[asset].bucket_opens, expected):
                raise FrozenDataError(
                    f"{asset} is missing or duplicates a frozen five-minute VWAP bucket"
                )
    closes = common + BAR_SECONDS
    prices: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    dispersions: list[np.ndarray] = []
    for asset in ASSETS:
        item = aggregate[asset]
        indices = np.searchsorted(item.bucket_opens, common)
        if np.any(indices >= item.bucket_opens.size) or not np.array_equal(item.bucket_opens[indices], common):
            raise FrozenDataError(f"failed to align VWAP buckets for {asset}")
        prices.append(item.vwap[indices])
        pindices = np.searchsorted(item.profile_close_timestamps, closes)
        if (np.any(pindices >= item.profile_close_timestamps.size)
                or not np.array_equal(item.profile_close_timestamps[pindices], closes)):
            raise FrozenDataError(f"failed to align profile states for {asset}")
        centers.append(item.profile_center[pindices])
        dispersions.append(item.profile_dispersion[pindices])
    checksums = {item.spec.key: item.published_sha256 for item in verified}
    objects = [{"asset": item.spec.asset, "symbol": item.spec.symbol, "date": item.spec.day,
                "key": item.spec.key, "url": item.spec.url,
                "compressed_bytes": item.spec.compressed_bytes,
                "pinned_etag": item.spec.etag, "observed_etag": item.observed_etag,
                "checksum_url": item.spec.url + ".CHECKSUM",
                "published_sha256": item.published_sha256,
                "checksum_sha256": item.checksum_sha256} for item in verified]
    trade_counts = {asset: aggregate[asset].trade_count for asset in ASSETS}
    group_counts = {asset: aggregate[asset].profile_group_count for asset in ASSETS}
    provenance: dict[str, Any] = {
        "source_id": spec.source_id, "market": "Binance Vision USD-M futures aggTrades",
        "manifest_sha256": spec.raw_sha256, "manifest_fingerprint": spec.fingerprint,
        "manifest_object_count": len(spec.objects), "verified_archive_count": len(verified),
        "all_checksums_verified": len(verified) == len(spec.objects),
        "archive_checksums": checksums, "objects": objects, "asset_order": list(ASSETS),
        "required_date_interval": {"start": spec.start.isoformat(),
                                     "end_exclusive": spec.end_exclusive.isoformat()},
        "five_minute_bar_seconds": BAR_SECONDS,
        "profile_group_size_aggtrades": TRADES_PER_GROUP,
        "profile_lookback_completed_groups": PROFILE_GROUPS,
        "profile_visibility": "group final transact_time <= five-minute close timestamp",
        "aggressor_side_rule": spec.aggressor_side_rule,
        "trade_counts": trade_counts, "profile_group_counts": group_counts,
        "dropped_final_incomplete_group_trades": {
            asset: aggregate[asset].dropped_incomplete_group_trades for asset in ASSETS},
    }
    return _freeze_market_data(closes, np.column_stack(prices), np.column_stack(centers),
                               np.column_stack(dispersions), trade_counts, group_counts,
                               provenance, spec)


def _readonly(value: np.ndarray, dtype: Any) -> np.ndarray:
    result = np.ascontiguousarray(value, dtype=dtype)
    result.setflags(write=False)
    return result


def _freeze_market_data(close_timestamps: np.ndarray, price: np.ndarray,
                        profile_center: np.ndarray, profile_dispersion: np.ndarray,
                        trade_counts: Mapping[str, int], group_counts: Mapping[str, int],
                        provenance: Mapping[str, Any], spec: _ManifestSpec) -> FrozenMarketData:
    timestamps = _readonly(close_timestamps, np.int64)
    prices = _readonly(price, np.float64)
    centers = _readonly(profile_center, np.float64)
    dispersions = _readonly(profile_dispersion, np.float64)
    if timestamps.ndim != 1 or not timestamps.size or np.any(np.diff(timestamps) <= 0):
        raise FrozenDataError("close timestamps are empty, duplicated, or reordered")
    shape = (timestamps.size, len(ASSETS))
    if prices.shape != shape or centers.shape != shape or dispersions.shape != shape:
        raise FrozenDataError("market arrays have invalid shapes or asset columns")
    if np.any(timestamps % BAR_SECONDS):
        raise FrozenDataError("timestamps are not Unix five-minute closes")
    start, end = _timestamp_ms(spec.start) // 1000, _timestamp_ms(spec.end_exclusive) // 1000
    if timestamps[0] <= start or timestamps[-1] > end:
        raise FrozenDataError("timestamps lie outside acquisition interval")
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise FrozenDataError("VWAP prices are non-positive or non-finite")
    finite_c, finite_d = np.isfinite(centers), np.isfinite(dispersions)
    if (np.any(~finite_c & ~np.isnan(centers)) or np.any(centers[finite_c] <= 0)
            or np.any(~finite_d & ~np.isnan(dispersions)) or np.any(dispersions[finite_d] < 0)
            or not np.array_equal(np.isnan(centers), np.isnan(dispersions))):
        raise FrozenDataError("profile states are malformed")
    if set(trade_counts) != set(ASSETS) or set(group_counts) != set(ASSETS):
        raise FrozenDataError("count maps must contain exactly ASSETS")
    counts, groups = {}, {}
    for asset in ASSETS:
        counts[asset] = _plain_int(trade_counts[asset], f"trade_counts.{asset}", 1)
        groups[asset] = _plain_int(group_counts[asset], f"profile_group_counts.{asset}")
        if groups[asset] != counts[asset] // TRADES_PER_GROUP:
            raise FrozenDataError(f"profile group count is inconsistent for {asset}")
    return FrozenMarketData(timestamps, prices, centers, dispersions, counts, groups,
                            dict(provenance))


def _save_cache(path: Path, metadata_path: Path, data: FrozenMarketData,
                spec: _ManifestSpec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, close_timestamps=data.close_timestamps, price=data.price,
                                profile_center=data.profile_center,
                                profile_dispersion=data.profile_dispersion)
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha256_file(temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise
    _atomic_json(metadata_path, {
        "cache_schema_version": _CACHE_SCHEMA_VERSION, "manifest_sha256": spec.raw_sha256,
        "manifest_fingerprint": spec.fingerprint, "npz_sha256": digest,
        "trade_counts": dict(data.trade_counts),
        "profile_group_counts": dict(data.profile_group_counts),
        "provenance": dict(data.provenance),
    })



def _cache_base(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is None:
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
        base = base / "momentum_portfolio" / "binance_frozen_data"
    else:
        base = Path(cache_dir).expanduser()
    resolved = base.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError:
        return resolved
    raise FrozenDataError("Binance data cache must be outside the repository")


def load_frozen_market_data(
    manifest_path: str | os.PathLike[str] = HERE / "untouched_window_assessment.json",
    cache_dir: str | os.PathLike[str] | None = None,
    acquire: bool = True,
) -> FrozenMarketData:
    """Rebuild frozen market data from independently verified Binance archives."""
    path = Path(manifest_path).expanduser().resolve()
    try:
        raw = path.read_bytes()
        document = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FrozenDataError(f"cannot read valid manifest {path}: {exc}") from exc
    spec = _validate_manifest(
        document, raw_sha256=hashlib.sha256(raw).hexdigest(),
        enforce_frozen_window=path == (HERE / "untouched_window_assessment.json").resolve(),
    )
    base = _cache_base(cache_dir) / spec.fingerprint
    compact, metadata = base / "frozen_market_data.npz", base / "frozen_market_data.json"
    verified = [_acquire_and_verify_object(item, base / "objects", acquire=bool(acquire))
                for item in spec.objects]
    if len(verified) != len(spec.objects):
        raise FrozenDataError("not every manifest object was verified")
    data = _build_market_data(spec, verified)
    _save_cache(compact, metadata, data, spec)
    return data


__all__ = ["ASSETS", "SYMBOLS", "FrozenMarketData", "load_frozen_market_data"]
