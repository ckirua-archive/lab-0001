"""Binance Vision client: UM-first with CM fallback on 404."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from io import BytesIO
import hashlib
import re
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, LargeZipFile, ZipFile

from .symbols import cm_symbol_for_um, validate_symbol

Market = Literal["um", "cm"]
Cadence = Literal["daily", "monthly"]
Dataset = Literal[
    "aggTrades",
    "bookDepth",
    "liquidationSnapshot",
    "metrics",
    "fundingRate",
]

_BASE = "https://data.binance.vision/data/futures"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_MONTH_RE = re.compile(r"\d{4}-\d{2}\Z")

DAILY_DATASETS: frozenset[str] = frozenset(
    {"aggTrades", "bookDepth", "liquidationSnapshot", "metrics"}
)
MONTHLY_DATASETS: frozenset[str] = frozenset({"fundingRate"})
ALL_DATASETS: frozenset[str] = DAILY_DATASETS | MONTHLY_DATASETS


class VisionArchiveStatus(StrEnum):
    AVAILABLE = "available"
    MISSING = "missing"


class VisionTransportError(RuntimeError):
    """Network/HTTP failure fetching a Vision archive."""


class VisionArchiveSchemaError(RuntimeError):
    """Response was not a usable ZIP containing one CSV."""


class VisionChecksumError(RuntimeError):
    """Archive bytes did not match the published CHECKSUM."""


@dataclass(frozen=True, slots=True)
class VisionArchive:
    url: str
    market: Market
    symbol: str
    day: date | None
    month: str | None
    dataset: Dataset
    status: VisionArchiveStatus
    csv_bytes: bytes | None
    member_name: str | None
    checksum_ok: bool | None = None


def _validate_day(value: date | str) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a date, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise ValueError("day must be an ISO calendar date in YYYY-MM-DD form")
    return date.fromisoformat(value)


def _validate_month(value: str) -> str:
    if not isinstance(value, str) or not _MONTH_RE.fullmatch(value):
        raise ValueError("month must be YYYY-MM")
    return value


def _validate_dataset(dataset: str) -> Dataset:
    if dataset not in ALL_DATASETS:
        options = ", ".join(sorted(ALL_DATASETS))
        raise ValueError(f"dataset must be one of: {options}")
    return dataset  # type: ignore[return-value]


def build_vision_url(
    market: Market,
    symbol: str,
    dataset: str,
    *,
    day: date | str | None = None,
    month: str | None = None,
) -> str:
    """Construct a Binance Vision futures archive URL."""
    normalized_symbol = validate_symbol(symbol)
    normalized_dataset = _validate_dataset(dataset)
    if normalized_dataset in MONTHLY_DATASETS:
        if month is None and day is not None:
            d = _validate_day(day)
            month = f"{d.year:04d}-{d.month:02d}"
        if month is None:
            raise ValueError("fundingRate requires month or day")
        month_text = _validate_month(month)
        filename = f"{normalized_symbol}-{normalized_dataset}-{month_text}.zip"
        return (
            f"{_BASE}/{market}/monthly/{normalized_dataset}/"
            f"{normalized_symbol}/{filename}"
        )

    if day is None:
        raise ValueError(f"{normalized_dataset} requires day")
    day_text = _validate_day(day).isoformat()
    filename = f"{normalized_symbol}-{normalized_dataset}-{day_text}.zip"
    return (
        f"{_BASE}/{market}/daily/{normalized_dataset}/"
        f"{normalized_symbol}/{filename}"
    )


def _response_status(response: object) -> int | None:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        status = getcode() if callable(getcode) else None
    if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
        raise VisionTransportError(f"archive response has invalid HTTP status {status!r}")
    return status


def _response_bytes(response: object) -> bytes:
    if isinstance(response, bytes):
        return response
    if isinstance(response, bytearray):
        return bytes(response)
    reader = getattr(response, "read", None)
    if not callable(reader):
        raise TypeError("transport must return bytes or an HTTP response with read()")
    payload = reader()
    if isinstance(payload, bytearray):
        return bytes(payload)
    if not isinstance(payload, bytes):
        raise TypeError("HTTP response read() must return bytes")
    return payload


def _csv_member(payload: bytes) -> tuple[str, bytes]:
    try:
        with ZipFile(BytesIO(payload)) as archive:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir() and member.filename.lower().endswith(".csv")
            ]
            if len(members) != 1:
                raise VisionArchiveSchemaError(
                    "archive ZIP must contain exactly one non-directory CSV member"
                )
            member = members[0]
            return member.filename, archive.read(member)
    except VisionArchiveSchemaError:
        raise
    except (BadZipFile, LargeZipFile, OSError) as exc:
        raise VisionArchiveSchemaError("archive response is not a readable ZIP") from exc


def _fetch_one(
    url: str,
    *,
    market: Market,
    symbol: str,
    dataset: Dataset,
    day: date | None,
    month: str | None,
    transport: Callable[[str], object],
    verify_checksum: bool,
) -> VisionArchive:
    try:
        response = transport(url)
    except HTTPError as exc:
        if exc.code == 404:
            return VisionArchive(
                url, market, symbol, day, month, dataset,
                VisionArchiveStatus.MISSING, None, None, None,
            )
        raise VisionTransportError(f"Binance Vision returned HTTP status {exc.code}") from exc
    except (URLError, OSError) as exc:
        raise VisionTransportError("unable to fetch Binance Vision archive") from exc

    status = _response_status(response)
    if status == 404:
        return VisionArchive(
            url, market, symbol, day, month, dataset,
            VisionArchiveStatus.MISSING, None, None, None,
        )
    if status is not None and not 200 <= status < 300:
        raise VisionTransportError(f"Binance Vision returned HTTP status {status}")

    try:
        payload = _response_bytes(response)
    except (TypeError, OSError) as exc:
        raise VisionTransportError("Binance Vision archive response could not be read") from exc

    checksum_ok: bool | None = None
    if verify_checksum:
        checksum_ok = _verify_checksum(url, payload, transport)

    member_name, csv_bytes = _csv_member(payload)
    return VisionArchive(
        url, market, symbol, day, month, dataset,
        VisionArchiveStatus.AVAILABLE, csv_bytes, member_name, checksum_ok,
    )


def _verify_checksum(
    zip_url: str,
    payload: bytes,
    transport: Callable[[str], object],
) -> bool | None:
    """Verify ``.CHECKSUM`` when present. Missing checksum file → None."""
    checksum_url = f"{zip_url}.CHECKSUM"
    try:
        response = transport(checksum_url)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise VisionTransportError(
            f"Binance Vision CHECKSUM returned HTTP status {exc.code}"
        ) from exc
    except (URLError, OSError):
        return None

    status = _response_status(response)
    if status == 404:
        return None
    if status is not None and not 200 <= status < 300:
        raise VisionTransportError(f"Binance Vision CHECKSUM returned HTTP status {status}")

    text = _response_bytes(response).decode("utf-8", errors="replace").strip()
    # Format: "<sha256>  <filename>" or bare hash.
    published = text.split()[0].lower() if text else ""
    if len(published) != 64 or any(c not in "0123456789abcdef" for c in published):
        raise VisionChecksumError("CHECKSUM file has unexpected format")
    actual = hashlib.sha256(payload).hexdigest()
    if actual != published:
        raise VisionChecksumError("archive SHA-256 does not match CHECKSUM")
    return True


def fetch_archive(
    symbol: str,
    dataset: Dataset,
    *,
    day: date | str | None = None,
    month: str | None = None,
    prefer_market: Market = "um",
    allow_cm_fallback: bool = True,
    cm_symbol: str | None = None,
    transport: Callable[[str], object] | None = None,
    timeout: float = 60.0,
    verify_checksum: bool = True,
) -> VisionArchive:
    """Fetch one Vision archive, trying UM first then CM on 404.

    Every successful result records ``market=um|cm``. A 404 on both markets
    (or UM-only when fallback is disabled / no CM symbol) returns MISSING.
    """
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number")

    normalized_dataset = _validate_dataset(dataset)
    um_symbol = validate_symbol(symbol)
    day_value = _validate_day(day) if day is not None else None
    month_value = _validate_month(month) if month is not None else None
    if normalized_dataset in MONTHLY_DATASETS and month_value is None and day_value is not None:
        month_value = f"{day_value.year:04d}-{day_value.month:02d}"

    request = transport
    if request is None:
        def request(target: str) -> object:
            return urlopen(target, timeout=float(timeout))

    markets: list[tuple[Market, str]] = [(prefer_market, um_symbol)]
    if allow_cm_fallback and prefer_market == "um":
        fallback = cm_symbol or cm_symbol_for_um(um_symbol)
        if fallback:
            markets.append(("cm", validate_symbol(fallback)))

    last_missing: VisionArchive | None = None
    for market, market_symbol in markets:
        url = build_vision_url(
            market,
            market_symbol,
            normalized_dataset,
            day=day_value,
            month=month_value,
        )
        archive = _fetch_one(
            url,
            market=market,
            symbol=market_symbol,
            dataset=normalized_dataset,
            day=day_value,
            month=month_value,
            transport=request,
            verify_checksum=verify_checksum,
        )
        if archive.status == VisionArchiveStatus.AVAILABLE:
            return archive
        last_missing = archive

    assert last_missing is not None
    return last_missing


__all__ = [
    "ALL_DATASETS",
    "DAILY_DATASETS",
    "MONTHLY_DATASETS",
    "VisionArchive",
    "VisionArchiveSchemaError",
    "VisionArchiveStatus",
    "VisionChecksumError",
    "VisionTransportError",
    "build_vision_url",
    "fetch_archive",
]
