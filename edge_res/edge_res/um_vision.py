"""Downloader for Binance Vision USDⓈ-M daily archives.

This module intentionally talks only to the Binance Vision UM archive hierarchy;
it never falls back to spot data or Binance's live REST endpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from io import BytesIO
import re
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, LargeZipFile, ZipFile


_BASE_URL = "https://data.binance.vision/data/futures/um/daily"
_DATASETS = frozenset({"aggTrades", "bookDepth", "liquidationSnapshot"})
_SYMBOL_RE = re.compile(r"[A-Z0-9]+\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


class UmVisionArchiveStatus(StrEnum):
    """Whether Binance Vision supplied the requested archive."""

    AVAILABLE = "available"
    MISSING = "missing"


class UmVisionTransportError(RuntimeError):
    """The archive could not be fetched because of a network or HTTP failure."""


class UmVisionArchiveSchemaError(RuntimeError):
    """The response was not a usable Binance Vision ZIP containing one CSV."""


@dataclass(frozen=True, slots=True)
class UmVisionArchive:
    """Result of one explicit Binance Vision UM archive request.

    ``csv_bytes`` and ``member_name`` are present only when ``status`` is
    :attr:`UmVisionArchiveStatus.AVAILABLE`. A missing archive is an expected
    404 result rather than a synthesized empty CSV.
    """

    url: str
    symbol: str
    day: date
    dataset: Literal["aggTrades", "bookDepth", "liquidationSnapshot"]
    status: UmVisionArchiveStatus
    csv_bytes: bytes | None
    member_name: str | None


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not _SYMBOL_RE.fullmatch(symbol):
        raise ValueError("symbol must contain only uppercase ASCII letters and digits")
    return symbol


def _validate_day(value: date | str) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a date, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise ValueError("day must be an ISO calendar date in YYYY-MM-DD form")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("day must be an ISO calendar date in YYYY-MM-DD form") from exc


def _validate_dataset(dataset: str) -> Literal["aggTrades", "bookDepth", "liquidationSnapshot"]:
    if not isinstance(dataset, str) or dataset not in _DATASETS:
        options = ", ".join(sorted(_DATASETS))
        raise ValueError(f"dataset must be one of: {options}")
    if dataset == "aggTrades":
        return dataset
    if dataset == "bookDepth":
        return dataset
    return "liquidationSnapshot"


def build_um_daily_url(symbol: str, day: date | str, dataset: str) -> str:
    """Construct the exact Binance Vision USDⓈ-M daily-archive URL."""

    normalized_symbol = _validate_symbol(symbol)
    normalized_day = _validate_day(day)
    normalized_dataset = _validate_dataset(dataset)
    day_text = normalized_day.isoformat()
    filename = f"{normalized_symbol}-{normalized_dataset}-{day_text}.zip"
    return f"{_BASE_URL}/{normalized_dataset}/{normalized_symbol}/{filename}"


def _response_status(response: object) -> int | None:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        status = getcode() if callable(getcode) else None
    if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
        raise UmVisionTransportError(f"archive response has invalid HTTP status {status!r}")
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
            members = [member for member in archive.infolist() if not member.is_dir() and member.filename.lower().endswith(".csv")]
            if len(members) != 1:
                raise UmVisionArchiveSchemaError(
                    "archive ZIP must contain exactly one non-directory CSV member"
                )
            member = members[0]
            return member.filename, archive.read(member)
    except UmVisionArchiveSchemaError:
        raise
    except (BadZipFile, LargeZipFile, OSError) as exc:
        raise UmVisionArchiveSchemaError("archive response is not a readable ZIP") from exc


def fetch_um_daily_archive(
    symbol: str,
    day: date | str,
    dataset: Literal["aggTrades", "bookDepth", "liquidationSnapshot"],
    *,
    transport: Callable[[str], object] | None = None,
    timeout: float = 30.0,
) -> UmVisionArchive:
    """Fetch one named Binance Vision USDⓈ-M daily archive.

    ``transport`` is injectable for callers and tests and receives the exact
    archive URL. It may return raw bytes or a response exposing ``read()`` and
    optionally an HTTP status. HTTP 404 returns a ``MISSING`` result; every
    other HTTP, network, response-shape, or ZIP error raises a specific error.
    """

    url = build_um_daily_url(symbol, day, dataset)
    normalized_symbol = _validate_symbol(symbol)
    normalized_day = _validate_day(day)
    normalized_dataset = _validate_dataset(dataset)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be a positive number")

    request = transport
    if request is None:
        def request(target: str) -> object:
            return urlopen(target, timeout=float(timeout))

    try:
        response = request(url)
    except HTTPError as exc:
        if exc.code == 404:
            return UmVisionArchive(
                url, normalized_symbol, normalized_day, normalized_dataset,
                UmVisionArchiveStatus.MISSING, None, None,
            )
        raise UmVisionTransportError(f"Binance Vision returned HTTP status {exc.code}") from exc
    except (URLError, OSError) as exc:
        raise UmVisionTransportError("unable to fetch Binance Vision UM archive") from exc
    except Exception as exc:
        raise UmVisionTransportError("Binance Vision archive transport failed") from exc

    status = _response_status(response)
    if status == 404:
        return UmVisionArchive(
            url, normalized_symbol, normalized_day, normalized_dataset,
            UmVisionArchiveStatus.MISSING, None, None,
        )
    if status is not None and not 200 <= status < 300:
        raise UmVisionTransportError(f"Binance Vision returned HTTP status {status}")

    try:
        payload = _response_bytes(response)
    except (TypeError, OSError) as exc:
        raise UmVisionTransportError("Binance Vision archive response could not be read") from exc
    member_name, csv_bytes = _csv_member(payload)
    return UmVisionArchive(
        url, normalized_symbol, normalized_day, normalized_dataset,
        UmVisionArchiveStatus.AVAILABLE, csv_bytes, member_name,
    )
