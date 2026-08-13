"""Public Binance aggregate-trade downloader.

The downloader begins each finite request with Binance's bounded time mode. Full
pages continue with the aggregate-trade ID cursor, which can safely traverse
multiple trades sharing a millisecond without combining incompatible request
modes. Range membership remains enforced locally.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
import json
import math
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import polars as pl


_ENDPOINT = "https://api.binance.com/api/v3/aggTrades"
_PAGE_LIMIT = 1_000
_COLUMNS = (
    "symbol",
    "trade_id",
    "ts",
    "price",
    "quantity",
    "is_buyer_maker",
    "best_bid",
    "best_ask",
)
_SCHEMA = {
    "symbol": pl.String,
    "trade_id": pl.Int64,
    "ts": pl.Datetime("us", time_zone="UTC"),
    "price": pl.Float64,
    "quantity": pl.Float64,
    "is_buyer_maker": pl.Boolean,
    "best_bid": pl.Float64,
    "best_ask": pl.Float64,
}


class _BinanceResponseError(RuntimeError):
    """Binance returned a response that cannot safely represent the request."""


def _utc_datetime(value: datetime | str, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO-8601 UTC datetime") from exc
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime or ISO-8601 UTC string")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be timezone-aware UTC")
    return value.astimezone(UTC)


def _epoch_milliseconds(value: datetime) -> int:
    # timedelta arithmetic avoids float rounding around millisecond boundaries.
    delta = value - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400_000) + (delta.seconds * 1_000) + (delta.microseconds // 1_000)


def _decode_response(response: object) -> list[object]:
    status = getattr(response, "status", None)
    if status is None:
        getcode = getattr(response, "getcode", None)
        status = getcode() if callable(getcode) else None
    if status is not None and (not isinstance(status, int) or not 200 <= status < 300):
        raise _BinanceResponseError(f"Binance returned HTTP status {status!r}")

    if isinstance(response, bytes):
        payload = response
    elif isinstance(response, str):
        payload = response.encode("utf-8")
    else:
        reader = getattr(response, "read", None)
        if not callable(reader):
            raise TypeError("transport must return bytes, str, or an HTTP response with read()")
        payload = reader()
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        if not isinstance(payload, bytes):
            raise TypeError("HTTP response read() must return bytes or str")

    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _BinanceResponseError("Binance returned invalid JSON") from exc
    if not isinstance(decoded, list):
        raise _BinanceResponseError("Binance aggregate-trades response must be a JSON array")
    return decoded


def _decimal_float(value: object, field: str) -> float:
    if not isinstance(value, str):
        raise _BinanceResponseError(f"aggregate trade {field} must be a decimal string")
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise _BinanceResponseError(f"aggregate trade {field} is not a decimal") from exc
    if not number.is_finite():
        raise _BinanceResponseError(f"aggregate trade {field} must be finite")
    result = float(number)
    if not math.isfinite(result):
        raise _BinanceResponseError(f"aggregate trade {field} is outside Float64 range")
    return result


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _BinanceResponseError(f"aggregate trade {field} must be an integer")
    return value


def _normalize_trade(record: object, symbol: str) -> dict[str, object]:
    if not isinstance(record, Mapping):
        raise _BinanceResponseError("each aggregate trade must be a JSON object")
    required = ("a", "p", "q", "f", "l", "T", "m")
    missing = [field for field in required if field not in record]
    if missing:
        raise _BinanceResponseError(f"aggregate trade missing required fields: {', '.join(missing)}")

    trade_id = _integer(record["a"], "a")
    if trade_id < 0:
        raise _BinanceResponseError("aggregate trade a must not be negative")
    _integer(record["f"], "f")
    _integer(record["l"], "l")
    timestamp_ms = _integer(record["T"], "T")
    buyer_maker = record["m"]
    if not isinstance(buyer_maker, bool):
        raise _BinanceResponseError("aggregate trade m must be a boolean")

    return {
        "symbol": symbol,
        "trade_id": trade_id,
        "ts": datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=timestamp_ms),
        "price": _decimal_float(record["p"], "p"),
        "quantity": _decimal_float(record["q"], "q"),
        "is_buyer_maker": buyer_maker,
        "best_bid": None,
        "best_ask": None,
    }


def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=_SCHEMA).select(_COLUMNS)


def _time_request_url(symbol: str, start_ms: int, end_ms: int, page_size: int) -> str:
    parameters: dict[str, int | str] = {
        "symbol": symbol,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": page_size,
    }
    return f"{_ENDPOINT}?{urlencode(parameters)}"


def _cursor_request_url(symbol: str, from_id: int, page_size: int) -> str:
    parameters: dict[str, int | str] = {
        "symbol": symbol,
        "fromId": from_id,
        "limit": page_size,
    }
    return f"{_ENDPOINT}?{urlencode(parameters)}"


def fetch_aggregate_trades(
    symbol: str,
    start: datetime | str,
    end: datetime | str,
    *,
    transport: Callable[[str], object] | None = None,
    page_size: int = _PAGE_LIMIT,
    timeout: float = 30.0,
) -> pl.DataFrame:
    """Download a finite UTC Binance aggregate-trade range.

    ``transport`` receives the fully encoded request URL and may return either
    response bytes/text or an object exposing ``read()`` and optional HTTP status.
    The first request uses Binance's bounded time mode. Each following request
    uses ``fromId=last_aggregate_id + 1`` and no time parameters. Records are
    filtered locally to ``[start, end)``; a fetched end-boundary record proves
    completeness but is not returned.

    Raises:
        ValueError: The request range/page size is invalid.
        RuntimeError: Network, HTTP, JSON, schema, or cursor safety checks fail.
    """
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise ValueError("symbol must be a non-empty string without surrounding whitespace")
    start_utc = _utc_datetime(start, "start")
    end_utc = _utc_datetime(end, "end")
    if start_utc >= end_utc:
        raise ValueError("start must be earlier than end")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= _PAGE_LIMIT:
        raise ValueError(f"page_size must be an integer from 1 to {_PAGE_LIMIT}")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be positive")

    start_ms = _epoch_milliseconds(start_utc)
    end_ms = _epoch_milliseconds(end_utc)
    request = transport
    if request is None:
        def request(url: str) -> object:
            try:
                return urlopen(url, timeout=float(timeout))
            except (HTTPError, URLError, OSError) as exc:
                raise _BinanceResponseError("unable to fetch Binance aggregate trades") from exc

    records: list[dict[str, object]] = []
    seen_ids: set[int] = set()
    from_id: int | None = None
    previous_page_last_id: int | None = None

    while True:
        url = (
            _time_request_url(symbol, start_ms, end_ms, page_size)
            if from_id is None
            else _cursor_request_url(symbol, from_id, page_size)
        )
        try:
            page = _decode_response(request(url))
        except _BinanceResponseError:
            raise
        except Exception as exc:
            raise _BinanceResponseError("aggregate-trade transport failed") from exc

        if not page:
            raise _BinanceResponseError(
                "Binance response cannot prove completeness before the requested end"
            )

        page_last_id: int | None = None
        page_last_timestamp_ms: int | None = None
        reached_end = False
        for raw_record in page:
            record = _normalize_trade(raw_record, symbol)
            trade_id = record["trade_id"]
            assert isinstance(trade_id, int)
            if page_last_id is not None and trade_id < page_last_id:
                raise _BinanceResponseError("aggregate trade IDs are not monotonic within a page")
            if (
                previous_page_last_id is not None
                and trade_id < previous_page_last_id
                and trade_id not in seen_ids
            ):
                raise _BinanceResponseError("aggregate trade IDs are not monotonic across pages")
            page_last_id = trade_id
            timestamp_ms = _epoch_milliseconds(record["ts"])
            if page_last_timestamp_ms is not None and timestamp_ms < page_last_timestamp_ms:
                raise _BinanceResponseError("aggregate trade timestamps are not monotonic within a page")
            page_last_timestamp_ms = timestamp_ms
            if timestamp_ms >= end_ms:
                reached_end = True
            elif timestamp_ms >= start_ms and trade_id not in seen_ids:
                seen_ids.add(trade_id)
                records.append(record)

        assert page_last_id is not None
        if len(page) == page_size:
            if previous_page_last_id is not None and page_last_id <= previous_page_last_id:
                raise _BinanceResponseError(
                    "Binance returned a full page without advancing the aggregate-trade cursor"
                )
            if reached_end:
                break
            previous_page_last_id = page_last_id
            from_id = page_last_id + 1
            continue
        if reached_end:
            break
        if from_id is None:
            previous_page_last_id = page_last_id
            from_id = page_last_id + 1
            continue
        raise _BinanceResponseError(
            "Binance response cannot prove completeness before the requested end"
        )

    if not records:
        return _empty_frame()
    return pl.DataFrame(records, schema=_SCHEMA, strict=True).select(_COLUMNS)


__all__ = ["fetch_aggregate_trades"]
