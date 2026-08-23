"""Strict parsers for Binance Vision USDⓈ-M daily CSV archives.

The archive is the source of truth for the row shape. These parsers accept only
known schemas (including their documented headerless positional equivalents),
reject invalid values rather than inferring a timestamp unit, and return typed
Polars frames. ``bookDepth`` is relative liquidity by percentage and is never
represented as a best bid or ask quote.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from io import StringIO
import math
import re
from typing import Final

import polars as pl

from .storage import RAW_TRADE_SCHEMA

UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")

UM_DEPTH_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "percentage": pl.Float64,
    "depth": pl.Float64,
    "notional": pl.Float64,
}
UM_LIQUIDATION_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "source_time": pl.String,
    "source_side": pl.String,
    "source_order_type": pl.String,
    "source_time_in_force": pl.String,
    "source_original_quantity": pl.String,
    "source_price": pl.String,
    "source_average_price": pl.String,
    "source_order_status": pl.String,
    "source_last_filled_quantity": pl.String,
    "source_filled_accumulated_quantity": pl.String,
    "ts": UTC_DATETIME,
    "side": pl.String,
    "price": pl.Float64,
    "quantity": pl.Float64,
}

_RAW_TRADE_COLUMNS: Final = tuple(RAW_TRADE_SCHEMA)
_DEPTH_COLUMNS: Final = tuple(UM_DEPTH_SCHEMA)
_LIQUIDATION_COLUMNS: Final = tuple(UM_LIQUIDATION_SCHEMA)

_AGG_TRADE_HEADER: Final = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)
_DEPTH_HEADER: Final = ("timestamp", "percentage", "depth", "notional")
_LIQUIDATION_HEADER: Final = (
    "time",
    "side",
    "order_type",
    "time_in_force",
    "original_quantity",
    "price",
    "average_price",
    "order_status",
    "last_filled_quantity",
    "filled_accumulated_quantity",
)
_INTEGER_RE: Final = re.compile(r"(?:0|[1-9][0-9]*)\Z")
_DECIMAL_RE: Final = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?\Z"
)


class UmCsvSchemaError(ValueError):
    """A Binance Vision UM CSV payload has an unsupported shape or value."""


def _validate_symbol(symbol: object) -> str:
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise ValueError("symbol must be a non-empty string without surrounding whitespace")
    return symbol


def _csv_rows(payload: bytes | str, dataset: str) -> list[list[str]]:
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UmCsvSchemaError(f"{dataset} payload is not UTF-8 CSV") from exc
    elif isinstance(payload, str):
        text = payload
    else:
        raise TypeError("payload must be bytes or str")

    try:
        rows = list(csv.reader(StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise UmCsvSchemaError(f"{dataset} payload is malformed CSV") from exc
    if not rows:
        raise UmCsvSchemaError(f"{dataset} payload is empty and has no detectable schema")
    if any(not row for row in rows):
        raise UmCsvSchemaError(f"{dataset} payload contains a blank row")
    return rows


def _schema_rows(rows: list[list[str]], header: tuple[str, ...], dataset: str) -> list[list[str]]:
    first = tuple(rows[0])
    if first == header:
        data_rows = rows[1:]
    elif len(first) == len(header):
        # Historical daily archives can omit the header. Width alone is safe
        # here because this is an explicitly documented positional schema.
        data_rows = rows
    else:
        raise UmCsvSchemaError(
            f"{dataset} header must be {', '.join(header)} or its {len(header)}-column headerless variant"
        )
    for row_number, row in enumerate(data_rows, start=2 if first == header else 1):
        if len(row) != len(header):
            raise UmCsvSchemaError(
                f"{dataset} row {row_number} has {len(row)} columns; expected {len(header)}"
            )
        if any(value != value.strip() for value in row):
            raise UmCsvSchemaError(f"{dataset} row {row_number} contains surrounding whitespace")
    return data_rows


def _integer(value: str, field: str) -> int:
    if not _INTEGER_RE.fullmatch(value):
        raise UmCsvSchemaError(f"{field} must be a non-negative base-10 integer")
    number = int(value)
    if number > 2**63 - 1:
        raise UmCsvSchemaError(f"{field} is outside Int64 range")
    return number


def _finite_float(value: str, field: str) -> float:
    if not _DECIMAL_RE.fullmatch(value):
        raise UmCsvSchemaError(f"{field} must be a finite decimal")
    try:
        decimal = Decimal(value)
    except InvalidOperation as exc:
        raise UmCsvSchemaError(f"{field} must be a finite decimal") from exc
    if not decimal.is_finite():
        raise UmCsvSchemaError(f"{field} must be a finite decimal")
    number = float(decimal)
    if not math.isfinite(number):
        raise UmCsvSchemaError(f"{field} is outside Float64 range")
    return number


def _epoch_milliseconds(value: str, field: str) -> datetime:
    # Binance Vision's UM archive fields are documented as epoch milliseconds.
    # Requiring the contemporary 13-digit representation rejects seconds and
    # microseconds instead of accidentally assigning them a different unit.
    if len(value) != 13:
        raise UmCsvSchemaError(f"{field} must be a 13-digit epoch-millisecond timestamp")
    milliseconds = _integer(value, field)
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=milliseconds)
    except OverflowError as exc:
        raise UmCsvSchemaError(f"{field} is outside the supported UTC datetime range") from exc


def _utc_seconds_timestamp(value: str, field: str) -> datetime:
    """Parse the exact UTC-naive timestamp format used by bookDepth files."""
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError as exc:
        raise UmCsvSchemaError(
            f"{field} must use Binance bookDepth UTC format YYYY-MM-DD HH:MM:SS"
        ) from exc
    return parsed.replace(tzinfo=UTC)


def _frame(
    records: list[dict[str, object]], schema: dict[str, pl.DataType], columns: tuple[str, ...]
) -> pl.DataFrame:
    if not records:
        return pl.DataFrame(schema=schema).select(columns)
    try:
        return pl.DataFrame(records, schema=schema, strict=True).select(columns)
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        raise UmCsvSchemaError("CSV values cannot be represented by the declared schema") from exc


def parse_um_aggregate_trades(payload: bytes | str, symbol: str) -> pl.DataFrame:
    """Parse a UM ``aggTrades`` CSV into the existing raw-trade contract.

    ``transact_time`` is an explicitly documented epoch-millisecond field.
    Best bid and ask are always null: aggregate-trade archives do not contain
    top-of-book quotes.
    """
    clean_symbol = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "aggTrades"), _AGG_TRADE_HEADER, "aggTrades")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        trade_id, price, quantity, first_id, last_id, timestamp, buyer_maker = row
        _integer(first_id, f"aggTrades row {number} first_trade_id")
        _integer(last_id, f"aggTrades row {number} last_trade_id")
        if buyer_maker not in {"True", "False", "true", "false"}:
            raise UmCsvSchemaError(f"aggTrades row {number} is_buyer_maker must be true or false")
        records.append(
            {
                "symbol": clean_symbol,
                "trade_id": _integer(trade_id, f"aggTrades row {number} agg_trade_id"),
                "ts": _epoch_milliseconds(timestamp, f"aggTrades row {number} transact_time"),
                "price": _finite_float(price, f"aggTrades row {number} price"),
                "quantity": _finite_float(quantity, f"aggTrades row {number} quantity"),
                "is_buyer_maker": buyer_maker.lower() == "true",
                "best_bid": None,
                "best_ask": None,
            }
        )
    return _frame(records, RAW_TRADE_SCHEMA, _RAW_TRADE_COLUMNS)


def parse_um_book_depth(payload: bytes | str, symbol: str) -> pl.DataFrame:
    """Parse relative UM ``bookDepth`` rows without inventing BBO fields."""
    clean_symbol = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "bookDepth"), _DEPTH_HEADER, "bookDepth")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        timestamp, percentage, depth, notional = row
        records.append(
            {
                "symbol": clean_symbol,
                "ts": _utc_seconds_timestamp(timestamp, f"bookDepth row {number} timestamp"),
                "percentage": _finite_float(percentage, f"bookDepth row {number} percentage"),
                "depth": _finite_float(depth, f"bookDepth row {number} depth"),
                "notional": _finite_float(notional, f"bookDepth row {number} notional"),
            }
        )
    return _frame(records, UM_DEPTH_SCHEMA, _DEPTH_COLUMNS)


def parse_um_liquidation_snapshot(payload: bytes | str, symbol: str) -> pl.DataFrame:
    """Parse UM liquidation snapshots while preserving every source field.

    The accepted archive schema documents ``time`` as epoch milliseconds,
    ``side`` as BUY/SELL, and ``price``/``original_quantity`` as decimal order
    values. Those are the only normalized fields; all source values remain
    available verbatim under their ``source_`` names.
    """
    clean_symbol = _validate_symbol(symbol)
    rows = _schema_rows(
        _csv_rows(payload, "liquidationSnapshot"), _LIQUIDATION_HEADER, "liquidationSnapshot"
    )
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        (
            source_time,
            source_side,
            source_order_type,
            source_time_in_force,
            source_original_quantity,
            source_price,
            source_average_price,
            source_order_status,
            source_last_filled_quantity,
            source_filled_accumulated_quantity,
        ) = row
        if source_side not in {"BUY", "SELL"}:
            raise UmCsvSchemaError(f"liquidationSnapshot row {number} side must be BUY or SELL")
        prefix = f"liquidationSnapshot row {number}"
        records.append(
            {
                "symbol": clean_symbol,
                "source_time": source_time,
                "source_side": source_side,
                "source_order_type": source_order_type,
                "source_time_in_force": source_time_in_force,
                "source_original_quantity": source_original_quantity,
                "source_price": source_price,
                "source_average_price": source_average_price,
                "source_order_status": source_order_status,
                "source_last_filled_quantity": source_last_filled_quantity,
                "source_filled_accumulated_quantity": source_filled_accumulated_quantity,
                "ts": _epoch_milliseconds(source_time, f"{prefix} time"),
                "side": source_side,
                "price": _finite_float(source_price, f"{prefix} price"),
                "quantity": _finite_float(source_original_quantity, f"{prefix} original_quantity"),
            }
        )
    return _frame(records, UM_LIQUIDATION_SCHEMA, _LIQUIDATION_COLUMNS)


__all__ = [
    "UM_DEPTH_SCHEMA",
    "UM_LIQUIDATION_SCHEMA",
    "UmCsvSchemaError",
    "parse_um_aggregate_trades",
    "parse_um_book_depth",
    "parse_um_liquidation_snapshot",
]
