"""Strict parsers for Binance Vision futures CSV archives."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from io import StringIO
import math
import re
from typing import Final, Literal

import polars as pl

UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")
Market = Literal["um", "cm"]

AGGTRADES_SCHEMA: Final[dict[str, pl.DataType]] = {
    "market": pl.String,
    "symbol": pl.String,
    "trade_id": pl.Int64,
    "ts": UTC_DATETIME,
    "price": pl.Float64,
    "quantity": pl.Float64,
    "first_trade_id": pl.Int64,
    "last_trade_id": pl.Int64,
    "is_buyer_maker": pl.Boolean,
}

BOOK_DEPTH_SCHEMA: Final[dict[str, pl.DataType]] = {
    "market": pl.String,
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "percentage": pl.Float64,
    "depth": pl.Float64,
    "notional": pl.Float64,
}

LIQUIDATION_SCHEMA: Final[dict[str, pl.DataType]] = {
    "market": pl.String,
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "side": pl.String,
    "price": pl.Float64,
    "quantity": pl.Float64,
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
}

METRICS_SCHEMA: Final[dict[str, pl.DataType]] = {
    "market": pl.String,
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "sum_open_interest": pl.Float64,
    "sum_open_interest_value": pl.Float64,
    "count_toptrader_long_short_ratio": pl.Float64,
    "sum_toptrader_long_short_ratio": pl.Float64,
    "count_long_short_ratio": pl.Float64,
    "sum_taker_long_short_vol_ratio": pl.Float64,
}

FUNDING_SCHEMA: Final[dict[str, pl.DataType]] = {
    "market": pl.String,
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "funding_interval_hours": pl.Float64,
    "funding_rate": pl.Float64,
}

_AGG_HEADER = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)
_DEPTH_HEADER = ("timestamp", "percentage", "depth", "notional")
_LIQ_HEADER_UM = (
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
# CM Vision archives use slightly different fill-quantity column names.
_LIQ_HEADER_CM = (
    "time",
    "side",
    "order_type",
    "time_in_force",
    "original_quantity",
    "price",
    "average_price",
    "order_status",
    "last_fill_quantity",
    "accumulated_fill_quantity",
)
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
_FUNDING_HEADER = ("calc_time", "funding_interval_hours", "last_funding_rate")

_INTEGER_RE = re.compile(r"(?:0|[1-9][0-9]*)\Z")
_DECIMAL_RE = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?)|(?:\.[0-9]+))(?:[eE][+-]?[0-9]+)?\Z"
)


class VisionCsvSchemaError(ValueError):
    """Unsupported CSV shape or value."""


def _validate_symbol(symbol: object) -> str:
    if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
        raise ValueError("symbol must be a non-empty string without surrounding whitespace")
    return symbol


def _csv_rows(payload: bytes | str, dataset: str) -> list[list[str]]:
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise VisionCsvSchemaError(f"{dataset} payload is not UTF-8 CSV") from exc
    elif isinstance(payload, str):
        text = payload
    else:
        raise TypeError("payload must be bytes or str")

    try:
        rows = list(csv.reader(StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise VisionCsvSchemaError(f"{dataset} payload is malformed CSV") from exc
    if not rows:
        raise VisionCsvSchemaError(f"{dataset} payload is empty")
    if any(not row for row in rows):
        raise VisionCsvSchemaError(f"{dataset} payload contains a blank row")
    return rows


def _schema_rows(
    rows: list[list[str]], header: tuple[str, ...], dataset: str
) -> list[list[str]]:
    first = tuple(rows[0])
    if first == header:
        data_rows = rows[1:]
    elif len(first) == len(header):
        data_rows = rows
    else:
        raise VisionCsvSchemaError(
            f"{dataset} header must be {', '.join(header)} or its {len(header)}-column headerless variant"
        )
    for row_number, row in enumerate(data_rows, start=2 if first == header else 1):
        if len(row) != len(header):
            raise VisionCsvSchemaError(
                f"{dataset} row {row_number} has {len(row)} columns; expected {len(header)}"
            )
    return data_rows


def _integer(value: str, field: str) -> int:
    if not _INTEGER_RE.fullmatch(value):
        raise VisionCsvSchemaError(f"{field} must be a non-negative base-10 integer")
    number = int(value)
    if number > 2**63 - 1:
        raise VisionCsvSchemaError(f"{field} is outside Int64 range")
    return number


def _finite_float(value: str, field: str) -> float:
    if value == "":
        raise VisionCsvSchemaError(f"{field} is empty")
    if not _DECIMAL_RE.fullmatch(value):
        raise VisionCsvSchemaError(f"{field} must be a finite decimal")
    try:
        decimal = Decimal(value)
    except InvalidOperation as exc:
        raise VisionCsvSchemaError(f"{field} must be a finite decimal") from exc
    if not decimal.is_finite():
        raise VisionCsvSchemaError(f"{field} must be a finite decimal")
    number = float(decimal)
    if not math.isfinite(number):
        raise VisionCsvSchemaError(f"{field} is outside Float64 range")
    return number


def _optional_float(value: str, field: str) -> float | None:
    if value == "":
        return None
    return _finite_float(value, field)


def _epoch_ms(value: str, field: str) -> datetime:
    if len(value) != 13:
        raise VisionCsvSchemaError(f"{field} must be a 13-digit epoch-millisecond timestamp")
    milliseconds = _integer(value, field)
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=milliseconds)
    except OverflowError as exc:
        raise VisionCsvSchemaError(f"{field} is outside the supported UTC datetime range") from exc


def _utc_seconds(value: str, field: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except ValueError as exc:
        raise VisionCsvSchemaError(
            f"{field} must use UTC format YYYY-MM-DD HH:MM:SS"
        ) from exc
    return parsed.replace(tzinfo=UTC)


def _frame(
    records: list[dict[str, object]], schema: dict[str, pl.DataType], columns: tuple[str, ...]
) -> pl.DataFrame:
    if not records:
        return pl.DataFrame(schema=schema).select(list(columns))
    return pl.DataFrame(records, schema=schema, strict=True).select(list(columns))


def parse_agg_trades(payload: bytes | str, symbol: str, market: Market) -> pl.DataFrame:
    clean = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "aggTrades"), _AGG_HEADER, "aggTrades")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        trade_id, price, quantity, first_id, last_id, timestamp, buyer_maker = row
        if buyer_maker not in {"True", "False", "true", "false"}:
            raise VisionCsvSchemaError(
                f"aggTrades row {number} is_buyer_maker must be true or false"
            )
        records.append(
            {
                "market": market,
                "symbol": clean,
                "trade_id": _integer(trade_id, f"aggTrades row {number} agg_trade_id"),
                "ts": _epoch_ms(timestamp, f"aggTrades row {number} transact_time"),
                "price": _finite_float(price, f"aggTrades row {number} price"),
                "quantity": _finite_float(quantity, f"aggTrades row {number} quantity"),
                "first_trade_id": _integer(first_id, f"aggTrades row {number} first_trade_id"),
                "last_trade_id": _integer(last_id, f"aggTrades row {number} last_trade_id"),
                "is_buyer_maker": buyer_maker.lower() == "true",
            }
        )
    return _frame(records, AGGTRADES_SCHEMA, tuple(AGGTRADES_SCHEMA))


def parse_book_depth(payload: bytes | str, symbol: str, market: Market) -> pl.DataFrame:
    clean = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "bookDepth"), _DEPTH_HEADER, "bookDepth")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        timestamp, percentage, depth, notional = row
        records.append(
            {
                "market": market,
                "symbol": clean,
                "ts": _utc_seconds(timestamp, f"bookDepth row {number} timestamp"),
                "percentage": _finite_float(percentage, f"bookDepth row {number} percentage"),
                "depth": _finite_float(depth, f"bookDepth row {number} depth"),
                "notional": _finite_float(notional, f"bookDepth row {number} notional"),
            }
        )
    return _frame(records, BOOK_DEPTH_SCHEMA, tuple(BOOK_DEPTH_SCHEMA))


def _liquidation_rows(payload: bytes | str) -> list[list[str]]:
    rows = _csv_rows(payload, "liquidationSnapshot")
    first = tuple(rows[0])
    if first in {_LIQ_HEADER_UM, _LIQ_HEADER_CM}:
        return rows[1:]
    if len(first) == len(_LIQ_HEADER_UM):
        # Headerless positional variant (UM column order).
        return rows
    raise VisionCsvSchemaError(
        "liquidationSnapshot header must be UM or CM Vision variant "
        f"({len(_LIQ_HEADER_UM)} columns)"
    )


def parse_liquidations(payload: bytes | str, symbol: str, market: Market) -> pl.DataFrame:
    clean = _validate_symbol(symbol)
    rows = _liquidation_rows(payload)
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        if len(row) != len(_LIQ_HEADER_UM):
            raise VisionCsvSchemaError(
                f"liquidationSnapshot row {number} has {len(row)} columns; "
                f"expected {len(_LIQ_HEADER_UM)}"
            )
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
        side = source_side.upper()
        if side not in {"BUY", "SELL"}:
            raise VisionCsvSchemaError(
                f"liquidationSnapshot row {number} side must be BUY or SELL"
            )
        prefix = f"liquidationSnapshot row {number}"
        records.append(
            {
                "market": market,
                "symbol": clean,
                "ts": _epoch_ms(source_time, f"{prefix} time"),
                "side": side,
                "price": _finite_float(source_price, f"{prefix} price"),
                "quantity": _finite_float(source_original_quantity, f"{prefix} original_quantity"),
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
            }
        )
    return _frame(records, LIQUIDATION_SCHEMA, tuple(LIQUIDATION_SCHEMA))


def parse_metrics(payload: bytes | str, symbol: str, market: Market) -> pl.DataFrame:
    clean = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "metrics"), _METRICS_HEADER, "metrics")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        (
            create_time,
            row_symbol,
            oi,
            oi_value,
            count_top,
            sum_top,
            count_ls,
            taker_ls,
        ) = row
        if row_symbol and row_symbol != clean:
            # Prefer archive symbol; keep row symbol if present for lineage.
            pass
        records.append(
            {
                "market": market,
                "symbol": row_symbol or clean,
                "ts": _utc_seconds(create_time, f"metrics row {number} create_time"),
                "sum_open_interest": _optional_float(oi, f"metrics row {number} sum_open_interest"),
                "sum_open_interest_value": _optional_float(
                    oi_value, f"metrics row {number} sum_open_interest_value"
                ),
                "count_toptrader_long_short_ratio": _optional_float(
                    count_top, f"metrics row {number} count_toptrader_long_short_ratio"
                ),
                "sum_toptrader_long_short_ratio": _optional_float(
                    sum_top, f"metrics row {number} sum_toptrader_long_short_ratio"
                ),
                "count_long_short_ratio": _optional_float(
                    count_ls, f"metrics row {number} count_long_short_ratio"
                ),
                "sum_taker_long_short_vol_ratio": _optional_float(
                    taker_ls, f"metrics row {number} sum_taker_long_short_vol_ratio"
                ),
            }
        )
    return _frame(records, METRICS_SCHEMA, tuple(METRICS_SCHEMA))


def parse_funding(payload: bytes | str, symbol: str, market: Market) -> pl.DataFrame:
    clean = _validate_symbol(symbol)
    rows = _schema_rows(_csv_rows(payload, "fundingRate"), _FUNDING_HEADER, "fundingRate")
    records: list[dict[str, object]] = []
    for number, row in enumerate(rows, start=1):
        calc_time, interval_hours, rate = row
        records.append(
            {
                "market": market,
                "symbol": clean,
                "ts": _epoch_ms(calc_time, f"fundingRate row {number} calc_time"),
                "funding_interval_hours": _finite_float(
                    interval_hours, f"fundingRate row {number} funding_interval_hours"
                ),
                "funding_rate": _finite_float(rate, f"fundingRate row {number} last_funding_rate"),
            }
        )
    return _frame(records, FUNDING_SCHEMA, tuple(FUNDING_SCHEMA))


PARSERS = {
    "aggTrades": parse_agg_trades,
    "bookDepth": parse_book_depth,
    "liquidationSnapshot": parse_liquidations,
    "metrics": parse_metrics,
    "fundingRate": parse_funding,
}

__all__ = [
    "AGGTRADES_SCHEMA",
    "BOOK_DEPTH_SCHEMA",
    "FUNDING_SCHEMA",
    "LIQUIDATION_SCHEMA",
    "METRICS_SCHEMA",
    "PARSERS",
    "VisionCsvSchemaError",
    "parse_agg_trades",
    "parse_book_depth",
    "parse_funding",
    "parse_liquidations",
    "parse_metrics",
]
