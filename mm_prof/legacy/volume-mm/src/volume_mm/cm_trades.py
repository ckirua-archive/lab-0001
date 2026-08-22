"""Parsing and compact representation of Binance Vision COIN-M trade archives."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from os import PathLike
from typing import TextIO

import numpy as np

from .constants import MarketType
from .models import MarketRecord, Trade

CM_TRADES_HEADER = ("id", "price", "qty", "baseQty", "time", "isBuyerMaker")

_DECIMAL = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INTEGER = re.compile(r"\d+\Z")


@dataclass(frozen=True, slots=True)
class TradeSourceLineage:
    """Caller-supplied identity retained by every trade parsed from one CM archive."""

    venue: str
    symbol: str
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        # Validate lineage even when an archive contains only its header.
        MarketRecord(
            venue=self.venue,
            market_type=MarketType.CM,
            symbol=self.symbol,
            event_time_ms=1,
            source_file=self.source_file,
            source_sha256=self.source_sha256,
            ingest_version=self.ingest_version,
        )


def _csv_rows(data: str | bytes | PathLike[str] | Iterable[str] | TextIO) -> Iterable[list[str]]:
    if isinstance(data, bytes):
        return csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if isinstance(data, str):
        return csv.reader(io.StringIO(data.removeprefix("\ufeff"), newline=""))
    if isinstance(data, PathLike):
        def read_path() -> Iterable[list[str]]:
            with open(data, encoding="utf-8-sig", newline="") as source:
                yield from csv.reader(source)

        return read_path()
    return csv.reader(data)


def _parse_integer(value: str, field_name: str, row_number: int) -> int:
    if not _INTEGER.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be an unsigned integer")
    return int(value)


def _parse_positive_decimal(value: str, field_name: str, row_number: int) -> float:
    if not _DECIMAL.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive decimal")
    parsed = float(value)
    if not isfinite(parsed) or parsed <= 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive decimal")
    return parsed


def _parse_boolean(value: str, row_number: int) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"row {row_number}: isBuyerMaker must be the literal true or false")


def parse_cm_trades(
    data: str | bytes | PathLike[str] | Iterable[str] | TextIO,
    *,
    lineage: TradeSourceLineage,
) -> tuple[Trade, ...]:
    """Parse one Binance Vision COIN-M ``trades`` CSV archive.

    ``qty`` is the exchange-native inverse-contract quantity, while ``baseQty`` is
    the base-asset quantity.  They are retained independently; no quote quantity is
    inferred from price.  IDs must strictly increase and event times must not
    decrease inside an archive so duplicate or reordered source segments fail fast.
    """

    if not isinstance(lineage, TradeSourceLineage):
        raise TypeError("lineage must be a TradeSourceLineage")

    rows = iter(_csv_rows(data))
    try:
        header = next(rows)
    except StopIteration as error:
        raise ValueError("CM trades CSV is missing its header") from error
    if tuple(header) != CM_TRADES_HEADER:
        raise ValueError(
            "unexpected CM trades CSV header; expected " + ",".join(CM_TRADES_HEADER)
        )

    trades: list[Trade] = []
    previous_id: int | None = None
    previous_time: int | None = None
    for row_number, row in enumerate(rows, start=2):
        if len(row) != len(CM_TRADES_HEADER):
            raise ValueError(f"row {row_number}: expected {len(CM_TRADES_HEADER)} columns")
        trade_id = _parse_integer(row[0], "id", row_number)
        price = _parse_positive_decimal(row[1], "price", row_number)
        contracts_qty = _parse_positive_decimal(row[2], "qty", row_number)
        base_qty = _parse_positive_decimal(row[3], "baseQty", row_number)
        event_time_ms = _parse_integer(row[4], "time", row_number)
        if event_time_ms <= 0:
            raise ValueError(
                f"row {row_number}: time must be a positive UTC epoch-millisecond integer"
            )
        is_buyer_maker = _parse_boolean(row[5], row_number)

        if previous_id is not None and trade_id <= previous_id:
            raise ValueError(f"row {row_number}: id must strictly increase within a source")
        if previous_time is not None and event_time_ms < previous_time:
            raise ValueError(f"row {row_number}: time must not decrease within a source")

        trades.append(
            Trade(
                venue=lineage.venue,
                market_type=MarketType.CM,
                symbol=lineage.symbol,
                event_time_ms=event_time_ms,
                source_file=lineage.source_file,
                source_sha256=lineage.source_sha256,
                ingest_version=lineage.ingest_version,
                trade_id=trade_id,
                price=price,
                is_buyer_maker=is_buyer_maker,
                contracts_qty=contracts_qty,
                base_qty=base_qty,
            )
        )
        previous_id = trade_id
        previous_time = event_time_ms

    return tuple(trades)


def trades_to_numpy(trades: Iterable[Trade]) -> np.ndarray:
    """Return a read-only structured array of normalized COIN-M trades.

    The ``qty`` field is contract quantity and ``base_qty`` is base-asset quantity.
    ``is_buyer_maker`` preserves Binance's compact aggression encoding: true is sell
    aggression and false is buy aggression.
    """

    normalized = trades if isinstance(trades, tuple) else tuple(trades)
    for trade in normalized:
        if not isinstance(trade, Trade):
            raise TypeError("trades must contain only Trade records")
        if trade.market_type is not MarketType.CM:
            raise ValueError("trades_to_numpy accepts only COIN-M trades")
        if trade.contracts_qty is None or trade.base_qty is None:
            raise ValueError("COIN-M trades must include contracts_qty and base_qty")
        if trade.quote_qty is not None:
            raise ValueError("COIN-M trades must not include quote_qty")
        if isinstance(trade.trade_id, str):
            if not _INTEGER.fullmatch(trade.trade_id):
                raise ValueError("trade_id must be an unsigned integer for NumPy conversion")
            trade_id = int(trade.trade_id)
        else:
            trade_id = trade.trade_id
        if trade_id > np.iinfo(np.uint64).max:
            raise ValueError("trade_id exceeds the uint64 NumPy representation")
        if trade.event_time_ms > np.iinfo(np.int64).max:
            raise ValueError("event_time_ms exceeds the int64 NumPy representation")

    widths = {
        "venue": max((len(trade.venue) for trade in normalized), default=1),
        "symbol": max((len(trade.symbol) for trade in normalized), default=1),
        "source_file": max((len(trade.source_file) for trade in normalized), default=1),
        "source_sha256": max((len(trade.source_sha256) for trade in normalized), default=64),
        "ingest_version": max((len(trade.ingest_version) for trade in normalized), default=1),
    }
    dtype = np.dtype(
        [
            ("id", np.uint64),
            ("price", np.float64),
            ("qty", np.float64),
            ("base_qty", np.float64),
            ("time_ms", np.int64),
            ("is_buyer_maker", np.bool_),
            ("venue", f"U{widths['venue']}"),
            ("market_type", "U2"),
            ("symbol", f"U{widths['symbol']}"),
            ("source_file", f"U{widths['source_file']}"),
            ("source_sha256", f"U{widths['source_sha256']}"),
            ("ingest_version", f"U{widths['ingest_version']}"),
        ]
    )
    result = np.empty(len(normalized), dtype=dtype)
    for index, trade in enumerate(normalized):
        result[index] = (
            int(trade.trade_id),
            trade.price,
            trade.contracts_qty,
            trade.base_qty,
            trade.event_time_ms,
            trade.is_buyer_maker,
            trade.venue,
            trade.market_type.value,
            trade.symbol,
            trade.source_file,
            trade.source_sha256,
            trade.ingest_version,
        )
    result.setflags(write=False)
    return result


__all__ = ["CM_TRADES_HEADER", "TradeSourceLineage", "parse_cm_trades", "trades_to_numpy"]
