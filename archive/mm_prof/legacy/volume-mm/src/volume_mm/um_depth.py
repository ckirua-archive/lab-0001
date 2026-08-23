"""Safe parsing and features for Binance Vision USDⓈ-M ``bookDepth`` archives.

Binance's historical ``bookDepth`` files report sampled aggregate quantities at a
percentage band.  They do not contain quotes, price levels, or sides, and this
module deliberately provides no route to reinterpret them as BBO or L2 data.
"""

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

from .constants import DepthKind, MarketType
from .models import DepthSample, MarketRecord

UM_BOOK_DEPTH_HEADER = ("timestamp", "percentage", "depth", "notional")

_DECIMAL = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_SIGNED_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")

_INTEGER = re.compile(r"\d+\Z")


@dataclass(frozen=True, slots=True)
class DepthSourceLineage:
    """Caller-supplied identity retained by every depth sample in one archive."""

    venue: str
    symbol: str
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        # Validate lineage even when an archive contains only its header.
        MarketRecord(
            venue=self.venue,
            market_type=MarketType.UM,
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
        return csv.reader(io.StringIO(data, newline=""))
    if isinstance(data, PathLike):
        with open(data, encoding="utf-8-sig", newline="") as source:
            return tuple(csv.reader(source))
    return csv.reader(data)


def _parse_integer(value: str, field_name: str, row_number: int) -> int:
    if not _INTEGER.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be an unsigned integer")
    return int(value)


def _parse_nonnegative_decimal(value: str, field_name: str, row_number: int) -> float:
    if not _DECIMAL.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative decimal")
    parsed = float(value)
    if not isfinite(parsed) or parsed < 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative decimal")
    return parsed

def _parse_signed_decimal(value: str, field_name: str, row_number: int) -> float:
    if not _SIGNED_DECIMAL.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a finite signed decimal")
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f"row {row_number}: {field_name} must be a finite signed decimal")
    return parsed




def parse_um_book_depth(
    data: str | bytes | PathLike[str] | Iterable[str] | TextIO,
    *,
    lineage: DepthSourceLineage,
) -> tuple[DepthSample, ...]:
    """Parse one official USDⓈ-M ``bookDepth`` CSV archive.

    The documented header is required exactly. ``percentage`` is a signed
    source band and its sign is preserved; it does not identify a book side.
    ``depth`` and ``notional`` remain side-less sampled aggregates and cannot
    reconstruct quote or L2 state.
    """

    if not isinstance(lineage, DepthSourceLineage):
        raise TypeError("lineage must be a DepthSourceLineage")

    rows = iter(_csv_rows(data))
    try:
        header = next(rows)
    except StopIteration as error:
        raise ValueError("UM bookDepth CSV is missing its header") from error
    if tuple(header) != UM_BOOK_DEPTH_HEADER:
        raise ValueError(
            "unexpected UM bookDepth CSV header; expected " + ",".join(UM_BOOK_DEPTH_HEADER)
        )

    samples: list[DepthSample] = []
    previous_time: int | None = None
    for row_number, row in enumerate(rows, start=2):
        if len(row) != len(UM_BOOK_DEPTH_HEADER):
            raise ValueError(f"row {row_number}: expected {len(UM_BOOK_DEPTH_HEADER)} columns")
        event_time_ms = _parse_integer(row[0], "timestamp", row_number)
        if event_time_ms <= 0:
            raise ValueError(f"row {row_number}: timestamp must be a positive UTC epoch-millisecond integer")
        depth_percentage = _parse_signed_decimal(row[1], "percentage", row_number)
        aggregate_base_qty = _parse_nonnegative_decimal(row[2], "depth", row_number)
        aggregate_quote_qty = _parse_nonnegative_decimal(row[3], "notional", row_number)
        if previous_time is not None and event_time_ms < previous_time:
            raise ValueError(f"row {row_number}: timestamp must not decrease within a source")

        samples.append(
            DepthSample(
                venue=lineage.venue,
                market_type=MarketType.UM,
                symbol=lineage.symbol,
                event_time_ms=event_time_ms,
                source_file=lineage.source_file,
                source_sha256=lineage.source_sha256,
                ingest_version=lineage.ingest_version,
                depth_percentage=depth_percentage,
                aggregate_base_qty=aggregate_base_qty,
                aggregate_quote_qty=aggregate_quote_qty,
                depth_kind=DepthKind.SAMPLED_AGGREGATE,
            )
        )
        previous_time = event_time_ms

    return tuple(samples)


def depths_to_numpy(samples: Iterable[DepthSample]) -> np.ndarray:
    """Return a read-only, source-preserving structured array of sampled aggregates."""

    normalized = tuple(samples)
    for sample in normalized:
        if not isinstance(sample, DepthSample):
            raise TypeError("samples must contain only DepthSample records")
        if sample.market_type is not MarketType.UM:
            raise ValueError("depths_to_numpy accepts only USDⓈ-M depth samples")
        if sample.depth_kind is not DepthKind.SAMPLED_AGGREGATE:
            raise ValueError("depths_to_numpy accepts only sampled aggregate depth")
        if sample.aggregate_base_qty is None or sample.aggregate_quote_qty is None:
            raise ValueError("USDⓈ-M depth samples must include aggregate depth and notional")

    widths = {
        "venue": max((len(sample.venue) for sample in normalized), default=1),
        "symbol": max((len(sample.symbol) for sample in normalized), default=1),
        "source_file": max((len(sample.source_file) for sample in normalized), default=1),
        "source_sha256": max((len(sample.source_sha256) for sample in normalized), default=64),
        "ingest_version": max((len(sample.ingest_version) for sample in normalized), default=1),
    }
    dtype = np.dtype(
        [
            ("time_ms", np.int64),
            ("percentage", np.float64),
            ("depth", np.float64),
            ("notional", np.float64),
            ("depth_kind", "U18"),
            ("venue", f"U{widths['venue']}"),
            ("market_type", "U2"),
            ("symbol", f"U{widths['symbol']}"),
            ("source_file", f"U{widths['source_file']}"),
            ("source_sha256", f"U{widths['source_sha256']}"),
            ("ingest_version", f"U{widths['ingest_version']}"),
        ]
    )
    result = np.empty(len(normalized), dtype=dtype)
    for index, sample in enumerate(normalized):
        result[index] = (
            sample.event_time_ms,
            sample.depth_percentage,
            sample.aggregate_base_qty,
            sample.aggregate_quote_qty,
            sample.depth_kind.value,
            sample.venue,
            sample.market_type.value,
            sample.symbol,
            sample.source_file,
            sample.source_sha256,
            sample.ingest_version,
        )
    result.setflags(write=False)
    return result


def _side_arrays(
    bid_depth: Iterable[float] | np.ndarray | None,
    ask_depth: Iterable[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate supplied side aggregates, without deriving them from bookDepth."""

    if bid_depth is None or ask_depth is None:
        return None
    bid = np.asarray(bid_depth if isinstance(bid_depth, np.ndarray) else tuple(bid_depth), dtype=np.float64)
    ask = np.asarray(ask_depth if isinstance(ask_depth, np.ndarray) else tuple(ask_depth), dtype=np.float64)
    if bid.ndim != 1 or ask.ndim != 1:
        raise ValueError("bid_depth and ask_depth must be one-dimensional")
    if bid.shape != ask.shape:
        raise ValueError("bid_depth and ask_depth must have matching shapes")
    if not np.isfinite(bid).all() or not np.isfinite(ask).all() or (bid < 0).any() or (ask < 0).any():
        raise ValueError("bid_depth and ask_depth must contain finite non-negative values")
    return bid, ask


def _feature_array(values: np.ndarray) -> np.ndarray:
    """Attach the sampled-aggregate kind to a read-only numeric feature."""

    result = np.empty(
        values.size,
        dtype=np.dtype([("value", np.float64), ("depth_kind", "U18")]),
    )
    result["value"] = values
    result["depth_kind"] = DepthKind.SAMPLED_AGGREGATE.value
    result.setflags(write=False)
    return result


def total_depth(
    bid_depth: Iterable[float] | np.ndarray | None,
    ask_depth: Iterable[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Return sampled-aggregate bid-plus-ask depth when sides are explicitly supplied.

    The result declares ``sampled_aggregate``. Official ``bookDepth`` archives
    have no bid/ask columns, so callers pass ``None, None`` and receive
    ``None`` rather than an invented total.
    """

    sides = _side_arrays(bid_depth, ask_depth)
    if sides is None:
        return None
    return _feature_array(np.add(*sides))


def bid_ask_imbalance(
    bid_depth: Iterable[float] | np.ndarray | None,
    ask_depth: Iterable[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Return sampled-aggregate $(bid - ask) / (bid + ask)$ when sides exist.

    A zero-sided total has deterministic imbalance zero. Missing sides remain
    unavailable (``None``), rather than being inferred from a side-less archive.
    """

    sides = _side_arrays(bid_depth, ask_depth)
    if sides is None:
        return None
    bid, ask = sides
    denominator = np.add(bid, ask)
    result = np.zeros_like(denominator)
    np.divide(np.subtract(bid, ask), denominator, out=result, where=denominator != 0)
    return _feature_array(result)


__all__ = [
    "DepthSourceLineage",
    "UM_BOOK_DEPTH_HEADER",
    "parse_um_book_depth",
    "depths_to_numpy",
    "total_depth",
    "bid_ask_imbalance",
]
