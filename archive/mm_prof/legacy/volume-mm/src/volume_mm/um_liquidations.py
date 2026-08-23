"""USDⓈ-M liquidation-snapshot normalization with explicit archive coverage.

Binance Vision's ``liquidationSnapshot`` archive reports liquidation orders rather
than an aggregate liquidation-volume series.  This module deliberately retains
that distinction: an unavailable archive interval is not an empty interval and
neither is converted into a synthetic zero-valued liquidation observation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from io import StringIO
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Iterable, Mapping, TextIO

import numpy as np

from .constants import AggressorSide, MarketType
from .models import Liquidation


class LiquidationCoverageState(StrEnum):
    """What is known about a requested liquidation archive interval."""

    OBSERVED = "observed"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class LiquidationCoverage:
    """Provenance and availability of one half-open UTC-millisecond interval.

    ``EMPTY`` means the archive was successfully obtained and contained no
    liquidation rows.  ``UNAVAILABLE`` means the archive could not be obtained
    or is not published; consumers must not treat it as zero activity.
    """

    start_time_ms: int
    end_time_ms: int
    state: LiquidationCoverageState
    source_file: str
    source_sha256: str | None = None
    record_count: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_time_ms, bool)
            or not isinstance(self.start_time_ms, int)
            or self.start_time_ms <= 0
        ):
            raise ValueError("start_time_ms must be a positive UTC epoch-millisecond integer")
        if (
            isinstance(self.end_time_ms, bool)
            or not isinstance(self.end_time_ms, int)
            or self.end_time_ms <= self.start_time_ms
        ):
            raise ValueError("end_time_ms must be greater than start_time_ms")
        if not isinstance(self.source_file, str) or not self.source_file.strip():
            raise ValueError("source_file must be a non-empty string")
        if self.source_sha256 is not None and (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in self.source_sha256)
        ):
            raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 digest when known")
        if isinstance(self.record_count, bool) or not isinstance(self.record_count, int) or self.record_count < 0:
            raise ValueError("record_count must be a non-negative integer")
        state = LiquidationCoverageState(self.state)
        object.__setattr__(self, "state", state)
        if state is LiquidationCoverageState.OBSERVED and self.record_count == 0:
            raise ValueError("observed coverage requires at least one liquidation record")
        if state is LiquidationCoverageState.EMPTY and self.record_count != 0:
            raise ValueError("empty coverage cannot contain liquidation records")
        if state is not LiquidationCoverageState.UNAVAILABLE and self.source_sha256 is None:
            raise ValueError("covered archive intervals require source_sha256")
        if state is LiquidationCoverageState.UNAVAILABLE:
            if self.record_count != 0:
                raise ValueError("unavailable coverage cannot contain liquidation records")
            if self.source_sha256 is not None:
                raise ValueError("unavailable coverage cannot claim an archive digest")

    @property
    def is_covered(self) -> bool:
        """Whether the interval is backed by a successfully read archive."""
        return self.state is not LiquidationCoverageState.UNAVAILABLE

    @property
    def is_empty(self) -> bool:
        """Whether this is archive-proven zero liquidation-row activity."""
        return self.state is LiquidationCoverageState.EMPTY


@dataclass(frozen=True, slots=True)
class LiquidationSnapshot:
    """Canonical rows plus the interval coverage needed to interpret them."""

    records: tuple[Liquidation, ...]
    coverage: tuple[LiquidationCoverage, ...]

    def __post_init__(self) -> None:
        records = tuple(self.records)
        coverage = tuple(sorted(self.coverage, key=lambda item: item.start_time_ms))
        if not all(isinstance(record, Liquidation) for record in records):
            raise ValueError("records must contain only Liquidation instances")
        if not all(isinstance(interval, LiquidationCoverage) for interval in coverage):
            raise ValueError("coverage must contain only LiquidationCoverage instances")
        for preceding, following in zip(coverage, coverage[1:]):
            if preceding.end_time_ms > following.start_time_ms:
                raise ValueError("coverage intervals must not overlap")
        for record in records:
            matching = next(
                (
                    interval
                    for interval in coverage
                    if interval.start_time_ms <= record.event_time_ms < interval.end_time_ms
                ),
                None,
            )
            if matching is None:
                raise ValueError("every liquidation record must fall within a coverage interval")
            if matching.state is not LiquidationCoverageState.OBSERVED:
                raise ValueError("liquidation records require observed coverage")
            if (
                matching.source_file != record.source_file
                or matching.source_sha256 != record.source_sha256
            ):
                raise ValueError("liquidation record lineage must match its coverage archive")
        observed_counts: dict[LiquidationCoverage, int] = {interval: 0 for interval in coverage}
        for record in records:
            for interval in coverage:
                if interval.start_time_ms <= record.event_time_ms < interval.end_time_ms:
                    observed_counts[interval] += 1
                    break
        for interval, count in observed_counts.items():
            if interval.state is LiquidationCoverageState.OBSERVED and count != interval.record_count:
                raise ValueError("observed coverage record_count must match normalized records")
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "coverage", coverage)

    def has_coverage(self, start_time_ms: int, end_time_ms: int) -> bool:
        """Return true only if archive coverage continuously proves the interval."""
        _validate_interval(start_time_ms, end_time_ms)
        cursor = start_time_ms
        for interval in self.coverage:
            if interval.end_time_ms <= cursor:
                continue
            if interval.start_time_ms > cursor or interval.state is LiquidationCoverageState.UNAVAILABLE:
                return False
            cursor = min(end_time_ms, interval.end_time_ms)
            if cursor == end_time_ms:
                return True
        return False

    def has_empty_coverage(self, start_time_ms: int, end_time_ms: int) -> bool:
        """Return true only when every instant is archive-proven to have no rows."""
        _validate_interval(start_time_ms, end_time_ms)
        cursor = start_time_ms
        for interval in self.coverage:
            if interval.end_time_ms <= cursor:
                continue
            if interval.start_time_ms > cursor or interval.state is not LiquidationCoverageState.EMPTY:
                return False
            cursor = min(end_time_ms, interval.end_time_ms)
            if cursor == end_time_ms:
                return True
        return False


# A Vision archive uses snake_case headers, while Binance's documented API order
# payload uses the corresponding camelCase spelling.  Nothing else is accepted.
_COLUMN_VARIANTS: dict[str, tuple[str, ...]] = {
    "symbol": ("symbol",),
    "side": ("side",),
    "order_type": ("order_type", "orderType"),
    "time_in_force": ("time_in_force", "timeInForce"),
    "original_quantity": ("original_quantity", "originalQuantity", "origQty"),
    "price": ("price",),
    "average_price": ("average_price", "averagePrice", "avgPrice"),
    "order_status": ("order_status", "orderStatus", "status"),
    "last_filled_quantity": ("last_filled_quantity", "lastFilledQuantity", "lastFilledQty"),
    "accumulated_filled_quantity": (
        "accumulated_filled_quantity",
        "accumulatedFilledQuantity",
        "accumulatedFilledQty",
    ),
    "order_trade_time": ("order_trade_time", "orderTradeTime"),
}


def _validate_interval(start_time_ms: int, end_time_ms: int) -> None:
    if isinstance(start_time_ms, bool) or not isinstance(start_time_ms, int) or start_time_ms <= 0:
        raise ValueError("start_time_ms must be a positive UTC epoch-millisecond integer")
    if isinstance(end_time_ms, bool) or not isinstance(end_time_ms, int) or end_time_ms <= start_time_ms:
        raise ValueError("end_time_ms must be greater than start_time_ms")


def _source_digest(source_sha256: str) -> str:
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in source_sha256)
    ):
        raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 digest")
    return source_sha256.lower()


def _resolve_columns(fieldnames: Iterable[str] | None) -> dict[str, str]:
    if fieldnames is None:
        raise ValueError("liquidation CSV must include a header row")
    headers = tuple(fieldnames)
    if any(not isinstance(header, str) or not header for header in headers):
        raise ValueError("liquidation CSV contains an empty column name")
    if len(set(headers)) != len(headers):
        raise ValueError("liquidation CSV contains duplicate column names")
    resolved: dict[str, str] = {}
    recognized: set[str] = set()
    for semantic_name, variants in _COLUMN_VARIANTS.items():
        found = tuple(header for header in headers if header in variants)
        if len(found) != 1:
            variants_text = ", ".join(variants)
            raise ValueError(f"liquidation CSV requires exactly one {semantic_name} column ({variants_text})")
        resolved[semantic_name] = found[0]
        recognized.add(found[0])
    unexpected = set(headers).difference(recognized)
    if unexpected:
        raise ValueError(f"liquidation CSV has unsupported columns: {', '.join(sorted(unexpected))}")
    return resolved


def _required_text(value: object, field_name: str, row_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"row {row_number}: {field_name} must be a non-empty string")
    return value.strip()


def _positive_decimal(value: object, field_name: str, row_number: int) -> float:
    text = _required_text(value, field_name, row_number)
    try:
        number = float(Decimal(text))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive number") from error
    if not isfinite(number) or number <= 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive number")
    return number

def _nonnegative_decimal(value: object, field_name: str, row_number: int) -> float:
    text = _required_text(value, field_name, row_number)
    try:
        number = float(Decimal(text))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative number") from error
    if not isfinite(number) or number < 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative number")
    return number


def _event_time(value: object, row_number: int) -> int:
    text = _required_text(value, "order_trade_time", row_number)
    try:
        number = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"row {row_number}: order_trade_time must be an integer epoch milliseconds") from error
    if not number.is_finite() or number != number.to_integral_value() or number <= 0:
        raise ValueError(f"row {row_number}: order_trade_time must be a positive integer epoch milliseconds")
    return int(number)


def _price(row: Mapping[str, object], columns: Mapping[str, str], row_number: int) -> float:
    """Use average execution price when supplied; otherwise retain limit price."""
    average_value = row.get(columns["average_price"])
    if not isinstance(average_value, str) or not average_value.strip():
        return _positive_decimal(row.get(columns["price"]), "price", row_number)
    try:
        average_price = Decimal(average_value.strip())
    except InvalidOperation as error:
        raise ValueError(f"row {row_number}: average_price must be a finite positive number") from error
    if average_price != 0:
        return _positive_decimal(average_value, "average_price", row_number)
    return _positive_decimal(row.get(columns["price"]), "price", row_number)


def _side(value: object, row_number: int) -> AggressorSide:
    normalized = _required_text(value, "side", row_number).upper()
    try:
        return AggressorSide(normalized.lower())
    except ValueError as error:
        raise ValueError(f"row {row_number}: side must be BUY or SELL") from error


def parse_um_liquidation_rows(
    rows: Iterable[Mapping[str, object]] | np.ndarray,
    *,
    source_file: str,
    source_sha256: str,
    ingest_version: str,
    venue: str = "binance",
) -> tuple[Liquidation, ...]:
    """Normalize strict Vision/API-shaped liquidation rows into immutable records.

    ``original_quantity`` is retained as USDⓈ-M's base quantity.  The source has
    no durable liquidation identifier, so the archive digest and physical CSV
    row number form a stable, lineage-preserving identifier.
    """
    digest = _source_digest(source_sha256)
    if not isinstance(source_file, str) or not source_file.strip():
        raise ValueError("source_file must be a non-empty string")
    if not isinstance(ingest_version, str) or not ingest_version.strip():
        raise ValueError("ingest_version must be a non-empty string")
    if isinstance(rows, np.ndarray):
        if rows.dtype.names is None:
            raise ValueError("NumPy liquidation rows must be a structured array with named columns")
        materialized_rows = tuple(
            {name: str(row[name]) for name in rows.dtype.names}
            for row in rows
        )
    else:
        materialized_rows = tuple(rows)
    if not materialized_rows:
        return ()
    if not all(isinstance(row, Mapping) for row in materialized_rows):
        raise ValueError("rows must contain mapping instances")
    columns = _resolve_columns(materialized_rows[0].keys())
    expected_headers = set(columns.values())
    records: list[Liquidation] = []
    for row_number, row in enumerate(materialized_rows, start=2):
        if set(row.keys()) != expected_headers:
            raise ValueError(f"row {row_number}: liquidation row columns differ from the header")
        symbol = _required_text(row.get(columns["symbol"]), "symbol", row_number)
        # Require the documented order metadata even though it is not represented
        # on Liquidation; accepting an incomplete row silently changes its meaning.
        _required_text(row.get(columns["order_type"]), "order_type", row_number)
        _required_text(row.get(columns["time_in_force"]), "time_in_force", row_number)
        _required_text(row.get(columns["order_status"]), "order_status", row_number)
        _nonnegative_decimal(row.get(columns["last_filled_quantity"]), "last_filled_quantity", row_number)
        _nonnegative_decimal(
            row.get(columns["accumulated_filled_quantity"]), "accumulated_filled_quantity", row_number
        )
        records.append(
            Liquidation(
                venue=venue,
                market_type=MarketType.UM,
                symbol=symbol,
                event_time_ms=_event_time(row.get(columns["order_trade_time"]), row_number),
                source_file=source_file,
                source_sha256=digest,
                ingest_version=ingest_version,
                liquidation_id=f"{digest}:{row_number}",
                side=_side(row.get(columns["side"]), row_number),
                price=_price(row, columns, row_number),
                contracts_qty=None,
                base_qty=_positive_decimal(row.get(columns["original_quantity"]), "original_quantity", row_number),
                quote_qty=None,
            )
        )
    return tuple(records)


def parse_um_liquidation_csv(
    source: str | bytes | PathLike[str] | TextIO,
    *,
    source_file: str,
    source_sha256: str,
    ingest_version: str,
    venue: str = "binance",
) -> tuple[Liquidation, ...]:
    """Parse a UTF-8 Binance Vision liquidationSnapshot CSV payload or path."""
    if isinstance(source, PathLike):
        text = Path(source).read_text(encoding="utf-8-sig")
    elif isinstance(source, bytes):
        text = source.decode("utf-8-sig")
    elif isinstance(source, str):
        text = source
    elif hasattr(source, "read"):
        text = source.read()
        if not isinstance(text, str):
            raise ValueError("liquidation CSV text stream must yield str data")
    else:
        raise TypeError("source must be CSV text, bytes, a path, or a text stream")
    reader = csv.DictReader(StringIO(text))
    columns = _resolve_columns(reader.fieldnames)
    rows: list[dict[str, object]] = []
    for row in reader:
        if row is None or all(value is None or not str(value).strip() for value in row.values()):
            continue
        rows.append(dict(row))
    if not rows:
        # Validate the header before returning an archive-proven empty result.
        return ()
    # The row parser independently validates that every row uses this header.
    # This reference also keeps column validation co-located with CSV decoding.
    del columns
    return parse_um_liquidation_rows(
        rows,
        source_file=source_file,
        source_sha256=source_sha256,
        ingest_version=ingest_version,
        venue=venue,
    )


def ingest_um_liquidation_snapshot(
    source: str | bytes | PathLike[str] | TextIO | None,
    *,
    start_time_ms: int,
    end_time_ms: int,
    source_file: str,
    source_sha256: str | None,
    ingest_version: str,
    available: bool,
    venue: str = "binance",
) -> LiquidationSnapshot:
    """Ingest one archive interval without conflating unavailable and empty data.

    For an unavailable interval, pass ``available=False`` and ``source=None``;
    no source digest is claimed and no records are manufactured.  A successfully
    read archive with no rows instead produces ``EMPTY`` coverage.
    """
    _validate_interval(start_time_ms, end_time_ms)
    if not available:
        if source is not None:
            raise ValueError("unavailable coverage must not provide a liquidation CSV source")
        if source_sha256 is not None:
            raise ValueError("unavailable coverage must not provide source_sha256")
        return LiquidationSnapshot(
            records=(),
            coverage=(
                LiquidationCoverage(
                    start_time_ms=start_time_ms,
                    end_time_ms=end_time_ms,
                    state=LiquidationCoverageState.UNAVAILABLE,
                    source_file=source_file,
                ),
            ),
        )
    if source is None:
        raise ValueError("available coverage requires a liquidation CSV source")
    if source_sha256 is None:
        raise ValueError("available coverage requires source_sha256")
    records = parse_um_liquidation_csv(
        source,
        source_file=source_file,
        source_sha256=source_sha256,
        ingest_version=ingest_version,
        venue=venue,
    )
    for record in records:
        if not start_time_ms <= record.event_time_ms < end_time_ms:
            raise ValueError("liquidation event lies outside its declared coverage interval")
    state = LiquidationCoverageState.OBSERVED if records else LiquidationCoverageState.EMPTY
    return LiquidationSnapshot(
        records=records,
        coverage=(
            LiquidationCoverage(
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                state=state,
                source_file=source_file,
                source_sha256=_source_digest(source_sha256),
                record_count=len(records),
            ),
        ),
    )


def combine_um_liquidation_snapshots(
    snapshots: Iterable[LiquidationSnapshot],
) -> LiquidationSnapshot:
    """Combine non-overlapping archive intervals while retaining each status."""
    materialized = tuple(snapshots)
    if not all(isinstance(snapshot, LiquidationSnapshot) for snapshot in materialized):
        raise ValueError("snapshots must contain LiquidationSnapshot instances")
    return LiquidationSnapshot(
        records=tuple(record for snapshot in materialized for record in snapshot.records),
        coverage=tuple(interval for snapshot in materialized for interval in snapshot.coverage),
    )


__all__ = [
    "LiquidationCoverage",
    "LiquidationCoverageState",
    "LiquidationSnapshot",
    "combine_um_liquidation_snapshots",
    "ingest_um_liquidation_snapshot",
    "parse_um_liquidation_csv",
    "parse_um_liquidation_rows",
]
