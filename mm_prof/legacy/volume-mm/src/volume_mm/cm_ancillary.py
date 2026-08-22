"""Strict COIN-M ancillary-source adapters.

The CM archives are intentionally parsed here, rather than routed through the
USD-M parsers: a CM ``depth``/``original_quantity`` is a contract quantity,
not a UM base quantity.  Every ingestion result also carries an explicit
source interval state, so missing or empty source files cannot become zeroes.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Any, TextIO, TypeVar

from .constants import AggressorSide, DepthKind, MarketType
from .models import DepthSample, Liquidation, MarketRecord, OpenInterestFunding
from .um_oi_funding import OIFundingAlignment, align_open_interest_funding

CM_BOOK_DEPTH_HEADER = ("timestamp", "percentage", "depth", "notional")
_CM_LIQUIDATION_COLUMNS = {
    "symbol",
    "side",
    "order_type",
    "time_in_force",
    "original_quantity",
    "price",
    "average_price",
    "order_status",
    "last_filled_quantity",
    "accumulated_filled_quantity",
    "order_trade_time",
}
_DECIMAL = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INTEGER = re.compile(r"\d+\Z")
_RecordT = TypeVar("_RecordT", DepthSample, Liquidation, OpenInterestFunding)


class CMCoverageState(StrEnum):
    """Availability state of a requested CM source interval."""

    OBSERVED = "observed"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class CMCoverage:
    """Lineage and availability for one half-open CM source interval.

    ``EMPTY`` proves that an obtainable source had no rows.  ``UNAVAILABLE``
    says nothing about market activity and must not be treated as an empty
    interval.
    """

    start_time_ms: int
    end_time_ms: int
    state: CMCoverageState
    source_file: str
    source_sha256: str | None = None
    record_count: int = 0

    def __post_init__(self) -> None:
        _validate_interval(self.start_time_ms, self.end_time_ms)
        _require_text(self.source_file, "source_file")
        state = CMCoverageState(self.state)
        object.__setattr__(self, "state", state)
        if isinstance(self.record_count, bool) or not isinstance(self.record_count, int) or self.record_count < 0:
            raise ValueError("record_count must be a non-negative integer")
        if self.source_sha256 is not None:
            object.__setattr__(self, "source_sha256", _source_digest(self.source_sha256))
        if state is CMCoverageState.OBSERVED and self.record_count == 0:
            raise ValueError("observed coverage requires at least one record")
        if state is CMCoverageState.EMPTY and self.record_count != 0:
            raise ValueError("empty coverage cannot contain records")
        if state is CMCoverageState.UNAVAILABLE:
            if self.record_count != 0 or self.source_sha256 is not None:
                raise ValueError("unavailable coverage cannot claim records or a source digest")
        elif self.source_sha256 is None:
            raise ValueError("covered source intervals require source_sha256")

    @property
    def is_available(self) -> bool:
        """Whether a source archive was successfully read."""
        return self.state is not CMCoverageState.UNAVAILABLE

    @property
    def is_empty(self) -> bool:
        """Whether a read source explicitly contained no records."""
        return self.state is CMCoverageState.EMPTY


@dataclass(frozen=True, slots=True)
class CMAncillarySnapshot:
    """CM records plus non-overlapping source-interval coverage."""

    records: tuple[_RecordT, ...]
    coverage: tuple[CMCoverage, ...]

    def __post_init__(self) -> None:
        records = tuple(self.records)
        coverage = tuple(sorted(self.coverage, key=lambda interval: interval.start_time_ms))
        if not all(isinstance(record, (DepthSample, Liquidation, OpenInterestFunding)) for record in records):
            raise TypeError("records must contain ancillary market records")
        if not all(record.market_type is MarketType.CM for record in records):
            raise ValueError("CM ancillary snapshots cannot contain non-CM records")
        if not all(isinstance(interval, CMCoverage) for interval in coverage):
            raise TypeError("coverage must contain CMCoverage intervals")
        for preceding, following in zip(coverage, coverage[1:]):
            if preceding.end_time_ms > following.start_time_ms:
                raise ValueError("coverage intervals must not overlap")
        counts = {interval: 0 for interval in coverage}
        for record in records:
            interval = next(
                (item for item in coverage if item.start_time_ms <= record.event_time_ms < item.end_time_ms), None
            )
            if interval is None:
                raise ValueError("every record must fall within a coverage interval")
            if interval.state is not CMCoverageState.OBSERVED:
                raise ValueError("records require observed coverage")
            if interval.source_file != record.source_file or interval.source_sha256 != record.source_sha256:
                raise ValueError("record lineage must match its coverage source")
            counts[interval] += 1
        if any(interval.state is CMCoverageState.OBSERVED and counts[interval] != interval.record_count for interval in coverage):
            raise ValueError("observed coverage record_count must match normalized records")
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "coverage", coverage)

    def has_coverage(self, start_time_ms: int, end_time_ms: int) -> bool:
        """Return whether available source intervals continuously cover a range."""
        _validate_interval(start_time_ms, end_time_ms)
        cursor = start_time_ms
        for interval in self.coverage:
            if interval.end_time_ms <= cursor:
                continue
            if interval.start_time_ms > cursor or not interval.is_available:
                return False
            cursor = min(end_time_ms, interval.end_time_ms)
            if cursor == end_time_ms:
                return True
        return False


@dataclass(frozen=True, slots=True)
class CMDepthSourceLineage:
    """Caller-provided lineage applied to one CM ``bookDepth`` archive."""

    venue: str
    symbol: str
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        MarketRecord(
            venue=self.venue,
            market_type=MarketType.CM,
            symbol=self.symbol,
            event_time_ms=1,
            source_file=self.source_file,
            source_sha256=self.source_sha256,
            ingest_version=self.ingest_version,
        )
        object.__setattr__(self, "source_sha256", _source_digest(self.source_sha256))


def parse_cm_book_depth(
    data: str | bytes | PathLike[str] | Iterable[str] | TextIO, *, lineage: CMDepthSourceLineage
) -> tuple[DepthSample, ...]:
    """Parse CM sampled aggregate ``bookDepth`` without inventing L2/BBO state.

    Binance Vision's CM ``depth`` is retained as a contract quantity and its
    ``notional`` as the source quote aggregate; neither value is relabelled as
    a UM base quantity.
    """
    if not isinstance(lineage, CMDepthSourceLineage):
        raise TypeError("lineage must be a CMDepthSourceLineage")
    rows = iter(_csv_rows(data))
    try:
        header = next(rows)
    except StopIteration as error:
        raise ValueError("CM bookDepth CSV is missing its header") from error
    if tuple(header) != CM_BOOK_DEPTH_HEADER:
        raise ValueError("unexpected CM bookDepth CSV header; expected " + ",".join(CM_BOOK_DEPTH_HEADER))

    samples: list[DepthSample] = []
    previous_time: int | None = None
    for row_number, row in enumerate(rows, start=2):
        if len(row) != len(CM_BOOK_DEPTH_HEADER):
            raise ValueError(f"row {row_number}: expected {len(CM_BOOK_DEPTH_HEADER)} columns")
        event_time_ms = _parse_timestamp(row[0], "timestamp", row_number)
        if previous_time is not None and event_time_ms < previous_time:
            raise ValueError(f"row {row_number}: timestamp must not decrease within a source")
        samples.append(
            DepthSample(
                venue=lineage.venue,
                market_type=MarketType.CM,
                symbol=lineage.symbol,
                event_time_ms=event_time_ms,
                source_file=lineage.source_file,
                source_sha256=lineage.source_sha256,
                ingest_version=lineage.ingest_version,
                depth_percentage=_parse_nonnegative_decimal(row[1], "percentage", row_number),
                aggregate_contracts_qty=_parse_nonnegative_decimal(row[2], "depth", row_number),
                aggregate_quote_qty=_parse_nonnegative_decimal(row[3], "notional", row_number),
                depth_kind=DepthKind.SAMPLED_AGGREGATE,
            )
        )
        previous_time = event_time_ms
    return tuple(samples)


def parse_cm_liquidation_rows(
    rows: Iterable[Mapping[str, object]], *, source_file: str, source_sha256: str, ingest_version: str, venue: str = "binance"
) -> tuple[Liquidation, ...]:
    """Normalize strict CM liquidationSnapshot rows in native contract units."""
    digest = _source_digest(source_sha256)
    _require_text(source_file, "source_file")
    _require_text(ingest_version, "ingest_version")
    materialized = tuple(rows)
    if not materialized:
        return ()
    if not all(isinstance(row, Mapping) for row in materialized):
        raise TypeError("rows must contain mapping instances")
    expected = set(materialized[0])
    if expected != _CM_LIQUIDATION_COLUMNS:
        raise ValueError("unexpected CM liquidation CSV header")
    records: list[Liquidation] = []
    for row_number, row in enumerate(materialized, start=2):
        if set(row) != expected:
            raise ValueError(f"row {row_number}: liquidation row columns differ from the header")
        _require_text(row["order_type"], "order_type", row_number)
        _require_text(row["time_in_force"], "time_in_force", row_number)
        _require_text(row["order_status"], "order_status", row_number)
        _parse_nonnegative_decimal(row["last_filled_quantity"], "last_filled_quantity", row_number)
        _parse_nonnegative_decimal(row["accumulated_filled_quantity"], "accumulated_filled_quantity", row_number)
        average_price = row["average_price"]
        price = (
            _parse_positive_decimal(average_price, "average_price", row_number)
            if _present(average_price) and _parse_nonnegative_decimal(average_price, "average_price", row_number) != 0
            else _parse_positive_decimal(row["price"], "price", row_number)
        )
        side_text = _require_text(row["side"], "side", row_number).lower()
        try:
            side = AggressorSide(side_text)
        except ValueError as error:
            raise ValueError(f"row {row_number}: side must be BUY or SELL") from error
        records.append(
            Liquidation(
                venue=venue,
                market_type=MarketType.CM,
                symbol=_require_text(row["symbol"], "symbol", row_number),
                event_time_ms=_parse_timestamp(row["order_trade_time"], "order_trade_time", row_number),
                source_file=source_file,
                source_sha256=digest,
                ingest_version=ingest_version,
                liquidation_id=f"{digest}:{row_number}",
                side=side,
                price=price,
                contracts_qty=_parse_positive_decimal(row["original_quantity"], "original_quantity", row_number),
            )
        )
    return tuple(records)


def parse_cm_liquidation_csv(
    source: str | bytes | PathLike[str] | TextIO, *, source_file: str, source_sha256: str, ingest_version: str, venue: str = "binance"
) -> tuple[Liquidation, ...]:
    """Parse a UTF-8 CM liquidationSnapshot CSV payload or path."""
    reader = csv.DictReader(io.StringIO(_read_text(source)))
    if reader.fieldnames is None or set(reader.fieldnames) != _CM_LIQUIDATION_COLUMNS or len(reader.fieldnames) != len(_CM_LIQUIDATION_COLUMNS):
        raise ValueError("unexpected CM liquidation CSV header")
    rows = [dict(row) for row in reader if row is not None and any(_present(value) for value in row.values())]
    return parse_cm_liquidation_rows(rows, source_file=source_file, source_sha256=source_sha256, ingest_version=ingest_version, venue=venue)


def normalize_cm_oi_funding_rows(
    rows: Iterable[Mapping[str, Any] | Sequence[Any]], *, source_file: str, source_sha256: str, ingest_version: str,
    symbol: str | None = None, venue: str = "binance", columns: Sequence[str] | None = None,
) -> tuple[OpenInterestFunding, ...]:
    """Normalize CM OI/funding CSV-style rows without cadence expansion.

    CM open interest is contracts.  ``sumOpenInterestValue`` is retained only
    as an explicitly named base quantity when supplied by the source.
    """
    digest = _source_digest(source_sha256)
    _require_text(source_file, "source_file")
    _require_text(ingest_version, "ingest_version")
    normalized_columns = _normalize_columns(columns)
    records: list[OpenInterestFunding] = []
    for row_number, row in enumerate(rows, start=1):
        values = _normalize_oi_row(row, normalized_columns, row_number)
        record_symbol = _first(values, ("symbol", "pair", "contract"))
        resolved_symbol = symbol if symbol is not None else _require_text(record_symbol, "symbol", row_number)
        if symbol is not None and _present(record_symbol) and str(record_symbol).strip() != symbol:
            raise ValueError(f"row {row_number}: row symbol does not match requested symbol")
        funding_rate_value = _first(values, ("fundingrate", "lastfundingrate"))
        funding_rate = _parse_optional_decimal(funding_rate_value, "funding_rate", row_number)
        event_value = _first(values, ("timestamp", "eventtime", "time"))
        funding_time_value = _first(values, ("fundingtime",))
        if not _present(event_value):
            event_value = funding_time_value
        event_time_ms = _parse_timestamp(event_value, "event timestamp", row_number)
        funding_time_ms = _parse_timestamp(funding_time_value, "funding timestamp", row_number) if _present(funding_time_value) else (event_time_ms if funding_rate is not None else None)
        records.append(
            OpenInterestFunding(
                venue=venue,
                market_type=MarketType.CM,
                symbol=resolved_symbol,
                event_time_ms=event_time_ms,
                source_file=source_file,
                source_sha256=digest,
                ingest_version=ingest_version,
                open_interest_contracts_qty=_parse_optional_decimal(_first(values, ("sumopeninterest", "openinterest", "openinterestcontractsqty")), "open_interest_contracts_qty", row_number),
                open_interest_base_qty=_parse_optional_decimal(_first(values, ("sumopeninterestvalue", "openinterestbaseqty")), "open_interest_base_qty", row_number),
                open_interest_quote_qty=_parse_optional_decimal(_first(values, ("openinterestquoteqty",)), "open_interest_quote_qty", row_number),
                funding_rate=funding_rate,
                funding_time_ms=funding_time_ms,
            )
        )
    return tuple(records)


def parse_cm_oi_funding_csv(
    source: str | bytes | PathLike[str] | TextIO, *, source_file: str, source_sha256: str, ingest_version: str,
    symbol: str | None = None, venue: str = "binance",
) -> tuple[OpenInterestFunding, ...]:
    """Parse a headed CM OI/funding CSV; unknown or duplicate fields are rejected."""
    reader = csv.DictReader(io.StringIO(_read_text(source)))
    if reader.fieldnames is None:
        raise ValueError("CM OI/funding CSV must include a header")
    return normalize_cm_oi_funding_rows(
        (dict(row) for row in reader if row is not None and any(_present(value) for value in row.values())),
        source_file=source_file, source_sha256=source_sha256, ingest_version=ingest_version, symbol=symbol, venue=venue,
    )


def ingest_cm_book_depth(
    source: str | bytes | PathLike[str] | Iterable[str] | TextIO | None, *, start_time_ms: int, end_time_ms: int,
    lineage: CMDepthSourceLineage, available: bool,
) -> CMAncillarySnapshot:
    """Ingest one CM bookDepth interval with explicit unavailable/empty status."""
    records = _ingest(source, start_time_ms=start_time_ms, end_time_ms=end_time_ms, source_file=lineage.source_file,
        source_sha256=lineage.source_sha256 if available else None, available=available,
        parser=lambda payload: parse_cm_book_depth(payload, lineage=lineage))
    return records


def ingest_cm_liquidation_snapshot(
    source: str | bytes | PathLike[str] | TextIO | None, *, start_time_ms: int, end_time_ms: int, source_file: str,
    source_sha256: str | None, ingest_version: str, available: bool, venue: str = "binance",
) -> CMAncillarySnapshot:
    """Ingest one CM liquidation interval without converting missing data to zero."""
    return _ingest(source, start_time_ms=start_time_ms, end_time_ms=end_time_ms, source_file=source_file,
        source_sha256=source_sha256, available=available,
        parser=lambda payload: parse_cm_liquidation_csv(payload, source_file=source_file, source_sha256=_required_digest(source_sha256), ingest_version=ingest_version, venue=venue))


def ingest_cm_oi_funding(
    source: str | bytes | PathLike[str] | TextIO | None, *, start_time_ms: int, end_time_ms: int, source_file: str,
    source_sha256: str | None, ingest_version: str, available: bool, symbol: str | None = None, venue: str = "binance",
) -> CMAncillarySnapshot:
    """Ingest one native-cadence CM OI/funding source interval with coverage."""
    return _ingest(source, start_time_ms=start_time_ms, end_time_ms=end_time_ms, source_file=source_file,
        source_sha256=source_sha256, available=available,
        parser=lambda payload: parse_cm_oi_funding_csv(payload, source_file=source_file, source_sha256=_required_digest(source_sha256), ingest_version=ingest_version, symbol=symbol, venue=venue))


def align_cm_open_interest_funding(
    observations: Iterable[OpenInterestFunding], event_time_ms: int, *, max_age_ms: int
) -> OIFundingAlignment:
    """Align only CM observations, retaining the generic explicit freshness result."""
    materialized = tuple(observations)
    if any(not isinstance(item, OpenInterestFunding) or item.market_type is not MarketType.CM for item in materialized):
        raise ValueError("align_cm_open_interest_funding accepts only CM observations")
    return align_open_interest_funding(materialized, event_time_ms, max_age_ms=max_age_ms)


def _ingest(source: Any, *, start_time_ms: int, end_time_ms: int, source_file: str, source_sha256: str | None,
            available: bool, parser: Any) -> CMAncillarySnapshot:
    _validate_interval(start_time_ms, end_time_ms)
    if not available:
        if source is not None or source_sha256 is not None:
            raise ValueError("unavailable coverage must not provide a source or source_sha256")
        return CMAncillarySnapshot((), (CMCoverage(start_time_ms, end_time_ms, CMCoverageState.UNAVAILABLE, source_file),))
    if source is None or source_sha256 is None:
        raise ValueError("available coverage requires a source and source_sha256")
    records = parser(source)
    if any(not start_time_ms <= record.event_time_ms < end_time_ms for record in records):
        raise ValueError("record event lies outside its declared coverage interval")
    state = CMCoverageState.OBSERVED if records else CMCoverageState.EMPTY
    return CMAncillarySnapshot(records, (CMCoverage(start_time_ms, end_time_ms, state, source_file, source_sha256, len(records)),))


def _csv_rows(data: str | bytes | PathLike[str] | Iterable[str] | TextIO) -> Iterable[list[str]]:
    if isinstance(data, bytes):
        return csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if isinstance(data, str):
        return csv.reader(io.StringIO(data, newline=""))
    if isinstance(data, PathLike):
        with open(data, encoding="utf-8-sig", newline="") as handle:
            return tuple(csv.reader(handle))
    return csv.reader(data)


def _read_text(source: str | bytes | PathLike[str] | TextIO) -> str:
    if isinstance(source, PathLike):
        return Path(source).read_text(encoding="utf-8-sig")
    if isinstance(source, bytes):
        return source.decode("utf-8-sig")
    if isinstance(source, str):
        return source
    if hasattr(source, "read"):
        text = source.read()
        if isinstance(text, str):
            return text
    raise TypeError("source must be CSV text, bytes, a path, or a text stream")


def _validate_interval(start_time_ms: int, end_time_ms: int) -> None:
    if isinstance(start_time_ms, bool) or not isinstance(start_time_ms, int) or start_time_ms <= 0:
        raise ValueError("start_time_ms must be a positive UTC epoch-millisecond integer")
    if isinstance(end_time_ms, bool) or not isinstance(end_time_ms, int) or end_time_ms <= start_time_ms:
        raise ValueError("end_time_ms must be greater than start_time_ms")


def _source_digest(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
        raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 digest")
    return value.lower()


def _required_digest(value: str | None) -> str:
    if value is None:
        raise ValueError("available coverage requires source_sha256")
    return _source_digest(value)


def _require_text(value: object, field_name: str, row_number: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        prefix = f"row {row_number}: " if row_number is not None else ""
        raise ValueError(f"{prefix}{field_name} must be a non-empty string")
    return value.strip()


def _present(value: object) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _parse_timestamp(value: object, field_name: str, row_number: int) -> int:
    if not isinstance(value, str) or not _INTEGER.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a positive UTC epoch-millisecond integer")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"row {row_number}: {field_name} must be a positive UTC epoch-millisecond integer")
    return parsed


def _parse_nonnegative_decimal(value: object, field_name: str, row_number: int) -> float:
    if not isinstance(value, str) or not _DECIMAL.fullmatch(value):
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative decimal")
    parsed = float(value)
    if not isfinite(parsed) or parsed < 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite non-negative decimal")
    return parsed


def _parse_positive_decimal(value: object, field_name: str, row_number: int) -> float:
    parsed = _parse_nonnegative_decimal(value, field_name, row_number)
    if parsed == 0:
        raise ValueError(f"row {row_number}: {field_name} must be a finite positive decimal")
    return parsed


def _normalize_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
    if columns is None:
        return None
    normalized = tuple(_normalize_field(field) for field in columns)
    if not normalized or any(not field for field in normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("columns must contain unique non-empty CM OI/funding field names")
    return normalized


def _normalize_oi_row(row: Mapping[str, Any] | Sequence[Any], columns: tuple[str, ...] | None, row_number: int) -> dict[str, Any]:
    if isinstance(row, Mapping):
        raw_values = row.items()
    else:
        if isinstance(row, (str, bytes)) or columns is None or len(row) != len(columns):
            raise ValueError(f"row {row_number}: positional rows require matching columns")
        raw_values = zip(columns, row, strict=True)
    values: dict[str, Any] = {}
    allowed = {"symbol", "pair", "contract", "timestamp", "eventtime", "time", "fundingtime", "fundingrate", "lastfundingrate", "sumopeninterest", "openinterest", "openinterestcontractsqty", "sumopeninterestvalue", "openinterestbaseqty", "openinterestquoteqty"}
    for key, value in raw_values:
        field = _normalize_field(str(key))
        if not field or field not in allowed:
            raise ValueError(f"row {row_number}: unsupported CM OI/funding field {key!r}")
        if field in values:
            raise ValueError(f"row {row_number}: duplicate normalized field {key!r}")
        values[field] = value
    return values


def _normalize_field(value: str) -> str:
    return "".join(char for char in value.lower() if char.isalnum())


def _first(values: Mapping[str, Any], names: Sequence[str]) -> Any:
    return next((values[name] for name in names if _present(values.get(name))), None)


def _parse_optional_decimal(value: Any, field_name: str, row_number: int) -> float | None:
    if not _present(value):
        return None
    try:
        parsed = float(Decimal(str(value)))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"row {row_number}: {field_name} must be numeric") from error
    if not isfinite(parsed):
        raise ValueError(f"row {row_number}: {field_name} must be finite")
    if field_name.startswith("open_interest") and parsed < 0:
        raise ValueError(f"row {row_number}: {field_name} must be non-negative")
    return parsed


__all__ = [
    "CMAncillarySnapshot", "CMBookDepthSnapshot", "CMCoverage", "CMCoverageState", "CMDepthSourceLineage",
    "CM_BOOK_DEPTH_HEADER", "OIFundingAlignment", "align_cm_open_interest_funding", "ingest_cm_book_depth",
    "ingest_cm_liquidation_snapshot", "ingest_cm_oi_funding", "normalize_cm_oi_funding_rows", "parse_cm_book_depth",
    "parse_cm_liquidation_csv", "parse_cm_liquidation_rows", "parse_cm_oi_funding_csv",
]

# Readability aliases preserve the same common coverage contract for each source type.
CMBookDepthSnapshot = CMAncillarySnapshot
