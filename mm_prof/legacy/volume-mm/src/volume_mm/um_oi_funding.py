"""Normalize Binance USDⓈ-M open-interest and funding observations.

Open interest and funding are reported at their native, comparatively slow cadence.
This module deliberately keeps one canonical record per source row; it never expands
or forward-fills those observations to a trade or bar timeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from typing import Any

import numpy as np

from .constants import MarketType
from .models import OpenInterestFunding


# Normalized (lowercase, punctuation-free) source field names.  Binance API
# exports use camelCase while archive CSVs and caller exports often use snake_case.
_EVENT_TIME_FIELDS = ("timestamp", "eventtime", "eventtimems", "time", "t")
_FUNDING_TIME_FIELDS = ("fundingtime", "fundingtimems", "funding_time")
_FUNDING_RATE_FIELDS = ("fundingrate", "funding_rate", "lastfundingrate")
_OPEN_INTEREST_BASE_FIELDS = (
    "sumopeninterest",
    "openinterest",
    "openinterestbaseqty",
    "open_interest_base_qty",
)
_OPEN_INTEREST_QUOTE_FIELDS = (
    "sumopeninterestvalue",
    "openinterestvalue",
    "openinterestquoteqty",
    "open_interest_quote_qty",
)
_SYMBOL_FIELDS = ("symbol", "pair", "contract")


@dataclass(frozen=True, slots=True)
class OIFundingAlignment:
    """The newest native-cadence observation eligible for one event time.

    ``observation`` and ``age_ms`` are retained for stale records so a caller can
    audit why a value was unavailable.  Conditioning code MUST use an observation
    only when ``available`` is true.
    """

    observation: OpenInterestFunding | None
    age_ms: int | None
    available: bool

    @property
    def fresh_observation(self) -> OpenInterestFunding | None:
        """Return the observation only if it satisfies the requested freshness."""
        return self.observation if self.available else None


def normalize_um_oi_funding_rows(
    rows: Iterable[Mapping[str, Any] | Sequence[Any]] | np.ndarray,
    *,
    symbol: str | None = None,
    source_file: str,
    source_sha256: str,
    ingest_version: str,
    venue: str = "binance",
    columns: Sequence[str] | None = None,
) -> tuple[OpenInterestFunding, ...]:
    """Convert caller-supplied Binance UM CSV/API rows to immutable records.

    Mapping rows may use Binance's API names (for example ``sumOpenInterest`` and
    ``fundingTime``) or their snake-case equivalents.  Positional CSV rows require
    ``columns``.  The returned tuple preserves the input row order and each source
    timestamp exactly; no timeline expansion, resampling, or imputation occurs.
    """

    normalized_columns = _normalize_columns(columns)
    records: list[OpenInterestFunding] = []
    for row_number, row in enumerate(rows, start=1):
        values = _normalize_row(row, normalized_columns, row_number)
        record_symbol = _first_value(values, _SYMBOL_FIELDS)
        resolved_symbol = symbol if symbol is not None else _require_text(record_symbol, "symbol", row_number)
        if symbol is not None and record_symbol is not None and str(record_symbol).strip() != symbol:
            raise ValueError(f"row {row_number}: row symbol does not match requested symbol")

        event_time_value = _first_value(values, _EVENT_TIME_FIELDS)
        funding_rate_value = _first_value(values, _FUNDING_RATE_FIELDS)
        funding_time_value = _first_value(values, _FUNDING_TIME_FIELDS)
        event_time_ms = _parse_timestamp(event_time_value, "event timestamp", row_number)
        funding_rate = _parse_optional_float(funding_rate_value, "funding rate", row_number)
        funding_time_ms = (
            _parse_timestamp(funding_time_value, "funding timestamp", row_number)
            if _present(funding_time_value)
            else (event_time_ms if funding_rate is not None else None)
        )
        open_interest_base_qty = _parse_optional_float(
            _first_value(values, _OPEN_INTEREST_BASE_FIELDS), "open interest", row_number
        )
        open_interest_quote_qty = _parse_optional_float(
            _first_value(values, _OPEN_INTEREST_QUOTE_FIELDS), "open-interest value", row_number
        )
        if open_interest_quote_qty is not None and open_interest_base_qty is None:
            raise ValueError(
                f"row {row_number}: open interest base quantity is required when open-interest value is present"
            )


        records.append(
            OpenInterestFunding(
                venue=venue,
                market_type=MarketType.UM,
                symbol=resolved_symbol,
                event_time_ms=event_time_ms,
                source_file=source_file,
                source_sha256=source_sha256,
                ingest_version=ingest_version,
                open_interest_base_qty=open_interest_base_qty,
                open_interest_quote_qty=open_interest_quote_qty,
                funding_rate=funding_rate,
                funding_time_ms=funding_time_ms,
            )
        )
    return tuple(records)


def align_open_interest_funding(
    observations: Iterable[OpenInterestFunding] | np.ndarray,
    event_time_ms: int,
    *,
    max_age_ms: int,
) -> OIFundingAlignment:
    """Return the latest non-future observation and its explicit freshness.

    The lookup never uses an observation newer than ``event_time_ms``.  ``max_age_ms``
    is mandatory so consumers cannot accidentally treat slow data as current.  If
    the newest eligible observation is stale, it remains inspectable in the result
    but ``available`` is false and ``fresh_observation`` is ``None``.
    """

    target_time_ms = _require_timestamp(event_time_ms, "event_time_ms")
    if isinstance(max_age_ms, bool) or not isinstance(max_age_ms, Integral) or max_age_ms < 0:
        raise ValueError("max_age_ms must be a non-negative integer")

    indexed = list(enumerate(observations))
    if not indexed:
        return OIFundingAlignment(observation=None, age_ms=None, available=False)
    if any(not isinstance(observation, OpenInterestFunding) for _, observation in indexed):
        raise TypeError("observations must contain OpenInterestFunding records")

    # The input need not be sorted.  Input position breaks timestamp ties so the
    # result is deterministic and corresponds to the final source row at that time.
    indexed.sort(key=lambda item: (item[1].event_time_ms, item[0]))
    times = np.fromiter((observation.event_time_ms for _, observation in indexed), dtype=np.int64)
    position = int(np.searchsorted(times, target_time_ms, side="right")) - 1
    if position < 0:
        return OIFundingAlignment(observation=None, age_ms=None, available=False)

    observation = indexed[position][1]
    age_ms = target_time_ms - observation.event_time_ms
    return OIFundingAlignment(
        observation=observation,
        age_ms=age_ms,
        available=age_ms <= max_age_ms,
    )


def _normalize_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
    if columns is None:
        return None
    normalized = tuple(_normalize_field_name(column) for column in columns)
    if not normalized or any(not column for column in normalized):
        raise ValueError("columns must contain non-empty field names")
    if len(set(normalized)) != len(normalized):
        raise ValueError("columns contain duplicate normalized field names")
    return normalized


def _normalize_row(
    row: Mapping[str, Any] | Sequence[Any], columns: tuple[str, ...] | None, row_number: int
) -> dict[str, Any]:
    if isinstance(row, Mapping):
        raw_values = row.items()
    elif getattr(getattr(row, "dtype", None), "names", None):
        raw_values = ((name, row[name]) for name in row.dtype.names)
    else:
        if isinstance(row, (str, bytes)) or columns is None:
            raise ValueError(f"row {row_number}: positional rows require columns")
        if len(row) != len(columns):
            raise ValueError(f"row {row_number}: row length does not match columns")
        return dict(zip(columns, row, strict=True))

    values: dict[str, Any] = {}
    for key, value in raw_values:
        normalized_key = _normalize_field_name(str(key))
        if not normalized_key:
            raise ValueError(f"row {row_number}: field names must be non-empty")
        if normalized_key in values:
            raise ValueError(f"row {row_number}: duplicate normalized field {key!r}")
        values[normalized_key] = value
    return values


def _normalize_field_name(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _first_value(values: Mapping[str, Any], fields: Sequence[str]) -> Any:
    for field in fields:
        value = values.get(_normalize_field_name(field))
        if _present(value):
            return value
    return None


def _present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _require_text(value: Any, field_name: str, row_number: int) -> str:
    if not _present(value):
        raise ValueError(f"row {row_number}: {field_name} is required")
    text = str(value).strip()
    if not text:
        raise ValueError(f"row {row_number}: {field_name} is required")
    return text


def _parse_timestamp(value: Any, field_name: str, row_number: int) -> int:
    if not _present(value):
        raise ValueError(f"row {row_number}: {field_name} is required")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"row {row_number}: {field_name} must be a UTC epoch-millisecond integer") from error
    if not parsed.is_finite() or parsed != parsed.to_integral_value() or parsed <= 0:
        raise ValueError(f"row {row_number}: {field_name} must be a positive UTC epoch-millisecond integer")
    return int(parsed)


def _require_timestamp(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{field_name} must be a positive UTC epoch-millisecond integer")
    return int(value)


def _parse_optional_float(value: Any, field_name: str, row_number: int) -> float | None:
    if not _present(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"row {row_number}: {field_name} must be numeric") from error


__all__ = ["OIFundingAlignment", "align_open_interest_funding", "normalize_um_oi_funding_rows"]
