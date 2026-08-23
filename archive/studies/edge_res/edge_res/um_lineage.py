"""Strict lineage manifests for local Binance USDⓈ-M data cuts.

A manifest is deliberately derived from the concrete frames and local archive files
that produced a run.  It is not a user-editable assertion: ``validate_um_lineage``
recomputes all frame-derived facts and re-hashes every source file before a
manifest can be written or accepted.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import polars as pl

UTC = timezone.utc
_SCHEMA_VERSION = 1

# These are the idempotency keys of the persisted inputs and the natural keys of
# the Phase 0 materializations.  Unknown materialized tables still receive a
# deterministic, fully-column key so a manifest never conceals duplicates.
_KNOWN_KEYS: dict[str, tuple[str, ...]] = {
    "raw": ("symbol", "trade_id"),
    "classified_trades": ("symbol", "trade_id"),
    "depth": ("symbol", "ts", "percentage"),
    "liquidation": (
        "symbol",
        "source_time",
        "source_side",
        "source_order_type",
        "source_time_in_force",
        "source_original_quantity",
        "source_price",
        "source_average_price",
        "source_order_status",
        "source_last_filled_quantity",
        "source_filled_accumulated_quantity",
    ),
    "footprint_levels": ("symbol", "bar_start", "price"),
    "session_metrics": ("symbol", "session_id"),
    "profile_histogram": ("symbol", "profile_id", "price"),
}
_TIME_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw": ("ts",),
    "classified_trades": ("ts",),
    "depth": ("ts",),
    "liquidation": ("ts",),
    "footprint_levels": ("bar_start", "bar_end"),
    "session_metrics": ("session_start", "session_end"),
    "profile_histogram": ("profile_start", "profile_end"),
}


def _utc_instant(value: datetime | str, name: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO-8601 UTC instant") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware UTC instant")
    if value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be UTC, not an offset timezone")
    return value.astimezone(UTC)


def _format_instant(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _required_columns(name: str, frame: pl.DataFrame) -> tuple[str, ...]:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    if "symbol" not in frame.columns:
        raise ValueError(f"{name} must contain a symbol column")
    time_columns = tuple(column for column in _TIME_COLUMNS.get(name, ()) if column in frame.columns)
    if not time_columns:
        # A caller may supply another materialized table, but it must still
        # declare a timestamp rather than silently receiving no coverage.
        time_columns = tuple(column for column in frame.columns if column in {"ts", "time", "timestamp"})
    if not time_columns:
        raise ValueError(f"{name} must contain a recognized UTC time column")
    for column in time_columns:
        if not isinstance(frame.schema[column], pl.Datetime) or frame.schema[column].time_zone != "UTC":
            raise ValueError(f"{name}[{column!r}] must be a UTC datetime column")
    return time_columns


def _frame_summary(
    name: str,
    frame: pl.DataFrame,
    *,
    requested_start: datetime,
    requested_end: datetime,
    expected_symbol: str,
) -> dict[str, object]:
    time_columns = _required_columns(name, frame)
    if frame.get_column("symbol").null_count():
        raise ValueError(f"{name} contains a null symbol")
    symbols = sorted(frame.get_column("symbol").unique().to_list())
    if any(not isinstance(item, str) or not item for item in symbols):
        raise ValueError(f"{name} contains an invalid symbol")
    if any(item != expected_symbol for item in symbols):
        raise ValueError(f"{name} contains symbols outside requested symbol {expected_symbol!r}")

    timestamp_parts: list[pl.Series] = []
    for column in time_columns:
        series = frame.get_column(column)
        if series.null_count():
            raise ValueError(f"{name}[{column!r}] contains null timestamps")
        timestamp_parts.append(series)
    timestamps = pl.concat(timestamp_parts) if timestamp_parts else pl.Series([], dtype=pl.Datetime("us", "UTC"))
    if timestamps.len() and ((timestamps < requested_start) | (timestamps >= requested_end)).any():
        raise ValueError(f"{name} contains timestamps outside requested interval")

    key_columns = tuple(column for column in _KNOWN_KEYS.get(name, tuple(frame.columns)) if column in frame.columns)
    if not key_columns:
        raise ValueError(f"{name} has no usable duplicate key")
    duplicate_keys = frame.height - frame.unique(subset=list(key_columns)).height
    bbo_columns = [column for column in ("best_bid", "best_ask") if column in frame.columns]
    null_bbo = {column: frame.get_column(column).null_count() for column in bbo_columns}

    return {
        "rows": frame.height,
        "symbols": symbols,
        "key_columns": list(key_columns),
        "duplicate_key_rows": duplicate_keys,
        "null_bbo_rows": null_bbo,
        "actual_coverage": {
            "start": _format_instant(timestamps.min() if timestamps.len() else None),
            "end": _format_instant(timestamps.max() if timestamps.len() else None),
        },
    }


def _depth_completeness(depth: pl.DataFrame) -> dict[str, object]:
    required = {"symbol", "ts", "percentage", "depth", "notional"}
    missing = sorted(required - set(depth.columns))
    if missing:
        raise ValueError("depth missing required columns: " + ", ".join(missing))
    if depth.height:
        if depth.select(
            pl.any_horizontal([pl.col(column).is_null() for column in required]).any()
        ).item():
            raise ValueError("depth contains null snapshot fields")
        levels = depth.group_by(["symbol", "ts"]).agg(pl.col("percentage").n_unique().alias("levels"))
        level_counts = levels.get_column("levels")
        expected_levels = int(level_counts.max())
        incomplete = int((level_counts < expected_levels).sum())
        return {
            "snapshot_count": levels.height,
            "expected_levels_per_snapshot": expected_levels,
            "incomplete_snapshot_count": incomplete,
            "complete": incomplete == 0,
        }
    return {
        "snapshot_count": 0,
        "expected_levels_per_snapshot": 0,
        "incomplete_snapshot_count": 0,
        "complete": True,
    }


def _source_records(paths: Sequence[str | Path]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for item in paths:
        path = Path(item)
        if not path.is_file():
            raise ValueError(f"source path is not a readable file: {path}")
        digest = sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        records.append({"path": str(path), "sha256": digest.hexdigest()})
    records.sort(key=lambda record: record["path"])
    if len({record["path"] for record in records}) != len(records):
        raise ValueError("source paths must be unique per table")
    return records


def build_um_lineage_manifest(
    *,
    requested_start: datetime | str,
    requested_end: datetime | str,
    symbol: str,
    raw: pl.DataFrame,
    depth: pl.DataFrame,
    liquidation: pl.DataFrame | None,
    liquidation_available: bool,
    liquidation_reason: str | None,
    materialized: Mapping[str, pl.DataFrame],
    source_files: Mapping[str, Sequence[str | Path]],
) -> dict[str, object]:
    """Build a deterministic manifest from UM frames and their local sources.

    ``liquidation=None`` is valid *only* with ``liquidation_available=False``
    and an explanatory reason.  A zero-row liquidation frame is distinct: it
    records that an archive was available but contained no in-range rows.
    """
    start = _utc_instant(requested_start, "requested_start")
    end = _utc_instant(requested_end, "requested_end")
    if start >= end:
        raise ValueError("requested_start must be before requested_end")
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol must be a non-empty string")
    if not isinstance(liquidation_available, bool):
        raise TypeError("liquidation_available must be a bool")
    if liquidation_available != (liquidation is not None):
        raise ValueError("liquidation availability must match whether a liquidation frame was supplied")
    if liquidation_available:
        if liquidation_reason is not None:
            raise ValueError("available liquidation must not carry a missingness reason")
    elif not isinstance(liquidation_reason, str) or not liquidation_reason.strip():
        raise ValueError("unavailable liquidation requires an explicit non-empty reason")
    if not isinstance(materialized, Mapping) or not materialized:
        raise ValueError("materialized must contain at least one table")

    tables: dict[str, pl.DataFrame] = {"raw": raw, "depth": depth, **dict(materialized)}
    if liquidation is not None:
        tables["liquidation"] = liquidation
    if len(tables) != len(set(tables)):
        raise ValueError("materialized table names must not shadow input tables")
    if set(source_files) != set(tables):
        raise ValueError("source_files must provide exactly one entry for every present table")

    table_records: dict[str, object] = {}
    for name in sorted(tables):
        frame = tables[name]
        table_records[name] = {
            "requested_coverage": {"start": _format_instant(start), "end": _format_instant(end)},
            **_frame_summary(name, frame, requested_start=start, requested_end=end, expected_symbol=symbol),
            "sources": _source_records(source_files[name]),
        }
    depth_record = table_records["depth"]
    assert isinstance(depth_record, dict)
    depth_record["depth_level_completeness"] = _depth_completeness(depth)

    liquidation_record: dict[str, object]
    if liquidation_available:
        liquidation_record = {"availability": "available", "reason": None, "table": "liquidation"}
    else:
        liquidation_record = {"availability": "unavailable", "reason": liquidation_reason, "table": None}

    return {
        "schema_version": _SCHEMA_VERSION,
        "symbol": symbol,
        "requested_coverage": {"start": _format_instant(start), "end": _format_instant(end)},
        "tables": table_records,
        "liquidation": liquidation_record,
    }


def validate_um_lineage_manifest(
    manifest: Mapping[str, Any],
    *,
    raw: pl.DataFrame,
    depth: pl.DataFrame,
    liquidation: pl.DataFrame | None,
    materialized: Mapping[str, pl.DataFrame],
    source_files: Mapping[str, Sequence[str | Path]],
) -> None:
    """Reject a manifest whose claims differ from the concrete UM inputs."""
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("unsupported or missing UM lineage schema_version")
    requested = manifest.get("requested_coverage")
    liquidation_record = manifest.get("liquidation")
    if not isinstance(requested, Mapping) or not isinstance(liquidation_record, Mapping):
        raise ValueError("manifest lacks requested coverage or liquidation state")
    availability = liquidation_record.get("availability")
    if availability not in {"available", "unavailable"}:
        raise ValueError("manifest liquidation availability must be explicit")
    rebuilt = build_um_lineage_manifest(
        requested_start=requested.get("start"),
        requested_end=requested.get("end"),
        symbol=manifest.get("symbol"),
        raw=raw,
        depth=depth,
        liquidation=liquidation,
        liquidation_available=availability == "available",
        liquidation_reason=liquidation_record.get("reason"),
        materialized=materialized,
        source_files=source_files,
    )
    if dict(manifest) != rebuilt:
        raise ValueError("manifest claims are inconsistent with UM inputs")


def manifest_json(manifest: Mapping[str, Any]) -> str:
    """Serialize an already validated manifest deterministically as JSON."""
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    return json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_um_lineage_manifest(
    output: str | Path,
    manifest: Mapping[str, Any],
    *,
    raw: pl.DataFrame,
    depth: pl.DataFrame,
    liquidation: pl.DataFrame | None,
    materialized: Mapping[str, pl.DataFrame],
    source_files: Mapping[str, Sequence[str | Path]],
) -> None:
    """Validate and atomically write one JSON UM lineage manifest."""
    validate_um_lineage_manifest(
        manifest,
        raw=raw,
        depth=depth,
        liquidation=liquidation,
        materialized=materialized,
        source_files=source_files,
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        temporary.write_text(manifest_json(manifest), encoding="utf-8")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
