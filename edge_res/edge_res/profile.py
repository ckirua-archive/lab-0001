"""Pure Polars primitives for volume-profile calculations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

import polars as pl

_PROFILE_COLUMNS = [
    "symbol",
    "profile_id",
    "profile_start",
    "profile_end",
    "price",
    "volume",
]
_SESSION_COLUMNS = [
    "symbol",
    "session_id",
    "session_name",
    "session_start",
    "session_end",
    "poc",
    "vah",
    "val",
    "total_volume",
    "session_delta",
    "vwap",
    "vwap_std",
    "vwap_upper_1",
    "vwap_lower_1",
]


def _utc_datetime(value: datetime | str) -> datetime:
    """Return a UTC-aware metadata timestamp, rejecting ambiguous values."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware UTC values")
    return value.astimezone(timezone.utc)


def _validate_window(start: datetime | str, end: datetime | str) -> tuple[datetime, datetime]:
    start_utc = _utc_datetime(start)
    end_utc = _utc_datetime(end)
    if start_utc >= end_utc:
        raise ValueError("profile/session start must be before its end")
    return start_utc, end_utc


def _require_columns(frame: pl.DataFrame, required: set[str]) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")


def _validate_fraction(value_area_fraction: float) -> None:
    if not 0.0 < value_area_fraction <= 1.0:
        raise ValueError("value_area_fraction must be in (0, 1]")


def _empty_histogram() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "symbol": pl.String,
            "profile_id": pl.String,
            "profile_start": pl.Datetime("us", "UTC"),
            "profile_end": pl.Datetime("us", "UTC"),
            "price": pl.Float64,
            "volume": pl.Float64,
        }
    )


def _profile_histogram(
    frame: pl.DataFrame,
    *,
    timestamp_column: str,
    volume_column: str,
    symbol: str,
    profile_id: str,
    profile_start: datetime | str,
    profile_end: datetime | str,
) -> pl.DataFrame:
    start, end = _validate_window(profile_start, profile_end)
    selected = (
        frame.filter(
            (pl.col("symbol") == symbol)
            & (pl.col(timestamp_column) >= pl.lit(start))
            & (pl.col(timestamp_column) < pl.lit(end))
        )
        .select(
            pl.col("price").cast(pl.Float64),
            pl.col(volume_column).cast(pl.Float64).alias("volume"),
        )
        .drop_nulls(["price", "volume"])
    )
    if selected.filter(pl.col("volume") < 0).height:
        raise ValueError("volume cannot be negative")

    grouped = selected.group_by("price").agg(pl.col("volume").sum()).sort("price")
    if grouped.is_empty():
        return _empty_histogram()

    return (
        grouped.with_columns(
            pl.lit(symbol).cast(pl.String).alias("symbol"),
            pl.lit(profile_id).cast(pl.String).alias("profile_id"),
            pl.lit(start).alias("profile_start"),
            pl.lit(end).alias("profile_end"),
        )
        .select(_PROFILE_COLUMNS)
        .with_columns(pl.col("volume").cast(pl.Float64))
    )


def profile_histogram_from_trades(
    trades: pl.DataFrame,
    *,
    symbol: str,
    profile_id: str,
    profile_start: datetime | str,
    profile_end: datetime | str,
) -> pl.DataFrame:
    """Aggregate classified trades into a price-volume profile over ``[start, end)``."""
    _require_columns(trades, {"symbol", "ts", "price", "quantity"})
    return _profile_histogram(
        trades,
        timestamp_column="ts",
        volume_column="quantity",
        symbol=symbol,
        profile_id=profile_id,
        profile_start=profile_start,
        profile_end=profile_end,
    )


def profile_histogram_from_footprint(
    footprint_levels: pl.DataFrame,
    *,
    symbol: str,
    profile_id: str,
    profile_start: datetime | str,
    profile_end: datetime | str,
) -> pl.DataFrame:
    """Aggregate complete footprint bars contained in ``[start, end)`` by price."""
    _require_columns(footprint_levels, {"symbol", "bar_start", "bar_end", "price", "total_volume"})
    start, end = _validate_window(profile_start, profile_end)
    contained = footprint_levels.filter(
        (pl.col("bar_start") >= pl.lit(start)) & (pl.col("bar_end") <= pl.lit(end))
    )
    return _profile_histogram(
        contained,
        timestamp_column="bar_start",
        volume_column="total_volume",
        symbol=symbol,
        profile_id=profile_id,
        profile_start=start,
        profile_end=end,
    )


def _value_area(
    histogram: pl.DataFrame, value_area_fraction: float
) -> tuple[float | None, float | None, float | None, float]:
    """Calculate POC and contiguous, POC-anchored value-area bounds."""
    _validate_fraction(value_area_fraction)
    if histogram.is_empty():
        return None, None, None, 0.0

    levels = histogram.select("price", "volume").sort("price").to_dicts()
    total_volume = sum(float(level["volume"]) for level in levels)
    if total_volume < 0:
        raise ValueError("volume cannot be negative")

    # Sorting by price makes the first maximum the deterministic lowest-price POC.
    poc_index = max(range(len(levels)), key=lambda index: float(levels[index]["volume"]))
    left = right = poc_index
    included_volume = float(levels[poc_index]["volume"])
    target_volume = total_volume * value_area_fraction

    while included_volume < target_volume and (left > 0 or right < len(levels) - 1):
        left_index = left - 1 if left > 0 else None
        right_index = right + 1 if right < len(levels) - 1 else None
        if right_index is None or (
            left_index is not None
            and float(levels[left_index]["volume"]) >= float(levels[right_index]["volume"])
        ):
            left = left_index  # equal adjacent volume picks the lower-price level
            included_volume += float(levels[left]["volume"])
        else:
            right = right_index
            included_volume += float(levels[right]["volume"])

    return (
        float(levels[poc_index]["price"]),
        float(levels[right]["price"]),
        float(levels[left]["price"]),
        total_volume,
    )


def _session_metrics(
    frame: pl.DataFrame,
    *,
    source: Literal["trades", "footprint"],
    symbol: str,
    session_id: str,
    session_name: str,
    session_start: datetime | str,
    session_end: datetime | str,
    value_area_fraction: float,
) -> pl.DataFrame:
    _validate_fraction(value_area_fraction)
    start, end = _validate_window(session_start, session_end)
    if source == "trades":
        volume_column = "quantity"
        selected = frame.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("ts") >= pl.lit(start))
            & (pl.col("ts") < pl.lit(end))
        )
        delta = selected.select(
            pl.when(pl.col("aggressor_side") == "buy")
            .then(pl.col("quantity").cast(pl.Float64))
            .otherwise(-pl.col("quantity").cast(pl.Float64))
            .sum()
            .alias("session_delta")
        ).item()
    else:
        volume_column = "total_volume"
        selected = frame.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("bar_start") >= pl.lit(start))
            & (pl.col("bar_end") <= pl.lit(end))
        )
        delta = selected.select(pl.col("delta").cast(pl.Float64).sum().alias("session_delta")).item()

    selected = selected.select(
        pl.col("price").cast(pl.Float64), pl.col(volume_column).cast(pl.Float64).alias("volume")
    ).drop_nulls(["price", "volume"])
    if selected.filter(pl.col("volume") < 0).height:
        raise ValueError("volume cannot be negative")

    histogram = selected.group_by("price").agg(pl.col("volume").sum()).sort("price")
    poc, vah, val, total_volume = _value_area(histogram, value_area_fraction)
    if total_volume == 0.0:
        vwap = vwap_std = vwap_upper_1 = vwap_lower_1 = None
    else:
        vwap = selected.select((pl.col("price") * pl.col("volume")).sum() / pl.col("volume").sum()).item()
        vwap_std = selected.select(
            (((pl.col("price") - vwap).pow(2) * pl.col("volume")).sum() / pl.col("volume").sum()).sqrt()
        ).item()
        vwap_upper_1 = vwap + vwap_std
        vwap_lower_1 = vwap - vwap_std

    return pl.DataFrame(
        {
            "symbol": [symbol],
            "session_id": [session_id],
            "session_name": [session_name],
            "session_start": [start],
            "session_end": [end],
            "poc": [poc],
            "vah": [vah],
            "val": [val],
            "total_volume": [total_volume],
            "session_delta": [float(delta) if delta is not None else 0.0],
            "vwap": [vwap],
            "vwap_std": [vwap_std],
            "vwap_upper_1": [vwap_upper_1],
            "vwap_lower_1": [vwap_lower_1],
        },
        schema={
            "symbol": pl.String,
            "session_id": pl.String,
            "session_name": pl.String,
            "session_start": pl.Datetime("us", "UTC"),
            "session_end": pl.Datetime("us", "UTC"),
            "poc": pl.Float64,
            "vah": pl.Float64,
            "val": pl.Float64,
            "total_volume": pl.Float64,
            "session_delta": pl.Float64,
            "vwap": pl.Float64,
            "vwap_std": pl.Float64,
            "vwap_upper_1": pl.Float64,
            "vwap_lower_1": pl.Float64,
        },
    ).select(_SESSION_COLUMNS)


def session_metrics_from_trades(
    classified_trades: pl.DataFrame,
    *,
    symbol: str,
    session_id: str,
    session_name: str,
    session_start: datetime | str,
    session_end: datetime | str,
    value_area_fraction: float = 0.70,
) -> pl.DataFrame:
    """Calculate a session profile, delta, and volume-weighted VWAP statistics."""
    _require_columns(classified_trades, {"symbol", "ts", "price", "quantity", "aggressor_side"})
    return _session_metrics(
        classified_trades,
        source="trades",
        symbol=symbol,
        session_id=session_id,
        session_name=session_name,
        session_start=session_start,
        session_end=session_end,
        value_area_fraction=value_area_fraction,
    )


def session_metrics_from_footprint(
    footprint_levels: pl.DataFrame,
    *,
    symbol: str,
    session_id: str,
    session_name: str,
    session_start: datetime | str,
    session_end: datetime | str,
    value_area_fraction: float = 0.70,
) -> pl.DataFrame:
    """Calculate session profile and VWAP statistics from complete footprint bars."""
    _require_columns(
        footprint_levels,
        {"symbol", "bar_start", "bar_end", "price", "total_volume", "delta"},
    )
    return _session_metrics(
        footprint_levels,
        source="footprint",
        symbol=symbol,
        session_id=session_id,
        session_name=session_name,
        session_start=session_start,
        session_end=session_end,
        value_area_fraction=value_area_fraction,
    )
