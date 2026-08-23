"""Point-in-time materialization of Phase 0 profile tables.

The materializer deliberately receives a concrete UTC session calendar rather
than deriving a calendar from observed trades.  This preserves empty scheduled
sessions and makes every aggregate's window explicit and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from .flow import aggregate_footprint_levels, classify_trades
from .profile import profile_histogram_from_trades, session_metrics_from_trades
from .storage import RAW_TRADE_SCHEMA, read_raw_trades

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")

_CLASSIFIED_TRADE_SCHEMA: dict[str, pl.DataType] = {
    **RAW_TRADE_SCHEMA,
    "aggressor_side": pl.String,
    "classification_source": pl.String,
}
_FOOTPRINT_LEVEL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "bar_start": UTC_DATETIME,
    "bar_end": UTC_DATETIME,
    "price": pl.Float64,
    "buy_volume": pl.Float64,
    "sell_volume": pl.Float64,
    "total_volume": pl.Float64,
    "delta": pl.Float64,
}
_SESSION_METRICS_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "session_id": pl.String,
    "session_name": pl.String,
    "session_start": UTC_DATETIME,
    "session_end": UTC_DATETIME,
    "poc": pl.Float64,
    "vah": pl.Float64,
    "val": pl.Float64,
    "total_volume": pl.Float64,
    "session_delta": pl.Float64,
    "vwap": pl.Float64,
    "vwap_std": pl.Float64,
    "vwap_upper_1": pl.Float64,
    "vwap_lower_1": pl.Float64,
}
_PROFILE_HISTOGRAM_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "profile_id": pl.String,
    "profile_start": UTC_DATETIME,
    "profile_end": UTC_DATETIME,
    "price": pl.Float64,
    "volume": pl.Float64,
}
_CALENDAR_REQUIRED_COLUMNS = ("session_name", "session_start", "session_end")


@dataclass(frozen=True, slots=True)
class MaterializedProfiles:
    """The four frozen-spec Phase 0 tables produced for one input cut."""

    classified_trades: pl.DataFrame
    footprint_levels: pl.DataFrame
    session_metrics: pl.DataFrame
    profile_histogram: pl.DataFrame


def _utc_bound(value: datetime | str, name: str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware UTC timestamp")
    return value.astimezone(UTC)


def _validate_window(start: datetime | str, end: datetime | str) -> tuple[datetime, datetime]:
    start_utc = _utc_bound(start, "start")
    end_utc = _utc_bound(end, "end")
    if start_utc >= end_utc:
        raise ValueError("start must be before end")
    return start_utc, end_utc


def _empty(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _session_id(name: str, start: datetime) -> str:
    return f"{name}:{start.isoformat()}"


def _validate_calendar(session_calendar: pl.DataFrame) -> pl.DataFrame:
    if not isinstance(session_calendar, pl.DataFrame):
        raise TypeError("session_calendar must be a polars.DataFrame")
    missing = [name for name in _CALENDAR_REQUIRED_COLUMNS if name not in session_calendar.columns]
    if missing:
        raise ValueError(f"session_calendar missing required columns: {', '.join(missing)}")

    calendar = session_calendar.select(
        *[pl.col(name) for name in _CALENDAR_REQUIRED_COLUMNS],
        *([pl.col("session_id")] if "session_id" in session_calendar.columns else []),
    )
    expected_timestamp = UTC_DATETIME
    for name in ("session_start", "session_end"):
        if calendar.schema[name] != expected_timestamp:
            raise ValueError(
                f"session_calendar['{name}'] must have dtype datetime64[us, UTC]; "
                f"received {calendar.schema[name]}"
            )
    if calendar.select(
        pl.col("session_name").is_null().any()
        | (pl.col("session_name").cast(pl.String).str.len_chars() == 0).any()
        | pl.col("session_start").is_null().any()
        | pl.col("session_end").is_null().any()
        | (pl.col("session_start") >= pl.col("session_end")).any()
    ).item():
        raise ValueError("session_calendar contains an invalid session interval")

    if "session_id" not in calendar.columns:
        calendar = calendar.with_columns(
            pl.struct("session_name", "session_start").map_elements(
                lambda row: _session_id(row["session_name"], row["session_start"]),
                return_dtype=pl.String,
            ).alias("session_id")
        )
    elif calendar.schema["session_id"] != pl.String or calendar["session_id"].null_count():
        raise ValueError("session_calendar['session_id'] must be non-null strings")

    if calendar["session_id"].n_unique() != calendar.height:
        raise ValueError("session_calendar session_id values must be unique")
    return calendar.select("session_name", "session_start", "session_end", "session_id").sort(
        ["session_start", "session_end", "session_name", "session_id"]
    )


def _validate_trades(trades: pl.DataFrame) -> None:
    if not isinstance(trades, pl.DataFrame):
        raise TypeError("trades must be a polars.DataFrame")
    missing = [name for name in RAW_TRADE_SCHEMA if name not in trades.columns]
    if missing:
        raise ValueError(f"trades missing required columns: {', '.join(missing)}")
    for name, dtype in RAW_TRADE_SCHEMA.items():
        if trades.schema[name] != dtype:
            raise ValueError(f"trades['{name}'] must have dtype {dtype}; received {trades.schema[name]}")


def materialize_profiles(
    trades: pl.DataFrame,
    *,
    symbol: str,
    start: datetime | str,
    end: datetime | str,
    session_calendar: pl.DataFrame,
    value_area_fraction: float = 0.70,
) -> MaterializedProfiles:
    """Derive all Phase 0 profile tables from one immutable raw-trade cut.

    Only ``symbol`` trades in ``[start, end)`` are eligible.  A calendar
    session is materialized only when its whole half-open interval is contained
    in that cut; this prevents partial-session values from appearing as
    completed profile evidence.  Calendar intervals may overlap, and each is
    independently aggregated without borrowing trades from another interval.
    """
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("symbol must be a non-empty string")
    start_utc, end_utc = _validate_window(start, end)
    _validate_trades(trades)
    calendar = _validate_calendar(session_calendar).filter(
        (pl.col("session_start") >= pl.lit(start_utc))
        & (pl.col("session_end") <= pl.lit(end_utc))
    )

    input_cut = trades.filter(
        (pl.col("symbol") == symbol)
        & (pl.col("ts") >= pl.lit(start_utc))
        & (pl.col("ts") < pl.lit(end_utc))
    ).select(list(RAW_TRADE_SCHEMA))
    classified_trades = classify_trades(input_cut).select(list(_CLASSIFIED_TRADE_SCHEMA))
    footprint_levels = aggregate_footprint_levels(
        classified_trades, timedelta(minutes=1)
    ).select(list(_FOOTPRINT_LEVEL_SCHEMA))

    metric_frames: list[pl.DataFrame] = []
    histogram_frames: list[pl.DataFrame] = []
    for session in calendar.iter_rows(named=True):
        metrics = session_metrics_from_trades(
            classified_trades,
            symbol=symbol,
            session_id=session["session_id"],
            session_name=session["session_name"],
            session_start=session["session_start"],
            session_end=session["session_end"],
            value_area_fraction=value_area_fraction,
        )
        metric_frames.append(metrics)
        histogram = profile_histogram_from_trades(
            classified_trades,
            symbol=symbol,
            profile_id=session["session_id"],
            profile_start=session["session_start"],
            profile_end=session["session_end"],
        )
        if not histogram.is_empty():
            histogram_frames.append(histogram)

    session_metrics = (
        pl.concat(metric_frames, how="vertical")
        if metric_frames
        else _empty(_SESSION_METRICS_SCHEMA)
    ).sort(["symbol", "session_start", "session_name", "session_id"])
    profile_histogram = (
        pl.concat(histogram_frames, how="vertical")
        if histogram_frames
        else _empty(_PROFILE_HISTOGRAM_SCHEMA)
    ).sort(["symbol", "profile_start", "profile_id", "price"])

    return MaterializedProfiles(
        classified_trades=classified_trades,
        footprint_levels=footprint_levels,
        session_metrics=session_metrics.select(list(_SESSION_METRICS_SCHEMA)),
        profile_histogram=profile_histogram.select(list(_PROFILE_HISTOGRAM_SCHEMA)),
    )


def materialize_profiles_from_storage(
    input_root: str | Path,
    *,
    symbol: str,
    start: datetime | str,
    end: datetime | str,
    session_calendar: pl.DataFrame,
    value_area_fraction: float = 0.70,
) -> MaterializedProfiles:
    """Read one normalized local raw-trade cut and materialize its Phase 0 tables."""
    start_utc, end_utc = _validate_window(start, end)
    trades = read_raw_trades(input_root, symbol, start_utc, end_utc)
    return materialize_profiles(
        trades,
        symbol=symbol,
        start=start_utc,
        end=end_utc,
        session_calendar=session_calendar,
        value_area_fraction=value_area_fraction,
    )


__all__ = [
    "MaterializedProfiles",
    "materialize_profiles",
    "materialize_profiles_from_storage",
]
