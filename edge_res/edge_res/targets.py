"""Leakage-safe target builders for the registered research hypotheses."""

from __future__ import annotations

import polars as pl

_UTC_DATETIME = pl.Datetime("us", time_zone="UTC")
_TARGET_SCHEMA = {"symbol": pl.String, "ts": _UTC_DATETIME, "target": pl.Float64}


def _require_frame(frame: pl.DataFrame, name: str, required: set[str]) -> None:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")
    if frame.schema["ts"] != _UTC_DATETIME:
        raise ValueError(f"{name}['ts'] must have dtype datetime64[us, UTC]")
    if frame["ts"].null_count():
        raise ValueError(f"{name}['ts'] must not contain null values")
    if frame["symbol"].null_count():
        raise ValueError(f"{name}['symbol'] must not contain null values")


def _require_numeric(frame: pl.DataFrame, names: set[str], name: str) -> None:
    for column in names:
        dtype = frame.schema[column]
        if not dtype.is_numeric() or dtype == pl.Boolean:
            raise TypeError(f"{name}['{column}'] must have a numeric dtype")


def _decision_frame(trades: pl.DataFrame, decision_times: pl.DataFrame | None) -> pl.DataFrame:
    if decision_times is None:
        decisions = trades.select(
            "symbol", (pl.col("ts").dt.truncate("1m") + pl.duration(minutes=1)).alias("ts")
        )
    else:
        _require_frame(decision_times, "decision_times", {"symbol", "ts"})
        decisions = decision_times.select("symbol", "ts")
    return decisions.unique().with_row_index("__observation")


def _quote_instants(trades: pl.DataFrame) -> pl.DataFrame:
    """Collapse valid quotes by timestamp while retaining ambiguity information."""
    valid = trades.select("symbol", pl.col("ts").alias("quote_ts"), "best_bid", "best_ask").filter(
        pl.col("best_bid").is_not_null()
        & pl.col("best_ask").is_not_null()
        & pl.col("best_bid").is_finite()
        & pl.col("best_ask").is_finite()
        & (pl.col("best_bid") > 0)
        & (pl.col("best_bid") < pl.col("best_ask"))
    )
    return valid.group_by("symbol", "quote_ts").agg(
        pl.len().alias("quote_count"),
        pl.first("best_bid").alias("best_bid"),
        pl.first("best_ask").alias("best_ask"),
    )


def _empty_target() -> pl.DataFrame:
    return pl.DataFrame(schema=_TARGET_SCHEMA)


def build_forward_midpoint_log_return(
    trades: pl.DataFrame,
    decision_times: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build the registered 60-second forward midpoint log-return target.

    A midpoint is taken from the unique latest valid quote *strictly before* each
    decision boundary and again strictly before its 60-second forward boundary.
    Each quote must be at most two seconds old.  Ambiguous latest quote timestamps,
    missing quotes, and stale quotes exclude the observation rather than being
    filled or interpolated.
    """
    _require_frame(trades, "trades", {"symbol", "ts", "best_bid", "best_ask"})
    _require_numeric(trades, {"best_bid", "best_ask"}, "trades")
    decisions = _decision_frame(trades, decision_times)
    if decisions.is_empty():
        return _empty_target()

    quote_instants = _quote_instants(trades)
    if quote_instants.is_empty():
        return _empty_target()

    decision_quotes = quote_instants.rename(
        {
            "quote_ts": "__decision_quote_ts",
            "quote_count": "__decision_quote_count",
            "best_bid": "__decision_bid",
            "best_ask": "__decision_ask",
        }
    ).sort(["symbol", "__decision_quote_ts"])
    forward_quotes = quote_instants.rename(
        {
            "quote_ts": "__forward_quote_ts",
            "quote_count": "__forward_quote_count",
            "best_bid": "__forward_bid",
            "best_ask": "__forward_ask",
        }
    ).sort(["symbol", "__forward_quote_ts"])

    observations = (
        decisions.sort(["symbol", "ts"])
        .join_asof(
            decision_quotes,
            left_on="ts",
            right_on="__decision_quote_ts",
            by="symbol",
            strategy="backward",
            allow_exact_matches=False,
        )
        .with_columns(
            (pl.col("ts") + pl.duration(seconds=60)).alias("__forward_ts"),
            ((pl.col("__decision_bid") + pl.col("__decision_ask")) / 2).alias("__decision_midpoint"),
        )
        .join_asof(
            forward_quotes,
            left_on="__forward_ts",
            right_on="__forward_quote_ts",
            by="symbol",
            strategy="backward",
            allow_exact_matches=False,
        )
        .with_columns(
            ((pl.col("__forward_bid") + pl.col("__forward_ask")) / 2).alias("__forward_midpoint")
        )
        .filter(
            (pl.col("__decision_quote_count") == 1)
            & (pl.col("__forward_quote_count") == 1)
            & (pl.col("__decision_quote_ts") >= pl.col("ts") - pl.duration(seconds=2))
            & (pl.col("__forward_quote_ts") >= pl.col("__forward_ts") - pl.duration(seconds=2))
            & pl.col("__decision_midpoint").is_finite()
            & pl.col("__forward_midpoint").is_finite()
            & (pl.col("__decision_midpoint") > 0)
            & (pl.col("__forward_midpoint") > 0)
        )
        .with_columns(
            (pl.col("__forward_midpoint") / pl.col("__decision_midpoint")).log().cast(pl.Float64).alias("target")
        )
        .filter(pl.col("target").is_finite())
    )
    return observations.select("symbol", "ts", "target").sort(["symbol", "ts"])
