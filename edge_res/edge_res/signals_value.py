"""Point-in-time Polars builders for the frozen value-profile hypotheses.

The builders deliberately accept decision timestamps.  Supplying them makes the
point-in-time boundary explicit; omitting them uses the end of each UTC minute
that contains a trade.  Session membership is always derived with the
predeclared calendar in :mod:`edge_res.sessions`, never read from a final
session aggregate.
"""

from __future__ import annotations

import polars as pl

from .sessions import assign_sessions

_UTC_DATETIME = pl.Datetime("us", time_zone="UTC")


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


def _require_metrics(metrics: pl.DataFrame) -> None:
    required = {"symbol", "session_name", "session_end", "val", "vah", "poc", "total_volume"}
    if not isinstance(metrics, pl.DataFrame):
        raise TypeError("session_metrics must be a polars.DataFrame")
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(
            "session_metrics is missing required columns: "
            f"{', '.join(sorted(missing))}"
        )
    if metrics.schema["session_end"] != _UTC_DATETIME:
        raise ValueError("session_metrics['session_end'] must have dtype datetime64[us, UTC]")
    if metrics["session_end"].null_count() or metrics["symbol"].null_count() or metrics["session_name"].null_count():
        raise ValueError("session_metrics identity columns must not contain null values")
    _require_numeric(metrics, {"val", "vah", "poc", "total_volume"}, "session_metrics")
    if metrics.select(pl.struct("symbol", "session_name", "session_end").is_duplicated().any()).item():
        raise ValueError("session_metrics must have unique symbol/session_name/session_end rows")


def _decision_frame(trades: pl.DataFrame, decision_times: pl.DataFrame | None) -> pl.DataFrame:
    if decision_times is None:
        decisions = trades.select(
            "symbol", (pl.col("ts").dt.truncate("1m") + pl.duration(minutes=1)).alias("ts")
        ).unique()
    else:
        _require_frame(decision_times, "decision_times", {"symbol", "ts"})
        decisions = decision_times.select("symbol", "ts")
    return decisions.with_row_index("__observation")


def _session_decisions(trades: pl.DataFrame, decision_times: pl.DataFrame | None) -> pl.DataFrame:
    return assign_sessions(_decision_frame(trades, decision_times))


def _valid_quotes(trades: pl.DataFrame) -> pl.DataFrame:
    """Return only uniquely timestamped, usable quote-bearing trade rows."""
    candidates = (
        trades.select("symbol", pl.col("ts").alias("quote_ts"), "best_bid", "best_ask")
        .filter(
            pl.col("best_bid").is_not_null()
            & pl.col("best_ask").is_not_null()
            & pl.col("best_bid").is_finite()
            & pl.col("best_ask").is_finite()
            & (pl.col("best_bid") < pl.col("best_ask"))
        )
    )
    return (
        candidates.with_columns(pl.len().over("symbol", "quote_ts").alias("__quote_count"))
        .filter(pl.col("__quote_count") == 1)
        .drop("__quote_count")
        .sort(["symbol", "quote_ts"])
    )


def _with_midpoint(observations: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Attach the unique valid quote strictly before each decision time."""
    quotes = _valid_quotes(trades)
    if not quotes.height or not observations.height:
        return observations.head(0).with_columns(
            pl.lit(None, dtype=pl.Float64).alias("midpoint")
        )
    return (
        observations.sort(["symbol", "ts"])
        .join_asof(
            quotes,
            left_on="ts",
            right_on="quote_ts",
            by="symbol",
            strategy="backward",
            allow_exact_matches=False,
        )
        .with_columns(((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("midpoint"))
        .filter(
            pl.col("quote_ts").is_not_null()
            & (pl.col("quote_ts") >= pl.col("ts") - pl.duration(seconds=2))
            & pl.col("midpoint").is_finite()
            & (pl.col("midpoint") > 0)
        )
        .drop("quote_ts", "best_bid", "best_ask")
    )


def _sorted_output(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    return frame.select(columns).sort(["symbol", "ts"])


def build_composite_value_area_location(
    trades: pl.DataFrame,
    session_metrics: pl.DataFrame,
    decision_times: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build candidate 1 from up to five completed same-name sessions.

    A completed session participates only where ``session_end < ts``.  The
    current session assignment is generated from the fixed UTC calendar.
    """
    _require_frame(trades, "trades", {"symbol", "ts", "best_bid", "best_ask"})
    _require_numeric(trades, {"best_bid", "best_ask"}, "trades")
    _require_metrics(session_metrics)

    observations = _with_midpoint(_session_decisions(trades, decision_times), trades)
    metrics = (
        session_metrics.filter(
            pl.col("total_volume").is_finite()
            & (pl.col("total_volume") > 0)
            & pl.col("val").is_finite()
            & (pl.col("val") > 0)
            & pl.col("vah").is_finite()
            & (pl.col("vah") > 0)
            & pl.col("poc").is_finite()
            & (pl.col("poc") > 0)
        )
        .rename({"session_end": "__completed_session_end"})
    )
    weighted = (
        observations.join(metrics, on=["symbol", "session_name"], how="inner")
        .filter(pl.col("__completed_session_end") < pl.col("ts"))
        .group_by("__observation")
        .agg(
            pl.first("symbol").alias("symbol"),
            pl.first("ts").alias("ts"),
            pl.first("session_name").alias("session_name"),
            pl.first("session_start").alias("session_start"),
            pl.first("midpoint").alias("midpoint"),
            pl.col("total_volume").sort_by("__completed_session_end", descending=True).head(5).sum().alias("__volume"),
            (pl.col("total_volume") * pl.col("val")).sort_by("__completed_session_end", descending=True).head(5).sum().alias("__val_weight"),
            (pl.col("total_volume") * pl.col("vah")).sort_by("__completed_session_end", descending=True).head(5).sum().alias("__vah_weight"),
            (pl.col("total_volume") * pl.col("poc")).sort_by("__completed_session_end", descending=True).head(5).sum().alias("__poc_weight"),
        )
        .filter(pl.col("__volume").is_finite() & (pl.col("__volume") > 0))
        .with_columns(
            (pl.col("__val_weight") / pl.col("__volume")).alias("valc"),
            (pl.col("__vah_weight") / pl.col("__volume")).alias("vahc"),
            (pl.col("__poc_weight") / pl.col("__volume")).alias("pocc"),
        )
        .with_columns((pl.col("vahc") - pl.col("valc")).alias("value_area_width"))
        .filter(
            pl.col("valc").is_finite()
            & pl.col("vahc").is_finite()
            & pl.col("pocc").is_finite()
            & (pl.col("value_area_width") > 0)
        )
        .with_columns(
            ((pl.col("midpoint") - (pl.col("valc") + pl.col("vahc")) / 2) / (pl.col("value_area_width") / 2)).alias("location")
        )
        .filter(pl.col("location").is_finite() & (pl.col("location") != 0))
        .with_columns(
            pl.col("location").abs().alias("signal"),
            (-pl.col("location").sign()).cast(pl.Int8).alias("direction"),
        )
    )
    return _sorted_output(
        weighted,
        ["symbol", "ts", "signal", "direction", "session_name", "session_start", "midpoint", "valc", "vahc", "pocc", "value_area_width", "location"],
    )


def _rolling_q60(observations: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Calculate current and preceding 20 exact 60-second trade-volume bars."""
    lags = pl.DataFrame({"__lag": list(range(21))}, schema={"__lag": pl.Int16})
    quantities = trades.select("symbol", "ts", "quantity").filter(
        pl.col("quantity").is_not_null() & pl.col("quantity").is_finite()
    )
    bars = (
        observations.select("__observation", "symbol", "ts")
        .join(lags, how="cross")
        .with_columns(
            (pl.col("ts") - pl.duration(seconds=60) * (pl.col("__lag") + 1)).alias("__start"),
            (pl.col("ts") - pl.duration(seconds=60) * pl.col("__lag")).alias("__end"),
        )
        .join(quantities, on="symbol", how="left", suffix="__trade")
        .filter(
            pl.col("ts__trade").is_null()
            | ((pl.col("ts__trade") >= pl.col("__start")) & (pl.col("ts__trade") < pl.col("__end")))
        )
        .group_by("__observation", "__lag")
        .agg(pl.col("quantity").fill_null(0.0).sum().alias("q60"))
    )
    return (
        bars.group_by("__observation")
        .agg(
            pl.col("q60").filter(pl.col("__lag") == 0).first().alias("q60"),
            pl.col("q60").filter(pl.col("__lag") > 0).median().alias("q60_median"),
            pl.col("q60").filter(pl.col("__lag") > 0).len().alias("__previous_bar_count"),
        )
    )


def build_poc_participation_score(
    trades: pl.DataFrame,
    session_metrics: pl.DataFrame,
    decision_times: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build candidate 2 using the immediately prior completed same-name POC."""
    _require_frame(trades, "trades", {"symbol", "ts", "quantity", "best_bid", "best_ask"})
    _require_numeric(trades, {"quantity", "best_bid", "best_ask"}, "trades")
    _require_metrics(session_metrics)

    observations = _with_midpoint(_session_decisions(trades, decision_times), trades)
    prior = (
        observations.join(
            session_metrics.select(
                "symbol",
                "session_name",
                pl.col("session_end").alias("__completed_session_end"),
                "poc",
            ),
            on=["symbol", "session_name"],
            how="inner",
        )
        .filter(
            (pl.col("__completed_session_end") < pl.col("ts"))
            & pl.col("poc").is_finite()
            & (pl.col("poc") > 0)
        )
        .sort(["__observation", "__completed_session_end"], descending=[False, True])
        .group_by("__observation", maintain_order=True)
        .first()
    )
    scored = (
        prior.join(_rolling_q60(prior, trades), on="__observation", how="inner")
        .filter((pl.col("__previous_bar_count") == 20) & (pl.col("q60_median") > 0))
        .with_columns(
            ((pl.col("midpoint") - pl.col("poc")).abs() / pl.col("midpoint")).alias("poc_distance"),
            (pl.col("q60") / pl.col("q60_median")).alias("participation_ratio"),
        )
        .filter(pl.col("poc_distance").is_finite() & pl.col("participation_ratio").is_finite())
        .with_columns(
            pl.when(pl.col("poc_distance") <= 0.0025)
            .then(pl.col("participation_ratio").clip(upper_bound=2.0) * (1.0 - pl.col("poc_distance") / 0.0025))
            .otherwise(0.0)
            .alias("signal"),
            (pl.col("poc") - pl.col("midpoint")).sign().cast(pl.Int8).alias("direction"),
        )
        .filter(pl.col("direction") != 0)
    )
    return _sorted_output(
        scored,
        ["symbol", "ts", "signal", "direction", "session_name", "session_start", "midpoint", "poc", "q60", "q60_median", "participation_ratio", "poc_distance"],
    )


def build_session_vwap_deviation(
    trades: pl.DataFrame,
    decision_times: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build candidate 4 from strictly pre-decision trades in the current session.

    The weighted variance is calculated for every decision timestamp, so no
    final-session metric can enter an observation.
    """
    _require_frame(trades, "trades", {"symbol", "ts", "price", "quantity", "best_bid", "best_ask"})
    _require_numeric(trades, {"price", "quantity", "best_bid", "best_ask"}, "trades")

    observations = _with_midpoint(_session_decisions(trades, decision_times), trades)
    usable_trades = trades.select("symbol", "ts", "price", "quantity").filter(
        pl.col("price").is_not_null()
        & pl.col("quantity").is_not_null()
        & pl.col("price").is_finite()
        & pl.col("quantity").is_finite()
    )
    state = (
        observations.join(usable_trades, on="symbol", how="left", suffix="__trade")
        .filter(
            pl.col("ts__trade").is_not_null()
            & (pl.col("ts__trade") >= pl.col("session_start"))
            & (pl.col("ts__trade") < pl.col("ts"))
        )
        .group_by("__observation")
        .agg(
            pl.first("symbol").alias("symbol"),
            pl.first("ts").alias("ts"),
            pl.first("session_name").alias("session_name"),
            pl.first("session_start").alias("session_start"),
            pl.first("midpoint").alias("midpoint"),
            pl.col("quantity").sum().alias("session_volume"),
            (pl.col("quantity") * pl.col("price")).sum().alias("__notional"),
        )
        .filter(pl.col("session_volume").is_finite() & (pl.col("session_volume") > 0))
        .with_columns((pl.col("__notional") / pl.col("session_volume")).alias("vwap"))
    )
    # Joining again only after the as-of VWAP prevents a final-session aggregate
    # from being reused as a shortcut for its historical value.
    scored = (
        state.join(
            observations.select("__observation", "symbol", "ts", "session_start").join(
                usable_trades, on="symbol", how="left", suffix="__trade"
            ).filter(
                pl.col("ts__trade").is_not_null()
                & (pl.col("ts__trade") >= pl.col("session_start"))
                & (pl.col("ts__trade") < pl.col("ts"))
            ).join(state.select("__observation", "vwap"), on="__observation", how="inner")
            .with_columns((pl.col("quantity") * (pl.col("price") - pl.col("vwap")) ** 2).alias("__variance_term"))
            .group_by("__observation")
            .agg(pl.col("__variance_term").sum().alias("__variance_numerator")),
            on="__observation",
            how="inner",
        )
        .with_columns((pl.col("__variance_numerator") / pl.col("session_volume")).sqrt().alias("vwap_std"))
        .filter(pl.col("vwap_std").is_finite() & (pl.col("vwap_std") > 0))
        .with_columns(((pl.col("midpoint") - pl.col("vwap")) / pl.col("vwap_std")).alias("vwap_deviation"))
        .filter(pl.col("vwap_deviation").is_finite() & (pl.col("vwap_deviation") != 0))
        .with_columns(
            pl.col("vwap_deviation").abs().alias("signal"),
            (-pl.col("vwap_deviation").sign()).cast(pl.Int8).alias("direction"),
        )
    )
    return _sorted_output(
        scored,
        ["symbol", "ts", "signal", "direction", "session_name", "session_start", "midpoint", "session_volume", "vwap", "vwap_std", "vwap_deviation"],
    )
