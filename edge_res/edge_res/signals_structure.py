"""Leakage-safe Polars feature builders for structural profile hypotheses.

Each builder returns only observations whose inputs were available before its
observation timestamp.  Session context is supplied by the caller rather than
inferred from a completed metric for the active session.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

_UTC = pl.Datetime("us", time_zone="UTC")


def _require_columns(frame: pl.DataFrame, required: set[str], name: str) -> None:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {', '.join(sorted(missing))}")


def _require_utc(frame: pl.DataFrame, column: str, name: str) -> None:
    if frame.schema[column] != _UTC:
        raise ValueError(f"{name}[{column!r}] must be datetime64[us, UTC]")


def _empty(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _minute_prices(trades: pl.DataFrame) -> pl.DataFrame:
    """Return unique-last, positive finite trade prices for completed UTC minutes."""
    # Keep the original trade timestamp separately: the decision timestamp is
    # the end of its containing half-open minute, not the trade time itself.
    prepared = (
        trades.filter(
            pl.col("ts").is_not_null()
            & pl.col("price").is_not_null()
            & pl.col("price").is_finite()
            & (pl.col("price") > 0)
        )
        .with_columns(
            (pl.col("ts").dt.truncate("1m") + pl.duration(minutes=1)).alias("__bar_end")
        )
    )
    latest = prepared.group_by("symbol", "__bar_end").agg(
        pl.col("ts").max().alias("__latest_ts")
    )
    return (
        prepared.join(latest, on=["symbol", "__bar_end"], how="inner")
        .filter(pl.col("ts") == pl.col("__latest_ts"))
        .with_columns(pl.len().over("symbol", "__bar_end").alias("__latest_count"))
        .filter(pl.col("__latest_count") == 1)
        .select("symbol", pl.col("__bar_end").alias("ts"), "price")
    )


def _session_rows(session_state: pl.DataFrame, *, require_ts: bool) -> pl.DataFrame:
    required = {"symbol", "session_name", "session_start"}
    if require_ts:
        required.add("ts")
    _require_columns(session_state, required, "session_state")
    _require_utc(session_state, "session_start", "session_state")
    if require_ts:
        _require_utc(session_state, "ts", "session_state")
    return session_state


def _prior_sessions(
    session_metrics: pl.DataFrame,
    sessions: pl.DataFrame,
    *,
    before: str,
    values: list[str],
) -> pl.DataFrame:
    """Attach the unique latest completed same-name metric before ``before``."""
    candidates = (
        sessions.with_row_index("__observation")
        .join(
            session_metrics.select("symbol", "session_name", "session_end", *values),
            on=["symbol", "session_name"],
            how="inner",
        )
        .filter(pl.col("session_end") < pl.col(before))
    )
    if candidates.is_empty():
        return candidates.head(0)
    latest = candidates.with_columns(pl.col("session_end").max().over("__observation").alias("__end"))
    latest = latest.filter(pl.col("session_end") == pl.col("__end"))
    return (
        latest.with_columns(pl.len().over("__observation").alias("__ties"))
        .filter(pl.col("__ties") == 1)
        .drop("__end", "__ties")
    )


def _midpoints_before(trades: pl.DataFrame, decisions: pl.DataFrame, decision_column: str) -> pl.DataFrame:
    """Attach fresh unique-last valid quotes strictly before each decision."""
    quotes = trades.filter(
        pl.col("ts").is_not_null()
        & pl.col("best_bid").is_not_null()
        & pl.col("best_ask").is_not_null()
        & pl.col("best_bid").is_finite()
        & pl.col("best_ask").is_finite()
        & (pl.col("best_bid") > 0)
        & (pl.col("best_ask") > pl.col("best_bid"))
    ).select("symbol", "ts", "best_bid", "best_ask")
    candidates = (
        decisions.select("__observation", "symbol", pl.col(decision_column).alias("__decision_ts"))
        .join(quotes, on="symbol", how="inner")
        .filter(pl.col("ts") < pl.col("__decision_ts"))
    )
    if candidates.is_empty():
        return candidates.head(0)
    latest = candidates.with_columns(pl.col("ts").max().over("__observation").alias("__quote_ts"))
    return (
        latest.filter(pl.col("ts") == pl.col("__quote_ts"))
        .with_columns(pl.len().over("__observation").alias("__quote_ties"))
        .filter(
            (pl.col("__quote_ties") == 1)
            & ((pl.col("__decision_ts") - pl.col("ts")) <= pl.duration(seconds=2))
        )
        .select(
            "__observation",
            ((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("__midpoint"),
        )
    )


def build_hvn_lvn_location(
    profile_histogram: pl.DataFrame, trades: pl.DataFrame
) -> pl.DataFrame:
    """Build candidate 3 from the last uniquely selected completed histogram."""
    _require_columns(
        profile_histogram,
        {"symbol", "profile_id", "profile_start", "profile_end", "price", "volume"},
        "profile_histogram",
    )
    _require_columns(trades, {"symbol", "ts", "price"}, "trades")
    _require_utc(profile_histogram, "profile_start", "profile_histogram")
    _require_utc(profile_histogram, "profile_end", "profile_histogram")
    _require_utc(trades, "ts", "trades")

    observations = _minute_prices(trades).with_row_index("__observation")
    profiles = profile_histogram.select(
        "symbol", "profile_id", "profile_start", "profile_end"
    ).unique()
    selected = (
        observations.join(profiles, on="symbol", how="inner")
        .filter(pl.col("profile_end") < pl.col("ts"))
    )
    if selected.is_empty():
        return _empty({"symbol": pl.String, "ts": _UTC, "signal": pl.Float64})
    selected = selected.with_columns(pl.col("profile_end").max().over("__observation").alias("__end"))
    selected = selected.filter(pl.col("profile_end") == pl.col("__end")).with_columns(
        pl.len().over("__observation").alias("__profile_ties")
    ).filter(pl.col("__profile_ties") == 1)
    if selected.is_empty():
        return _empty({"symbol": pl.String, "ts": _UTC, "signal": pl.Float64})

    positive = profile_histogram.filter(
        pl.col("volume").is_not_null()
        & pl.col("volume").is_finite()
        & (pl.col("volume") > 0)
        & pl.col("price").is_not_null()
        & pl.col("price").is_finite()
    )
    rows = selected.select(
        "__observation", "symbol", "ts", "price", "profile_id", "profile_start", "profile_end"
    ).join(
        positive,
        on=["symbol", "profile_id", "profile_start", "profile_end"],
        how="inner",
        suffix="_level",
    ).rename({"price": "__decision_price", "price_level": "price"})
    # The rank definition indexes the sorted values, preserving duplicate
    # volumes exactly as the frozen nearest-rank rule requires.
    thresholds = rows.group_by("__observation").agg(
        pl.col("volume").sort().get((pl.len() * 0.25).ceil().cast(pl.Int64) - 1).alias("__q25"),
        pl.col("volume").sort().get((pl.len() * 0.75).ceil().cast(pl.Int64) - 1).alias("__q75"),
        (pl.col("price").max() - pl.col("price").min()).alias("__range"),
    )
    levels = rows.join(thresholds, on="__observation", how="inner").with_columns(
        (pl.col("price") - pl.col("__decision_price")).abs().alias("__distance")
    )
    extrema = levels.group_by("__observation").agg(
        pl.col("price").filter(pl.col("volume") >= pl.col("__q75")).sort_by(
            [
                pl.col("__distance").filter(pl.col("volume") >= pl.col("__q75")),
                pl.col("price").filter(pl.col("volume") >= pl.col("__q75")),
            ]
        ).first().alias("__hvn"),
        pl.col("price").filter(pl.col("volume") <= pl.col("__q25")).sort_by(
            [
                pl.col("__distance").filter(pl.col("volume") <= pl.col("__q25")),
                pl.col("price").filter(pl.col("volume") <= pl.col("__q25")),
            ]
        ).first().alias("__lvn"),
        pl.col("__decision_price").first().alias("__decision_price"),
        pl.col("__range").first().alias("__range"),
        pl.col("symbol").first().alias("symbol"),
        pl.col("ts").first().alias("ts"),
    )
    return (
        extrema.filter(pl.col("__range") > 0)
        .with_columns(
            (
                ((pl.col("__decision_price") - pl.col("__hvn")).abs() - (pl.col("__decision_price") - pl.col("__lvn")).abs())
                / pl.col("__range")
            ).alias("signal")
        )
        .filter(pl.col("signal").is_finite())
        .select("symbol", "ts", "signal")
        .sort("symbol", "ts")
    )


def build_cross_session_gap_overlap(
    session_metrics: pl.DataFrame, trades: pl.DataFrame, session_state: pl.DataFrame
) -> pl.DataFrame:
    """Build candidate 5 once at five minutes after each supplied session start."""
    _require_columns(session_metrics, {"symbol", "session_name", "session_end", "val", "vah"}, "session_metrics")
    _require_columns(trades, {"symbol", "ts", "price", "best_bid", "best_ask"}, "trades")
    _require_utc(session_metrics, "session_end", "session_metrics")
    _require_utc(trades, "ts", "trades")
    state = _session_rows(session_state, require_ts=False)

    sessions = state.select("symbol", "session_name", "session_start").unique().with_columns(
        (pl.col("session_start") + pl.duration(seconds=300)).alias("ts")
    )
    prior = _prior_sessions(session_metrics, sessions, before="session_start", values=["val", "vah"])
    if prior.is_empty():
        return _empty({"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "direction": pl.Int8, "overlap": pl.Float64})
    midpoint = _midpoints_before(trades, prior, "session_start")
    prior = prior.join(midpoint, on="__observation", how="inner")
    first_five = (
        prior.select("__observation", "symbol", "session_start")
        .join(trades.select("symbol", "ts", "price"), on="symbol", how="inner")
        .filter(
            (pl.col("ts") >= pl.col("session_start"))
            & (pl.col("ts") < pl.col("session_start") + pl.duration(seconds=300))
            & pl.col("price").is_not_null()
            & pl.col("price").is_finite()
            & (pl.col("price") > 0)
        )
        .group_by("__observation")
        .agg(pl.col("price").max().alias("__high"), pl.col("price").min().alias("__low"))
    )
    return (
        prior.join(first_five, on="__observation", how="inner")
        .filter(
            pl.col("val").is_finite()
            & pl.col("vah").is_finite()
            & (pl.col("vah") > pl.col("val"))
            & (pl.col("__high") > pl.col("__low"))
            & pl.col("__midpoint").is_finite()
            & (pl.col("__midpoint") > 0)
        )
        .with_columns(
            ((pl.col("__midpoint") - pl.col("__midpoint").clip(pl.col("val"), pl.col("vah"))) / (pl.col("vah") - pl.col("val"))).alias("__gap"),
            (
                (pl.min_horizontal(pl.col("__high"), pl.col("vah")) - pl.max_horizontal(pl.col("__low"), pl.col("val"))).clip(0, None)
                / (pl.col("__high") - pl.col("__low"))
            ).alias("overlap"),
        )
        .filter(pl.col("__gap") != 0)
        .with_columns(
            (pl.col("__gap").abs() * (1 - pl.col("overlap"))).alias("signal"),
            pl.when(pl.col("__gap") > 0).then(-1).otherwise(1).cast(pl.Int8).alias("direction"),
        )
        .filter(pl.col("signal").is_finite() & pl.col("overlap").is_finite())
        .select("symbol", "ts", "signal", "direction", "overlap")
        .sort("symbol", "ts")
    )


def build_cumulative_delta_divergence(
    classified_trades: pl.DataFrame, trades: pl.DataFrame
) -> pl.DataFrame:
    """Build candidate 6 using classified-trade minute aggregates and exact history."""
    _require_columns(
        classified_trades,
        {"symbol", "ts", "quantity", "aggressor_side", "price", "classification_source"},
        "classified_trades",
    )
    _require_columns(trades, {"symbol", "ts", "price"}, "trades")
    _require_utc(classified_trades, "ts", "classified_trades")
    _require_utc(trades, "ts", "trades")

    bars = (
        classified_trades.filter(
            pl.col("ts").is_not_null()
            & pl.col("quantity").is_not_null()
            & pl.col("quantity").is_finite()
            & pl.col("aggressor_side").is_in(["buy", "sell"])
        )
        .with_columns((pl.col("ts").dt.truncate("1m") + pl.duration(minutes=1)).alias("ts"))
        .group_by("symbol", "ts")
        .agg(
            pl.when(pl.col("aggressor_side") == "buy").then(pl.col("quantity")).otherwise(0.0).sum().alias("__buy"),
            pl.when(pl.col("aggressor_side") == "sell").then(pl.col("quantity")).otherwise(0.0).sum().alias("__sell"),
            pl.when(pl.col("classification_source") == "exchange_flag").then(pl.col("quantity")).otherwise(0.0).sum().alias("__exchange"),
        )
        .with_columns((pl.col("__buy") + pl.col("__sell")).alias("__total"))
        .filter(pl.col("__total") > 0)
        .with_columns(
            ((pl.col("__buy") - pl.col("__sell")) / pl.col("__total")).alias("__f"),
            (pl.col("__exchange") / pl.col("__total")).alias("exchange_flag_share"),
        )
    )
    prices = _minute_prices(trades)
    current = bars.join(prices.rename({"price": "__price"}), on=["symbol", "ts"], how="inner")
    previous_prices = prices.with_columns((pl.col("ts") + pl.duration(minutes=1)).alias("ts")).rename({"price": "__previous_price"})
    current = (
        current.join(previous_prices, on=["symbol", "ts"], how="inner")
        .filter((pl.col("__price") > 0) & (pl.col("__previous_price") > 0))
        .with_columns((pl.col("__price") / pl.col("__previous_price")).log().alias("__r"))
        .filter(pl.col("__r").is_finite() & pl.col("__f").is_finite())
    )
    if current.is_empty():
        return _empty({"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "exchange_flag_share": pl.Float64})
    offsets = pl.DataFrame({"__offset": list(range(1, 21))})
    histories = (
        current.select("symbol", pl.col("ts").alias("__decision_ts"), "__f", "__r")
        .rename({"__f": "__history_f", "__r": "__history_r"})
    )
    history = (
        current.select("symbol", "ts")
        .join(offsets, how="cross")
        .with_columns((pl.col("ts") - pl.duration(minutes=1) * pl.col("__offset")).alias("__decision_ts"))
        .join(histories, on=["symbol", "__decision_ts"], how="inner")
        .group_by("symbol", "ts")
        .agg(
            pl.len().alias("__history_count"),
            pl.col("__history_f").mean().alias("__mean_f"),
            pl.col("__history_f").std(ddof=0).alias("__sd_f"),
            pl.col("__history_r").mean().alias("__mean_r"),
            pl.col("__history_r").std(ddof=0).alias("__sd_r"),
        )
    )
    return (
        current.join(history, on=["symbol", "ts"], how="inner")
        .filter(
            (pl.col("__history_count") == 20)
            & (pl.col("__sd_f") > 0)
            & (pl.col("__sd_r") > 0)
        )
        .with_columns(
            ((pl.col("__f") - pl.col("__mean_f")) / pl.col("__sd_f") - (pl.col("__r") - pl.col("__mean_r")) / pl.col("__sd_r")).alias("signal")
        )
        .filter(pl.col("signal").is_finite())
        .select("symbol", "ts", "signal", "exchange_flag_share")
        .sort("symbol", "ts")
    )


def build_value_area_width_regime(
    session_metrics: pl.DataFrame, trades: pl.DataFrame, session_state: pl.DataFrame
) -> pl.DataFrame:
    """Build candidate 7 from a prior session and its exact 20-session history."""
    _require_columns(
        session_metrics,
        {"symbol", "session_name", "session_end", "val", "vah", "vwap", "total_volume"},
        "session_metrics",
    )
    _require_columns(trades, {"symbol", "ts", "price"}, "trades")
    _require_utc(session_metrics, "session_end", "session_metrics")
    _require_utc(trades, "ts", "trades")
    state = _session_rows(session_state, require_ts=True)

    sessions = state.select("symbol", "session_name", "session_start").unique()
    prior = _prior_sessions(
        session_metrics, sessions, before="session_start", values=["val", "vah", "vwap", "total_volume"]
    )
    if prior.is_empty():
        return _empty({"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "prior_session_volume": pl.Float64})
    # Exact preceding rows: invalid widths are not skipped, because the spec
    # requires every one of the immediately preceding 20 sessions to be valid.
    historical = session_metrics.select(
        "symbol", "session_name", "session_end", "val", "vah", "vwap"
    ).rename(
        {"session_end": "__history_end", "val": "__history_val", "vah": "__history_vah", "vwap": "__history_vwap"}
    )
    history = (
        prior.select("__observation", "symbol", "session_name", "session_end")
        .join(historical, on=["symbol", "session_name"], how="inner")
        .filter(pl.col("__history_end") < pl.col("session_end"))
        .with_columns(pl.col("__history_end").rank("ordinal", descending=True).over("__observation").alias("__rank"))
        .filter(pl.col("__rank") <= 20)
        .with_columns(((pl.col("__history_vah") - pl.col("__history_val")) / pl.col("__history_vwap")).alias("__history_width"))
        .group_by("__observation")
        .agg(
            pl.len().alias("__history_count"),
            pl.col("__history_width").is_finite().all().alias("__finite"),
            (pl.col("__history_width") > 0).all().alias("__positive"),
            pl.col("__history_width").median().alias("__median_width"),
        )
    )
    prior = (
        prior.join(history, on="__observation", how="inner")
        .with_columns(((pl.col("vah") - pl.col("val")) / pl.col("vwap")).alias("__width"))
        .filter(
            (pl.col("__history_count") == 20)
            & pl.col("__finite")
            & pl.col("__positive")
            & pl.col("__width").is_finite()
            & (pl.col("__width") > 0)
            & (pl.col("__median_width") > 0)
            & pl.col("total_volume").is_finite()
            & (pl.col("total_volume") > 0)
        )
        .with_columns((pl.col("__width") / pl.col("__median_width")).log().alias("signal"))
        .filter(pl.col("signal").is_finite())
    )
    observations = _minute_prices(trades).join(
        state.select("symbol", "ts", "session_name", "session_start").unique(),
        on=["symbol", "ts"],
        how="inner",
    ).filter(
        (pl.col("ts") >= pl.col("session_start"))
        & (pl.col("ts") < pl.col("session_start") + pl.duration(minutes=30))
    )
    return (
        observations.join(
            prior.select("symbol", "session_name", "session_start", "signal", "total_volume"),
            on=["symbol", "session_name", "session_start"],
            how="inner",
        )
        .select("symbol", "ts", "signal", pl.col("total_volume").alias("prior_session_volume"))
        .sort("symbol", "ts")
    )


__all__ = [
    "build_hvn_lvn_location",
    "build_cross_session_gap_overlap",
    "build_cumulative_delta_divergence",
    "build_value_area_width_regime",
]
