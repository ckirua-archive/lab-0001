"""Deterministic trade classification and time-bar footprint transforms."""

from __future__ import annotations

from datetime import timedelta

import polars as pl


_RAW_TRADE_COLUMNS = (
    "symbol",
    "trade_id",
    "ts",
    "price",
    "quantity",
    "is_buyer_maker",
    "best_bid",
    "best_ask",
)
_CLASSIFIED_TRADE_COLUMNS = _RAW_TRADE_COLUMNS + (
    "aggressor_side",
    "classification_source",
)
_FOOTPRINT_LEVEL_COLUMNS = (
    "symbol",
    "bar_start",
    "bar_end",
    "price",
    "buy_volume",
    "sell_volume",
    "total_volume",
    "delta",
)


def _require_columns(frame: pl.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")


def _duration_microseconds(duration: timedelta) -> int:
    if not isinstance(duration, timedelta):
        raise TypeError("bar_size must be a datetime.timedelta")

    microseconds = (
        (duration.days * 86_400 + duration.seconds) * 1_000_000
        + duration.microseconds
    )
    if microseconds <= 0:
        raise ValueError("bar_size must be positive")
    return microseconds


def classify_trades(trades: pl.DataFrame) -> pl.DataFrame:
    """Classify each trade's aggressor with exchange, quote, then tick precedence.

    Tick state is evaluated independently for every symbol in ascending ``ts`` and
    ``trade_id`` order.  The result is restored to the input row order.
    """

    _require_columns(trades, _RAW_TRADE_COLUMNS)

    exchange_side = (
        pl.when(pl.col("is_buyer_maker") == True)
        .then(pl.lit("sell"))
        .when(pl.col("is_buyer_maker") == False)
        .then(pl.lit("buy"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )
    quote_side = (
        pl.when(
            pl.col("best_ask").is_not_null()
            & (pl.col("price") >= pl.col("best_ask"))
        )
        .then(pl.lit("buy"))
        .when(
            pl.col("best_bid").is_not_null()
            & (pl.col("price") <= pl.col("best_bid"))
        )
        .then(pl.lit("sell"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )

    ordered = trades.with_row_index("_input_order").sort(
        ["symbol", "ts", "trade_id", "_input_order"]
    )
    classified = (
        ordered.with_columns(
            _exchange_side=exchange_side,
            _quote_side=quote_side,
            _prior_price=pl.col("price").shift(1).over("symbol"),
        )
        .with_columns(
            _direct_side=pl.coalesce("_exchange_side", "_quote_side"),
            _direct_source=pl.when(pl.col("_exchange_side").is_not_null())
            .then(pl.lit("exchange_flag"))
            .when(pl.col("_quote_side").is_not_null())
            .then(pl.lit("quote"))
            .otherwise(pl.lit(None, dtype=pl.String)),
        )
        .with_columns(
            _side_signal=pl.coalesce(
                "_direct_side",
                pl.when(pl.col("price") > pl.col("_prior_price"))
                .then(pl.lit("buy"))
                .when(pl.col("price") < pl.col("_prior_price"))
                .then(pl.lit("sell"))
                .otherwise(pl.lit(None, dtype=pl.String)),
            )
        )
        .with_columns(
            aggressor_side=pl.col("_side_signal")
            .forward_fill()
            .over("symbol")
            .fill_null(pl.lit("buy")),
            classification_source=pl.coalesce(
                "_direct_source", pl.lit("tick")
            ),
        )
        .sort("_input_order")
        .select(_CLASSIFIED_TRADE_COLUMNS)
    )
    return classified


def aggregate_footprint_levels(
    classified_trades: pl.DataFrame, bar_size: timedelta
) -> pl.DataFrame:
    """Aggregate classified trades into half-open, epoch-aligned time-bar levels."""

    _require_columns(classified_trades, _CLASSIFIED_TRADE_COLUMNS)
    bar_microseconds = _duration_microseconds(bar_size)

    footprint = (
        classified_trades.with_columns(
            bar_start=pl.col("ts").dt.truncate(bar_size),
            _price=pl.col("price").cast(pl.Float64),
            _quantity=pl.col("quantity").cast(pl.Float64),
        )
        .group_by(["symbol", "bar_start", "_price"])
        .agg(
            pl.when(pl.col("aggressor_side") == "buy")
            .then(pl.col("_quantity"))
            .otherwise(pl.lit(0.0))
            .sum()
            .alias("buy_volume"),
            pl.when(pl.col("aggressor_side") == "sell")
            .then(pl.col("_quantity"))
            .otherwise(pl.lit(0.0))
            .sum()
            .alias("sell_volume"),
        )
        .with_columns(
            bar_end=pl.col("bar_start")
            + pl.duration(microseconds=bar_microseconds),
            price=pl.col("_price"),
        )
        .with_columns(
            total_volume=pl.col("buy_volume") + pl.col("sell_volume"),
            delta=pl.col("buy_volume") - pl.col("sell_volume"),
        )
        .sort(["symbol", "bar_start", "price"])
        .select(_FOOTPRINT_LEVEL_COLUMNS)
    )
    return footprint


__all__ = ["aggregate_footprint_levels", "classify_trades"]
