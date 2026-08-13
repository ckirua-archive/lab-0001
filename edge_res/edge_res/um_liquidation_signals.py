"""Leakage-safe UM liquidation-cluster reversion observations.

The archive liquidation snapshot is optional in Binance Vision.  Consequently,
this module treats frames that do not expose the normalized liquidation fields
as an unavailable archive variant and returns a typed empty result instead of
attempting to infer liquidations from another dataset.
"""

from __future__ import annotations

from collections import deque
from datetime import timedelta
import math
from typing import Final

import polars as pl

_UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")

LIQUIDATION_CLUSTER_REVERSION_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": _UTC_DATETIME,
    "signed_notional_imbalance": pl.Float64,
    "total_notional": pl.Float64,
    "cluster_score": pl.Float64,
}
"""Schema for point-in-time liquidation-cluster reversion observations."""

_NORMALIZED_COLUMNS: Final = {"symbol", "ts", "side", "price", "quantity"}
_SUPPORTED_SIDES: Final = {"BUY", "SELL"}


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=LIQUIDATION_CLUSTER_REVERSION_SCHEMA)


def _normalized_liquidations(frame: object) -> pl.DataFrame | None:
    """Return usable normalized fields, or ``None`` for an unavailable variant."""
    if not isinstance(frame, pl.DataFrame) or not _NORMALIZED_COLUMNS.issubset(frame.columns):
        return None
    if (
        frame.schema["symbol"] != pl.String
        or frame.schema["ts"] != _UTC_DATETIME
        or not frame.schema["side"].is_(pl.String)
        or not frame.schema["price"].is_numeric()
        or not frame.schema["quantity"].is_numeric()
    ):
        return None

    prepared = frame.select("symbol", "ts", "side", "price", "quantity").with_columns(
        pl.col("price").cast(pl.Float64),
        pl.col("quantity").cast(pl.Float64),
    )
    return prepared.filter(
        pl.col("symbol").is_not_null()
        & pl.col("ts").is_not_null()
        & pl.col("side").is_not_null()
        & pl.col("side").is_in(_SUPPORTED_SIDES)
        & pl.col("price").is_not_null()
        & pl.col("price").is_finite()
        & pl.col("quantity").is_not_null()
        & pl.col("quantity").is_finite()
        & (pl.col("price") > 0)
        & (pl.col("quantity") > 0)
    )


def _validate_window(window: timedelta) -> timedelta:
    if not isinstance(window, timedelta):
        raise TypeError("window must be a datetime.timedelta")
    if window < timedelta(0):
        raise ValueError("window must not be negative")
    return window


def build_liquidation_cluster_reversion(
    liquidations: object, *, window: timedelta = timedelta(minutes=5)
) -> pl.DataFrame:
    """Build same-symbol, backward-looking liquidation-cluster observations.

    An observation is emitted for each timestamp having at least one valid UM
    liquidation.  Its cluster contains valid rows for that symbol in the
    closed interval ``[ts - window, ts]``; no row later than the observation
    timestamp is consulted.  ``signed_notional_imbalance`` is BUY notional
    minus SELL notional.  A BUY liquidation is forced buying, so the
    reversion-oriented ``cluster_score`` is its negation after normalization
    by total notional.  It is therefore bounded to ``[-1, 1]`` for valid
    input and leaves the cluster's absolute size in ``total_notional``.

    Frames without the normalized ``symbol``, ``ts``, ``side``, ``price``,
    and ``quantity`` fields (including unsupported Vision archive variants)
    deliberately produce a typed empty frame.
    """
    window = _validate_window(window)
    normalized = _normalized_liquidations(liquidations)
    if normalized is None or normalized.is_empty():
        return _empty()

    timestamp_notional = (
        normalized.with_columns((pl.col("price") * pl.col("quantity")).alias("__notional"))
        .filter(pl.col("__notional").is_finite())
        .group_by("symbol", "ts")
        .agg(
            pl.col("__notional").filter(pl.col("side") == "BUY").sum().fill_null(0.0).alias("__buy"),
            pl.col("__notional").filter(pl.col("side") == "SELL").sum().fill_null(0.0).alias("__sell"),
        )
        .sort("symbol", "ts")
    )
    if timestamp_notional.is_empty():
        return _empty()

    observations: list[dict[str, object]] = []
    for symbol_rows in timestamp_notional.partition_by("symbol", maintain_order=True):
        active: deque[tuple[object, float, float]] = deque()
        buy_notional = 0.0
        sell_notional = 0.0
        for ts, buy, sell in symbol_rows.select("ts", "__buy", "__sell").iter_rows():
            buy = float(buy)
            sell = float(sell)
            active.append((ts, buy, sell))
            buy_notional += buy
            sell_notional += sell
            cutoff = ts - window
            while active and active[0][0] < cutoff:
                _, expired_buy, expired_sell = active.popleft()
                buy_notional -= expired_buy
                sell_notional -= expired_sell

            total_notional = buy_notional + sell_notional
            signed_notional_imbalance = buy_notional - sell_notional
            if (
                total_notional > 0
                and math.isfinite(total_notional)
                and math.isfinite(signed_notional_imbalance)
            ):
                observations.append(
                    {
                        "symbol": symbol_rows.item(0, "symbol"),
                        "ts": ts,
                        "signed_notional_imbalance": signed_notional_imbalance,
                        "total_notional": total_notional,
                        "cluster_score": -signed_notional_imbalance / total_notional,
                    }
                )

    if not observations:
        return _empty()
    return pl.DataFrame(observations, schema=LIQUIDATION_CLUSTER_REVERSION_SCHEMA, strict=True).sort(
        "symbol", "ts"
    )


__all__ = ["LIQUIDATION_CLUSTER_REVERSION_SCHEMA", "build_liquidation_cluster_reversion"]
