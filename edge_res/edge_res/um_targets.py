"""Forward realized-volatility targets from UM aggregate-trade prices.

The target deliberately uses trade prices only.  UM book-depth archives expose
relative liquidity levels, not executable best bid/ask quotes.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import timedelta
from math import isfinite, log, sqrt

import polars as pl

_UTC_DATETIME = pl.Datetime("us", time_zone="UTC")
_TARGET_SCHEMA = {"symbol": pl.String, "ts": _UTC_DATETIME, "target": pl.Float64}
_HORIZON_SECONDS = 60


def _require_frame(frame: pl.DataFrame, name: str, required: set[str]) -> None:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")
    if frame.schema["ts"] != _UTC_DATETIME:
        raise ValueError(f"{name}['ts'] must have dtype datetime64[us, UTC]")
    if frame.schema["symbol"] != pl.String:
        raise TypeError(f"{name}['symbol'] must have dtype String")
    if frame["symbol"].null_count() or frame["ts"].null_count():
        raise ValueError(f"{name}['symbol'] and {name}['ts'] must not contain null values")


def _require_min_returns(min_returns: int) -> None:
    if isinstance(min_returns, bool) or not isinstance(min_returns, int) or min_returns < 1:
        raise ValueError("min_returns must be a positive integer")


def _empty_target() -> pl.DataFrame:
    return pl.DataFrame(schema=_TARGET_SCHEMA)


def _trade_series(trades: pl.DataFrame) -> dict[str, tuple[list[object], list[float], list[int], list[float]]]:
    """Prepare ordered trade paths and prefix statistics by symbol."""
    ordered = (
        trades.select("symbol", "ts", "price")
        .with_row_index("__input_order")
        .sort(["symbol", "ts", "__input_order"])
    )
    series: dict[str, tuple[list[object], list[float], list[int], list[float]]] = {}
    for partition in ordered.partition_by("symbol", maintain_order=True):
        symbol = partition["symbol"][0]
        timestamps = partition["ts"].to_list()
        prices = [float(price) if price is not None else float("nan") for price in partition["price"].to_list()]

        invalid_prefix = [0]
        squared_return_prefix = [0.0]
        for index, price in enumerate(prices):
            valid = isfinite(price) and price > 0.0
            invalid_prefix.append(invalid_prefix[-1] + (not valid))
            if index == 0 or not valid:
                squared_return_prefix.append(squared_return_prefix[-1])
                continue
            previous = prices[index - 1]
            if not isfinite(previous) or previous <= 0.0:
                squared_return_prefix.append(squared_return_prefix[-1])
                continue
            change = log(price) - log(previous)
            squared_return_prefix.append(squared_return_prefix[-1] + change * change)
        series[symbol] = (timestamps, prices, invalid_prefix, squared_return_prefix)
    return series


def build_forward_realized_volatility(
    trades: pl.DataFrame,
    decision_times: pl.DataFrame,
    *,
    min_returns: int = 1,
) -> pl.DataFrame:
    """Return 60-second forward realized volatility for explicit observations.

    For each ``(symbol, ts)`` decision, the path contains only aggregate-trade
    prices with ``ts < trade_ts <= ts + 60 seconds``.  The target is
    ``sqrt(sum(log(p[i] / p[i - 1]) ** 2))`` over consecutive prices in that
    path.  Invalid prices and paths shorter than ``min_returns`` returns are
    excluded; prices at or before the decision and after the horizon cannot
    affect the result.
    """
    _require_frame(trades, "trades", {"symbol", "ts", "price"})
    _require_frame(decision_times, "decision_times", {"symbol", "ts"})
    _require_min_returns(min_returns)
    if not trades.schema["price"].is_numeric() or trades.schema["price"] == pl.Boolean:
        raise TypeError("trades['price'] must have a numeric dtype")
    if decision_times.is_empty() or trades.is_empty():
        return _empty_target()

    by_symbol = _trade_series(trades)
    observations = decision_times.select("symbol", "ts").unique().sort(["symbol", "ts"])
    targets: list[dict[str, object]] = []
    for symbol, decision_ts in observations.iter_rows():
        path = by_symbol.get(symbol)
        if path is None:
            continue
        timestamps, _, invalid_prefix, squared_return_prefix = path
        start = bisect_right(timestamps, decision_ts)
        end = bisect_right(timestamps, decision_ts + timedelta(seconds=_HORIZON_SECONDS))
        return_count = end - start - 1
        if return_count < min_returns:
            continue
        if invalid_prefix[end] != invalid_prefix[start]:
            continue
        realized_volatility = sqrt(squared_return_prefix[end] - squared_return_prefix[start + 1])
        if isfinite(realized_volatility):
            targets.append({"symbol": symbol, "ts": decision_ts, "target": realized_volatility})

    if not targets:
        return _empty_target()
    return pl.DataFrame(targets, schema=_TARGET_SCHEMA).sort(["symbol", "ts"])


__all__ = ["build_forward_realized_volatility"]
