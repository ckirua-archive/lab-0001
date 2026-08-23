"""Point-in-time features for Binance UM relative ``bookDepth`` snapshots.

The UM archive reports liquidity at relative percentage levels, not bid/ask
quotes.  These builders therefore operate only on paired percentage levels and
never infer a price or top of book.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
import math
from typing import Final

import polars as pl

_UTC: Final = pl.Datetime("us", time_zone="UTC")
_REQUIRED_COLUMNS: Final = {"symbol", "ts", "percentage", "depth", "notional"}
UM_DEPTH_SIGNAL_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": _UTC,
    "signal": pl.Float64,
    "positive_percentage": pl.Float64,
    "negative_percentage": pl.Float64,
    "positive_depth": pl.Float64,
    "negative_depth": pl.Float64,
    "total_near_book_depth": pl.Float64,
    "total_near_book_notional": pl.Float64,
    "depth_imbalance": pl.Float64,
    "depth_baseline_mean": pl.Float64,
    "depth_baseline_std": pl.Float64,
    "depth_shock_zscore": pl.Float64,
}


def _require_depth_frame(frame: pl.DataFrame) -> None:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError("depth must be a polars.DataFrame")
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"depth missing required columns: {', '.join(sorted(missing))}")
    if frame.schema["ts"] != _UTC:
        raise ValueError("depth['ts'] must be datetime64[us, UTC]")


def _finite_nonnegative(value: object) -> float | None:
    """Return a usable archive quantity without coercing strings or booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=UM_DEPTH_SIGNAL_SCHEMA)


def build_um_depth_signals(
    depth: pl.DataFrame,
    *,
    positive_percentage: float = 1.0,
    negative_percentage: float = -1.0,
    shock_window: int = 20,
) -> pl.DataFrame:
    """Build paired-level relative-liquidity observations without look-ahead.

    An observation is emitted only when one finite, non-negative row exists at
    each requested level for a ``(symbol, ts)`` snapshot.  A duplicate at
    either requested level, a missing level, or zero total paired depth rejects
    that snapshot.  ``depth_shock_zscore`` compares total paired depth with
    exactly ``shock_window`` *preceding accepted* snapshots of the same symbol;
    its baseline standard deviation is population standard deviation.  Thus a
    row cannot use later archive rows, nor can an incomplete snapshot become a
    synthetic quote.

    ``signal`` is the depth imbalance
    ``(positive_depth - negative_depth) / total_near_book_depth``.  The other
    relative-liquidity values are retained as named components rather than
    being represented as best bid, best ask, or inferred prices.
    """
    _require_depth_frame(depth)
    if isinstance(positive_percentage, bool) or not isinstance(positive_percentage, (int, float)):
        raise TypeError("positive_percentage must be a finite positive number")
    if isinstance(negative_percentage, bool) or not isinstance(negative_percentage, (int, float)):
        raise TypeError("negative_percentage must be a finite negative number")
    positive_percentage = float(positive_percentage)
    negative_percentage = float(negative_percentage)
    if not math.isfinite(positive_percentage) or positive_percentage <= 0:
        raise ValueError("positive_percentage must be a finite positive number")
    if not math.isfinite(negative_percentage) or negative_percentage >= 0:
        raise ValueError("negative_percentage must be a finite negative number")
    if positive_percentage == negative_percentage:
        raise ValueError("positive_percentage and negative_percentage must differ")
    if isinstance(shock_window, bool) or not isinstance(shock_window, int):
        raise TypeError("shock_window must be an integer of at least 2")
    if shock_window < 2:
        raise ValueError("shock_window must be at least 2")

    # Keep every requested-level row.  Counting before quantity validation is
    # intentional: an invalid duplicate must not be silently collapsed into a
    # valid snapshot.
    levels: dict[tuple[str, datetime], dict[float, list[dict[str, object]]]] = {}
    for row in depth.select("symbol", "ts", "percentage", "depth", "notional").to_dicts():
        symbol, timestamp, percentage = row["symbol"], row["ts"], row["percentage"]
        if not isinstance(symbol, str) or not symbol or not isinstance(timestamp, datetime):
            continue
        if percentage == positive_percentage or percentage == negative_percentage:
            key = (symbol, timestamp)
            levels.setdefault(key, {}).setdefault(float(percentage), []).append(row)

    snapshots: list[tuple[str, datetime, float, float, float, float, float]] = []
    for (symbol, timestamp), paired in levels.items():
        positive_rows = paired.get(positive_percentage, [])
        negative_rows = paired.get(negative_percentage, [])
        if len(positive_rows) != 1 or len(negative_rows) != 1:
            continue
        positive_depth = _finite_nonnegative(positive_rows[0]["depth"])
        negative_depth = _finite_nonnegative(negative_rows[0]["depth"])
        positive_notional = _finite_nonnegative(positive_rows[0]["notional"])
        negative_notional = _finite_nonnegative(negative_rows[0]["notional"])
        if None in (positive_depth, negative_depth, positive_notional, negative_notional):
            continue
        assert positive_depth is not None
        assert negative_depth is not None
        assert positive_notional is not None
        assert negative_notional is not None
        total_depth = positive_depth + negative_depth
        if total_depth == 0:
            continue
        total_notional = positive_notional + negative_notional
        imbalance = (positive_depth - negative_depth) / total_depth
        if not math.isfinite(imbalance) or not math.isfinite(total_notional):
            continue
        snapshots.append(
            (
                symbol,
                timestamp,
                positive_depth,
                negative_depth,
                total_depth,
                total_notional,
                imbalance,
            )
        )

    if not snapshots:
        return _empty()

    snapshots.sort(key=lambda snapshot: (snapshot[0], snapshot[1]))
    history: defaultdict[str, deque[float]] = defaultdict(lambda: deque(maxlen=shock_window))
    observations: list[dict[str, object]] = []
    for symbol, timestamp, positive_depth, negative_depth, total_depth, total_notional, imbalance in snapshots:
        preceding = history[symbol]
        if len(preceding) == shock_window:
            baseline_mean = sum(preceding) / shock_window
            variance = sum((value - baseline_mean) ** 2 for value in preceding) / shock_window
            baseline_std = math.sqrt(variance)
            if baseline_std > 0 and math.isfinite(baseline_std):
                zscore = (total_depth - baseline_mean) / baseline_std
                if math.isfinite(zscore):
                    observations.append(
                        {
                            "symbol": symbol,
                            "ts": timestamp,
                            "signal": imbalance,
                            "positive_percentage": positive_percentage,
                            "negative_percentage": negative_percentage,
                            "positive_depth": positive_depth,
                            "negative_depth": negative_depth,
                            "total_near_book_depth": total_depth,
                            "total_near_book_notional": total_notional,
                            "depth_imbalance": imbalance,
                            "depth_baseline_mean": baseline_mean,
                            "depth_baseline_std": baseline_std,
                            "depth_shock_zscore": zscore,
                        }
                    )
        preceding.append(total_depth)

    if not observations:
        return _empty()
    return pl.DataFrame(observations, schema=UM_DEPTH_SIGNAL_SCHEMA, strict=True).sort("symbol", "ts")


__all__ = ["UM_DEPTH_SIGNAL_SCHEMA", "build_um_depth_signals"]
