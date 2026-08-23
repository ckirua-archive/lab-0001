"""Leakage-safe one-minute quoting decisions from UM aggregate trades.

The decisions are inputs to :mod:`edge_res.mm_sim`'s trade-through proxy.  They
use the last *prior* aggregate trade only to establish when a quote may exist;
they do not require or infer historical BBO data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Final

import polars as pl

from .mm_sim import DECISION_SCHEMA

UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")
MINUTE: Final = timedelta(minutes=1)
TRADE_COLUMNS: Final = frozenset(("symbol", "ts", "price"))
SIGNAL_COLUMNS: Final = frozenset(("symbol", "ts", "signal", "profile_end"))


@dataclass(frozen=True, slots=True)
class MmStrategyConfig:
    """Validated quote-offset controls.

    ``max_extra_spread`` is the additive per-side offset used at full LVN
    condition.  ``inventory_skew`` is the largest per-side offset adjustment;
    it is scaled by clipped inventory and therefore cannot exceed this bound.
    """

    base_offset: float
    max_extra_spread: float = 0.0
    inventory_skew: float = 0.0
    inventory_limit: float = 1.0

    def __post_init__(self) -> None:
        base = _finite(self.base_offset, "base_offset")
        extra = _finite(self.max_extra_spread, "max_extra_spread")
        skew = _finite(self.inventory_skew, "inventory_skew")
        limit = _finite(self.inventory_limit, "inventory_limit")
        if base < 0.0 or base >= 1.0:
            raise ValueError("base_offset must be in [0, 1)")
        if extra < 0.0 or base + extra >= 1.0:
            raise ValueError("base_offset + max_extra_spread must be in [0, 1)")
        if skew < 0.0 or skew > base:
            raise ValueError("inventory_skew must be in [0, base_offset]")
        if limit <= 0.0:
            raise ValueError("inventory_limit must be positive")


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _empty_decisions() -> pl.DataFrame:
    return pl.DataFrame(schema=DECISION_SCHEMA)


def _validate_trades(trades: object) -> pl.DataFrame:
    if not isinstance(trades, pl.DataFrame):
        raise TypeError("trades must be a polars.DataFrame")
    missing = TRADE_COLUMNS.difference(trades.columns)
    if missing:
        raise ValueError("trades missing required columns: " + ", ".join(sorted(missing)))
    if trades.schema["symbol"] != pl.String:
        raise TypeError("trades['symbol'] must have dtype String")
    if trades.schema["ts"] != UTC_DATETIME:
        raise ValueError("trades['ts'] must be datetime64[us, UTC]")
    if not trades.schema["price"].is_numeric() or trades.schema["price"] == pl.Boolean:
        raise TypeError("trades['price'] must have a numeric dtype")
    return trades


def _usable_trades(trades: pl.DataFrame) -> list[tuple[str, datetime]]:
    usable: list[tuple[str, datetime]] = []
    for symbol, ts, price in trades.select("symbol", "ts", "price").iter_rows():
        if not isinstance(symbol, str) or not symbol or not isinstance(ts, datetime):
            continue
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            continue
        if isfinite(price) and price > 0.0:
            usable.append((symbol, ts))
    return sorted(usable)


def _minute_after(ts: datetime) -> datetime:
    return ts.replace(second=0, microsecond=0) + MINUTE


def _decision_times(trades: pl.DataFrame) -> list[tuple[str, datetime]]:
    """Return consecutive minute ends after the first valid fair trade."""
    by_symbol: dict[str, list[datetime]] = {}
    for symbol, ts in _usable_trades(trades):
        by_symbol.setdefault(symbol, []).append(ts)
    times: list[tuple[str, datetime]] = []
    for symbol, timestamps in by_symbol.items():
        start, end = _minute_after(timestamps[0]), _minute_after(timestamps[-1])
        current = start
        while current <= end:
            # ``current`` is strictly after the first valid source trade.
            times.append((symbol, current))
            current += MINUTE
    return sorted(times)


def _inventory_adjustment(config: MmStrategyConfig, inventory: object) -> float:
    inventory_value = _finite(inventory, "inventory")
    normalized = max(-1.0, min(1.0, inventory_value / float(config.inventory_limit)))
    return float(config.inventory_skew) * normalized


def _offsets(spread: float, adjustment: float) -> tuple[float, float]:
    bid, ask = spread + adjustment, spread - adjustment
    # Config validation makes these bounds mathematical invariants.  Keeping
    # the guard documents the exact simulator contract if this code evolves.
    if not (0.0 <= bid < 1.0 and 0.0 <= ask < 1.0):
        raise AssertionError("strategy produced offsets outside [0, 1)")
    return bid, ask


def _frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    return _empty_decisions() if not rows else pl.DataFrame(rows, schema=DECISION_SCHEMA, strict=True)


def baseline_decisions(
    trades: pl.DataFrame, config: MmStrategyConfig, *, inventory: float = 0.0
) -> pl.DataFrame:
    """Emit symmetric one-minute offsets after a strictly prior fair trade.

    Inventory is an externally supplied, signed position snapshot.  A long
    position moves the bid farther and the ask nearer; a short position does
    the inverse.  At zero inventory the two offsets are exactly symmetric.
    """
    trades = _validate_trades(trades)
    if not isinstance(config, MmStrategyConfig):
        raise TypeError("config must be an MmStrategyConfig")
    adjustment = _inventory_adjustment(config, inventory)
    bid, ask = _offsets(float(config.base_offset), adjustment)
    return _frame(
        [
            {"symbol": symbol, "ts": ts, "bid_offset": bid, "ask_offset": ask}
            for symbol, ts in _decision_times(trades)
        ]
    )


def _usable_signals(signals: object) -> dict[str, list[tuple[datetime, datetime, float]]]:
    """Keep only finite observations whose profile was complete when emitted."""
    if signals is None:
        return {}
    if not isinstance(signals, pl.DataFrame):
        raise TypeError("signals must be a polars.DataFrame or None")
    if signals.is_empty() and not SIGNAL_COLUMNS.issubset(signals.columns):
        return {}
    missing = SIGNAL_COLUMNS.difference(signals.columns)
    if missing:
        # A materialization without this optional signal is a safe baseline,
        # rather than a reason to manufacture a profile-driven quote.
        return {}
    if signals.schema["symbol"] != pl.String:
        raise TypeError("signals['symbol'] must have dtype String")
    for column in ("ts", "profile_end"):
        if signals.schema[column] != UTC_DATETIME:
            raise ValueError(f"signals[{column!r}] must be datetime64[us, UTC]")
    if not signals.schema["signal"].is_numeric() or signals.schema["signal"] == pl.Boolean:
        raise TypeError("signals['signal'] must have a numeric dtype")
    by_symbol: dict[str, list[tuple[datetime, datetime, float]]] = {}
    for symbol, observed_at, signal, profile_end in signals.select(
        "symbol", "ts", "signal", "profile_end"
    ).iter_rows():
        if (
            not isinstance(symbol, str)
            or not symbol
            or not isinstance(observed_at, datetime)
            or not isinstance(profile_end, datetime)
            or profile_end >= observed_at
            or isinstance(signal, bool)
            or not isinstance(signal, (int, float))
            or not isfinite(signal)
        ):
            continue
        by_symbol.setdefault(symbol, []).append((observed_at, profile_end, float(signal)))
    for values in by_symbol.values():
        values.sort()
    return by_symbol


def _latest_completed_signal(
    observations: list[tuple[datetime, datetime, float]], decision_ts: datetime
) -> float | None:
    latest: tuple[datetime, datetime, float] | None = None
    for observed_at, profile_end, signal in observations:
        if observed_at > decision_ts:
            break
        if profile_end < decision_ts:
            latest = observed_at, profile_end, signal
    return None if latest is None else latest[2]


def hvn_lvn_decisions(
    trades: pl.DataFrame,
    signals: pl.DataFrame | None,
    config: MmStrategyConfig,
    *,
    inventory: float = 0.0,
) -> pl.DataFrame:
    """Emit profile-conditioned decisions, falling back to baseline safely.

    Positive ``hvn_lvn_location`` means the fair price is closer to an LVN, so
    its clipped value in ``[0, 1]`` widens each side by ``max_extra_spread``.
    Only an observation available at the decision time and tied to a strictly
    completed profile may affect that decision.  All other rows use the
    baseline spread.
    """
    trades = _validate_trades(trades)
    if not isinstance(config, MmStrategyConfig):
        raise TypeError("config must be an MmStrategyConfig")
    observations = _usable_signals(signals)
    adjustment = _inventory_adjustment(config, inventory)
    rows: list[dict[str, object]] = []
    for symbol, ts in _decision_times(trades):
        signal = _latest_completed_signal(observations.get(symbol, []), ts)
        lvn_condition = 0.0 if signal is None else max(0.0, min(1.0, signal))
        bid, ask = _offsets(
            float(config.base_offset) + float(config.max_extra_spread) * lvn_condition,
            adjustment,
        )
        rows.append({"symbol": symbol, "ts": ts, "bid_offset": bid, "ask_offset": ask})
    return _frame(rows)


__all__ = [
    "MmStrategyConfig",
    "baseline_decisions",
    "hvn_lvn_decisions",
]
