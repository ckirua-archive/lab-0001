"""Leakage-safe, non-quote UM profile features from materialized tables."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import math
from typing import Final

import polars as pl

_UTC: Final = pl.Datetime("us", time_zone="UTC")
_MINUTE: Final = timedelta(minutes=1)
UM_HVN_LVN_SIGNAL_SCHEMA: Final = {"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "profile_id": pl.String, "profile_start": _UTC, "profile_end": _UTC, "decision_price": pl.Float64, "hvn_price": pl.Float64, "lvn_price": pl.Float64, "volume_q25": pl.Float64, "volume_q75": pl.Float64, "profile_range": pl.Float64}
UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA: Final = {"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "flow_imbalance": pl.Float64, "log_return": pl.Float64, "flow_mean_20": pl.Float64, "flow_std_20": pl.Float64, "return_mean_20": pl.Float64, "return_std_20": pl.Float64}
UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA: Final = {"symbol": pl.String, "ts": _UTC, "signal": pl.Float64, "session_name": pl.String, "session_start": _UTC, "prior_session_end": _UTC, "prior_session_volume": pl.Float64, "prior_width": pl.Float64, "historical_median_width": pl.Float64}


def _require(frame: object, name: str, columns: set[str], times: set[str]) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {', '.join(sorted(missing))}")
    if frame.schema["symbol"] != pl.String:
        raise TypeError(f"{name}['symbol'] must have dtype String")
    for column in times:
        if frame.schema[column] != _UTC:
            raise ValueError(f"{name}[{column!r}] must be datetime64[us, UTC]")
    return frame


def _positive(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _nonnegative(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _empty(schema: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def _minute_prices(trades: pl.DataFrame) -> list[tuple[str, datetime, float]]:
    """Unique-last positive trade price in [t-60s,t), excluding latest ties."""
    grouped: dict[tuple[str, datetime], list[tuple[datetime, float]]] = defaultdict(list)
    for row in trades.select("symbol", "ts", "price").to_dicts():
        symbol, ts, price = row["symbol"], row["ts"], _positive(row["price"])
        if isinstance(symbol, str) and symbol and isinstance(ts, datetime) and price is not None:
            grouped[(symbol, ts.replace(second=0, microsecond=0) + _MINUTE)].append((ts, price))
    result = []
    for (symbol, end), values in grouped.items():
        latest = max(ts for ts, _ in values)
        prices = [price for ts, price in values if ts == latest]
        if len(prices) == 1:
            result.append((symbol, end, prices[0]))
    return sorted(result)


def build_um_hvn_lvn_location(profile_histogram: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Score the nearest HVN versus LVN from the unique last completed profile."""
    profiles = _require(profile_histogram, "profile_histogram", {"symbol", "profile_id", "profile_start", "profile_end", "price", "volume"}, {"profile_start", "profile_end"})
    trades = _require(trades, "trades", {"symbol", "ts", "price"}, {"ts"})
    levels: dict[tuple[str, str, datetime, datetime], list[tuple[float, float]]] = defaultdict(list)
    for row in profiles.select("symbol", "profile_id", "profile_start", "profile_end", "price", "volume").to_dicts():
        symbol, identifier, start, end = row["symbol"], row["profile_id"], row["profile_start"], row["profile_end"]
        price, volume = _positive(row["price"]), _positive(row["volume"])
        if isinstance(symbol, str) and symbol and isinstance(identifier, str) and identifier and isinstance(start, datetime) and isinstance(end, datetime) and price is not None and volume is not None:
            levels[(symbol, identifier, start, end)].append((price, volume))
    groups: dict[str, list[tuple[str, str, datetime, datetime]]] = defaultdict(list)
    for group in levels:
        groups[group[0]].append(group)
    output = []
    for symbol, ts, price in _minute_prices(trades):
        completed = [group for group in groups[symbol] if group[3] < ts]
        if not completed:
            continue
        latest_end = max(group[3] for group in completed)
        selected = [group for group in completed if group[3] == latest_end]
        if len(selected) != 1:
            continue
        group = selected[0]
        nodes = levels[group]
        node_prices, volumes = [node[0] for node in nodes], sorted(node[1] for node in nodes)
        profile_range = max(node_prices) - min(node_prices)
        if profile_range <= 0:
            continue
        q25, q75 = volumes[math.ceil(len(volumes) * .25) - 1], volumes[math.ceil(len(volumes) * .75) - 1]
        hvn = min((node_price for node_price, volume in nodes if volume >= q75), key=lambda node_price: (abs(price - node_price), node_price))
        lvn = min((node_price for node_price, volume in nodes if volume <= q25), key=lambda node_price: (abs(price - node_price), node_price))
        signal = (abs(price - hvn) - abs(price - lvn)) / profile_range
        if math.isfinite(signal):
            output.append({"symbol": symbol, "ts": ts, "signal": signal, "profile_id": group[1], "profile_start": group[2], "profile_end": group[3], "decision_price": price, "hvn_price": hvn, "lvn_price": lvn, "volume_q25": q25, "volume_q75": q75, "profile_range": profile_range})
    return _empty(UM_HVN_LVN_SIGNAL_SCHEMA) if not output else pl.DataFrame(output, schema=UM_HVN_LVN_SIGNAL_SCHEMA, strict=True).sort(["symbol", "ts"])


def build_um_cumulative_delta_divergence(footprint_levels: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Build CVD divergence from one-minute footprint levels and trade prices."""
    footprints = _require(footprint_levels, "footprint_levels", {"symbol", "bar_start", "bar_end", "price", "buy_volume", "sell_volume", "total_volume", "delta"}, {"bar_start", "bar_end"})
    trades = _require(trades, "trades", {"symbol", "ts", "price"}, {"ts"})
    bars: dict[tuple[str, datetime], list[tuple[float, float]]] = defaultdict(list)
    invalid: set[tuple[str, datetime]] = set()
    for row in footprints.select("symbol", "bar_start", "bar_end", "buy_volume", "sell_volume").to_dicts():
        symbol, start, end = row["symbol"], row["bar_start"], row["bar_end"]
        if not isinstance(symbol, str) or not symbol or not isinstance(start, datetime) or not isinstance(end, datetime):
            continue
        key = symbol, end
        buy, sell = _nonnegative(row["buy_volume"]), _nonnegative(row["sell_volume"])
        if end - start != _MINUTE or buy is None or sell is None:
            invalid.add(key)
        else:
            bars[key].append((buy, sell))
    prices = {(symbol, ts): price for symbol, ts, price in _minute_prices(trades)}
    values: dict[tuple[str, datetime], tuple[float, float]] = {}
    for (symbol, ts), nodes in bars.items():
        if (symbol, ts) in invalid or (symbol, ts) not in prices or (symbol, ts - _MINUTE) not in prices:
            continue
        buy, sell = sum(node[0] for node in nodes), sum(node[1] for node in nodes)
        if buy + sell <= 0:
            continue
        flow, ret = (buy - sell) / (buy + sell), math.log(prices[symbol, ts] / prices[symbol, ts - _MINUTE])
        if math.isfinite(flow) and math.isfinite(ret):
            values[symbol, ts] = flow, ret
    output = []
    for (symbol, ts), (flow, ret) in sorted(values.items()):
        history = [values.get((symbol, ts - _MINUTE * index)) for index in range(1, 21)]
        if any(value is None for value in history):
            continue
        prior = [value for value in history if value is not None]
        flows, returns = [value[0] for value in prior], [value[1] for value in prior]
        flow_mean, return_mean = sum(flows) / 20, sum(returns) / 20
        flow_std = math.sqrt(sum((value - flow_mean) ** 2 for value in flows) / 20)
        return_std = math.sqrt(sum((value - return_mean) ** 2 for value in returns) / 20)
        if flow_std <= 0 or return_std <= 0:
            continue
        signal = (flow - flow_mean) / flow_std - (ret - return_mean) / return_std
        if math.isfinite(signal):
            output.append({"symbol": symbol, "ts": ts, "signal": signal, "flow_imbalance": flow, "log_return": ret, "flow_mean_20": flow_mean, "flow_std_20": flow_std, "return_mean_20": return_mean, "return_std_20": return_std})
    return _empty(UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA) if not output else pl.DataFrame(output, schema=UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA, strict=True).sort(["symbol", "ts"])


def _width(val: object, vah: object, vwap: object) -> float | None:
    val, vah, vwap = _positive(val), _positive(vah), _positive(vwap)
    if val is None or vah is None or vwap is None or vah <= val:
        return None
    return (vah - val) / vwap


def build_um_value_area_width_regime(session_metrics: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Prior completed same-name width regime in the current session's first 30m."""
    metrics = _require(session_metrics, "session_metrics", {"symbol", "session_id", "session_name", "session_start", "session_end", "val", "vah", "vwap", "total_volume"}, {"session_start", "session_end"})
    trades = _require(trades, "trades", {"symbol", "ts", "price"}, {"ts"})
    rows = [row for row in metrics.select("symbol", "session_name", "session_start", "session_end", "val", "vah", "vwap", "total_volume").to_dicts() if isinstance(row["symbol"], str) and row["symbol"] and isinstance(row["session_name"], str) and row["session_name"] and isinstance(row["session_start"], datetime) and isinstance(row["session_end"], datetime) and row["session_end"] > row["session_start"]]
    by_name: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    schedules: dict[tuple[str, str, datetime], set[datetime]] = defaultdict(set)
    for row in rows:
        by_name[row["symbol"], row["session_name"]].append(row)
        schedules[row["symbol"], row["session_name"], row["session_start"]].add(row["session_end"])
    regimes = {}
    for (symbol, name, current_start), ends in schedules.items():
        if len(ends) != 1:
            continue
        candidates = [row for row in by_name[symbol, name] if row["session_end"] < current_start]
        if not candidates:
            continue
        latest_end = max(row["session_end"] for row in candidates)
        priors = [row for row in candidates if row["session_end"] == latest_end]
        if len(priors) != 1:
            continue
        prior = priors[0]
        prior_width, volume = _width(prior["val"], prior["vah"], prior["vwap"]), _positive(prior["total_volume"])
        history = [row for row in by_name[symbol, name] if row["session_end"] < latest_end]
        if prior_width is None or volume is None or len(history) < 20 or len({row["session_end"] for row in history}) != len(history):
            continue
        history.sort(key=lambda row: row["session_end"], reverse=True)
        widths = [_width(row["val"], row["vah"], row["vwap"]) for row in history[:20]]
        if any(width is None or not math.isfinite(width) or width <= 0 for width in widths):
            continue
        ordered = sorted(widths)
        median = (ordered[9] + ordered[10]) / 2
        signal = math.log(prior_width / median)
        if math.isfinite(signal):
            regimes[symbol, name, current_start] = {"signal": signal, "prior_session_end": latest_end, "prior_session_volume": volume, "prior_width": prior_width, "historical_median_width": median}
    output = []
    for symbol, ts, _ in _minute_prices(trades):
        for (regime_symbol, name, start), components in regimes.items():
            if symbol == regime_symbol and start <= ts < start + timedelta(minutes=30):
                output.append({"symbol": symbol, "ts": ts, "session_name": name, "session_start": start, **components})
    return _empty(UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA) if not output else pl.DataFrame(output, schema=UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA, strict=True).sort(["symbol", "ts"])


__all__ = ["UM_HVN_LVN_SIGNAL_SCHEMA", "UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA", "UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA", "build_um_hvn_lvn_location", "build_um_cumulative_delta_divergence", "build_um_value_area_width_regime"]
