from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.um_profile_signals import (
    UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA,
    UM_HVN_LVN_SIGNAL_SCHEMA,
    UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA,
    build_um_cumulative_delta_divergence,
    build_um_hvn_lvn_location,
    build_um_value_area_width_regime,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 1, tzinfo=UTC)
DT = pl.Datetime("us", time_zone="UTC")


def trade_rows(minutes: range, *, price_offset: float = 100.0) -> pl.DataFrame:
    return pl.DataFrame(
        [{"symbol": "BTCUSDT", "ts": BASE + timedelta(minutes=minute + 1, seconds=-1), "price": price_offset + minute}
         for minute in minutes],
        schema={"symbol": pl.String, "ts": DT, "price": pl.Float64},
    )


def profiles(*, tied: bool = False, future: bool = False) -> pl.DataFrame:
    end = BASE + timedelta(minutes=2 if future else 1)
    identifiers = ["p1", "p2"] if tied else ["p1"]
    rows = []
    for identifier in identifiers:
        rows.extend({"symbol": "BTCUSDT", "profile_id": identifier, "profile_start": BASE - timedelta(minutes=1), "profile_end": end, "price": price, "volume": volume} for price, volume in [(90.0, 1.0), (100.0, 2.0), (110.0, 4.0), (120.0, 8.0)])
    return pl.DataFrame(rows, schema={"symbol": pl.String, "profile_id": pl.String, "profile_start": DT, "profile_end": DT, "price": pl.Float64, "volume": pl.Float64})


def test_hvn_lvn_uses_only_completed_unique_profile_and_lower_price_tie() -> None:
    trades = trade_rows(range(2), price_offset=114.0)
    baseline = build_um_hvn_lvn_location(profiles(), trades)
    with_future = build_um_hvn_lvn_location(pl.concat([profiles(), profiles(future=True)]), trades)
    assert baseline.filter(pl.col("ts") == BASE + timedelta(minutes=2)).to_dicts() == with_future.filter(pl.col("ts") == BASE + timedelta(minutes=2)).to_dicts()
    row = baseline.filter(pl.col("ts") == BASE + timedelta(minutes=2)).row(0, named=True)
    assert row["hvn_price"] == 110.0  # 110/120 are tied in distance; choose the lower price.
    assert row["lvn_price"] == 90.0
    assert build_um_hvn_lvn_location(profiles(tied=True), trades).is_empty()


def test_cumulative_delta_schema_and_requires_exact_prior_bars() -> None:
    bars = []
    for minute in range(22):
        bars.append({"symbol": "BTCUSDT", "bar_start": BASE + timedelta(minutes=minute), "bar_end": BASE + timedelta(minutes=minute + 1), "price": 100.0, "buy_volume": float(minute % 5 + 1), "sell_volume": float((minute * 2) % 5 + 1), "total_volume": 4.0, "delta": 0.0})
    footprint = pl.DataFrame(bars, schema={"symbol": pl.String, "bar_start": DT, "bar_end": DT, "price": pl.Float64, "buy_volume": pl.Float64, "sell_volume": pl.Float64, "total_volume": pl.Float64, "delta": pl.Float64})
    trades = trade_rows(range(-1, 22))
    result = build_um_cumulative_delta_divergence(footprint, trades)
    assert result.schema == UM_CUMULATIVE_DELTA_SIGNAL_SCHEMA
    assert result.height == 2
    assert build_um_cumulative_delta_divergence(footprint.filter(pl.col("bar_end") != BASE + timedelta(minutes=5)), trades).is_empty()


def metrics() -> pl.DataFrame:
    rows = []
    for index in range(23):
        start = BASE + timedelta(days=index)
        rows.append({"symbol": "BTCUSDT", "session_id": str(index), "session_name": "asia", "session_start": start, "session_end": start + timedelta(hours=1), "val": 90.0, "vah": 110.0 + index, "vwap": 100.0, "total_volume": 1000.0 + index})
    return pl.DataFrame(rows, schema={"symbol": pl.String, "session_id": pl.String, "session_name": pl.String, "session_start": DT, "session_end": DT, "val": pl.Float64, "vah": pl.Float64, "vwap": pl.Float64, "total_volume": pl.Float64})


def test_width_regime_uses_prior_completed_session_only_and_schema() -> None:
    data = metrics()
    current_start = BASE + timedelta(days=22)
    trades = pl.DataFrame([{"symbol": "BTCUSDT", "ts": current_start + timedelta(seconds=59), "price": 100.0}], schema={"symbol": pl.String, "ts": DT, "price": pl.Float64})
    baseline = build_um_value_area_width_regime(data, trades)
    altered_current = data.with_columns(pl.when(pl.col("session_start") == current_start).then(9999.0).otherwise(pl.col("vah")).alias("vah"))
    assert baseline.schema == UM_VALUE_AREA_WIDTH_SIGNAL_SCHEMA
    assert baseline.to_dicts() == build_um_value_area_width_regime(altered_current, trades).to_dicts()
    duplicate_prior = pl.concat([data, data.filter(pl.col("session_id") == "21")])
    assert build_um_value_area_width_regime(duplicate_prior, trades).is_empty()
