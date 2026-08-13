from datetime import datetime, timedelta, timezone

import polars as pl

from edge_res.materialize import materialize_profiles, materialize_profiles_from_storage
from edge_res.storage import RAW_TRADE_SCHEMA, write_raw_trades

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")
START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(minutes=3)

CLASSIFIED_COLUMNS = [
    "symbol",
    "trade_id",
    "ts",
    "price",
    "quantity",
    "is_buyer_maker",
    "best_bid",
    "best_ask",
    "aggressor_side",
    "classification_source",
]
FOOTPRINT_COLUMNS = [
    "symbol",
    "bar_start",
    "bar_end",
    "price",
    "buy_volume",
    "sell_volume",
    "total_volume",
    "delta",
]
SESSION_METRICS_COLUMNS = [
    "symbol",
    "session_id",
    "session_name",
    "session_start",
    "session_end",
    "poc",
    "vah",
    "val",
    "total_volume",
    "session_delta",
    "vwap",
    "vwap_std",
    "vwap_upper_1",
    "vwap_lower_1",
]
HISTOGRAM_COLUMNS = [
    "symbol",
    "profile_id",
    "profile_start",
    "profile_end",
    "price",
    "volume",
]


def _calendar() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session_name": ["first", "second", "partial"],
            "session_start": [START, START + timedelta(minutes=1), START + timedelta(minutes=2)],
            "session_end": [
                START + timedelta(minutes=1),
                START + timedelta(minutes=2),
                START + timedelta(minutes=4),
            ],
        },
        schema={
            "session_name": pl.String,
            "session_start": UTC_DATETIME,
            "session_end": UTC_DATETIME,
        },
    )


def _trades() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * 5,
            "trade_id": [1, 2, 3, 4, 5],
            "ts": [
                START,
                START + timedelta(seconds=30),
                START + timedelta(minutes=1),
                START + timedelta(minutes=1, seconds=45),
                START + timedelta(minutes=2),
            ],
            "price": [100.0, 101.0, 200.0, 200.0, 999.0],
            "quantity": [2.0, 3.0, 4.0, 1.0, 10.0],
            "is_buyer_maker": [False, True, False, True, False],
            "best_bid": [None] * 5,
            "best_ask": [None] * 5,
        },
        schema=RAW_TRADE_SCHEMA,
    )


def test_materialize_profiles_uses_complete_calendar_sessions_without_leakage() -> None:
    result = materialize_profiles(
        _trades(),
        symbol="BTCUSDT",
        start=START,
        end=END,
        session_calendar=_calendar(),
    )

    assert result.classified_trades.columns == CLASSIFIED_COLUMNS
    assert result.footprint_levels.columns == FOOTPRINT_COLUMNS
    assert result.session_metrics.columns == SESSION_METRICS_COLUMNS
    assert result.profile_histogram.columns == HISTOGRAM_COLUMNS

    metrics = result.session_metrics.select(
        "session_name", "total_volume", "session_delta", "poc"
    ).rows()
    assert metrics == [("first", 5.0, -1.0, 101.0), ("second", 5.0, 3.0, 200.0)]

    first_id = "first:2025-01-01T00:00:00+00:00"
    second_id = "second:2025-01-01T00:01:00+00:00"
    assert result.profile_histogram.select("profile_id", "price", "volume").rows() == [
        (first_id, 100.0, 2.0),
        (first_id, 101.0, 3.0),
        (second_id, 200.0, 5.0),
    ]
    assert result.footprint_levels.select("bar_start", "price", "total_volume").rows() == [
        (START, 100.0, 2.0),
        (START, 101.0, 3.0),
        (START + timedelta(minutes=1), 200.0, 5.0),
        (START + timedelta(minutes=2), 999.0, 10.0),
    ]


def test_materialize_profiles_from_storage_and_empty_input_preserve_frozen_schemas(tmp_path) -> None:
    write_raw_trades(tmp_path, _trades())
    result = materialize_profiles_from_storage(
        tmp_path,
        symbol="BTCUSDT",
        start=START,
        end=END,
        session_calendar=_calendar(),
    )
    assert result.classified_trades.height == 5

    empty = materialize_profiles(
        pl.DataFrame(schema=RAW_TRADE_SCHEMA),
        symbol="BTCUSDT",
        start=START,
        end=END,
        session_calendar=_calendar(),
    )
    assert empty.classified_trades.schema == {
        **RAW_TRADE_SCHEMA,
        "aggressor_side": pl.String,
        "classification_source": pl.String,
    }
    assert empty.footprint_levels.schema == {
        "symbol": pl.String,
        "bar_start": UTC_DATETIME,
        "bar_end": UTC_DATETIME,
        "price": pl.Float64,
        "buy_volume": pl.Float64,
        "sell_volume": pl.Float64,
        "total_volume": pl.Float64,
        "delta": pl.Float64,
    }
    assert empty.session_metrics.height == 2
    assert empty.profile_histogram.schema == {
        "symbol": pl.String,
        "profile_id": pl.String,
        "profile_start": UTC_DATETIME,
        "profile_end": UTC_DATETIME,
        "price": pl.Float64,
        "volume": pl.Float64,
    }
