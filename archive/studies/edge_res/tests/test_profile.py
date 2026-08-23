from datetime import datetime, timedelta, timezone
from math import sqrt

import polars as pl
import pytest

from edge_res.profile import (
    profile_histogram_from_footprint,
    profile_histogram_from_trades,
    session_metrics_from_trades,
)

UTC = timezone.utc
START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(hours=1)


def _classified_trades(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))


def test_profile_poc_and_value_area_use_declared_tie_breaks() -> None:
    trades = _classified_trades(
        [
            {"symbol": "BTC", "ts": START, "price": 99.0, "quantity": 3.0, "aggressor_side": "sell"},
            {"symbol": "BTC", "ts": START, "price": 100.0, "quantity": 5.0, "aggressor_side": "buy"},
            {"symbol": "BTC", "ts": START, "price": 101.0, "quantity": 5.0, "aggressor_side": "buy"},
            {"symbol": "BTC", "ts": START, "price": 102.0, "quantity": 3.0, "aggressor_side": "sell"},
        ]
    )

    metrics = session_metrics_from_trades(
        trades,
        symbol="BTC",
        session_id="test:2025-01-01T00:00:00+00:00",
        session_name="test",
        session_start=START,
        session_end=END,
        value_area_fraction=0.70,
    ).row(0, named=True)

    # Equal maximum volume selects the lower price POC.  After 101 is selected
    # for its greater volume, 99 and 102 tie and expansion selects lower 99.
    assert metrics["poc"] == 100.0
    assert metrics["val"] == 99.0
    assert metrics["vah"] == 101.0
    assert metrics["total_volume"] == 16.0


def test_vwap_bands_are_volume_weighted() -> None:
    trades = _classified_trades(
        [
            {"symbol": "BTC", "ts": START, "price": 100.0, "quantity": 1.0, "aggressor_side": "buy"},
            {"symbol": "BTC", "ts": START, "price": 110.0, "quantity": 3.0, "aggressor_side": "sell"},
        ]
    )

    metrics = session_metrics_from_trades(
        trades,
        symbol="BTC",
        session_id="test:2025-01-01T00:00:00+00:00",
        session_name="test",
        session_start=START,
        session_end=END,
    ).row(0, named=True)

    expected_std = sqrt(18.75)
    assert metrics["vwap"] == pytest.approx(107.5)
    assert metrics["vwap_std"] == pytest.approx(expected_std)
    assert metrics["vwap_upper_1"] == pytest.approx(107.5 + expected_std)
    assert metrics["vwap_lower_1"] == pytest.approx(107.5 - expected_std)


def test_delta_and_half_open_histogram_window() -> None:
    trades = _classified_trades(
        [
            {"symbol": "BTC", "ts": START, "price": 100.0, "quantity": 4.0, "aggressor_side": "buy"},
            {"symbol": "BTC", "ts": START + timedelta(minutes=1), "price": 101.0, "quantity": 1.0, "aggressor_side": "sell"},
            {"symbol": "BTC", "ts": END, "price": 102.0, "quantity": 9.0, "aggressor_side": "buy"},
        ]
    )

    histogram = profile_histogram_from_trades(
        trades,
        symbol="BTC",
        profile_id="arbitrary-window",
        profile_start=START,
        profile_end=END,
    )
    metrics = session_metrics_from_trades(
        trades,
        symbol="BTC",
        session_id="test:2025-01-01T00:00:00+00:00",
        session_name="test",
        session_start=START,
        session_end=END,
    ).row(0, named=True)

    assert histogram.columns == ["symbol", "profile_id", "profile_start", "profile_end", "price", "volume"]
    assert histogram.select("price", "volume").rows() == [(100.0, 4.0), (101.0, 1.0)]
    assert metrics["session_delta"] == 3.0


def test_footprint_profile_uses_complete_bars_with_spec_schema() -> None:
    levels = pl.DataFrame(
        {
            "symbol": ["BTC", "BTC", "BTC"],
            "bar_start": [START, START, END],
            "bar_end": [START + timedelta(minutes=1), START + timedelta(minutes=1), END + timedelta(minutes=1)],
            "price": [100.0, 101.0, 102.0],
            "buy_volume": [2.0, 1.0, 4.0],
            "sell_volume": [1.0, 2.0, 1.0],
            "total_volume": [3.0, 3.0, 5.0],
            "delta": [1.0, -1.0, 3.0],
        }
    ).with_columns(
        pl.col("bar_start").cast(pl.Datetime("us", "UTC")),
        pl.col("bar_end").cast(pl.Datetime("us", "UTC")),
    )

    histogram = profile_histogram_from_footprint(
        levels,
        symbol="BTC",
        profile_id="bars",
        profile_start=START,
        profile_end=END,
    )

    assert histogram.schema == {
        "symbol": pl.String,
        "profile_id": pl.String,
        "profile_start": pl.Datetime("us", "UTC"),
        "profile_end": pl.Datetime("us", "UTC"),
        "price": pl.Float64,
        "volume": pl.Float64,
    }
    assert histogram.select("price", "volume").rows() == [(100.0, 3.0), (101.0, 3.0)]
