from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import log, sqrt

import polars as pl
import pytest

from edge_res.signals_structure import (
    build_cross_session_gap_overlap,
    build_cumulative_delta_divergence,
    build_hvn_lvn_location,
    build_value_area_width_regime,
)

UTC = timezone.utc


def stamp(minutes: int, seconds: int = 0) -> datetime:
    return datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=minutes, seconds=seconds)


def trades(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows).cast(
        {"symbol": pl.String, "ts": pl.Datetime("us", time_zone="UTC"), "price": pl.Float64},
        strict=False,
    )


def test_hvn_lvn_excludes_single_price_profile_and_selects_latest_completed_profile() -> None:
    histogram = pl.DataFrame(
        {
            "symbol": ["BTC", "BTC", "BTC", "BTC", "BTC", "BTC"],
            "profile_id": ["old", "old", "old", "latest", "latest", "latest"],
            "profile_start": [stamp(0)] * 3 + [stamp(2)] * 3,
            "profile_end": [stamp(1)] * 3 + [stamp(3)] * 3,
            "price": [90.0, 100.0, 110.0, 100.0, 105.0, 110.0],
            "volume": [1.0, 2.0, 3.0, 1.0, 5.0, 2.0],
        }
    ).cast({"profile_start": pl.Datetime("us", time_zone="UTC"), "profile_end": pl.Datetime("us", time_zone="UTC")})
    data = trades([{"symbol": "BTC", "ts": stamp(3, 30), "price": 101.0}])

    result = build_hvn_lvn_location(histogram, data)

    assert result.to_dicts() == [{"symbol": "BTC", "ts": stamp(4), "signal": pytest.approx(0.3)}]
    single_price = histogram.filter(pl.col("profile_id") == "latest").with_columns(pl.lit(105.0).alias("price"))
    assert build_hvn_lvn_location(single_price, data).is_empty()


def test_cross_session_gap_is_timed_from_supplied_session_start_and_never_uses_current_metric() -> None:
    state = pl.DataFrame({"symbol": ["BTC"], "session_name": ["Asia"], "session_start": [stamp(10)]}).cast({"session_start": pl.Datetime("us", time_zone="UTC")})
    metrics = pl.DataFrame(
        {"symbol": ["BTC", "BTC"], "session_name": ["Asia", "Asia"], "session_end": [stamp(9), stamp(20)], "val": [95.0, 1.0], "vah": [105.0, 999.0]}
    ).cast({"session_end": pl.Datetime("us", time_zone="UTC")})
    data = trades(
        [
            {"symbol": "BTC", "ts": stamp(9, 59), "price": 110.0, "best_bid": 109.0, "best_ask": 111.0},
            {"symbol": "BTC", "ts": stamp(10), "price": 106.0, "best_bid": None, "best_ask": None},
            {"symbol": "BTC", "ts": stamp(14, 59), "price": 104.0, "best_bid": None, "best_ask": None},
        ]
    )

    result = build_cross_session_gap_overlap(metrics, data, state)

    assert result.to_dicts() == [{"symbol": "BTC", "ts": stamp(15), "signal": pytest.approx(0.25), "direction": -1, "overlap": pytest.approx(0.5)}]


def test_delta_divergence_uses_classified_volume_and_exact_exchange_flag_share() -> None:
    raw_rows: list[dict[str, object]] = []
    classified_rows: list[dict[str, object]] = []
    fs: list[float] = []
    returns: list[float] = []
    prices: list[float] = []
    for minute in range(22):
        price = 100.0 + minute * minute
        prices.append(price)
        buy = 3.0 if minute % 2 == 0 else 1.0
        sell = 4.0 - buy
        fs.append((buy - sell) / 4.0)
        if minute:
            returns.append(log(price / prices[minute - 1]))
        buy_row = {"symbol": "BTC", "ts": stamp(minute, 10), "price": price, "quantity": buy, "aggressor_side": "buy", "classification_source": "exchange_flag"}
        sell_row = {"symbol": "BTC", "ts": stamp(minute, 20), "price": price, "quantity": sell, "aggressor_side": "sell", "classification_source": "tick"}
        raw_rows.extend([buy_row, sell_row])
        classified_rows.extend([buy_row, sell_row])
    raw = trades(raw_rows)
    classified = pl.DataFrame(classified_rows).cast({"ts": pl.Datetime("us", time_zone="UTC")})

    result = build_cumulative_delta_divergence(classified, raw)

    row = result.filter(pl.col("ts") == stamp(22)).row(0, named=True)
    history_f = fs[1:21]
    history_r = returns[:20]
    mean_f = sum(history_f) / 20
    mean_r = sum(history_r) / 20
    sd_f = sqrt(sum((value - mean_f) ** 2 for value in history_f) / 20)
    sd_r = sqrt(sum((value - mean_r) ** 2 for value in history_r) / 20)
    expected = (fs[21] - mean_f) / sd_f - (returns[20] - mean_r) / sd_r
    assert row["signal"] == pytest.approx(expected)
    assert row["exchange_flag_share"] == pytest.approx(0.25)


def test_width_regime_requires_exact_history_and_ignores_future_session_metrics() -> None:
    session_rows: list[dict[str, object]] = []
    for index in range(21):
        width = 10.0 + index
        session_rows.append({"symbol": "BTC", "session_name": "Asia", "session_end": stamp(index * 60 + 30), "val": 100.0 - width / 2, "vah": 100.0 + width / 2, "vwap": 100.0, "total_volume": 1000.0 + index})
    session_rows.append({"symbol": "BTC", "session_name": "Asia", "session_end": stamp(24 * 60), "val": 1.0, "vah": 999.0, "vwap": 1.0, "total_volume": 1.0})
    metrics = pl.DataFrame(session_rows).cast({"session_end": pl.Datetime("us", time_zone="UTC")})
    current_start = stamp(22 * 60)
    state = pl.DataFrame({"symbol": ["BTC"], "ts": [current_start + timedelta(minutes=1)], "session_name": ["Asia"], "session_start": [current_start]}).cast({"ts": pl.Datetime("us", time_zone="UTC"), "session_start": pl.Datetime("us", time_zone="UTC")})
    raw = trades([{"symbol": "BTC", "ts": current_start + timedelta(seconds=30), "price": 100.0}])

    result = build_value_area_width_regime(metrics, raw, state)

    expected = log((30.0 / 100.0) / (19.5 / 100.0))
    assert result.to_dicts() == [{"symbol": "BTC", "ts": current_start + timedelta(minutes=1), "signal": pytest.approx(expected), "prior_session_volume": 1020.0}]
    assert build_value_area_width_regime(metrics.filter(pl.col("total_volume") != 1000.0), raw, state).is_empty()


@pytest.mark.parametrize(
    ("builder", "args"),
    [
        (build_hvn_lvn_location, (pl.DataFrame(), pl.DataFrame())),
        (build_cross_session_gap_overlap, (pl.DataFrame(), pl.DataFrame(), pl.DataFrame())),
        (build_cumulative_delta_divergence, (pl.DataFrame(), pl.DataFrame())),
        (build_value_area_width_regime, (pl.DataFrame(), pl.DataFrame(), pl.DataFrame())),
    ],
)
def test_structural_builders_reject_missing_columns(builder: object, args: tuple[pl.DataFrame, ...]) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        builder(*args)  # type: ignore[operator]
