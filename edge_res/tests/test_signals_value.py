from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.signals_value import (
    build_composite_value_area_location,
    build_poc_participation_score,
    build_session_vwap_deviation,
)

UTC = timezone.utc
BASE = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)  # London session in January.
TRADE_SCHEMA = {
    "symbol": pl.String,
    "ts": pl.Datetime("us", "UTC"),
    "price": pl.Float64,
    "quantity": pl.Float64,
    "best_bid": pl.Float64,
    "best_ask": pl.Float64,
}
DECISION_SCHEMA = {"symbol": pl.String, "ts": pl.Datetime("us", "UTC")}
METRIC_SCHEMA = {
    "symbol": pl.String,
    "session_name": pl.String,
    "session_end": pl.Datetime("us", "UTC"),
    "val": pl.Float64,
    "vah": pl.Float64,
    "poc": pl.Float64,
    "total_volume": pl.Float64,
}


def at(seconds: int) -> datetime:
    return BASE + timedelta(seconds=seconds)


def trades(rows: list[tuple[datetime, float, float, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTC"] * len(rows),
            "ts": [row[0] for row in rows],
            "price": [row[1] for row in rows],
            "quantity": [row[2] for row in rows],
            "best_bid": [row[3] for row in rows],
            "best_ask": [row[4] for row in rows],
        },
        schema=TRADE_SCHEMA,
    )


def decisions(*seconds: int) -> pl.DataFrame:
    return pl.DataFrame({"symbol": ["BTC"] * len(seconds), "ts": [at(value) for value in seconds]}, schema=DECISION_SCHEMA)


def metrics(*, poc: float = 105.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTC"],
            "session_name": ["London"],
            "session_end": [at(-60)],
            "val": [90.0],
            "vah": [110.0],
            "poc": [poc],
            "total_volume": [20.0],
        },
        schema=METRIC_SCHEMA,
    )


def test_composite_value_area_uses_only_completed_sessions_and_asof_quote() -> None:
    # The quote one second before t is valid; the later, extreme quote must not leak in.
    frame = trades(
        [
            (at(59), 100.0, 1.0, 119.0, 121.0),
            (at(61), 999.0, 1.0, 998.0, 1000.0),
        ]
    )
    result = build_composite_value_area_location(frame, metrics(), decisions(60))

    assert result.select("signal", "direction", "midpoint", "valc", "vahc", "pocc").row(0) == pytest.approx(
        (2.0, -1, 120.0, 90.0, 110.0, 105.0)
    )


def test_poc_participation_score_has_exact_direction_and_preceding_20_bar_median() -> None:
    t = 21 * 60
    # Twenty preceding complete bars each have q60=10.  The current bar has
    # q60=21, including the valid quote trade at t-1; therefore x2=2*.6=1.2.
    rows = [(at((bar * 60) + 10), 100.0, 10.0, 99.0, 101.0) for bar in range(20)]
    rows.extend(
        [
            (at(t - 30), 100.0, 20.0, 99.0, 101.0),
            (at(t - 1), 100.0, 1.0, 99.0, 101.0),
            # This future trade would change both volume and quote if leaked.
            (at(t + 1), 1000.0, 1000.0, 999.0, 1001.0),
        ]
    )
    result = build_poc_participation_score(trades(rows), metrics(poc=100.1), decisions(t))

    assert result.select("signal", "direction", "q60", "q60_median", "participation_ratio", "poc_distance").row(0) == pytest.approx(
        (1.2, 1, 21.0, 10.0, 2.1, 0.001)
    )


def test_session_vwap_is_incremental_and_excludes_future_trade() -> None:
    t = 180
    frame = trades(
        [
            (at(10), 100.0, 1.0, 99.0, 101.0),
            (at(20), 110.0, 1.0, 99.0, 101.0),
            (at(t - 1), 110.0, 1.0, 111.0, 113.0),
            # A final-session calculation would be distorted by this future trade.
            (at(t + 1), 1000.0, 100.0, 999.0, 1001.0),
        ]
    )
    result = build_session_vwap_deviation(frame, decisions(t))

    # V=(1+1+1), VWAP=320/3, weighted population std=sqrt(200/9), M=112.
    row = result.select("signal", "direction", "session_volume", "vwap", "vwap_std", "vwap_deviation").row(0)
    assert row[0] == pytest.approx(abs((112.0 - (320.0 / 3.0)) / ((200.0 / 9.0) ** 0.5)))
    assert row[1] == -1
    assert row[2:] == pytest.approx((3.0, 320.0 / 3.0, (200.0 / 9.0) ** 0.5, (112.0 - (320.0 / 3.0)) / ((200.0 / 9.0) ** 0.5)))


def test_stale_or_tied_quotes_are_excluded() -> None:
    stale = trades([(at(57), 100.0, 1.0, 99.0, 101.0)])
    assert build_composite_value_area_location(stale, metrics(), decisions(60)).is_empty()

    tied = trades(
        [
            (at(59), 100.0, 1.0, 99.0, 101.0),
            (at(59), 100.0, 1.0, 99.5, 101.5),
        ]
    )
    assert build_composite_value_area_location(tied, metrics(), decisions(60)).is_empty()


def test_missing_required_columns_fail_instead_of_substituting() -> None:
    frame = trades([(at(59), 100.0, 1.0, 99.0, 101.0)]).drop("best_ask")
    with pytest.raises(ValueError, match="best_ask"):
        build_composite_value_area_location(frame, metrics(), decisions(60))

    with pytest.raises(ValueError, match="poc"):
        build_poc_participation_score(
            trades([(at(59), 100.0, 1.0, 99.0, 101.0)]),
            metrics().drop("poc"),
            decisions(60),
        )
