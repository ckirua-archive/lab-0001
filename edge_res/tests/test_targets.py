from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import log

import polars as pl
import pytest

from edge_res.targets import build_forward_midpoint_log_return

UTC = timezone.utc
BASE = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
TRADE_SCHEMA = {
    "symbol": pl.String,
    "ts": pl.Datetime("us", "UTC"),
    "best_bid": pl.Float64,
    "best_ask": pl.Float64,
}
DECISION_SCHEMA = {"symbol": pl.String, "ts": pl.Datetime("us", "UTC")}


def at(seconds: int) -> datetime:
    return BASE + timedelta(seconds=seconds)


def quote_trades(rows: list[tuple[str, int, float | None, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [symbol for symbol, _, _, _ in rows],
            "ts": [at(seconds) for _, seconds, _, _ in rows],
            "best_bid": [bid for _, _, bid, _ in rows],
            "best_ask": [ask for _, _, _, ask in rows],
        },
        schema=TRADE_SCHEMA,
    )


def decisions(*symbols: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": list(symbols), "ts": [at(60)] * len(symbols)}, schema=DECISION_SCHEMA
    )


def test_forward_midpoint_log_return_uses_fresh_unique_quotes() -> None:
    frame = quote_trades(
        [
            ("BTCUSDT", 58, 99.0, 101.0),
            ("BTCUSDT", 118, 109.0, 111.0),
        ]
    )

    result = build_forward_midpoint_log_return(frame, decisions("BTCUSDT"))

    assert result.schema == {"symbol": pl.String, "ts": pl.Datetime("us", "UTC"), "target": pl.Float64}
    assert result.row(0) == ("BTCUSDT", at(60), pytest.approx(log(110.0 / 100.0)))


def test_stale_missing_and_invalid_quotes_are_excluded() -> None:
    frame = quote_trades(
        [
            # Current quote is three seconds old.
            ("stale-current", 57, 99.0, 101.0),
            ("stale-current", 118, 109.0, 111.0),
            # Forward quote is three seconds old.
            ("stale-forward", 59, 99.0, 101.0),
            ("stale-forward", 117, 109.0, 111.0),
            # The only current quote has an invalid spread.
            ("invalid", 59, 101.0, 100.0),
            ("invalid", 118, 109.0, 111.0),
            # A fresh current quote cannot manufacture a missing forward quote.
            ("missing-forward", 59, 99.0, 101.0),
        ]
    )

    result = build_forward_midpoint_log_return(
        frame, decisions("stale-current", "stale-forward", "invalid", "missing-forward")
    )

    assert result.is_empty()


def test_latest_tied_quote_excludes_observation_without_falling_back() -> None:
    frame = quote_trades(
        [
            ("BTCUSDT", 58, 99.0, 101.0),
            ("BTCUSDT", 59, 99.0, 101.0),
            ("BTCUSDT", 59, 99.5, 101.5),
            ("BTCUSDT", 119, 109.0, 111.0),
        ]
    )

    assert build_forward_midpoint_log_return(frame, decisions("BTCUSDT")).is_empty()


def test_decision_midpoint_never_uses_a_future_quote() -> None:
    frame = quote_trades(
        [
            ("BTCUSDT", 59, 99.0, 101.0),
            # This is available only at t, so it cannot determine M(t).
            ("BTCUSDT", 60, 999.0, 1001.0),
            ("BTCUSDT", 119, 109.0, 111.0),
        ]
    )

    result = build_forward_midpoint_log_return(frame, decisions("BTCUSDT"))

    assert result["target"].item() == pytest.approx(log(110.0 / 100.0))


def test_null_binance_aggregate_trade_quotes_produce_no_target_observations() -> None:
    frame = quote_trades(
        [
            ("BTCUSDT", 10, None, None),
            ("BTCUSDT", 70, None, None),
        ]
    )

    assert build_forward_midpoint_log_return(frame).is_empty()
