from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import log, sqrt

import polars as pl
import pytest

from edge_res.um_targets import build_forward_realized_volatility

UTC = timezone.utc
BASE = datetime(2026, 3, 9, 12, 0, tzinfo=UTC)
TRADE_SCHEMA = {"symbol": pl.String, "ts": pl.Datetime("us", "UTC"), "price": pl.Float64}
DECISION_SCHEMA = {"symbol": pl.String, "ts": pl.Datetime("us", "UTC")}


def at(seconds: int) -> datetime:
    return BASE + timedelta(seconds=seconds)


def trades(rows: list[tuple[str, int, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": [symbol for symbol, _, _ in rows], "ts": [at(second) for _, second, _ in rows], "price": [price for _, _, price in rows]},
        schema=TRADE_SCHEMA,
    )


def decisions(*seconds: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": ["BTCUSDT"] * len(seconds), "ts": [at(second) for second in seconds]},
        schema=DECISION_SCHEMA,
    )


def test_forward_realized_volatility_has_exact_trade_price_math() -> None:
    result = build_forward_realized_volatility(
        trades([("BTCUSDT", 1, 100.0), ("BTCUSDT", 20, 110.0), ("BTCUSDT", 60, 99.0)]),
        decisions(0),
        min_returns=2,
    )

    assert result.row(0) == (
        "BTCUSDT",
        at(0),
        pytest.approx(sqrt(log(110.0 / 100.0) ** 2 + log(99.0 / 110.0) ** 2)),
    )


def test_forward_window_excludes_decision_boundary_and_includes_horizon_boundary() -> None:
    result = build_forward_realized_volatility(
        trades(
            [
                ("BTCUSDT", -1, 1.0),
                ("BTCUSDT", 0, 2.0),
                ("BTCUSDT", 1, 100.0),
                ("BTCUSDT", 60, 110.0),
            ]
        ),
        decisions(0),
    )

    assert result["target"].item() == pytest.approx(abs(log(110.0 / 100.0)))


def test_missing_future_path_excludes_observation() -> None:
    result = build_forward_realized_volatility(
        trades([("BTCUSDT", 1, 100.0)]),
        decisions(0),
    )

    assert result.is_empty()


@pytest.mark.parametrize("invalid_price", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_prices_in_the_forward_path_exclude_observation(invalid_price: float | None) -> None:
    result = build_forward_realized_volatility(
        trades([("BTCUSDT", 1, 100.0), ("BTCUSDT", 20, invalid_price), ("BTCUSDT", 60, 110.0)]),
        decisions(0),
    )

    assert result.is_empty()


def test_prices_after_the_horizon_cannot_leak_into_target() -> None:
    decision_frame = decisions(0)
    observed = trades([("BTCUSDT", 1, 100.0), ("BTCUSDT", 20, 110.0), ("BTCUSDT", 60, 99.0)])
    with_later_prices = trades(
        [
            ("BTCUSDT", 1, 100.0),
            ("BTCUSDT", 20, 110.0),
            ("BTCUSDT", 60, 99.0),
            ("BTCUSDT", 61, 1_000_000.0),
            ("BTCUSDT", 120, 0.01),
        ]
    )

    baseline = build_forward_realized_volatility(observed, decision_frame, min_returns=2)
    result = build_forward_realized_volatility(with_later_prices, decision_frame, min_returns=2)

    assert result.rows() == pytest.approx(baseline.rows())
