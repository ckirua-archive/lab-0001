from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.um_liquidation_signals import (
    LIQUIDATION_CLUSTER_REVERSION_SCHEMA,
    build_liquidation_cluster_reversion,
)

UTC = timezone.utc


def _liquidations(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String,
            "ts": pl.Datetime("us", time_zone="UTC"),
            "side": pl.String,
            "price": pl.Float64,
            "quantity": pl.Float64,
        },
        strict=True,
    )


def _row(ts: datetime, side: str, *, price: float = 100.0, quantity: float = 1.0) -> dict[str, object]:
    return {"symbol": "BTCUSDT", "ts": ts, "side": side, "price": price, "quantity": quantity}


def test_cluster_score_is_a_signed_reversion_of_liquidation_flow() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)

    result = build_liquidation_cluster_reversion(
        _liquidations(
            [
                _row(start, "SELL", quantity=2.0),
                _row(start + timedelta(seconds=30), "BUY", quantity=1.0),
                _row(start + timedelta(seconds=31), "BUY", price=float("nan")),
            ]
        ),
        window=timedelta(minutes=1),
    )

    latest = result.filter(pl.col("ts") == start + timedelta(seconds=30)).row(named=True)
    assert latest["signed_notional_imbalance"] == pytest.approx(-100.0)
    assert latest["total_notional"] == pytest.approx(300.0)
    assert latest["cluster_score"] == pytest.approx(1 / 3)


def test_window_includes_its_start_boundary_and_excludes_older_rows() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    boundary = start + timedelta(minutes=1)
    after_boundary = boundary + timedelta(microseconds=1)

    result = build_liquidation_cluster_reversion(
        _liquidations(
            [
                _row(start, "SELL"),
                _row(boundary, "BUY", quantity=2.0),
                _row(after_boundary, "BUY", quantity=3.0),
            ]
        ),
        window=timedelta(minutes=1),
    )

    at_boundary = result.filter(pl.col("ts") == boundary).row(named=True)
    after = result.filter(pl.col("ts") == after_boundary).row(named=True)
    assert (at_boundary["signed_notional_imbalance"], at_boundary["total_notional"]) == pytest.approx((100.0, 300.0))
    assert (after["signed_notional_imbalance"], after["total_notional"]) == pytest.approx((500.0, 500.0))


def test_missing_or_unsupported_archive_schema_returns_typed_empty() -> None:
    raw_archive_variant = pl.DataFrame(
        {
            "time": ["1704067200000"],
            "side": ["SELL"],
            "price": ["100.0"],
            "original_quantity": ["1.0"],
        }
    )

    result = build_liquidation_cluster_reversion(raw_archive_variant)

    assert result.is_empty()
    assert result.schema == LIQUIDATION_CLUSTER_REVERSION_SCHEMA


def test_future_liquidations_do_not_change_an_earlier_observation() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    current = _row(start, "SELL", quantity=2.0)
    future = _row(start + timedelta(seconds=1), "BUY", quantity=1_000.0)

    without_future = build_liquidation_cluster_reversion(_liquidations([current]))
    with_future = build_liquidation_cluster_reversion(_liquidations([current, future]))

    before = without_future.row(named=True)
    after = with_future.filter(pl.col("ts") == start).row(named=True)
    assert after == before
