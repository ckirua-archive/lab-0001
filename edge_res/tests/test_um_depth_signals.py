from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.um_depth_signals import build_um_depth_signals

UTC = timezone.utc
BASE = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
DEPTH_SCHEMA = {
    "symbol": pl.String,
    "ts": pl.Datetime("us", "UTC"),
    "percentage": pl.Float64,
    "depth": pl.Float64,
    "notional": pl.Float64,
}


def at(second: int) -> datetime:
    return BASE + timedelta(seconds=second)


def snapshots(
    rows: list[tuple[int, float, float, float, float]], *, symbol: str = "BTCUSDT"
) -> pl.DataFrame:
    """Build rows as (second, positive depth/notional, negative depth/notional)."""
    records: list[dict[str, object]] = []
    for second, positive_depth, positive_notional, negative_depth, negative_notional in rows:
        records.extend(
            [
                {
                    "symbol": symbol,
                    "ts": at(second),
                    "percentage": 1.0,
                    "depth": positive_depth,
                    "notional": positive_notional,
                },
                {
                    "symbol": symbol,
                    "ts": at(second),
                    "percentage": -1.0,
                    "depth": negative_depth,
                    "notional": negative_notional,
                },
            ]
        )
    return pl.DataFrame(records, schema=DEPTH_SCHEMA)


def test_paired_levels_produce_relative_liquidity_components() -> None:
    # Totals are 2, 4, and 6.  The third snapshot uses only the preceding
    # [2, 4] window: mean=3, population std=1, z-score=3.
    result = build_um_depth_signals(
        snapshots(
            [
                (0, 1.0, 10.0, 1.0, 20.0),
                (1, 3.0, 30.0, 1.0, 40.0),
                (2, 4.0, 50.0, 2.0, 70.0),
            ]
        ),
        shock_window=2,
    )

    assert result.columns[:3] == ["symbol", "ts", "signal"]
    row = result.row(0, named=True)
    assert row["symbol"] == "BTCUSDT"
    assert row["ts"] == at(2)
    assert (
        row["signal"],
        row["positive_depth"],
        row["negative_depth"],
        row["total_near_book_depth"],
        row["total_near_book_notional"],
        row["depth_imbalance"],
        row["depth_baseline_mean"],
        row["depth_baseline_std"],
        row["depth_shock_zscore"],
    ) == pytest.approx((1 / 3, 4.0, 2.0, 6.0, 120.0, 1 / 3, 3.0, 1.0, 3.0))


def test_incomplete_paired_levels_are_rejected() -> None:
    frame = snapshots([(0, 1.0, 1.0, 1.0, 1.0), (2, 3.0, 3.0, 1.0, 1.0), (3, 4.0, 4.0, 2.0, 2.0)])
    frame = frame.vstack(
        pl.DataFrame(
            [{"symbol": "BTCUSDT", "ts": at(1), "percentage": 1.0, "depth": 2.0, "notional": 2.0}],
            schema=DEPTH_SCHEMA,
        )
    )

    result = build_um_depth_signals(frame, shock_window=2)

    # The unmatched t=1 level neither yields an observation nor becomes part
    # of the fixed baseline window used at t=3.
    assert result.select("ts", "depth_baseline_mean", "depth_shock_zscore").rows() == [(at(3), 3.0, 3.0)]


def test_duplicate_requested_level_rejects_its_timestamp() -> None:
    frame = snapshots([(0, 1.0, 1.0, 1.0, 1.0), (1, 2.0, 2.0, 1.0, 1.0), (2, 3.0, 3.0, 1.0, 1.0), (3, 4.0, 4.0, 2.0, 2.0)])
    frame = frame.vstack(
        pl.DataFrame(
            [{"symbol": "BTCUSDT", "ts": at(1), "percentage": 1.0, "depth": 2.0, "notional": 2.0}],
            schema=DEPTH_SCHEMA,
        )
    )

    result = build_um_depth_signals(frame, shock_window=2)

    # t=1 has two positive rows, so t=3 uses valid t=0 and t=2 only.
    assert result.select("ts", "depth_baseline_mean", "depth_shock_zscore").rows() == [(at(3), 3.0, 3.0)]


def test_zero_total_depth_is_rejected() -> None:
    result = build_um_depth_signals(
        snapshots(
            [
                (0, 0.0, 0.0, 0.0, 0.0),
                (1, 1.0, 1.0, 1.0, 1.0),
                (2, 3.0, 3.0, 1.0, 1.0),
                (3, 4.0, 4.0, 2.0, 2.0),
            ]
        ),
        shock_window=2,
    )

    assert result.select("ts", "depth_baseline_mean", "depth_shock_zscore").rows() == [(at(3), 3.0, 3.0)]


def test_future_depth_rows_do_not_change_an_earlier_observation() -> None:
    base = snapshots(
        [
            (0, 1.0, 1.0, 1.0, 1.0),
            (1, 3.0, 3.0, 1.0, 1.0),
            (2, 4.0, 4.0, 2.0, 2.0),
        ]
    )
    with_future = base.vstack(snapshots([(3, 100.0, 100.0, 100.0, 100.0)]))

    earlier = build_um_depth_signals(base, shock_window=2).filter(pl.col("ts") == at(2))
    later = build_um_depth_signals(with_future, shock_window=2).filter(pl.col("ts") == at(2))

    assert later.select("signal", "depth_baseline_mean", "depth_baseline_std", "depth_shock_zscore").row(0) == pytest.approx(
        earlier.select("signal", "depth_baseline_mean", "depth_baseline_std", "depth_shock_zscore").row(0)
    )
