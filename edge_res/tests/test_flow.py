from datetime import datetime, timedelta, timezone

import polars as pl
from polars.testing import assert_frame_equal

from edge_res.flow import aggregate_footprint_levels, classify_trades


UTC = timezone.utc


def test_classification_precedence_and_symbol_local_tick_fallback() -> None:
    trades = pl.DataFrame(
        {
            "symbol": ["BTC", "BTC", "BTC", "BTC", "BTC", "BTC", "ETH"],
            "trade_id": ["0", "1", "2", "3", "4", "5", "0"],
            "ts": [
                datetime(2026, 1, 1, 0, 0, second, tzinfo=UTC)
                for second in range(6)
            ]
            + [datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)],
            "price": [100.0, 101.0, 102.0, 101.0, 101.0, 102.0, 50.0],
            "quantity": [1.0] * 7,
            # The first two rows have contradictory quote evidence: exchange wins.
            "is_buyer_maker": [True, False, None, None, None, None, None],
            "best_bid": [None, 101.0, 101.0, 101.0, None, None, None],
            "best_ask": [100.0, 100.0, 102.0, 102.0, None, None, None],
        }
    )

    actual = classify_trades(trades).select(
        "trade_id", "aggressor_side", "classification_source"
    )

    expected = pl.DataFrame(
        {
            "trade_id": ["0", "1", "2", "3", "4", "5", "0"],
            "aggressor_side": ["sell", "buy", "buy", "sell", "sell", "buy", "buy"],
            "classification_source": [
                "exchange_flag",
                "exchange_flag",
                "quote",
                "quote",
                "tick",
                "tick",
                "tick",
            ],
        }
    )

    assert_frame_equal(actual, expected)


def test_footprint_aggregates_exact_volumes_in_half_open_time_bars() -> None:
    classified_trades = pl.DataFrame(
        {
            "symbol": ["BTC", "BTC", "BTC", "BTC"],
            "trade_id": ["0", "1", "2", "3"],
            "ts": [
                datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 0, 59, 999_999, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 1, 0, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 1, 30, tzinfo=UTC),
            ],
            "price": [100.0, 100.0, 100.0, 101.0],
            "quantity": [2.0, 0.5, 3.0, 4.0],
            "is_buyer_maker": [None, None, None, None],
            "best_bid": [None, None, None, None],
            "best_ask": [None, None, None, None],
            "aggressor_side": ["buy", "sell", "buy", "sell"],
            "classification_source": ["tick", "tick", "tick", "tick"],
        }
    )

    actual = aggregate_footprint_levels(classified_trades, timedelta(minutes=1))

    expected = pl.DataFrame(
        {
            "symbol": ["BTC", "BTC", "BTC"],
            "bar_start": [
                datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
            ],
            "bar_end": [
                datetime(2026, 1, 1, 0, 1, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 2, tzinfo=UTC),
                datetime(2026, 1, 1, 0, 2, tzinfo=UTC),
            ],
            "price": [100.0, 100.0, 101.0],
            "buy_volume": [2.0, 3.0, 0.0],
            "sell_volume": [0.5, 0.0, 4.0],
            "total_volume": [2.5, 3.0, 4.0],
            "delta": [1.5, 3.0, -4.0],
        }
    )

    assert_frame_equal(actual, expected)
