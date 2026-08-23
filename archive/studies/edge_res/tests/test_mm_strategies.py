from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from edge_res.mm_sim import DECISION_SCHEMA
from edge_res.mm_strategies import MmStrategyConfig, baseline_decisions, hvn_lvn_decisions

UTC = timezone.utc
TS = pl.Datetime("us", time_zone="UTC")
BASE = datetime(2025, 5, 1, 12, tzinfo=UTC)


def _trades(*entries: tuple[int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(entries),
            "ts": [BASE + timedelta(seconds=seconds) for seconds, _ in entries],
            "price": [price for _, price in entries],
            # Materialized classified trades can contain BBO columns, but the
            # strategies deliberately require none of them.
            "best_bid": [None] * len(entries),
            "best_ask": [None] * len(entries),
        },
        schema={
            "symbol": pl.String,
            "ts": TS,
            "price": pl.Float64,
            "best_bid": pl.Float64,
            "best_ask": pl.Float64,
        },
    )


def _signals(*entries: tuple[int, int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(entries),
            "ts": [BASE + timedelta(seconds=observed) for observed, _, _ in entries],
            "profile_end": [BASE + timedelta(seconds=end) for _, end, _ in entries],
            "signal": [signal for _, _, signal in entries],
        },
        schema={"symbol": pl.String, "ts": TS, "profile_end": TS, "signal": pl.Float64},
    )


def test_baseline_offsets_are_symmetric_and_start_after_a_prior_trade() -> None:
    decisions = baseline_decisions(
        _trades((15, 100.0), (135, 101.0)), MmStrategyConfig(base_offset=0.01)
    )

    assert decisions.to_dicts() == [
        {"symbol": "BTCUSDT", "ts": BASE + timedelta(minutes=1), "bid_offset": 0.01, "ask_offset": 0.01},
        {"symbol": "BTCUSDT", "ts": BASE + timedelta(minutes=2), "bid_offset": 0.01, "ask_offset": 0.01},
        {"symbol": "BTCUSDT", "ts": BASE + timedelta(minutes=3), "bid_offset": 0.01, "ask_offset": 0.01},
    ]
    assert decisions["ts"].min() > BASE + timedelta(seconds=15)


def test_hvn_lvn_never_uses_an_uncompleted_or_future_observation() -> None:
    trades = _trades((15, 100.0), (75, 101.0))
    config = MmStrategyConfig(base_offset=0.01, max_extra_spread=0.02)
    invalid_now = _signals((60, 60, 1.0))
    future = _signals((180, 120, 1.0))

    baseline = hvn_lvn_decisions(trades, None, config)
    assert hvn_lvn_decisions(trades, invalid_now, config).to_dicts() == baseline.to_dicts()
    assert hvn_lvn_decisions(trades, future, config).to_dicts() == baseline.to_dicts()


def test_hvn_lvn_modulates_spread_only_for_a_completed_lvn_observation() -> None:
    decisions = hvn_lvn_decisions(
        _trades((15, 100.0)),
        _signals((60, 30, 0.5)),
        MmStrategyConfig(base_offset=0.01, max_extra_spread=0.02),
    )

    row = decisions.row(0, named=True)
    assert row["bid_offset"] == pytest.approx(0.02)
    assert row["ask_offset"] == pytest.approx(0.02)


def test_inventory_skew_is_deterministic_and_bounded_at_inventory_limit() -> None:
    config = MmStrategyConfig(base_offset=0.01, inventory_skew=0.005, inventory_limit=2.0)
    trades = _trades((15, 100.0))

    long = baseline_decisions(trades, config, inventory=100.0).row(0, named=True)
    short = baseline_decisions(trades, config, inventory=-100.0).row(0, named=True)
    assert (long["bid_offset"], long["ask_offset"]) == pytest.approx((0.015, 0.005))
    assert (short["bid_offset"], short["ask_offset"]) == pytest.approx((0.005, 0.015))
    with pytest.raises(ValueError, match="inventory_skew"):
        MmStrategyConfig(base_offset=0.01, inventory_skew=0.02)


def test_decisions_have_exact_simulator_schema_without_bbo_input() -> None:
    decisions = hvn_lvn_decisions(
        _trades((15, 100.0)),
        _signals((60, 30, 1.0)),
        MmStrategyConfig(base_offset=0.01, max_extra_spread=0.01),
    )

    assert decisions.schema == DECISION_SCHEMA
    assert decisions.columns == ["symbol", "ts", "bid_offset", "ask_offset"]
