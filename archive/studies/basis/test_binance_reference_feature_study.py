from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


SPEC = importlib.util.spec_from_file_location(
    "binance_reference_feature_study", Path(__file__).with_name("binance_reference_feature_study.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def _quotes(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"ts_ms": ts_ms, "instrument_key": "spot:BTC_USDC", "bid": bid, "ask": ask}
        for ts_ms, bid, ask in rows
    ])


def test_completed_feature_and_completed_bucket_target_alignment() -> None:
    quotes = _quotes([
        (1_000, 99.0, 101.0),
        (2_000, 104.0, 106.0),
        (3_000, 109.0, 111.0),
    ])
    fair = pd.DataFrame([
        # This aggregate represents trades in [1,000, 2,000), so is observable
        # only at 2,000 ms.
        {"ts_ms": 1_000, "binance_vwap": 100.0, "last_trade_price": 100.0, "binance_flow_imbalance": -1.0},
        {"ts_ms": 2_000, "binance_vwap": 200.0, "last_trade_price": 200.0, "binance_flow_imbalance": 1.0},
    ])
    frame = study.build_study_frame(quotes, fair)

    first = frame.loc[frame.quote_bucket_start_ts_ms == 1_000].iloc[0]
    assert first.ts_ms == 2_000
    assert first.fair_observed_ts_ms == 2_000
    assert first.binance_vwap == 100.0
    assert first.target_bucket_complete_ts_ms_1s == 3_000
    assert first.mid_return_bps_1s == pytest.approx(500.0)

    second = frame.loc[frame.quote_bucket_start_ts_ms == 2_000].iloc[0]
    assert second.fair_observed_ts_ms == 3_000
    assert second.binance_vwap == 200.0
    assert second.target_bucket_complete_ts_ms_1s == 4_000

    # There is no completed endpoint bucket one nominal second later, so the
    # study must not substitute a later quote and manufacture a target.
    assert pd.isna(frame.loc[frame.quote_bucket_start_ts_ms == 3_000, "mid_return_bps_1s"].item())
    assert "target_ts_ms_1s" not in frame.columns


def test_feature_waits_for_all_trades_in_its_one_second_bucket() -> None:
    trades = pd.DataFrame([
        {
            "time_us": 1_900_000,
            "price": 100.0,
            "quantity": 2.0,
            "quote_quantity": 200.0,
            "is_buyer_maker": False,
        },
    ])
    fair = study.shared.binance_trade_fair_price(trades, window_seconds=1)
    decisions = pd.DataFrame([
        {"ts_ms": 1_500, "bid": 99.0, "ask": 101.0, "deribit_mid": 100.0},
        {"ts_ms": 2_000, "bid": 99.0, "ask": 101.0, "deribit_mid": 100.0},
    ])

    frame = study.attach_reference_features(decisions, fair)
    inside_bucket = frame.loc[frame.ts_ms == 1_500].iloc[0]
    completed_bucket = frame.loc[frame.ts_ms == 2_000].iloc[0]

    assert pd.isna(inside_bucket.binance_vwap)
    assert completed_bucket.feature_bucket_start_ts_ms == 1_000
    assert completed_bucket.fair_observed_ts_ms == 2_000
    assert completed_bucket.reference_age_ms == 0
    assert completed_bucket.binance_vwap == 100.0


def test_target_report_calls_completed_bucket_intervals_not_exact_horizons() -> None:
    quotes = _quotes([
        (0, 99.0, 101.0),
        (1_000, 104.0, 106.0),
    ])
    trades = pd.DataFrame([
        {
            "time_us": 0,
            "price": 100.0,
            "quantity": 1.0,
            "quote_quantity": 100.0,
            "is_buyer_maker": False,
        },
    ])

    target_description = study.make_report(quotes, trades)["method"]["targets"].lower()

    assert "completed deribit quote buckets" in target_description
    assert "not exact observation-to-observation horizons" in target_description


def test_two_second_reference_freshness_gate() -> None:
    quotes = _quotes([
        (2_000, 99.0, 101.0),
        (2_001, 99.0, 101.0),
    ])
    fair = pd.DataFrame([
        # The [0, 1,000) aggregation bucket completes at 1,000 ms.
        {"ts_ms": 0, "binance_vwap": 100.0, "last_trade_price": 100.0, "binance_flow_imbalance": 0.25},
    ])

    frame = study.attach_reference_features(study._spot_quotes(quotes), fair)
    exactly_two_seconds = frame.loc[frame.quote_bucket_start_ts_ms == 2_000].iloc[0]
    stale = frame.loc[frame.quote_bucket_start_ts_ms == 2_001].iloc[0]

    assert exactly_two_seconds.reference_age_ms == 2_000
    assert exactly_two_seconds.binance_vwap == 100.0
    assert pd.isna(stale.reference_age_ms)
    assert pd.isna(stale.binance_vwap)
    assert pd.isna(stale.binance_flow_imbalance)
