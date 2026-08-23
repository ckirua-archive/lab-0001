from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


SPEC = importlib.util.spec_from_file_location(
    "binance_conditioned_basis_study",
    Path(__file__).with_name("binance_conditioned_basis_study.py"),
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def _trades() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "time_us": 9_999_000,
            "price": 100.0,
            "quantity": 1.0,
            "quote_quantity": 100.0,
            "is_buyer_maker": False,
        },
        {
            "time_us": 19_999_000,
            "price": 110.0,
            "quantity": 2.0,
            "quote_quantity": 220.0,
            "is_buyer_maker": True,
        },
    ])


def _quote_rows(
    starts_and_prices: list[tuple[int, float, float, float]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for ts_ms, spot, near, far in starts_and_prices:
        for instrument, mid in (
            ("spot:BTC_USDC", spot),
            ("future:BTC_USDC-30DEC26", near),
            ("future:BTC_USDC-30MAR27", far),
        ):
            rows.append({
                "ts_ms": ts_ms,
                "instrument_key": instrument,
                "bid": mid - 0.5,
                "ask": mid + 0.5,
            })
    return pd.DataFrame(rows)


def test_completed_bar_is_never_visible_at_or_before_its_completion() -> None:
    features = study.build_completed_binance_features(_trades())
    joined = study.attach_completed_binance_features(
        pd.Series([15_000, 20_000, 30_000]), features
    ).set_index("ts_ms")

    # The trade at 19,999ms belongs to [10s, 20s).  Strict backward joining
    # forbids its completed bar at the exact 20s boundary.
    assert joined.loc[15_000, "bar_start_ts_ms"] == 0
    assert joined.loc[20_000, "bar_start_ts_ms"] == 0
    assert pd.isna(joined.loc[20_000, study.PRICE_FEATURE])

    # It first becomes eligible at a strictly later decision, and its innovation
    # is against only the already-completed immediately preceding bar.
    assert joined.loc[30_000, "bar_start_ts_ms"] == 10_000
    assert joined.loc[30_000, study.PRICE_FEATURE] == pytest.approx(
        10_000.0 * __import__("math").log(1.1)
    )
    assert joined.loc[30_000, study.FLOW_FEATURE] == -1.0


def test_strict_freshness_cutoff_fails_closed() -> None:
    features = study.build_completed_binance_features(_trades())
    joined = study.attach_completed_binance_features(
        pd.Series([30_000, 30_001]), features, max_age_ms=10_000
    ).set_index("ts_ms")

    assert joined.loc[30_000, "binance_feature_age_ms"] == 10_000
    assert joined.loc[30_000, study.PRICE_FEATURE] == pytest.approx(
        10_000.0 * __import__("math").log(1.1)
    )
    assert pd.isna(joined.loc[30_001, "binance_feature_age_ms"])
    assert pd.isna(joined.loc[30_001, study.PRICE_FEATURE])
    assert pd.isna(joined.loc[30_001, study.FLOW_FEATURE])


def test_ridge_fit_is_frozen_from_train_only() -> None:
    rows = pd.DataFrame({
        "ts_ms": [10_000, 20_000, 30_000, 40_000, 50_000, 60_000],
        "series_type": ["spot_future_basis"] * 6,
        "series_id": ["future:BTC_USDC-30DEC26"] * 6,
        "state_bps": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
        "state_change_10s_bps": [0.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        study.PRICE_FEATURE: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        study.FLOW_FEATURE: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "target_complete_ts_ms_10s": [20_000, 30_000, 40_000, 50_000, 60_000, 70_000],
        "target_change_bps_10s": [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    })
    original = study.evaluate_horizon(
        rows, family="spot_future_basis", horizon_ms=10_000, cutoff_ts_ms=40_000
    )

    changed_holdout = rows.copy()
    changed_holdout.loc[changed_holdout.ts_ms > 40_000, [
        "state_bps", "state_change_10s_bps", study.PRICE_FEATURE,
        study.FLOW_FEATURE, "target_change_bps_10s",
    ]] *= 1_000_000.0
    changed = study.evaluate_horizon(
        changed_holdout, family="spot_future_basis", horizon_ms=10_000,
        cutoff_ts_ms=40_000,
    )

    assert original["augmented"]["model"] == changed["augmented"]["model"]
    assert original["baseline"]["model"] == changed["baseline"]["model"]
    assert original["train_rows"] == 3
    assert original["holdout_rows"] == 2


def test_targets_require_exact_same_series_completed_bucket_offsets() -> None:
    quotes = _quote_rows([
        (0, 100.0, 101.0, 103.0),
        (10_000, 100.0, 102.0, 104.0),
        # 20s source bucket is absent; a later 30s source bucket must not be used.
        (30_000, 100.0, 106.0, 109.0),
    ])
    panel = study.build_deribit_state_panel(quotes)
    targeted = study.add_exact_targets(panel, horizons_ms=(10_000,))

    basis = targeted.loc[
        (targeted.series_id == "future:BTC_USDC-30DEC26") &
        (targeted.ts_ms.isin([10_000, 20_000]))
    ].set_index("ts_ms")
    assert basis.loc[10_000, "target_complete_ts_ms_10s"] == 20_000
    assert basis.loc[10_000, "target_state_bps_10s"] == pytest.approx(
        10_000.0 * __import__("math").log(102.0 / 100.0)
    )
    assert basis.loc[20_000, "target_complete_ts_ms_10s"] == 30_000
    assert pd.isna(basis.loc[20_000, "target_state_bps_10s"])
    assert pd.isna(basis.loc[20_000, "target_change_bps_10s"])

    calendar = targeted.loc[targeted.series_type == "calendar_residual"]
    assert calendar.series_id.nunique() == 1
    first = calendar.loc[calendar.ts_ms == 10_000].iloc[0]
    assert first.state_bps == pytest.approx(10_000.0 * __import__("math").log(103.0 / 101.0))
    assert first.target_state_bps_10s == pytest.approx(
        10_000.0 * __import__("math").log(104.0 / 102.0)
    )



def test_empty_or_all_filtered_binance_input_reports_zero_coverage_and_remove() -> None:
    quotes = _quote_rows([
        (0, 100.0, 101.0, 103.0),
        (10_000, 100.0, 102.0, 104.0),
    ])
    empty = _trades().iloc[0:0].copy()
    unknown_sides = _trades().assign(is_buyer_maker=[None, "unknown"])

    for trades in (empty, unknown_sides):
        report = study.make_report(quotes, trades)

        assert report["coverage"]["completed_binance_bars"] == 0
        assert report["coverage"]["completed_binance_bars_with_innovation"] == 0
        assert report["coverage"]["fresh_feature_state_rows"] == 0
        assert report["coverage"]["fresh_feature_coverage_fraction"] == 0.0
        conclusion = report["summary"]["binance_feature_conclusion"]
        assert conclusion["decision"] == "remove"
        assert conclusion["available_comparisons"] == 0
        assert conclusion["row_weighted_holdout_rmse_reduction_bps"] is None


def test_unknown_or_null_maker_flags_create_no_signed_flow() -> None:
    trades = pd.DataFrame([
        {
            "time_us": 1_000_000,
            "price": 100.0,
            "quantity": 1.0,
            "quote_quantity": 100.0,
            "is_buyer_maker": False,
        },
        {
            "time_us": 2_000_000,
            "price": 100.0,
            "quantity": 1.0,
            "quote_quantity": 100.0,
            "is_buyer_maker": True,
        },
        {
            "time_us": 3_000_000,
            "price": 100.0,
            "quantity": 5.0,
            "quote_quantity": 500.0,
            "is_buyer_maker": "buy",
        },
        {
            "time_us": 4_000_000,
            "price": 100.0,
            "quantity": 5.0,
            "quote_quantity": 500.0,
            "is_buyer_maker": None,
        },
    ])

    features = study.build_completed_binance_features(trades)

    assert len(features) == 1
    assert features.iloc[0]["trade_count"] == 2
    assert features.iloc[0][study.FLOW_FEATURE] == 0.0