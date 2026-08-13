from datetime import datetime, timezone

import polars as pl

from edge_res.um_profile_backtest import _forward_i60, run_um_profile_backtest

UTC = timezone.utc
TS = pl.Datetime("us", time_zone="UTC")


def _tables() -> dict[str, pl.DataFrame]:
    return {
        "normalized_trades": pl.DataFrame(
            schema={"symbol": pl.String, "trade_id": pl.Int64, "ts": TS, "price": pl.Float64, "quantity": pl.Float64, "is_buyer_maker": pl.Boolean, "best_bid": pl.Float64, "best_ask": pl.Float64}
        ),
        "classified_trades": pl.DataFrame(
            schema={"symbol": pl.String, "trade_id": pl.Int64, "ts": TS, "price": pl.Float64, "quantity": pl.Float64, "is_buyer_maker": pl.Boolean, "best_bid": pl.Float64, "best_ask": pl.Float64, "aggressor_side": pl.String, "classification_source": pl.String}
        ),
        "profile_histogram": pl.DataFrame(schema={"symbol": pl.String, "profile_id": pl.String, "profile_start": TS, "profile_end": TS, "price": pl.Float64, "volume": pl.Float64}),
        "session_metrics": pl.DataFrame(schema={"symbol": pl.String, "session_id": pl.String, "session_name": pl.String, "session_start": TS, "session_end": TS, "poc": pl.Float64, "vah": pl.Float64, "val": pl.Float64, "total_volume": pl.Float64, "session_delta": pl.Float64, "vwap": pl.Float64, "vwap_std": pl.Float64, "vwap_upper_1": pl.Float64, "vwap_lower_1": pl.Float64}),
        "footprint_levels": pl.DataFrame(schema={"symbol": pl.String, "bar_start": TS, "bar_end": TS, "price": pl.Float64, "buy_volume": pl.Float64, "sell_volume": pl.Float64, "total_volume": pl.Float64, "delta": pl.Float64}),
    }


def test_injected_materialized_frames_default_to_no_candidate() -> None:
    report = run_um_profile_backtest(tables=_tables())

    executable = ("hvn_lvn_location", "cumulative_delta_divergence", "value_area_width_regime")
    assert all(report["signals"][name]["disposition"] == "insufficient_data" for name in executable)
    assert all(signal["disposition"] != "candidate" for signal in report["signals"].values())


def test_forward_imbalance_target_never_crosses_symbols() -> None:
    ts = datetime(2025, 5, 1, tzinfo=UTC)
    classified = _tables()["classified_trades"].vstack(
        pl.DataFrame({"symbol": ["OTHER"], "trade_id": [1], "ts": [ts], "price": [1.0], "quantity": [2.0], "is_buyer_maker": [False], "best_bid": [None], "best_ask": [None], "aggressor_side": ["buy"], "classification_source": ["exchange_flag"]}, schema=_tables()["classified_trades"].schema)
    )
    decisions = pl.DataFrame({"symbol": ["BTCUSDT"], "ts": [ts]}, schema={"symbol": pl.String, "ts": TS})

    assert _forward_i60(classified, decisions).is_empty()


def test_report_has_signal_evidence_shape() -> None:
    report = run_um_profile_backtest(tables=_tables())
    signal = report["signals"]["hvn_lvn_location"]

    assert report["schema_version"] == 1
    assert {"availability", "disposition", "coverage", "conditional_distributions", "fold_metrics", "evidence", "computational_cost"}.issubset(signal)
    assert {"all", "lower_decile", "upper_decile", "cut_points"} == set(signal["conditional_distributions"])
    assert report["signals"]["liquidation_reversion"]["availability"] == "unavailable"
