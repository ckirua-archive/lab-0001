from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import duckdb
import numpy as np

from volume_mm.orderflow_experiment import (
    OrderFlowExperimentConfig,
    run_locked_holdout_orderflow_experiment,
    run_orderflow_experiment,
)
from volume_mm.orderflow_strategy import OrderFlowMinuteBars, OrderFlowParameters, evaluate_orderflow_proxy


_SOURCE_SHA256 = sha256(b"minute orderflow fixture").hexdigest()
_SOURCE_URL = "https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2026-07-10.zip"
_START = 1_783_641_600_000


def _manifest() -> dict[str, object]:
    return {"reference": "fixture://minute-orderflow-manifest.json", "sources": [{"archive_url": _SOURCE_URL, "checksum_sha256": _SOURCE_SHA256}]}


def _bars(close: np.ndarray | None = None) -> OrderFlowMinuteBars:
    closes = np.array([100.0, 100.0, 99.0, 98.0, 101.0, 100.0], dtype=np.float64) if close is None else close
    return OrderFlowMinuteBars(
        start_time_ms=_START + np.arange(closes.size, dtype=np.int64) * 60_000,
        open=closes.copy(), high=closes.copy(), low=closes.copy(), close=closes,
        vwap=np.full(closes.size, 100.0),
        buy_volume=np.array([6.0, 4.0, 9.0, 4.0, 6.0, 4.0]),
        sell_volume=np.array([4.0, 6.0, 1.0, 6.0, 4.0, 6.0]),
    )


def _database(path: Path, count: int = 180) -> str:
    with duckdb.connect(str(path)) as connection:
        connection.execute("""CREATE TABLE research_bar_runs (
            run_id VARCHAR PRIMARY KEY, market_type VARCHAR, symbol VARCHAR,
            trade_count BIGINT, bar_count BIGINT
        )""")
        connection.execute("""CREATE TABLE research_bars (
            run_id VARCHAR, market_type VARCHAR, symbol VARCHAR, minute_start_time_ms BIGINT,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, vwap DOUBLE,
            buy_volume DOUBLE, sell_volume DOUBLE, source_sha256 VARCHAR
        )""")
        run_id = "minute-orderflow-run"
        connection.execute("INSERT INTO research_bar_runs VALUES (?, ?, ?, ?, ?)", [run_id, "um", "BTCUSDT", count, count])
        rows = []
        for index in range(count):
            phase = index % 4
            if phase == 0:
                close, buy, sell = 101.0, 4.0, 6.0
            elif phase == 1:
                close, buy, sell = 100.0, 6.0, 4.0
            elif phase == 2:
                close, buy, sell = 99.0, 9.0, 1.0
            else:
                close, buy, sell = 98.0, 4.0, 6.0
            rows.append((run_id, "um", "BTCUSDT", _START + index * 60_000, close, close, close, close, 100.0, buy, sell, _SOURCE_SHA256))
        connection.executemany("INSERT INTO research_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return run_id


def _config() -> OrderFlowExperimentConfig:
    return OrderFlowExperimentConfig(
        lookback_bars=(2,), delta_zscore_thresholds=(0.5,), imbalance_thresholds=(0.5,),
        price_extension_bps=(5.0,), holding_horizons_bars=(1,), half_spread_bps=0.0, fee_bps=0.0,
        min_coverage_ms=60_000, min_train_bars=30, test_bars=20, min_folds=2,
        min_oos_active_samples=1, minimum_oos_mean_net_return=-1.0, minimum_oos_active_lower_tail=-1.0,
    )


def test_orderflow_signal_uses_current_and_prior_closed_minute_bars_only() -> None:
    parameters = OrderFlowParameters(lookback_bars=2, delta_zscore_threshold=0.5, imbalance_threshold=0.5, price_extension_bps=5.0, holding_horizon_bars=1, half_spread_bps=0.0, fee_bps=0.0)
    evaluation = evaluate_orderflow_proxy(_bars(), parameters)
    assert evaluation.position[2] == -1.0
    changed_future = np.array([100.0, 100.0, 99.0, 500.0, 101.0, 100.0])
    future_changed = evaluate_orderflow_proxy(_bars(changed_future), parameters)
    assert future_changed.position[2] == evaluation.position[2]
    assert future_changed.markout[2] != evaluation.markout[2]


def test_orderflow_experiment_persists_manifest_linked_train_selected_oos_artifact(tmp_path: Path) -> None:
    database = tmp_path / "direct-minute-bars.duckdb"
    result = run_orderflow_experiment(database, _database(database), source_manifest=_manifest(), output_directory=tmp_path / "artifacts", config=_config())

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert result.artifact_path.name == f"{result.run_id}.json"
    assert payload["kind"] == "minute_bar_orderflow_divergence_stall_quote_skew_proxy"
    assert payload["source_manifest"]["reference"] == _manifest()["reference"]
    assert len(payload["source_manifest"]["sha256"]) == 64
    assert payload["out_of_sample"]["baseline_metrics"]["net_return"]["sum"] == 0.0
    assert payload["out_of_sample"]["signal_metrics"]["tail"]["active_net_q05"] is not None
    assert "is not absorption" in payload["signal"]["description"]
    assert result.selected_parameter_ids == tuple(payload["selected_parameter_ids"])
    for fold in payload["folds"]:
        assert fold["selection"]["scope"] == "train_only"
        assert fold["train_window"]["end_time_ms_exclusive"] < fold["test_window"]["start_time_ms"]



def test_locked_holdout_selects_on_train_then_evaluates_the_exact_untouched_window(tmp_path: Path) -> None:
    database = tmp_path / "direct-minute-bars.duckdb"
    train_end = _START + 120 * 60_000
    holdout_end = _START + 180 * 60_000

    result = run_locked_holdout_orderflow_experiment(
        database,
        _database(database),
        source_manifest=_manifest(),
        output_directory=tmp_path / "artifacts",
        train_end_time_ms=train_end,
        holdout_start_time_ms=train_end,
        holdout_end_time_ms_exclusive=holdout_end,
        config=_config(),
    )

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    locked = payload["locked_holdout"]
    assert payload["protocol"] == "locked_holdout"
    assert payload["folds"] == []
    assert locked["train_window"] == {
        "start_time_ms": _START,
        "end_time_ms_exclusive": train_end,
        "bar_count": 120,
    }
    assert locked["holdout_window"] == {
        "start_time_ms": train_end,
        "end_time_ms_exclusive": holdout_end,
        "bar_count": 60,
    }
    assert locked["selection"]["scope"] == "train_only"
    assert locked["selection"]["train_metrics"]["observations"] == 119
    assert locked["evaluation"]["count"] == 1
    assert locked["evaluation"]["signal_metrics"]["observations"] == 59
    assert locked["evaluation"]["baseline_metrics"]["net_return"]["mean"] == 0.0
    assert locked["cost_assumptions"]["round_trip_cost_bps"] == 0.0
    assert result.selected_parameter_ids == (locked["selection"]["parameter_id"],)
    assert locked["evaluation"]["signal_metrics"]["active_observations"] > 0
    assert locked["evaluation"]["signal_metrics"]["tail"]["active_net_q05"] is not None


def test_locked_holdout_rejects_noncontiguous_train_and_holdout_boundaries(tmp_path: Path) -> None:
    database = tmp_path / "direct-minute-bars.duckdb"
    train_end = _START + 120 * 60_000

    try:
        run_locked_holdout_orderflow_experiment(
            database,
            _database(database),
            source_manifest=_manifest(),
            output_directory=tmp_path / "artifacts",
            train_end_time_ms=train_end,
            holdout_start_time_ms=train_end + 60_000,
            holdout_end_time_ms_exclusive=_START + 180 * 60_000,
            config=_config(),
        )
    except ValueError as error:
        assert "prevent a gap or overlap" in str(error)
    else:
        raise AssertionError("noncontiguous locked windows must be rejected")