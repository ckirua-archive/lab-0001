from __future__ import annotations

from hashlib import sha256
import json

import duckdb
import pytest

from volume_mm.constants import MarketType
from volume_mm.experiment import ExperimentConfig, run_experiment, run_research_bar_experiment
from volume_mm.models import Trade


_SOURCE_SHA256 = sha256(b"Binance Vision UM fixture").hexdigest()
_SOURCE_URL = "https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2024-01-01.zip"


def _trades(count: int) -> tuple[Trade, ...]:
    prices = (100.0, 101.0, 99.0, 100.0)
    start = 1_704_067_200_000
    return tuple(
        Trade(
            venue="binance",
            market_type=MarketType.UM,
            symbol="BTCUSDT",
            event_time_ms=start + index * 60_000,
            source_file=_SOURCE_URL,
            source_sha256=_SOURCE_SHA256,
            ingest_version="test",
            trade_id=index + 1,
            price=prices[index % len(prices)],
            is_buyer_maker=False,
            base_qty=1.0,
            quote_qty=prices[index % len(prices)],
        )
        for index in range(count)
    )


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        bar_sizes_ms=(60_000,),
        vwap_deviation_thresholds=(0.1, 0.5),
        holding_horizons_bars=(1,),
        half_spread_bps=(0.0,),
        fee_bps=(0.0,),
        vwap_window_bars=4,
        min_coverage_ms=60_000,
        min_train_bars=30,
        test_bars=20,
        min_folds=2,
        min_oos_active_samples=1,
        minimum_oos_mean_net_return=-1.0,
        minimum_oos_lower_tail=-1.0,
    )


def _manifest() -> dict[str, object]:
    return {
        "reference": "fixture://binance-vision-manifest.json",
        "sources": [{"archive_url": _SOURCE_URL, "checksum_sha256": _SOURCE_SHA256}],
    }



def _research_bar_database(path, count: int = 180) -> str:
    with duckdb.connect(str(path)) as connection:
        connection.execute(
            """CREATE TABLE research_bar_runs (
                   run_id VARCHAR PRIMARY KEY, market_type VARCHAR, symbol VARCHAR,
                   window_start_time_ms BIGINT, window_end_time_ms BIGINT,
                   trade_count BIGINT, bar_count BIGINT, total_volume DOUBLE,
                   first_event_time_ms BIGINT, last_event_time_ms BIGINT
               )"""
        )
        connection.execute(
            """CREATE TABLE research_bars (
                   run_id VARCHAR, market_type VARCHAR, symbol VARCHAR,
                   minute_start_time_ms BIGINT, close DOUBLE, vwap DOUBLE,
                   total_volume DOUBLE, source_sha256 VARCHAR
               )"""
        )
        start = 1_704_067_200_000
        connection.execute(
            "INSERT INTO research_bar_runs VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)",
            ["minute-run", "um", "BTCUSDT", count, count, float(count), start, start + (count - 1) * 60_000],
        )
        prices = (100.0, 101.0, 99.0, 100.0)
        connection.executemany(
            "INSERT INTO research_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "minute-run",
                    "um",
                    "BTCUSDT",
                    start + index * 60_000,
                    prices[index % len(prices)],
                    prices[index % len(prices)],
                    1.0,
                    _SOURCE_SHA256,
                )
                for index in range(count)
            ],
        )
    return "minute-run"

def test_experiment_persists_train_selected_oos_proxy_artifact(tmp_path) -> None:
    result = run_experiment(
        _trades(180), source_manifest=_manifest(), output_directory=tmp_path, config=_config()
    )

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert result.artifact_path.name == f"{result.run_id}.json"
    assert result.selected_parameter_ids == tuple(payload["selected_parameter_ids"])
    assert payload["source_manifest"] == {"reference": "fixture://binance-vision-manifest.json", "sources": _manifest()["sources"]}
    assert payload["out_of_sample"]["baseline_metrics"]["net_return"]["sum"] == 0.0
    assert payload["out_of_sample"]["signal_metrics"]["cost"]["sum"] == 0.0
    assert payload["folds"]
    for fold in payload["folds"]:
        assert fold["selection"]["scope"] == "train_only"
        assert fold["train_window"]["end_time_ms_exclusive"] < fold["test_window"]["start_time_ms"]
        assert fold["selection"]["parameter_id"] in payload["selected_parameter_ids"]

def test_experiment_persists_rejection_for_inadequate_date_coverage(tmp_path) -> None:
    result = run_experiment(
        _trades(1), source_manifest=_manifest(), output_directory=tmp_path, config=_config()
    )

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert result.verdict == "rejected"
    assert result.selected_parameter_ids == ()
    assert payload["folds"] == []
    assert payload["out_of_sample"] is None
    assert "inadequate date coverage" in payload["reasons"][0]


def test_research_bar_experiment_uses_compact_duckdb_minutes_and_persists_lineage(tmp_path) -> None:
    database = tmp_path / "research-bars.duckdb"
    reducer_run_id = _research_bar_database(database)

    result = run_research_bar_experiment(
        database,
        reducer_run_id,
        source_manifest=_manifest(),
        output_directory=tmp_path / "artifacts",
        config=_config(),
    )

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert payload["kind"] == "research_evaluation_proxy_duckdb_research_bars"
    assert payload["data"] == {
        "storage": "duckdb_research_bars",
        "duckdb_path": str(database.resolve()),
        "bar_reducer_run_id": reducer_run_id,
        "raw_trade_count": 180,
        "bar_count": 180,
        "start_time_ms": 1_704_067_200_000,
        "end_time_ms_exclusive": 1_704_078_000_000,
        "coverage_ms": 10_800_000,
        "minute_interval_ms": 60_000,
        "minimum_calendar_days": 1,
    }
    assert payload["source_manifest"]["reference"] == _manifest()["reference"]
    assert len(payload["source_manifest"]["sha256"]) == 64
    assert payload["out_of_sample"]["baseline_metrics"]["net_return"]["sum"] == 0.0
    assert payload["folds"]
    assert result.selected_parameter_ids == tuple(payload["selected_parameter_ids"])
    for fold in payload["folds"]:
        assert fold["selection"]["scope"] == "train_only"
        assert fold["train_window"]["end_time_ms_exclusive"] < fold["test_window"]["start_time_ms"]


def test_research_bar_experiment_rejects_noncontiguous_or_mixed_market_bars(tmp_path) -> None:
    database = tmp_path / "research-bars.duckdb"
    reducer_run_id = _research_bar_database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute(
            "DELETE FROM research_bars WHERE run_id = ? AND minute_start_time_ms = ?",
            [reducer_run_id, 1_704_070_800_000],
        )
        connection.execute(
            "UPDATE research_bar_runs SET bar_count = bar_count - 1 WHERE run_id = ?",
            [reducer_run_id],
        )
    with pytest.raises(ValueError, match="missing or noncontiguous"):
        run_research_bar_experiment(
            database,
            reducer_run_id,
            source_manifest=_manifest(),
            output_directory=tmp_path,
            config=_config(),
        )

    database = tmp_path / "mixed-research-bars.duckdb"
    reducer_run_id = _research_bar_database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute(
            "INSERT INTO research_bars VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [reducer_run_id, "cm", "BTCUSDT", 1_704_078_000_000, 100.0, 100.0, 1.0, _SOURCE_SHA256],
        )
    with pytest.raises(ValueError, match="exactly one declared market and symbol"):
        run_research_bar_experiment(
            database,
            reducer_run_id,
            source_manifest=_manifest(),
            output_directory=tmp_path,
            config=_config(),
        )
