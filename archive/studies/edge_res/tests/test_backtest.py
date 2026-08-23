from datetime import datetime, timedelta, timezone
import json

import polars as pl

from edge_res.backtest import main, run_backtest
from edge_res.experiments import ExperimentConfig
from edge_res.storage import write_raw_trades


UTC = timezone.utc


def _trades(count: int) -> pl.DataFrame:
    start = datetime(2026, 1, 2, tzinfo=UTC)
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * count,
            "trade_id": list(range(count)),
            "ts": [start + timedelta(minutes=index) for index in range(count)],
            "price": [100.0 + index for index in range(count)],
            "quantity": [1.0] * count,
            "is_buyer_maker": [False] * count,
            "best_bid": pl.Series("best_bid", [None] * count, dtype=pl.Float64),
            "best_ask": pl.Series("best_ask", [None] * count, dtype=pl.Float64),
        }
    )


def test_cli_writes_auditable_local_data_manifest(tmp_path) -> None:
    dataset = tmp_path / "normalized"
    output = tmp_path / "runs" / "backtest.json"
    write_raw_trades(dataset, _trades(2))

    status = main(
        [
            "--input",
            str(dataset),
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-02T00:00:00Z",
            "--end",
            "2026-01-02T00:02:00Z",
            "--output",
            str(output),
        ]
    )

    assert status == 0
    manifest = json.loads(output.read_text())
    assert manifest["disposition"] == "insufficient_data"
    assert manifest["requested_interval"] == {
        "start": "2026-01-02T00:00:00Z",
        "end": "2026-01-02T00:02:00Z",
    }
    assert manifest["actual_coverage"] == {
        "rows": 2,
        "first_observation": "2026-01-02T00:00:00Z",
        "last_observation": "2026-01-02T00:01:00Z",
    }
    assert manifest["evidence"] == {
        "signal_target_frames_supplied": False,
        "experiment": None,
    }


def test_cli_session_vwap_deviation_reports_missing_quote_eligibility(tmp_path) -> None:
    dataset = tmp_path / "normalized"
    output = tmp_path / "runs" / "backtest.json"
    write_raw_trades(dataset, _trades(3))

    status = main(
        [
            "--input",
            str(dataset),
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-02T00:00:00Z",
            "--end",
            "2026-01-02T00:03:00Z",
            "--output",
            str(output),
            "--signal",
            "session_vwap_deviation",
        ]
    )

    assert status == 0
    manifest = json.loads(output.read_text())
    assert manifest["signal"] == "session_vwap_deviation"
    assert manifest["disposition"] == "insufficient_data"
    assert manifest["eligibility"] == {
        "raw_rows": 3,
        "feature_rows": 0,
        "target_rows": 0,
        "joined_rows": 0,
    }
    assert manifest["evidence"]["signal_target_frames_supplied"] is True
    assert manifest["evidence"]["experiment"]["dataset_coverage"] == {
        "feature_rows": 0,
        "target_rows": 0,
        "joined_rows": 0,
        "complete_observations": 0,
        "dropped_observations": 0,
        "distinct_timestamps": 0,
    }


def test_twenty_one_rows_cannot_rank_or_promote_injected_signal(tmp_path) -> None:
    dataset = tmp_path / "normalized"
    write_raw_trades(dataset, _trades(21))
    start = datetime(2026, 1, 2, tzinfo=UTC)
    end = start + timedelta(minutes=21)

    def feature_builder(trades: pl.DataFrame) -> pl.DataFrame:
        return trades.select("ts", "symbol", pl.col("price").alias("signal"))

    def target_builder(trades: pl.DataFrame) -> pl.DataFrame:
        return trades.select("ts", "symbol", (pl.col("price") / 100.0).alias("target"))

    result = run_backtest(
        dataset,
        "BTCUSDT",
        start,
        end,
        feature_builder=feature_builder,
        target_builder=target_builder,
        config=ExperimentConfig(join_columns=("ts", "symbol")),
    )

    assert result.disposition == "insufficient_data"
    assert result.experiment is not None
    assert result.experiment.quantile_summary is None
    assert result.experiment.fold_metrics.height == 0
    assert result.experiment.costs.selected_observations == 0
    assert not any(result.experiment.promotion_checks.values())


def test_cli_rejects_non_utc_time_arguments(tmp_path, capsys) -> None:
    status = main(
        [
            "--input",
            str(tmp_path / "normalized"),
            "--symbol",
            "BTCUSDT",
            "--start",
            "2026-01-02T00:00:00",
            "--end",
            "2026-01-02T00:02:00Z",
            "--output",
            str(tmp_path / "result.json"),
        ]
    )

    assert status != 0
    assert "timezone offset or Z suffix" in capsys.readouterr().err
