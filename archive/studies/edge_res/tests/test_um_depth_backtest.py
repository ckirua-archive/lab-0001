from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import polars as pl

from edge_res import um_depth_backtest
from edge_res.experiments import ExperimentConfig
from edge_res.um_evidence import analyze_um_depth_evidence
from edge_res.um_depth_backtest import main, run_um_depth_backtest

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")


def _source_frames(start: datetime) -> tuple[pl.DataFrame, pl.DataFrame]:
    timestamps = [start + timedelta(seconds=index * 5) for index in range(12)]
    raw = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * 12 + ["ETHUSDT"],
            "ts": timestamps + [timestamps[0]],
            "price": [100.0 + index for index in range(12)] + [9.0],
        },
        schema={"symbol": pl.String, "ts": UTC_DATETIME, "price": pl.Float64},
    )
    depth_rows = []
    for index, timestamp in enumerate(timestamps):
        depth_rows.extend(
            (
                {"symbol": "BTCUSDT", "ts": timestamp, "percentage": 1.0, "depth": 10.0 + index},
                {"symbol": "BTCUSDT", "ts": timestamp, "percentage": -1.0, "depth": 8.0 + index},
            )
        )
    depth_rows.append({"symbol": "ETHUSDT", "ts": timestamps[0], "percentage": 1.0, "depth": 1.0})
    depth = pl.DataFrame(
        depth_rows,
        schema={"symbol": pl.String, "ts": UTC_DATETIME, "percentage": pl.Float64, "depth": pl.Float64},
    )
    return raw, depth


def _feature_builder(depth: pl.DataFrame) -> pl.DataFrame:
    timestamps = depth.get_column("ts").unique().sort()
    return pl.DataFrame(
        {"symbol": ["BTCUSDT"] * len(timestamps), "ts": timestamps, "signal": list(range(len(timestamps)))},
        schema={"symbol": pl.String, "ts": UTC_DATETIME, "signal": pl.Float64},
    )


def _target_builder(trades: pl.DataFrame, decision_times: pl.DataFrame) -> pl.DataFrame:
    assert trades.get_column("symbol").unique().to_list() == ["BTCUSDT"]
    return decision_times.with_columns((pl.col("ts").rank().cast(pl.Float64) / 100.0).alias("target"))


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        join_columns=("symbol", "ts"),
        folds=3,
        quantile_count=2,
        selection_quantile=0.75,
        minimum_complete_observations=8,
        minimum_selected_per_fold=1,
        min_train_size=3,
    )


def test_um_depth_backtest_records_complete_coverage_and_never_promotes_without_evidence() -> None:
    start = datetime(2025, 5, 19, tzinfo=UTC)
    end = start + timedelta(minutes=1)
    raw, depth = _source_frames(start)
    trade_calls: list[tuple[datetime, datetime]] = []
    depth_calls: list[tuple[datetime, datetime]] = []

    def trade_reader(path: str | Path, symbol: str, read_start: datetime, read_end: datetime) -> pl.DataFrame:
        assert path == "trades-root"
        assert symbol == "BTCUSDT"
        trade_calls.append((read_start, read_end))
        return raw

    def depth_reader(path: str | Path, symbol: str, read_start: datetime, read_end: datetime) -> pl.DataFrame:
        assert path == "depth-root"
        assert symbol == "BTCUSDT"
        depth_calls.append((read_start, read_end))
        return depth

    result = run_um_depth_backtest(
        "trades-root",
        "depth-root",
        "BTCUSDT",
        start,
        end,
        trade_reader=trade_reader,
        depth_reader=depth_reader,
        depth_feature_builder=_feature_builder,
        target_builder=_target_builder,
        config=_config(),
    )

    assert trade_calls == [(start, end + timedelta(seconds=60))]
    assert depth_calls == [(start, end)]
    manifest = result.to_dict()
    assert manifest["coverage"]["raw"]["rows"] == 12
    assert manifest["coverage"]["depth"]["rows"] == 24
    assert manifest["coverage"]["features"]["rows"] == 12
    assert manifest["coverage"]["targets"]["rows"] == 12
    assert manifest["coverage"]["joined"]["complete_observations"] == 12
    assert manifest["target"]["source"] == "same-symbol UM aggregate-trade prices"
    assert manifest["liquidation"]["disposition"] == "no_result"
    assert manifest["disposition"] in {"insufficient_data", "rejected"}
    assert manifest["disposition"] != "candidate"
    assert manifest["evidence"]["promotion_evidence"]["controlled_interval_excludes_zero"] is False
    assert manifest["um_evidence"] == {
        "disposition": "insufficient_data",
        "reason": "fewer complete observations than minimum_observations",
        "coverage": {
            "input_rows": 12,
            "complete_rows": 12,
            "dropped_rows": 0,
            "distinct_timestamps": 12,
        },
        "fold_contrasts": [],
        "observed_contrast": None,
        "null_contrast": None,
        "control_contrast": None,
        "bootstrap_interval": None,
        "promotion_evidence": None,
    }


def test_um_depth_backtest_analyzes_the_actual_joined_depth_and_rv_observations(monkeypatch) -> None:
    start = datetime(2025, 5, 19, tzinfo=UTC)
    end = start + timedelta(minutes=1)
    raw, depth = _source_frames(start)
    analyzer_calls: list[pl.DataFrame] = []

    def recording_analyzer(observations: pl.DataFrame, *, config):
        analyzer_calls.append(observations)
        return analyze_um_depth_evidence(observations, config=config)

    monkeypatch.setattr(um_depth_backtest, "analyze_um_depth_evidence", recording_analyzer)

    run_um_depth_backtest(
        "trades-root",
        "depth-root",
        "BTCUSDT",
        start,
        end,
        trade_reader=lambda *_: raw,
        depth_reader=lambda *_: depth,
        depth_feature_builder=_feature_builder,
        target_builder=_target_builder,
        config=_config(),
    )

    assert len(analyzer_calls) == 1
    observations = analyzer_calls[0]
    assert observations.columns == ["symbol", "ts", "signal", "target"]
    assert observations.height == 12
    assert observations.get_column("symbol").unique().to_list() == ["BTCUSDT"]
    assert observations.get_column("signal").to_list() == list(range(12))
    assert observations.get_column("target").to_list() == [
        (index + 1) / 100.0 for index in range(12)
    ]


def test_um_depth_backtest_cli_writes_manifest_with_injected_sources(tmp_path: Path) -> None:
    start = datetime(2025, 5, 19, tzinfo=UTC)
    end = start + timedelta(minutes=1)
    raw, depth = _source_frames(start)
    output = tmp_path / "nested" / "um-depth.json"

    code = main(
        [
            "--trades", "trades-root",
            "--depth", "depth-root",
            "--symbol", "BTCUSDT",
            "--start", start.isoformat().replace("+00:00", "Z"),
            "--end", end.isoformat().replace("+00:00", "Z"),
            "--output", str(output),
            "--positive-percentage", "2.5",
            "--negative-percentage", "-2.5",
            "--shock-window", "4",
        ],
        trade_reader=lambda *_: raw,
        depth_reader=lambda *_: depth,
        depth_feature_builder=_feature_builder,
        target_builder=_target_builder,
        config=_config(),
    )

    assert code == 0
    manifest = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["feature"] == {
        "name": "relative_depth_imbalance",
        "positive_percentage": 2.5,
        "negative_percentage": -2.5,
        "shock_window": 4,
    }
    assert manifest["coverage"]["joined"]["rows"] == 12
    assert manifest["disposition"] in {"insufficient_data", "rejected"}
