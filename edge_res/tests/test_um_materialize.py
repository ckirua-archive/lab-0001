from datetime import datetime, timedelta, timezone
import json

import polars as pl

from edge_res.storage import RAW_TRADE_SCHEMA
from edge_res.um_materialize import LIQUIDATION_COVERAGE_SCHEMA, materialize_um_run
from edge_res.um_storage import UM_DEPTH_SCHEMA, UM_LIQUIDATION_SCHEMA

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")
START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(minutes=2)


def _calendar() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "session_name": ["complete", "partial"],
            "session_start": [START, START + timedelta(minutes=1)],
            "session_end": [START + timedelta(minutes=1), END + timedelta(minutes=1)],
        },
        schema={
            "session_name": pl.String,
            "session_start": UTC_DATETIME,
            "session_end": UTC_DATETIME,
        },
    )


def _raw() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT", "BTCUSDT"],
            "trade_id": [1, 2, 3, 4],
            "ts": [START, START + timedelta(minutes=1), START, END],
            "price": [100.0, 101.0, 999.0, 102.0],
            "quantity": [2.0, 3.0, 9.0, 4.0],
            "is_buyer_maker": [False, True, False, False],
            "best_bid": [None, None, None, None],
            "best_ask": [None, None, None, None],
        },
        schema=RAW_TRADE_SCHEMA,
    )


def _depth() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT", "BTCUSDT"],
            "ts": [START, START, END],
            "percentage": [1.0, 1.0, -1.0],
            "depth": [10.0, 999.0, 12.0],
            "notional": [1000.0, 999_000.0, 1200.0],
        },
        schema=UM_DEPTH_SCHEMA,
    )


def _empty_liquidations(*_args) -> pl.DataFrame:
    return pl.DataFrame(schema=UM_LIQUIDATION_SCHEMA)


def test_materialize_um_run_writes_complete_symbol_scoped_phase_zero_run(tmp_path) -> None:
    result = materialize_um_run(
        raw_root="raw-input",
        depth_root="depth-input",
        liquidation_root="liquidation-input",
        output=tmp_path / "run",
        symbol="BTCUSDT",
        start=START,
        end=END,
        session_calendar=_calendar(),
        raw_reader=lambda *_: _raw(),
        depth_reader=lambda *_: _depth(),
        liquidation_reader=_empty_liquidations,
    )

    expected = {
        "normalized_trades.parquet",
        "classified_trades.parquet",
        "footprint_levels.parquet",
        "session_metrics.parquet",
        "profile_histogram.parquet",
        "depth.parquet",
        "liquidation_coverage.parquet",
        "manifest.json",
    }
    assert {path.name for path in result.run_dir.iterdir()} == expected
    assert pl.read_parquet(result.run_dir / "normalized_trades.parquet").select(
        "symbol", "trade_id", "ts"
    ).rows() == [
        ("BTCUSDT", 1, START),
        ("BTCUSDT", 2, START + timedelta(minutes=1)),
    ]
    assert pl.read_parquet(result.run_dir / "classified_trades.parquet").get_column("symbol").unique().to_list() == ["BTCUSDT"]
    assert pl.read_parquet(result.run_dir / "footprint_levels.parquet").select(
        "bar_start", "price", "total_volume"
    ).rows() == [
        (START, 100.0, 2.0),
        (START + timedelta(minutes=1), 101.0, 3.0),
    ]
    assert pl.read_parquet(result.run_dir / "session_metrics.parquet").select(
        "session_name", "total_volume"
    ).rows() == [("complete", 2.0)]
    assert pl.read_parquet(result.run_dir / "profile_histogram.parquet").select(
        "price", "volume"
    ).rows() == [(100.0, 2.0)]
    assert pl.read_parquet(result.run_dir / "depth.parquet").select("symbol", "percentage", "depth").rows() == [
        ("BTCUSDT", 1.0, 10.0)
    ]

    coverage = pl.read_parquet(result.run_dir / "liquidation_coverage.parquet")
    assert coverage.schema == LIQUIDATION_COVERAGE_SCHEMA
    assert coverage.rows() == [("BTCUSDT", START, END, "missing", 0)]
    assert result.manifest["range"] == "[start,end)"
    assert result.manifest["depth"] == {
        "availability": "available",
        "rows": 1,
        "representation": "relative_percentage_levels",
    }
    assert result.manifest["liquidation"] == {
        "availability": "missing",
        "rows": 0,
        "coverage_file": "liquidation_coverage.parquet",
    }
    assert all(table["symbol"] == "BTCUSDT" for table in result.manifest["tables"].values())
    assert all(table["start"] == START.isoformat() and table["end"] == END.isoformat() for table in result.manifest["tables"].values())
    assert json.loads((result.run_dir / "manifest.json").read_text()) == result.manifest


def test_materialize_um_run_records_missing_liquidation_reader_file(tmp_path) -> None:
    def missing_liquidations(*_args) -> pl.DataFrame:
        raise FileNotFoundError("liquidation archive unavailable")

    result = materialize_um_run(
        raw_root="raw-input",
        depth_root="depth-input",
        liquidation_root="liquidation-input",
        output=tmp_path / "run",
        symbol="BTCUSDT",
        start=START,
        end=END,
        session_calendar=_calendar(),
        raw_reader=lambda *_: _raw().head(0),
        depth_reader=lambda *_: _depth().head(0),
        liquidation_reader=missing_liquidations,
    )

    assert result.manifest["liquidation"]["availability"] == "missing"
    assert pl.read_parquet(result.run_dir / "liquidation_coverage.parquet").rows() == [
        ("BTCUSDT", START, END, "missing", 0)
    ]
