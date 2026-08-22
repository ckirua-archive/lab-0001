from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import duckdb

from volume_mm.depth_tournament import DepthTournamentConfig, run_depth_tournament


_SHA256 = "a" * 64
_RUN_ID = "auditable-minute-bars-v1"


def _ms(value: datetime) -> int:
    return int(value.timestamp() * 1_000)


def _bars(path: Path) -> list[int]:
    start = datetime(2026, 6, 1, tzinfo=timezone.utc)
    times = [_ms(start + timedelta(days=index)) for index in range(12)]
    holdout = datetime(2026, 7, 10, tzinfo=timezone.utc)
    times.extend(_ms(holdout + timedelta(days=index)) for index in range(12))
    with duckdb.connect(str(path)) as connection:
        connection.execute("""CREATE TABLE research_bars (
            run_id VARCHAR, market_type VARCHAR, symbol VARCHAR, minute_start_time_ms BIGINT,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, vwap DOUBLE,
            buy_volume DOUBLE, sell_volume DOUBLE, total_volume DOUBLE, trade_count BIGINT,
            venue VARCHAR, source_file VARCHAR, source_sha256 VARCHAR
        )""")
        connection.executemany(
            "INSERT INTO research_bars VALUES (?, 'um', 'BTCUSDT', ?, 100, 100, 100, 100, 100, 1, 1, 2, 1, 'binance', 'BTCUSDT-trades.zip', ?)",
            [(_RUN_ID, value, _SHA256) for value in times],
        )
    return times


def _ancillary(path: Path, times: list[int]) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute("""CREATE TABLE ancillary_depth_samples (
            market_type VARCHAR, symbol VARCHAR, event_time_ms BIGINT, percentage DOUBLE,
            aggregate_base_qty DOUBLE, aggregate_quote_qty DOUBLE, venue VARCHAR,
            source_file VARCHAR, source_sha256 VARCHAR
        )""")
        # No sample for days zero and one: missing.  The day-two sample becomes
        # stale on day three.  Later samples are fresh at the two documented
        # positive signed source bands, without inferring either from a nearby
        # or negative band.
        rows = [
            ("um", "BTCUSDT", event_time + 60_000, percentage, 200.0, 20_000.0, "binance", "bookDepth.csv", _SHA256)
            for event_time in (times[2], *times[4:])
            for percentage in (0.20, 5.00)
        ]
        connection.executemany("INSERT INTO ancillary_depth_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def _config() -> DepthTournamentConfig:
    return DepthTournamentConfig(
        min_train_decisions=2,
        test_decisions=1,
        min_folds=2,
        half_spread_bps=0.0,
        fee_bps=0.0,
        min_holdout_active_events=1,
    )


def test_depth_tournament_persists_skipped_depth_coverage_and_rejected_artifact(tmp_path: Path) -> None:
    bars = tmp_path / "bars.duckdb"
    ancillary = tmp_path / "ancillary.duckdb"
    times = _bars(bars)
    _ancillary(ancillary, times)

    result = run_depth_tournament(bars, ancillary, _RUN_ID, output_directory=tmp_path / "artifacts", config=_config())

    assert result.verdict == "rejected"  # Aggregate sampled depth has neutral directional skew.
    assert result.accepted_candidate_id is None
    assert result.rejected_artifact_path is not None
    assert result.ranked_artifact_path.is_file()
    payload = json.loads(result.rejected_artifact_path.read_text(encoding="utf-8"))
    assert payload["protocol"] == "expanding_train_only_oos_then_locked_holdout"
    assert payload["coverage"]["policy"] == "missing_and_stale_depth_are_skipped_not_zero_filled"
    assert payload["gates"] == {"status": "skipped", "skipped_coverage_states": ["missing", "stale"]}
    assert len(payload["source_run"]["depth_lineage_sha256"]) == 64
    assert payload["source_run"]["depth_source_count"] == 1
    assert all(counts["missing"] > 0 and counts["stale"] > 0 for counts in payload["coverage"]["by_candidate"].values())
    assert {item["depth_percentage"] for item in payload["parameter_grid"]} == {0.2, 5.0}
    assert all(
        fold["out_of_sample"]["coverage"]["fresh"] > 0
        for fold in payload["folds"]
    )
    assert payload["locked_holdout"]["selection"]["scope"] == "train_only"
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["active_observations"] > 0
    assert any("positive net-return gate" in reason for reason in result.reasons)


def test_depth_tournament_does_not_materialize_future_depth_as_an_earlier_fresh_observation(tmp_path: Path) -> None:
    bars = tmp_path / "bars.duckdb"
    ancillary = tmp_path / "ancillary.duckdb"
    times = _bars(bars)
    _ancillary(ancillary, times)
    # This sample is valid, but lies after every decision.  A causal ASOF join
    # must not allow it to cover missing early bars.
    with duckdb.connect(str(ancillary)) as connection:
        connection.executemany(
            "INSERT INTO ancillary_depth_samples VALUES ('um', 'BTCUSDT', ?, ?, 500, 50000, 'binance', 'future.csv', ?)",
            [(times[-1] + 10_000_000, percentage, _SHA256) for percentage in (0.20, 5.00)],
        )
    result = run_depth_tournament(bars, ancillary, _RUN_ID, output_directory=tmp_path / "artifacts", config=_config())

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert all(counts["missing"] > 0 for counts in payload["coverage"]["by_candidate"].values())


def test_depth_tournament_rejects_unauditable_minute_bar_lineage(tmp_path: Path) -> None:
    bars = tmp_path / "bars.duckdb"
    ancillary = tmp_path / "ancillary.duckdb"
    times = _bars(bars)
    _ancillary(ancillary, times)
    with duckdb.connect(str(bars)) as connection:
        connection.execute("UPDATE research_bars SET source_sha256 = 'not-a-sha'")

    try:
        run_depth_tournament(bars, ancillary, _RUN_ID, output_directory=tmp_path / "artifacts", config=_config())
    except ValueError as error:
        assert "SHA-256" in str(error)
    else:
        raise AssertionError("unauditable minute-bar lineage must be rejected")
