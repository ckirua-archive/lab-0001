from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from volume_mm.oi_strategy import OIFundingDeltaGrid
from volume_mm.oi_tournament import OITournamentConfig, _metrics, run_oi_tournament


def _ms(year: int, month: int, day: int, hour: int = 0) -> int:
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp() * 1_000)


def _databases(tmp_path: Path) -> tuple[Path, Path, str]:
    footprint_path = tmp_path / "footprint.duckdb"
    ancillary_path = tmp_path / "ancillary.duckdb"
    run_id = "test-oi-run"
    footprint = duckdb.connect(str(footprint_path))
    footprint.execute("""
        CREATE TABLE footprint_runs (source_run_id VARCHAR, market_type VARCHAR, symbol VARCHAR, source_manifest_json VARCHAR);
        CREATE TABLE footprint_bar_definitions (source_run_id VARCHAR, symbol VARCHAR, bar_definition_id VARCHAR);
        CREATE TABLE footprint_bars (source_run_id VARCHAR, symbol VARCHAR, bar_definition_id VARCHAR, bar_sequence BIGINT, bar_end_time_ms BIGINT);
        CREATE TABLE footprint_cells (source_run_id VARCHAR, symbol VARCHAR, bar_definition_id VARCHAR, bar_sequence BIGINT, price_tick BIGINT, price DOUBLE, buy_base_volume DOUBLE, sell_base_volume DOUBLE);
    """)
    footprint.execute("INSERT INTO footprint_runs VALUES (?, 'um', 'BTCUSDT', ?)", [run_id, '{"fixture":true}'])
    footprint.execute("INSERT INTO footprint_bar_definitions VALUES (?, 'BTCUSDT', 'time-60000ms')", [run_id])
    event_times = (_ms(2026, 6, 1, 1), _ms(2026, 6, 2, 1), _ms(2026, 6, 3, 1), _ms(2026, 6, 4, 1), _ms(2026, 6, 5, 1), _ms(2026, 6, 6, 1), _ms(2026, 7, 11, 1), _ms(2026, 8, 2, 1))
    sequence = 0
    for event_time in event_times:
        for offset, price in ((-60_000, 100.0), (60_000, 101.0)):
            sequence += 1
            footprint.execute("INSERT INTO footprint_bars VALUES (?, 'BTCUSDT', 'time-60000ms', ?, ?)", [run_id, sequence, event_time + offset])
            footprint.executemany("INSERT INTO footprint_cells VALUES (?, 'BTCUSDT', 'time-60000ms', ?, ?, ?, ?, ?)", [
                [run_id, sequence, 1, price, 4.0, 1.0],
                [run_id, sequence, 2, price, 4.0, 1.0],
            ])
    footprint.close()
    ancillary = duckdb.connect(str(ancillary_path))
    ancillary.execute("""
        CREATE TABLE ancillary_open_interest_funding (
            market_type VARCHAR, symbol VARCHAR, event_time_ms BIGINT, open_interest_base_qty DOUBLE, funding_rate DOUBLE
        );
        CREATE TABLE ancillary_catalog_coverage (
            source_family VARCHAR, start_time_ms BIGINT, end_time_ms BIGINT, availability VARCHAR, unavailable_reason VARCHAR
        );
    """)
    ancillary.executemany("INSERT INTO ancillary_open_interest_funding VALUES ('um', 'BTCUSDT', ?, ?, ?)", [
        [event_time, 100.0 + index * 5.0, 0.001] for index, event_time in enumerate(event_times)
    ])
    ancillary.execute("INSERT INTO ancillary_catalog_coverage VALUES ('fundingRate', ?, ?, 'unavailable', 'archive_not_found')", [_ms(2026, 8, 1), _ms(2026, 9, 1)])
    ancillary.close()
    return footprint_path, ancillary_path, run_id


def test_native_oi_tournament_persists_coverage_exclusions_and_skipped_gates(tmp_path: Path) -> None:
    footprint_path, ancillary_path, source_run_id = _databases(tmp_path)
    grid = OIFundingDeltaGrid((2.0,), (1,), (0.25,), (0.01,), (0.00005,), 12 * 60 * 60 * 1_000, 24 * 60 * 60 * 1_000)
    result = run_oi_tournament(
        footprint_path, ancillary_path, source_run_id, output_directory=tmp_path / "artifacts",
        config=OITournamentConfig(markout_horizon_ms=60_000, min_train_decisions=2, test_decisions=2, min_folds=1, grid=grid),
    )
    assert result.verdict == "accepted"
    payload = json.loads(result.artifact_path.read_text())
    assert payload["gates"]["status"] == "skipped"
    assert payload["coverage_exclusions"] == [{"end_time_ms_exclusive": _ms(2026, 9, 1), "reason": "archive_not_found", "start_time_ms": _ms(2026, 8, 1)}]
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["observations"] == 1
    assert payload["realization_boundary"] == "markout_completion_v1"
    assert payload["folds"][0]["selection"]["train_metrics"]["observations"] == 2
    assert payload["folds"][0]["out_of_sample"]["signal_metrics"]["observations"] == 1
    assert result.rejected_artifact_path is None


def test_metrics_excludes_post_boundary_markouts_but_accepts_exact_boundary() -> None:
    boundary = _ms(2026, 7, 10)
    metrics = _metrics(
        [
            (boundary - 2, boundary, 0.01),
            (boundary - 1, boundary + 1, 0.02),
        ],
        boundary - 3,
        boundary,
        boundary,
        0.0,
    )
    assert metrics is not None
    assert metrics["observations"] == 1
    assert metrics["gross_return"]["sum"] == 0.01


def test_rejected_tournament_persists_rejected_artifact(tmp_path: Path) -> None:
    footprint_path, ancillary_path, source_run_id = _databases(tmp_path)
    result = run_oi_tournament(footprint_path, ancillary_path, source_run_id, output_directory=tmp_path / "artifacts")
    assert result.verdict == "rejected"
    assert result.rejected_artifact_path is not None
    assert result.rejected_artifact_path.is_file()
