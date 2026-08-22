from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

import duckdb

from volume_mm.profile_tournament import ProfileTournamentConfig, run_profile_tournament

_RUN = "btcusdt-2026-05-11_2026-08-08-footprint-v2"


def _ms(day: datetime, hour: int) -> int:
    return int((day + timedelta(hours=hour)).timestamp() * 1_000)


def _database(path: Path, *, adverse_holdout: bool) -> None:
    """One causal price-level fixture: each Asia profile is known before entry."""
    first = datetime(2026, 6, 30, tzinfo=UTC)
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE TABLE footprint_runs (source_run_id VARCHAR, market_type VARCHAR, symbol VARCHAR, source_manifest_json VARCHAR)")
        connection.execute("CREATE TABLE footprint_bars (source_run_id VARCHAR, symbol VARCHAR, bar_definition_id VARCHAR, bar_sequence BIGINT, bar_start_time_ms BIGINT, bar_end_time_ms BIGINT)")
        connection.execute("CREATE TABLE footprint_cells (source_run_id VARCHAR, symbol VARCHAR, bar_definition_id VARCHAR, bar_sequence BIGINT, price DOUBLE, buy_base_volume DOUBLE, sell_base_volume DOUBLE)")
        connection.execute("INSERT INTO footprint_runs VALUES (?, 'um', 'BTCUSDT', ?)", [_RUN, json.dumps({"sources": [{"checksum_sha256": "a" * 64}]})])
        sequence = 0
        bars: list[tuple[object, ...]] = []
        cells: list[tuple[object, ...]] = []
        for offset in range(21):
            day = first + timedelta(days=offset)
            # The high-volume neutral level makes the completed session profile
            # VAH/VAL/POC exactly 100, independently of the later trigger.
            specifications = ((0, 1, 100.0, 1_000.0, 1_000.0), (1, 2, 102.0, 10.0, 0.0), (2, 3, 101.0, 1.0, 1.0))
            if adverse_holdout and day.date() == datetime(2026, 7, 20, tzinfo=UTC).date():
                specifications = ((0, 1, 100.0, 1_000.0, 1_000.0), (1, 2, 102.0, 10.0, 0.0), (2, 3, 103.0, 1.0, 1.0))
            for start_hour, end_hour, price, buy, sell in specifications:
                sequence += 1
                bars.append((_RUN, "BTCUSDT", "time-60000ms", sequence, _ms(day, start_hour), _ms(day, end_hour)))
                cells.append((_RUN, "BTCUSDT", "time-60000ms", sequence, price, buy, sell))
        connection.executemany("INSERT INTO footprint_bars VALUES (?, ?, ?, ?, ?, ?)", bars)
        connection.executemany("INSERT INTO footprint_cells VALUES (?, ?, ?, ?, ?, ?, ?)", cells)


def _config() -> ProfileTournamentConfig:
    return ProfileTournamentConfig(min_train_decisions=2, test_decisions=1, min_folds=1, half_spread_bps=0.0, fee_bps=0.0)


def test_profile_tournament_materializes_only_prior_session_events_and_causal_markouts(tmp_path: Path) -> None:
    database = tmp_path / "profile.duckdb"
    _database(database, adverse_holdout=False)

    result = run_profile_tournament(database, _RUN, output_directory=tmp_path / "results", config=_config())

    assert result.ranked_artifact_path.is_file()
    with duckdb.connect(str(database), read_only=True) as connection:
        event = connection.execute("""SELECT decision_time_ms, entry_time_ms, markout_time_ms, entry_price, markout_price
            FROM footprint_candidate_events WHERE source_run_id = ? AND candidate_id LIKE 'profile-mean-reversion:%'
            ORDER BY decision_time_ms LIMIT 1""", [_RUN]).fetchone()
    assert event is not None
    # The first eligible signal is Jul 1 02:00 after Jun 30 Asia has closed;
    # it cannot use a partial Jul 1 profile or its later 03:00 markout.
    assert event[0] == _ms(datetime(2026, 7, 1, tzinfo=UTC), 2)
    assert event[1] == event[0]
    assert event[2] > event[1]
    assert event[3] == 102.0
    assert event[4] == 101.0


def test_profile_tournament_persists_rejected_negative_locked_holdout(tmp_path: Path) -> None:
    database = tmp_path / "profile.duckdb"
    _database(database, adverse_holdout=True)

    result = run_profile_tournament(database, _RUN, output_directory=tmp_path / "results", config=_config())

    assert result.verdict == "rejected"
    assert result.accepted_candidate_id is None
    assert result.rejected_artifact_path is not None
    artifact = json.loads(result.rejected_artifact_path.read_text(encoding="utf-8"))
    assert artifact["source_run"]["id"] == _RUN
    assert any("positive tail gate" in reason for reason in result.reasons)
    assert artifact["locked_holdout"]["selection"]["scope"] == "train_only"
