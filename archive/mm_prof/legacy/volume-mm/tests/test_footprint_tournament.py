from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import duckdb
import volume_mm.footprint_tournament as footprint_tournament


from volume_mm.footprint_tournament import (
    FootprintTournamentConfig,
    run_footprint_tournament,
)


_SOURCE_RUN_ID = "btcusdt-2026-05-11_2026-08-08-footprint-v2"
_START = datetime(2026, 6, 1, tzinfo=timezone.utc)


def _ms(value: datetime) -> int:
    return int(value.timestamp() * 1_000)


def _database(path: Path, *, adverse_holdout: bool = False) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute("""CREATE TABLE footprint_runs (
            source_run_id VARCHAR PRIMARY KEY, market_type VARCHAR, symbol VARCHAR, source_manifest_json VARCHAR
        )""")
        connection.execute("""CREATE TABLE footprint_candidate_events (
            source_run_id VARCHAR, candidate_id VARCHAR, decision_time_ms BIGINT, entry_time_ms BIGINT,
            markout_time_ms BIGINT, side DOUBLE, entry_price DOUBLE, markout_price DOUBLE
        )""")
        connection.execute(
            "INSERT INTO footprint_runs VALUES (?, 'um', 'BTCUSDT', ?)",
            [_SOURCE_RUN_ID, json.dumps({"status": "completed", "sources": [{"checksum_sha256": "a" * 64}]})],
        )
        decision_times = [_START + timedelta(days=index) for index in range(6)] + [
            datetime(2026, 7, 10, tzinfo=timezone.utc),
            datetime(2026, 7, 20, tzinfo=timezone.utc),
        ]
        rows: list[tuple[object, ...]] = []
        for candidate_id, pre_return in (("good", 0.02), ("inferior", 0.01)):
            for index, decision in enumerate(decision_times):
                gross_return = pre_return
                if candidate_id == "good" and index >= 6 and adverse_holdout and index == 7:
                    gross_return = -0.01
                event_time = _ms(decision)
                rows.append((_SOURCE_RUN_ID, candidate_id, event_time, event_time, event_time + 1, 1.0, 100.0, 100.0 * (1.0 + gross_return)))
        connection.executemany("INSERT INTO footprint_candidate_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)


def _config() -> FootprintTournamentConfig:
    return FootprintTournamentConfig(
        min_train_decisions=2,
        test_decisions=1,
        min_folds=2,
        half_spread_bps=0.0,
        fee_bps=0.0,
        min_holdout_active_events=1,
    )


def test_tournament_uses_expanding_train_selection_and_only_accepts_positive_locked_holdout(tmp_path: Path) -> None:
    database = tmp_path / "footprint.duckdb"
    _database(database)

    result = run_footprint_tournament(database, _SOURCE_RUN_ID, output_directory=tmp_path / "artifacts", config=_config())

    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert result.verdict == "accepted"
    assert result.accepted_candidate_id == "good"
    assert result.rejected_artifact_path is None
    assert result.ranked_artifact_path.is_file()
    assert payload["protocol"] == "expanding_train_only_oos_then_locked_holdout"
    assert payload["cost_assumptions"]["round_trip_cost_bps"] == 0.0
    assert payload["locked_holdout"]["selection"]["scope"] == "train_only"
    assert payload["locked_holdout"]["selection"]["candidate_id"] == "good"
    assert payload["locked_holdout"]["evaluation"]["baseline_metrics"]["net_return"]["mean"] == 0.0
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["net_return"]["mean"] > 0.0
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["tail"]["net_q05"] > 0.0
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["active_observations"] > 0
    assert payload["rejected_candidates"] == [{"candidate_id": "inferior", "reason": "not selected by pre-holdout train ranking"}]
    assert all(fold["train_window"]["end_time_ms_exclusive"] < fold["test_window"]["start_time_ms"] for fold in payload["folds"])


def test_tournament_persists_rejected_artifact_when_locked_tail_is_not_positive(tmp_path: Path) -> None:
    database = tmp_path / "footprint.duckdb"
    _database(database, adverse_holdout=True)

    result = run_footprint_tournament(database, _SOURCE_RUN_ID, output_directory=tmp_path / "artifacts", config=_config())

    assert result.verdict == "rejected"
    assert result.accepted_candidate_id is None
    assert result.rejected_artifact_path is not None
    payload = json.loads(result.rejected_artifact_path.read_text(encoding="utf-8"))
    assert any("positive tail gate" in reason for reason in result.reasons)
    assert payload["accepted_candidate_id"] is None
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["net_return"]["mean"] > 0.0
    assert payload["locked_holdout"]["evaluation"]["signal_metrics"]["tail"]["net_q05"] < 0.0


def test_tournament_rejects_event_with_future_dependent_decision_timing(tmp_path: Path) -> None:
    database = tmp_path / "footprint.duckdb"
    _database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute("UPDATE footprint_candidate_events SET entry_time_ms = decision_time_ms - 1 WHERE candidate_id = 'good'")

    try:
        run_footprint_tournament(database, _SOURCE_RUN_ID, output_directory=tmp_path / "artifacts", config=_config())
    except ValueError as error:
        assert "decision_time_ms <= entry_time_ms < markout_time_ms" in str(error)
    else:
        raise AssertionError("a future-dependent candidate event must not be evaluated")



def test_tournament_uses_database_aggregates_without_fetching_event_numpy_arrays(tmp_path: Path, monkeypatch: object) -> None:
    database = tmp_path / "footprint.duckdb"
    _database(database)
    original_connect = duckdb.connect

    class _NoNumpyResult:
        def __init__(self, result: object) -> None:
            self._result = result

        def fetchnumpy(self) -> object:
            raise AssertionError("tournament must not materialize candidate events as NumPy arrays")

        def __getattr__(self, name: str) -> object:
            return getattr(self._result, name)

    class _NoNumpyConnection:
        def __init__(self, connection: object) -> None:
            self._connection = connection

        def execute(self, *args: object, **kwargs: object) -> _NoNumpyResult:
            return _NoNumpyResult(self._connection.execute(*args, **kwargs))

        def close(self) -> None:
            self._connection.close()

    monkeypatch.setattr(
        footprint_tournament.duckdb,
        "connect",
        lambda *args, **kwargs: _NoNumpyConnection(original_connect(*args, **kwargs)),
    )

    result = run_footprint_tournament(database, _SOURCE_RUN_ID, output_directory=tmp_path / "artifacts", config=_config())

    assert result.verdict == "accepted"