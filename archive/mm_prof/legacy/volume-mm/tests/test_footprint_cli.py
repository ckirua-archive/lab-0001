from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm import footprint_cli


def _archive(directory: Path, trading_date: date, rows: list[str]) -> Path:
    archive = directory / f"BTCUSDT-trades-{trading_date.isoformat()}.zip"
    payload = "id,price,qty,quoteQty,time,isBuyerMaker\n" + "\n".join(rows) + "\n"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(archive.with_suffix(".csv").name, payload)
    digest = sha256(archive.read_bytes()).hexdigest()
    archive.with_name(f"{archive.name}.CHECKSUM").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8"
    )
    return archive


def test_cli_reduces_verified_archives_to_time_and_tick_cells_and_reports_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    archive_dir = tmp_path / "cache"
    archive_dir.mkdir()
    _archive(archive_dir, date(2026, 7, 10), [
        "1,100.0,2.0,200.0,1783641600100,true",
        "2,101.0,3.0,303.0,1783641600200,false",
        "3,100.0,4.0,400.0,1783641602100,false",
    ])

    assert footprint_cli.main([
        "--symbol", "BTCUSDT",
        "--start-date", "2026-07-10",
        "--end-date", "2026-07-10",
        "--archive-dir", "cache",
        "--duckdb", "results/footprints.duckdb",
        "--run-id", "ninety-day-footprint",
        "--tick-size", "1",
        "--time-bar-ms", "2000",
        "--tick-bar-trades", "2",
        "--imbalance-ratio", "2",
        "--minimum-stack-length", "1",
    ]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "completed"
    assert summary["database_path"] == "results/footprints.duckdb"
    assert summary["archive_count"] == 1
    assert summary["grid_count"] == 2
    assert summary["bar_count"] == 4
    assert summary["cell_count"] == 6
    assert summary["grids"] == [
        {"definition_id": "time-2000ms", "kind": "time", "size": 2000, "tick_size": 1.0},
        {"definition_id": "tick-2-trades", "kind": "tick_count", "size": 2, "tick_size": 1.0},
    ]
    assert summary["reconciliation"] == {
        "source_grid_rows": 2,
        "trade_count_per_grid": 3,
        "base_volume_per_grid": 9.0,
        "bar_trade_count": 6,
        "cell_trade_count": 6,
        "archive_trade_count": 6,
        "bar_base_volume": 18.0,
        "cell_base_volume": 18.0,
        "archive_base_volume": 18.0,
    }

    with duckdb.connect("results/footprints.duckdb", read_only=True) as connection:
        assert connection.execute(
            "SELECT count(*) FROM footprint_runs WHERE source_run_id = 'ninety-day-footprint'"
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT bar_kind, bar_size FROM footprint_bar_definitions ORDER BY bar_definition_id"
        ).fetchall() == [("tick_count", 2), ("time", 2000)]
        assert connection.execute(
            "SELECT count(*) FROM footprint_source_reconciliation WHERE source_run_id = 'ninety-day-footprint'"
        ).fetchone() == (2,)


def test_cli_requires_a_verified_archive_for_every_requested_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    archive_dir = tmp_path / "cache"
    archive_dir.mkdir()
    _archive(archive_dir, date(2026, 7, 10), ["1,100.0,1.0,100.0,1783641600000,true"])

    with pytest.raises(SystemExit) as raised:
        footprint_cli.main([
            "--symbol", "BTCUSDT",
            "--start-date", "2026-07-10",
            "--end-date", "2026-07-11",
            "--archive-dir", "cache",
            "--duckdb", "results/footprints.duckdb",
            "--run-id", "incomplete",
            "--tick-size", "0.1",
        ])

    assert raised.value.code == 2
    assert not (tmp_path / "results" / "footprints.duckdb").exists()


def test_cli_rejects_non_project_local_cache_and_output_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(footprint_cli.FootprintCliError, match="archive directory must be project-local"):
        footprint_cli.run_footprint_reduction(
            symbol="BTCUSDT",
            start_date=date(2026, 7, 10),
            end_date=date(2026, 7, 10),
            archive_dir=tmp_path.parent,
            database_path=tmp_path / "results" / "footprints.duckdb",
            source_run_id="out-of-project",
            tick_size=0.1,
        )
