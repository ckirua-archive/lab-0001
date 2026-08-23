from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm.bar_cli import main


def _write_archive(cache: Path, trading_date: str, rows: list[str]) -> Path:
    archive_path = cache / f"BTCUSDT-trades-{trading_date}.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            archive_path.stem + ".csv",
            "\n".join(("id,price,qty,quoteQty,time,isBuyerMaker", *rows)) + "\n",
        )
    archive_path.with_name(archive_path.name + ".CHECKSUM").write_text(
        f"{hashlib.sha256(archive_path.read_bytes()).hexdigest()} {archive_path.name}\n",
        encoding="utf-8",
    )
    return archive_path


def test_cli_reduces_an_inclusive_verified_cache_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cache = tmp_path / "data" / "vision" / "um"
    cache.mkdir(parents=True)
    _write_archive(cache, "2026-07-10", [
        "1,100,1,100,1783641600010,false",
        "2,101,2,202,1783641660010,true",
    ])
    _write_archive(cache, "2026-07-11", ["3,102,3,306,1783728000010,false"])
    monkeypatch.chdir(tmp_path)

    assert main([
        "--symbol", "BTCUSDT",
        "--start-date", "2026-07-10",
        "--end-date", "2026-07-11",
        "--archive-dir", "data/vision/um",
        "--duckdb", "data/bars.duckdb",
        "--run-id", "btc-verified-range",
    ]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "archive_count": 2,
        "bar_count": 3,
        "duckdb_path": "data/bars.duckdb",
        "manifest_row_count": 2,
        "run_id": "btc-verified-range",
        "total_volume": 6.0,
        "trade_count": 3,
    }
    with duckdb.connect("data/bars.duckdb", read_only=True) as connection:
        assert connection.execute(
            "SELECT trading_date, source_sha256 FROM research_bar_archive_manifest "
            "WHERE run_id = ? ORDER BY trading_date",
            ["btc-verified-range"],
        ).fetchall()[0][0].isoformat() == "2026-07-10"


def test_cli_fails_when_a_requested_archive_checksum_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "data" / "vision" / "um"
    cache.mkdir(parents=True)
    archive = _write_archive(cache, "2026-07-10", ["1,100,1,100,1783641600010,false"])
    archive.with_name(archive.name + ".CHECKSUM").unlink()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as error:
        main([
            "--symbol", "BTCUSDT",
            "--start-date", "2026-07-10",
            "--end-date", "2026-07-10",
            "--archive-dir", "data/vision/um",
            "--duckdb", "data/bars.duckdb",
            "--run-id", "missing-checksum",
        ])

    assert error.value.code == 2
    assert "missing checksum for 2026-07-10" in capsys.readouterr().err
    assert not (tmp_path / "data" / "bars.duckdb").exists()


def test_cli_fails_when_a_checksum_does_not_match_its_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "data" / "vision" / "um"
    cache.mkdir(parents=True)
    archive = _write_archive(cache, "2026-07-10", ["1,100,1,100,1783641600010,false"])
    archive.with_name(archive.name + ".CHECKSUM").write_text(
        f"{'0' * 64} {archive.name}\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as error:
        main([
            "--symbol", "BTCUSDT",
            "--start-date", "2026-07-10",
            "--end-date", "2026-07-10",
            "--archive-dir", "data/vision/um",
            "--duckdb", "data/bars.duckdb",
            "--run-id", "bad-checksum",
        ])

    assert error.value.code == 2
    assert "checksum mismatch for 2026-07-10" in capsys.readouterr().err
