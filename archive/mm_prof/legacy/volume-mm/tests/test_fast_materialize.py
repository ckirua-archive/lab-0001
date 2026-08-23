from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm.fast_materialize import (
    FastMaterializeConfig,
    FastMaterializeQualityError,
    run_fast_vision_materialization,
)
from volume_mm.um_trades import UM_TRADES_HEADER, UM_TRADES_SNAKE_CASE_HEADER
from volume_mm.vision import daily_trades_url


def _write_archive(directory: Path, trading_date: date, csv_text: str) -> Path:
    archive = directory / f"BTCUSDT-trades-{trading_date.isoformat()}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(archive.with_suffix(".csv").name, csv_text)
    digest = sha256(archive.read_bytes()).hexdigest()
    archive.with_name(f"{archive.name}.CHECKSUM").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    return archive


def _config(tmp_path: Path, first: date, second: date) -> FastMaterializeConfig:
    return FastMaterializeConfig(
        symbol="BTCUSDT",
        start_date=first,
        end_date=second,
        archive_dir=tmp_path / "archives",
        duckdb_path=tmp_path / "trades.duckdb",
        manifest_path=tmp_path / "final-manifest.json",
        temporary_dir=tmp_path / "temporary",
    )


def test_native_daily_copy_resumes_committed_day_and_writes_final_provenance(tmp_path: Path) -> None:
    first, second = date(2026, 7, 10), date(2026, 7, 11)
    archives = tmp_path / "archives"
    archives.mkdir()
    _write_archive(
        archives,
        first,
        ",".join(UM_TRADES_SNAKE_CASE_HEADER) + "\n"
        "101,100.0,0.25,25.0,1783641600000,true\n",
    )
    _write_archive(
        archives,
        second,
        "id,price,qty,quote_qty,time,unexpected\n"
        "102,101.0,0.50,50.5,1783728000000,false\n",
    )
    config = _config(tmp_path, first, second)

    with pytest.raises(FastMaterializeQualityError, match="unexpected UM trades CSV header"):
        run_fast_vision_materialization(config)

    assert not config.manifest_path.exists()
    assert not list(config.temporary_dir.glob("*.csv.tmp"))
    with duckdb.connect(str(config.duckdb_path), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM vision_trades").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM fast_materialize_days").fetchone() == (1,)

    _write_archive(
        archives,
        second,
        ",".join(UM_TRADES_HEADER) + "\n"
        "102,101.0,0.50,50.5,1783728000000,false\n",
    )
    result = run_fast_vision_materialization(config)

    assert result.row_count == 2
    assert result.completed_days == 2
    payload = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert [source["checksum_sha256"] for source in payload["sources"]] == [
        sha256((archives / f"BTCUSDT-trades-{first.isoformat()}.zip").read_bytes()).hexdigest(),
        sha256((archives / f"BTCUSDT-trades-{second.isoformat()}.zip").read_bytes()).hexdigest(),
    ]
    assert [source["archive_url"] for source in payload["sources"]] == [
        daily_trades_url("BTCUSDT", first),
        daily_trades_url("BTCUSDT", second),
    ]
    with duckdb.connect(str(config.duckdb_path), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM vision_trades").fetchone() == (2,)
        assert connection.execute("SELECT count(*) FROM fast_materialize_days").fetchone() == (2,)
        assert connection.execute(
            "SELECT trade_id, base_qty, quote_qty FROM vision_trades ORDER BY trade_id"
        ).fetchall() == [("101", 0.25, 25.0), ("102", 0.5, 50.5)]


def test_native_sql_validation_rejects_duplicate_or_nonmonotonic_source_rows(tmp_path: Path) -> None:
    trading_date = date(2026, 7, 10)
    archives = tmp_path / "archives"
    archives.mkdir()
    _write_archive(
        archives,
        trading_date,
        ",".join(UM_TRADES_HEADER) + "\n"
        "101,100,1,100,1783641600000,true\n"
        "101,101,1,101,1783641600001,false\n",
    )
    config = _config(tmp_path, trading_date, trading_date)

    with pytest.raises(FastMaterializeQualityError, match="non-monotonic id, duplicate id"):
        run_fast_vision_materialization(config)

    assert not config.manifest_path.exists()
    with duckdb.connect(str(config.duckdb_path), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM vision_trades").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM fast_materialize_days").fetchone() == (0,)
