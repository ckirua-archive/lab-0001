from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm.cli import _parser
from volume_mm.constants import MarketType
from volume_mm.real_data import (
    ArchiveUnavailableError,
    RealDataQualityError,
    RealDataRunConfig,
    run_vision_trade_materialization,
)
from volume_mm.vision import ArchiveDownload, ArchiveStatus, SourceCoverage


def _archive(tmp_path: Path, day: date, csv_text: str) -> ArchiveDownload:
    path = tmp_path / f"BTCUSDT-trades-{day.isoformat()}.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(path.with_suffix(".csv").name, csv_text)
    digest = sha256(path.read_bytes()).hexdigest()
    # The real client supplies epoch values; explicit values here keep the fixture focused
    # on archive parsing while retaining a valid interval around its supplied rows.
    epoch_start = 1_704_067_200_000 + (day - date(2024, 1, 1)).days * 86_400_000
    coverage = SourceCoverage(
        source="trades",
        symbol="BTCUSDT",
        requested_start_ms=epoch_start,
        requested_end_ms=epoch_start + 86_400_000,
        archive_url=f"https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/{path.name}",
        status=ArchiveStatus.AVAILABLE,
    )
    return ArchiveDownload(coverage, path, digest, True, True)


class _Client:
    def __init__(self, archives: dict[date, ArchiveDownload]) -> None:
        self.archives = archives
        self.calls: list[tuple[str, date, MarketType]] = []

    def fetch_daily_trades(self, symbol: str, trading_date: date, *, market_type: MarketType) -> ArchiveDownload:
        self.calls.append((symbol, trading_date, market_type))
        return self.archives[trading_date]


def test_recorded_um_run_materializes_verified_archives_and_manifest(tmp_path: Path) -> None:
    first = date(2024, 1, 1)
    second = date(2024, 1, 2)
    header = "id,price,qty,quote_qty,time,is_buyer_maker\n"
    first_archive = _archive(tmp_path, first, header + "1,42000,0.25,10500,1704067200000,true\n")
    second_archive = _archive(tmp_path, second, header + "2,42001,0.50,21000.5,1704153600000,false\n")
    config = RealDataRunConfig(
        symbol="BTCUSDT",
        start_date=first,
        end_date=second,
        data_dir=tmp_path / "archives",
        duckdb_path=tmp_path / "research.duckdb",
    )

    run = run_vision_trade_materialization(config, client=_Client({first: first_archive, second: second_archive}))

    assert run.row_count == 2
    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["row_count"] == 2
    assert [source["archive_url"] for source in manifest["sources"]] == [
        first_archive.coverage.archive_url,
        second_archive.coverage.archive_url,
    ]
    assert [source["checksum_sha256"] for source in manifest["sources"]] == [
        first_archive.checksum_sha256,
        second_archive.checksum_sha256,
    ]
    assert [source["row_count"] for source in manifest["sources"]] == [1, 1]
    with duckdb.connect(str(run.duckdb_path), read_only=True) as connection:
        assert connection.execute("SELECT trade_id, quote_qty FROM vision_trades ORDER BY event_time_ms").fetchall() == [
            ("1", 10500.0),
            ("2", 21000.5),
        ]


def test_generated_archive_is_streamed_in_bounded_duckdb_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    day = date(2024, 1, 1)
    path = tmp_path / f"BTCUSDT-trades-{day.isoformat()}.zip"
    epoch_start = 1_704_067_200_000
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        with archive.open(path.with_suffix(".csv").name, "w") as csv_file:
            csv_file.write(b"id,price,qty,quoteQty,time,isBuyerMaker\n")
            for trade_id in range(1, 8):
                csv_file.write(f"{trade_id},42000,0.01,420,{epoch_start + trade_id},true\n".encode())
    coverage = SourceCoverage(
        source="trades",
        symbol="BTCUSDT",
        requested_start_ms=epoch_start,
        requested_end_ms=epoch_start + 86_400_000,
        archive_url=f"https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/{path.name}",
        status=ArchiveStatus.AVAILABLE,
    )
    archive = ArchiveDownload(coverage, path, sha256(path.read_bytes()).hexdigest(), True, True)
    config = RealDataRunConfig("BTCUSDT", day, day, tmp_path / "archives", tmp_path / "research.duckdb")
    import volume_mm.real_data as real_data

    inserted_batch_sizes: list[int] = []
    insert_batch = real_data._insert_batch

    def record_batch(connection: duckdb.DuckDBPyConnection, batch: list[list[object]]) -> None:
        inserted_batch_sizes.append(len(batch[0]))
        insert_batch(connection, batch)

    monkeypatch.setattr(real_data, "_INSERT_BATCH_SIZE", 3)
    monkeypatch.setattr(real_data, "_insert_batch", record_batch)

    run = run_vision_trade_materialization(config, client=_Client({day: archive}))

    assert run.row_count == 7
    assert inserted_batch_sizes == [3, 3, 1]
    with duckdb.connect(str(run.duckdb_path), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM vision_trades").fetchone() == (7,)


def test_unavailable_archive_fails_explicitly_and_records_coverage(tmp_path: Path) -> None:
    day = date(2024, 1, 1)
    coverage = SourceCoverage(
        source="trades",
        symbol="BTCUSDT",
        requested_start_ms=1_704_067_200_000,
        requested_end_ms=1_704_153_600_000,
        archive_url="https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2024-01-01.zip",
        status=ArchiveStatus.UNAVAILABLE,
        availability_reason="archive_not_found",
    )
    missing = ArchiveDownload(coverage, None, None, False, False)
    config = RealDataRunConfig("BTCUSDT", day, day, tmp_path / "archives", tmp_path / "research.duckdb")

    with pytest.raises(ArchiveUnavailableError, match="2024-01-01"):
        run_vision_trade_materialization(config, client=_Client({day: missing}))

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["sources"][0]["coverage"]["status"] == "unavailable"
    assert manifest["quality_failures"] == [
        {"date": "2024-01-01", "kind": "archive_unavailable", "message": "archive_not_found"}
    ]


def test_volume_invariant_failure_is_recorded(tmp_path: Path) -> None:
    day = date(2024, 1, 1)
    archive = _archive(
        tmp_path,
        day,
        "id,price,qty,quoteQty,time,isBuyerMaker\n1,42000,0.25,1,1704067200000,true\n",
    )
    config = RealDataRunConfig("BTCUSDT", day, day, tmp_path / "archives", tmp_path / "research.duckdb")

    with pytest.raises(RealDataQualityError, match="quote volume"):
        run_vision_trade_materialization(config, client=_Client({day: archive}))

    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["quality_failures"][0]["kind"] == "normalization_or_materialization"


def test_cli_defaults_to_um_and_cm_requires_explicit_selection() -> None:
    parser = _parser()
    defaults = parser.parse_args(
        ["--symbol", "BTCUSDT", "--start-date", "2024-01-01", "--end-date", "2024-01-01", "--data-dir", "raw", "--duckdb", "run.duckdb"]
    )
    selected = parser.parse_args(
        ["--symbol", "BTCUSD_PERP", "--start-date", "2024-01-01", "--end-date", "2024-01-01", "--data-dir", "raw", "--duckdb", "run.duckdb", "--market", "cm"]
    )
    assert defaults.market == "um"
    assert selected.market == "cm"
