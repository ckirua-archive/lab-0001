from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm.constants import MarketType
from volume_mm.research_bars import (
    ResearchBarArchiveRunConfig,
    ResearchBarError,
    ResearchBarRunConfig,
    VisionTradeArchive,
    load_research_bars,
    reduce_vision_archives_to_research_bars,
    reduce_vision_trades_to_research_bars,
)


def _trade_database(path: Path, rows: list[tuple[object, ...]]) -> None:
    with duckdb.connect(str(path)) as connection:
        connection.execute(
            """CREATE TABLE vision_trades (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                trade_id VARCHAR NOT NULL,
                event_time_ms BIGINT NOT NULL,
                price DOUBLE NOT NULL,
                is_buyer_maker BOOLEAN NOT NULL,
                contracts_qty DOUBLE,
                base_qty DOUBLE,
                quote_qty DOUBLE,
                venue VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                ingest_version VARCHAR NOT NULL
            )"""
        )
        connection.executemany("INSERT INTO vision_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def _trade_archive(tmp_path: Path, trading_date: str, rows: list[str]) -> VisionTradeArchive:
    archive_name = f"BTCUSDT-trades-{trading_date}.zip"
    path = tmp_path / archive_name
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            archive_name.removesuffix(".zip") + ".csv",
            "\n".join(("id,price,qty,quoteQty,time,isBuyerMaker", *rows)) + "\n",
        )
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return VisionTradeArchive(
        path=path,
        archive_url=(
            "https://data.binance.vision/data/futures/um/daily/trades/BTCUSDT/"
            f"{archive_name}"
        ),
        checksum_sha256=checksum,
        trading_date=trading_date,
    )


def test_reducer_persists_ordered_ohlcvwap_and_aggressor_lineage(tmp_path: Path) -> None:
    database = tmp_path / "research.duckdb"
    _trade_database(database, [
        ("um", "BTCUSDT", "2", 60_020, 102.0, True, 2.0, 2.0, 204.0, "binance", "day-one.zip", "a" * 64, "vision-v1"),
        ("um", "BTCUSDT", "1", 10, 100.0, False, 1.0, 1.0, 100.0, "binance", "day-one.zip", "a" * 64, "vision-v1"),
        ("um", "BTCUSDT", "3", 60_040, 101.0, False, 3.0, 3.0, 303.0, "binance", "day-one.zip", "a" * 64, "vision-v1"),
        ("um", "BTCUSDT", "4", 60_040, 103.0, False, 4.0, 4.0, 412.0, "binance", "day-one.zip", "a" * 64, "vision-v1"),
    ])

    result = reduce_vision_trades_to_research_bars(
        ResearchBarRunConfig(database, "btc-january", MarketType.UM, "BTCUSDT")
    )

    assert (result.trade_count, result.bar_count, result.total_volume) == (4, 2, 10.0)
    bars = load_research_bars(database, "btc-january")
    assert [bar.minute_start_time_ms for bar in bars] == [0, 60_000]
    assert bars[0].open == bars[0].high == bars[0].low == bars[0].close == bars[0].vwap == 100.0
    assert (bars[1].open, bars[1].high, bars[1].low, bars[1].close) == (102.0, 103.0, 101.0, 103.0)
    assert bars[1].vwap == pytest.approx(919.0 / 9.0)
    assert (bars[1].buy_volume, bars[1].sell_volume, bars[1].total_volume) == (7.0, 2.0, 9.0)
    assert (bars[1].market, bars[1].symbol, bars[1].source_file, bars[1].source_sha256) == (
        MarketType.UM, "BTCUSDT", "day-one.zip", "a" * 64
    )


def test_reducer_rejects_mixed_source_identity_without_success_manifest(tmp_path: Path) -> None:
    database = tmp_path / "research.duckdb"
    _trade_database(database, [
        ("um", "BTCUSDT", "1", 1, 100.0, False, 1.0, 1.0, 100.0, "binance", "one.zip", "a" * 64, "vision-v1"),
        ("um", "BTCUSDT", "2", 2, 101.0, True, 1.0, 1.0, 101.0, "binance", "two.zip", "b" * 64, "vision-v1"),
    ])

    with pytest.raises(ResearchBarError, match="source day"):
        reduce_vision_trades_to_research_bars(ResearchBarRunConfig(database, "bad-run", "um", "BTCUSDT"))

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            """SELECT count(*) FROM information_schema.tables
               WHERE table_name IN ('research_bar_runs', 'research_bars')"""
        ).fetchone()[0] == 0


def test_reducer_reconciles_each_utc_day_while_retaining_daily_checksums(tmp_path: Path) -> None:
    database = tmp_path / "research.duckdb"
    _trade_database(database, [
        ("um", "BTCUSDT", "1", 59_999, 100.0, False, 1.0, 1.0, 100.0, "binance", "first.zip", "a" * 64, "vision-v1"),
        ("um", "BTCUSDT", "2", 86_400_001, 200.0, True, 2.0, 2.0, 400.0, "binance", "second.zip", "b" * 64, "vision-v1"),
    ])

    result = reduce_vision_trades_to_research_bars(
        ResearchBarRunConfig(database, "two-days", "um", "BTCUSDT")
    )

    assert (result.trade_count, result.bar_count, result.total_volume) == (2, 2, 3.0)
    bars = load_research_bars(database, "two-days")
    assert [(bar.minute_start_time_ms, bar.total_volume, bar.source_sha256) for bar in bars] == [
        (0, 1.0, "a" * 64),
        (86_400_000, 2.0, "b" * 64),
    ]



def test_direct_archives_reduce_natively_with_auditable_source_manifest(tmp_path: Path) -> None:
    database = tmp_path / "direct.duckdb"
    first = _trade_archive(tmp_path, "2026-07-10", [
        "1,100,1,100,1783641600010,false",
        "2,102,2,204,1783641660020,true",
    ])
    second = _trade_archive(tmp_path, "2026-07-11", [
        "3,200,3,600,1783728000010,false",
    ])

    result = reduce_vision_archives_to_research_bars(
        ResearchBarArchiveRunConfig(database, "direct-btc", "um", "BTCUSDT", [first, second])
    )

    assert (result.trade_count, result.bar_count, result.total_volume) == (3, 3, 6.0)
    assert result.duckdb_path == database.resolve()
    assert [(bar.minute_start_time_ms, bar.open, bar.close, bar.total_volume) for bar in load_research_bars(database, "direct-btc")] == [
        (1_783_641_600_000, 100.0, 100.0, 1.0),
        (1_783_641_660_000, 102.0, 102.0, 2.0),
        (1_783_728_000_000, 200.0, 200.0, 3.0),
    ]
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            """SELECT archive_url, source_sha256, raw_trade_count, raw_total_volume,
                      bar_count, bar_total_volume
               FROM research_bar_archive_manifest WHERE run_id = ?
               ORDER BY trading_date""",
            ["direct-btc"],
        ).fetchall() == [
            (first.archive_url, first.checksum_sha256, 2, 3.0, 2, 3.0),
            (second.archive_url, second.checksum_sha256, 1, 3.0, 1, 3.0),
        ]
        assert connection.execute(
            """SELECT count(*) FROM information_schema.tables
               WHERE table_name = 'vision_trades'"""
        ).fetchone()[0] == 0


def test_direct_archive_reduction_rejects_an_empty_verification_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "direct.duckdb"
    wrong_database = tmp_path / "empty.duckdb"
    archive = _trade_archive(tmp_path, "2026-07-10", ["1,100,1,100,1783641600010,false"])
    config = ResearchBarArchiveRunConfig(database, "direct-btc", "um", "BTCUSDT", [archive])
    with duckdb.connect(str(wrong_database)):
        pass

    import volume_mm.research_bars as research_bars

    original_connect = research_bars.duckdb.connect

    def open_wrong_database(
        path: str, *args: object, **kwargs: object
    ) -> duckdb.DuckDBPyConnection:
        if kwargs.get("read_only") is True:
            return original_connect(str(wrong_database), *args, **kwargs)
        return original_connect(path, *args, **kwargs)

    monkeypatch.setattr(research_bars.duckdb, "connect", open_wrong_database)
    with pytest.raises(ResearchBarError, match="not queryable"):
        reduce_vision_archives_to_research_bars(config)




def test_direct_archives_reject_invalid_sql_fields_without_a_source_manifest(tmp_path: Path) -> None:
    database = tmp_path / "invalid-direct.duckdb"
    invalid = _trade_archive(tmp_path, "2026-07-10", [
        "1,100,not-a-decimal,100,1783641600010,false",
    ])

    with pytest.raises(ResearchBarError, match="invalid trade fields"):
        reduce_vision_archives_to_research_bars(
            ResearchBarArchiveRunConfig(database, "invalid-direct", "um", "BTCUSDT", [invalid])
        )

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT count(*) FROM research_bar_archive_manifest WHERE run_id = ?",
            ["invalid-direct"],
        ).fetchone()[0] == 0
def test_direct_archive_resume_keeps_completed_days_after_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "resume.duckdb"
    first = _trade_archive(tmp_path, "2026-07-10", ["1,100,1,100,1783641600010,false"])
    second = _trade_archive(tmp_path, "2026-07-11", ["2,101,2,202,1783728000010,true"])
    config = ResearchBarArchiveRunConfig(database, "resume-btc", "um", "BTCUSDT", [first, second])

    import volume_mm.research_bars as research_bars

    original_copy = research_bars._copy_verified_archive_csv

    def interrupt_after_first(archive: VisionTradeArchive) -> tuple[Path, tuple[str, ...]]:
        if archive == second:
            raise OSError("interrupted while opening second source")
        return original_copy(archive)

    monkeypatch.setattr(research_bars, "_copy_verified_archive_csv", interrupt_after_first)
    with pytest.raises(OSError, match="interrupted"):
        reduce_vision_archives_to_research_bars(config)

    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT count(*) FROM research_bar_archive_manifest WHERE run_id = ?",
            ["resume-btc"],
        ).fetchone()[0] == 1

    monkeypatch.setattr(research_bars, "_copy_verified_archive_csv", original_copy)
    result = reduce_vision_archives_to_research_bars(config)
    assert (result.trade_count, result.bar_count, result.total_volume) == (2, 2, 3.0)
    with duckdb.connect(str(database), read_only=True) as connection:
        assert connection.execute(
            "SELECT count(*) FROM research_bar_archive_manifest WHERE run_id = ?",
            ["resume-btc"],
        ).fetchone()[0] == 2