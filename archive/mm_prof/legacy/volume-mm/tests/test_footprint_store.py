from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import duckdb
import pytest

from volume_mm.footprint_store import (
    FootprintGrid,
    FootprintStoreConfig,
    FootprintStoreError,
    FootprintStoreQualityError,
    reduce_verified_um_footprints,
)
from volume_mm.vision import checksum_url, daily_trades_url


def _archive(directory: Path, day: date, rows: list[str]) -> tuple[Path, str]:
    archive = directory / f"BTCUSDT-trades-{day.isoformat()}.zip"
    payload = "id,price,qty,quoteQty,time,isBuyerMaker\n" + "\n".join(rows) + "\n"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr(archive.with_suffix(".csv").name, payload)
    return archive, sha256(archive.read_bytes()).hexdigest()


def _manifest(tmp_path: Path, archives: list[tuple[date, Path, str]]) -> Path:
    sources = []
    for day, archive, digest in archives:
        url = daily_trades_url("BTCUSDT", day)
        sources.append({
            "date": day.isoformat(),
            "availability": "available",
            "checksum_verified": True,
            "archive_url": url,
            "checksum_url": checksum_url(url),
            "checksum_sha256": digest,
            "local_path": str(archive),
        })
    payload = {
        "status": "completed",
        "market": "um",
        "symbol": "BTCUSDT",
        "start_date": archives[0][0].isoformat(),
        "end_date": archives[-1][0].isoformat(),
        "sources": sources,
    }
    path = tmp_path / "source-manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_reduces_verified_archives_into_queryable_time_and_tick_footprints(tmp_path: Path) -> None:
    first, second = date(2026, 7, 10), date(2026, 7, 11)
    archives_dir = tmp_path / "archives"
    archives_dir.mkdir()
    first_archive = _archive(archives_dir, first, [
        "1,100,2,200,1783641600000,false",
        "2,100,1,100,1783641600100,true",
        "3,101,4,404,1783641600200,false",
    ])
    second_archive = _archive(archives_dir, second, [
        "4,101,3,303,1783728000000,true",
        "5,102,6,612,1783728000100,false",
    ])
    config = FootprintStoreConfig(
        source_manifest=_manifest(tmp_path, [(first, *first_archive), (second, *second_archive)]),
        database_path=tmp_path / "footprints.duckdb",
        source_run_id="um-verified-run",
        grids=(FootprintGrid("minute", "time", 60_000, 1.0), FootprintGrid("two-trades", "tick_count", 2, 1.0)),
        imbalance_ratio=2.0,
        minimum_stack_length=2,
    )

    run = reduce_verified_um_footprints(config)

    assert (run.symbol, run.source_count, run.trade_count, run.base_volume) == ("BTCUSDT", 2, 5, pytest.approx(16.0))
    with duckdb.connect(str(config.database_path), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM footprint_source_manifest").fetchone() == (2,)
        assert connection.execute("SELECT source_key, raw_trade_count, raw_base_volume FROM footprint_source_manifest ORDER BY source_key").fetchall() == [
            (0, 3, pytest.approx(7.0)), (1, 2, pytest.approx(9.0)),
        ]
        assert connection.execute("""
            SELECT bar_definition_id, bar_sequence, bar_start_time_ms, trade_count,
                   buy_base_volume, sell_base_volume, delta, cumulative_delta
            FROM footprint_bars ORDER BY bar_definition_id, bar_sequence
        """).fetchall() == [
            ("minute", 29727360, 1783641600000, 3, 6.0, 1.0, 5.0, 5.0),
            ("minute", 29728800, 1783728000000, 2, 6.0, 3.0, 3.0, 8.0),
            ("two-trades", 0, 1783641600000, 2, 2.0, 1.0, 1.0, 1.0),
            ("two-trades", 1, 1783641600200, 2, 4.0, 3.0, 1.0, 2.0),
            ("two-trades", 2, 1783728000100, 1, 6.0, 0.0, 6.0, 8.0),
        ]
        assert connection.execute("""
            SELECT price_tick, buy_base_volume, sell_base_volume, delta, imbalance_side
            FROM footprint_cells
            WHERE bar_definition_id = 'minute' AND bar_start_time_ms = 1783641600000
            ORDER BY price_tick
        """).fetchall() == [(100, 2.0, 1.0, 1.0, "buy"), (101, 4.0, 0.0, 4.0, "buy")]
        assert connection.execute("""
            SELECT source_key, bar_definition_id, raw_trade_count, cell_trade_count,
                   raw_base_volume, cell_base_volume
            FROM footprint_source_reconciliation ORDER BY bar_definition_id, source_key
        """).fetchall() == [
            (0, "minute", 3, 3, 7.0, 7.0), (1, "minute", 2, 2, 9.0, 9.0),
            (0, "two-trades", 3, 3, 7.0, 7.0), (1, "two-trades", 2, 2, 9.0, 9.0),
        ]
        source_json = connection.execute("SELECT source_json FROM footprint_source_manifest WHERE source_key = 0").fetchone()
        assert source_json is not None
        assert json.loads(source_json[0])["checksum_sha256"] == first_archive[1]


def test_decimal_volume_reconciles_across_cell_and_bar_boundaries(tmp_path: Path) -> None:
    """Cell and bar regrouping must not change decimal archive quantities."""

    day = date(2026, 7, 10)
    archives = tmp_path / "archives"
    archives.mkdir()
    archive = _archive(archives, day, [
        "1,100,0.1,10,1783641600000,false",
        "2,101,0.2,20.2,1783641600001,true",
        "3,102,0.3,30.6,1783641600002,false",
        "4,103,0.1,10.3,1783641600003,true",
        "5,104,0.2,20.8,1783641600004,false",
    ])
    config = FootprintStoreConfig(
        _manifest(tmp_path, [(day, *archive)]),
        tmp_path / "footprints.duckdb",
        "decimal-boundaries",
        (
            FootprintGrid("two-milliseconds", "time", 2, 1.0),
            FootprintGrid("two-trades", "tick_count", 2, 1.0),
        ),
    )

    reduce_verified_um_footprints(config)

    expected = Decimal("0.9")
    with duckdb.connect(str(config.database_path), read_only=True) as connection:
        assert connection.execute("""
            SELECT bar_definition_id, sum(raw_base_volume), sum(cell_base_volume)
            FROM footprint_source_reconciliation
            GROUP BY bar_definition_id
            ORDER BY bar_definition_id
        """).fetchall() == [
            ("two-milliseconds", expected, expected),
            ("two-trades", expected, expected),
        ]
        assert connection.execute("""
            WITH bars AS (
                SELECT bar_definition_id, sum(base_volume) AS base_volume
                FROM footprint_bars
                GROUP BY bar_definition_id
            ), cells AS (
                SELECT bar_definition_id,
                       sum(buy_base_volume + sell_base_volume) AS base_volume
                FROM footprint_cells
                GROUP BY bar_definition_id
            )
            SELECT bars.bar_definition_id, bars.base_volume, cells.base_volume
            FROM bars JOIN cells USING (bar_definition_id)
            ORDER BY bar_definition_id
        """).fetchall() == [
            ("two-milliseconds", expected, expected),
            ("two-trades", expected, expected),
        ]

def test_rejects_unverified_lineage_before_reducing(tmp_path: Path) -> None:
    day = date(2026, 7, 10)
    archives = tmp_path / "archives"
    archives.mkdir()
    archive, digest = _archive(archives, day, ["1,100,1,100,1783641600000,false"])
    manifest = _manifest(tmp_path, [(day, archive, digest)])
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["sources"][0]["checksum_verified"] = False
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    config = FootprintStoreConfig(manifest, tmp_path / "footprints.duckdb", "bad-lineage", (FootprintGrid("minute", "time", 60_000, 1.0),))

    with pytest.raises(FootprintStoreQualityError, match="verified available"):
        reduce_verified_um_footprints(config)


def test_source_run_ids_are_immutable(tmp_path: Path) -> None:
    day = date(2026, 7, 10)
    archives = tmp_path / "archives"
    archives.mkdir()
    archive, digest = _archive(archives, day, ["1,100,1,100,1783641600000,false"])
    config = FootprintStoreConfig(_manifest(tmp_path, [(day, archive, digest)]), tmp_path / "footprints.duckdb", "once", (FootprintGrid("minute", "time", 60_000, 1.0),))

    reduce_verified_um_footprints(config)
    with pytest.raises(FootprintStoreError, match="already exists"):
        reduce_verified_um_footprints(config)
