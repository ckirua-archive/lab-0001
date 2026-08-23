from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from volume_mm import manifest_cli
from volume_mm.vision import daily_trades_url


def _cached_archive(directory: Path, trading_date: date, payload: bytes) -> Path:
    archive = directory / f"BTCUSDT-trades-{trading_date.isoformat()}.zip"
    archive.write_bytes(payload)
    archive.with_name(f"{archive.name}.CHECKSUM").write_text(
        f"{hashlib.sha256(payload).hexdigest()} {archive.name}\n", encoding="utf-8"
    )
    return archive


def test_manifest_cli_builds_a_deterministic_complete_verified_range_from_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive_dir = tmp_path / "cache"
    archive_dir.mkdir()
    first, second = date(2026, 5, 11), date(2026, 5, 12)
    first_archive = _cached_archive(archive_dir, first, b"first cached ZIP bytes")
    second_archive = _cached_archive(archive_dir, second, b"second cached ZIP bytes")
    # A catalog is deliberately irrelevant; the command verifies the cache bytes itself.
    (tmp_path / "stale-catalog.json").write_text('{"archives": []}', encoding="utf-8")
    output = tmp_path / "results" / "sources.json"
    monkeypatch.chdir(tmp_path)

    assert manifest_cli.main([
        "--symbol", "BTCUSDT",
        "--start-date", first.isoformat(),
        "--end-date", second.isoformat(),
        "--archive-dir", "cache",
        "--manifest", "results/sources.json",
    ]) == 0

    manifest = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text(encoding="utf-8")) == manifest
    assert manifest["schema"] == "binance_vision_um_daily_trade_source_manifest"
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "completed"
    assert manifest["market"] == "um"
    assert manifest["symbol"] == "BTCUSDT"
    assert manifest["start_date"] == first.isoformat()
    assert manifest["end_date"] == second.isoformat()
    assert manifest["archive_count"] == 2
    assert manifest["available_archive_count"] == 2
    assert manifest["total_archive_bytes"] == first_archive.stat().st_size + second_archive.stat().st_size
    assert [source["date"] for source in manifest["sources"]] == [first.isoformat(), second.isoformat()]
    assert [source["archive_url"] for source in manifest["sources"]] == [
        daily_trades_url("BTCUSDT", first),
        daily_trades_url("BTCUSDT", second),
    ]
    assert [source["local_path"] for source in manifest["sources"]] == [
        str(first_archive.resolve()),
        str(second_archive.resolve()),
    ]
    assert all(source["availability"] == "available" and source["checksum_verified"] for source in manifest["sources"])

    first_bytes = output.read_bytes()
    second_manifest = manifest_cli.build_source_manifest(
        symbol="BTCUSDT", start_date=first, end_date=second, archive_dir=archive_dir
    )
    manifest_cli._write_manifest(output, second_manifest)
    assert output.read_bytes() == first_bytes


def test_manifest_cli_recomputes_sidecar_and_archive_consistency_before_publication(tmp_path: Path) -> None:
    archive_dir = tmp_path / "cache"
    archive_dir.mkdir()
    trading_date = date(2026, 5, 11)
    archive = _cached_archive(archive_dir, trading_date, b"original cached ZIP bytes")
    archive.write_bytes(b"tampered cached ZIP bytes")
    output = tmp_path / "sources.json"
    output.write_text("existing manifest\n", encoding="utf-8")

    with pytest.raises(manifest_cli.ManifestCliError, match="checksum does not match sidecar"):
        manifest_cli.build_source_manifest(
            symbol="BTCUSDT", start_date=trading_date, end_date=trading_date, archive_dir=archive_dir
        )

    assert output.read_text(encoding="utf-8") == "existing manifest\n"


def test_manifest_cli_rejects_missing_requested_archive(tmp_path: Path) -> None:
    archive_dir = tmp_path / "cache"
    archive_dir.mkdir()
    first, missing = date(2026, 5, 11), date(2026, 5, 12)
    _cached_archive(archive_dir, first, b"present cached ZIP bytes")

    with pytest.raises(manifest_cli.ManifestCliError, match=f"{missing.isoformat()}: cached archive is missing"):
        manifest_cli.build_source_manifest(
            symbol="BTCUSDT", start_date=first, end_date=missing, archive_dir=archive_dir
        )
