from __future__ import annotations

import hashlib
import io
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from volume_mm.constants import MarketType


from volume_mm.vision import (
    ArchiveStatus,
    ChecksumError,
    VisionArchiveClient,
    daily_book_depth_url,
    daily_liquidation_snapshot_url,
    daily_trades_url,
    iter_zip_csv_rows,
    monthly_trades_url,
    open_zip_csv,
    parse_checksum_sidecar,
)


def test_um_and_cm_archive_url_patterns_are_deterministic() -> None:
    um_root = "https://data.binance.vision/data/futures/um/"
    cm_root = "https://data.binance.vision/data/futures/cm/"

    assert daily_trades_url("BTCUSDT", "2024-02-03") == (
        um_root + "daily/trades/BTCUSDT/BTCUSDT-trades-2024-02-03.zip"
    )
    assert daily_trades_url("BTCUSDT", "2024-02-03", market_type=MarketType.UM) == (
        um_root + "daily/trades/BTCUSDT/BTCUSDT-trades-2024-02-03.zip"
    )
    assert monthly_trades_url("BTCUSDT", "2024-02") == (
        um_root + "monthly/trades/BTCUSDT/BTCUSDT-trades-2024-02.zip"
    )
    assert daily_book_depth_url("BTCUSDT", "2024-02-03") == (
        um_root + "daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2024-02-03.zip"
    )
    assert daily_liquidation_snapshot_url("BTCUSDT", "2024-02-03") == (
        um_root + "daily/liquidationSnapshot/BTCUSDT/BTCUSDT-liquidationSnapshot-2024-02-03.zip"
    )

    assert daily_trades_url("BTCUSD_PERP", "2024-02-03", market_type=MarketType.CM) == (
        cm_root + "daily/trades/BTCUSD_PERP/BTCUSD_PERP-trades-2024-02-03.zip"
    )
    assert monthly_trades_url("BTCUSD_PERP", "2024-02", market_type=MarketType.CM) == (
        cm_root + "monthly/trades/BTCUSD_PERP/BTCUSD_PERP-trades-2024-02.zip"
    )
    assert daily_book_depth_url("BTCUSD_PERP", "2024-02-03", market_type=MarketType.CM) == (
        cm_root + "daily/bookDepth/BTCUSD_PERP/BTCUSD_PERP-bookDepth-2024-02-03.zip"
    )
    assert daily_liquidation_snapshot_url("BTCUSD_PERP", "2024-02-03", market_type=MarketType.CM) == (
        cm_root + "daily/liquidationSnapshot/BTCUSD_PERP/BTCUSD_PERP-liquidationSnapshot-2024-02-03.zip"
    )


def test_archive_urls_reject_non_market_type_values() -> None:
    with pytest.raises(ValueError, match="market_type"):
        daily_trades_url("BTCUSDT", "2024-02-03", market_type="um")  # type: ignore[arg-type]


def test_checksum_parser_accepts_binance_format_and_rejects_wrong_archive() -> None:
    digest = "a" * 64
    assert parse_checksum_sidecar(f"{digest}  BTCUSDT-trades-2024-02-03.zip\n", archive_name="BTCUSDT-trades-2024-02-03.zip") == digest
    with pytest.raises(ChecksumError, match="different archive"):
        parse_checksum_sidecar(f"{digest}  other.zip", archive_name="BTCUSDT-trades-2024-02-03.zip")
    with pytest.raises(ChecksumError, match="SHA-256"):
        parse_checksum_sidecar("not-a-digest  archive.zip")


def test_open_zip_csv_streams_the_single_csv_payload(tmp_path: Path) -> None:
    archive = tmp_path / "trades.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        output.writestr("BTCUSDT-trades-2024-02-03.csv", "id,price\n1,42.5\n")

    with open_zip_csv(archive) as text:
        assert text.read() == "id,price\n1,42.5\n"
    assert list(iter_zip_csv_rows(archive)) == [("id", "price"), ("1", "42.5")]


def test_missing_cm_archive_is_unavailable_coverage_not_empty_activity(tmp_path: Path) -> None:
    def missing(url: str, *, timeout: float) -> io.BytesIO:
        archive_url = (
            "https://data.binance.vision/data/futures/cm/"
            "daily/liquidationSnapshot/BTCUSD_PERP/BTCUSD_PERP-liquidationSnapshot-2024-02-03.zip"
        )
        assert url in {archive_url, f"{archive_url}.CHECKSUM"}
        raise HTTPError(url, 404, "Not Found", {}, None)

    result = VisionArchiveClient(tmp_path, opener=missing).fetch_daily_liquidation_snapshot(
        "BTCUSD_PERP", "2024-02-03", market_type=MarketType.CM
    )

    assert result.path is None
    assert result.downloaded is False
    assert result.coverage.status is ArchiveStatus.UNAVAILABLE
    assert result.coverage.availability_reason == "archive_not_found"
    assert result.coverage.requested_start_ms == 1_706_918_400_000
    assert result.coverage.requested_end_ms == 1_707_004_800_000


def test_verified_cached_archive_is_not_overwritten(tmp_path: Path) -> None:
    archive_url = daily_trades_url("BTCUSDT", "2024-02-03")
    archive = tmp_path / "BTCUSDT-trades-2024-02-03.zip"
    archive.write_bytes(b"already verified")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (tmp_path / f"{archive.name}.CHECKSUM").write_text(f"{digest}  {archive.name}\n", encoding="ascii")

    def must_not_open(url: str, *, timeout: float) -> io.BytesIO:
        raise AssertionError(f"network unexpectedly called for {url}")

    result = VisionArchiveClient(tmp_path, opener=must_not_open).download_archive(
        archive_url,
        source="trades",
        symbol="BTCUSDT",
        requested_start_ms=1,
        requested_end_ms=2,
    )

    assert result.path == archive
    assert result.checksum_verified is True
    assert result.downloaded is False
    assert archive.read_bytes() == b"already verified"

def test_download_validates_available_checksum_sidecar(tmp_path: Path) -> None:
    source_archive = tmp_path / "source.zip"
    with ZipFile(source_archive, "w", compression=ZIP_DEFLATED) as output:
        output.writestr("BTCUSDT-trades-2024-02-03.csv", "id,price\n1,42.5\n")
    archive_bytes = source_archive.read_bytes()
    digest = hashlib.sha256(archive_bytes).hexdigest()
    archive_url = daily_trades_url("BTCUSDT", "2024-02-03")

    def open_fixture(url: str, *, timeout: float) -> io.BytesIO:
        if url.endswith(".CHECKSUM"):
            return io.BytesIO(f"{digest}  BTCUSDT-trades-2024-02-03.zip\n".encode())
        assert url == archive_url
        return io.BytesIO(archive_bytes)

    destination = tmp_path / "cache"
    result = VisionArchiveClient(destination, opener=open_fixture).fetch_daily_trades("BTCUSDT", "2024-02-03")

    assert result.checksum_sha256 == digest
    assert result.checksum_verified is True
    assert result.downloaded is True
    assert result.path is not None
    assert hashlib.sha256(result.path.read_bytes()).hexdigest() == digest
