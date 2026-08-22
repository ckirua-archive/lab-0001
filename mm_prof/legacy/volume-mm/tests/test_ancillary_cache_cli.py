from __future__ import annotations

import hashlib
import io
import json
from datetime import date
from pathlib import Path
from urllib.error import HTTPError

import pytest

from volume_mm import ancillary_cache_cli
from volume_mm.vision import (
    VisionArchiveClient,
    checksum_url,
    daily_book_depth_url,
    daily_liquidation_snapshot_url,
)


def _http_not_found(url: str) -> HTTPError:
    return HTTPError(url, 404, "not found", hdrs=None, fp=None)


def test_cache_catalogs_ancillary_families_separately_with_explicit_unavailability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first_day = date(2026, 7, 10)
    second_day = date(2026, 7, 11)
    depth_url = daily_book_depth_url("BTCUSDT", first_day)
    liquidation_url = daily_liquidation_snapshot_url("BTCUSDT", second_day)
    depth_payload = b"not parsed as L2 or BBO"
    liquidation_payload = b"not parsed as a zero liquidation series"
    payloads = {depth_url: depth_payload, liquidation_url: liquidation_payload}
    requested_urls: list[str] = []

    def opener(url: str, *, timeout: float) -> io.BytesIO:
        requested_urls.append(url)
        archive_url = url.removesuffix(".CHECKSUM")
        if archive_url not in payloads:
            raise _http_not_found(url)
        if url.endswith(".CHECKSUM"):
            digest = hashlib.sha256(payloads[archive_url]).hexdigest()
            return io.BytesIO(f"{digest}  {Path(archive_url).name}\n".encode())
        return io.BytesIO(payloads[archive_url])

    client = VisionArchiveClient(tmp_path / "data" / "vision", opener=opener)
    monkeypatch.setattr(ancillary_cache_cli, "VisionArchiveClient", lambda *_args, **_kwargs: client)
    monkeypatch.chdir(tmp_path)

    assert ancillary_cache_cli.main([
        "--symbol", "BTCUSDT",
        "--start-date", first_day.isoformat(),
        "--end-date", second_day.isoformat(),
        "--archive-dir", "data/vision",
        "--catalog", "results/ancillary-catalog.json",
    ]) == 0

    catalog = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / "results" / "ancillary-catalog.json").read_text()) == catalog
    assert catalog["schema"] == "binance_vision_um_ancillary_archive_catalog"
    assert catalog["market"] == "um"
    assert catalog["symbol"] == "BTCUSDT"
    assert catalog["start_date"] == first_day.isoformat()
    assert catalog["end_date"] == second_day.isoformat()

    depth_rows = catalog["families"]["bookDepth"]["archives"]
    assert catalog["families"]["bookDepth"]["data_kind"] == "sampled_aggregate_depth"
    assert depth_rows[0] == {
        "archive_path": "data/vision/BTCUSDT-bookDepth-2026-07-10.zip",
        "archive_url": depth_url,
        "availability": "available",
        "byte_size": len(depth_payload),
        "checksum_byte_size": len(f"{hashlib.sha256(depth_payload).hexdigest()}  {Path(depth_url).name}\n".encode()),
        "checksum_path": "data/vision/BTCUSDT-bookDepth-2026-07-10.zip.CHECKSUM",
        "checksum_url": checksum_url(depth_url),
        "checksum_verified": True,
        "downloaded": True,
        "sha256": hashlib.sha256(depth_payload).hexdigest(),
        "trading_date": first_day.isoformat(),
        "unavailable_reason": None,
    }
    assert depth_rows[1]["trading_date"] == second_day.isoformat()
    assert depth_rows[1]["availability"] == "unavailable"
    assert depth_rows[1]["unavailable_reason"] == "archive_not_found"
    assert all(depth_rows[1][field] is None for field in ("archive_path", "checksum_path", "sha256", "byte_size", "checksum_byte_size"))
    assert depth_rows[1]["checksum_verified"] is False
    assert depth_rows[1]["downloaded"] is False

    liquidation_rows = catalog["families"]["liquidationSnapshot"]["archives"]
    assert catalog["families"]["liquidationSnapshot"]["data_kind"] == "liquidation_orders"
    assert liquidation_rows[0]["availability"] == "unavailable"
    assert liquidation_rows[1]["availability"] == "available"
    assert liquidation_rows[1]["archive_url"] == liquidation_url
    assert liquidation_rows[1]["sha256"] == hashlib.sha256(liquidation_payload).hexdigest()
    assert catalog["families"]["openInterestFunding"] == {
        "source": "openInterestFunding",
        "availability": "unavailable",
        "status": "not_configured",
        "unavailable_reason": "verified_vision_path_not_supplied",
        "archives": [],
    }
    assert requested_urls == [
        checksum_url(daily_book_depth_url("BTCUSDT", first_day)),
        daily_book_depth_url("BTCUSDT", first_day),
        checksum_url(daily_book_depth_url("BTCUSDT", second_day)),
        daily_book_depth_url("BTCUSDT", second_day),
        checksum_url(daily_liquidation_snapshot_url("BTCUSDT", first_day)),
        daily_liquidation_snapshot_url("BTCUSDT", first_day),
        checksum_url(liquidation_url),
        liquidation_url,
    ]


def test_cache_reuses_verified_ancillary_archives_without_contacting_vision(tmp_path: Path) -> None:
    day = date(2026, 7, 10)
    cache = tmp_path / "cache"
    depth_url = daily_book_depth_url("BTCUSDT", day)
    liquidation_url = daily_liquidation_snapshot_url("BTCUSDT", day)
    payloads = {depth_url: b"sampled depth", liquidation_url: b"liquidation orders"}

    def source_opener(url: str, *, timeout: float) -> io.BytesIO:
        archive_url = url.removesuffix(".CHECKSUM")
        if url.endswith(".CHECKSUM"):
            return io.BytesIO(f"{hashlib.sha256(payloads[archive_url]).hexdigest()}  {Path(archive_url).name}\n".encode())
        return io.BytesIO(payloads[archive_url])

    first = ancillary_cache_cli.cache_daily_ancillary_archives(
        symbol="BTCUSDT", start_date=day, end_date=day, archive_dir=cache,
        client=VisionArchiveClient(cache, opener=source_opener),
    )

    def offline_opener(url: str, *, timeout: float) -> io.BytesIO:
        raise AssertionError(f"cache should not contact Vision: {url}")

    resumed = ancillary_cache_cli.cache_daily_ancillary_archives(
        symbol="BTCUSDT", start_date=day, end_date=day, archive_dir=cache,
        client=VisionArchiveClient(cache, opener=offline_opener),
    )

    for family in ("bookDepth", "liquidationSnapshot"):
        assert first["families"][family]["archives"][0]["downloaded"] is True
        assert resumed["families"][family]["archives"][0]["downloaded"] is False
        assert resumed["families"][family]["archives"][0]["checksum_verified"] is True


def test_cache_rejects_available_ancillary_archive_without_checksum(tmp_path: Path) -> None:
    day = date(2026, 7, 10)
    depth_url = daily_book_depth_url("BTCUSDT", day)

    def opener(url: str, *, timeout: float) -> io.BytesIO:
        if url == checksum_url(depth_url):
            raise _http_not_found(url)
        if url == depth_url:
            return io.BytesIO(b"unverified depth source")
        raise AssertionError(f"unexpected URL: {url}")

    with pytest.raises(ancillary_cache_cli.AncillaryCacheCliError, match="lacks a verified checksum"):
        ancillary_cache_cli.cache_daily_ancillary_archives(
            symbol="BTCUSDT", start_date=day, end_date=day, archive_dir=tmp_path / "cache",
            client=VisionArchiveClient(tmp_path / "cache", opener=opener),
        )
