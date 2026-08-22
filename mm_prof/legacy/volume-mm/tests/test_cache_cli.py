from __future__ import annotations

import hashlib
import io
import json
from datetime import date
from pathlib import Path
from urllib.error import HTTPError

import pytest

from volume_mm import cache_cli
from volume_mm.vision import VisionArchiveClient, checksum_url, daily_trades_url


def _http_not_found(url: str) -> HTTPError:
    return HTTPError(url, 404, "not found", hdrs=None, fp=None)


def test_cache_catalogs_verified_raw_archives_without_opening_trade_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """An invalid ZIP payload proves this command does not materialize or parse trades."""

    raw_archive = b"this deliberately is not a ZIP or CSV payload"
    digest = hashlib.sha256(raw_archive).hexdigest()
    first_day = date(2026, 7, 10)
    first_url = daily_trades_url("BTCUSDT", first_day)
    requested_urls: list[str] = []

    def opener(url: str, *, timeout: float) -> io.BytesIO:
        requested_urls.append(url)
        if url == checksum_url(first_url):
            return io.BytesIO(f"{digest}  {Path(first_url).name}\n".encode())
        if url == first_url:
            return io.BytesIO(raw_archive)
        raise _http_not_found(url)

    client = VisionArchiveClient(tmp_path / "data" / "vision", opener=opener)
    monkeypatch.setattr(cache_cli, "VisionArchiveClient", lambda *_args, **_kwargs: client)
    monkeypatch.chdir(tmp_path)

    assert cache_cli.main([
        "--symbol", "BTCUSDT",
        "--start-date", "2026-07-10",
        "--end-date", "2026-07-11",
        "--archive-dir", "data/vision",
        "--catalog", "results/archive-catalog.json",
    ]) == 0

    catalog = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / "results" / "archive-catalog.json").read_text()) == catalog
    assert catalog["market"] == "um"
    assert catalog["symbol"] == "BTCUSDT"
    assert catalog["start_date"] == "2026-07-10"
    assert catalog["end_date"] == "2026-07-11"
    assert catalog["archives"] == [
        {
            "archive_path": "data/vision/BTCUSDT-trades-2026-07-10.zip",
            "archive_url": first_url,
            "availability": "available",
            "byte_size": len(raw_archive),
            "checksum_byte_size": 96,
            "checksum_path": "data/vision/BTCUSDT-trades-2026-07-10.zip.CHECKSUM",
            "checksum_url": checksum_url(first_url),
            "checksum_verified": True,
            "downloaded": True,
            "sha256": digest,
            "trading_date": "2026-07-10",
            "unavailable_reason": None,
        },
        {
            "archive_path": None,
            "archive_url": daily_trades_url("BTCUSDT", date(2026, 7, 11)),
            "availability": "unavailable",
            "byte_size": None,
            "checksum_byte_size": None,
            "checksum_path": None,
            "checksum_url": checksum_url(daily_trades_url("BTCUSDT", date(2026, 7, 11))),
            "checksum_verified": False,
            "downloaded": False,
            "sha256": None,
            "trading_date": "2026-07-11",
            "unavailable_reason": "archive_not_found",
        },
    ]
    assert requested_urls == [checksum_url(first_url), first_url, checksum_url(daily_trades_url("BTCUSDT", date(2026, 7, 11))), daily_trades_url("BTCUSDT", date(2026, 7, 11))]


def test_cache_reuses_a_verified_archive_without_contacting_vision(tmp_path: Path) -> None:
    raw_archive = b"unparsed source bytes"
    digest = hashlib.sha256(raw_archive).hexdigest()
    day = date(2026, 7, 10)
    url = daily_trades_url("BTCUSDT", day)
    cache = tmp_path / "cache"

    def source_opener(request_url: str, *, timeout: float) -> io.BytesIO:
        if request_url == checksum_url(url):
            return io.BytesIO(f"{digest}  {Path(url).name}\n".encode())
        if request_url == url:
            return io.BytesIO(raw_archive)
        raise AssertionError(f"unexpected URL: {request_url}")

    first_catalog = cache_cli.cache_daily_trade_archives(
        symbol="BTCUSDT",
        start_date=day,
        end_date=day,
        archive_dir=cache,
        client=VisionArchiveClient(cache, opener=source_opener),
    )

    def offline_opener(request_url: str, *, timeout: float) -> io.BytesIO:
        raise AssertionError(f"cache should not contact Vision: {request_url}")

    resumed_catalog = cache_cli.cache_daily_trade_archives(
        symbol="BTCUSDT",
        start_date=day,
        end_date=day,
        archive_dir=cache,
        client=VisionArchiveClient(cache, opener=offline_opener),
    )

    assert first_catalog["archives"][0]["downloaded"] is True  # type: ignore[index]
    assert resumed_catalog["archives"][0]["downloaded"] is False  # type: ignore[index]
    assert resumed_catalog["archives"][0]["sha256"] == digest  # type: ignore[index]


def test_cache_rejects_an_available_archive_without_a_checksum(tmp_path: Path) -> None:
    day = date(2026, 7, 10)
    url = daily_trades_url("BTCUSDT", day)

    def opener(request_url: str, *, timeout: float) -> io.BytesIO:
        if request_url == checksum_url(url):
            raise _http_not_found(request_url)
        if request_url == url:
            return io.BytesIO(b"unverified source bytes")
        raise AssertionError(f"unexpected URL: {request_url}")

    with pytest.raises(cache_cli.CacheCliError, match="lacks a verified checksum"):
        cache_cli.cache_daily_trade_archives(
            symbol="BTCUSDT",
            start_date=day,
            end_date=day,
            archive_dir=tmp_path / "cache",
            client=VisionArchiveClient(tmp_path / "cache", opener=opener),
        )
