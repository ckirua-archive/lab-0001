from __future__ import annotations

import hashlib
import io
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from volume_mm.metrics_funding_cache import (
    MetricsFundingCacheError,
    cache_metrics_funding_archives,
    daily_metrics_url,
    iter_cached_oi_funding_rows,
    load_cached_oi_funding,
    monthly_funding_rate_url,
)
from volume_mm.vision import VisionArchiveClient, checksum_url


def _zip_csv(name: str, content: str) -> bytes:
    payload = io.BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(name, content)
    return payload.getvalue()


def _not_found(url: str) -> HTTPError:
    return HTTPError(url, 404, "not found", hdrs=None, fp=None)


def test_cache_preserves_daily_metrics_monthly_funding_and_explicit_august_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    july_day = date(2026, 7, 31)
    august_day = date(2026, 8, 1)
    july_metrics_url = daily_metrics_url("BTCUSDT", july_day)
    august_metrics_url = daily_metrics_url("BTCUSDT", august_day)
    july_funding_url = monthly_funding_rate_url("BTCUSDT", "2026-07")
    august_funding_url = monthly_funding_rate_url("BTCUSDT", "2026-08")
    payloads = {
        july_metrics_url: _zip_csv(
            "BTCUSDT-metrics-2026-07-31.csv",
            "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
            "2026-07-31 23:55:00,BTCUSDT,100.25,1100.50,1.1,1.2,1.3,1.4\n",
        ),
        august_metrics_url: _zip_csv(
            "BTCUSDT-metrics-2026-08-01.csv",
            "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
            "2026-08-01 00:00:00,BTCUSDT,101.25,1110.50,1.1,1.2,1.3,1.4\n",
        ),
        july_funding_url: _zip_csv(
            "BTCUSDT-fundingRate-2026-07.csv",
            "calc_time,funding_interval_hours,last_funding_rate\n"
            "1785542400000,8,0.00010000\n"
            "1785571200000,8,0.00020000\n",
        ),
    }
    requested: list[str] = []

    def opener(url: str, *, timeout: float) -> io.BytesIO:
        requested.append(url)
        archive_url = url.removesuffix(".CHECKSUM")
        if archive_url not in payloads:
            raise _not_found(url)
        if url.endswith(".CHECKSUM"):
            digest = hashlib.sha256(payloads[archive_url]).hexdigest()
            return io.BytesIO(f"{digest}  {Path(archive_url).name}\n".encode())
        return io.BytesIO(payloads[archive_url])

    monkeypatch.chdir(tmp_path)
    catalog = cache_metrics_funding_archives(
        symbol="BTCUSDT",
        start_date=july_day,
        end_date=august_day,
        archive_dir="cache",
        client=VisionArchiveClient("cache", opener=opener),
    )

    assert catalog["schema"] == "binance_vision_um_metrics_funding_archive_catalog"
    assert catalog["market"] == "um"
    metrics = catalog["families"]["metrics"]
    assert metrics["cadence"] == "daily"
    assert [row["trading_date"] for row in metrics["archives"]] == ["2026-07-31", "2026-08-01"]
    assert metrics["archives"][0]["raw_header"] == [
        "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ]
    assert metrics["archives"][0]["native_timestamp_field"] == "create_time"
    assert metrics["archives"][0]["row_count"] == 1
    assert metrics["archives"][0]["sha256"] == hashlib.sha256(payloads[july_metrics_url]).hexdigest()
    assert metrics["archives"][0]["checksum_verified"] is True

    funding = catalog["families"]["fundingRate"]
    assert funding["cadence"] == "monthly"
    assert [row["trading_month"] for row in funding["archives"]] == ["2026-07", "2026-08"]
    assert funding["archives"][0]["raw_header"] == ["calc_time", "funding_interval_hours", "last_funding_rate"]
    assert funding["archives"][0]["native_timestamp_field"] == "calc_time"
    assert funding["archives"][0]["row_count"] == 2
    august = funding["archives"][1]
    assert august["availability"] == "unavailable"
    assert august["unavailable_reason"] == "archive_not_found"
    assert all(august[field] is None for field in ("archive_path", "checksum_path", "sha256", "raw_header", "row_count"))
    assert august["checksum_verified"] is False

    rows = list(iter_cached_oi_funding_rows(catalog, root=tmp_path))
    assert [(row["create_time"], row["timestamp"]) for row in rows[:2]] == [
        ("2026-07-31 23:55:00", "1785542100000"),
        ("2026-08-01 00:00:00", "1785542400000"),
    ]
    assert [row["calc_time"] for row in rows[2:]] == ["1785542400000", "1785571200000"]
    assert [row["timestamp"] for row in rows[2:]] == ["1785542400000", "1785571200000"]

    observations = load_cached_oi_funding(catalog, root=tmp_path)
    assert len(observations) == 4
    assert [item.event_time_ms for item in observations] == [1785542100000, 1785542400000, 1785542400000, 1785571200000]
    assert [item.open_interest_base_qty for item in observations] == [100.25, 101.25, None, None]
    assert [item.funding_rate for item in observations] == [None, None, 0.0001, 0.0002]
    assert {item.source_sha256 for item in observations} == {
        hashlib.sha256(payloads[july_metrics_url]).hexdigest(),
        hashlib.sha256(payloads[august_metrics_url]).hexdigest(),
        hashlib.sha256(payloads[july_funding_url]).hexdigest(),
    }
    assert checksum_url(august_funding_url) in requested
    assert august_funding_url in requested


def test_cache_rejects_available_archive_without_a_verified_checksum(tmp_path: Path) -> None:
    day = date(2026, 7, 31)
    metrics_url = daily_metrics_url("BTCUSDT", day)
    payload = _zip_csv(
        "BTCUSDT-metrics-2026-07-31.csv",
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-07-31 00:00:00,BTCUSDT,1,2,3,4,5,6\n",
    )

    def opener(url: str, *, timeout: float) -> io.BytesIO:
        if url == checksum_url(metrics_url):
            raise _not_found(url)
        if url == metrics_url:
            return io.BytesIO(payload)
        raise _not_found(url)

    with pytest.raises(MetricsFundingCacheError, match="lacks a verified checksum"):
        cache_metrics_funding_archives(
            symbol="BTCUSDT",
            start_date=day,
            end_date=day,
            archive_dir=tmp_path / "cache",
            client=VisionArchiveClient(tmp_path / "cache", opener=opener),
        )
