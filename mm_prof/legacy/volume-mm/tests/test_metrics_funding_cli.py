from __future__ import annotations

import hashlib
import io
import json
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from volume_mm import metrics_funding_cli
from volume_mm.metrics_funding_cache import daily_metrics_url, monthly_funding_rate_url
from volume_mm.vision import VisionArchiveClient, checksum_url


def _zip_csv(name: str, content: str) -> bytes:
    payload = io.BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(name, content)
    return payload.getvalue()


def _not_found(url: str) -> HTTPError:
    return HTTPError(url, 404, "not found", hdrs=None, fp=None)


def test_cli_caches_inclusive_metrics_and_monthly_funding_with_august_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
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
            "calc_time,funding_interval_hours,last_funding_rate\n1785542400000,8,0.00010000\n",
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

    client = VisionArchiveClient(tmp_path / "cache", opener=opener)
    monkeypatch.setattr(metrics_funding_cli, "VisionArchiveClient", lambda *_args, **_kwargs: client)
    monkeypatch.chdir(tmp_path)

    assert metrics_funding_cli.main([
        "--symbol", "BTCUSDT",
        "--start-date", july_day.isoformat(),
        "--end-date", august_day.isoformat(),
        "--archive-dir", "cache",
        "--catalog", "results/metrics-funding.json",
    ]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "catalog": "results/metrics-funding.json",
        "families": {
            "fundingRate": {"available": 1, "unavailable": 1},
            "metrics": {"available": 2, "unavailable": 0},
        },
    }

    catalog_path = tmp_path / "results" / "metrics-funding.json"
    catalog_text = catalog_path.read_text()
    assert catalog_text == json.dumps(json.loads(catalog_text), sort_keys=True) + "\n"
    catalog = json.loads(catalog_text)
    assert [entry["trading_date"] for entry in catalog["families"]["metrics"]["archives"]] == [
        july_day.isoformat(),
        august_day.isoformat(),
    ]
    august_funding = catalog["families"]["fundingRate"]["archives"][1]
    assert august_funding == {
        "archive_path": None,
        "archive_url": august_funding_url,
        "availability": "unavailable",
        "byte_size": None,
        "checksum_byte_size": None,
        "checksum_path": None,
        "checksum_url": checksum_url(august_funding_url),
        "checksum_verified": False,
        "downloaded": False,
        "native_timestamp_field": None,
        "raw_header": None,
        "row_count": None,
        "sha256": None,
        "trading_month": "2026-08",
        "unavailable_reason": "archive_not_found",
    }
    assert august_funding_url in requested
    assert checksum_url(august_funding_url) in requested


def test_cli_rejects_cache_artifacts_outside_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(metrics_funding_cli.MetricsFundingCliError, match="archive directory must be project-local"):
        metrics_funding_cli.cache_metrics_funding(
            symbol="BTCUSDT",
            start_date=date(2026, 7, 31),
            end_date=date(2026, 7, 31),
            archive_dir=tmp_path.parent / "outside-cache",
            catalog_path="results/catalog.json",
        )
