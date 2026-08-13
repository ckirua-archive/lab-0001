"""UM → CM Vision fallback on 404."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from zipfile import ZipFile

from mm_prof.vision.client import (
    VisionArchiveStatus,
    build_vision_url,
    fetch_archive,
)
from mm_prof.vision.symbols import cm_symbol_for_um


def _zip_csv(text: str) -> bytes:
    buf = BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr("data.csv", text)
    return buf.getvalue()


def test_cm_symbol_mapping() -> None:
    assert cm_symbol_for_um("BTCUSDT") == "BTCUSD_PERP"


def test_um_404_falls_back_to_cm() -> None:
    um_url = build_vision_url("um", "BTCUSDT", "metrics", day=date(2024, 6, 15))
    cm_url = build_vision_url("cm", "BTCUSD_PERP", "metrics", day=date(2024, 6, 15))
    csv = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2024-06-15 00:00:00,BTCUSD_PERP,1,2,,,,1.0\n"
    )
    payload = _zip_csv(csv)

    def transport(url: str) -> bytes:
        if url == um_url or url.endswith(".CHECKSUM"):
            from urllib.error import HTTPError

            raise HTTPError(url, 404, "missing", hdrs=None, fp=None)  # type: ignore[arg-type]
        if url == cm_url:
            return payload
        raise AssertionError(f"unexpected url {url}")

    archive = fetch_archive(
        "BTCUSDT",
        "metrics",
        day=date(2024, 6, 15),
        transport=transport,
        verify_checksum=True,
    )
    assert archive.status == VisionArchiveStatus.AVAILABLE
    assert archive.market == "cm"
    assert archive.symbol == "BTCUSD_PERP"
    assert archive.csv_bytes is not None


def test_both_missing() -> None:
    from urllib.error import HTTPError

    def transport(url: str) -> bytes:
        raise HTTPError(url, 404, "missing", hdrs=None, fp=None)  # type: ignore[arg-type]

    archive = fetch_archive(
        "BTCUSDT",
        "liquidationSnapshot",
        day=date(2024, 1, 1),
        transport=transport,
        verify_checksum=False,
    )
    assert archive.status == VisionArchiveStatus.MISSING
