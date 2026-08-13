from __future__ import annotations

from datetime import date
from io import BytesIO
from zipfile import ZipFile

import pytest

from edge_res.um_vision import (
    UmVisionArchiveSchemaError,
    UmVisionArchiveStatus,
    build_um_daily_url,
    fetch_um_daily_archive,
)


class Response:
    def __init__(self, status: int, payload: bytes = b"") -> None:
        self.status = status
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def zip_csv(name: str, contents: bytes) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(name, contents)
    return output.getvalue()


def test_constructs_exact_um_daily_urls() -> None:
    assert build_um_daily_url("BTCUSDT", "2024-01-02", "aggTrades") == (
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/"
        "BTCUSDT-aggTrades-2024-01-02.zip"
    )
    assert build_um_daily_url("BTCUSDT", date(2024, 1, 2), "bookDepth") == (
        "https://data.binance.vision/data/futures/um/daily/bookDepth/BTCUSDT/"
        "BTCUSDT-bookDepth-2024-01-02.zip"
    )
    assert build_um_daily_url("BTCUSDT", "2024-01-02", "liquidationSnapshot") == (
        "https://data.binance.vision/data/futures/um/daily/liquidationSnapshot/BTCUSDT/"
        "BTCUSDT-liquidationSnapshot-2024-01-02.zip"
    )


def test_downloads_and_decodes_the_csv_member() -> None:
    payload = zip_csv("BTCUSDT-aggTrades-2024-01-02.csv", b"a,b\n1,2\n")
    requests: list[str] = []

    def transport(url: str) -> Response:
        requests.append(url)
        return Response(200, payload)

    result = fetch_um_daily_archive("BTCUSDT", "2024-01-02", "aggTrades", transport=transport)

    assert requests == [
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/"
        "BTCUSDT-aggTrades-2024-01-02.zip"
    ]
    assert result.status is UmVisionArchiveStatus.AVAILABLE
    assert result.day == date(2024, 1, 2)
    assert result.dataset == "aggTrades"
    assert result.member_name == "BTCUSDT-aggTrades-2024-01-02.csv"
    assert result.csv_bytes == b"a,b\n1,2\n"


def test_returns_explicit_missing_result_for_a_404_archive() -> None:
    result = fetch_um_daily_archive(
        "BTCUSDT",
        "2024-01-02",
        "bookDepth",
        transport=lambda _: Response(404),
    )

    assert result.status is UmVisionArchiveStatus.MISSING
    assert result.csv_bytes is None
    assert result.member_name is None
    assert result.url.endswith("/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2024-01-02.zip")


def test_rejects_bad_zip_as_a_schema_error() -> None:
    with pytest.raises(UmVisionArchiveSchemaError, match="readable ZIP"):
        fetch_um_daily_archive(
            "BTCUSDT",
            "2024-01-02",
            "liquidationSnapshot",
            transport=lambda _: Response(200, b"not-a-zip"),
        )


@pytest.mark.parametrize(
    ("symbol", "day"),
    [
        ("BTC/USDT", "2024-01-02"),
        ("BTCUSDT", "2024/01/02"),
        ("BTCUSDT", "2024-02-30"),
    ],
)
def test_rejects_unsafe_symbols_and_dates(symbol: str, day: str) -> None:
    with pytest.raises(ValueError):
        build_um_daily_url(symbol, day, "aggTrades")
