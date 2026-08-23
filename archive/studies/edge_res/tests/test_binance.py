from __future__ import annotations

from datetime import UTC, datetime
import json
from urllib.parse import parse_qs, urlparse

import polars as pl
import pytest

from edge_res.binance import fetch_aggregate_trades


class Response:
    def __init__(self, status: int, payload: object) -> None:
        self.status = status
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload


def trade(trade_id: int, timestamp: int = 1_704_067_200_123) -> dict[str, object]:
    return {
        "a": trade_id,
        "p": "42000.125",
        "q": "0.250",
        "f": trade_id * 2,
        "l": trade_id * 2 + 1,
        "T": timestamp,
        "m": trade_id % 2 == 0,
    }


def range_bounds() -> tuple[datetime, datetime]:
    return (
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 1, 2, tzinfo=UTC),
    )


def test_constructs_bounded_then_cursor_request_and_normalizes_fields() -> None:
    requests: list[dict[str, list[str]]] = []
    _, end = range_bounds()

    def transport(url: str) -> Response:
        requests.append(parse_qs(urlparse(url).query))
        return Response(200, [trade(7)] if len(requests) == 1 else [trade(8, 1_704_153_600_000)])

    frame = fetch_aggregate_trades("BTCUSDT", *range_bounds(), transport=transport)

    assert requests == [
        {
            "symbol": ["BTCUSDT"],
            "startTime": ["1704067200000"],
            "endTime": ["1704153600000"],
            "limit": ["1000"],
        },
        {
            "symbol": ["BTCUSDT"],
            "fromId": ["8"],
            "limit": ["1000"],
        },
    ]
    assert frame.columns == [
        "symbol",
        "trade_id",
        "ts",
        "price",
        "quantity",
        "is_buyer_maker",
        "best_bid",
        "best_ask",
    ]
    assert frame.schema == {
        "symbol": pl.String,
        "trade_id": pl.Int64,
        "ts": pl.Datetime("us", time_zone="UTC"),
        "price": pl.Float64,
        "quantity": pl.Float64,
        "is_buyer_maker": pl.Boolean,
        "best_bid": pl.Float64,
        "best_ask": pl.Float64,
    }
    assert frame.row(0, named=True) == {
        "symbol": "BTCUSDT",
        "trade_id": 7,
        "ts": datetime(2024, 1, 1, 0, 0, 0, 123000, tzinfo=UTC),
        "price": 42000.125,
        "quantity": 0.25,
        "is_buyer_maker": False,
        "best_bid": None,
        "best_ask": None,
    }

def test_cursor_paginates_across_shared_millisecond_and_excludes_end() -> None:
    requests: list[dict[str, list[str]]] = []
    range_start_ms = 1_704_067_200_000
    end_ms = range_start_ms + 100
    first_page = [
        trade(1, range_start_ms + 10),
        trade(2, range_start_ms + 11),
        trade(3, range_start_ms + 11),
    ]
    second_page = [
        trade(4, range_start_ms + 11),
        trade(5, range_start_ms + 12),
        trade(6, end_ms),
    ]

    def transport(url: str) -> Response:
        requests.append(parse_qs(urlparse(url).query))
        return Response(200, first_page if len(requests) == 1 else second_page)

    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 1, 1, 0, 0, 0, 100000, tzinfo=UTC)
    frame = fetch_aggregate_trades(
        "BTCUSDT", start, end, transport=transport, page_size=len(first_page)
    )

    assert requests == [
        {
            "symbol": ["BTCUSDT"],
            "startTime": [str(range_start_ms)],
            "endTime": [str(end_ms)],
            "limit": ["3"],
        },
        {
            "symbol": ["BTCUSDT"],
            "fromId": ["4"],
            "limit": ["3"],
        },
    ]
    assert frame.get_column("trade_id").to_list() == [1, 2, 3, 4, 5]

@pytest.mark.parametrize(
    ("start", "end"),
    [
        (datetime(2024, 1, 1), datetime(2024, 1, 2, tzinfo=UTC)),
        (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)),
        (datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC)),
    ],
)
def test_rejects_invalid_utc_ranges(start: datetime, end: datetime) -> None:
    with pytest.raises(ValueError):
        fetch_aggregate_trades("BTCUSDT", start, end, transport=lambda _: Response(200, []))


def test_rejects_page_sizes_above_binance_maximum() -> None:
    start, end = range_bounds()
    with pytest.raises(ValueError, match="1000"):
        fetch_aggregate_trades(
            "BTCUSDT",
            start,
            end,
            page_size=1_001,
            transport=lambda _: Response(200, []),
        )


def test_rejects_http_and_malformed_schema_responses() -> None:
    start, end = range_bounds()
    with pytest.raises(RuntimeError, match="HTTP status"):
        fetch_aggregate_trades("BTCUSDT", start, end, transport=lambda _: Response(429, []))
    with pytest.raises(RuntimeError, match="missing required fields"):
        fetch_aggregate_trades("BTCUSDT", start, end, transport=lambda _: Response(200, [{"a": 1}]))
    with pytest.raises(RuntimeError, match="invalid JSON"):
        fetch_aggregate_trades("BTCUSDT", start, end, transport=lambda _: b"not-json")


def test_rejects_nonadvancing_full_cursor_page() -> None:
    requests: list[dict[str, list[str]]] = []
    range_start_ms = 1_704_067_200_000
    full_page = [trade(1, range_start_ms + 10), trade(2, range_start_ms + 11)]

    def transport(url: str) -> Response:
        requests.append(parse_qs(urlparse(url).query))
        return Response(200, full_page)

    with pytest.raises(RuntimeError, match="without advancing the aggregate-trade cursor"):
        fetch_aggregate_trades(
            "BTCUSDT", *range_bounds(), transport=transport, page_size=len(full_page)
        )

    assert requests == [
        {
            "symbol": ["BTCUSDT"],
            "startTime": [str(range_start_ms)],
            "endTime": ["1704153600000"],
            "limit": ["2"],
        },
        {
            "symbol": ["BTCUSDT"],
            "fromId": ["3"],
            "limit": ["2"],
        },
    ]


def test_rejects_short_pages_without_end_witness() -> None:
    range_start_ms = 1_704_067_200_000
    pages = [[trade(1, range_start_ms + 10)], [trade(2, range_start_ms + 11)]]
    calls = 0

    def transport(_: str) -> Response:
        nonlocal calls
        response = pages[calls]
        calls += 1
        return Response(200, response)

    with pytest.raises(RuntimeError, match="cannot prove completeness"):
        fetch_aggregate_trades("BTCUSDT", *range_bounds(), transport=transport, page_size=2)

    assert calls == 2
