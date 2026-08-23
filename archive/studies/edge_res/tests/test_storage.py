from datetime import datetime, timezone

import polars as pl
import pytest

from edge_res.storage import (
    RAW_TRADE_SCHEMA,
    read_raw_trades,
    write_raw_trades,
)

UTC = timezone.utc


def _trades(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=RAW_TRADE_SCHEMA, strict=True)


def _row(
    trade_id: int,
    ts: datetime,
    *,
    symbol: str = "BTCUSDT",
    price: float = 100.0,
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "trade_id": trade_id,
        "ts": ts,
        "price": price,
        "quantity": 1.5,
        "is_buyer_maker": False,
        "best_bid": None,
        "best_ask": None,
    }


def test_write_uses_symbol_and_utc_date_partitions(tmp_path) -> None:
    trades = _trades(
        [
            _row(1, datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
            _row(2, datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
        ]
    )

    summary = write_raw_trades(tmp_path, trades)

    assert summary.inserted_rows == 2
    assert summary.partitions_written == 2
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-01" / "trades.parquet").is_file()
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-02" / "trades.parquet").is_file()


def test_rerun_is_idempotent_and_deduplicates_keys(tmp_path) -> None:
    trades = _trades(
        [
            _row(2, datetime(2024, 1, 2, 0, 1, tzinfo=UTC)),
            _row(1, datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
            _row(1, datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
        ]
    )

    first = write_raw_trades(tmp_path, trades)
    second = write_raw_trades(tmp_path, trades)

    assert (first.inserted_rows, first.duplicate_rows, first.rows_written) == (2, 1, 2)
    assert (second.inserted_rows, second.duplicate_rows, second.partitions_written) == (0, 3, 0)
    stored = read_raw_trades(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 2, tzinfo=UTC),
        datetime(2024, 1, 3, tzinfo=UTC),
    )
    assert stored.get_column("trade_id").to_list() == [1, 2]


def test_reader_filters_symbol_and_half_open_utc_range(tmp_path) -> None:
    write_raw_trades(
        tmp_path,
        _trades(
            [
                _row(1, datetime(2024, 1, 3, 0, 0, tzinfo=UTC)),
                _row(2, datetime(2024, 1, 3, 0, 1, tzinfo=UTC)),
                _row(3, datetime(2024, 1, 3, 0, 2, tzinfo=UTC)),
                _row(4, datetime(2024, 1, 3, 0, 1, tzinfo=UTC), symbol="ETHUSDT"),
            ]
        ),
    )

    result = read_raw_trades(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 3, 0, 1, tzinfo=UTC),
        datetime(2024, 1, 3, 0, 2, tzinfo=UTC),
    )

    assert result.schema == RAW_TRADE_SCHEMA
    assert result.get_column("trade_id").to_list() == [2]
    empty = read_raw_trades(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 4, tzinfo=UTC),
        datetime(2024, 1, 5, tzinfo=UTC),
    )
    assert empty.schema == RAW_TRADE_SCHEMA
    assert empty.is_empty()


def test_rejects_non_contract_schema_and_non_utc_timestamps(tmp_path) -> None:
    invalid_price = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "trade_id": [1],
            "ts": [datetime(2024, 1, 1, tzinfo=UTC)],
            "price": [100],
            "quantity": [1.0],
            "is_buyer_maker": [False],
            "best_bid": [None],
            "best_ask": [None],
        },
        schema={**RAW_TRADE_SCHEMA, "price": pl.Int64},
        strict=True,
    )
    naive_timestamp = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "trade_id": [1],
            "ts": [datetime(2024, 1, 1)],
            "price": [100.0],
            "quantity": [1.0],
            "is_buyer_maker": [False],
            "best_bid": [None],
            "best_ask": [None],
        },
        schema={**RAW_TRADE_SCHEMA, "ts": pl.Datetime("us")},
        strict=True,
    )

    with pytest.raises(ValueError, match="price"):
        write_raw_trades(tmp_path, invalid_price)
    with pytest.raises(ValueError, match="ts"):
        write_raw_trades(tmp_path, naive_timestamp)
    with pytest.raises(ValueError, match="UTC-aware"):
        read_raw_trades(
            tmp_path,
            "BTCUSDT",
            datetime(2024, 1, 1),
            datetime(2024, 1, 2, tzinfo=UTC),
        )
