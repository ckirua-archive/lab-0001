from datetime import datetime, timezone

import polars as pl
import pytest

from edge_res.um_storage import (
    UM_DEPTH_SCHEMA,
    UM_LIQUIDATION_SCHEMA,
    read_um_depth,
    read_um_liquidations,
    write_um_depth,
    write_um_liquidations,
)

UTC = timezone.utc


def _depth(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=UM_DEPTH_SCHEMA, strict=True)


def _liquidations(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=UM_LIQUIDATION_SCHEMA, strict=True)


def _depth_row(ts: datetime, percentage: float, *, symbol: str = "BTCUSDT") -> dict[str, object]:
    return {
        "symbol": symbol,
        "ts": ts,
        "percentage": percentage,
        "depth": 1.0,
        "notional": 100.0,
    }


def _liquidation_row(ts: datetime, *, symbol: str = "BTCUSDT") -> dict[str, object]:
    return {
        "symbol": symbol,
        "source_time": str(int(ts.timestamp() * 1_000)),
        "source_side": "SELL",
        "source_order_type": "LIMIT",
        "source_time_in_force": "IOC",
        "source_original_quantity": "1.25",
        "source_price": "100.5",
        "source_average_price": "100.5",
        "source_order_status": "FILLED",
        "source_last_filled_quantity": "1.25",
        "source_filled_accumulated_quantity": "1.25",
        "ts": ts,
        "side": "SELL",
        "price": 100.5,
        "quantity": 1.25,
    }


def test_depth_write_is_idempotent_and_uses_utc_date_partitions(tmp_path) -> None:
    depth = _depth(
        [
            _depth_row(datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC), 0.1),
            _depth_row(datetime(2024, 1, 2, tzinfo=UTC), 0.2),
            _depth_row(datetime(2024, 1, 2, tzinfo=UTC), 0.2),
        ]
    )

    first = write_um_depth(tmp_path, depth)
    second = write_um_depth(tmp_path, depth)

    assert (first.inserted_rows, first.duplicate_rows, first.partitions_written) == (2, 1, 2)
    assert (second.inserted_rows, second.duplicate_rows, second.partitions_written) == (0, 3, 0)
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-01" / "depth.parquet").is_file()
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-02" / "depth.parquet").is_file()


def test_depth_reader_applies_half_open_range_and_returns_typed_empty(tmp_path) -> None:
    write_um_depth(
        tmp_path,
        _depth(
            [
                _depth_row(datetime(2024, 1, 3, 0, 0, tzinfo=UTC), 0.1),
                _depth_row(datetime(2024, 1, 3, 0, 1, tzinfo=UTC), 0.2),
                _depth_row(datetime(2024, 1, 3, 0, 2, tzinfo=UTC), 0.3),
                _depth_row(datetime(2024, 1, 3, 0, 1, tzinfo=UTC), 0.2, symbol="ETHUSDT"),
            ]
        ),
    )

    result = read_um_depth(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 3, 0, 1, tzinfo=UTC),
        datetime(2024, 1, 3, 0, 2, tzinfo=UTC),
    )
    empty = read_um_depth(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 4, tzinfo=UTC),
        datetime(2024, 1, 5, tzinfo=UTC),
    )

    assert result.get_column("percentage").to_list() == [0.2]
    assert empty.schema == UM_DEPTH_SCHEMA
    assert empty.is_empty()


def test_liquidation_storage_is_independent_and_idempotent(tmp_path) -> None:
    liquidations = _liquidations(
        [
            _liquidation_row(datetime(2024, 1, 5, 23, 59, 59, tzinfo=UTC)),
            _liquidation_row(datetime(2024, 1, 6, tzinfo=UTC)),
            _liquidation_row(datetime(2024, 1, 6, tzinfo=UTC)),
        ]
    )

    first = write_um_liquidations(tmp_path, liquidations)
    second = write_um_liquidations(tmp_path, liquidations)
    stored = read_um_liquidations(
        tmp_path,
        "BTCUSDT",
        datetime(2024, 1, 6, tzinfo=UTC),
        datetime(2024, 1, 7, tzinfo=UTC),
    )

    assert (first.inserted_rows, first.duplicate_rows, first.partitions_written) == (2, 1, 2)
    assert (second.inserted_rows, second.duplicate_rows, second.partitions_written) == (0, 3, 0)
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-05" / "liquidations.parquet").is_file()
    assert (tmp_path / "symbol=BTCUSDT" / "date=2024-01-06" / "liquidations.parquet").is_file()
    assert stored.schema == UM_LIQUIDATION_SCHEMA
    assert stored.height == 1


def test_rejects_non_contract_schema_and_naive_reader_bounds(tmp_path) -> None:
    invalid_depth = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "ts": [datetime(2024, 1, 1, tzinfo=UTC)],
            "percentage": [1],
            "depth": [1.0],
            "notional": [100.0],
        },
        schema={**UM_DEPTH_SCHEMA, "percentage": pl.Int64},
        strict=True,
    )

    with pytest.raises(ValueError, match="percentage"):
        write_um_depth(tmp_path, invalid_depth)
    with pytest.raises(ValueError, match="UTC-aware"):
        read_um_liquidations(
            tmp_path,
            "BTCUSDT",
            datetime(2024, 1, 1),
            datetime(2024, 1, 2, tzinfo=UTC),
        )
