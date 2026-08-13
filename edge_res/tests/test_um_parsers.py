from datetime import UTC, datetime

import polars as pl
import pytest

from edge_res.storage import RAW_TRADE_SCHEMA
from edge_res.um_parsers import (
    UM_DEPTH_SCHEMA,
    UM_LIQUIDATION_SCHEMA,
    UmCsvSchemaError,
    parse_um_aggregate_trades,
    parse_um_book_depth,
    parse_um_liquidation_snapshot,
)


def test_aggregate_trade_header_normalizes_to_raw_contract_with_null_bbo() -> None:
    frame = parse_um_aggregate_trades(
        """agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker
17,68000.25,0.125,40,42,1710000000123,False
""",
        "BTCUSDT",
    )

    assert frame.schema == RAW_TRADE_SCHEMA
    assert frame.to_dicts() == [
        {
            "symbol": "BTCUSDT",
            "trade_id": 17,
            "ts": datetime(2024, 3, 9, 16, 0, 0, 123000, tzinfo=UTC),
            "price": 68000.25,
            "quantity": 0.125,
            "is_buyer_maker": False,
            "best_bid": None,
            "best_ask": None,
        }
    ]


def test_aggregate_trade_headerless_variant_is_explicitly_supported() -> None:
    frame = parse_um_aggregate_trades(
        b"18,68001.50,0.25,43,45,1710000001123,True\n", "BTCUSDT"
    )

    assert frame.select("trade_id", "is_buyer_maker", "best_bid", "best_ask").to_dicts() == [
        {"trade_id": 18, "is_buyer_maker": True, "best_bid": None, "best_ask": None}
    ]
    assert frame.item(0, "ts") == datetime(2024, 3, 9, 16, 0, 1, 123000, tzinfo=UTC)


def test_book_depth_preserves_relative_fields_and_utc_timestamp() -> None:
    frame = parse_um_book_depth(
        """timestamp,percentage,depth,notional
2024-03-09 16:00:01,-1,2.5,170000
""",
        "BTCUSDT",
    )

    assert frame.schema == UM_DEPTH_SCHEMA
    assert frame.columns == ["symbol", "ts", "percentage", "depth", "notional"]
    assert frame.to_dicts() == [
        {
            "symbol": "BTCUSDT",
            "ts": datetime(2024, 3, 9, 16, 0, 1, tzinfo=UTC),
            "percentage": -1.0,
            "depth": 2.5,
            "notional": 170000.0,
        }
    ]
    assert not {"best_bid", "best_ask"}.intersection(frame.columns)


def test_book_depth_headerless_variant_is_explicitly_supported() -> None:
    frame = parse_um_book_depth("2024-03-09 16:00:01,1,3.5,238000\n", "BTCUSDT")

    assert frame.to_dicts()[0]["percentage"] == 1.0
    assert frame.item(0, "ts") == datetime(2024, 3, 9, 16, 0, 1, tzinfo=UTC)


def test_liquidation_snapshot_retains_source_and_provable_normalized_fields() -> None:
    frame = parse_um_liquidation_snapshot(
        """time,side,order_type,time_in_force,original_quantity,price,average_price,order_status,last_filled_quantity,filled_accumulated_quantity
1710000000123,SELL,LIMIT,IOC,0.25,68000.5,67999.9,FILLED,0.25,0.25
""",
        "BTCUSDT",
    )

    assert frame.schema == UM_LIQUIDATION_SCHEMA
    row = frame.to_dicts()[0]
    assert row["source_order_status"] == "FILLED"
    assert row["source_average_price"] == "67999.9"
    assert row["ts"] == datetime(2024, 3, 9, 16, 0, 0, 123000, tzinfo=UTC)
    assert row["side"] == "SELL"
    assert row["price"] == 68000.5
    assert row["quantity"] == 0.25


def test_liquidation_snapshot_headerless_variant_is_explicitly_supported() -> None:
    frame = parse_um_liquidation_snapshot(
        "1710000000123,BUY,LIMIT,IOC,0.25,68000.5,67999.9,FILLED,0.25,0.25\n", "BTCUSDT"
    )

    assert frame.select("source_side", "side", "price", "quantity").to_dicts() == [
        {"source_side": "BUY", "side": "BUY", "price": 68000.5, "quantity": 0.25}
    ]


@pytest.mark.parametrize(
    ("parser", "payload"),
    [
        (
            parse_um_aggregate_trades,
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,unexpected\n"
            "1,1,1,1,1,1710000000000,False\n",
        ),
        (parse_um_book_depth, "timestamp,percentage,depth,notional\n1710000000000,1,2,3\n"),
        (
            parse_um_liquidation_snapshot,
            "time,side,order_type,time_in_force,original_quantity,price,average_price,order_status,last_filled_quantity,filled_accumulated_quantity\n"
            "1710000000,BUY,LIMIT,IOC,1,10,10,FILLED,1,1\n",
        ),
    ],
)
def test_invalid_schema_or_timestamp_is_rejected_without_unit_guessing(parser, payload: str) -> None:
    with pytest.raises(UmCsvSchemaError):
        parser(payload, "BTCUSDT")


def test_malformed_numbers_are_rejected() -> None:
    with pytest.raises(UmCsvSchemaError, match="price"):
        parse_um_aggregate_trades(
            "1,NaN,0.1,1,1,1710000000000,False\n", "BTCUSDT"
        )


def test_empty_header_only_files_have_declared_polars_schemas() -> None:
    depth = parse_um_book_depth("timestamp,percentage,depth,notional\n", "BTCUSDT")
    liquidations = parse_um_liquidation_snapshot(
        "time,side,order_type,time_in_force,original_quantity,price,average_price,order_status,last_filled_quantity,filled_accumulated_quantity\n",
        "BTCUSDT",
    )

    assert depth.schema == UM_DEPTH_SCHEMA
    assert liquidations.schema == UM_LIQUIDATION_SCHEMA
    assert depth.equals(pl.DataFrame(schema=UM_DEPTH_SCHEMA))
