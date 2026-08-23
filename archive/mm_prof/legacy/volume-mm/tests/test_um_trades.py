from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from volume_mm.constants import AggressorSide, MarketType
from volume_mm.um_trades import TradeSourceLineage, parse_um_trades, trades_to_numpy


_SHA256 = "a" * 64
_LINEAGE = TradeSourceLineage(
    venue="binance",
    symbol="BTCUSDT",
    source_file="BTCUSDT-trades-2024-01-01.zip",
    source_sha256=_SHA256,
    ingest_version="test-v1",
)
_CSV = """id,price,qty,quoteQty,time,isBuyerMaker
1001,42000.00,0.250,10500.000,1704067200000,true
1002,42000.50,0.400,16800.200,1704067200100,false
"""

_SOURCE_VERIFIED_SNAKE_CASE_CSV = """id,price,qty,quote_qty,time,is_buyer_maker
1001,42000.00,0.250,10500.000,1704067200000,true
1002,42000.50,0.400,16800.200,1704067200100,false
"""


def test_parse_um_trades_preserves_source_and_aggressor_sides() -> None:
    trades = parse_um_trades(_CSV, lineage=_LINEAGE)

    assert len(trades) == 2
    assert trades[0].trade_id == 1001
    assert trades[0].price == 42000.0
    assert trades[0].base_qty == 0.25
    assert trades[0].quote_qty == 10500.0
    assert trades[0].event_time_ms == 1704067200000
    assert trades[0].aggressor_side is AggressorSide.SELL
    assert trades[1].aggressor_side is AggressorSide.BUY
    assert all(trade.market_type is MarketType.UM for trade in trades)
    assert all(trade.source_file == _LINEAGE.source_file for trade in trades)
    assert all(trade.source_sha256 == _SHA256 for trade in trades)



def test_parse_um_trades_normalizes_verified_snake_case_source_schema() -> None:
    source_trades = parse_um_trades(_SOURCE_VERIFIED_SNAKE_CASE_CSV, lineage=_LINEAGE)

    assert source_trades == parse_um_trades(_CSV, lineage=_LINEAGE)

def test_parse_um_trades_accepts_a_csv_path(tmp_path: Path) -> None:
    source = tmp_path / "BTCUSDT-trades-2024-01-01.csv"
    source.write_text(_CSV, encoding="utf-8")

    assert parse_um_trades(source, lineage=_LINEAGE)[1].trade_id == 1002


def test_trades_to_numpy_is_compact_immutable_and_traceable() -> None:
    result = trades_to_numpy(parse_um_trades(_CSV, lineage=_LINEAGE))

    assert result.dtype.names == (
        "id",
        "price",
        "qty",
        "quote_qty",
        "time_ms",
        "is_buyer_maker",
        "venue",
        "market_type",
        "symbol",
        "source_file",
        "source_sha256",
        "ingest_version",
    )
    assert result[0]["is_buyer_maker"]
    assert not result[1]["is_buyer_maker"]
    assert result[0]["source_file"] == _LINEAGE.source_file
    assert result[0]["market_type"] == "um"
    assert not result.flags.writeable
    with pytest.raises(ValueError):
        result[0]["price"] = 1.0
    assert isinstance(result, np.ndarray)


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("", "missing its header"),
        (
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n",
            "unexpected UM trades CSV header",
        ),
        (
            "id,price,qty,quote_qty,time,isBuyerMaker\n",
            "unexpected UM trades CSV header",
        ),
        (
            "id,price,qty,quoteQty,time,is_buyer_maker\n",
            "unexpected UM trades CSV header",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n1,1,1,1,1,TRUE\n",
            "isBuyerMaker",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n1,0,1,1,1,true\n",
            "price",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n1,1,-1,1,1,true\n",
            "qty",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n1,1,1,0,1,true\n",
            "quoteQty",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n2,1,1,1,2,true\n1,1,1,1,3,false\n",
            "id must strictly increase",
        ),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n1,1,1,1,3,true\n2,1,1,1,2,false\n",
            "time must not decrease",
        ),
    ],
)
def test_parse_um_trades_rejects_malformed_or_nonmonotone_input(
    csv_text: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        parse_um_trades(csv_text, lineage=_LINEAGE)


def test_parse_um_trades_empty_archive_is_deterministic() -> None:
    assert parse_um_trades("id,price,qty,quoteQty,time,isBuyerMaker\n", lineage=_LINEAGE) == ()
    result = trades_to_numpy(())
    assert result.shape == (0,)
    assert not result.flags.writeable
