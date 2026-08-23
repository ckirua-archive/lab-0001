from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from volume_mm.constants import AggressorSide, MarketType
from volume_mm.cm_trades import TradeSourceLineage, parse_cm_trades, trades_to_numpy
from volume_mm.um_trades import trades_to_numpy as um_trades_to_numpy

_SHA256 = "a" * 64
_LINEAGE = TradeSourceLineage(
    venue="binance",
    symbol="BTCUSD_PERP",
    source_file="BTCUSD_PERP-trades-2024-01-01.zip",
    source_sha256=_SHA256,
    ingest_version="test-v1",
)
_CSV = """id,price,qty,baseQty,time,isBuyerMaker
1001,42000.00,12,0.02857143,1704067200000,true
1002,42000.50,4,0.00952370,1704067200100,false
"""


def test_parse_cm_trades_preserves_contract_and_base_quantities() -> None:
    trades = parse_cm_trades(_CSV, lineage=_LINEAGE)

    assert len(trades) == 2
    assert trades[0].trade_id == 1001
    assert trades[0].price == 42000.0
    assert trades[0].contracts_qty == 12.0
    assert trades[0].base_qty == 0.02857143
    assert trades[0].quote_qty is None
    assert trades[0].event_time_ms == 1704067200000
    assert trades[0].aggressor_side is AggressorSide.SELL
    assert trades[1].aggressor_side is AggressorSide.BUY
    assert all(trade.market_type is MarketType.CM for trade in trades)
    assert all(trade.symbol == "BTCUSD_PERP" for trade in trades)
    assert all(trade.source_sha256 == _SHA256 for trade in trades)


def test_parse_cm_trades_accepts_a_csv_path(tmp_path: Path) -> None:
    source = tmp_path / "BTCUSD_PERP-trades-2024-01-01.csv"
    source.write_text(_CSV, encoding="utf-8")

    assert parse_cm_trades(source, lineage=_LINEAGE)[1].trade_id == 1002


def test_cm_trades_to_numpy_is_compact_immutable_and_unit_preserving() -> None:
    trades = parse_cm_trades(_CSV, lineage=_LINEAGE)
    result = trades_to_numpy(trades)

    assert result.dtype.names == (
        "id",
        "price",
        "qty",
        "base_qty",
        "time_ms",
        "is_buyer_maker",
        "venue",
        "market_type",
        "symbol",
        "source_file",
        "source_sha256",
        "ingest_version",
    )
    assert result[0]["qty"] == 12.0
    assert result[0]["base_qty"] == 0.02857143
    assert result[0]["is_buyer_maker"]
    assert not result[1]["is_buyer_maker"]
    assert result[0]["market_type"] == "cm"
    assert result[0]["source_file"] == _LINEAGE.source_file
    assert not result.flags.writeable
    with pytest.raises(ValueError):
        result[0]["price"] = 1.0
    assert isinstance(result, np.ndarray)


def test_cm_trades_cannot_be_consumed_as_um() -> None:
    trades = parse_cm_trades(_CSV, lineage=_LINEAGE)

    with pytest.raises(ValueError, match="USDⓈ-M"):
        um_trades_to_numpy(trades)


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("", "missing its header"),
        (
            "id,price,qty,quoteQty,time,isBuyerMaker\n",
            "unexpected CM trades CSV header",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n1,1,1,1,1,TRUE\n",
            "isBuyerMaker",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n1,0,1,1,1,true\n",
            "price",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n1,1,0,1,1,true\n",
            "qty",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n1,1,1,0,1,true\n",
            "baseQty",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n2,1,1,1,2,true\n2,1,1,1,3,false\n",
            "id must strictly increase",
        ),
        (
            "id,price,qty,baseQty,time,isBuyerMaker\n1,1,1,1,3,true\n2,1,1,1,2,false\n",
            "time must not decrease",
        ),
    ],
)
def test_parse_cm_trades_rejects_wrong_shape_and_invalid_native_values(
    csv_text: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        parse_cm_trades(csv_text, lineage=_LINEAGE)


def test_parse_cm_trades_empty_archive_is_deterministic() -> None:
    assert parse_cm_trades("id,price,qty,baseQty,time,isBuyerMaker\n", lineage=_LINEAGE) == ()
    result = trades_to_numpy(())
    assert result.shape == (0,)
    assert not result.flags.writeable
