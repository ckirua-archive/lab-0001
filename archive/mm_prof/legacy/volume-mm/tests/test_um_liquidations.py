from __future__ import annotations

from hashlib import sha256

import pytest

from volume_mm.constants import AggressorSide
from volume_mm.um_liquidations import (
    LiquidationCoverageState,
    combine_um_liquidation_snapshots,
    ingest_um_liquidation_snapshot,
    parse_um_liquidation_csv,
)


_INGEST_VERSION = "test-v1"
_SOURCE_FILE = "BTCUSDT-liquidationSnapshot-2024-01-01.csv"
_START = 1_704_067_200_000


def _digest(payload: str) -> str:
    return sha256(payload.encode()).hexdigest()


def test_parses_vision_liquidation_row_with_native_quantity_and_lineage(
    binance_um_liquidations_path,
) -> None:
    payload = binance_um_liquidations_path.read_text()

    records = parse_um_liquidation_csv(
        payload,
        source_file=_SOURCE_FILE,
        source_sha256=_digest(payload),
        ingest_version=_INGEST_VERSION,
    )

    assert len(records) == 1
    record = records[0]
    assert record.symbol == "BTCUSDT"
    assert record.event_time_ms == _START + 200
    assert record.side is AggressorSide.SELL
    assert record.price == 42_005.50  # actual average execution price, not order limit
    assert record.base_qty == 0.750
    assert record.contracts_qty is None
    assert record.quote_qty is None
    assert record.source_file == _SOURCE_FILE
    assert record.liquidation_id == f"{_digest(payload)}:2"


def test_combined_coverage_distinguishes_gap_from_empty_archive(
    binance_um_liquidations_path,
) -> None:
    payload = binance_um_liquidations_path.read_text()
    observed = ingest_um_liquidation_snapshot(
        payload,
        start_time_ms=_START,
        end_time_ms=_START + 300,
        source_file=_SOURCE_FILE,
        source_sha256=_digest(payload),
        ingest_version=_INGEST_VERSION,
        available=True,
    )
    unavailable = ingest_um_liquidation_snapshot(
        None,
        start_time_ms=_START + 300,
        end_time_ms=_START + 500,
        source_file="BTCUSDT-liquidationSnapshot-2024-01-02.zip",
        source_sha256=None,
        ingest_version=_INGEST_VERSION,
        available=False,
    )
    empty = ingest_um_liquidation_snapshot(
        "symbol,side,order_type,time_in_force,original_quantity,price,average_price,order_status,last_filled_quantity,accumulated_filled_quantity,order_trade_time\n",
        start_time_ms=_START + 500,
        end_time_ms=_START + 600,
        source_file="BTCUSDT-liquidationSnapshot-2024-01-03.csv",
        source_sha256="a" * 64,
        ingest_version=_INGEST_VERSION,
        available=True,
    )

    result = combine_um_liquidation_snapshots((observed, unavailable, empty))

    assert result.coverage[0].state is LiquidationCoverageState.OBSERVED
    assert result.coverage[1].state is LiquidationCoverageState.UNAVAILABLE
    assert result.coverage[2].state is LiquidationCoverageState.EMPTY
    assert result.records == observed.records
    assert result.has_coverage(_START, _START + 300)
    assert not result.has_coverage(_START, _START + 500)
    assert result.has_empty_coverage(_START + 500, _START + 600)
    assert not result.has_empty_coverage(_START + 300, _START + 500)


def test_invalid_liquidation_data_is_rejected(binance_um_liquidations_path) -> None:
    payload = binance_um_liquidations_path.read_text().replace("SELL", "HOLD", 1)

    with pytest.raises(ValueError, match="side must be BUY or SELL"):
        parse_um_liquidation_csv(
            payload,
            source_file=_SOURCE_FILE,
            source_sha256=_digest(payload),
            ingest_version=_INGEST_VERSION,
        )


def test_unavailable_coverage_never_accepts_source_payload() -> None:
    with pytest.raises(ValueError, match="unavailable coverage"):
        ingest_um_liquidation_snapshot(
            "not a source",
            start_time_ms=_START,
            end_time_ms=_START + 1,
            source_file="unavailable.csv",
            source_sha256=None,
            ingest_version=_INGEST_VERSION,
            available=False,
        )
