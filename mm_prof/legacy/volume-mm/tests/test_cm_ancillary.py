from __future__ import annotations

import pytest

from volume_mm.cm_ancillary import (
    CMCoverageState,
    CMDepthSourceLineage,
    align_cm_open_interest_funding,
    ingest_cm_book_depth,
    ingest_cm_liquidation_snapshot,
    ingest_cm_oi_funding,
    normalize_cm_oi_funding_rows,
    parse_cm_book_depth,
)
from volume_mm.constants import DepthKind, MarketType


_DIGEST = "a" * 64
_LINEAGE = CMDepthSourceLineage(
    venue="binance",
    symbol="BTCUSD_PERP",
    source_file="BTCUSD_PERP-bookDepth-2024-01-01.csv",
    source_sha256=_DIGEST,
    ingest_version="test-v1",
)


def test_cm_book_depth_keeps_contract_and_quote_aggregates_and_never_l2() -> None:
    samples = parse_cm_book_depth(
        "timestamp,percentage,depth,notional\n1704067200000,0.10,125,12500\n",
        lineage=_LINEAGE,
    )

    (sample,) = samples
    assert sample.market_type is MarketType.CM
    assert sample.symbol == "BTCUSD_PERP"
    assert sample.aggregate_contracts_qty == 125.0
    assert sample.aggregate_base_qty is None
    assert sample.aggregate_quote_qty == 12500.0
    assert sample.depth_kind is DepthKind.SAMPLED_AGGREGATE


def test_book_depth_ingestion_distinguishes_observed_empty_and_unavailable() -> None:
    observed = ingest_cm_book_depth(
        "timestamp,percentage,depth,notional\n1704067200000,0.1,1,100\n",
        start_time_ms=1704067200000,
        end_time_ms=1704153600000,
        lineage=_LINEAGE,
        available=True,
    )
    empty = ingest_cm_book_depth(
        "timestamp,percentage,depth,notional\n",
        start_time_ms=1704153600000,
        end_time_ms=1704240000000,
        lineage=_LINEAGE,
        available=True,
    )
    unavailable = ingest_cm_book_depth(
        None,
        start_time_ms=1704240000000,
        end_time_ms=1704326400000,
        lineage=_LINEAGE,
        available=False,
    )

    assert observed.coverage[0].state is CMCoverageState.OBSERVED
    assert observed.coverage[0].record_count == 1
    assert empty.coverage[0].state is CMCoverageState.EMPTY
    assert empty.coverage[0].is_empty
    assert unavailable.coverage[0].state is CMCoverageState.UNAVAILABLE
    assert not unavailable.coverage[0].is_available
    assert unavailable.records == ()


def test_cm_liquidation_snapshot_keeps_original_quantity_as_contracts() -> None:
    header = (
        "symbol,side,order_type,time_in_force,original_quantity,price,average_price,"
        "order_status,last_filled_quantity,accumulated_filled_quantity,order_trade_time\n"
    )
    snapshot = ingest_cm_liquidation_snapshot(
        header + "BTCUSD_PERP,SELL,LIMIT,IOC,12,50000,49999,FILLED,12,12,1704067200000\n",
        start_time_ms=1704067200000,
        end_time_ms=1704153600000,
        source_file="BTCUSD_PERP-liquidationSnapshot-2024-01-01.csv",
        source_sha256=_DIGEST,
        ingest_version="test-v1",
        available=True,
    )

    (record,) = snapshot.records
    assert record.market_type is MarketType.CM
    assert record.contracts_qty == 12.0
    assert record.base_qty is None
    assert record.quote_qty is None
    assert record.price == 49999.0
    assert snapshot.coverage[0].state is CMCoverageState.OBSERVED


def test_cm_oi_and_funding_keep_source_cadence_and_freshness_explicit() -> None:
    observations = normalize_cm_oi_funding_rows(
        [
            {"symbol": "BTCUSD_PERP", "timestamp": "1700000000000", "sumOpenInterest": "100"},
            {
                "symbol": "BTCUSD_PERP",
                "timestamp": "1700000600000",
                "sumOpenInterest": "120",
                "sumOpenInterestValue": "2.4",
                "fundingRate": "-0.0001",
                "fundingTime": "1700000800000",
            },
        ],
        source_file="cm-oi-and-funding.csv",
        source_sha256=_DIGEST,
        ingest_version="test-v1",
    )

    assert [item.event_time_ms for item in observations] == [1700000000000, 1700000600000]
    assert [item.open_interest_contracts_qty for item in observations] == [100.0, 120.0]
    assert observations[1].open_interest_base_qty == 2.4
    assert observations[1].funding_time_ms == 1700000800000
    stale = align_cm_open_interest_funding(observations, 1700001200001, max_age_ms=600_000)
    assert stale.observation is observations[1]
    assert stale.age_ms == 600_001
    assert not stale.available
    assert stale.fresh_observation is None


def test_cm_parsers_reject_um_shaped_or_unsupported_source_fields() -> None:
    with pytest.raises(ValueError, match="unexpected CM bookDepth"):
        parse_cm_book_depth("time,percentage,depth,notional\n1704067200000,0.1,1,100\n", lineage=_LINEAGE)
    with pytest.raises(ValueError, match="unsupported CM OI/funding field"):
        normalize_cm_oi_funding_rows(
            [{"symbol": "BTCUSD_PERP", "timestamp": "1700000000000", "sumOpenInterest": "1", "usdSize": "1"}],
            source_file="cm-oi.csv",
            source_sha256=_DIGEST,
            ingest_version="test-v1",
        )


def test_cm_oi_ingestion_does_not_zero_fill_an_unavailable_interval() -> None:
    snapshot = ingest_cm_oi_funding(
        None,
        start_time_ms=1700000000000,
        end_time_ms=1700000600000,
        source_file="unpublished-cm-funding.csv",
        source_sha256=None,
        ingest_version="test-v1",
        available=False,
    )

    assert snapshot.records == ()
    assert snapshot.coverage[0].state is CMCoverageState.UNAVAILABLE
