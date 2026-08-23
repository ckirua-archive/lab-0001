from __future__ import annotations

from hashlib import sha256

import numpy as np
import pytest

from volume_mm.ancillary_features import (
    AncillaryFeatureError,
    AncillaryFeatureSpec,
    AncillaryFeatureStore,
    DepthFeatureSpec,
    reduce_ancillary_features,
)
from volume_mm.constants import MarketType
from volume_mm.models import DepthSample
from volume_mm.um_liquidations import ingest_um_liquidation_snapshot


_START = 1_704_067_200_000
_DIGEST = "a" * 64


def _depth(time_ms: int, *, percentage: float = 0.1, base_qty: float = 12.5, quote_qty: float = 525_000.0) -> DepthSample:
    return DepthSample(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=time_ms,
        source_file="BTCUSDT-bookDepth-2024-01-01.csv",
        source_sha256=_DIGEST,
        ingest_version="test-v1",
        depth_percentage=percentage,
        aggregate_base_qty=base_qty,
        aggregate_quote_qty=quote_qty,
    )


def _snapshot(*, available: bool = True):
    payload = (
        "symbol,side,order_type,time_in_force,original_quantity,price,average_price,order_status,"
        "last_filled_quantity,accumulated_filled_quantity,order_trade_time\n"
        "BTCUSDT,BUY,LIMIT,IOC,0.5,40000,40010,FILLED,0.5,0.5," + str(_START + 150) + "\n"
        "BTCUSDT,SELL,LIMIT,IOC,0.25,40000,39990,FILLED,0.25,0.25," + str(_START + 175) + "\n"
    )
    return ingest_um_liquidation_snapshot(
        payload if available else None,
        start_time_ms=_START,
        end_time_ms=_START + 300,
        source_file="BTCUSDT-liquidationSnapshot-2024-01-01.csv",
        source_sha256=sha256(payload.encode()).hexdigest() if available else None,
        ingest_version="test-v1",
        available=available,
    )


def _spec(*, max_age_ms: int = 100) -> AncillaryFeatureSpec:
    return AncillaryFeatureSpec(DepthFeatureSpec(percentage=0.1, max_age_ms=max_age_ms), (100,))


def test_reduces_only_side_less_depth_aggregates_and_uses_past_asof_time() -> None:
    snapshot = _snapshot()

    features = reduce_ancillary_features(
        [_START + 100, _START + 225, _START + 350],
        depth_samples=(
            _depth(_START + 50, base_qty=10.0, quote_qty=400_000.0),
            _depth(_START + 200, base_qty=11.0, quote_qty=451_000.0),
            _depth(_START + 200, percentage=0.5, base_qty=99.0, quote_qty=4_000_000.0),
        ),
        liquidation_snapshot=snapshot,
        market_type="um",
        symbol="BTCUSDT",
        spec=_spec(),
    )

    assert features.flags.writeable is False
    assert features["depth_available"].tolist() == [True, True, False]
    np.testing.assert_array_equal(features["depth_sample_time_ms"][:2], [_START + 50, _START + 200])
    np.testing.assert_array_equal(features["depth_age_ms"][:2], [50.0, 25.0])
    np.testing.assert_array_equal(features["depth_base_qty"][:2], [10.0, 11.0])
    np.testing.assert_array_equal(features["depth_quote_notional"][:2], [400_000.0, 451_000.0])
    assert np.isnan(features["depth_base_qty"][2])
    assert np.isnan(features["depth_quote_notional"][2])
    assert "bid" not in features.dtype.names
    assert "ask" not in features.dtype.names
    assert "price" not in features.dtype.names


def test_liquidation_zeros_require_continuous_coverage_and_preserve_reconciliation() -> None:
    with AncillaryFeatureStore() as store:
        store.add_depth_samples((_depth(_START + 50),))
        store.add_liquidation_snapshot(_snapshot(), market_type="um", symbol="BTCUSDT")
        features = store.reduce(
            [_START + 250, _START + 350],
            market_type="um",
            symbol="BTCUSDT",
            spec=_spec(max_age_ms=1_000),
        )

    # The first 100 ms window is covered and contains the BUY and SELL reports.
    assert features["liquidation_100_covered"].tolist() == [True, False]
    assert features["liquidation_100_event_count"][0] == 2.0
    assert features["liquidation_100_buy_event_count"][0] == 1.0
    assert features["liquidation_100_sell_event_count"][0] == 1.0
    assert features["liquidation_100_notional"][0] == 30_002.5
    assert features["liquidation_100_buy_notional"][0] == 20_005.0
    assert features["liquidation_100_sell_notional"][0] == 9_997.5
    assert features["liquidation_100_net_notional"][0] == 10_007.5
    assert features["liquidation_100_direction"][0] == 1.0
    assert np.isnan(features["liquidation_100_event_count"][1])
    assert np.isnan(features["liquidation_100_notional"][1])


def test_covered_empty_window_is_zero_but_unavailable_window_is_missing() -> None:
    empty = ingest_um_liquidation_snapshot(
        "symbol,side,order_type,time_in_force,original_quantity,price,average_price,order_status,"
        "last_filled_quantity,accumulated_filled_quantity,order_trade_time\n",
        start_time_ms=_START,
        end_time_ms=_START + 300,
        source_file="BTCUSDT-liquidationSnapshot-2024-01-01.csv",
        source_sha256=_DIGEST,
        ingest_version="test-v1",
        available=True,
    )
    unavailable = _snapshot(available=False)
    with AncillaryFeatureStore() as store:
        store.add_depth_samples((_depth(_START + 50),))
        store.add_liquidation_snapshot(empty, market_type="um", symbol="BTCUSDT")
        empty_features = store.reduce([_START + 250], market_type="um", symbol="BTCUSDT", spec=_spec())
    with AncillaryFeatureStore() as store:
        store.add_depth_samples((_depth(_START + 50),))
        store.add_liquidation_snapshot(unavailable, market_type="um", symbol="BTCUSDT")
        unavailable_features = store.reduce([_START + 250], market_type="um", symbol="BTCUSDT", spec=_spec())

    assert empty_features["liquidation_100_covered"].tolist() == [True]
    assert empty_features["liquidation_100_event_count"].tolist() == [0.0]
    assert empty_features["liquidation_100_notional"].tolist() == [0.0]
    assert unavailable_features["liquidation_100_covered"].tolist() == [False]
    assert np.isnan(unavailable_features["liquidation_100_event_count"][0])
    assert np.isnan(unavailable_features["liquidation_100_notional"][0])


def test_excluding_unavailable_rows_does_not_turn_them_into_zeroes() -> None:
    with AncillaryFeatureStore() as store:
        store.add_depth_samples((_depth(_START + 50),))
        store.add_liquidation_snapshot(_snapshot(), market_type="um", symbol="BTCUSDT")
        features = store.reduce(
            [_START + 250, _START + 350],
            market_type="um",
            symbol="BTCUSDT",
            spec=_spec(max_age_ms=1_000),
            exclude_unavailable=True,
        )

    assert features["anchor_time_ms"].tolist() == [_START + 250]


def test_rejects_noncanonical_depth_and_invalid_reduction_settings() -> None:
    with pytest.raises(AncillaryFeatureError, match="unique"):
        AncillaryFeatureSpec(DepthFeatureSpec(0.1, 1), (100, 100))

    with AncillaryFeatureStore() as store:
        with pytest.raises(AncillaryFeatureError, match="USDⓈ-M"):
            store.add_depth_samples(
                (
                    DepthSample(
                        venue="binance",
                        market_type="cm",
                        symbol="BTCUSD_PERP",
                        event_time_ms=_START,
                        source_file="bad.csv",
                        source_sha256=_DIGEST,
                        ingest_version="test",
                        depth_percentage=0.1,
                        aggregate_contracts_qty=1.0,
                    ),
                )
            )
