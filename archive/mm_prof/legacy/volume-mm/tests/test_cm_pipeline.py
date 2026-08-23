from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from volume_mm.cm_pipeline import CmPipelineConfig, run_cm_phase0
from volume_mm.constants import MarketType
from volume_mm.delta import DeltaConfig
from volume_mm.footprint import FootprintBarDefinition
from volume_mm.models import Trade

_SHA256 = "c" * 64
_SOURCE = "https://data.binance.vision/data/futures/cm/daily/trades/BTCUSD_PERP/BTCUSD_PERP-trades-2024-01-01.zip"


def _cm_trade(
    trade_id: int,
    event_time_ms: int,
    price: float,
    contracts_qty: float,
    base_qty: float,
    is_buyer_maker: bool,
) -> Trade:
    return Trade(
        venue="binance",
        market_type=MarketType.CM,
        symbol="BTCUSD_PERP",
        event_time_ms=event_time_ms,
        source_file=_SOURCE,
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=trade_id,
        price=price,
        contracts_qty=contracts_qty,
        base_qty=base_qty,
        is_buyer_maker=is_buyer_maker,
    )


def _config() -> CmPipelineConfig:
    return CmPipelineConfig(
        footprint_definition=FootprintBarDefinition("time", 1_000, 1.0),
        profile_id="cm-session",
        vwap_anchor_id="cm-session",
        delta_config=DeltaConfig(imbalance_ratio=2.0, minimum_stack_length=1, quantity="contracts"),
        vwap_band_stddev_multipliers=(),
    )


def test_cm_phase0_preserves_contract_volume_and_generates_delta() -> None:
    trades = (
        _cm_trade(1, 1_000, 100.0, 2.0, 0.020, True),
        _cm_trade(2, 1_001, 101.0, 3.0, 0.030, False),
        _cm_trade(3, 1_002, 102.0, 1.0, 0.010, True),
    )

    result = run_cm_phase0(trades, _config())

    assert sum(volume for _, volume in result.profile.price_contracts_qty) == 6.0
    assert result.profile.total_contracts_qty == 6.0
    assert result.profile.price_base_qty == ()
    assert result.vwap.contracts_qty == 6.0
    assert len(result.footprint_bars) == 1
    assert result.delta.total_delta == pytest.approx(0.0)
    assert result.delta.bars[0].cell_delta.tolist() == [-2.0, 3.0, -1.0]
    assert result.untested_zones
    assert result.ancillary.depth_samples == ()
    with pytest.raises(FrozenInstanceError):
        result.profile = result.profile  # type: ignore[misc]


def test_cm_phase0_rejects_mixed_market_before_analytics() -> None:
    cm_trade = _cm_trade(1, 1_000, 100.0, 1.0, 0.010, False)
    um_trade = Trade(
        venue="binance",
        market_type=MarketType.UM,
        symbol="BTCUSDT",
        event_time_ms=1_001,
        source_file="BTCUSDT-trades-2024-01-01.zip",
        source_sha256=_SHA256,
        ingest_version="test",
        trade_id=2,
        price=100.0,
        base_qty=1.0,
        is_buyer_maker=False,
    )

    with pytest.raises(ValueError, match="MarketType.CM"):
        run_cm_phase0((cm_trade, um_trade), _config())
