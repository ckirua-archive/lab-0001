"""CM Phase 0 orchestration over already-normalized Coin-M observations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import isfinite

from .constants import MarketType
from .delta import DeltaConfig, DeltaSession, compute_delta
from .footprint import FootprintBarDefinition, build_footprint_bars
from .models import (
    DepthSample,
    FootprintBar,
    Liquidation,
    OpenInterestFunding,
    Profile,
    Trade,
    UntestedZone,
    VwapBands,
)
from .profile import profile, vwap
from .untested_zones import UntestedZoneTracker


@dataclass(frozen=True, slots=True)
class CmPipelineConfig:
    """Explicit analytical settings for one CM Phase 0 run.

    Coin-M flow is aggregated and compared in contracts.  A CM trade's ``base_qty``
    remains supplemental exchange data and is never selected as the profile, VWAP,
    footprint-volume, or delta unit.
    """

    footprint_definition: FootprintBarDefinition
    profile_id: str = "cm-phase0-profile"
    vwap_anchor_id: str = "cm-phase0-vwap"
    delta_config: DeltaConfig = field(
        default_factory=lambda: DeltaConfig(imbalance_ratio=3.0, minimum_stack_length=1, quantity="contracts")
    )
    value_area_fraction: float = 0.70
    vwap_band_stddev_multipliers: tuple[float, ...] = (1.0, 2.0)
    zone_tail_thickness: int = 1
    zone_minimum_gap: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.footprint_definition, FootprintBarDefinition):
            raise TypeError("footprint_definition must be a FootprintBarDefinition")
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be a non-empty string")
        if not isinstance(self.vwap_anchor_id, str) or not self.vwap_anchor_id.strip():
            raise ValueError("vwap_anchor_id must be a non-empty string")
        if not isinstance(self.delta_config, DeltaConfig):
            raise TypeError("delta_config must be a DeltaConfig")
        if self.delta_config.quantity != "contracts":
            raise ValueError("CM delta_config.quantity must be 'contracts'")
        if (
            isinstance(self.value_area_fraction, bool)
            or not isinstance(self.value_area_fraction, (int, float))
            or not isfinite(self.value_area_fraction)
            or not 0 < self.value_area_fraction <= 1
        ):
            raise ValueError("value_area_fraction must be a finite number in (0, 1]")
        if not isinstance(self.vwap_band_stddev_multipliers, tuple):
            raise ValueError("vwap_band_stddev_multipliers must be an immutable tuple")
        for multiplier in self.vwap_band_stddev_multipliers:
            if (
                isinstance(multiplier, bool)
                or not isinstance(multiplier, (int, float))
                or not isfinite(multiplier)
                or multiplier <= 0
            ):
                raise ValueError("vwap_band_stddev_multipliers must contain finite positive values")
        if (
            isinstance(self.zone_tail_thickness, bool)
            or not isinstance(self.zone_tail_thickness, int)
            or self.zone_tail_thickness < 1
        ):
            raise ValueError("zone_tail_thickness must be a positive integer")
        if (
            isinstance(self.zone_minimum_gap, bool)
            or not isinstance(self.zone_minimum_gap, (int, float))
            or not isfinite(self.zone_minimum_gap)
            or self.zone_minimum_gap < 0
        ):
            raise ValueError("zone_minimum_gap must be a finite, non-negative price distance")


@dataclass(frozen=True, slots=True)
class CmAncillaryObservations:
    """Optional CM observations retained separately from trade-derived analysis."""

    depth_samples: tuple[DepthSample, ...] = ()
    liquidations: tuple[Liquidation, ...] = ()
    open_interest_funding: tuple[OpenInterestFunding, ...] = ()


@dataclass(frozen=True, slots=True)
class CmPhase0Result:
    """Immutable CM Phase 0 output with trade analytics and ancillary coverage separated."""

    footprint_bars: tuple[FootprintBar, ...]
    profile: Profile
    vwap: VwapBands
    delta: DeltaSession
    untested_zones: tuple[UntestedZone, ...]
    ancillary: CmAncillaryObservations


def _records(values: Iterable[object], expected_type: type[object], name: str) -> tuple[object, ...]:
    try:
        records = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of {expected_type.__name__} records") from error
    if not all(isinstance(record, expected_type) for record in records):
        raise TypeError(f"{name} must contain only {expected_type.__name__} records")
    return records


def _identity(record: Trade | DepthSample | Liquidation | OpenInterestFunding) -> tuple[str, MarketType, str]:
    return record.venue, record.market_type, record.symbol


def _validate_cm_inputs(
    trades: tuple[Trade, ...],
    depth_samples: tuple[DepthSample, ...],
    liquidations: tuple[Liquidation, ...],
    open_interest_funding: tuple[OpenInterestFunding, ...],
) -> None:
    if not trades:
        raise ValueError("CM Phase 0 requires at least one normalized CM trade")
    first = trades[0]
    if first.market_type is not MarketType.CM:
        raise ValueError("CM Phase 0 accepts only MarketType.CM observations")
    trade_lineage = (
        first.venue,
        first.market_type,
        first.symbol,
        first.source_file,
        first.source_sha256,
        first.ingest_version,
    )
    for trade in trades[1:]:
        if trade.market_type is not MarketType.CM:
            raise ValueError("CM Phase 0 accepts only MarketType.CM observations")
        lineage = (
            trade.venue,
            trade.market_type,
            trade.symbol,
            trade.source_file,
            trade.source_sha256,
            trade.ingest_version,
        )
        if lineage != trade_lineage:
            raise ValueError("CM trades must share one venue, market, symbol, and source lineage")
    identity = _identity(first)
    for name, records in (
        ("depth_samples", depth_samples),
        ("liquidations", liquidations),
        ("open_interest_funding", open_interest_funding),
    ):
        for record in records:
            if record.market_type is not MarketType.CM:
                raise ValueError("CM Phase 0 accepts only MarketType.CM observations")
            if _identity(record) != identity:
                raise ValueError(f"{name} must share the CM trade venue, market, and symbol")


def run_cm_phase0(
    trades: Iterable[Trade],
    config: CmPipelineConfig,
    *,
    depth_samples: Iterable[DepthSample] = (),
    liquidations: Iterable[Liquidation] = (),
    open_interest_funding: Iterable[OpenInterestFunding] = (),
) -> CmPhase0Result:
    """Run the CM Phase 0 analytical path without converting CM contracts to UM units.

    Ancillary observations are validated and preserved as coverage evidence.  They
    do not participate in trade-derived calculations, so missing ancillary feeds
    remain absent rather than being represented as zero activity.
    """
    if not isinstance(config, CmPipelineConfig):
        raise TypeError("config must be a CmPipelineConfig")
    normalized_trades = _records(trades, Trade, "trades")
    normalized_depth = _records(depth_samples, DepthSample, "depth_samples")
    normalized_liquidations = _records(liquidations, Liquidation, "liquidations")
    normalized_open_interest_funding = _records(
        open_interest_funding, OpenInterestFunding, "open_interest_funding"
    )
    _validate_cm_inputs(
        normalized_trades, normalized_depth, normalized_liquidations, normalized_open_interest_funding
    )

    typed_trades = normalized_trades  # narrowed after _records' runtime validation
    bars = build_footprint_bars(typed_trades, config.footprint_definition)
    profile_result = profile(
        typed_trades, config.profile_id, value_area_fraction=config.value_area_fraction
    )
    vwap_result = vwap(
        typed_trades,
        config.vwap_anchor_id,
        band_stddev_multipliers=config.vwap_band_stddev_multipliers,
    )
    delta_result = compute_delta(bars, config.delta_config)
    tracker = UntestedZoneTracker(
        tail_thickness=config.zone_tail_thickness, minimum_gap=config.zone_minimum_gap
    )
    tracker.process_session(profile_result)

    return CmPhase0Result(
        footprint_bars=bars,
        profile=profile_result,
        vwap=vwap_result,
        delta=delta_result,
        untested_zones=tracker.zones,
        ancillary=CmAncillaryObservations(
            depth_samples=normalized_depth,
            liquidations=normalized_liquidations,
            open_interest_funding=normalized_open_interest_funding,
        ),
    )


__all__ = ["CmAncillaryObservations", "CmPhase0Result", "CmPipelineConfig", "run_cm_phase0"]
