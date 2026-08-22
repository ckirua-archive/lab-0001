"""Causal sampled-depth liquidity-regime quote-control candidates.

Binance ``bookDepth`` records are sampled aggregate depth at one percentage band.
They contain neither quotes nor reconstructed book sides.  This module therefore
uses them only to vary a spread multiplier; its skew is always neutral.  Events
retain missing and stale coverage rather than treating either as zero liquidity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isclose, isfinite
from typing import Iterable

from .constants import MarketType
from .models import DepthSample
from .research_bars import ResearchBar
from .signal_state import Freshness

_MINUTE_MS = 60_000


class DepthLiquidityRegime(StrEnum):
    """Liquidity classification from one sampled aggregate depth observation."""

    UNAVAILABLE = "unavailable"
    THIN = "thin"
    NORMAL = "normal"
    DEEP = "deep"


class DepthLiquidityGate(StrEnum):
    """Whether a candidate may use its sampled aggregate depth observation."""

    PASS = "pass"
    MISSING_DEPTH = "missing_depth"
    STALE_DEPTH = "stale_depth"


@dataclass(frozen=True, slots=True)
class DepthLiquidityParameters:
    """Predeclared sampled-depth band, freshness, regime, and markout settings.

    ``depth_percentage`` selects exactly one aggregate ``bookDepth`` percentage
    band.  ``thin_depth_base_qty`` and ``deep_depth_base_qty`` are absolute,
    ex-ante thresholds for that same band; they are not inferred from the
    evaluated period.  A fresh observation below the thin threshold widens the
    candidate spread, while one at or above the deep threshold tightens it.
    """

    depth_percentage: float
    max_age_ms: int
    thin_depth_base_qty: float
    deep_depth_base_qty: float
    forward_horizon_bars: int
    thin_spread_multiplier: float = 1.5
    normal_spread_multiplier: float = 1.0
    deep_spread_multiplier: float = 0.75
    unavailable_spread_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.max_age_ms, bool) or not isinstance(self.max_age_ms, int) or self.max_age_ms < 0:
            raise ValueError("max_age_ms must be a non-negative integer")
        if (
            isinstance(self.forward_horizon_bars, bool)
            or not isinstance(self.forward_horizon_bars, int)
            or self.forward_horizon_bars <= 0
        ):
            raise ValueError("forward_horizon_bars must be a positive integer")
        for name in (
            "depth_percentage",
            "thin_depth_base_qty",
            "deep_depth_base_qty",
            "thin_spread_multiplier",
            "normal_spread_multiplier",
            "deep_spread_multiplier",
            "unavailable_spread_multiplier",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.depth_percentage < 0.0:
            raise ValueError("depth_percentage must be non-negative")
        if self.thin_depth_base_qty < 0.0:
            raise ValueError("thin_depth_base_qty must be non-negative")
        if self.deep_depth_base_qty <= self.thin_depth_base_qty:
            raise ValueError("deep_depth_base_qty must exceed thin_depth_base_qty")
        for name in (
            "thin_spread_multiplier",
            "normal_spread_multiplier",
            "deep_spread_multiplier",
            "unavailable_spread_multiplier",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        object.__setattr__(self, "depth_percentage", float(self.depth_percentage))
        object.__setattr__(self, "thin_depth_base_qty", float(self.thin_depth_base_qty))
        object.__setattr__(self, "deep_depth_base_qty", float(self.deep_depth_base_qty))
        for name in (
            "thin_spread_multiplier",
            "normal_spread_multiplier",
            "deep_spread_multiplier",
            "unavailable_spread_multiplier",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


# This finite grid selects the documented positive signed source bands rather
# than collapsing them with the negative bands.
# The classification thresholds remain predeclared static quantities.  Changing
# the source band corrects schema selection only; it does not tune thresholds
# from train, OOS, or holdout returns.
SAMPLED_DEPTH_LIQUIDITY_GRID: tuple[DepthLiquidityParameters, ...] = (
    DepthLiquidityParameters(0.20, 60_000, 10.0, 100.0, 5),
    DepthLiquidityParameters(0.20, 300_000, 10.0, 100.0, 5),
    DepthLiquidityParameters(5.00, 60_000, 50.0, 500.0, 5),
    DepthLiquidityParameters(5.00, 300_000, 50.0, 500.0, 5),
)


@dataclass(frozen=True, slots=True)
class DepthLiquidityEvent:
    """One closed-bar liquidity candidate and its auditable sampled-depth state.

    ``forward_return`` is an observed research markout, not a decision input.
    The candidate never derives a directional skew from sampled aggregate depth,
    so ``skew_multiplier`` is always zero.
    """

    event_time_ms: int
    forward_time_ms: int
    entry_price: float
    forward_price: float
    forward_return: float
    bar: ResearchBar
    depth_sample: DepthSample | None
    depth_age_ms: int | None
    coverage_state: Freshness
    regime: DepthLiquidityRegime
    gate: DepthLiquidityGate
    spread_multiplier: float
    skew_multiplier: float
    parameters: DepthLiquidityParameters

    def __post_init__(self) -> None:
        if isinstance(self.event_time_ms, bool) or not isinstance(self.event_time_ms, int) or self.event_time_ms <= 0:
            raise ValueError("event_time_ms must be a positive UTC epoch-millisecond integer")
        if isinstance(self.forward_time_ms, bool) or not isinstance(self.forward_time_ms, int):
            raise ValueError("forward_time_ms must be a UTC epoch-millisecond integer")
        if self.forward_time_ms <= self.event_time_ms:
            raise ValueError("forward_time_ms must follow event_time_ms")
        if not isinstance(self.bar, ResearchBar):
            raise TypeError("bar must be a ResearchBar")
        if not isinstance(self.parameters, DepthLiquidityParameters):
            raise TypeError("parameters must be DepthLiquidityParameters")
        if self.event_time_ms != self.bar.minute_start_time_ms + _MINUTE_MS:
            raise ValueError("event_time_ms must equal the closed bar end")
        for name in ("entry_price", "forward_price", "forward_return", "spread_multiplier", "skew_multiplier"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.entry_price <= 0.0 or self.forward_price <= 0.0 or self.spread_multiplier <= 0.0:
            raise ValueError("event prices and spread_multiplier must be positive")
        if self.skew_multiplier != 0.0:
            raise ValueError("sampled aggregate depth cannot produce a directional skew")
        if not isclose(self.forward_return, self.forward_price / self.entry_price - 1.0, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("forward_return must reconcile to entry and forward prices")
        if not isinstance(self.coverage_state, Freshness):
            raise TypeError("coverage_state must be Freshness")
        if not isinstance(self.regime, DepthLiquidityRegime):
            raise TypeError("regime must be DepthLiquidityRegime")
        if not isinstance(self.gate, DepthLiquidityGate):
            raise TypeError("gate must be DepthLiquidityGate")
        if self.depth_sample is None:
            if self.depth_age_ms is not None or self.coverage_state is not Freshness.MISSING:
                raise ValueError("missing depth must have no age and missing coverage")
        else:
            if self.depth_age_ms is None or self.depth_age_ms < 0:
                raise ValueError("an observed depth sample requires a non-negative age")
            if self.depth_sample.event_time_ms > self.event_time_ms:
                raise ValueError("depth sample must be known no later than the event")
            if self.depth_sample.event_time_ms + self.depth_age_ms != self.event_time_ms:
                raise ValueError("depth_age_ms must reconcile to the as-of event time")
            if (self.depth_sample.venue, self.depth_sample.market_type, self.depth_sample.symbol) != (
                self.bar.venue,
                self.bar.market,
                self.bar.symbol,
            ):
                raise ValueError("depth sample and bar must share venue, market, and symbol")
            if self.depth_sample.depth_percentage != self.parameters.depth_percentage:
                raise ValueError("depth sample must use the configured percentage band")
            expected_coverage = Freshness.FRESH if self.depth_age_ms <= self.parameters.max_age_ms else Freshness.STALE
            if self.coverage_state is not expected_coverage:
                raise ValueError("coverage state must match depth freshness")
        expected_gate = {
            Freshness.FRESH: DepthLiquidityGate.PASS,
            Freshness.MISSING: DepthLiquidityGate.MISSING_DEPTH,
            Freshness.STALE: DepthLiquidityGate.STALE_DEPTH,
        }[self.coverage_state]
        if self.gate is not expected_gate:
            raise ValueError("gate must match coverage state")
        if self.coverage_state is not Freshness.FRESH:
            if self.regime is not DepthLiquidityRegime.UNAVAILABLE:
                raise ValueError("uncovered depth must have unavailable regime")
            if self.spread_multiplier != self.parameters.unavailable_spread_multiplier:
                raise ValueError("uncovered depth must use unavailable_spread_multiplier")
        elif self.depth_sample is None:  # Defensive, following the coverage validation above.
            raise ValueError("fresh coverage requires a sampled depth observation")
        else:
            expected_regime, expected_spread = _classify_depth(self.depth_sample, self.parameters)
            if (self.regime, self.spread_multiplier) != (expected_regime, expected_spread):
                raise ValueError("fresh regime and spread must match configured depth thresholds")

    @property
    def actionable(self) -> bool:
        """Whether the candidate passed its coverage gate."""

        return self.gate is DepthLiquidityGate.PASS

    @property
    def depth_base_qty(self) -> float | None:
        """Aggregate base quantity retained from the selected sample, if any."""

        return None if self.depth_sample is None else self.depth_sample.aggregate_base_qty


def _classify_depth(sample: DepthSample, parameters: DepthLiquidityParameters) -> tuple[DepthLiquidityRegime, float]:
    depth = sample.aggregate_base_qty
    if depth is None:
        raise ValueError("USDⓈ-M sampled depth requires aggregate_base_qty")
    if depth < parameters.thin_depth_base_qty:
        return DepthLiquidityRegime.THIN, parameters.thin_spread_multiplier
    if depth >= parameters.deep_depth_base_qty:
        return DepthLiquidityRegime.DEEP, parameters.deep_spread_multiplier
    return DepthLiquidityRegime.NORMAL, parameters.normal_spread_multiplier


def _validated_bars(bars: Iterable[ResearchBar]) -> tuple[ResearchBar, ...]:
    ordered = tuple(bars)
    if not ordered:
        raise ValueError("at least one research bar is required")
    exemplar = ordered[0]
    if not isinstance(exemplar, ResearchBar):
        raise TypeError("bars must contain ResearchBar records")
    if exemplar.market is not MarketType.UM:
        raise ValueError("sampled-depth liquidity candidates require USDⓈ-M research bars")
    identity = (exemplar.venue, exemplar.market, exemplar.symbol)
    previous_start: int | None = None
    for bar in ordered:
        if not isinstance(bar, ResearchBar):
            raise TypeError("bars must contain ResearchBar records")
        if bar.market is not MarketType.UM:
            raise ValueError("sampled-depth liquidity candidates require USDⓈ-M research bars")
        if (bar.venue, bar.market, bar.symbol) != identity:
            raise ValueError("bars must share venue, market, and symbol")
        if previous_start is not None and bar.minute_start_time_ms <= previous_start:
            raise ValueError("bars must be strictly ordered by minute")
        previous_start = bar.minute_start_time_ms
    return ordered


def _validated_samples(
    samples: Iterable[DepthSample], bars: tuple[ResearchBar, ...], parameters: DepthLiquidityParameters
) -> tuple[DepthSample, ...]:
    selected: list[DepthSample] = []
    previous_time: int | None = None
    identity = (bars[0].venue, bars[0].market, bars[0].symbol)
    for sample in samples:
        if not isinstance(sample, DepthSample):
            raise TypeError("depth_samples must contain DepthSample records")
        if (sample.venue, sample.market_type, sample.symbol) != identity:
            raise ValueError("depth samples must share venue, market, and symbol with bars")
        if sample.depth_percentage != parameters.depth_percentage:
            continue
        if sample.aggregate_base_qty is None:
            raise ValueError("USDⓈ-M sampled depth requires aggregate_base_qty")
        if previous_time is not None and sample.event_time_ms <= previous_time:
            raise ValueError("configured depth samples must be strictly ordered by time")
        selected.append(sample)
        previous_time = sample.event_time_ms
    return tuple(selected)


def generate_depth_liquidity_events(
    bars: Iterable[ResearchBar],
    depth_samples: Iterable[DepthSample],
    parameters: DepthLiquidityParameters,
) -> tuple[DepthLiquidityEvent, ...]:
    """Generate closed-bar, as-of sampled-depth candidates with forward markouts.

    For every bar with a complete forward horizon, the most recent configured
    percentage-band sample at or before that bar's close is retained.  A sample
    after the close is never visible to that event.  Missing and stale states
    become explicit skipped gates instead of silently being dropped or converted
    to a zero-depth observation.
    """

    if not isinstance(parameters, DepthLiquidityParameters):
        raise TypeError("parameters must be DepthLiquidityParameters")
    ordered_bars = _validated_bars(bars)
    if len(ordered_bars) <= parameters.forward_horizon_bars:
        raise ValueError("bars must extend beyond forward_horizon_bars")
    selected_samples = _validated_samples(depth_samples, ordered_bars, parameters)
    events: list[DepthLiquidityEvent] = []
    sample_index = 0
    latest: DepthSample | None = None
    last_event_index = len(ordered_bars) - parameters.forward_horizon_bars
    for index, bar in enumerate(ordered_bars[:last_event_index]):
        event_time_ms = bar.minute_start_time_ms + _MINUTE_MS
        while sample_index < len(selected_samples) and selected_samples[sample_index].event_time_ms <= event_time_ms:
            latest = selected_samples[sample_index]
            sample_index += 1
        if latest is None:
            coverage = Freshness.MISSING
            age_ms = None
            regime = DepthLiquidityRegime.UNAVAILABLE
            gate = DepthLiquidityGate.MISSING_DEPTH
            spread = parameters.unavailable_spread_multiplier
        else:
            age_ms = event_time_ms - latest.event_time_ms
            if age_ms > parameters.max_age_ms:
                coverage = Freshness.STALE
                regime = DepthLiquidityRegime.UNAVAILABLE
                gate = DepthLiquidityGate.STALE_DEPTH
                spread = parameters.unavailable_spread_multiplier
            else:
                coverage = Freshness.FRESH
                regime, spread = _classify_depth(latest, parameters)
                gate = DepthLiquidityGate.PASS
        forward_bar = ordered_bars[index + parameters.forward_horizon_bars]
        entry_price = float(bar.close)
        forward_price = float(forward_bar.close)
        events.append(
            DepthLiquidityEvent(
                event_time_ms=event_time_ms,
                forward_time_ms=forward_bar.minute_start_time_ms + _MINUTE_MS,
                entry_price=entry_price,
                forward_price=forward_price,
                forward_return=forward_price / entry_price - 1.0,
                bar=bar,
                depth_sample=latest,
                depth_age_ms=age_ms,
                coverage_state=coverage,
                regime=regime,
                gate=gate,
                spread_multiplier=spread,
                skew_multiplier=0.0,
                parameters=parameters,
            )
        )
    return tuple(events)


__all__ = [
    "DepthLiquidityEvent",
    "DepthLiquidityGate",
    "DepthLiquidityParameters",
    "DepthLiquidityRegime",
    "SAMPLED_DEPTH_LIQUIDITY_GRID",
    "generate_depth_liquidity_events",
]
