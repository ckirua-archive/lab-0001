"""Causal OI/funding-conditioned delta-imbalance candidates.

Signals are emitted only at an actual open-interest observation timestamp.  A
candidate retains the native OI and funding records that formed it; neither
series is expanded onto the footprint-bar timeline.  Funding is used only when
its source observation is already known, fresh, and outside a catalogued
unavailable period.  In particular, the unavailable August 2026 UM funding
archive is an exclusion, not an invitation to carry July funding into August.

The finite parameter grid below is declared ex ante.  This module generates
candidates only; choosing one member of the grid is deliberately a train-only
operation owned by the research/evaluation layer.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from math import isfinite
from numbers import Integral
from typing import Iterable, Literal

from .constants import MarketType
from .delta import DeltaBar, DeltaConfig, compute_delta
from .models import FootprintBar, OpenInterestFunding


Position = Literal[-1, 1]


def _utc_ms(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1_000)


# The monthly Binance Vision UM fundingRate archive for August 2026 is
# unavailable in the predeclared research range.  This interval is half-open so
# the first valid September observation is not excluded.
UNAVAILABLE_UM_FUNDING_INTERVALS: tuple[tuple[int, int], ...] = (
    (_utc_ms(2026, 8, 1), _utc_ms(2026, 9, 1)),
)


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _intervals(value: object, name: str) -> tuple[tuple[int, int], ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain (start_ms, end_ms) pairs")
    try:
        intervals = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"{name} must contain (start_ms, end_ms) pairs") from error
    normalized: list[tuple[int, int]] = []
    previous_end = 0
    for interval in intervals:
        if not isinstance(interval, tuple) or len(interval) != 2:
            raise ValueError(f"{name} must contain (start_ms, end_ms) pairs")
        start, end = interval
        start = _positive_int(start, f"{name} start")
        end = _positive_int(end, f"{name} end")
        if end <= start:
            raise ValueError(f"{name} intervals must have end after start")
        if normalized and start < previous_end:
            raise ValueError(f"{name} intervals must be ordered and non-overlapping")
        normalized.append((start, end))
        previous_end = end
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class OIFundingDeltaParameters:
    """One fully specified contrarian OI/funding/flow candidate.

    A rising open interest change plus positive funding, positive bar delta, and
    a buy imbalance stack opens a short.  The signs are mirrored for a long.
    All thresholds are absolute fractions: a funding rate of 0.0001 is one bp.
    """

    imbalance_ratio: float
    minimum_stack_length: int
    minimum_delta_fraction: float
    minimum_oi_change_fraction: float
    minimum_funding_rate: float
    max_funding_age_ms: int
    max_bar_age_ms: int
    quantity: Literal["base", "quote"] = "base"
    unavailable_funding_intervals: tuple[tuple[int, int], ...] = UNAVAILABLE_UM_FUNDING_INTERVALS

    def __post_init__(self) -> None:
        ratio = _finite(self.imbalance_ratio, "imbalance_ratio", positive=True)
        if ratio < 1.0:
            raise ValueError("imbalance_ratio must be at least one")
        object.__setattr__(self, "imbalance_ratio", ratio)
        object.__setattr__(self, "minimum_stack_length", _positive_int(self.minimum_stack_length, "minimum_stack_length"))
        delta = _finite(self.minimum_delta_fraction, "minimum_delta_fraction", positive=True)
        if delta > 1.0:
            raise ValueError("minimum_delta_fraction must not exceed one")
        object.__setattr__(self, "minimum_delta_fraction", delta)
        object.__setattr__(self, "minimum_oi_change_fraction", _finite(
            self.minimum_oi_change_fraction, "minimum_oi_change_fraction", positive=True
        ))
        object.__setattr__(self, "minimum_funding_rate", _finite(
            self.minimum_funding_rate, "minimum_funding_rate", positive=True
        ))
        object.__setattr__(self, "max_funding_age_ms", _positive_int(self.max_funding_age_ms, "max_funding_age_ms"))
        object.__setattr__(self, "max_bar_age_ms", _positive_int(self.max_bar_age_ms, "max_bar_age_ms"))
        if self.quantity not in ("base", "quote"):
            raise ValueError("quantity must be base or quote")
        object.__setattr__(self, "unavailable_funding_intervals", _intervals(
            self.unavailable_funding_intervals, "unavailable_funding_intervals"
        ))

    @property
    def signal_id(self) -> str:
        return (
            "oi-funding-delta-imbalance"
            f":ratio={self.imbalance_ratio:g}:stack={self.minimum_stack_length}"
            f":delta={self.minimum_delta_fraction:g}:oi={self.minimum_oi_change_fraction:g}"
            f":funding={self.minimum_funding_rate:g}:funding-age={self.max_funding_age_ms}"
            f":bar-age={self.max_bar_age_ms}:quantity={self.quantity}"
        )


@dataclass(frozen=True, slots=True)
class OIFundingDeltaGrid:
    """Immutable, predeclared grid whose selection must use train data only."""

    imbalance_ratios: tuple[float, ...]
    minimum_stack_lengths: tuple[int, ...]
    minimum_delta_fractions: tuple[float, ...]
    minimum_oi_change_fractions: tuple[float, ...]
    minimum_funding_rates: tuple[float, ...]
    max_funding_age_ms: int
    max_bar_age_ms: int
    quantity: Literal["base", "quote"] = "base"
    unavailable_funding_intervals: tuple[tuple[int, int], ...] = UNAVAILABLE_UM_FUNDING_INTERVALS

    def __post_init__(self) -> None:
        for name, values, validator in (
            ("imbalance_ratios", self.imbalance_ratios, lambda value: _finite(value, "imbalance_ratio", positive=True)),
            ("minimum_stack_lengths", self.minimum_stack_lengths, lambda value: _positive_int(value, "minimum_stack_length")),
            ("minimum_delta_fractions", self.minimum_delta_fractions, lambda value: _finite(value, "minimum_delta_fraction", positive=True)),
            ("minimum_oi_change_fractions", self.minimum_oi_change_fractions, lambda value: _finite(value, "minimum_oi_change_fraction", positive=True)),
            ("minimum_funding_rates", self.minimum_funding_rates, lambda value: _finite(value, "minimum_funding_rate", positive=True)),
        ):
            if isinstance(values, (str, bytes)):
                raise ValueError(f"{name} must be a non-empty iterable")
            try:
                normalized = tuple(validator(value) for value in values)
            except TypeError as error:
                raise ValueError(f"{name} must be a non-empty iterable") from error
            if not normalized or len(set(normalized)) != len(normalized):
                raise ValueError(f"{name} must be non-empty and have no duplicates")
            if name == "imbalance_ratios" and any(value < 1.0 for value in normalized):
                raise ValueError("imbalance_ratios must be at least one")
            if name == "minimum_delta_fractions" and any(value > 1.0 for value in normalized):
                raise ValueError("minimum_delta_fractions must not exceed one")
            object.__setattr__(self, name, normalized)
        object.__setattr__(self, "max_funding_age_ms", _positive_int(self.max_funding_age_ms, "max_funding_age_ms"))
        object.__setattr__(self, "max_bar_age_ms", _positive_int(self.max_bar_age_ms, "max_bar_age_ms"))
        if self.quantity not in ("base", "quote"):
            raise ValueError("quantity must be base or quote")
        object.__setattr__(self, "unavailable_funding_intervals", _intervals(
            self.unavailable_funding_intervals, "unavailable_funding_intervals"
        ))

    def parameters(self) -> tuple[OIFundingDeltaParameters, ...]:
        """Return the static Cartesian grid; this method never inspects data."""

        return tuple(
            OIFundingDeltaParameters(
                imbalance_ratio=ratio,
                minimum_stack_length=stack_length,
                minimum_delta_fraction=delta_fraction,
                minimum_oi_change_fraction=oi_fraction,
                minimum_funding_rate=funding_rate,
                max_funding_age_ms=self.max_funding_age_ms,
                max_bar_age_ms=self.max_bar_age_ms,
                quantity=self.quantity,
                unavailable_funding_intervals=self.unavailable_funding_intervals,
            )
            for ratio, stack_length, delta_fraction, oi_fraction, funding_rate in product(
                self.imbalance_ratios,
                self.minimum_stack_lengths,
                self.minimum_delta_fractions,
                self.minimum_oi_change_fractions,
                self.minimum_funding_rates,
            )
        )


# Declared before evaluating any outcome; external callers may select among these
# only from their train window.
OI_FUNDING_DELTA_GRID = OIFundingDeltaGrid(
    imbalance_ratios=(2.0, 3.0),
    minimum_stack_lengths=(1, 2),
    minimum_delta_fractions=(0.25, 0.50),
    minimum_oi_change_fractions=(0.01, 0.03),
    minimum_funding_rates=(0.00005, 0.00010),
    max_funding_age_ms=12 * 60 * 60 * 1_000,
    max_bar_age_ms=24 * 60 * 60 * 1_000,
)


@dataclass(frozen=True, slots=True)
class OIFundingDeltaEvent:
    """A causally formed native-OI-cadence candidate and its source facts."""

    event_time_ms: int
    position: Position
    oi_change_fraction: float
    delta_fraction: float
    parameters: OIFundingDeltaParameters
    triggering_delta_bar: DeltaBar
    prior_oi_observation: OpenInterestFunding
    oi_observation: OpenInterestFunding
    funding_observation: OpenInterestFunding

    def __post_init__(self) -> None:
        _positive_int(self.event_time_ms, "event_time_ms")
        if self.position not in (-1, 1):
            raise ValueError("position must be -1 (short) or 1 (long)")
        for name in ("oi_change_fraction", "delta_fraction"):
            _finite(getattr(self, name), name)
        if not isinstance(self.parameters, OIFundingDeltaParameters):
            raise TypeError("parameters must be OIFundingDeltaParameters")
        if not isinstance(self.triggering_delta_bar, DeltaBar):
            raise TypeError("triggering_delta_bar must be DeltaBar")
        for name in ("prior_oi_observation", "oi_observation", "funding_observation"):
            if not isinstance(getattr(self, name), OpenInterestFunding):
                raise TypeError(f"{name} must be OpenInterestFunding")
        bar = self.triggering_delta_bar.source
        records = (self.prior_oi_observation, self.oi_observation, self.funding_observation)
        if bar.market_type is not MarketType.UM or any(record.market_type is not MarketType.UM for record in records):
            raise ValueError("OI/funding delta candidates require USDⓈ-M records")
        identity = (bar.venue, bar.market_type, bar.symbol)
        if any((record.venue, record.market_type, record.symbol) != identity for record in records):
            raise ValueError("bar, OI, and funding records must share venue, market, and symbol")
        if self.event_time_ms != self.oi_observation.event_time_ms:
            raise ValueError("event_time_ms must equal the native OI observation timestamp")
        if not self.prior_oi_observation.event_time_ms < self.oi_observation.event_time_ms:
            raise ValueError("prior OI observation must precede the current OI observation")
        if self.funding_observation.event_time_ms > self.event_time_ms:
            raise ValueError("funding observation cannot be from the future")
        if bar.bar_end_time_ms > self.event_time_ms:
            raise ValueError("triggering bar must close before the OI observation")
        if self.event_time_ms - self.funding_observation.event_time_ms > self.parameters.max_funding_age_ms:
            raise ValueError("funding observation exceeds the configured freshness gate")
        if _excluded(self.event_time_ms, self.parameters.unavailable_funding_intervals):
            raise ValueError("event falls inside an explicitly unavailable funding interval")
        if self.event_time_ms - bar.bar_end_time_ms > self.parameters.max_bar_age_ms:
            raise ValueError("triggering bar exceeds the configured freshness gate")
        funding_rate = self.funding_observation.funding_rate
        if funding_rate is None:
            raise ValueError("funding observation requires a funding rate")
        if self.oi_change_fraction < self.parameters.minimum_oi_change_fraction:
            raise ValueError("OI change does not meet the configured threshold")
        if self.position == -1:
            if self.delta_fraction < self.parameters.minimum_delta_fraction or funding_rate < self.parameters.minimum_funding_rate:
                raise ValueError("short event does not meet positive delta and funding thresholds")
        elif self.delta_fraction > -self.parameters.minimum_delta_fraction or funding_rate > -self.parameters.minimum_funding_rate:
            raise ValueError("long event does not meet negative delta and funding thresholds")


def _validated_bars(bars: Iterable[FootprintBar]) -> tuple[FootprintBar, ...]:
    result = tuple(bars)
    if not result:
        return ()
    first = result[0]
    if not isinstance(first, FootprintBar):
        raise TypeError("bars must contain FootprintBar records")
    identity = (first.venue, first.market_type, first.symbol)
    previous_end = 0
    for bar in result:
        if not isinstance(bar, FootprintBar):
            raise TypeError("bars must contain FootprintBar records")
        if bar.market_type is not MarketType.UM:
            raise ValueError("OI/funding delta candidates require USDⓈ-M bars")
        if (bar.venue, bar.market_type, bar.symbol) != identity:
            raise ValueError("bars must share venue, market, and symbol")
        if bar.bar_end_time_ms <= previous_end:
            raise ValueError("bars must be strictly ordered by close time")
        previous_end = bar.bar_end_time_ms
    return result


def _validated_observations(observations: Iterable[OpenInterestFunding]) -> tuple[OpenInterestFunding, ...]:
    result = tuple(observations)
    if not result:
        return ()
    first = result[0]
    if not isinstance(first, OpenInterestFunding):
        raise TypeError("observations must contain OpenInterestFunding records")
    if first.market_type is not MarketType.UM:
        raise ValueError("OI/funding delta candidates require USDⓈ-M observations")
    identity = (first.venue, first.market_type, first.symbol)
    for observation in result:
        if not isinstance(observation, OpenInterestFunding):
            raise TypeError("observations must contain OpenInterestFunding records")
        if observation.market_type is not MarketType.UM:
            raise ValueError("OI/funding delta candidates require USDⓈ-M observations")
        if (observation.venue, observation.market_type, observation.symbol) != identity:
            raise ValueError("observations must share venue, market, and symbol")
    return result


def _excluded(event_time_ms: int, intervals: tuple[tuple[int, int], ...]) -> bool:
    return any(start <= event_time_ms < end for start, end in intervals)


def _is_qualifying_stack(delta_bar: DeltaBar, direction: int) -> bool:
    return any(
        int(imbalance_direction) == direction and bool(stacked)
        for imbalance_direction, stacked in zip(
            delta_bar.imbalance_direction, delta_bar.stacked_imbalance, strict=True
        )
    )


def generate_oi_funding_delta_events(
    bars: Iterable[FootprintBar],
    observations: Iterable[OpenInterestFunding],
    parameters: OIFundingDeltaParameters,
) -> tuple[OIFundingDeltaEvent, ...]:
    """Generate candidate facts at native OI timestamps, failing closed on gaps.

    An event requires a real current and strictly earlier OI observation, a
    completed fresh footprint bar, and a fresh non-future funding observation.
    Missing fields, stale sources, no qualifying stack, and explicitly excluded
    funding periods all skip that timestamp rather than imputing a value.
    """

    if not isinstance(parameters, OIFundingDeltaParameters):
        raise TypeError("parameters must be OIFundingDeltaParameters")
    ordered_bars = _validated_bars(bars)
    raw_observations = _validated_observations(observations)
    if not ordered_bars or not raw_observations:
        return ()
    bar_identity = (ordered_bars[0].venue, ordered_bars[0].market_type, ordered_bars[0].symbol)
    observation_identity = (raw_observations[0].venue, raw_observations[0].market_type, raw_observations[0].symbol)
    if bar_identity != observation_identity:
        raise ValueError("bars and observations must share venue, market, and symbol")

    delta_session = compute_delta(
        ordered_bars,
        DeltaConfig(parameters.imbalance_ratio, parameters.minimum_stack_length, parameters.quantity),
    )
    delta_bars = delta_session.bars
    bar_end_times = tuple(item.source.bar_end_time_ms for item in delta_bars)

    indexed = sorted(enumerate(raw_observations), key=lambda item: (item[1].event_time_ms, item[0]))
    oi_observations = tuple(observation for _, observation in indexed if observation.open_interest_base_qty is not None)
    funding_observations = tuple(observation for _, observation in indexed if observation.funding_rate is not None)
    funding_times = tuple(observation.event_time_ms for observation in funding_observations)
    if len(oi_observations) < 2 or not funding_observations:
        return ()

    events: list[OIFundingDeltaEvent] = []
    prior_oi: OpenInterestFunding | None = None
    for current_oi in oi_observations:
        if prior_oi is None:
            prior_oi = current_oi
            continue
        if current_oi.event_time_ms <= prior_oi.event_time_ms:
            # A duplicate native timestamp cannot establish elapsed OI change.
            prior_oi = current_oi
            continue
        prior_value = prior_oi.open_interest_base_qty
        current_value = current_oi.open_interest_base_qty
        if prior_value is None or current_value is None or prior_value <= 0.0:
            prior_oi = current_oi
            continue
        oi_change = (current_value - prior_value) / prior_value
        if oi_change < parameters.minimum_oi_change_fraction:
            prior_oi = current_oi
            continue
        event_time = current_oi.event_time_ms
        if _excluded(event_time, parameters.unavailable_funding_intervals):
            prior_oi = current_oi
            continue
        funding_index = bisect_right(funding_times, event_time) - 1
        if funding_index < 0:
            prior_oi = current_oi
            continue
        funding = funding_observations[funding_index]
        if event_time - funding.event_time_ms > parameters.max_funding_age_ms:
            prior_oi = current_oi
            continue
        bar_index = bisect_right(bar_end_times, event_time) - 1
        if bar_index < 0:
            prior_oi = current_oi
            continue
        delta_bar = delta_bars[bar_index]
        if event_time - delta_bar.source.bar_end_time_ms > parameters.max_bar_age_ms:
            prior_oi = current_oi
            continue
        total_volume = float(delta_bar.buy_volume.sum() + delta_bar.sell_volume.sum())
        if total_volume <= 0.0:
            prior_oi = current_oi
            continue
        delta_fraction = delta_bar.delta / total_volume
        position: Position | None = None
        if (
            delta_fraction >= parameters.minimum_delta_fraction
            and funding.funding_rate is not None
            and funding.funding_rate >= parameters.minimum_funding_rate
            and _is_qualifying_stack(delta_bar, 1)
        ):
            position = -1
        elif (
            delta_fraction <= -parameters.minimum_delta_fraction
            and funding.funding_rate is not None
            and funding.funding_rate <= -parameters.minimum_funding_rate
            and _is_qualifying_stack(delta_bar, -1)
        ):
            position = 1
        if position is not None:
            events.append(OIFundingDeltaEvent(
                event_time_ms=event_time,
                position=position,
                oi_change_fraction=oi_change,
                delta_fraction=delta_fraction,
                parameters=parameters,
                triggering_delta_bar=delta_bar,
                prior_oi_observation=prior_oi,
                oi_observation=current_oi,
                funding_observation=funding,
            ))
        prior_oi = current_oi
    return tuple(events)


__all__ = [
    "OI_FUNDING_DELTA_GRID",
    "OIFundingDeltaEvent",
    "OIFundingDeltaGrid",
    "OIFundingDeltaParameters",
    "Position",
    "UNAVAILABLE_UM_FUNDING_INTERVALS",
    "generate_oi_funding_delta_events",
]
