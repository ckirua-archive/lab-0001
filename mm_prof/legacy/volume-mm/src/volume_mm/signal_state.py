"""Bounded, incremental per-market state for quote-signal inputs.

This module deliberately does not choose a trading signal or submit orders.  It accepts
only normalized observations for one market, keeps fixed-size trade storage, and emits a
small immutable state update after each accepted observation.  Consumers can therefore
apply their own signal logic without accidentally reading a future observation or an
unbounded session history.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import numpy as np

from .constants import MarketType
from .models import DepthSample, OpenInterestFunding, Trade


class ObservationKind(StrEnum):
    """The normalized record that caused a state update."""

    TRADE = "trade"
    DEPTH = "depth"
    OPEN_INTEREST_FUNDING = "open_interest_funding"


class Freshness(StrEnum):
    """Whether an ancillary input is usable at the update event time."""

    FRESH = "fresh"
    MISSING = "missing"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class SignalStateConfig:
    """Limits and UTC-aligned session settings for :class:`IncrementalSignalState`.

    ``session_offset_ms`` permits a fixed daily/session roll offset without injecting a
    calendar dependency.  It is interpreted relative to the Unix epoch.
    """

    session_duration_ms: int = 86_400_000
    session_offset_ms: int = 0
    trade_capacity: int = 4_096
    max_ancillary_age_ms: int = 60_000
    max_funding_age_ms: int = 28_800_000
    max_trade_quantity: float = 1.0e12
    max_depth_quantity: float = 1.0e15
    max_open_interest_quantity: float = 1.0e15
    max_abs_funding_rate: float = 1.0
    max_trade_price_change_bps: float = 50_000.0

    def __post_init__(self) -> None:
        for field_name in (
            "session_duration_ms",
            "trade_capacity",
            "max_ancillary_age_ms",
            "max_funding_age_ms",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if isinstance(self.session_offset_ms, bool) or not isinstance(self.session_offset_ms, int):
            raise ValueError("session_offset_ms must be an integer")
        for field_name in (
            "max_trade_quantity",
            "max_depth_quantity",
            "max_open_interest_quantity",
            "max_abs_funding_rate",
            "max_trade_price_change_bps",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be a finite positive number")


@dataclass(frozen=True, slots=True)
class SignalStateUpdate:
    """Compact, auditable inputs available after one normalized observation.

    A false ``quote_inputs_usable`` is intentionally fail-closed: signal consumers must
    use neutral skew, a wider spread, and inventory-unwind behaviour until it is true.
    ``error_flags`` describes an invalid current observation; ancillary freshness is
    exposed separately so missing data cannot be mistaken for a valid zero.
    """

    venue: str
    market_type: MarketType
    symbol: str
    event_time_ms: int
    session_start_time_ms: int
    session_end_time_ms: int
    observation_kind: ObservationKind
    source_file: str
    source_sha256: str
    ingest_version: str
    session_reset: bool
    quote_inputs_usable: bool
    neutral_skew_required: bool
    wider_spread_required: bool
    inventory_unwind_required: bool
    depth_freshness: Freshness
    open_interest_freshness: Freshness
    funding_freshness: Freshness
    error_flags: tuple[str, ...]
    trade_count: int
    retained_trade_count: int
    last_trade_price: float | None
    vwap_price: float | None
    signed_trade_quantity: float
    total_trade_quantity: float
    flow_imbalance: float
    depth_quantity: float | None
    open_interest_quantity: float | None
    open_interest_change: float | None
    funding_rate: float | None
    features: tuple[tuple[str, float], ...]


class IncrementalSignalState:
    """Incrementally aggregate one market's chronologically ordered observations.

    The trade ring is preallocated once and overwrites its oldest entry after
    ``trade_capacity`` observations.  Session aggregates are maintained in scalar form,
    so an update never scans prior session observations.
    """

    __slots__ = (
        "_config",
        "_venue",
        "_market_type",
        "_symbol",
        "_last_event_time_ms",
        "_session_start_time_ms",
        "_trade_ring",
        "_trade_ring_size",
        "_trade_ring_next",
        "_trade_count",
        "_last_trade_price",
        "_trade_quantity",
        "_signed_trade_quantity",
        "_trade_notional",
        "_depth_time_ms",
        "_depth_quantity",
        "_open_interest_time_ms",
        "_open_interest_quantity",
        "_previous_open_interest_quantity",
        "_funding_observation_time_ms",
        "_funding_time_ms",
        "_funding_rate",
    )

    def __init__(self, config: SignalStateConfig | None = None) -> None:
        self._config = config or SignalStateConfig()
        self._venue: str | None = None
        self._market_type: MarketType | None = None
        self._symbol: str | None = None
        self._last_event_time_ms: int | None = None
        self._session_start_time_ms: int | None = None
        # Columns: event time, price, signed native quantity.  It is never exposed mutable.
        self._trade_ring = np.empty((self._config.trade_capacity, 3), dtype=np.float64)
        self._trade_ring_size = 0
        self._trade_ring_next = 0
        self._clear_session_values()

    @property
    def retained_trade_count(self) -> int:
        """Number of observations retained in the fixed-size ring."""

        return self._trade_ring_size

    @property
    def last_event_time_ms(self) -> int | None:
        """The latest accepted event time, including rejected extreme observations."""

        return self._last_event_time_ms

    def ingest(self, observation: Trade | DepthSample | OpenInterestFunding) -> SignalStateUpdate:
        """Ingest one observation and return the compact resulting state."""

        if isinstance(observation, Trade):
            return self.ingest_trade(observation)
        if isinstance(observation, DepthSample):
            return self.ingest_depth(observation)
        if isinstance(observation, OpenInterestFunding):
            return self.ingest_open_interest_funding(observation)
        raise TypeError("observation must be a Trade, DepthSample, or OpenInterestFunding")

    def ingest_trade(self, trade: Trade) -> SignalStateUpdate:
        """Update session trade aggregates without traversing prior trades."""

        reset = self._begin_observation(trade)
        quantity = _native_quantity(trade.contracts_qty, trade.base_qty, trade.quote_qty)
        errors: tuple[str, ...] = ()
        notional = trade.price * quantity
        signed_quantity = -quantity if trade.is_buyer_maker else quantity
        if quantity > self._config.max_trade_quantity:
            errors = ("extreme_trade_quantity",)
        elif not isfinite(notional) or not isfinite(self._trade_quantity + quantity) or not isfinite(
            self._signed_trade_quantity + signed_quantity
        ):
            errors = ("extreme_trade_aggregate",)
        elif self._last_trade_price is not None:
            movement_bps = abs(trade.price - self._last_trade_price) / self._last_trade_price * 10_000.0
            if movement_bps > self._config.max_trade_price_change_bps:
                errors = ("extreme_trade_price_change",)

        if not errors:
            index = self._trade_ring_next
            self._trade_ring[index, 0] = trade.event_time_ms
            self._trade_ring[index, 1] = trade.price
            self._trade_ring[index, 2] = signed_quantity
            self._trade_ring_next = (index + 1) % self._config.trade_capacity
            self._trade_ring_size = min(self._trade_ring_size + 1, self._config.trade_capacity)
            self._trade_count += 1
            self._last_trade_price = trade.price
            self._trade_quantity += quantity
            self._signed_trade_quantity += signed_quantity
            self._trade_notional += notional
        return self._snapshot(trade, ObservationKind.TRADE, reset, errors)

    def ingest_depth(self, depth: DepthSample) -> SignalStateUpdate:
        """Store the latest aggregate depth observation for this market."""

        reset = self._begin_observation(depth)
        quantity = _native_quantity(
            depth.aggregate_contracts_qty,
            depth.aggregate_base_qty,
            depth.aggregate_quote_qty,
        )
        errors: tuple[str, ...] = ()
        if quantity > self._config.max_depth_quantity:
            errors = ("extreme_depth_quantity",)
        else:
            self._depth_time_ms = depth.event_time_ms
            self._depth_quantity = quantity
        return self._snapshot(depth, ObservationKind.DEPTH, reset, errors)

    def ingest_open_interest_funding(self, observation: OpenInterestFunding) -> SignalStateUpdate:
        """Store latest OI/funding values while rejecting invalid temporal provenance."""

        reset = self._begin_observation(observation)
        errors: list[str] = []
        open_interest = _native_quantity_or_none(
            observation.open_interest_contracts_qty,
            observation.open_interest_base_qty,
            observation.open_interest_quote_qty,
        )
        if open_interest is not None and open_interest > self._config.max_open_interest_quantity:
            errors.append("extreme_open_interest_quantity")
        if observation.funding_rate is not None and abs(observation.funding_rate) > self._config.max_abs_funding_rate:
            errors.append("extreme_funding_rate")
        if observation.funding_time_ms is not None and observation.funding_time_ms > observation.event_time_ms:
            errors.append("future_funding_time")
        error_flags = tuple(errors)
        if not error_flags:
            if open_interest is not None:
                self._previous_open_interest_quantity = self._open_interest_quantity
                self._open_interest_quantity = open_interest
                self._open_interest_time_ms = observation.event_time_ms
            if observation.funding_rate is not None:
                self._funding_rate = observation.funding_rate
                self._funding_time_ms = observation.funding_time_ms
                self._funding_observation_time_ms = observation.event_time_ms
        return self._snapshot(observation, ObservationKind.OPEN_INTEREST_FUNDING, reset, error_flags)

    def _begin_observation(self, observation: Trade | DepthSample | OpenInterestFunding) -> bool:
        self._check_identity(observation.venue, observation.market_type, observation.symbol)
        if self._last_event_time_ms is not None and observation.event_time_ms < self._last_event_time_ms:
            raise ValueError("event_time_ms must be monotonic (non-decreasing)")
        self._last_event_time_ms = observation.event_time_ms
        start = self._session_start(observation.event_time_ms)
        reset = start != self._session_start_time_ms
        if reset:
            self._session_start_time_ms = start
            self._clear_session_values()
        return reset

    def _check_identity(self, venue: str, market_type: MarketType, symbol: str) -> None:
        if self._venue is None:
            self._venue = venue
            self._market_type = market_type
            self._symbol = symbol
            return
        if (venue, market_type, symbol) != (self._venue, self._market_type, self._symbol):
            raise ValueError("all observations must have the same venue, market_type, and symbol")

    def _session_start(self, event_time_ms: int) -> int:
        return ((event_time_ms - self._config.session_offset_ms) // self._config.session_duration_ms) * self._config.session_duration_ms + self._config.session_offset_ms

    def _clear_session_values(self) -> None:
        self._trade_ring_size = 0
        self._trade_ring_next = 0
        self._trade_count = 0
        self._last_trade_price: float | None = None
        self._trade_quantity = 0.0
        self._signed_trade_quantity = 0.0
        self._trade_notional = 0.0
        self._depth_time_ms: int | None = None
        self._depth_quantity: float | None = None
        self._open_interest_time_ms: int | None = None
        self._open_interest_quantity: float | None = None
        self._previous_open_interest_quantity: float | None = None
        self._funding_observation_time_ms: int | None = None
        self._funding_time_ms: int | None = None
        self._funding_rate: float | None = None

    def _snapshot(
        self,
        observation: Trade | DepthSample | OpenInterestFunding,
        kind: ObservationKind,
        session_reset: bool,
        error_flags: tuple[str, ...],
    ) -> SignalStateUpdate:
        depth_freshness = _freshness(self._depth_time_ms, observation.event_time_ms, self._config.max_ancillary_age_ms)
        open_interest_freshness = _freshness(
            self._open_interest_time_ms, observation.event_time_ms, self._config.max_ancillary_age_ms
        )
        funding_freshness = _freshness(self._funding_time_ms, observation.event_time_ms, self._config.max_funding_age_ms)
        quote_inputs_usable = (
            not error_flags
            and self._last_trade_price is not None
            and depth_freshness is Freshness.FRESH
            and open_interest_freshness is Freshness.FRESH
            and funding_freshness is Freshness.FRESH
        )
        flow_imbalance = self._signed_trade_quantity / self._trade_quantity if self._trade_quantity else 0.0
        vwap_price = self._trade_notional / self._trade_quantity if self._trade_quantity else None
        open_interest_change = (
            self._open_interest_quantity - self._previous_open_interest_quantity
            if self._open_interest_quantity is not None and self._previous_open_interest_quantity is not None
            else None
        )
        features = _features(
            trade_count=self._trade_count,
            retained_trade_count=self._trade_ring_size,
            total_trade_quantity=self._trade_quantity,
            signed_trade_quantity=self._signed_trade_quantity,
            flow_imbalance=flow_imbalance,
            last_trade_price=self._last_trade_price,
            vwap_price=vwap_price,
            depth_quantity=self._depth_quantity,
            open_interest_quantity=self._open_interest_quantity,
            open_interest_change=open_interest_change,
            funding_rate=self._funding_rate,
        )
        assert self._venue is not None and self._market_type is not None and self._symbol is not None
        assert self._session_start_time_ms is not None
        return SignalStateUpdate(
            venue=self._venue,
            market_type=self._market_type,
            symbol=self._symbol,
            event_time_ms=observation.event_time_ms,
            session_start_time_ms=self._session_start_time_ms,
            session_end_time_ms=self._session_start_time_ms + self._config.session_duration_ms,
            observation_kind=kind,
            source_file=observation.source_file,
            source_sha256=observation.source_sha256,
            ingest_version=observation.ingest_version,
            session_reset=session_reset,
            quote_inputs_usable=quote_inputs_usable,
            neutral_skew_required=not quote_inputs_usable,
            wider_spread_required=not quote_inputs_usable,
            inventory_unwind_required=not quote_inputs_usable,
            depth_freshness=depth_freshness,
            open_interest_freshness=open_interest_freshness,
            funding_freshness=funding_freshness,
            error_flags=error_flags,
            trade_count=self._trade_count,
            retained_trade_count=self._trade_ring_size,
            last_trade_price=self._last_trade_price,
            vwap_price=vwap_price,
            signed_trade_quantity=self._signed_trade_quantity,
            total_trade_quantity=self._trade_quantity,
            flow_imbalance=flow_imbalance,
            depth_quantity=self._depth_quantity,
            open_interest_quantity=self._open_interest_quantity,
            open_interest_change=open_interest_change,
            funding_rate=self._funding_rate,
            features=features,
        )


def _native_quantity(contracts: float | None, base: float | None, quote: float | None) -> float:
    value = _native_quantity_or_none(contracts, base, quote)
    if value is None:
        raise ValueError("normalized observation requires a native quantity")
    return value


def _native_quantity_or_none(contracts: float | None, base: float | None, quote: float | None) -> float | None:
    if contracts is not None:
        return float(contracts)
    if base is not None:
        return float(base)
    if quote is not None:
        return float(quote)
    return None


def _freshness(sample_time_ms: int | None, event_time_ms: int, max_age_ms: int) -> Freshness:
    if sample_time_ms is None:
        return Freshness.MISSING
    # Monotonic ingestion makes a negative age impossible for state-held samples.
    return Freshness.FRESH if event_time_ms - sample_time_ms <= max_age_ms else Freshness.STALE


def _features(**values: float | int | None) -> tuple[tuple[str, float], ...]:
    """Return a stable, finite-only feature tuple without sentinel values for missing data."""

    return tuple((name, float(value)) for name, value in values.items() if value is not None)


__all__ = [
    "Freshness",
    "IncrementalSignalState",
    "ObservationKind",
    "SignalStateConfig",
    "SignalStateUpdate",
]
