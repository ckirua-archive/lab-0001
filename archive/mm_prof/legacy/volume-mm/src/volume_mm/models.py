"""Immutable canonical records for normalized market-profile research data."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import TypeVar

from .constants import AggressorSide, DepthKind, MarketType, ZoneType


_EnumT = TypeVar("_EnumT", bound=Enum)
PriceVolume = tuple[tuple[float, float], ...]


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_identifier(value: str | int, field_name: str) -> None:
    if isinstance(value, str):
        _require_text(value, field_name)
    elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-empty string or non-negative integer")


def _require_time(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive UTC epoch-millisecond integer")


def _require_nonnegative(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a finite, non-negative number")


def _require_finite_number(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")


def _require_positive(value: float, field_name: str) -> None:
    _require_nonnegative(value, field_name)
    if value == 0:
        raise ValueError(f"{field_name} must be greater than zero")


def _require_optional_nonnegative(value: float | None, field_name: str) -> None:
    if value is not None:
        _require_nonnegative(value, field_name)


def _coerce_enum(value: _EnumT | str, enum_type: type[_EnumT], field_name: str) -> _EnumT:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            pass
    choices = ", ".join(member.value for member in enum_type)
    raise ValueError(f"{field_name} must be one of: {choices}")


def _validate_sha256(value: str) -> None:
    _require_text(value, "source_sha256")
    if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
        raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 digest")


def _validate_price_range(low_price: float, high_price: float, prefix: str = "") -> None:
    _require_positive(low_price, f"{prefix}low_price")
    _require_positive(high_price, f"{prefix}high_price")
    if low_price > high_price:
        raise ValueError(f"{prefix}low_price cannot exceed {prefix}high_price")


def _validate_native_quantity(
    market_type: MarketType,
    contracts_qty: float | None,
    base_qty: float | None,
    quote_qty: float | None,
    prefix: str,
    *,
    required: bool = True,
) -> None:
    _require_optional_nonnegative(contracts_qty, f"{prefix}contracts_qty")
    _require_optional_nonnegative(base_qty, f"{prefix}base_qty")
    _require_optional_nonnegative(quote_qty, f"{prefix}quote_qty")
    if market_type is MarketType.UM:
        if contracts_qty is not None:
            raise ValueError(f"{prefix}contracts_qty is not valid for UM records")
        if required and base_qty is None:
            raise ValueError(f"{prefix}base_qty is required for UM records")
    elif market_type is MarketType.CM:
        if required and contracts_qty is None:
            raise ValueError(f"{prefix}contracts_qty is required for CM records")
    else:  # Defensive even though MarketType is validated on MarketRecord.
        raise ValueError("unsupported market_type")


def _validate_histogram(histogram: PriceVolume, field_name: str) -> None:
    if not isinstance(histogram, tuple) or not histogram:
        raise ValueError(f"{field_name} must contain at least one price-volume level")
    previous_price: float | None = None
    for level in histogram:
        if not isinstance(level, tuple) or len(level) != 2:
            raise ValueError(f"{field_name} entries must be (price, quantity) pairs")
        price, quantity = level
        _require_positive(price, f"{field_name} price")
        _require_nonnegative(quantity, f"{field_name} quantity")
        if previous_price is not None and price <= previous_price:
            raise ValueError(f"{field_name} prices must be strictly increasing")
        previous_price = price


@dataclass(frozen=True, slots=True)
class MarketRecord:
    """Source identity common to every canonical record.

    ``event_time_ms`` is always a UTC epoch-millisecond timestamp.  The source fields are
    retained on derived records as well, so a profile or signal can be traced to its input.
    """

    venue: str
    market_type: MarketType
    symbol: str
    event_time_ms: int
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        _require_text(self.venue, "venue")
        object.__setattr__(self, "market_type", _coerce_enum(self.market_type, MarketType, "market_type"))
        _require_text(self.symbol, "symbol")
        _require_time(self.event_time_ms, "event_time_ms")
        _require_text(self.source_file, "source_file")
        _validate_sha256(self.source_sha256)
        _require_text(self.ingest_version, "ingest_version")


@dataclass(frozen=True, slots=True)
class Trade(MarketRecord):
    """A normalized trade; buyer-maker trades have sell-side aggression."""

    trade_id: str | int
    price: float
    is_buyer_maker: bool
    contracts_qty: float | None = None
    base_qty: float | None = None
    quote_qty: float | None = None

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_identifier(self.trade_id, "trade_id")
        _require_positive(self.price, "price")
        if not isinstance(self.is_buyer_maker, bool):
            raise ValueError("is_buyer_maker must be a bool")
        _validate_native_quantity(
            self.market_type, self.contracts_qty, self.base_qty, self.quote_qty, "", required=True
        )

    @property
    def aggressor_side(self) -> AggressorSide:
        """The initiated side implied by Binance's buyer-maker flag."""
        return AggressorSide.SELL if self.is_buyer_maker else AggressorSide.BUY


@dataclass(frozen=True, slots=True)
class DepthSample(MarketRecord):
    """A side-less sampled aggregate book-depth observation, never L2/BBO data.

    ``depth_percentage`` is the finite signed source band. Its sign is retained
    as published and does not identify a bid or ask side.
    """

    depth_percentage: float
    aggregate_contracts_qty: float | None = None
    aggregate_base_qty: float | None = None
    aggregate_quote_qty: float | None = None
    depth_kind: DepthKind = DepthKind.SAMPLED_AGGREGATE

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_finite_number(self.depth_percentage, "depth_percentage")
        depth_kind = _coerce_enum(self.depth_kind, DepthKind, "depth_kind")
        if depth_kind is not DepthKind.SAMPLED_AGGREGATE:
            raise ValueError("DepthSample only represents sampled aggregate depth, never L2/BBO")
        object.__setattr__(self, "depth_kind", depth_kind)
        _validate_native_quantity(
            self.market_type,
            self.aggregate_contracts_qty,
            self.aggregate_base_qty,
            self.aggregate_quote_qty,
            "aggregate_",
        )


@dataclass(frozen=True, slots=True)
class Liquidation(MarketRecord):
    """A liquidation report in venue-native quantity units."""

    liquidation_id: str
    side: AggressorSide
    price: float
    contracts_qty: float | None = None
    base_qty: float | None = None
    quote_qty: float | None = None

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_text(self.liquidation_id, "liquidation_id")
        object.__setattr__(self, "side", _coerce_enum(self.side, AggressorSide, "side"))
        _require_positive(self.price, "price")
        _validate_native_quantity(
            self.market_type, self.contracts_qty, self.base_qty, self.quote_qty, "", required=True
        )


@dataclass(frozen=True, slots=True)
class OpenInterestFunding(MarketRecord):
    """Open interest and/or funding at the exchange's reporting cadence."""

    open_interest_contracts_qty: float | None = None
    open_interest_base_qty: float | None = None
    open_interest_quote_qty: float | None = None
    funding_rate: float | None = None
    funding_time_ms: int | None = None

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _validate_native_quantity(
            self.market_type,
            self.open_interest_contracts_qty,
            self.open_interest_base_qty,
            self.open_interest_quote_qty,
            "open_interest_",
            required=False,
        )
        if (
            self.market_type is MarketType.UM
            and self.open_interest_quote_qty is not None
            and self.open_interest_base_qty is None
        ):
            raise ValueError("open_interest_base_qty is required when UM open interest is present")
        if self.funding_rate is not None:
            if isinstance(self.funding_rate, bool) or not isinstance(self.funding_rate, (int, float)) or not isfinite(self.funding_rate):
                raise ValueError("funding_rate must be a finite number")
        if self.funding_time_ms is not None:
            _require_time(self.funding_time_ms, "funding_time_ms")
        has_open_interest = (
            self.open_interest_contracts_qty is not None or self.open_interest_base_qty is not None
        )
        if not has_open_interest and self.funding_rate is None:
            raise ValueError("an OpenInterestFunding record requires open interest and/or funding_rate")
        if self.funding_rate is not None and self.funding_time_ms is None:
            raise ValueError("funding_time_ms is required when funding_rate is present")


@dataclass(frozen=True, slots=True)
class FootprintCell(MarketRecord):
    """Bid/ask-aggressor volume at one price level within a footprint bar."""

    bar_start_time_ms: int
    bar_end_time_ms: int
    price: float
    buy_contracts_qty: float | None = None
    sell_contracts_qty: float | None = None
    buy_base_qty: float | None = None
    sell_base_qty: float | None = None
    buy_quote_qty: float | None = None
    sell_quote_qty: float | None = None
    imbalance_side: AggressorSide | None = None
    imbalance_ratio: float | None = None
    stack_length: int = 0

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_time(self.bar_start_time_ms, "bar_start_time_ms")
        _require_time(self.bar_end_time_ms, "bar_end_time_ms")
        if self.bar_end_time_ms < self.bar_start_time_ms:
            raise ValueError("bar_end_time_ms cannot precede bar_start_time_ms")
        _require_positive(self.price, "price")
        _validate_native_quantity(
            self.market_type, self.buy_contracts_qty, self.buy_base_qty, self.buy_quote_qty, "buy_"
        )
        _validate_native_quantity(
            self.market_type, self.sell_contracts_qty, self.sell_base_qty, self.sell_quote_qty, "sell_"
        )
        if self.imbalance_side is not None:
            object.__setattr__(
                self, "imbalance_side", _coerce_enum(self.imbalance_side, AggressorSide, "imbalance_side")
            )
        if self.imbalance_ratio is not None:
            _require_positive(self.imbalance_ratio, "imbalance_ratio")
            if self.imbalance_ratio < 1:
                raise ValueError("imbalance_ratio must be at least one")
        if isinstance(self.stack_length, bool) or not isinstance(self.stack_length, int) or self.stack_length < 0:
            raise ValueError("stack_length must be a non-negative integer")
        if self.imbalance_side is None and (self.imbalance_ratio is not None or self.stack_length != 0):
            raise ValueError("imbalance_ratio and stack_length require imbalance_side")
        if self.imbalance_side is not None and (self.imbalance_ratio is None or self.stack_length == 0):
            raise ValueError("an imbalance_side requires imbalance_ratio and positive stack_length")


@dataclass(frozen=True, slots=True)
class FootprintBar(MarketRecord):
    """An activity-parameterized footprint bar and its price-level cells."""

    bar_start_time_ms: int
    bar_end_time_ms: int
    bar_kind: str
    bar_size: float
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    buy_contracts_qty: float | None = None
    sell_contracts_qty: float | None = None
    buy_base_qty: float | None = None
    sell_base_qty: float | None = None
    buy_quote_qty: float | None = None
    sell_quote_qty: float | None = None
    cells: tuple[FootprintCell, ...] = ()

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_time(self.bar_start_time_ms, "bar_start_time_ms")
        _require_time(self.bar_end_time_ms, "bar_end_time_ms")
        if self.bar_end_time_ms < self.bar_start_time_ms:
            raise ValueError("bar_end_time_ms cannot precede bar_start_time_ms")
        _require_text(self.bar_kind, "bar_kind")
        _require_positive(self.bar_size, "bar_size")
        _require_positive(self.open_price, "open_price")
        _validate_price_range(self.low_price, self.high_price)
        _require_positive(self.close_price, "close_price")
        if not self.low_price <= self.open_price <= self.high_price:
            raise ValueError("open_price must be inside the bar price range")
        if not self.low_price <= self.close_price <= self.high_price:
            raise ValueError("close_price must be inside the bar price range")
        _validate_native_quantity(
            self.market_type, self.buy_contracts_qty, self.buy_base_qty, self.buy_quote_qty, "buy_"
        )
        _validate_native_quantity(
            self.market_type, self.sell_contracts_qty, self.sell_base_qty, self.sell_quote_qty, "sell_"
        )
        if not isinstance(self.cells, tuple):
            raise ValueError("cells must be an immutable tuple")
        previous_price: float | None = None
        for cell in self.cells:
            if not isinstance(cell, FootprintCell):
                raise ValueError("cells must contain FootprintCell records")
            if (
                cell.venue,
                cell.market_type,
                cell.symbol,
                cell.bar_start_time_ms,
                cell.bar_end_time_ms,
            ) != (
                self.venue,
                self.market_type,
                self.symbol,
                self.bar_start_time_ms,
                self.bar_end_time_ms,
            ):
                raise ValueError("footprint cells must belong to the same venue, market, symbol, and bar")
            if previous_price is not None and cell.price <= previous_price:
                raise ValueError("footprint cells must be strictly ordered by price")
            previous_price = cell.price


@dataclass(frozen=True, slots=True)
class Profile(MarketRecord):
    """A session, rolling, or composite price-volume distribution."""

    profile_id: str
    window_start_time_ms: int
    window_end_time_ms: int
    poc_price: float
    value_area_low_price: float
    value_area_high_price: float
    total_contracts_qty: float | None = None
    total_base_qty: float | None = None
    total_quote_qty: float | None = None
    price_contracts_qty: PriceVolume = ()
    price_base_qty: PriceVolume = ()
    price_quote_qty: PriceVolume = ()
    value_area_fraction: float = 0.70

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_text(self.profile_id, "profile_id")
        _require_time(self.window_start_time_ms, "window_start_time_ms")
        _require_time(self.window_end_time_ms, "window_end_time_ms")
        if self.window_end_time_ms < self.window_start_time_ms:
            raise ValueError("window_end_time_ms cannot precede window_start_time_ms")
        _require_positive(self.poc_price, "poc_price")
        _validate_price_range(self.value_area_low_price, self.value_area_high_price, "value_area_")
        if not self.value_area_low_price <= self.poc_price <= self.value_area_high_price:
            raise ValueError("poc_price must be inside the value area")
        _validate_native_quantity(
            self.market_type, self.total_contracts_qty, self.total_base_qty, self.total_quote_qty, "total_"
        )
        _require_positive(self.value_area_fraction, "value_area_fraction")
        if self.value_area_fraction > 1:
            raise ValueError("value_area_fraction cannot exceed one")
        if self.market_type is MarketType.UM:
            _validate_histogram(self.price_base_qty, "price_base_qty")
            if self.price_contracts_qty:
                raise ValueError("price_contracts_qty is not valid for UM profiles")
        else:
            _validate_histogram(self.price_contracts_qty, "price_contracts_qty")
        if self.price_quote_qty:
            _validate_histogram(self.price_quote_qty, "price_quote_qty")
        for histogram, name in (
            (self.price_contracts_qty, "price_contracts_qty"),
            (self.price_base_qty, "price_base_qty"),
        ):
            if histogram and (name != "price_contracts_qty" or self.market_type is MarketType.CM):
                _validate_histogram(histogram, name)


@dataclass(frozen=True, slots=True)
class VwapBands(MarketRecord):
    """A volume-weighted average price and optional standard-deviation bands."""

    anchor_id: str
    window_start_time_ms: int
    window_end_time_ms: int
    vwap_price: float
    weighted_price_stddev: float
    contracts_qty: float | None = None
    base_qty: float | None = None
    quote_qty: float | None = None
    band_stddev_multipliers: tuple[float, ...] = (1.0, 2.0)
    lower_band_prices: tuple[float, ...] = ()
    upper_band_prices: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_text(self.anchor_id, "anchor_id")
        _require_time(self.window_start_time_ms, "window_start_time_ms")
        _require_time(self.window_end_time_ms, "window_end_time_ms")
        if self.window_end_time_ms < self.window_start_time_ms:
            raise ValueError("window_end_time_ms cannot precede window_start_time_ms")
        _require_positive(self.vwap_price, "vwap_price")
        _require_nonnegative(self.weighted_price_stddev, "weighted_price_stddev")
        _validate_native_quantity(
            self.market_type, self.contracts_qty, self.base_qty, self.quote_qty, "", required=True
        )
        if not isinstance(self.band_stddev_multipliers, tuple):
            raise ValueError("band_stddev_multipliers must be an immutable tuple")
        for multiplier in self.band_stddev_multipliers:
            _require_positive(multiplier, "band_stddev_multipliers entry")
        if len(self.lower_band_prices) != len(self.upper_band_prices):
            raise ValueError("lower_band_prices and upper_band_prices must have the same length")
        if self.lower_band_prices and len(self.lower_band_prices) != len(self.band_stddev_multipliers):
            raise ValueError("band price tuples must align with band_stddev_multipliers")
        for lower, upper in zip(self.lower_band_prices, self.upper_band_prices, strict=True):
            _validate_price_range(lower, upper, "band_")
            if not lower <= self.vwap_price <= upper:
                raise ValueError("VWAP must be inside every supplied band")


@dataclass(frozen=True, slots=True)
class UntestedZone(MarketRecord):
    """A naked-POC, gap, or tail zone tracked until partial or full fill."""

    zone_id: str
    zone_type: ZoneType
    created_time_ms: int
    origin_session_id: str
    low_price: float
    high_price: float
    fill_fraction: float = 0.0
    filled_time_ms: int | None = None
    time_to_fill_ms: int | None = None
    filled_low_price: float | None = None
    filled_high_price: float | None = None

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_text(self.zone_id, "zone_id")
        object.__setattr__(self, "zone_type", _coerce_enum(self.zone_type, ZoneType, "zone_type"))
        _require_time(self.created_time_ms, "created_time_ms")
        if self.event_time_ms < self.created_time_ms:
            raise ValueError("event_time_ms cannot precede created_time_ms")
        _require_text(self.origin_session_id, "origin_session_id")
        _validate_price_range(self.low_price, self.high_price)
        _require_nonnegative(self.fill_fraction, "fill_fraction")
        if self.fill_fraction > 1:
            raise ValueError("fill_fraction cannot exceed one")
        if self.filled_time_ms is None:
            if self.fill_fraction != 0 or self.time_to_fill_ms is not None:
                raise ValueError("a fill time is required for a partial or full fill")
            if self.filled_low_price is not None or self.filled_high_price is not None:
                raise ValueError("filled prices require filled_time_ms")
            return
        _require_time(self.filled_time_ms, "filled_time_ms")
        if self.filled_time_ms < self.created_time_ms:
            raise ValueError("filled_time_ms cannot precede created_time_ms")
        if self.fill_fraction == 0:
            raise ValueError("filled_time_ms requires a positive fill_fraction")
        expected_time_to_fill = self.filled_time_ms - self.created_time_ms
        if self.time_to_fill_ms != expected_time_to_fill:
            raise ValueError("time_to_fill_ms must equal filled_time_ms minus created_time_ms")
        if self.filled_low_price is None or self.filled_high_price is None:
            raise ValueError("filled prices are required for a partial or full fill")
        _validate_price_range(self.filled_low_price, self.filled_high_price, "filled_")
        if self.filled_low_price < self.low_price or self.filled_high_price > self.high_price:
            raise ValueError("filled price range must remain inside the original zone")


@dataclass(frozen=True, slots=True)
class SignalSnapshot(MarketRecord):
    """An immutable quote-control snapshot produced from profile and order-flow signals."""

    mid_price: float
    skew_multiplier: float
    spread_multiplier: float = 1.0
    size_multiplier: float = 1.0
    confidence: float = 0.0
    poc_price: float | None = None
    vwap_price: float | None = None
    value_area_low_price: float | None = None
    value_area_high_price: float | None = None
    features: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        MarketRecord.__post_init__(self)
        _require_positive(self.mid_price, "mid_price")
        if isinstance(self.skew_multiplier, bool) or not isinstance(self.skew_multiplier, (int, float)) or not isfinite(self.skew_multiplier):
            raise ValueError("skew_multiplier must be a finite number")
        _require_positive(self.spread_multiplier, "spread_multiplier")
        _require_positive(self.size_multiplier, "size_multiplier")
        _require_nonnegative(self.confidence, "confidence")
        if self.confidence > 1:
            raise ValueError("confidence cannot exceed one")
        if self.poc_price is not None:
            _require_positive(self.poc_price, "poc_price")
        if self.vwap_price is not None:
            _require_positive(self.vwap_price, "vwap_price")
        if (self.value_area_low_price is None) != (self.value_area_high_price is None):
            raise ValueError("value-area bounds must be supplied together")
        if self.value_area_low_price is not None and self.value_area_high_price is not None:
            _validate_price_range(self.value_area_low_price, self.value_area_high_price, "value_area_")
        if not isinstance(self.features, tuple):
            raise ValueError("features must be an immutable tuple")
        feature_names: set[str] = set()
        for name, value in self.features:
            _require_text(name, "feature name")
            if name in feature_names:
                raise ValueError("feature names must be unique")
            feature_names.add(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError("feature values must be finite numbers")


__all__ = [
    "DepthSample",
    "FootprintBar",
    "FootprintCell",
    "Liquidation",
    "MarketRecord",
    "OpenInterestFunding",
    "PriceVolume",
    "Profile",
    "SignalSnapshot",
    "Trade",
    "UntestedZone",
    "VwapBands",
]
