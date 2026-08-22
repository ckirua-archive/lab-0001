"""Causal prior-session profile mean-reversion candidates.

The candidate deliberately references only a *completed* occurrence of one named
session.  The current bar's close and its own footprint cells condition the
signal; no partial or later current-session profile is built or consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal

from .constants import MarketType
from .models import FootprintBar, FootprintCell, Profile
from .profile import profile
from .sessions import SessionAssignment, SessionId, iter_session_boundaries


Position = Literal[-1, 1]
ReferenceLevel = Literal["VAH", "VAL"]


@dataclass(frozen=True, slots=True)
class ProfileMeanReversionParameters:
    """A fully specified, ex-ante prior-session-profile candidate rule.

    A positive delta at an extension above the prior VAH opens a short; a
    negative delta at an extension below the prior VAL opens a long.  Both
    candidates target the prior POC.  ``minimum_delta_fraction`` is measured as
    ``(buy_base_qty - sell_base_qty) / (buy_base_qty + sell_base_qty)`` from the
    just-closed triggering bar's cells.
    """

    session_id: SessionId | str
    minimum_delta_fraction: float
    minimum_extension_bps: float
    value_area_fraction: float = 0.70

    def __post_init__(self) -> None:
        try:
            session_id = SessionId(self.session_id)
        except (TypeError, ValueError) as error:
            raise ValueError("session_id must be a supported session identifier") from error
        object.__setattr__(self, "session_id", session_id)
        for name in ("minimum_delta_fraction", "minimum_extension_bps", "value_area_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < float(self.minimum_delta_fraction) <= 1.0:
            raise ValueError("minimum_delta_fraction must be in (0, 1]")
        if float(self.minimum_extension_bps) < 0.0:
            raise ValueError("minimum_extension_bps must be non-negative")
        if not 0.0 < float(self.value_area_fraction) <= 1.0:
            raise ValueError("value_area_fraction must be in (0, 1]")


# This finite grid is intentionally declared in source rather than inferred from
# the research sample.  Selection among it belongs to a train-only caller.
PROFILE_MEAN_REVERSION_GRID: tuple[ProfileMeanReversionParameters, ...] = (
    ProfileMeanReversionParameters(SessionId.ASIA, 0.25, 5.0),
    ProfileMeanReversionParameters(SessionId.ASIA, 0.50, 5.0),
    ProfileMeanReversionParameters(SessionId.ASIA, 0.25, 10.0),
    ProfileMeanReversionParameters(SessionId.ASIA, 0.50, 10.0),
    ProfileMeanReversionParameters(SessionId.LONDON, 0.25, 5.0),
    ProfileMeanReversionParameters(SessionId.LONDON, 0.50, 5.0),
    ProfileMeanReversionParameters(SessionId.LONDON, 0.25, 10.0),
    ProfileMeanReversionParameters(SessionId.LONDON, 0.50, 10.0),
    ProfileMeanReversionParameters(SessionId.NEW_YORK, 0.25, 5.0),
    ProfileMeanReversionParameters(SessionId.NEW_YORK, 0.50, 5.0),
    ProfileMeanReversionParameters(SessionId.NEW_YORK, 0.25, 10.0),
    ProfileMeanReversionParameters(SessionId.NEW_YORK, 0.50, 10.0),
)


@dataclass(frozen=True, slots=True)
class PriorSessionProfile:
    """A profile with the exact half-open session occurrence that produced it."""

    assignment: SessionAssignment
    profile: Profile

    def __post_init__(self) -> None:
        if not isinstance(self.assignment, SessionAssignment):
            raise TypeError("assignment must be a SessionAssignment")
        if not isinstance(self.profile, Profile):
            raise TypeError("profile must be a Profile")
        if self.profile.event_time_ms > self.assignment.end_time_ms:
            raise ValueError("profile cannot be known after its completed session")


@dataclass(frozen=True, slots=True)
class ProfileMeanReversionEvent:
    """One causally formed candidate with direct source and profile provenance."""

    event_time_ms: int
    position: Position
    entry_price: float
    target_price: float
    reference_level: ReferenceLevel
    reference_price: float
    delta_base_qty: float
    delta_fraction: float
    triggering_bar: FootprintBar
    prior_session: PriorSessionProfile
    parameters: ProfileMeanReversionParameters

    def __post_init__(self) -> None:
        if isinstance(self.event_time_ms, bool) or not isinstance(self.event_time_ms, int) or self.event_time_ms <= 0:
            raise ValueError("event_time_ms must be a positive UTC epoch-millisecond integer")
        if self.position not in (-1, 1):
            raise ValueError("position must be -1 (short) or 1 (long)")
        if self.reference_level not in ("VAH", "VAL"):
            raise ValueError("reference_level must be VAH or VAL")
        for name in ("entry_price", "target_price", "reference_price", "delta_base_qty", "delta_fraction"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.entry_price <= 0.0 or self.target_price <= 0.0 or self.reference_price <= 0.0:
            raise ValueError("event prices must be positive")
        if not -1.0 <= self.delta_fraction <= 1.0:
            raise ValueError("delta_fraction must be in [-1, 1]")
        if not isinstance(self.triggering_bar, FootprintBar):
            raise TypeError("triggering_bar must be a FootprintBar")
        if not isinstance(self.prior_session, PriorSessionProfile):
            raise TypeError("prior_session must be a PriorSessionProfile")
        if not isinstance(self.parameters, ProfileMeanReversionParameters):
            raise TypeError("parameters must be ProfileMeanReversionParameters")
        if self.event_time_ms != self.triggering_bar.bar_end_time_ms:
            raise ValueError("event_time_ms must equal the closed triggering bar end")
        if self.triggering_bar.bar_start_time_ms < self.prior_session.assignment.end_time_ms:
            raise ValueError("triggering bar must begin after the prior session closes")
        profile = self.prior_session.profile
        bar = self.triggering_bar
        if (profile.venue, profile.market_type, profile.symbol) != (bar.venue, bar.market_type, bar.symbol):
            raise ValueError("triggering bar and prior profile must share venue, market, and symbol")
        if (profile.source_file, profile.source_sha256, profile.ingest_version) != (
            bar.source_file,
            bar.source_sha256,
            bar.ingest_version,
        ):
            raise ValueError("triggering bar and prior profile must share source lineage")

    @property
    def venue(self) -> str:
        """Source venue of the triggering bar (and, by validation, profile)."""
        return self.triggering_bar.venue

    @property
    def market_type(self) -> MarketType:
        return self.triggering_bar.market_type

    @property
    def symbol(self) -> str:
        return self.triggering_bar.symbol

    @property
    def source_file(self) -> str:
        return self.triggering_bar.source_file

    @property
    def source_sha256(self) -> str:
        return self.triggering_bar.source_sha256

    @property
    def ingest_version(self) -> str:
        return self.triggering_bar.ingest_version


def _validated_bars(bars: Iterable[FootprintBar]) -> tuple[FootprintBar, ...]:
    result = tuple(bars)
    if not result:
        raise ValueError("at least one footprint bar is required")
    exemplar = result[0]
    if not isinstance(exemplar, FootprintBar):
        raise TypeError("bars must contain FootprintBar records")
    if exemplar.market_type is not MarketType.UM:
        raise ValueError("profile mean-reversion candidates require USDⓈ-M footprint bars")
    lineage = (
        exemplar.venue,
        exemplar.market_type,
        exemplar.symbol,
        exemplar.source_file,
        exemplar.source_sha256,
        exemplar.ingest_version,
    )
    previous_end: int | None = None
    for bar in result:
        if not isinstance(bar, FootprintBar):
            raise TypeError("bars must contain FootprintBar records")
        if bar.market_type is not MarketType.UM:
            raise ValueError("profile mean-reversion candidates require USDⓈ-M footprint bars")
        if (
            bar.venue,
            bar.market_type,
            bar.symbol,
            bar.source_file,
            bar.source_sha256,
            bar.ingest_version,
        ) != lineage:
            raise ValueError("bars must share venue, market, symbol, and source lineage")
        if previous_end is not None and bar.bar_end_time_ms <= previous_end:
            raise ValueError("bars must be strictly ordered by non-overlapping close time")
        if not bar.cells:
            raise ValueError("each footprint bar requires cells for a delta-conditioned profile candidate")
        previous_end = bar.bar_end_time_ms
    return result


def _cells_in_assignment(bars: tuple[FootprintBar, ...], assignment: SessionAssignment) -> tuple[FootprintCell, ...]:
    """Select cells from bars fully enclosed by one half-open session occurrence."""
    return tuple(
        cell
        for bar in bars
        if assignment.start_time_ms <= bar.bar_start_time_ms and bar.bar_end_time_ms <= assignment.end_time_ms
        for cell in bar.cells
    )


def build_prior_session_profiles(
    bars: Iterable[FootprintBar],
    parameters: ProfileMeanReversionParameters,
) -> tuple[PriorSessionProfile, ...]:
    """Precompute profiles for completed, explicitly bounded session occurrences.

    The returned objects are ordered by session close.  Bars crossing an opening
    or closing boundary are excluded, rather than assigned ambiguously.  A
    profile only exists when its entire source set lies inside that occurrence.
    """
    if not isinstance(parameters, ProfileMeanReversionParameters):
        raise TypeError("parameters must be ProfileMeanReversionParameters")
    ordered = _validated_bars(bars)
    boundaries = tuple(
        iter_session_boundaries(
            parameters.session_id,
            ordered[0].bar_start_time_ms,
            ordered[-1].bar_end_time_ms + 1,
        )
    )
    profiles: list[PriorSessionProfile] = []
    for assignment in boundaries:
        cells = _cells_in_assignment(ordered, assignment)
        if not cells:
            continue
        session_profile = profile(cells, f"{parameters.session_id}:{assignment.start_time_ms}", value_area_fraction=parameters.value_area_fraction)
        profiles.append(PriorSessionProfile(assignment, session_profile))
    return tuple(profiles)


def _bar_delta(bar: FootprintBar) -> tuple[float, float]:
    buy = sum(float(cell.buy_base_qty) for cell in bar.cells if cell.buy_base_qty is not None)
    sell = sum(float(cell.sell_base_qty) for cell in bar.cells if cell.sell_base_qty is not None)
    total = buy + sell
    if total <= 0.0:
        raise ValueError("footprint cells must have positive total base quantity")
    return buy - sell, (buy - sell) / total


def generate_profile_mean_reversion_events(
    bars: Iterable[FootprintBar],
    parameters: ProfileMeanReversionParameters,
) -> tuple[ProfileMeanReversionEvent, ...]:
    """Generate closed-bar events without constructing any current-session profile.

    Boundaries are resolved before event generation.  An event is eligible only
    for a bar fully inside a current occurrence, and it references the preceding
    completed occurrence's profile.  Consequently, an event cannot contain a
    cell from its current session's future (or partial) profile.
    """
    if not isinstance(parameters, ProfileMeanReversionParameters):
        raise TypeError("parameters must be ProfileMeanReversionParameters")
    ordered = _validated_bars(bars)
    profiles = build_prior_session_profiles(ordered, parameters)
    profiles_by_start = {item.assignment.start_time_ms: item for item in profiles}
    boundaries = tuple(
        iter_session_boundaries(
            parameters.session_id,
            ordered[0].bar_start_time_ms,
            ordered[-1].bar_end_time_ms + 1,
        )
    )
    events: list[ProfileMeanReversionEvent] = []
    boundary_index = 0
    for bar in ordered:
        while boundary_index < len(boundaries) and boundaries[boundary_index].end_time_ms <= bar.bar_start_time_ms:
            boundary_index += 1
        if boundary_index >= len(boundaries):
            break
        current = boundaries[boundary_index]
        if not (current.start_time_ms <= bar.bar_start_time_ms and bar.bar_end_time_ms <= current.end_time_ms):
            continue
        if boundary_index == 0:
            continue
        prior = profiles_by_start.get(boundaries[boundary_index - 1].start_time_ms)
        if prior is None:
            continue
        delta_base_qty, delta_fraction = _bar_delta(bar)
        extension = float(parameters.minimum_extension_bps) / 10_000.0
        side: Position | None = None
        reference_level: ReferenceLevel | None = None
        reference_price = 0.0
        if bar.close_price >= prior.profile.value_area_high_price * (1.0 + extension) and delta_fraction >= parameters.minimum_delta_fraction:
            side = -1
            reference_level = "VAH"
            reference_price = prior.profile.value_area_high_price
        elif bar.close_price <= prior.profile.value_area_low_price * (1.0 - extension) and delta_fraction <= -parameters.minimum_delta_fraction:
            side = 1
            reference_level = "VAL"
            reference_price = prior.profile.value_area_low_price
        if side is not None and reference_level is not None:
            events.append(
                ProfileMeanReversionEvent(
                    event_time_ms=bar.bar_end_time_ms,
                    position=side,
                    entry_price=bar.close_price,
                    target_price=prior.profile.poc_price,
                    reference_level=reference_level,
                    reference_price=reference_price,
                    delta_base_qty=delta_base_qty,
                    delta_fraction=delta_fraction,
                    triggering_bar=bar,
                    prior_session=prior,
                    parameters=parameters,
                )
            )
    return tuple(events)


__all__ = [
    "PROFILE_MEAN_REVERSION_GRID",
    "PriorSessionProfile",
    "ProfileMeanReversionEvent",
    "ProfileMeanReversionParameters",
    "ReferenceLevel",
    "build_prior_session_profiles",
    "generate_profile_mean_reversion_events",
]
