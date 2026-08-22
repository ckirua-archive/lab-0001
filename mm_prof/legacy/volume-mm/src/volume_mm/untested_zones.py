"""Incremental tracking for session profile zones that have not yet been revisited.

A tracker only learns a session's range when :meth:`process_session` is called (or
when callers explicitly submit an observed range).  It creates that session's
zones afterwards, so no zone can be filled by the session that created it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from sys import float_info

from typing import Iterable

from .constants import ZoneType
from .models import Profile, UntestedZone


@dataclass(slots=True)
class _LiveZone:
    """Mutable bookkeeping behind an immutable ``UntestedZone`` snapshot."""

    zone: UntestedZone
    # Sorted, disjoint ranges that have revisited this zone.  Keeping these avoids
    # overstating a fill fraction when separate partial revisits have a hole.
    covered: list[tuple[float, float]]


class UntestedZoneTracker:
    """Track nPOCs, inter-session gaps, and profile-edge tails incrementally.

    ``tail_thickness`` is a count of adjacent profile price levels retained from
    each edge.  A tail is emitted only when all of its levels lie strictly beyond
    the POC; this prevents a POC from being represented twice as a tail.  A gap
    is emitted when the distance between two consecutive session ranges is at
    least ``minimum_gap``.

    The tracker is deliberately stateful.  Its public snapshots are always the
    frozen :class:`~volume_mm.models.UntestedZone` model; ``live_zones`` retains
    partially filled zones while ``zones`` retains their full outcome history.
    """

    def __init__(self, *, tail_thickness: int = 1, minimum_gap: float = 0.0) -> None:
        if isinstance(tail_thickness, bool) or not isinstance(tail_thickness, int) or tail_thickness < 1:
            raise ValueError("tail_thickness must be a positive integer number of price levels")
        if (
            isinstance(minimum_gap, bool)
            or not isinstance(minimum_gap, (int, float))
            or not isfinite(minimum_gap)
            or minimum_gap < 0
        ):
            raise ValueError("minimum_gap must be a finite, non-negative price distance")
        self._tail_thickness = tail_thickness
        self._minimum_gap = float(minimum_gap)
        self._live: dict[str, _LiveZone] = {}
        self._zones: dict[str, UntestedZone] = {}
        self._previous_profile: Profile | None = None
        self._last_observation_time_ms: int | None = None
        self._identity: tuple[str, object, str] | None = None

    @property
    def tail_thickness(self) -> int:
        """Number of edge price levels contained in each tail zone."""
        return self._tail_thickness

    @property
    def minimum_gap(self) -> float:
        """Minimum price distance required for an inter-session gap."""
        return self._minimum_gap

    @property
    def live_zones(self) -> tuple[UntestedZone, ...]:
        """Current unfilled and partially filled zones in creation order."""
        return tuple(self._live[zone_id].zone for zone_id in self._live)

    @property
    def zones(self) -> tuple[UntestedZone, ...]:
        """All zones, including fully filled historical outcomes, in creation order."""
        return tuple(self._zones.values())

    @property
    def completed_zones(self) -> tuple[UntestedZone, ...]:
        """Zones whose entire price interval has subsequently been traded."""
        return tuple(zone for zone in self._zones.values() if zone.fill_fraction == 1.0)

    def observe_price_range(
        self,
        event_time_ms: int,
        low_price: float,
        high_price: float,
        *,
        session_id: str | None = None,
    ) -> tuple[UntestedZone, ...]:
        """Apply one already-observed traded range and return changed zone snapshots.

        ``session_id`` is optional for intraday sources.  Supplying it makes the
        origin-session guard explicit: a zone is never revisited by a range from
        the session that created it.  Observations must be chronological, which
        prevents a future range from leaking into an earlier state snapshot.
        """
        self._validate_observation(event_time_ms, low_price, high_price)
        if self._last_observation_time_ms is not None and event_time_ms < self._last_observation_time_ms:
            raise ValueError("observed price ranges must be chronological")
        self._last_observation_time_ms = event_time_ms

        changed: list[UntestedZone] = []
        for zone_id, live in tuple(self._live.items()):
            zone = live.zone
            if session_id == zone.origin_session_id or event_time_ms <= zone.created_time_ms:
                continue
            intersection_low = max(low_price, zone.low_price)
            intersection_high = min(high_price, zone.high_price)
            if intersection_low > intersection_high:
                continue
            self._merge_covered(live.covered, intersection_low, intersection_high)
            filled_low = live.covered[0][0]
            filled_high = live.covered[-1][1]
            fraction = self._coverage_fraction(zone.low_price, zone.high_price, live.covered)
            # A single traded price inside a continuous interval is a measurable
            # revisit, but it has zero geometric width.  Keep it as the smallest
            # representable partial outcome instead of producing an invalid
            # UntestedZone (which correctly rejects a zero fill with a fill time).
            if zone.low_price == zone.high_price:
                fraction = 1.0
            elif fraction == 0.0:
                fraction = float_info.epsilon
            updated = replace(
                zone,
                event_time_ms=event_time_ms,
                fill_fraction=fraction,
                filled_time_ms=event_time_ms,
                time_to_fill_ms=event_time_ms - zone.created_time_ms,
                filled_low_price=filled_low,
                filled_high_price=filled_high,
            )
            live.zone = updated
            self._zones[zone_id] = updated
            changed.append(updated)
            if fraction == 1.0:
                del self._live[zone_id]
        return tuple(changed)

    def close_session(self, profile: Profile) -> tuple[UntestedZone, ...]:
        """Persist zones left by a closed session without observing a fill.

        The profile's ascending native-volume histogram supplies its traded range.
        This method never applies that range to live state, so calling it cannot
        fill a zone created from ``profile``.
        """
        self._validate_profile(profile)
        previous = self._previous_profile
        if previous is not None and profile.window_end_time_ms < previous.window_end_time_ms:
            raise ValueError("sessions must close in chronological order")

        created: list[UntestedZone] = []
        if previous is not None:
            previous_low, previous_high = self._profile_range(previous)
            current_low, current_high = self._profile_range(profile)
            if current_low > previous_high and current_low - previous_high >= self._minimum_gap:
                created.append(self._new_zone(profile, ZoneType.GAP, previous_high, current_low, "gap-up"))
            elif previous_low > current_high and previous_low - current_high >= self._minimum_gap:
                created.append(self._new_zone(profile, ZoneType.GAP, current_high, previous_low, "gap-down"))

        created.append(self._new_zone(profile, ZoneType.NAKED_POC, profile.poc_price, profile.poc_price, "npoc"))
        created.extend(self._tail_zones(profile))
        for zone in created:
            # Session/profile IDs form part of IDs, so duplicate closes are an error
            # rather than silently replacing historical lineage.
            if zone.zone_id in self._zones:
                raise ValueError(f"session {profile.profile_id!r} has already been closed")
            self._zones[zone.zone_id] = zone
            self._live[zone.zone_id] = _LiveZone(zone, [])
        self._previous_profile = profile
        return tuple(created)

    def process_session(self, profile: Profile) -> tuple[UntestedZone, ...]:
        """Process one completed profile incrementally and return all state changes.

        Existing zones see this session's traded range first; the new session's
        zones are only persisted afterwards.  This ordering is the no-lookahead
        guarantee for batch processing as well as live feeds.
        """
        self._validate_profile(profile)
        low_price, high_price = self._profile_range(profile)
        changes = self.observe_price_range(
            profile.window_end_time_ms, low_price, high_price, session_id=profile.profile_id
        )
        return changes + self.close_session(profile)

    def _new_zone(
        self, profile: Profile, zone_type: ZoneType, low_price: float, high_price: float, suffix: str
    ) -> UntestedZone:
        return UntestedZone(
            venue=profile.venue,
            market_type=profile.market_type,
            symbol=profile.symbol,
            event_time_ms=profile.window_end_time_ms,
            source_file=profile.source_file,
            source_sha256=profile.source_sha256,
            ingest_version=profile.ingest_version,
            zone_id=f"{profile.profile_id}:{suffix}",
            zone_type=zone_type,
            created_time_ms=profile.window_end_time_ms,
            origin_session_id=profile.profile_id,
            low_price=low_price,
            high_price=high_price,
        )

    def _tail_zones(self, profile: Profile) -> tuple[UntestedZone, ...]:
        prices = tuple(price for price, _ in self._native_histogram(profile))
        poc_index = prices.index(profile.poc_price)
        tails: list[UntestedZone] = []
        if poc_index >= self._tail_thickness:
            tails.append(
                self._new_zone(profile, ZoneType.TAIL, prices[0], prices[self._tail_thickness - 1], "tail-low")
            )
        if len(prices) - poc_index - 1 >= self._tail_thickness:
            tails.append(
                self._new_zone(profile, ZoneType.TAIL, prices[-self._tail_thickness], prices[-1], "tail-high")
            )
        return tuple(tails)

    def _validate_profile(self, profile: Profile) -> None:
        if not isinstance(profile, Profile):
            raise TypeError("profile must be a Profile")
        identity = (profile.venue, profile.market_type, profile.symbol)
        if self._identity is None:
            self._identity = identity
        elif identity != self._identity:
            raise ValueError("one tracker can only track one venue, market type, and symbol")
        if not self._native_histogram(profile):
            raise ValueError("untested-zone tracking requires a non-empty native price-volume histogram")

    @staticmethod
    def _native_histogram(profile: Profile) -> tuple[tuple[float, float], ...]:
        return profile.price_base_qty if profile.market_type.value == "um" else profile.price_contracts_qty

    @staticmethod
    def _profile_range(profile: Profile) -> tuple[float, float]:
        histogram = UntestedZoneTracker._native_histogram(profile)
        return histogram[0][0], histogram[-1][0]

    @staticmethod
    def _validate_observation(event_time_ms: int, low_price: float, high_price: float) -> None:
        if isinstance(event_time_ms, bool) or not isinstance(event_time_ms, int) or event_time_ms <= 0:
            raise ValueError("event_time_ms must be a positive UTC epoch-millisecond integer")
        for value, name in ((low_price, "low_price"), (high_price, "high_price")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite, positive price")
        if low_price > high_price:
            raise ValueError("low_price cannot exceed high_price")

    @staticmethod
    def _merge_covered(covered: list[tuple[float, float]], low: float, high: float) -> None:
        merged: list[tuple[float, float]] = []
        inserted = False
        for existing_low, existing_high in covered:
            if existing_high < low:
                merged.append((existing_low, existing_high))
            elif high < existing_low:
                if not inserted:
                    merged.append((low, high))
                    inserted = True
                merged.append((existing_low, existing_high))
            else:
                low = min(low, existing_low)
                high = max(high, existing_high)
        if not inserted:
            merged.append((low, high))
        covered[:] = merged

    @staticmethod
    def _coverage_fraction(low: float, high: float, covered: list[tuple[float, float]]) -> float:
        width = high - low
        if width == 0:
            return 1.0 if covered else 0.0
        covered_width = sum(end - start for start, end in covered)
        # Clamp floating point round-off at the boundary of a fully covered zone.
        return min(1.0, max(0.0, covered_width / width))


def track_untested_zones(
    profiles: Iterable[Profile], *, tail_thickness: int = 1, minimum_gap: float = 0.0
) -> tuple[UntestedZone, ...]:
    """Return zone history after incrementally processing completed profiles."""
    tracker = UntestedZoneTracker(tail_thickness=tail_thickness, minimum_gap=minimum_gap)
    for profile in profiles:
        tracker.process_session(profile)
    return tracker.zones


ZoneTracker = UntestedZoneTracker

__all__ = ["UntestedZoneTracker", "ZoneTracker", "track_untested_zones"]
