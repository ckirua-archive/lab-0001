"""UTC session assignment from named local trading windows.

Each session occurrence is a half-open interval ``[start_time_ms, end_time_ms)``:
the opening millisecond belongs to the session and the closing millisecond does
not.  Windows are defined in their named IANA time zones, then converted to UTC
for every local calendar day.  This deliberately lets London, CME, and New York
move at their respective daylight-saving transitions rather than applying a
fixed UTC offset.  More than one named session may contain a timestamp; callers
select a session explicitly when a single grouping key is required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from operator import index
from types import MappingProxyType
from typing import Iterator, Mapping
from zoneinfo import ZoneInfo


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECONDS_PER_DAY = 86_400_000
_MILLISECONDS_PER_SECOND = 1_000


class SessionId(StrEnum):
    """Identifiers for the standard named local trading windows."""

    ASIA = "asia"
    LONDON = "london"
    CME = "cme"
    NEW_YORK = "new_york"


@dataclass(frozen=True, slots=True)
class SessionWindow:
    """A named daily local-time window.

    ``end_local`` at or before ``start_local`` denotes an overnight window.
    Standard windows intentionally apply every local calendar day because the
    Binance USDⓈ-M market trades continuously.
    """

    session_id: SessionId
    zone_name: str
    start_local: time
    end_local: time
    _zone: ZoneInfo = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, SessionId):
            try:
                session_id = SessionId(self.session_id)
            except (TypeError, ValueError) as error:
                raise ValueError("session_id must be a supported session identifier") from error
            object.__setattr__(self, "session_id", session_id)
        if not isinstance(self.zone_name, str) or not self.zone_name:
            raise ValueError("zone_name must be a non-empty IANA time-zone name")
        if not isinstance(self.start_local, time) or not isinstance(self.end_local, time):
            raise ValueError("session window endpoints must be datetime.time values")
        if self.start_local.tzinfo is not None or self.end_local.tzinfo is not None:
            raise ValueError("session window endpoints must be local naive times")
        if self.start_local.microsecond or self.end_local.microsecond:
            raise ValueError("session window endpoints must resolve to whole milliseconds")
        if self.start_local == self.end_local:
            raise ValueError("session window cannot have identical start and end times")
        try:
            zone = ZoneInfo(self.zone_name)
        except Exception as error:
            raise ValueError(f"unknown IANA time zone: {self.zone_name}") from error
        object.__setattr__(self, "_zone", zone)

    @property
    def zone(self) -> ZoneInfo:
        """The IANA zone used to resolve this local window."""
        return self._zone


@dataclass(frozen=True, slots=True)
class SessionAssignment:
    """One resolved session occurrence in UTC epoch milliseconds."""

    session_id: SessionId
    start_time_ms: int
    end_time_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, SessionId):
            try:
                session_id = SessionId(self.session_id)
            except (TypeError, ValueError) as error:
                raise ValueError("session_id must be a supported session identifier") from error
            object.__setattr__(self, "session_id", session_id)
        start_time_ms = _coerce_epoch_ms(self.start_time_ms, "start_time_ms")
        end_time_ms = _coerce_epoch_ms(self.end_time_ms, "end_time_ms")
        if start_time_ms >= end_time_ms:
            raise ValueError("session start_time_ms must precede end_time_ms")
        object.__setattr__(self, "start_time_ms", start_time_ms)
        object.__setattr__(self, "end_time_ms", end_time_ms)

    def contains(self, event_time_ms: int) -> bool:
        """Return whether ``event_time_ms`` is in ``[start_time_ms, end_time_ms)``."""
        timestamp = _coerce_epoch_ms(event_time_ms, "event_time_ms")
        return self.start_time_ms <= timestamp < self.end_time_ms


SESSION_WINDOWS: Mapping[SessionId, SessionWindow] = MappingProxyType(
    {
        # Tokyo business hours: 00:00--09:00 UTC throughout the year.
        SessionId.ASIA: SessionWindow(SessionId.ASIA, "Asia/Tokyo", time(9), time(18)),
        # UK cash hours, resolved independently through British Summer Time.
        SessionId.LONDON: SessionWindow(SessionId.LONDON, "Europe/London", time(8), time(17)),
        # CME regular trading hours in Chicago local time.
        SessionId.CME: SessionWindow(SessionId.CME, "America/Chicago", time(8, 30), time(15)),
        # New York cash hours, resolved independently through US daylight saving.
        SessionId.NEW_YORK: SessionWindow(SessionId.NEW_YORK, "America/New_York", time(9, 30), time(16)),
    }
)


def _coerce_epoch_ms(value: int, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer UTC epoch-millisecond timestamp")
    try:
        timestamp = index(value)
    except TypeError as error:
        raise ValueError(f"{field_name} must be an integer UTC epoch-millisecond timestamp") from error
    return timestamp


def _coerce_session_id(session_id: SessionId | str) -> SessionId:
    if isinstance(session_id, SessionId):
        return session_id
    try:
        return SessionId(session_id)
    except (TypeError, ValueError) as error:
        choices = ", ".join(item.value for item in SessionId)
        raise ValueError(f"session_id must be one of: {choices}") from error


def _utc_datetime(event_time_ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=event_time_ms)


def _utc_milliseconds(moment: datetime) -> int:
    delta = moment.astimezone(UTC) - _EPOCH
    return (
        delta.days * _MILLISECONDS_PER_DAY
        + delta.seconds * _MILLISECONDS_PER_SECOND
        + delta.microseconds // _MILLISECONDS_PER_SECOND
    )


def _assignment_for_local_date(window: SessionWindow, local_date: date) -> SessionAssignment:
    start = datetime.combine(local_date, window.start_local, tzinfo=window.zone)
    end_date = local_date + timedelta(days=1) if window.end_local <= window.start_local else local_date
    end = datetime.combine(end_date, window.end_local, tzinfo=window.zone)
    return SessionAssignment(window.session_id, _utc_milliseconds(start), _utc_milliseconds(end))


def assign_session(event_time_ms: int, session_id: SessionId | str) -> SessionAssignment | None:
    """Resolve the requested session containing an event, or return ``None``.

    Membership is exactly ``start_time_ms <= event_time_ms < end_time_ms``.
    ``None`` is therefore the unambiguous result for an event outside that
    named session, including its closing millisecond.
    """
    timestamp = _coerce_epoch_ms(event_time_ms, "event_time_ms")
    window = SESSION_WINDOWS[_coerce_session_id(session_id)]
    local_date = _utc_datetime(timestamp).astimezone(window.zone).date()

    # The previous local date is necessary for any supported/custom overnight
    # window; examining both dates also keeps the membership rule explicit.
    for candidate_date in (local_date, local_date - timedelta(days=1)):
        assignment = _assignment_for_local_date(window, candidate_date)
        if assignment.contains(timestamp):
            return assignment
    return None


def assignments_at(event_time_ms: int) -> tuple[SessionAssignment, ...]:
    """Return every named session that contains an event in stable ID order.

    Named windows can overlap (for example, CME and New York).  Returning all
    matches preserves that fact rather than choosing an arbitrary global label.
    """
    timestamp = _coerce_epoch_ms(event_time_ms, "event_time_ms")
    return tuple(
        assignment
        for session_id in SessionId
        if (assignment := assign_session(timestamp, session_id)) is not None
    )


def iter_session_boundaries(
    session_id: SessionId | str, start_time_ms: int, end_time_ms: int
) -> Iterator[SessionAssignment]:
    """Iterate occurrences overlapping ``[start_time_ms, end_time_ms)``.

    The query is itself half-open.  An occurrence is yielded precisely when its
    interval overlaps the query: ``occurrence.end_time_ms > start_time_ms`` and
    ``occurrence.start_time_ms < end_time_ms``.  Thus adjacent queries neither
    omit nor duplicate a boundary occurrence.
    """
    resolved_id = _coerce_session_id(session_id)
    start = _coerce_epoch_ms(start_time_ms, "start_time_ms")
    end = _coerce_epoch_ms(end_time_ms, "end_time_ms")
    if end < start:
        raise ValueError("end_time_ms cannot precede start_time_ms")
    if end == start:
        return iter(())

    window = SESSION_WINDOWS[resolved_id]
    first_date = _utc_datetime(start).astimezone(window.zone).date() - timedelta(days=1)
    last_date = _utc_datetime(end).astimezone(window.zone).date()
    day_count = (last_date - first_date).days + 1

    return (
        assignment
        for offset in range(day_count)
        if (assignment := _assignment_for_local_date(window, first_date + timedelta(days=offset))).end_time_ms > start
        and assignment.start_time_ms < end
    )


__all__ = [
    "SESSION_WINDOWS",
    "SessionAssignment",
    "SessionId",
    "SessionWindow",
    "assign_session",
    "assignments_at",
    "iter_session_boundaries",
]
