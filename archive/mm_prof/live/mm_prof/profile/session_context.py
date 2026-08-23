"""Causal, overlap-preserving session calendar context."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone

import numpy as np

from mm_prof.core.arrays import as_utc_us
from mm_prof.profile.sessions import (
    SESSION_CODE_TO_NAME,
    build_session_intervals,
)

UTC = timezone.utc


@dataclass(frozen=True, slots=True)
class SessionContext:
    """One scheduled half-open session interval in UTC."""

    session_family: str
    session_id: str
    session_start: int
    scheduled_session_end: int

    def contains(self, ts_us: int) -> bool:
        return self.session_start <= ts_us < self.scheduled_session_end


def calendar_session_contexts(start_day: date, end_day: date) -> list[SessionContext]:
    """Return all calendar families intersecting the inclusive UTC date span."""

    starts, ends, codes, ids = build_session_intervals(start_day, end_day)
    range_start = int(datetime.combine(start_day, datetime.min.time(), tzinfo=UTC).timestamp() * 1e6)
    range_end = int(
        datetime.combine(end_day, datetime.min.time(), tzinfo=UTC).timestamp() * 1e6
    ) + 86_400_000_000
    contexts = [
        SessionContext(
            session_family=SESSION_CODE_TO_NAME[int(code)],
            session_id=str(session_id),
            session_start=int(start),
            scheduled_session_end=int(end),
        )
        for start, end, code, session_id in zip(starts, ends, codes, ids)
        if int(end) > range_start and int(start) < range_end
    ]
    contexts.sort(key=lambda item: (item.session_start, item.session_family))
    return contexts


def sessions_at(
    ts: datetime | int,
    contexts: list[SessionContext] | tuple[SessionContext, ...] | None = None,
) -> list[SessionContext]:
    """Return every active session; overlaps are never collapsed."""

    ts_us = int(ts) if isinstance(ts, (int, np.integer)) else int(as_utc_us([ts])[0])
    if contexts is None:
        day = datetime.fromtimestamp(ts_us / 1e6, tz=UTC).date()
        contexts = calendar_session_contexts(day, day)
    return [context for context in contexts if context.contains(ts_us)]


__all__ = ["SessionContext", "calendar_session_contexts", "sessions_at"]
