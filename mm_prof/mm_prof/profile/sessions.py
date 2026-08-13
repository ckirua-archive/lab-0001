"""DST-aware session calendar; Numba matching on precomputed UTC intervals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from mm_prof.core.arrays import as_utc_us, us_to_datetime
from mm_prof.core.kernels import assign_sessions_numba

UTC = timezone.utc


@dataclass(frozen=True, slots=True)
class SessionDefinition:
    name: str
    timezone_name: str
    start: time
    end: time

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)


SESSION_DEFINITIONS: tuple[SessionDefinition, ...] = (
    SessionDefinition("Asia", "UTC", time(0, 0), time(8, 0)),
    SessionDefinition("London", "Europe/London", time(8, 0), time(16, 0)),
    SessionDefinition("CME", "America/Chicago", time(8, 30), time(15, 0)),
    SessionDefinition("NY", "America/New_York", time(9, 30), time(16, 0)),
)

SESSION_NAME_TO_CODE = {d.name: i for i, d in enumerate(SESSION_DEFINITIONS)}
SESSION_CODE_TO_NAME = {i: d.name for i, d in enumerate(SESSION_DEFINITIONS)}


def _session_for_local_date(
    definition: SessionDefinition, local_date: date
) -> tuple[datetime, datetime]:
    zone = definition.timezone
    start = datetime.combine(local_date, definition.start, tzinfo=zone)
    end_date = local_date + timedelta(days=definition.end <= definition.start)
    end = datetime.combine(end_date, definition.end, tzinfo=zone)
    return start.astimezone(UTC), end.astimezone(UTC)


def build_session_intervals(
    start_day: date,
    end_day: date,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Precompute half-open UTC session intervals covering ``[start_day, end_day]``.

    Pads ±1 local day for DST / midnight-crossing safety.
    Returns starts_us, ends_us, session_codes, session_ids (aligned).
    """
    if end_day < start_day:
        raise ValueError("end_day must be on or after start_day")

    starts: list[int] = []
    ends: list[int] = []
    codes: list[int] = []
    ids: list[str] = []

    day = start_day - timedelta(days=1)
    last = end_day + timedelta(days=1)
    while day <= last:
        for code, definition in enumerate(SESSION_DEFINITIONS):
            s, e = _session_for_local_date(definition, day)
            starts.append(int(s.timestamp() * 1_000_000))
            ends.append(int(e.timestamp() * 1_000_000))
            codes.append(code)
            ids.append(f"{definition.name}:{s.isoformat()}")
        day += timedelta(days=1)

    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(codes, dtype=np.int64),
        ids,
    )


def assign_sessions(
    ts_us: np.ndarray | list,
    *,
    start_day: date | None = None,
    end_day: date | None = None,
) -> dict[str, np.ndarray]:
    """Assign timestamps (UTC µs) to all matching sessions.

    Returns column-dict with one row per (timestamp, session) match:
    ``ts``, ``session_name``, ``session_start``, ``session_end``, ``session_id``,
    ``row_index``.
    """
    ts = as_utc_us(ts_us)
    if ts.shape[0] == 0:
        return {
            "row_index": np.empty(0, dtype=np.int64),
            "ts": np.empty(0, dtype=np.int64),
            "session_name": np.empty(0, dtype=object),
            "session_start": np.empty(0, dtype=np.int64),
            "session_end": np.empty(0, dtype=np.int64),
            "session_id": np.empty(0, dtype=object),
        }

    if start_day is None:
        start_day = us_to_datetime(int(ts.min())).date()
    if end_day is None:
        end_day = us_to_datetime(int(ts.max())).date()

    starts, ends, codes, ids = build_session_intervals(start_day, end_day)
    rows, matched_codes = assign_sessions_numba(ts, starts, ends, codes)

    # Map matched interval index: assign_sessions_numba returns session_codes values,
    # but we need the specific interval (session_id). Re-match to recover id/bounds.
    # Efficient approach: for each match row, find the interval j with matching code
    # that contains ts — same as kernel. Rebuild from kernel outputs by re-scanning
    # only matched rows (small).
    m = rows.shape[0]
    out_ts = np.empty(m, dtype=np.int64)
    out_start = np.empty(m, dtype=np.int64)
    out_end = np.empty(m, dtype=np.int64)
    out_name = np.empty(m, dtype=object)
    out_id = np.empty(m, dtype=object)

    # Build list of intervals per code for quick scan
    for k in range(m):
        i = int(rows[k])
        t = ts[i]
        code = int(matched_codes[k])
        # find first matching interval with this code containing t
        found = False
        for j in range(starts.shape[0]):
            if int(codes[j]) != code:
                continue
            if starts[j] <= t < ends[j]:
                out_ts[k] = t
                out_start[k] = starts[j]
                out_end[k] = ends[j]
                out_name[k] = SESSION_CODE_TO_NAME[code]
                out_id[k] = ids[j]
                found = True
                break
        if not found:
            # Should not happen; leave placeholders
            out_ts[k] = t
            out_start[k] = 0
            out_end[k] = 0
            out_name[k] = SESSION_CODE_TO_NAME.get(code, "?")
            out_id[k] = f"{out_name[k]}:?"

    return {
        "row_index": rows,
        "ts": out_ts,
        "session_name": out_name,
        "session_start": out_start,
        "session_end": out_end,
        "session_id": out_id,
    }


def unique_sessions(assigned: dict[str, np.ndarray]) -> list[dict[str, object]]:
    """Deduplicate session metadata rows from ``assign_sessions`` output."""
    if assigned["session_id"].shape[0] == 0:
        return []
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for i in range(assigned["session_id"].shape[0]):
        sid = str(assigned["session_id"][i])
        if sid in seen:
            continue
        seen.add(sid)
        out.append(
            {
                "session_id": sid,
                "session_name": str(assigned["session_name"][i]),
                "session_start": int(assigned["session_start"][i]),
                "session_end": int(assigned["session_end"][i]),
            }
        )
    out.sort(key=lambda r: (r["session_start"], r["session_name"]))
    return out


def list_calendar_sessions(
    ts_us: np.ndarray | list,
    *,
    start_day: date | None = None,
    end_day: date | None = None,
) -> list[dict[str, object]]:
    """Session metadata covering ``ts`` without expanding per-trade matches.

    Prefer this over ``unique_sessions(assign_sessions(ts))`` on multi-week
    trade arrays — assign_sessions materializes one row per (trade, session)
    overlap and OOMs on ~1e8+ ticks.
    """
    ts = as_utc_us(ts_us)
    if ts.shape[0] == 0:
        return []
    t_min = int(ts.min())
    t_max = int(ts.max())
    if start_day is None:
        start_day = us_to_datetime(t_min).date()
    if end_day is None:
        end_day = us_to_datetime(t_max).date()
    starts, ends, codes, ids = build_session_intervals(start_day, end_day)
    out: list[dict[str, object]] = []
    for j in range(starts.shape[0]):
        s = int(starts[j])
        e = int(ends[j])
        # Keep intervals that overlap the trade span.
        if e <= t_min or s >= t_max:
            continue
        code = int(codes[j])
        out.append(
            {
                "session_id": str(ids[j]),
                "session_name": SESSION_CODE_TO_NAME[code],
                "session_start": s,
                "session_end": e,
            }
        )
    out.sort(key=lambda r: (r["session_start"], r["session_name"]))
    return out


__all__ = [
    "SESSION_DEFINITIONS",
    "SessionDefinition",
    "assign_sessions",
    "build_session_intervals",
    "list_calendar_sessions",
    "unique_sessions",
]
