"""DST-aware trading session assignment.

Every input timestamp must be ``datetime64[us, UTC]``.  Session intervals are
half-open: a timestamp at ``session_start`` is assigned and one at
``session_end`` is not.  A timestamp can belong to more than one session,
therefore ``assign_sessions`` returns one row for each matching session and
no row for timestamps outside all sessions.  ``session_id`` is stable and is
formatted as ``<name>:<UTC session start in ISO-8601>``.

Local sessions are constructed from the local calendar date and then
converted to UTC.  This makes the London, CME, and NY schedules follow their
respective DST transitions.  Candidate local dates around each timestamp are
examined, so the calculation remains correct for sessions that cross UTC
midnight or whose local endpoints are later changed to span midnight.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import polars as pl

UTC = timezone.utc


@dataclass(frozen=True, slots=True)
class SessionDefinition:
    """A recurring local-time session used by :func:`assign_sessions`."""

    name: str
    timezone_name: str
    start: time
    end: time

    @property
    def timezone(self) -> ZoneInfo:
        """The IANA timezone in which this session's clock times are defined."""
        return ZoneInfo(self.timezone_name)


SESSION_DEFINITIONS: tuple[SessionDefinition, ...] = (
    SessionDefinition("Asia", "UTC", time(0, 0), time(8, 0)),
    SessionDefinition("London", "Europe/London", time(8, 0), time(16, 0)),
    SessionDefinition("CME", "America/Chicago", time(8, 30), time(15, 0)),
    SessionDefinition("NY", "America/New_York", time(9, 30), time(16, 0)),
)

_SESSION_SCHEMA = {
    "session_name": pl.String,
    "session_start": pl.Datetime("us", time_zone="UTC"),
    "session_end": pl.Datetime("us", time_zone="UTC"),
    "session_id": pl.String,
}


def _session_for_local_date(
    definition: SessionDefinition, local_date: date
) -> tuple[datetime, datetime]:
    """Return one definition occurrence as a UTC half-open interval."""
    zone = definition.timezone
    start = datetime.combine(local_date, definition.start, tzinfo=zone)
    end_date = local_date + timedelta(days=definition.end <= definition.start)
    end = datetime.combine(end_date, definition.end, tzinfo=zone)
    return start.astimezone(UTC), end.astimezone(UTC)


def _session_id(name: str, start: datetime) -> str:
    """Format the durable ID using an explicit UTC ISO-8601 offset."""
    return f"{name}:{start.isoformat()}"


def assign_sessions(timestamps: pl.DataFrame) -> pl.DataFrame:
    """Associate UTC timestamp rows with all applicable market sessions.

    Parameters
    ----------
    timestamps:
        A ``polars.DataFrame`` containing a ``ts`` column of dtype
        ``datetime64[us, UTC]``.  All input columns are retained in the
        result.  No timezone conversion or local-time reinterpretation is
        performed on the input.

    Returns
    -------
    polars.DataFrame
        The input columns followed by ``session_name``, ``session_start``,
        ``session_end``, and ``session_id``.  Rows are emitted in input order,
        then ``SESSION_DEFINITIONS`` order for overlapping sessions.  The
        result has zero rows when no timestamp lies in a session.
    """
    if not isinstance(timestamps, pl.DataFrame):
        raise TypeError("timestamps must be a polars.DataFrame")
    if "ts" not in timestamps.columns:
        raise ValueError("timestamps must contain a 'ts' column")

    ts_dtype = timestamps.schema["ts"]
    expected_dtype = pl.Datetime("us", time_zone="UTC")
    if ts_dtype != expected_dtype:
        raise ValueError(
            "timestamps['ts'] must have dtype datetime64[us, UTC]; "
            f"received {ts_dtype}"
        )
    if timestamps["ts"].null_count():
        raise ValueError("timestamps['ts'] must not contain null values")

    indexed = timestamps.with_row_index("__session_row")
    assignments: list[dict[str, object]] = []

    for row_number, ts in indexed.select("__session_row", "ts").iter_rows():
        # Polars UTC Datetime values materialize as aware Python datetimes.
        assert isinstance(ts, datetime)
        local_dates = {
            (ts.astimezone(definition.timezone).date() + timedelta(days=offset))
            for definition in SESSION_DEFINITIONS
            for offset in (-1, 0, 1)
        }
        for definition in SESSION_DEFINITIONS:
            for local_date in sorted(local_dates):
                start, end = _session_for_local_date(definition, local_date)
                if start <= ts < end:
                    assignments.append(
                        {
                            "__session_row": row_number,
                            "session_name": definition.name,
                            "session_start": start,
                            "session_end": end,
                            "session_id": _session_id(definition.name, start),
                        }
                    )
                    break

    if not assignments:
        return indexed.head(0).drop("__session_row").with_columns(
            **{
                name: pl.Series(name, [], dtype=dtype)
                for name, dtype in _SESSION_SCHEMA.items()
            }
        )

    assignment_frame = pl.DataFrame(
        assignments,
        schema={"__session_row": pl.UInt32, **_SESSION_SCHEMA},
        strict=True,
    )
    return (
        indexed.join(assignment_frame, on="__session_row", how="inner")
        .sort("__session_row", maintain_order=True)
        .drop("__session_row")
    )
