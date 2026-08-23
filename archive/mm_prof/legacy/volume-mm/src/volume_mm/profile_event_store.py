"""Persist causal profile mean-reversion markouts for the footprint tournament.

This module deliberately receives already-formed profile events and their later
markouts.  The signal fields are never reconstructed from the markout, so a
future price cannot affect either the decision time or the entry price.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable

import duckdb

from .profile_strategy import ProfileMeanReversionEvent


_EVENTS_TABLE = "footprint_candidate_events"
_PROFILE_CANDIDATE_PREFIX = "profile-mean-reversion:"
_REQUIRED_EVENT_COLUMNS = frozenset((
    "source_run_id",
    "candidate_id",
    "decision_time_ms",
    "entry_time_ms",
    "markout_time_ms",
    "side",
    "entry_price",
    "markout_price",
))



@dataclass(frozen=True, slots=True)
class ProfileMeanReversionMarkout:
    """A later price paired with one already-formed profile candidate."""

    event: ProfileMeanReversionEvent
    markout_time_ms: int
    markout_price: float

    def __post_init__(self) -> None:
        if not isinstance(self.event, ProfileMeanReversionEvent):
            raise TypeError("event must be a ProfileMeanReversionEvent")
        if isinstance(self.markout_time_ms, bool) or not isinstance(self.markout_time_ms, int):
            raise ValueError("markout_time_ms must be a positive UTC epoch-millisecond integer")
        if self.markout_time_ms <= self.event.event_time_ms:
            raise ValueError("markout_time_ms must be strictly after event.event_time_ms")
        if isinstance(self.markout_price, bool) or not isinstance(self.markout_price, (int, float)) or not isfinite(float(self.markout_price)):
            raise ValueError("markout_price must be finite")
        if self.markout_price <= 0.0:
            raise ValueError("markout_price must be positive")
        object.__setattr__(self, "markout_price", float(self.markout_price))


def profile_candidate_id(event: ProfileMeanReversionEvent) -> str:
    """Return the stable ID of the event's fully predeclared parameter choice."""

    if not isinstance(event, ProfileMeanReversionEvent):
        raise TypeError("event must be a ProfileMeanReversionEvent")
    parameters = event.parameters
    return (
        f"{_PROFILE_CANDIDATE_PREFIX}session={parameters.session_id.value}"
        f":delta={parameters.minimum_delta_fraction:g}"
        f":extension-bps={parameters.minimum_extension_bps:g}"
        f":value-area={parameters.value_area_fraction:g}"
    )


def _source_run_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source_run_id must be a non-empty string")
    return value.strip()


def _markouts(values: Iterable[ProfileMeanReversionMarkout]) -> tuple[ProfileMeanReversionMarkout, ...]:
    try:
        markouts = tuple(values)
    except TypeError as error:
        raise TypeError("markouts must be an iterable of ProfileMeanReversionMarkout") from error
    if any(not isinstance(markout, ProfileMeanReversionMarkout) for markout in markouts):
        raise TypeError("markouts must contain only ProfileMeanReversionMarkout values")
    identities = [
        (profile_candidate_id(markout.event), markout.event.event_time_ms, markout.markout_time_ms)
        for markout in markouts
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("markouts must not contain duplicate candidate events")
    return markouts


def _create_events_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        f"""CREATE TABLE IF NOT EXISTS {_EVENTS_TABLE} (
            source_run_id VARCHAR NOT NULL,
            candidate_id VARCHAR NOT NULL,
            decision_time_ms BIGINT NOT NULL,
            entry_time_ms BIGINT NOT NULL,
            markout_time_ms BIGINT NOT NULL,
            side DOUBLE NOT NULL,
            entry_price DOUBLE NOT NULL,
            markout_price DOUBLE NOT NULL
        )"""
    )
    columns = {
        str(row[1])
        for row in connection.execute(f"PRAGMA table_info('{_EVENTS_TABLE}')").fetchall()
    }
    missing = sorted(_REQUIRED_EVENT_COLUMNS - columns)
    if missing:
        raise ValueError(f"candidate-event table lacks required columns: {', '.join(missing)}")


def materialize_profile_candidate_events(
    database_path: str | Path,
    source_run_id: str,
    markouts: Iterable[ProfileMeanReversionMarkout],
) -> int:
    """Replace one run's profile rows while preserving other strategy rows.

    Both the decision and entry occur at the closed triggering bar's end.  A
    supplied markout must be strictly later, matching the tournament's event
    schema and preventing contemporaneous or forward-looking entries.
    """

    source_run_id = _source_run_id(source_run_id)
    candidate_markouts = _markouts(markouts)
    database = Path(database_path)
    connection = duckdb.connect(str(database))
    try:
        _create_events_table(connection)
        rows = [
            (
                source_run_id,
                profile_candidate_id(markout.event),
                markout.event.event_time_ms,
                markout.event.event_time_ms,
                markout.markout_time_ms,
                float(markout.event.position),
                float(markout.event.entry_price),
                markout.markout_price,
            )
            for markout in candidate_markouts
        ]
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(
                f"DELETE FROM {_EVENTS_TABLE} WHERE source_run_id = ? AND candidate_id LIKE ?",
                [source_run_id, f"{_PROFILE_CANDIDATE_PREFIX}%"],
            )
            if rows:
                connection.executemany(
                    f"""INSERT INTO {_EVENTS_TABLE} (
                        source_run_id, candidate_id, decision_time_ms, entry_time_ms,
                        markout_time_ms, side, entry_price, markout_price
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    rows,
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    except duckdb.Error as error:
        raise ValueError("candidate-event table cannot be materialized") from error
    finally:
        connection.close()
    return len(candidate_markouts)


__all__ = [
    "ProfileMeanReversionMarkout",
    "materialize_profile_candidate_events",
    "profile_candidate_id",
]
