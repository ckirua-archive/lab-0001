"""DST-aware session assignment."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from mm_prof.core.arrays import as_utc_us
from mm_prof.profile.sessions import assign_sessions

UTC = timezone.utc


def _us(*dts: datetime) -> np.ndarray:
    return as_utc_us(list(dts))


def test_london_dst_changes_utc_interval() -> None:
    ts = _us(
        datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
        datetime(2024, 7, 15, 7, 0, tzinfo=UTC),
    )
    assigned = assign_sessions(ts)
    london = assigned["session_name"] == "London"
    starts = assigned["session_start"][london]
    ends = assigned["session_end"][london]

    assert starts[0] == int(datetime(2024, 1, 15, 8, 0, tzinfo=UTC).timestamp() * 1_000_000)
    assert ends[0] == int(datetime(2024, 1, 15, 16, 0, tzinfo=UTC).timestamp() * 1_000_000)
    assert starts[1] == int(datetime(2024, 7, 15, 7, 0, tzinfo=UTC).timestamp() * 1_000_000)
    assert ends[1] == int(datetime(2024, 7, 15, 15, 0, tzinfo=UTC).timestamp() * 1_000_000)


def test_ny_dst_changes_utc_interval() -> None:
    ts = _us(
        datetime(2024, 1, 15, 14, 30, tzinfo=UTC),
        datetime(2024, 7, 15, 13, 30, tzinfo=UTC),
    )
    assigned = assign_sessions(ts)
    ny = assigned["session_name"] == "NY"
    starts = assigned["session_start"][ny]
    ends = assigned["session_end"][ny]
    assert starts[0] == int(datetime(2024, 1, 15, 14, 30, tzinfo=UTC).timestamp() * 1_000_000)
    assert ends[0] == int(datetime(2024, 1, 15, 21, 0, tzinfo=UTC).timestamp() * 1_000_000)
    assert starts[1] == int(datetime(2024, 7, 15, 13, 30, tzinfo=UTC).timestamp() * 1_000_000)
    assert ends[1] == int(datetime(2024, 7, 15, 20, 0, tzinfo=UTC).timestamp() * 1_000_000)


def test_half_open_intervals() -> None:
    ts = _us(
        datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
        datetime(2024, 1, 15, 15, 59, 59, tzinfo=UTC),
        datetime(2024, 1, 15, 16, 0, tzinfo=UTC),
    )
    assigned = assign_sessions(ts)
    london_ts = assigned["ts"][assigned["session_name"] == "London"]
    assert london_ts.shape[0] == 2
    assert london_ts[0] == ts[0]
    assert london_ts[1] == ts[1]
