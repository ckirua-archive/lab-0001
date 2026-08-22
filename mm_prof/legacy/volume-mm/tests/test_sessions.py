from datetime import UTC, datetime

import pytest

from volume_mm.sessions import (
    SessionAssignment,
    SessionId,
    assign_session,
    assignments_at,
    iter_session_boundaries,
)


def utc_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1_000)


def test_normal_utc_day_uses_named_windows_and_half_open_membership() -> None:
    asia_open = utc_ms(2024, 1, 15, 0)
    asia_close = utc_ms(2024, 1, 15, 9)
    london_open = utc_ms(2024, 1, 15, 8)
    london_close = utc_ms(2024, 1, 15, 17)

    asia = assign_session(asia_open, SessionId.ASIA)
    london = assign_session(london_open, "london")

    assert asia == SessionAssignment(SessionId.ASIA, asia_open, asia_close)
    assert london == SessionAssignment(SessionId.LONDON, london_open, london_close)
    assert asia.contains(asia_open)
    assert not asia.contains(asia_close)
    assert assign_session(asia_close, SessionId.ASIA) is None
    assert assign_session(london_close, SessionId.LONDON) is None


def test_overlapping_named_sessions_remain_separately_identified() -> None:
    # London is already open; 08:30 Chicago and 09:30 New York both begin at
    # 14:30 UTC on this winter day.
    overlap = utc_ms(2024, 1, 15, 14, 30)

    assignments = assignments_at(overlap)

    assert [assignment.session_id for assignment in assignments] == [
        SessionId.LONDON,
        SessionId.CME,
        SessionId.NEW_YORK,
    ]
    assert assignments[1].start_time_ms == utc_ms(2024, 1, 15, 14, 30)
    assert assignments[2].start_time_ms == utc_ms(2024, 1, 15, 14, 30)


def test_new_york_window_moves_at_us_daylight_saving_transition() -> None:
    before_dst = assign_session(utc_ms(2024, 3, 8, 14, 30), SessionId.NEW_YORK)
    after_dst = assign_session(utc_ms(2024, 3, 11, 13, 30), SessionId.NEW_YORK)

    assert before_dst == SessionAssignment(
        SessionId.NEW_YORK,
        utc_ms(2024, 3, 8, 14, 30),
        utc_ms(2024, 3, 8, 21),
    )
    assert after_dst == SessionAssignment(
        SessionId.NEW_YORK,
        utc_ms(2024, 3, 11, 13, 30),
        utc_ms(2024, 3, 11, 20),
    )
    assert assign_session(utc_ms(2024, 3, 11, 13, 29), SessionId.NEW_YORK) is None


def test_london_window_moves_at_british_summer_time_transition() -> None:
    before_bst = assign_session(utc_ms(2024, 3, 29, 8), SessionId.LONDON)
    after_bst = assign_session(utc_ms(2024, 4, 1, 7), SessionId.LONDON)

    assert before_bst == SessionAssignment(
        SessionId.LONDON,
        utc_ms(2024, 3, 29, 8),
        utc_ms(2024, 3, 29, 17),
    )
    assert after_bst == SessionAssignment(
        SessionId.LONDON,
        utc_ms(2024, 4, 1, 7),
        utc_ms(2024, 4, 1, 16),
    )
    assert assign_session(utc_ms(2024, 4, 1, 16), SessionId.LONDON) is None


def test_boundary_iterator_is_ordered_and_query_half_open_across_bst() -> None:
    boundaries = tuple(
        iter_session_boundaries(
            SessionId.LONDON,
            utc_ms(2024, 3, 29, 0),
            utc_ms(2024, 4, 2, 0),
        )
    )

    assert [(boundary.start_time_ms, boundary.end_time_ms) for boundary in boundaries] == [
        (utc_ms(2024, 3, 29, 8), utc_ms(2024, 3, 29, 17)),
        (utc_ms(2024, 3, 30, 8), utc_ms(2024, 3, 30, 17)),
        (utc_ms(2024, 3, 31, 7), utc_ms(2024, 3, 31, 16)),
        (utc_ms(2024, 4, 1, 7), utc_ms(2024, 4, 1, 16)),
    ]
    assert tuple(iter_session_boundaries(SessionId.LONDON, utc_ms(2024, 4, 1, 16), utc_ms(2024, 4, 1, 16))) == ()


def test_invalid_or_reversed_boundaries_are_rejected() -> None:
    with pytest.raises(ValueError, match="cannot precede"):
        iter_session_boundaries(SessionId.ASIA, utc_ms(2024, 1, 2, 0), utc_ms(2024, 1, 1, 0))
    with pytest.raises(ValueError, match="integer UTC"):
        assign_session(True, SessionId.ASIA)
