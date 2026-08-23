from datetime import datetime, timezone

import polars as pl

from edge_res.sessions import assign_sessions

UTC = timezone.utc
UTC_DATETIME = pl.Datetime("us", time_zone="UTC")


def _timestamps(*values: datetime) -> pl.DataFrame:
    return pl.DataFrame({"ts": values}, schema={"ts": UTC_DATETIME})


def _session_rows(frame: pl.DataFrame, name: str) -> list[dict[str, object]]:
    return frame.filter(pl.col("session_name") == name).to_dicts()


def test_london_dst_changes_utc_interval_but_not_local_clock() -> None:
    assigned = assign_sessions(
        _timestamps(
            datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
            datetime(2024, 7, 15, 7, 0, tzinfo=UTC),
        )
    )

    london = _session_rows(assigned, "London")

    assert [(row["session_start"], row["session_end"]) for row in london] == [
        (
            datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
            datetime(2024, 1, 15, 16, 0, tzinfo=UTC),
        ),
        (
            datetime(2024, 7, 15, 7, 0, tzinfo=UTC),
            datetime(2024, 7, 15, 15, 0, tzinfo=UTC),
        ),
    ]
    assert london[0]["session_id"] == "London:2024-01-15T08:00:00+00:00"
    assert london[1]["session_id"] == "London:2024-07-15T07:00:00+00:00"


def test_ny_dst_changes_utc_interval_but_not_local_clock() -> None:
    assigned = assign_sessions(
        _timestamps(
            datetime(2024, 1, 15, 14, 30, tzinfo=UTC),
            datetime(2024, 7, 15, 13, 30, tzinfo=UTC),
        )
    )

    ny = _session_rows(assigned, "NY")

    assert [(row["session_start"], row["session_end"]) for row in ny] == [
        (
            datetime(2024, 1, 15, 14, 30, tzinfo=UTC),
            datetime(2024, 1, 15, 21, 0, tzinfo=UTC),
        ),
        (
            datetime(2024, 7, 15, 13, 30, tzinfo=UTC),
            datetime(2024, 7, 15, 20, 0, tzinfo=UTC),
        ),
    ]


def test_session_intervals_include_start_and_exclude_end() -> None:
    assigned = assign_sessions(
        _timestamps(
            datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
            datetime(2024, 1, 15, 15, 59, 59, 999999, tzinfo=UTC),
            datetime(2024, 1, 15, 16, 0, tzinfo=UTC),
        )
    )

    london = _session_rows(assigned, "London")

    assert [row["ts"] for row in london] == [
        datetime(2024, 1, 15, 8, 0, tzinfo=UTC),
        datetime(2024, 1, 15, 15, 59, 59, 999999, tzinfo=UTC),
    ]
    assert all(row["session_start"] <= row["ts"] < row["session_end"] for row in london)
