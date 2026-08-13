"""Causality and deterministic-boundary tests for Phase 1 snapshots."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np

from mm_prof.profile.developing import SnapshotCadence, build_developing_snapshots
from mm_prof.profile.initial_balance import US_MINUTE, initial_balance_at
from mm_prof.profile.session_context import (
    SessionContext,
    calendar_session_contexts,
    sessions_at,
)

UTC = timezone.utc


def _context(start: int = 0, minutes: int = 60) -> SessionContext:
    return SessionContext("Synthetic", "Synthetic:0", start, start + minutes * US_MINUTE)


def _trades(
    minutes: list[int],
    prices: list[float],
    quantities: list[float] | None = None,
    sides: list[int] | None = None,
    known_minutes: list[int] | None = None,
) -> dict[str, np.ndarray]:
    n = len(minutes)
    return {
        "symbol": np.full(n, "BTCUSDT", dtype=object),
        "ts": np.asarray(minutes, dtype=np.int64) * US_MINUTE,
        "known_ts": np.asarray(
            known_minutes if known_minutes is not None else minutes, dtype=np.int64
        )
        * US_MINUTE,
        "price": np.asarray(prices, dtype=np.float64),
        "quantity": np.asarray(
            quantities if quantities is not None else [1.0] * n, dtype=np.float64
        ),
        "aggressor_side": np.asarray(
            sides if sides is not None else [1] * n, dtype=np.int8
        ),
    }


def _build(trades: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return build_developing_snapshots(
        trades,
        symbol="BTCUSDT",
        contexts=[_context()],
        cadences=(SnapshotCadence("scalp", 5), SnapshotCadence("swing", 15)),
        config_hash="a" * 64,
    )


def test_future_poisoning_does_not_change_past_snapshots() -> None:
    base = _trades([1, 6, 14, 29], [100.0, 101.0, 99.0, 100.0])
    poisoned = _trades(
        [1, 6, 14, 29, 40, 55],
        [100.0, 101.0, 99.0, 100.0, 1_000_000.0, 0.1],
        quantities=[1.0, 1.0, 1.0, 1.0, 1e9, 1e9],
    )
    left = _build(base)
    right = _build(poisoned)
    left_idx = np.flatnonzero(left["snapshot_ts"] <= 30 * US_MINUTE)
    right_idx = np.flatnonzero(right["snapshot_ts"] <= 30 * US_MINUTE)
    assert left_idx.size == right_idx.size
    for name in left:
        np.testing.assert_array_equal(left[name][left_idx], right[name][right_idx])


def test_incremental_replay_equals_batch_truncated_at_cutoff() -> None:
    full = _trades([1, 5, 11, 19, 31], [100.0, 101.0, 99.0, 102.0, 500.0])
    truncated = {name: values[:4] for name, values in full.items()}
    full_rows = _build(full)
    truncated_rows = _build(truncated)
    cutoff = 30 * US_MINUTE
    full_idx = np.flatnonzero(full_rows["snapshot_ts"] <= cutoff)
    truncated_idx = np.flatnonzero(truncated_rows["snapshot_ts"] <= cutoff)
    for name in full_rows:
        np.testing.assert_array_equal(
            full_rows[name][full_idx],
            truncated_rows[name][truncated_idx],
        )


def test_final_profile_is_invisible_before_session_close() -> None:
    rows = _build(_trades([1, 20, 59], [100.0, 105.0, 110.0]))
    assert not np.any(
        rows["is_final"][rows["snapshot_ts"] < rows["scheduled_session_end"]]
    )
    final = rows["is_final"]
    assert final.sum() == 2
    assert np.all(rows["snapshot_ts"][final] == 60 * US_MINUTE)


def test_session_end_trade_is_excluded_by_half_open_boundary() -> None:
    rows = _build(_trades([1, 60], [100.0, 999.0]))
    final = rows["is_final"] & (rows["track"] == "scalp")
    assert rows["n_trades"][final].item() == 1
    assert rows["high"][final].item() == 100.0


def test_deterministic_lowest_price_poc_tie_break() -> None:
    rows = _build(
        _trades(
            [1, 2, 3, 4],
            [101.0, 100.0, 101.0, 100.0],
            quantities=[2.0, 2.0, 3.0, 3.0],
        )
    )
    first = (rows["track"] == "scalp") & (rows["snapshot_ts"] == 5 * US_MINUTE)
    assert rows["poc"][first].item() == 100.0


def test_late_trade_appears_only_when_known() -> None:
    rows = _build(
        _trades(
            [1, 2],
            [100.0, 500.0],
            quantities=[1.0, 100.0],
            known_minutes=[1, 40],
        )
    )
    at_30 = (rows["track"] == "scalp") & (rows["snapshot_ts"] == 30 * US_MINUTE)
    at_40 = (rows["track"] == "scalp") & (rows["snapshot_ts"] == 40 * US_MINUTE)
    assert rows["high"][at_30].item() == 100.0
    assert rows["high"][at_40].item() == 500.0


def test_initial_balance_never_uses_future_and_finalizes_at_end() -> None:
    trades = _trades([5, 20, 45], [100.0, 110.0, 999.0])
    before = initial_balance_at(
        trade_ts=trades["ts"],
        known_ts=trades["known_ts"],
        price=trades["price"],
        session_start=0,
        snapshot_ts=29 * US_MINUTE,
        duration_minutes=30,
    )
    at_end = initial_balance_at(
        trade_ts=trades["ts"],
        known_ts=trades["known_ts"],
        price=trades["price"],
        session_start=0,
        snapshot_ts=30 * US_MINUTE,
        duration_minutes=30,
    )
    assert before is not None and not before.is_final
    assert at_end is not None and at_end.is_final
    assert at_end.high == 110.0
    assert at_end.low == 100.0


def test_dst_boundaries_and_overlapping_families_are_preserved() -> None:
    winter = calendar_session_contexts(date(2024, 1, 15), date(2024, 1, 15))
    summer = calendar_session_contexts(date(2024, 7, 15), date(2024, 7, 15))
    london_winter = next(
        item for item in winter if item.session_family == "London"
    )
    london_summer = next(
        item for item in summer if item.session_family == "London"
    )
    assert london_winter.session_start == int(
        datetime(2024, 1, 15, 8, tzinfo=UTC).timestamp() * 1e6
    )
    assert london_summer.session_start == int(
        datetime(2024, 7, 15, 7, tzinfo=UTC).timestamp() * 1e6
    )

    overlap_ts = datetime(2024, 1, 15, 15, tzinfo=UTC)
    active = sessions_at(overlap_ts, winter)
    assert {item.session_family for item in active} == {"London", "CME", "NY"}
    london_end = datetime(2024, 1, 15, 16, tzinfo=UTC)
    assert "London" not in {item.session_family for item in sessions_at(london_end, winter)}
