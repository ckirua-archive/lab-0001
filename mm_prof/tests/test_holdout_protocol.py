"""RESULTS v2 holdout protocol: last-N calendar days + absolute T_hold."""

from __future__ import annotations

import numpy as np

from mm_prof.research.stats import (
    HOLDOUT_CALENDAR_DAYS,
    compute_holdout_cut,
    walk_forward_mask,
)


def test_compute_holdout_cut_last_30():
    # 120 consecutive UTC days starting 2026-04-11
    day0 = int(np.datetime64("2026-04-11", "D").astype("datetime64[s]").astype(np.int64) // 86400)
    ts = []
    for d in range(120):
        # noon each day, us
        ts.append((day0 + d) * 86_400_000_000 + 12 * 3_600_000_000)
    trade_ts = np.asarray(ts, dtype=np.int64)
    cut, meta = compute_holdout_cut(trade_ts, holdout_calendar_days=HOLDOUT_CALENDAR_DAYS)
    assert cut is not None
    assert meta["n_tune_days"] == 90
    assert meta["n_holdout_days"] == 30
    # First held-out day = day 90 of the series
    assert cut == (day0 + 90) * 86_400_000_000


def test_walk_forward_uses_absolute_cut():
    day0 = 20_000
    event_ts = np.asarray(
        [(day0 + d) * 86_400_000_000 + 1 for d in range(40)], dtype=np.int64
    )
    cut = (day0 + 30) * 86_400_000_000
    train, test, meta = walk_forward_mask(event_ts, holdout_cut_us=cut)
    assert train.sum() == 30
    assert test.sum() == 10
    assert meta["protocol"] == "absolute_T_hold"
    assert meta["holdout_cut_us"] == cut


def test_walk_forward_relative_last_n():
    day0 = 20_000
    event_ts = np.asarray(
        [(day0 + d) * 86_400_000_000 + 1 for d in range(50)], dtype=np.int64
    )
    train, test, meta = walk_forward_mask(event_ts, holdout_calendar_days=30)
    assert meta["n_train_days"] == 20
    assert meta["n_holdout_days"] == 30
    assert int(train.sum()) == 20
    assert int(test.sum()) == 30
