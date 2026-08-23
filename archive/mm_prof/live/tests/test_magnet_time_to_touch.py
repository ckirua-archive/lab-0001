from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from mm_prof.research.magnet_time_to_touch import (
    DEVELOPMENT_END_EXCLUSIVE,
    assert_development_only,
    build_expanding_folds,
    candidate_gate,
    cluster_bootstrap_interval,
    match_placebos,
    validate_event_label_join,
)
from mm_prof.research.profile_contracts import ContractViolation

UTC = timezone.utc
START = datetime(2026, 7, 11, tzinfo=UTC)


def test_walk_forward_folds_enforce_track_purge_and_embargo():
    scalp = build_expanding_folds(START, track="scalp", n_splits=3)
    swing = build_expanding_folds(START, track="swing", n_splits=3)
    assert len(scalp) == len(swing) == 3
    for fold in scalp:
        assert fold.purge == timedelta(hours=4)
        assert fold.embargo == timedelta(hours=24)
        assert fold.train_end_exclusive + fold.purge + fold.embargo <= fold.test_start
    for fold in swing:
        assert fold.purge == timedelta(days=5)
        assert fold.embargo == timedelta(hours=24)
        assert fold.train_end_exclusive + fold.purge + fold.embargo <= fold.test_start


def test_future_or_holdout_rows_are_rejected():
    frame = pl.DataFrame(
        {
            "event_ts": [
                START,
                DEVELOPMENT_END_EXCLUSIVE,
            ]
        },
        schema={"event_ts": pl.Datetime("us", "UTC")},
    )
    with pytest.raises(ContractViolation, match="future/holdout"):
        assert_development_only(frame, ["event_ts"])
    with pytest.raises(ContractViolation, match="future holdout"):
        build_expanding_folds(
            START,
            track="scalp",
            development_end_exclusive=DEVELOPMENT_END_EXCLUSIVE + timedelta(days=1),
        )


def _matching_features():
    rows = []
    for index, distance in enumerate((10.0, 12.0, 15.0, 18.0)):
        rows.append(
            {
                "event_id": f"event-{index}",
                "track": "scalp",
                "zone_id": f"zone-{index}",
                "session_family": "Asia",
                "event_day": f"2026-07-{11 + index:02d}",
                "direction": 1,
                "entry_price": 100.0,
                "distance_bps": distance,
                "volatility_bps": 20.0 + index,
                "age_hours": 4.0 + index,
                "zone_width": 1.0,
            }
        )
    return pl.DataFrame(rows)


def test_placebo_matching_is_label_blind_and_same_side():
    matches = match_placebos(_matching_features(), seed=7)
    assert matches.height == 4
    assert matches["placebo_id"].n_unique() == 4
    joined = _matching_features().join(matches, on="event_id")
    assert (
        joined["placebo_zone_low"] > joined["entry_price"]
    ).all(), "same-side upward placebo must remain above entry"
    with pytest.raises(ContractViolation, match="outcome columns"):
        match_placebos(
            _matching_features().with_columns(pl.lit(True).alias("touch_censored"))
        )


def test_cluster_bootstrap_is_deterministic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    clusters = ["a", "a", "b", "b", "c", "c"]
    first = cluster_bootstrap_interval(
        values, clusters, confidence=0.95, seed=9, n_resamples=250
    )
    second = cluster_bootstrap_interval(
        values, clusters, confidence=0.95, seed=9, n_resamples=250
    )
    assert first == second


def test_candidate_gate_passes_only_robust_positive_oos():
    clusters = [f"day-{index // 10}" for index in range(120)]
    folds = [1] * 40 + [2] * 40 + [3] * 40
    passed = candidate_gate(
        net_8bps=[5.0] * 120,
        touch_advantage=[1.0] * 120,
        clusters=clusters,
        fold_ids=folds,
    )
    assert passed["pass"]
    failed = candidate_gate(
        net_8bps=[-1.0] * 120,
        touch_advantage=[0.0] * 120,
        clusters=clusters,
        fold_ids=folds,
    )
    assert not failed["pass"]
    assert "net_8bps_nonpositive" in failed["reasons"]


def test_event_label_join_requires_one_to_one_and_strict_future():
    events = pl.DataFrame(
        {
            "event_id": ["a", "b"],
            "event_ts": [START, START + timedelta(hours=1)],
            "track": ["scalp", "swing"],
        },
        schema={
            "event_id": pl.String,
            "event_ts": pl.Datetime("us", "UTC"),
            "track": pl.String,
        },
    )
    labels = pl.DataFrame(
        {
            "event_id": ["a", "b"],
            "label_start_ts": [
                START + timedelta(seconds=1),
                START + timedelta(hours=1, seconds=1),
            ],
            "track": ["scalp", "swing"],
        },
        schema={
            "event_id": pl.String,
            "label_start_ts": pl.Datetime("us", "UTC"),
            "track": pl.String,
        },
    )
    validate_event_label_join(events, labels)
    with pytest.raises(ContractViolation, match="one-to-one"):
        validate_event_label_join(events, labels.head(1))
    with pytest.raises(ContractViolation, match="temporal"):
        validate_event_label_join(
            events,
            labels.with_columns(
                pl.when(pl.col("event_id") == "a")
                .then(pl.lit(START))
                .otherwise(pl.col("label_start_ts"))
                .alias("label_start_ts")
            ),
        )
