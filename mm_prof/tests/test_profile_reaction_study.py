from datetime import datetime, timedelta, timezone

import numpy as np

from mm_prof.research.profile_reaction_study import (
    HOLDOUT_CUT,
    TrainOnlyScaler,
    candidate_gate,
    cluster_bootstrap_ci,
    purged_expanding_folds,
    train_quantile_thresholds,
    validate_study_event,
)

UTC = timezone.utc
T0 = datetime(2026, 7, 11, tzinfo=UTC)


def _row(**updates):
    row = {
        "hypothesis": "acceptance_breakout",
        "zone_type": "naked_poc",
        "source_ts": T0,
        "known_ts": T0 + timedelta(minutes=2),
        "event_ts": T0 + timedelta(minutes=2),
        "acceptance_known_ts": T0 + timedelta(minutes=2),
        "label_start_ts": T0 + timedelta(minutes=2, seconds=1),
        "touch_sequence": 1,
    }
    row.update(updates)
    return row


def test_acceptance_entry_must_equal_acceptance_known_ts():
    assert validate_study_event(_row()) == (True, "supported")
    valid, reason = validate_study_event(
        _row(acceptance_known_ts=T0 + timedelta(minutes=1))
    )
    assert not valid
    assert reason == "acceptance_entry_not_at_known_ts"


def test_rejection_candidate_is_not_causally_confirmed_entry():
    valid, reason = validate_study_event(
        _row(hypothesis="rejection_candidate", acceptance_known_ts=None)
    )
    assert not valid
    assert reason == "no_causal_rejection_confirmation_in_v1_schema"
    first_touch = _row(hypothesis="first_touch", acceptance_known_ts=None)
    assert validate_study_event(first_touch) == (True, "supported")


def test_thresholds_and_scaler_fit_train_only():
    values = np.array([0.0, 1.0, 2.0, 1000.0])
    train = np.array([0, 1, 2])
    scaler = TrainOnlyScaler().fit(values, train)
    assert scaler.fitted_indices_ == (0, 1, 2)
    assert scaler.mean_ == 1.0
    lo, hi = train_quantile_thresholds(values, train)
    poisoned = values.copy()
    poisoned[3] = -999999.0
    assert train_quantile_thresholds(poisoned, train) == (lo, hi)


def test_purged_expanding_folds_enforce_horizon_embargo_and_groups():
    ts = [T0 + timedelta(days=i) for i in range(30)]
    groups = [f"zone-{i}|Asia|{value.date()}" for i, value in enumerate(ts)]
    folds = purged_expanding_folds(
        ts, groups, horizon=timedelta(days=5), embargo=timedelta(hours=24)
    )
    assert len(folds) == 3
    for fold in folds:
        assert fold.test_start - fold.train_end_exclusive == timedelta(days=6)
        assert set(np.asarray(groups)[fold.train_indices]).isdisjoint(
            set(np.asarray(groups)[fold.test_indices])
        )


def test_holdout_exclusion_is_strict():
    valid, reason = validate_study_event(
        _row(
            source_ts=HOLDOUT_CUT,
            known_ts=HOLDOUT_CUT,
            event_ts=HOLDOUT_CUT,
            acceptance_known_ts=HOLDOUT_CUT,
            label_start_ts=HOLDOUT_CUT + timedelta(seconds=1),
        )
    )
    assert not valid
    assert reason == "future_holdout_excluded"


def test_cluster_bootstrap_reports_ci90_and_ci95():
    values = np.array([10.0, 11.0, 9.0, 12.0, 10.0, 11.0])
    clusters = np.array(["a", "a", "b", "b", "c", "c"])
    result = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=7)
    assert result["n_clusters"] == 3
    assert result["ci95"][0] <= result["ci90"][0]
    assert result["ci90"][1] <= result["ci95"][1]
    assert result["ci95"][0] > 0


def test_candidate_gate_requires_every_tracker_gate():
    metrics = {"n": 80, "mean": 2.0, "ci95": [0.5, 3.5]}
    folds = [
        {"n": 20, "mean_bps": 1.0},
        {"n": 20, "mean_bps": 2.0},
        {"n": 20, "mean_bps": -1.0},
    ]
    sessions = [
        {"n": 20, "mean_bps": 1.0},
        {"n": 20, "mean_bps": 2.0},
    ]
    passed = candidate_gate(
        metrics_8bps=metrics, fold_means=folds, session_means=sessions
    )
    assert passed["status"] == "frozen_pending_holdout"
    failed = candidate_gate(
        metrics_8bps={**metrics, "ci95": [-0.1, 3.5]},
        fold_means=folds,
        session_means=sessions,
    )
    assert failed["status"] == "no_trade"
    assert failed["rule"] == "kill"
