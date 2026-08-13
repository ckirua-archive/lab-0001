from datetime import datetime, timedelta, timezone

import pytest

from mm_prof.research.profile_specialized_study import (
    BASE_SPECS,
    candidate_gate,
    exclude_holdout_rows,
    has_causal_entry_semantics,
    purged_walk_forward,
    validate_ib_timing,
    validate_zone_type,
)

UTC = timezone.utc
T0 = datetime(2026, 7, 1, tzinfo=UTC)


def test_structural_gap_is_never_value_area_separation():
    assert validate_zone_type("structural_gap") == "structural_gap"
    assert validate_zone_type("value_area_separation") == "value_area_separation"
    assert "gap" not in "value_area_separation"
    with pytest.raises(ValueError, match="unknown zone_type"):
        validate_zone_type("gap_or_value_area_separation")


def test_tpo_and_volume_tail_specs_remain_separate():
    tail_specs = [spec for spec in BASE_SPECS if "tail." in spec.family]
    assert {spec.zone_type for spec in tail_specs} == {"tpo_tail", "volume_tail"}
    for suffix in ("shaving_fill", "rejection", "acceptance_beyond_extreme"):
        assert {spec.zone_type for spec in tail_specs if spec.family.endswith(suffix)} == {
            "tpo_tail",
            "volume_tail",
        }


def test_ib_trigger_must_follow_final_known_reference():
    valid = {
        "zone_type": "initial_balance",
        "known_ts": T0 + timedelta(hours=1),
        "eligible_ts": T0 + timedelta(hours=1),
        "event_ts": T0 + timedelta(hours=1),
        "touch_ts": T0 + timedelta(hours=2),
    }
    validate_ib_timing(valid)
    with pytest.raises(ValueError, match="strictly after"):
        validate_ib_timing({**valid, "touch_ts": valid["event_ts"]})
    with pytest.raises(ValueError, match="before final"):
        validate_ib_timing(
            {**valid, "known_ts": T0 + timedelta(hours=2), "touch_ts": None}
        )


def test_insufficient_sample_gate_cannot_promote():
    verdict, reasons = candidate_gate(
        sample_count=10,
        group_count=10,
        fold_train_counts=[20, 20, 20],
        fold_counts=[5, 5, 5],
        fold_net_8bps=[10.0, 10.0, 10.0],
        mean_net_8bps=10.0,
        ci95_net_8bps=[1.0, 20.0],
    )
    assert verdict == "no_trade"
    assert "sample_below_minimum" in reasons
    assert "independent_groups_below_minimum" in reasons


def test_purged_walk_forward_enforces_horizon_and_embargo_by_day():
    rows = [
        {"event_ts": T0 + timedelta(days=day, hours=1), "group_id": f"g-{day}"}
        for day in range(32)
    ]
    horizon = timedelta(days=5)
    embargo = timedelta(hours=4)
    folds = purged_walk_forward(
        rows, horizon=horizon, embargo=embargo, n_folds=3
    )
    assert len(folds) == 3
    for fold in folds:
        test_days = {
            rows[index]["event_ts"].date() for index in fold.test_indices
        }
        assert len(test_days) == len(fold.test_indices)
        if fold.train_end_ts is not None:
            assert fold.test_start_ts - fold.train_end_ts >= horizon + embargo


def test_embargo_below_four_hours_is_rejected():
    with pytest.raises(ValueError, match="at least 4 hours"):
        purged_walk_forward(
            [{"event_ts": T0 + timedelta(days=day)} for day in range(8)],
            horizon=timedelta(hours=4),
            embargo=timedelta(hours=3),
        )


def test_future_holdout_rows_are_excluded():
    boundary = datetime(2026, 8, 10, tzinfo=UTC)
    rows = [
        {"event_ts": boundary - timedelta(microseconds=1)},
        {"event_ts": boundary},
        {"event_ts": boundary + timedelta(days=1)},
    ]
    kept, excluded = exclude_holdout_rows(
        rows, observed_end_exclusive=boundary
    )
    assert kept == [rows[0]]
    assert excluded == 2


def test_candidate_gate_requires_positive_ci_and_stable_folds():
    verdict, reasons = candidate_gate(
        sample_count=90,
        group_count=50,
        fold_train_counts=[20, 20, 20],
        fold_counts=[20, 20, 20],
        fold_net_8bps=[1.0, 2.0, 3.0],
        mean_net_8bps=2.0,
        ci95_net_8bps=[0.5, 3.5],
    )
    assert verdict == "pass"
    assert reasons == []
    failed, failed_reasons = candidate_gate(
        sample_count=90,
        group_count=50,
        fold_train_counts=[20, 20, 20],
        fold_counts=[20, 20, 20],
        fold_net_8bps=[1.0, -0.1, 3.0],
        mean_net_8bps=2.0,
        ci95_net_8bps=[-0.5, 3.5],
    )
    assert failed == "no_trade"
    assert "ci95_includes_zero" in failed_reasons
    assert "fold_concentration_or_instability" in failed_reasons


def test_candidate_gate_blocks_label_defined_entry_despite_positive_metrics():
    verdict, reasons = candidate_gate(
        sample_count=90,
        group_count=50,
        fold_train_counts=[20, 20, 20],
        fold_counts=[20, 20, 20],
        fold_net_8bps=[10.0, 10.0, 10.0],
        mean_net_8bps=10.0,
        ci95_net_8bps=[5.0, 15.0],
        causal_entry_valid=False,
    )
    assert verdict == "no_trade"
    assert reasons == ["no_causally_timestamped_entry"]


def test_rejection_and_ib_post_touch_specs_are_not_actionable_entries():
    by_family = {spec.family: spec for spec in BASE_SPECS}
    assert not has_causal_entry_semantics(by_family["volume_tail.rejection"])
    assert not has_causal_entry_semantics(by_family["tpo_tail.rejection"])
    assert not has_causal_entry_semantics(by_family["initial_balance.breakout"])
    assert not has_causal_entry_semantics(by_family["initial_balance.return_to_ib"])
    assert has_causal_entry_semantics(by_family["volume_tail.shaving_fill"])
    assert has_causal_entry_semantics(
        by_family["volume_tail.acceptance_beyond_extreme"]
    )


def test_candidate_gate_rejects_empty_train_fold():
    verdict, reasons = candidate_gate(
        sample_count=90,
        group_count=50,
        fold_train_counts=[0, 20, 40],
        fold_counts=[20, 20, 20],
        fold_net_8bps=[1.0, 2.0, 3.0],
        mean_net_8bps=2.0,
        ci95_net_8bps=[0.5, 3.5],
    )
    assert verdict == "no_trade"
    assert "walk_forward_train_coverage" in reasons


def test_ib_failed_breakout_is_not_synthesized_from_reference_specs():
    assert not any(spec.family == "initial_balance.failed_breakout" for spec in BASE_SPECS)
    ib_specs = {spec.family for spec in BASE_SPECS if spec.zone_type == "initial_balance"}
    assert ib_specs == {
        "initial_balance.breakout",
        "initial_balance.return_to_ib",
    }
