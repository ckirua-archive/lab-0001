"""Synthetic tests for the frozen Market Profile research contracts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mm_prof.research.profile_contracts import (
    ArtifactMetadata,
    ContractViolation,
    ResearchStatus,
    ResearchTrack,
    SplitPolicy,
    TemporalContract,
    canonical_hash,
    default_holdout_policy,
    load_study_config,
    validate_feature_timing,
    validate_label_timing,
)


UTC = timezone.utc
REPO_ROOT = Path(__file__).resolve().parents[1]


def ts(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 8, day, hour, tzinfo=UTC)


def test_valid_temporal_contract_and_feature_boundary_equality() -> None:
    contract = TemporalContract(
        source_ts=ts(12, 9),
        known_ts=ts(12, 10),
        event_ts=ts(12, 10),
        label_start_ts=ts(12, 11),
        label_end_ts=ts(12, 12),
    )
    assert contract.known_ts == contract.event_ts

    validate_feature_timing(
        source_ts=ts(12, 10),
        known_ts=ts(12, 10),
        event_ts=ts(12, 10),
    )


def test_feature_known_after_event_is_rejected() -> None:
    with pytest.raises(ContractViolation, match="known_ts"):
        validate_feature_timing(
            source_ts=ts(12, 9),
            known_ts=ts(12, 11),
            event_ts=ts(12, 10),
        )


def test_source_after_known_and_naive_timestamps_are_rejected() -> None:
    with pytest.raises(ContractViolation, match="source_ts"):
        validate_feature_timing(
            source_ts=ts(12, 11),
            known_ts=ts(12, 10),
            event_ts=ts(12, 12),
        )

    with pytest.raises(ContractViolation, match="timezone-aware UTC"):
        validate_feature_timing(
            source_ts=datetime(2026, 8, 12, 9),
            known_ts=ts(12, 10),
            event_ts=ts(12, 12),
        )


@pytest.mark.parametrize("label_start", [ts(12, 10), ts(12, 9)])
def test_label_start_at_or_before_event_is_rejected(label_start: datetime) -> None:
    with pytest.raises(ContractViolation, match="strictly after"):
        validate_label_timing(event_ts=ts(12, 10), label_start_ts=label_start)


def test_label_end_must_follow_label_start() -> None:
    with pytest.raises(ContractViolation, match="label_end_ts"):
        validate_label_timing(
            event_ts=ts(12, 10),
            label_start_ts=ts(12, 11),
            label_end_ts=ts(12, 11),
        )


def test_split_policy_requires_horizon_purge_and_boundary_gap() -> None:
    with pytest.raises(ContractViolation, match="maximum label horizon"):
        SplitPolicy(
            track=ResearchTrack.SCALP,
            maximum_label_horizon=timedelta(hours=4),
            purge=timedelta(hours=3),
            embargo=timedelta(days=1),
        )

    policy = SplitPolicy(
        track=ResearchTrack.SCALP,
        maximum_label_horizon=timedelta(hours=4),
        purge=timedelta(hours=4),
        embargo=timedelta(days=1),
    )
    train_end = ts(12)
    policy.validate_boundary(
        train_end_ts=train_end,
        test_start_ts=train_end + timedelta(hours=28),
    )
    with pytest.raises(ContractViolation, match=r"purge \+ embargo"):
        policy.validate_boundary(
            train_end_ts=train_end,
            test_start_ts=train_end + timedelta(hours=28) - timedelta(microseconds=1),
        )


def test_future_holdout_window_and_candidate_budget() -> None:
    policy = default_holdout_policy()
    start = datetime(2026, 8, 10, tzinfo=UTC)

    policy.validate_window(
        start_ts=start,
        end_exclusive_ts=start + timedelta(days=30),
        candidate_count=3,
    )
    policy.validate_window(
        start_ts=start,
        end_exclusive_ts=start + timedelta(days=45),
        candidate_count=0,
    )

    with pytest.raises(ContractViolation, match="candidate_count"):
        policy.validate_candidate_count(4)
    with pytest.raises(ContractViolation, match="observed period"):
        policy.validate_window(
            start_ts=datetime(2026, 8, 9, tzinfo=UTC),
            end_exclusive_ts=datetime(2026, 9, 8, tzinfo=UTC),
            candidate_count=1,
        )
    with pytest.raises(ContractViolation, match="30–45"):
        policy.validate_window(
            start_ts=start,
            end_exclusive_ts=start + timedelta(days=46),
            candidate_count=1,
        )


def test_status_ceiling_is_frozen_pending_holdout() -> None:
    assert (
        default_holdout_policy().status_ceiling
        is ResearchStatus.FROZEN_PENDING_HOLDOUT
    )


def test_canonical_hash_is_deterministic_and_semantic() -> None:
    left = {"b": [2, 3], "a": {"x": 1}}
    right = {"a": {"x": 1}, "b": [2, 3]}
    assert canonical_hash(left) == canonical_hash(right)
    assert canonical_hash(left) != canonical_hash({"a": {"x": 2}, "b": [2, 3]})


def test_versioned_config_loads_without_yaml_dependency() -> None:
    config_path = REPO_ROOT / "configs" / "market_profile_study_v1.toml"
    config, config_hash = load_study_config(config_path)
    assert config["universe"]["symbol"] == "BTCUSDT"
    assert config["economics"]["primary_round_trip_cost_bps"] == 8.0
    assert config["selection"]["max_global_holdout_candidates"] == 3
    assert config["status_ceiling"] == "frozen_pending_holdout"
    assert config_hash == canonical_hash(config)


def test_artifact_metadata_validates_hash_and_versions() -> None:
    digest = canonical_hash({"study": "v1"})
    metadata = ArtifactMetadata(
        schema_version="profile_state.v1",
        code_version="working-tree-v1",
        config_hash=digest,
        created_at=ts(13),
        status=ResearchStatus.DEVELOPMENT,
        input_hashes={"trades": digest},
    )
    assert metadata.config_hash == digest

    with pytest.raises(ContractViolation, match="SHA-256"):
        ArtifactMetadata(
            schema_version="profile_state.v1",
            code_version="working-tree-v1",
            config_hash="not-a-hash",
            created_at=ts(13),
            status=ResearchStatus.DEVELOPMENT,
        )

