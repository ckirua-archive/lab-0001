"""Minimal causal contracts for the Market Profile research pipeline."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


CONTRACT_VERSION = "profile_contracts.v1"
SHA256_HEX_LENGTH = 64


class ContractViolation(ValueError):
    """Raised when an artefact violates a frozen research contract."""


class ResearchTrack(str, Enum):
    SCALP = "scalp"
    SWING = "swing"


class ResearchStatus(str, Enum):
    DEVELOPMENT = "development"
    CANDIDATE = "candidate"
    FROZEN_PENDING_HOLDOUT = "frozen_pending_holdout"
    HOLDOUT_PASSED = "holdout_passed"
    HOLDOUT_FAILED = "holdout_failed"


def _require_utc(name: str, value: datetime) -> None:
    if not isinstance(value, datetime):
        raise ContractViolation(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ContractViolation(f"{name} must be timezone-aware UTC")


def validate_feature_timing(*, source_ts: datetime, known_ts: datetime, event_ts: datetime) -> None:
    """Validate that a feature was sourced and known by the decision time."""

    for name, value in (
        ("source_ts", source_ts),
        ("known_ts", known_ts),
        ("event_ts", event_ts),
    ):
        _require_utc(name, value)
    if source_ts > known_ts:
        raise ContractViolation("source_ts must be <= known_ts")
    if known_ts > event_ts:
        raise ContractViolation("feature known_ts must be <= event_ts")


def validate_label_timing(
    *,
    event_ts: datetime,
    label_start_ts: datetime,
    label_end_ts: datetime | None = None,
) -> None:
    """Validate that an outcome starts strictly after its causal event."""

    _require_utc("event_ts", event_ts)
    _require_utc("label_start_ts", label_start_ts)
    if label_start_ts <= event_ts:
        raise ContractViolation("label_start_ts must be strictly after event_ts")
    if label_end_ts is not None:
        _require_utc("label_end_ts", label_end_ts)
        if label_end_ts <= label_start_ts:
            raise ContractViolation("label_end_ts must be strictly after label_start_ts")


@dataclass(frozen=True)
class TemporalContract:
    """Full source/knowledge/event/label ordering for one research row."""

    source_ts: datetime
    known_ts: datetime
    event_ts: datetime
    label_start_ts: datetime
    label_end_ts: datetime | None = None

    def __post_init__(self) -> None:
        validate_feature_timing(
            source_ts=self.source_ts,
            known_ts=self.known_ts,
            event_ts=self.event_ts,
        )
        validate_label_timing(
            event_ts=self.event_ts,
            label_start_ts=self.label_start_ts,
            label_end_ts=self.label_end_ts,
        )


@dataclass(frozen=True)
class SplitPolicy:
    """Purged walk-forward settings for one independently evaluated track."""

    track: ResearchTrack
    maximum_label_horizon: timedelta
    purge: timedelta
    embargo: timedelta
    n_splits: int = 3

    def __post_init__(self) -> None:
        if self.maximum_label_horizon <= timedelta(0):
            raise ContractViolation("maximum_label_horizon must be positive")
        if self.purge < self.maximum_label_horizon:
            raise ContractViolation("purge must cover the maximum label horizon")
        if self.embargo <= timedelta(0):
            raise ContractViolation("embargo must be positive")
        if self.n_splits < 2:
            raise ContractViolation("purged walk-forward requires at least two splits")

    @property
    def minimum_boundary_gap(self) -> timedelta:
        return self.purge + self.embargo

    def validate_boundary(self, *, train_end_ts: datetime, test_start_ts: datetime) -> None:
        _require_utc("train_end_ts", train_end_ts)
        _require_utc("test_start_ts", test_start_ts)
        if test_start_ts - train_end_ts < self.minimum_boundary_gap:
            raise ContractViolation("walk-forward boundary does not satisfy purge + embargo")


@dataclass(frozen=True)
class HoldoutPolicy:
    """One-shot future holdout and global candidate-budget contract."""

    observed_start: datetime
    observed_end_exclusive: datetime
    earliest_future_start: datetime
    minimum_days: int = 30
    maximum_days: int = 45
    max_global_candidates: int = 3
    status_ceiling: ResearchStatus = ResearchStatus.FROZEN_PENDING_HOLDOUT

    def __post_init__(self) -> None:
        for name, value in (
            ("observed_start", self.observed_start),
            ("observed_end_exclusive", self.observed_end_exclusive),
            ("earliest_future_start", self.earliest_future_start),
        ):
            _require_utc(name, value)
        if self.observed_end_exclusive <= self.observed_start:
            raise ContractViolation("observed period must have positive duration")
        if self.earliest_future_start < self.observed_end_exclusive:
            raise ContractViolation("future holdout cannot overlap observed data")
        if not 1 <= self.minimum_days <= self.maximum_days:
            raise ContractViolation("holdout day bounds are invalid")
        if self.max_global_candidates < 1:
            raise ContractViolation("max_global_candidates must be positive")
        if self.status_ceiling is not ResearchStatus.FROZEN_PENDING_HOLDOUT:
            raise ContractViolation("pre-holdout status ceiling must be frozen_pending_holdout")

    def validate_candidate_count(self, candidate_count: int) -> None:
        if isinstance(candidate_count, bool) or not isinstance(candidate_count, int):
            raise ContractViolation("candidate_count must be an integer")
        if not 0 <= candidate_count <= self.max_global_candidates:
            raise ContractViolation(
                f"candidate_count must be between 0 and {self.max_global_candidates}"
            )

    def validate_window(
        self,
        *,
        start_ts: datetime,
        end_exclusive_ts: datetime,
        candidate_count: int,
    ) -> None:
        _require_utc("start_ts", start_ts)
        _require_utc("end_exclusive_ts", end_exclusive_ts)
        self.validate_candidate_count(candidate_count)
        if start_ts < self.earliest_future_start:
            raise ContractViolation("holdout must start after the observed period")
        if end_exclusive_ts <= start_ts:
            raise ContractViolation("holdout must have positive duration")
        if any(
            (value.hour, value.minute, value.second, value.microsecond) != (0, 0, 0, 0)
            for value in (start_ts, end_exclusive_ts)
        ):
            raise ContractViolation("holdout boundaries must be complete UTC calendar days")
        duration = end_exclusive_ts - start_ts
        if duration.seconds or duration.microseconds:
            raise ContractViolation("holdout duration must be whole calendar days")
        if not self.minimum_days <= duration.days <= self.maximum_days:
            raise ContractViolation(
                f"holdout duration must be {self.minimum_days}–{self.maximum_days} days"
            )


def default_holdout_policy() -> HoldoutPolicy:
    """Return the frozen v1 policy for the already-observed historical period."""

    return HoldoutPolicy(
        observed_start=datetime(2026, 7, 11, tzinfo=timezone.utc),
        observed_end_exclusive=datetime(2026, 8, 10, tzinfo=timezone.utc),
        earliest_future_start=datetime(2026, 8, 10, tzinfo=timezone.utc),
    )


def _canonical_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _canonical_value(dataclasses.asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        _require_utc("datetime", value)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_canonical_value(item) for item in value]
        return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractViolation("non-finite floats cannot be hashed canonically")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ContractViolation(f"unsupported canonical hash value: {type(value).__name__}")


def canonical_hash(value: Any) -> str:
    """SHA-256 over deterministic, canonical JSON."""

    payload = json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_study_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load TOML with the stdlib and return its semantic deterministic hash."""

    with Path(path).open("rb") as handle:
        config = tomllib.load(handle)
    return config, canonical_hash(config)


def _validate_sha256(name: str, value: str) -> None:
    if len(value) != SHA256_HEX_LENGTH:
        raise ContractViolation(f"{name} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ContractViolation(f"{name} must be a SHA-256 hex digest") from exc


@dataclass(frozen=True)
class ArtifactMetadata:
    """Version and lineage fields required on research artefacts."""

    schema_version: str
    code_version: str
    config_hash: str
    created_at: datetime
    status: ResearchStatus
    contract_version: str = CONTRACT_VERSION
    input_hashes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.schema_version or not self.code_version or not self.contract_version:
            raise ContractViolation("metadata versions must be non-empty")
        _require_utc("created_at", self.created_at)
        _validate_sha256("config_hash", self.config_hash)
        for name, digest in self.input_hashes.items():
            if not name:
                raise ContractViolation("input hash names must be non-empty")
            _validate_sha256(f"input_hashes[{name!r}]", digest)

