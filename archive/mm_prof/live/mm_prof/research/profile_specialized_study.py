"""Causal specialized study for Market Profile tails, VA separation, IB, and NPOC."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from mm_prof.research.profile_contracts import CONTRACT_VERSION, canonical_hash, load_study_config

UTC = timezone.utc
SCHEMA_VERSION = "market_profile.specialized_study.v1"
CODE_VERSION = "profile_specialized_study.v1"
COSTS_BPS = (0.0, 2.0, 4.0, 8.0)
N_FOLDS = 3
MIN_EVENTS = 30
MIN_GROUPS = 20
MIN_TEST_EVENTS_PER_FOLD = 5
BOOTSTRAP_REPLICATES = 4_000
ALLOWED_ZONE_TYPES = frozenset(
    {
        "initial_balance",
        "naked_poc",
        "structural_gap",
        "tpo_tail",
        "value_area_separation",
        "volume_tail",
    }
)


@dataclass(frozen=True, slots=True)
class StudySpec:
    family: str
    zone_type: str
    source_hypothesis: str | None
    return_field: str | None
    return_multiplier: float = 1.0
    context: str = "all"
    required_event_semantics: str | None = None


@dataclass(frozen=True, slots=True)
class Fold:
    fold: int
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    train_end_ts: datetime | None
    test_start_ts: datetime


BASE_SPECS = (
    StudySpec(
        "tpo_tail.shaving_fill",
        "tpo_tail",
        "first_touch",
        "post_touch_return_15m_bps",
        -1.0,
    ),
    StudySpec(
        "tpo_tail.rejection",
        "tpo_tail",
        "rejection_candidate",
        "gross_return_bps",
    ),
    StudySpec(
        "tpo_tail.acceptance_beyond_extreme",
        "tpo_tail",
        "acceptance_breakout",
        "gross_return_bps",
    ),
    StudySpec(
        "volume_tail.shaving_fill",
        "volume_tail",
        "first_touch",
        "post_touch_return_15m_bps",
        -1.0,
    ),
    StudySpec(
        "volume_tail.rejection",
        "volume_tail",
        "rejection_candidate",
        "gross_return_bps",
    ),
    StudySpec(
        "volume_tail.acceptance_beyond_extreme",
        "volume_tail",
        "acceptance_breakout",
        "gross_return_bps",
    ),
    StudySpec(
        "value_area_separation.travel",
        "value_area_separation",
        "magnet",
        "gross_return_bps",
    ),
    StudySpec(
        "value_area_separation.fill",
        "value_area_separation",
        "first_touch",
        "post_touch_return_15m_bps",
        -1.0,
    ),
    StudySpec(
        "value_area_separation.continuation",
        "value_area_separation",
        "acceptance_breakout",
        "gross_return_bps",
    ),
    StudySpec(
        "initial_balance.breakout",
        "initial_balance",
        "magnet",
        "post_touch_return_15m_bps",
        1.0,
        required_event_semantics="IB final reference, entry at later boundary touch",
    ),
    StudySpec(
        "initial_balance.return_to_ib",
        "initial_balance",
        "magnet",
        "post_touch_return_15m_bps",
        -1.0,
        required_event_semantics="IB final reference, entry at later boundary touch",
    ),
)


def validate_zone_type(zone_type: str) -> str:
    """Reject aliases that conflate structural gaps with VA separation."""
    if zone_type not in ALLOWED_ZONE_TYPES:
        raise ValueError(f"unknown zone_type: {zone_type}")
    return zone_type


def validate_ib_timing(row: Mapping[str, Any]) -> None:
    """IB trades may trigger only after the final IB reference is known."""
    if row["zone_type"] != "initial_balance":
        return
    touch_ts = row.get("touch_ts")
    if row["known_ts"] > row["event_ts"] or row["eligible_ts"] > row["event_ts"]:
        raise ValueError("IB reference was emitted before final state was known")
    if touch_ts is not None and touch_ts <= row["event_ts"]:
        raise ValueError("IB boundary trigger must be strictly after final IB is known")


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    if isinstance(value, (int, np.integer)):
        return datetime.fromtimestamp(int(value) / 1_000_000, tz=UTC)
    raise TypeError(f"unsupported timestamp: {type(value).__name__}")


def _day_key(value: datetime) -> str:
    return value.astimezone(UTC).date().isoformat()


def age_context(event_ts: datetime, zone_known_ts: datetime) -> str:
    """Pre-registered coarse NPOC age buckets."""
    age = event_ts - zone_known_ts
    if age < timedelta(0):
        raise ValueError("event cannot precede zone knowledge")
    if age < timedelta(days=1):
        return "age_lt_1d"
    if age < timedelta(days=4):
        return "age_1_3d"
    return "age_ge_4d"


def exclude_holdout_rows(
    rows: Sequence[Mapping[str, Any]], *, observed_end_exclusive: datetime
) -> tuple[list[Mapping[str, Any]], int]:
    """Keep only observed development events; never consume future holdout rows."""
    kept = [
        row
        for row in rows
        if _as_utc(row["event_ts"]) < observed_end_exclusive
    ]
    return kept, len(rows) - len(kept)


def purged_walk_forward(
    rows: Sequence[Mapping[str, Any]],
    *,
    horizon: timedelta,
    embargo: timedelta,
    n_folds: int = N_FOLDS,
) -> list[Fold]:
    """Build expanding folds grouped by UTC day with horizon purge and embargo."""
    if n_folds < 3 or n_folds > 5:
        raise ValueError("specialized study requires 3-5 folds")
    if embargo < timedelta(hours=4):
        raise ValueError("embargo must be at least 4 hours")
    if not rows:
        return []
    timestamps = [_as_utc(row["event_ts"]) for row in rows]
    days = sorted({_day_key(ts) for ts in timestamps})
    if len(days) < n_folds + 1:
        return []
    blocks = [list(block) for block in np.array_split(np.asarray(days, dtype=object), n_folds + 1)]
    folds: list[Fold] = []
    for fold_id in range(n_folds):
        test_days = set(str(day) for day in blocks[fold_id + 1])
        if not test_days:
            continue
        test_indices = tuple(index for index, ts in enumerate(timestamps) if _day_key(ts) in test_days)
        if not test_indices:
            continue
        test_start = min(timestamps[index] for index in test_indices)
        train_cut = test_start - horizon - embargo
        permitted_days = {
            str(day)
            for block in blocks[: fold_id + 1]
            for day in block
        }
        train_indices = tuple(
            index
            for index, ts in enumerate(timestamps)
            if _day_key(ts) in permitted_days and ts < train_cut
        )
        train_end = max((timestamps[index] for index in train_indices), default=None)
        folds.append(
            Fold(
                fold=fold_id,
                train_indices=train_indices,
                test_indices=test_indices,
                train_end_ts=train_end,
                test_start_ts=test_start,
            )
        )
    return folds


def _cluster_bootstrap(
    values: np.ndarray,
    clusters: Sequence[str],
    *,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, list[float]]:
    if values.size == 0:
        return {"ci90": [math.nan, math.nan], "ci95": [math.nan, math.nan]}
    unique = sorted(set(clusters))
    grouped = [values[np.asarray([cluster == key for cluster in clusters])] for key in unique]
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        sample = np.concatenate([grouped[item] for item in selected])
        means[index] = float(np.mean(sample))
    return {
        "ci90": [float(x) for x in np.quantile(means, [0.05, 0.95])],
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
    }


def candidate_gate(
    *,
    sample_count: int,
    group_count: int,
    fold_train_counts: Sequence[int],
    fold_counts: Sequence[int],
    fold_net_8bps: Sequence[float],
    mean_net_8bps: float,
    ci95_net_8bps: Sequence[float],
    causal_entry_valid: bool = True,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not causal_entry_valid:
        reasons.append("no_causally_timestamped_entry")
    if sample_count < MIN_EVENTS:
        reasons.append("sample_below_minimum")
    if group_count < MIN_GROUPS:
        reasons.append("independent_groups_below_minimum")
    if len(fold_train_counts) < N_FOLDS or any(
        count < MIN_TEST_EVENTS_PER_FOLD for count in fold_train_counts
    ):
        reasons.append("walk_forward_train_coverage")
    if len(fold_counts) < N_FOLDS or any(count < MIN_TEST_EVENTS_PER_FOLD for count in fold_counts):
        reasons.append("walk_forward_fold_coverage")
    if not math.isfinite(mean_net_8bps) or mean_net_8bps <= 0:
        reasons.append("net_8bps_not_positive")
    if len(ci95_net_8bps) != 2 or not math.isfinite(float(ci95_net_8bps[0])) or float(ci95_net_8bps[0]) <= 0:
        reasons.append("ci95_includes_zero")
    if len(fold_net_8bps) < N_FOLDS or any(value <= 0 for value in fold_net_8bps):
        reasons.append("fold_concentration_or_instability")
    return ("pass" if not reasons else "no_trade"), reasons


def has_causal_entry_semantics(spec: StudySpec) -> bool:
    """Return whether the source event itself causally defines the claimed entry."""
    if spec.source_hypothesis == "rejection_candidate":
        return False
    if (
        spec.source_hypothesis == "magnet"
        and spec.return_field is not None
        and spec.return_field.startswith("post_touch_")
    ):
        return False
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _result_seed(*values: str) -> int:
    return int(canonical_hash(list(values))[:16], 16) % (2**32)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _evaluate_spec(
    all_rows: Sequence[Mapping[str, Any]],
    spec: StudySpec,
    *,
    track: str,
    horizon: timedelta,
    embargo: timedelta,
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    raw_count = 0
    for source in all_rows:
        if (
            source["zone_type"] != spec.zone_type
            or source["track"] != track
            or source["hypothesis"] != spec.source_hypothesis
        ):
            continue
        if spec.context != "all" and source.get("age_context") != spec.context:
            continue
        raw_count += 1
        gross = _safe_float(source.get(spec.return_field or ""))
        if gross is None or bool(source.get("horizon_censored", False)):
            continue
        row = dict(source)
        row["study_gross_bps"] = spec.return_multiplier * gross
        selected.append(row)
    result: dict[str, Any] = {
        "family": spec.family,
        "zone_type": spec.zone_type,
        "track": track,
        "context": spec.context,
        "source_hypothesis": spec.source_hypothesis,
        "return_definition": (
            f"{spec.return_multiplier:+g} * {spec.return_field}"
            if spec.return_field is not None
            else None
        ),
        "raw_events": raw_count,
        "eligible_events": len(selected),
        "required_event_semantics": spec.required_event_semantics,
        "causal_entry_valid": has_causal_entry_semantics(spec),
    }
    groups = {str(row["group_id"]) for row in selected}
    result["independent_groups"] = len(groups)
    if len(selected) < MIN_EVENTS or len(groups) < MIN_GROUPS:
        result.update(
            {
                "status": "insufficient_sample",
                "verdict": "insufficient_sample",
                "gate_reasons": [
                    reason
                    for condition, reason in (
                        (len(selected) < MIN_EVENTS, "sample_below_minimum"),
                        (len(groups) < MIN_GROUPS, "independent_groups_below_minimum"),
                    )
                    if condition
                ],
                "metrics": {},
                "folds": [],
            }
        )
        return result
    folds = purged_walk_forward(selected, horizon=horizon, embargo=embargo)
    oos_indices = [index for fold in folds for index in fold.test_indices]
    fold_results = []
    for fold in folds:
        gross = np.asarray([selected[index]["study_gross_bps"] for index in fold.test_indices])
        fold_results.append(
            {
                "fold": fold.fold,
                "train_events": len(fold.train_indices),
                "test_events": len(fold.test_indices),
                "train_end_ts": fold.train_end_ts.isoformat() if fold.train_end_ts else None,
                "test_start_ts": fold.test_start_ts.isoformat(),
                "mean_gross_bps": float(np.mean(gross)),
                "mean_net_8bps": float(np.mean(gross - 8.0)),
            }
        )
    if not oos_indices:
        result.update(
            {
                "status": "insufficient_sample",
                "verdict": "insufficient_sample",
                "gate_reasons": ["walk_forward_fold_coverage"],
                "metrics": {},
                "folds": fold_results,
            }
        )
        return result
    gross = np.asarray([selected[index]["study_gross_bps"] for index in oos_indices])
    clusters = [str(selected[index]["cluster_id"]) for index in oos_indices]
    oos_groups = {str(selected[index]["group_id"]) for index in oos_indices}
    metrics: dict[str, Any] = {}
    for cost in COSTS_BPS:
        net = gross - cost
        intervals = _cluster_bootstrap(
            net,
            clusters,
            seed=_result_seed(spec.family, track, spec.context, str(cost)),
        )
        name = "gross" if cost == 0 else f"net_{int(cost)}bps"
        metrics[name] = {
            "n": int(net.size),
            "mean_bps": float(np.mean(net)),
            **intervals,
        }
    gate, reasons = candidate_gate(
        sample_count=len(oos_indices),
        group_count=len(oos_groups),
        fold_train_counts=[item["train_events"] for item in fold_results],
        fold_counts=[item["test_events"] for item in fold_results],
        fold_net_8bps=[item["mean_net_8bps"] for item in fold_results],
        mean_net_8bps=metrics["net_8bps"]["mean_bps"],
        ci95_net_8bps=metrics["net_8bps"]["ci95"],
        causal_entry_valid=has_causal_entry_semantics(spec),
    )
    result.update(
        {
            "status": "development",
            "verdict": gate,
            "gate_reasons": reasons,
            "oos_events": len(oos_indices),
            "oos_independent_groups": len(oos_groups),
            "metrics": metrics,
            "folds": fold_results,
        }
    )
    return result


def _unsupported_result(
    family: str,
    zone_type: str,
    *,
    track: str,
    status: str,
    reason: str,
    references: int = 0,
) -> dict[str, Any]:
    return {
        "family": family,
        "zone_type": zone_type,
        "track": track,
        "context": "all",
        "raw_events": references,
        "eligible_events": 0,
        "independent_groups": 0,
        "status": status,
        "verdict": status,
        "gate_reasons": [reason],
        "metrics": {},
        "folds": [],
    }


def _load_rows(events_path: Path, labels_path: Path, zones_path: Path) -> list[dict[str, Any]]:
    import polars as pl

    events = pl.read_parquet(events_path)
    labels = pl.read_parquet(labels_path)
    zones = pl.read_parquet(zones_path).select(
        "zone_id",
        pl.col("known_ts").alias("zone_known_ts"),
    )
    joined = events.join(labels, on=["event_id", "track"], how="inner", suffix="_label").join(
        zones, on="zone_id", how="left"
    )
    rows: list[dict[str, Any]] = []
    for source in joined.iter_rows(named=True):
        validate_zone_type(str(source["zone_type"]))
        event_ts = _as_utc(source["event_ts"])
        row = dict(source)
        row["event_ts"] = event_ts
        row["known_ts"] = _as_utc(source["known_ts"])
        row["eligible_ts"] = _as_utc(source["eligible_ts"])
        row["touch_ts"] = (
            _as_utc(source["touch_ts"]) if source["touch_ts"] is not None else None
        )
        validate_ib_timing(row)
        row["group_id"] = (
            str(source["zone_id"])
            if source["zone_type"] != "initial_balance"
            else str(source["origin_id"])
        )
        row["cluster_id"] = f"{source['origin_id']}|{_day_key(event_ts)}"
        if source["zone_type"] == "naked_poc" and source["zone_known_ts"] is not None:
            row["age_context"] = age_context(event_ts, _as_utc(source["zone_known_ts"]))
        rows.append(row)
    return rows


def run_specialized_study(
    *,
    events_path: Path,
    labels_path: Path,
    zones_path: Path,
    snapshots_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Run count-first specialized analysis on observed development artifacts."""
    import polars as pl

    config, config_hash = load_study_config(config_path)
    zones = pl.read_parquet(zones_path)
    snapshots = pl.read_parquet(snapshots_path)
    rows = _load_rows(events_path, labels_path, zones_path)
    observed_end = datetime.fromisoformat(
        str(config["development_data"]["observed_end_exclusive"]).replace("Z", "+00:00")
    )
    development_rows, excluded_holdout_count = exclude_holdout_rows(
        rows, observed_end_exclusive=observed_end
    )
    counts = {
        zone_type: int(
            zones.filter(pl.col("zone_type") == zone_type).height
        )
        for zone_type in ("tpo_tail", "volume_tail", "value_area_separation", "naked_poc")
    }
    counts["structural_gap"] = int(
        zones.filter(pl.col("zone_type") == "structural_gap").height
    )
    ib_final_refs = (
        snapshots.filter(pl.col("ib_60_is_final"))
        .unique(["session_id", "track"])
        .height
    )
    tracks = ("scalp", "swing")
    results: list[dict[str, Any]] = []
    embargo = timedelta(hours=max(4, int(config["walk_forward"]["preliminary_embargo_hours"])))
    for track in tracks:
        horizon = (
            timedelta(hours=int(config["tracks"]["scalp"]["maximum_label_horizon_hours"]))
            if track == "scalp"
            else timedelta(days=int(config["tracks"]["swing"]["maximum_label_horizon_days"]))
        )
        for spec in BASE_SPECS:
            results.append(
                _evaluate_spec(
                    development_rows,
                    spec,
                    track=track,
                    horizon=horizon,
                    embargo=embargo,
                )
            )
        for context in ("age_lt_1d", "age_1_3d", "age_ge_4d"):
            for hypothesis, name in (
                ("rejection_candidate", "rejection"),
                ("acceptance_breakout", "accepted_continuation"),
            ):
                results.append(
                    _evaluate_spec(
                        development_rows,
                        StudySpec(
                            f"naked_poc.{name}_by_age",
                            "naked_poc",
                            hypothesis,
                            "gross_return_bps",
                            context=context,
                        ),
                        track=track,
                        horizon=horizon,
                        embargo=embargo,
                    )
                )
        gap_status = "not_applicable" if counts["structural_gap"] == 0 else "insufficient_sample"
        results.append(
            _unsupported_result(
                "structural_gap",
                "structural_gap",
                track=track,
                status=gap_status,
                reason="zero_structural_gap_events; value_area_separation_is_not_a_gap",
            )
        )
        ib_refs = sum(
            1
            for row in development_rows
            if row["track"] == track and row["zone_type"] == "initial_balance"
        )
        results.append(
            _unsupported_result(
                "initial_balance.failed_breakout",
                "initial_balance",
                track=track,
                status="insufficient_sample",
                reason="no_causally_timestamped_failed_breakout_confirmation_event",
                references=ib_refs,
            )
        )
    passing = [
        result
        for result in results
        if result["verdict"] == "pass"
    ]
    passing.sort(
        key=lambda item: item["metrics"]["net_8bps"]["mean_bps"], reverse=True
    )
    frozen = passing[: int(config["selection"]["max_global_holdout_candidates"])]
    frozen_keys = {(item["family"], item["track"], item["context"]) for item in frozen}
    for result in results:
        key = (result["family"], result["track"], result["context"])
        if result["verdict"] == "pass":
            if key in frozen_keys:
                result["verdict"] = "frozen_pending_holdout"
            else:
                result["verdict"] = "no_trade"
                result["gate_reasons"] = ["global_candidate_budget"]
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "code_version": CODE_VERSION,
        "config_hash": config_hash,
        "research_status_ceiling": "frozen_pending_holdout",
        "holdout": {
            "valid_future_holdout_available": False,
            "observed_end_exclusive": observed_end.isoformat(),
            "excluded_rows_at_or_after_holdout_boundary": excluded_holdout_count,
        },
        "validation": {
            "costs_bps": list(COSTS_BPS),
            "tracks_separate": True,
            "walk_forward_folds": N_FOLDS,
            "minimum_events": MIN_EVENTS,
            "minimum_independent_groups": MIN_GROUPS,
            "minimum_test_events_per_fold": MIN_TEST_EVENTS_PER_FOLD,
            "purge": "maximum label horizon by track",
            "embargo_hours": embargo.total_seconds() / 3600,
            "bootstrap": {
                "method": "cluster bootstrap by origin session and UTC day",
                "replicates": BOOTSTRAP_REPLICATES,
                "intervals": [0.90, 0.95],
            },
            "models": "none; preregistered coarse buckets only",
        },
        "coverage": {
            **counts,
            "initial_balance_final_session_track_references": int(ib_final_refs),
            "initial_balance_boundary_event_references": sum(
                row["zone_type"] == "initial_balance" for row in development_rows
            ),
            "type_separation_valid": counts["structural_gap"] == 0,
        },
        "ib_schema_note": (
            "Artifacts contain IB-final boundary references and later touch/post-touch labels. "
            "They do not contain a causal failed-breakout confirmation event."
        ),
        "npoc_schema_note": (
            "Only origin session family is available; the study uses pre-registered age buckets "
            "on rejection/accepted-continuation events and does not repeat generic magnet hazard."
        ),
        "results": results,
        "frozen_candidates": [
            {
                "family": item["family"],
                "track": item["track"],
                "context": item["context"],
                "status": "frozen_pending_holdout",
            }
            for item in frozen
        ],
        "overall_verdict": (
            "frozen_pending_holdout" if frozen else "no_trade"
        ),
    }


def build_artifacts(
    *,
    root: Path,
    result_path: Path,
    qa_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    base = root / "data/research/market_profile"
    inputs = {
        "events": base / "profile_events.parquet",
        "labels": base / "profile_event_labels.parquet",
        "zones": base / "zone_definitions.parquet",
        "snapshots": base / "profile_snapshots.parquet",
        "config": root / "configs/market_profile_study_v1.toml",
    }
    result = run_specialized_study(
        events_path=inputs["events"],
        labels_path=inputs["labels"],
        zones_path=inputs["zones"],
        snapshots_path=inputs["snapshots"],
        config_path=inputs["config"],
    )
    _write_json(result_path, result)
    qa = {
        "schema_version": "market_profile.specialized_study_qa.v1",
        "coverage": result["coverage"],
        "result_rows": len(result["results"]),
        "counts_by_verdict": {
            verdict: sum(item["verdict"] == verdict for item in result["results"])
            for verdict in sorted({str(item["verdict"]) for item in result["results"]})
        },
        "frozen_candidate_count": len(result["frozen_candidates"]),
        "holdout_rows_excluded": result["holdout"][
            "excluded_rows_at_or_after_holdout_boundary"
        ],
    }
    _write_json(qa_path, qa)
    manifest = {
        "schema_version": "market_profile.specialized_study_manifest.v1",
        "contract_version": CONTRACT_VERSION,
        "code_version": CODE_VERSION,
        "config_hash": result["config_hash"],
        "input_hashes": {name: _sha256(path) for name, path in inputs.items()},
        "output_hashes": {
            str(result_path): _sha256(result_path),
            str(qa_path): _sha256(qa_path),
        },
        "research_status": result["overall_verdict"],
        "qa": qa,
    }
    _write_json(manifest_path, manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    result = build_artifacts(
        root=root,
        result_path=root
        / "data/research/market_profile/profile_specialized_study_v1.json",
        qa_path=root / "data/research/profile_specialized_study_v1_qa.json",
        manifest_path=root
        / "data/research/market_profile/profile_specialized_study_v1.manifest.json",
    )
    print(
        json.dumps(
            {
                "coverage": result["coverage"],
                "frozen_candidates": result["frozen_candidates"],
                "overall_verdict": result["overall_verdict"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
