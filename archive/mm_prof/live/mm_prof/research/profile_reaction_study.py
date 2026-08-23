"""Causal first-touch and acceptance study for Market Profile zones.

The study deliberately does not turn ``rejection_candidate`` rows into trades:
v1 emits those rows at first touch and carries no causal rejection-confirmation
timestamp.  ``first_touch`` is evaluated separately as an unconfirmed fade.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from mm_prof.research.profile_contracts import CONTRACT_VERSION, canonical_hash

SCHEMA_VERSION = "market_profile.reaction_study.v1"
CODE_VERSION = "profile_reaction_study.v1"
HOLDOUT_CUT = datetime(2026, 8, 10, tzinfo=timezone.utc)
COSTS_BPS = (2.0, 4.0, 8.0)
N_FOLDS = 3
BOOTSTRAP_N = 4_000
BOOTSTRAP_SEED = 20260813
MIN_N_POOLED = 50
MIN_N_FOLD = 15
MIN_POSITIVE_FOLDS = 2
SUPPORTED_ZONE_TYPES = frozenset(
    {"naked_poc", "value_area_separation", "tpo_tail", "volume_tail"}
)
SUPPORTED_HYPOTHESES = frozenset({"first_touch", "acceptance_breakout"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_value) + "\n"
    )
    temporary.replace(path)


def validate_study_event(row: dict[str, Any]) -> tuple[bool, str]:
    """Return whether a row has an actionable causal entry for this study."""
    hypothesis = str(row["hypothesis"])
    zone_type = str(row["zone_type"])
    if zone_type not in SUPPORTED_ZONE_TYPES:
        return False, "unsupported_zone_family"
    if hypothesis == "rejection_candidate":
        return False, "no_causal_rejection_confirmation_in_v1_schema"
    if hypothesis not in SUPPORTED_HYPOTHESES:
        return False, "outside_rejection_acceptance_scope"
    if row["event_ts"] >= HOLDOUT_CUT:
        return False, "future_holdout_excluded"
    if hypothesis == "acceptance_breakout":
        if row.get("acceptance_known_ts") is None:
            return False, "acceptance_confirmation_missing"
        if row["event_ts"] != row["acceptance_known_ts"]:
            return False, "acceptance_entry_not_at_known_ts"
    elif int(row["touch_sequence"]) != 1:
        return False, "first_touch_sequence_invalid"
    if not (
        row["source_ts"]
        <= row["known_ts"]
        <= row["event_ts"]
        < row["label_start_ts"]
    ):
        return False, "temporal_contract_violation"
    return True, "supported"


@dataclass(frozen=True)
class Fold:
    fold: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_end_exclusive: datetime
    test_start: datetime
    test_end_exclusive: datetime
    purge: timedelta
    embargo: timedelta


def purged_expanding_folds(
    event_ts: Sequence[datetime],
    group_keys: Sequence[str],
    *,
    horizon: timedelta,
    embargo: timedelta = timedelta(hours=24),
    n_folds: int = N_FOLDS,
) -> list[Fold]:
    """Build expanding calendar folds while keeping complete groups together."""
    if n_folds < 3 or n_folds > 5:
        raise ValueError("n_folds must be between 3 and 5")
    if embargo < timedelta(hours=4):
        raise ValueError("embargo must be at least four hours")
    ts = np.asarray(event_ts, dtype=object)
    groups = np.asarray(group_keys, dtype=object)
    if ts.size != groups.size:
        raise ValueError("event_ts and group_keys lengths differ")
    days = sorted({value.date() for value in ts})
    if len(days) < n_folds + 1:
        return []
    edges = np.linspace(0, len(days), n_folds + 2, dtype=int)
    folds: list[Fold] = []
    for fold_id in range(n_folds):
        test_days = days[edges[fold_id + 1] : edges[fold_id + 2]]
        if not test_days:
            continue
        test_start = datetime.combine(test_days[0], datetime.min.time(), tzinfo=timezone.utc)
        test_end = datetime.combine(
            test_days[-1] + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc
        )
        train_end = test_start - horizon - embargo
        train = np.array([value < train_end for value in ts], dtype=bool)
        test = np.array([test_start <= value < test_end for value in ts], dtype=bool)
        train_groups = set(groups[train].tolist())
        test_groups = set(groups[test].tolist())
        if train_groups & test_groups:
            raise ValueError("zone/session/day group crosses train and test")
        if not train.any() or not test.any():
            continue
        folds.append(
            Fold(
                fold=fold_id,
                train_indices=np.flatnonzero(train),
                test_indices=np.flatnonzero(test),
                train_end_exclusive=train_end,
                test_start=test_start,
                test_end_exclusive=test_end,
                purge=horizon,
                embargo=embargo,
            )
        )
    return folds


@dataclass
class TrainOnlyScaler:
    mean_: float | None = None
    scale_: float | None = None
    fitted_indices_: tuple[int, ...] = ()

    def fit(self, values: np.ndarray, indices: Iterable[int]) -> "TrainOnlyScaler":
        idx = np.asarray(list(indices), dtype=np.int64)
        sample = np.asarray(values, dtype=np.float64)[idx]
        sample = sample[np.isfinite(sample)]
        if sample.size == 0:
            raise ValueError("cannot fit scaler on empty train sample")
        self.mean_ = float(sample.mean())
        self.scale_ = float(sample.std()) or 1.0
        self.fitted_indices_ = tuple(int(i) for i in idx)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("scaler is not fitted")
        return (np.asarray(values, dtype=np.float64) - self.mean_) / self.scale_


def train_quantile_thresholds(
    values: np.ndarray, train_indices: Iterable[int]
) -> tuple[float, float]:
    idx = np.asarray(list(train_indices), dtype=np.int64)
    sample = np.asarray(values, dtype=np.float64)[idx]
    sample = sample[np.isfinite(sample)]
    if sample.size < 3:
        raise ValueError("at least three train values are required")
    lo, hi = np.quantile(sample, [1 / 3, 2 / 3])
    return float(lo), float(hi)


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int | None]:
    """Cluster bootstrap rows by zone/session/day and report CI90/CI95."""
    y = np.asarray(values, dtype=np.float64)
    c = np.asarray(clusters, dtype=object)
    finite = np.isfinite(y)
    y, c = y[finite], c[finite]
    if y.size == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci90": [None, None], "ci95": [None, None]}
    unique = np.unique(c)
    grouped = [y[c == key] for key in unique]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        means[i] = np.concatenate([grouped[j] for j in selected]).mean()
    return {
        "n": int(y.size),
        "n_clusters": int(len(unique)),
        "mean": float(y.mean()),
        "ci90": [float(x) for x in np.quantile(means, [0.05, 0.95])],
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
    }


def _summary(rows, *, seed: int) -> dict[str, Any]:
    gross = rows["gross_return_bps"].to_numpy()
    clusters = rows["cluster_key"].to_numpy()
    result: dict[str, Any] = {
        "n": rows.height,
        "target_80_before_stop_rate": float(rows["target_80_before_stop"].mean()),
        "target_90_before_stop_rate": float(rows["target_90_before_stop"].mean()),
        "target_95_before_stop_rate": float(rows["target_95_before_stop"].mean()),
        "mfe_bps_mean": float(rows["mfe_bps"].mean()),
        "mae_bps_mean": float(rows["mae_bps"].mean()),
        "post_touch_return_bps_mean": {
            "1m": rows["post_touch_return_1m_bps"].mean(),
            "5m": rows["post_touch_return_5m_bps"].mean(),
            "15m": rows["post_touch_return_15m_bps"].mean(),
        },
        "net_ev": {},
    }
    for cost in COSTS_BPS:
        result["net_ev"][f"{int(cost)}bps"] = cluster_bootstrap_ci(
            gross - cost, clusters, seed=seed + int(cost)
        )
    return result


def candidate_gate(
    *,
    metrics_8bps: dict[str, Any],
    fold_means: list[dict[str, Any]],
    session_means: list[dict[str, Any]],
    minimum_n: int = MIN_N_POOLED,
) -> dict[str, Any]:
    """Apply the frozen global tracker gates; every gate must pass."""
    ci95 = metrics_8bps["ci95"]
    eligible = [row for row in fold_means if row["n"] >= MIN_N_FOLD]
    positive_folds = sum(row["mean_bps"] > 0 for row in eligible)
    positive_sessions = sum(row["mean_bps"] > 0 for row in session_means if row["n"] >= 5)
    gates = {
        "minimum_support": metrics_8bps["n"] >= minimum_n,
        "net_ev_8bps_positive": metrics_8bps["mean"] is not None and metrics_8bps["mean"] > 0,
        "cluster_bootstrap_ci95_excludes_zero": ci95[0] is not None and ci95[0] > 0,
        "fold_stability": len(eligible) >= MIN_POSITIVE_FOLDS
        and positive_folds >= MIN_POSITIVE_FOLDS,
        "session_regime_stability": positive_sessions >= 2,
        "causal_entry": True,
        "holdout_excluded": True,
    }
    passed = all(gates.values())
    return {
        "passed": passed,
        "gates": gates,
        "status": "frozen_pending_holdout" if passed else "no_trade",
        "rule": "freeze" if passed else "kill",
    }


def run_study(events_path: Path, labels_path: Path) -> dict[str, Any]:
    import polars as pl

    events = pl.read_parquet(events_path)
    labels = pl.read_parquet(labels_path)
    joined = events.join(labels, on=["event_id", "track"], how="inner", suffix="_label")
    audit = (
        joined.group_by(["event_family", "hypothesis", "zone_type", "track"])
        .len()
        .sort(["track", "event_family"])
        .to_dicts()
    )
    reason_counts: dict[str, int] = {}
    valid_ids: list[str] = []
    for row in joined.iter_rows(named=True):
        valid, reason = validate_study_event(row)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if valid:
            valid_ids.append(str(row["event_id"]))
    study = joined.filter(pl.col("event_id").is_in(valid_ids)).with_columns(
        pl.col("event_ts").dt.date().alias("event_day"),
        pl.concat_str(
            ["zone_id", "session_family", pl.col("event_ts").dt.date().cast(pl.String)],
            separator="|",
        ).alias("cluster_key"),
    )
    if study.filter(pl.col("event_ts") >= HOLDOUT_CUT).height:
        raise ValueError("future holdout leaked into study")

    results: list[dict[str, Any]] = []
    for key, frame in study.group_by(["track", "hypothesis", "zone_type"], maintain_order=True):
        track, hypothesis, zone_type = key
        frame = frame.sort("event_ts", "event_id")
        horizon = timedelta(hours=4) if track == "scalp" else timedelta(days=5)
        folds = purged_expanding_folds(
            frame["event_ts"].to_list(),
            frame["cluster_key"].to_list(),
            horizon=horizon,
            embargo=timedelta(hours=24),
        )
        oos_indices = np.unique(
            np.concatenate([fold.test_indices for fold in folds])
            if folds
            else np.array([], dtype=np.int64)
        )
        fold_rows: list[dict[str, Any]] = []
        for fold in folds:
            test = frame[fold.test_indices]
            fold_rows.append(
                {
                    "fold": fold.fold,
                    "n_train": len(fold.train_indices),
                    "n": len(fold.test_indices),
                    "train_end_exclusive": fold.train_end_exclusive,
                    "test_start": fold.test_start,
                    "test_end_exclusive": fold.test_end_exclusive,
                    "purge_hours": fold.purge.total_seconds() / 3600,
                    "embargo_hours": fold.embargo.total_seconds() / 3600,
                    "mean_bps": float((test["gross_return_bps"] - 8.0).mean()),
                }
            )
        oos = frame[oos_indices] if oos_indices.size else frame.head(0)
        session_rows = [
            {
                "session_family": session,
                "n": group.height,
                "mean_bps": float((group["gross_return_bps"] - 8.0).mean()),
            }
            for (session,), group in oos.group_by("session_family")
        ]
        summary = _summary(oos, seed=BOOTSTRAP_SEED + len(results) * 100)
        gate = candidate_gate(
            metrics_8bps=summary["net_ev"]["8bps"],
            fold_means=fold_rows,
            session_means=session_rows,
        )
        if hypothesis == "first_touch":
            gate["gates"]["causal_rejection_confirmation"] = False
            gate["passed"] = False
            gate["status"] = "no_trade"
            gate["rule"] = "kill"
            gate["reason"] = (
                "First-touch fade is diagnostic only; v1 has no causal rejection "
                "confirmation, and rejection_candidate is not an entry event."
            )
        results.append(
            {
                "track": track,
                "hypothesis": (
                    "first_touch_fade_unconfirmed"
                    if hypothesis == "first_touch"
                    else "acceptance_breakout_confirmed"
                ),
                "zone_type": zone_type,
                "full_sample_base_rate": _summary(
                    frame, seed=BOOTSTRAP_SEED + 10_000 + len(results) * 100
                ),
                "oos": summary,
                "folds": fold_rows,
                "session_regime_stability": session_rows,
                "candidate_gate": gate,
            }
        )

    passed = [row for row in results if row["candidate_gate"]["passed"]]
    passed.sort(key=lambda row: row["oos"]["net_ev"]["8bps"]["mean"], reverse=True)
    candidates = [
        {
            "candidate_id": f"{row['track']}:{row['hypothesis']}:{row['zone_type']}",
            "status": "frozen_pending_holdout",
            "track": row["track"],
            "hypothesis": row["hypothesis"],
            "zone_type": row["zone_type"],
            "entry": "acceptance_known_ts",
            "cost_bps": 8.0,
        }
        for row in passed[:3]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "code_version": CODE_VERSION,
        "created_at": datetime.now(timezone.utc),
        "research_status": "frozen_pending_holdout" if candidates else "killed",
        "config_hash": canonical_hash(
            {
                "costs_bps": COSTS_BPS,
                "folds": N_FOLDS,
                "bootstrap_n": BOOTSTRAP_N,
                "min_n_pooled": MIN_N_POOLED,
                "min_n_fold": MIN_N_FOLD,
                "holdout_cut": HOLDOUT_CUT,
            }
        ),
        "input_hashes": {
            str(events_path): _sha256(events_path),
            str(labels_path): _sha256(labels_path),
        },
        "protocol": {
            "holdout_exclusive_cut": HOLDOUT_CUT,
            "holdout_rows_inspected": 0,
            "n_folds": N_FOLDS,
            "purge": "maximum label horizon: scalp=4h, swing=5d",
            "embargo_hours": 24,
            "bootstrap": "zone/session/day cluster resampling",
            "ci_primary": 0.95,
            "models": "none; preregistered family/session buckets only",
            "train_only_transforms": True,
        },
        "event_semantics_audit": {
            "counts": audit,
            "eligibility_reason_counts": reason_counts,
            "explicit_exclusions": {
                "rejection_candidate": (
                    "emitted at first touch; no rejection_known_ts or causal confirmation"
                ),
                "initial_balance": "v1 represents IB as magnet only",
                "magnet": "outside rejection/acceptance hypotheses",
                "hvn_lvn": "detector unsupported/blocked",
                "vah_val": (
                    "no standalone VAH/VAL first-touch event; value_area_separation "
                    "edges are evaluated"
                ),
                "trade_gap": "no structural gap rows in v1",
            },
        },
        "results": results,
        "candidates": candidates,
        "candidate_budget": {"maximum": 3, "selected": len(candidates)},
        "verdict": "proceed_to_future_holdout" if candidates else "kill_no_trade",
        "caveat": (
            "The observed 2026-07-11..2026-08-09 period is development/OOS only, "
            "not a valid future holdout."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = args.root.resolve()
    data = root / "data/research/market_profile"
    output = data / "profile_reaction_study_v1.json"
    result = run_study(
        data / "profile_events.parquet", data / "profile_event_labels.parquet"
    )
    _write_json(output, result)
    print(json.dumps({"output": str(output), "verdict": result["verdict"], "candidates": result["candidates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
