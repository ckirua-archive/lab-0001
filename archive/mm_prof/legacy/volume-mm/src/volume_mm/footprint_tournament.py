"""Causally timed footprint-candidate tournament over one immutable UM source run.

The runner aggregates candidate events in DuckDB by causal evaluation window.
Candidate choice is made on expanding train partitions only; the Jul 10--Aug 08,
2026 interval is never used for selection.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np

from .walkforward import WalkForwardConfig, generate_walk_forward_splits


_BPS_PER_RETURN = 10_000.0
_LOCKED_HOLDOUT_START_MS = int(datetime(2026, 7, 10, tzinfo=timezone.utc).timestamp() * 1_000)
_LOCKED_HOLDOUT_END_MS_EXCLUSIVE = int(datetime(2026, 8, 9, tzinfo=timezone.utc).timestamp() * 1_000)
_REQUIRED_EVENT_COLUMNS = (
    "source_run_id",
    "candidate_id",
    "decision_time_ms",
    "entry_time_ms",
    "markout_time_ms",
    "side",
    "entry_price",
    "markout_price",
)


@dataclass(frozen=True, slots=True)
class FootprintTournamentConfig:
    """Predeclared tournament protocol and fixed, two-sided execution costs.

    Events are read from ``events_table``.  Its required columns are
    ``source_run_id, candidate_id, decision_time_ms, entry_time_ms,
    markout_time_ms, side, entry_price, markout_price``.  ``side`` is exactly
    ``-1`` or ``1``; timing must satisfy ``decision <= entry < markout``.
    ``min_train_decisions`` and ``test_decisions`` count distinct decision
    timestamps, avoiding an implicit dependence on the event count of any one
    candidate.
    """

    events_table: str = "footprint_candidate_events"
    min_train_decisions: int = 10_000
    test_decisions: int = 2_000
    min_folds: int = 2
    half_spread_bps: float = 0.5
    fee_bps: float = 0.5
    min_holdout_active_events: int = 1
    minimum_holdout_net_return: float = 0.0
    minimum_holdout_tail_return: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.events_table, str) or not self.events_table or not self.events_table.replace("_", "a").isalnum() or self.events_table[0].isdigit():
            raise ValueError("events_table must be a simple DuckDB table identifier")
        for name in ("min_train_decisions", "test_decisions", "min_folds", "min_holdout_active_events"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("half_spread_bps", "fee_bps", "minimum_holdout_net_return", "minimum_holdout_tail_return"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")
            object.__setattr__(self, name, float(value))

    @property
    def round_trip_cost_bps(self) -> float:
        """Fixed entry-plus-exit friction applied to every candidate event."""
        return 2.0 * (self.half_spread_bps + self.fee_bps)


@dataclass(frozen=True, slots=True)
class FootprintTournamentResult:
    """Paths and verdict for one immutable source-run tournament."""

    run_id: str
    artifact_path: Path
    ranked_artifact_path: Path
    rejected_artifact_path: Path | None
    verdict: str
    reasons: tuple[str, ...]
    selected_candidate_ids: tuple[str, ...]
    accepted_candidate_id: str | None

    def __post_init__(self) -> None:
        if len(self.run_id) != 64 or any(character not in "0123456789abcdef" for character in self.run_id):
            raise ValueError("run_id must be a SHA-256 hex digest")
        if self.verdict not in {"accepted", "rejected"}:
            raise ValueError("verdict must be accepted or rejected")
        if self.verdict == "accepted" and self.accepted_candidate_id is None:
            raise ValueError("an accepted tournament requires an accepted candidate")
        if self.verdict == "rejected" and self.accepted_candidate_id is not None:
            raise ValueError("a rejected tournament cannot name an accepted candidate")


def _persist(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary.write(serialized)
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def _metrics_from_aggregate(row: tuple[object, ...]) -> dict[str, object]:
    """Build the public metric shape from one DuckDB aggregate row."""
    observations = int(row[1])
    if observations <= 0:
        raise ValueError("metrics require at least one realized event")
    return {
        "observations": observations,
        "active_observations": observations,
        "active_rate": 1.0,
        "gross_return": {"sum": float(row[2]), "mean": float(row[3])},
        "net_return": {"sum": float(row[4]), "mean": float(row[5])},
        "cost": {"sum": float(row[6]), "mean": float(row[7])},
        "tail": {"net_q01": float(row[8]), "net_q05": float(row[9])},
    }


def _zero_baseline(observations: int) -> dict[str, object]:
    return {
        "observations": observations,
        "active_observations": 0,
        "active_rate": 0.0,
        "gross_return": {"sum": 0.0, "mean": 0.0},
        "net_return": {"sum": 0.0, "mean": 0.0},
        "cost": {"sum": 0.0, "mean": 0.0},
        "tail": {"net_q01": 0.0, "net_q05": 0.0},
    }


def _table_columns(connection: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    try:
        rows = connection.execute(f"PRAGMA table_info('{table}')").fetchall()
    except duckdb.Error as error:
        raise ValueError("candidate-event table is unavailable") from error
    columns = {str(row[1]) for row in rows}
    missing = sorted(set(_REQUIRED_EVENT_COLUMNS) - columns)
    if missing:
        raise ValueError(f"candidate-event table lacks required columns: {', '.join(missing)}")
    return columns


def _tournament_inputs(
    connection: duckdb.DuckDBPyConnection, source_run_id: str, config: FootprintTournamentConfig
) -> tuple[tuple[str, ...], np.ndarray]:
    """Validate the source relation and fetch only its small decision dimensions."""
    _table_columns(connection, config.events_table)
    try:
        validation = connection.execute(
            f"""SELECT
                    count(*)::BIGINT,
                    coalesce(bool_or(candidate_id IS NULL OR candidate_id = ''), false),
                    coalesce(bool_or(
                        decision_time_ms <= 0
                        OR entry_time_ms < decision_time_ms
                        OR markout_time_ms <= entry_time_ms
                    ), false),
                    coalesce(bool_or(side IS NULL OR side NOT IN (-1.0, 1.0)), false),
                    coalesce(bool_or(
                        entry_price IS NULL OR markout_price IS NULL
                        OR NOT isfinite(entry_price) OR NOT isfinite(markout_price)
                        OR entry_price <= 0.0 OR markout_price <= 0.0
                    ), false)
                FROM {config.events_table}
                WHERE source_run_id = ?""",
            [source_run_id],
        ).fetchone()
        if validation is None or int(validation[0]) == 0:
            raise ValueError("source run has no candidate events")
        if bool(validation[1]):
            raise ValueError("candidate_id must be non-empty")
        if bool(validation[2]):
            raise ValueError("candidate events must satisfy positive decision_time_ms <= entry_time_ms < markout_time_ms")
        if bool(validation[3]):
            raise ValueError("candidate event side must be exactly -1 or 1")
        if bool(validation[4]):
            raise ValueError("candidate event prices must be finite and greater than zero")
        candidates = tuple(
            str(row[0])
            for row in connection.execute(
                f"SELECT DISTINCT candidate_id FROM {config.events_table} WHERE source_run_id = ? ORDER BY candidate_id",
                [source_run_id],
            ).fetchall()
        )
        timeline = np.asarray(
            [
                int(row[0])
                for row in connection.execute(
                    f"SELECT DISTINCT decision_time_ms FROM {config.events_table} "
                    f"WHERE source_run_id = ? ORDER BY decision_time_ms",
                    [source_run_id],
                ).fetchall()
            ],
            dtype=np.int64,
        )
    except duckdb.Error as error:
        raise ValueError("candidate-event rows cannot be read") from error
    return candidates, timeline


def _aggregate_evaluations(
    connection: duckdb.DuckDBPyConnection,
    source_run_id: str,
    config: FootprintTournamentConfig,
    windows: list[tuple[str, int, int, int]],
    *,
    cost_return: float,
) -> dict[str, dict[str, dict[str, object]]]:
    """Aggregate all candidate/window evaluations inside DuckDB.

    The only rows returned are candidate-level aggregates.  In particular, the
    raw event relation never crosses the Python boundary.
    """
    if not windows:
        return {}
    values = ", ".join("(?, ?, ?, ?)" for _ in windows)
    parameters: list[object] = []
    for window in windows:
        parameters.extend(window)
    parameters.extend([source_run_id, cost_return])
    try:
        rows = connection.execute(
            f"""WITH windows(window_id, start_ms, end_ms, realized_by_ms) AS (
                    VALUES {values}
                ),
                gross AS (
                    SELECT
                        windows.window_id,
                        events.candidate_id,
                        events.side * (events.markout_price / events.entry_price - 1.0) AS gross_return
                    FROM {config.events_table} AS events
                    INNER JOIN windows
                        ON events.decision_time_ms >= windows.start_ms
                        AND events.decision_time_ms < windows.end_ms
                        AND events.markout_time_ms <= windows.realized_by_ms
                    WHERE events.source_run_id = ?
                ),
                returns AS (
                    SELECT window_id, candidate_id, gross_return, gross_return - ? AS net_return
                    FROM gross
                )
                SELECT
                    window_id,
                    candidate_id,
                    count(*)::BIGINT,
                    sum(gross_return),
                    avg(gross_return),
                    sum(net_return),
                    avg(net_return),
                    sum(gross_return - net_return),
                    avg(gross_return - net_return),
                    quantile_cont(net_return, 0.01),
                    quantile_cont(net_return, 0.05)
                FROM returns
                GROUP BY window_id, candidate_id
                ORDER BY window_id, candidate_id""",
            parameters,
        ).fetchall()
    except duckdb.Error as error:
        raise ValueError("candidate-event rows cannot be aggregated") from error
    evaluations: dict[str, dict[str, dict[str, object]]] = {}
    for row in rows:
        window_id = str(row[0])
        evaluations.setdefault(window_id, {})[str(row[1])] = _metrics_from_aggregate(row[1:])
    return evaluations


def _rank(metrics: Mapping[str, object], candidate_id: str) -> tuple[float, float, int, str]:
    return (
        -float(metrics["net_return"]["mean"]),  # type: ignore[index]
        -float(metrics["tail"]["net_q05"]),  # type: ignore[index]
        -int(metrics["active_observations"]),
        candidate_id,
    )


def _source_run(connection: duckdb.DuckDBPyConnection, source_run_id: str) -> tuple[str, str, str]:
    try:
        row = connection.execute(
            "SELECT market_type, symbol, source_manifest_json FROM footprint_runs WHERE source_run_id = ?", [source_run_id]
        ).fetchone()
    except duckdb.Error as error:
        raise ValueError("footprint source-run tables are unavailable") from error
    if row is None:
        raise ValueError("source_run_id has no persisted footprint run")
    market, symbol, manifest_json = (str(value) for value in row)
    if market != "um" or symbol != "BTCUSDT":
        raise ValueError("footprint tournament accepts only the BTCUSDT UM source run")
    try:
        json.loads(manifest_json)
    except json.JSONDecodeError as error:
        raise ValueError("source run has invalid source-manifest lineage") from error
    return market, symbol, manifest_json


def _holdout_reasons(config: FootprintTournamentConfig, metrics: Mapping[str, object]) -> list[str]:
    reasons: list[str] = []
    active = int(metrics["active_observations"])
    if active < config.min_holdout_active_events or active <= 0:
        reasons.append(f"locked holdout active events {active} did not meet the positive activity gate of {config.min_holdout_active_events}")
    net_mean = float(metrics["net_return"]["mean"])  # type: ignore[index]
    net_gate = max(0.0, config.minimum_holdout_net_return)
    if net_mean <= net_gate:
        reasons.append("locked holdout mean net return did not pass the positive net-return gate")
    tail = float(metrics["tail"]["net_q05"])  # type: ignore[index]
    tail_gate = max(0.0, config.minimum_holdout_tail_return)
    if tail <= tail_gate:
        reasons.append("locked holdout net-return lower tail did not pass the positive tail gate")
    return reasons


def run_footprint_tournament(
    duckdb_path: str | Path,
    source_run_id: str,
    *,
    output_directory: str | Path,
    config: FootprintTournamentConfig = FootprintTournamentConfig(),
) -> FootprintTournamentResult:
    """Run train-only expanding selection then the fixed Jul 10--Aug 08 holdout.

    Selection is repeated in every expanding OOS fold.  After those diagnostic
    folds, one final candidate is selected only from events whose markouts were
    realized before Jul 10 UTC.  Only that candidate's fixed holdout evaluation
    can produce ``accepted``; OOS results never override its positive net, tail,
    and activity gates.
    """
    if not isinstance(config, FootprintTournamentConfig):
        raise TypeError("config must be a FootprintTournamentConfig")
    if not isinstance(source_run_id, str) or not source_run_id.strip():
        raise ValueError("source_run_id must be a non-empty string")
    database = Path(duckdb_path).resolve()
    try:
        connection = duckdb.connect(str(database), read_only=True)
    except duckdb.Error as error:
        raise ValueError("duckdb_path must reference a readable DuckDB database") from error
    try:
        market, symbol, manifest_json = _source_run(connection, source_run_id)
        candidate_ids, timeline = _tournament_inputs(connection, source_run_id, config)
        try:
            splits = generate_walk_forward_splits(
                timeline,
                WalkForwardConfig(
                    mode="expanding",
                    min_train_samples=config.min_train_decisions,
                    test_samples=config.test_decisions,
                    embargo_samples=0,
                    lookahead_samples=1,
                ),
                market_id=f"{market}:{symbol}",
            )
        except ValueError as error:
            splits = ()
            split_error = str(error)
        else:
            split_error = None

        fold_windows: list[tuple[int, int, int, int, int]] = []
        aggregation_windows: list[tuple[str, int, int, int]] = []
        for split in splits:
            train_start = int(timeline[split.train_indices[0]])
            train_end = int(timeline[int(split.train_indices[-1]) + 1])
            test_start = int(timeline[split.test_indices[0]])
            test_stop_index = int(split.test_indices[-1]) + 1
            test_end = int(timeline[test_stop_index]) if test_stop_index < timeline.size else int(timeline[-1]) + 1
            fold_windows.append((split.fold, train_start, train_end, test_start, test_end))
            aggregation_windows.extend(
                [
                    (f"fold-{split.fold}-train", train_start, train_end, test_start),
                    (f"fold-{split.fold}-test", test_start, test_end, test_end),
                ]
            )
        train_start = int(timeline[0])
        aggregation_windows.extend(
            [
                ("final-train", train_start, _LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_START_MS),
                (
                    "locked-holdout",
                    _LOCKED_HOLDOUT_START_MS,
                    _LOCKED_HOLDOUT_END_MS_EXCLUSIVE,
                    _LOCKED_HOLDOUT_END_MS_EXCLUSIVE,
                ),
            ]
        )
        evaluations = _aggregate_evaluations(
            connection,
            source_run_id,
            config,
            aggregation_windows,
            cost_return=config.round_trip_cost_bps / _BPS_PER_RETURN,
        )
    finally:
        connection.close()

    manifest_hash = sha256(manifest_json.encode("utf-8")).hexdigest()
    identity = {
        "kind": "footprint_candidate_tournament",
        "duckdb_path": str(database),
        "source_run_id": source_run_id,
        "source_manifest_sha256": manifest_hash,
        "config": asdict(config),
        "locked_holdout": [_LOCKED_HOLDOUT_START_MS, _LOCKED_HOLDOUT_END_MS_EXCLUSIVE],
    }
    run_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    output = Path(output_directory)
    ranked_path = output / f"{run_id}.ranked.json"
    rejected_path = output / f"{run_id}.rejected.json"
    folds: list[dict[str, object]] = []
    selected_ids: list[str] = []
    fold_failures: list[str] = []
    for fold, fold_train_start, fold_train_end, fold_test_start, fold_test_end in fold_windows:
        candidates = list(evaluations.get(f"fold-{fold}-train", {}).items())
        if not candidates:
            fold_failures.append(f"fold {fold} has no candidate with causally realized train markouts")
            continue
        selected_id, train_metrics = min(candidates, key=lambda item: _rank(item[1], item[0]))
        test_metrics = evaluations.get(f"fold-{fold}-test", {}).get(selected_id)
        if test_metrics is None:
            fold_failures.append(f"fold {fold} selected candidate has no complete OOS markouts")
            continue
        folds.append({
            "fold": fold,
            "train_window": {"start_time_ms": fold_train_start, "end_time_ms_exclusive": fold_train_end},
            "test_window": {"start_time_ms": fold_test_start, "end_time_ms_exclusive": fold_test_end},
            "selection": {"scope": "train_only", "candidate_id": selected_id, "train_metrics": train_metrics},
            "out_of_sample": {"signal_metrics": test_metrics, "baseline_metrics": _zero_baseline(int(test_metrics["observations"]))},
        })
        selected_ids.append(selected_id)

    final_ranked: list[dict[str, object]] = []
    rejected_candidates: list[dict[str, str]] = []
    final_train_metrics = evaluations.get("final-train", {})
    for candidate_id in candidate_ids:
        metrics = final_train_metrics.get(candidate_id)
        if metrics is None:
            rejected_candidates.append({"candidate_id": candidate_id, "reason": "no causally realized pre-holdout train events"})
        else:
            final_ranked.append({"candidate_id": candidate_id, "train_metrics": metrics})
    final_ranked.sort(key=lambda item: _rank(item["train_metrics"], str(item["candidate_id"])))
    for position, item in enumerate(final_ranked, start=1):
        item["rank"] = position
    for item in final_ranked[1:]:
        rejected_candidates.append({"candidate_id": str(item["candidate_id"]), "reason": "not selected by pre-holdout train ranking"})

    common: dict[str, object] = {
        "run_id": run_id,
        "kind": "footprint_candidate_tournament",
        "protocol": "expanding_train_only_oos_then_locked_holdout",
        "market": {"market_type": market, "symbol": symbol},
        "source_run": {"id": source_run_id, "duckdb_path": str(database), "source_manifest_sha256": manifest_hash},
        "configuration": asdict(config),
        "cost_assumptions": {"half_spread_bps": config.half_spread_bps, "fee_bps": config.fee_bps, "round_trip_cost_bps": config.round_trip_cost_bps},
        "locked_holdout": {"start_time_ms": _LOCKED_HOLDOUT_START_MS, "end_time_ms_exclusive": _LOCKED_HOLDOUT_END_MS_EXCLUSIVE},
        "folds": folds,
        "selected_candidate_ids": selected_ids,
        "ranked_candidates": final_ranked,
    }
    _persist(ranked_path, common)

    reasons: list[str] = []
    if split_error is not None:
        reasons.append(f"inadequate chronological OOS folds: {split_error}")
    elif len(splits) < config.min_folds:
        reasons.append(f"inadequate chronological OOS folds: found {len(splits)}, require {config.min_folds}")
    elif fold_failures:
        reasons.extend(fold_failures)
    if not final_ranked:
        reasons.append("no candidate has causally realized pre-holdout train events")
        locked_evaluation: dict[str, object] | None = None
        final_selection: dict[str, object] | None = None
    else:
        selected = final_ranked[0]
        selected_id = str(selected["candidate_id"])
        holdout_metrics = evaluations.get("locked-holdout", {}).get(selected_id)
        final_selection = {"scope": "train_only", "candidate_id": selected_id, "train_metrics": selected["train_metrics"]}
        if holdout_metrics is None:
            reasons.append("train-selected candidate has no completely realized locked-holdout events")
            locked_evaluation = None
        else:
            baseline = _zero_baseline(int(holdout_metrics["observations"]))
            reasons.extend(_holdout_reasons(config, holdout_metrics))
            locked_evaluation = {"signal_metrics": holdout_metrics, "baseline_metrics": baseline, "comparison": {"mean_net_return_difference": float(holdout_metrics["net_return"]["mean"])}}  # type: ignore[index]
    verdict = "accepted" if not reasons and final_ranked else "rejected"
    accepted_candidate_id = str(final_ranked[0]["candidate_id"]) if verdict == "accepted" else None
    artifact: dict[str, object] = {
        **common,
        "verdict": verdict,
        "reasons": reasons,
        "accepted_candidate_id": accepted_candidate_id,
        "locked_holdout": {**common["locked_holdout"], "selection": final_selection, "evaluation": locked_evaluation},  # type: ignore[arg-type]
        "rejected_candidates": rejected_candidates,
    }
    artifact_path = output / f"{run_id}.json"
    _persist(artifact_path, artifact)
    persisted_rejected_path: Path | None = None
    if verdict == "rejected":
        _persist(rejected_path, artifact)
        persisted_rejected_path = rejected_path
    return FootprintTournamentResult(run_id, artifact_path, ranked_path, persisted_rejected_path, verdict, tuple(reasons), tuple(selected_ids), accepted_candidate_id)


__all__ = ["FootprintTournamentConfig", "FootprintTournamentResult", "run_footprint_tournament"]
